"""The D1's head camera: the dog's RTSP stream, a webcam, or black.

The camera's ``port`` says where the frames come from:

- ``rtsp``: the dog's own stream, ``rtsp://<SOLARIAN_D1_HOST>:<rtsp_port>/<rtsp_path>``,
  served by its mediamtx. Measured on the real dog: H.264 1920x1080 at about 30
  fps, opened in about 1.1 s. Connecting to it is contacting the dog, so a
  deployment turns this camera on only once that is allowed.
- ``webcam:<index>``: a camera of this computer, to try what reads the
  camera (the hand signs) with the robot in sim or the fake.
- ``fake``: black frames.

One thread per camera opens the source, decodes every frame (H.264 frames
depend on the ones before) as its packet arrives, and keeps only the newest;
a read converts that one, shrunk to the configured size in the same pass. A
source that cannot be opened, breaks, sends no packet for READ_TIMEOUT_S or
packets that decode to no frame for NO_FRAME_S is opened again: soon
after a session that streamed for a while, else with a growing pause. Until frames
come back a read returns black and logs a warning at most every 10 s: the
rest of the robot keeps running, but black is no hands, so the hand signs,
the open palm's stop included, see nothing meanwhile.

The module is a process of its own (the default for a camera): decoding
1080p stays off the robot process, where the base's 50 Hz bridge runs. In
sim the module renders its ``sim:`` camera like any other.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Dict

import numpy as np

from solarian.core.camera import Camera
from solarian.core.camera_bus import CameraBus
from solarian.core.configs import CameraConfig, ModuleConfig
from solarian.core.data import Data, ImageData
from solarian.core.module import Module

from solarian_agibot_d1.common.camera import FIRST_FRAME_TIMEOUT_S, STALE_FRAME_S, LatestFrame, rotate
from solarian_agibot_d1.transport import robot_host

logger = logging.getLogger(__name__)

#: s between warnings while a camera sends nothing.
WARN_EVERY_S = 10.0
#: s between attempts to open a source again, doubling from the first to the last.
REOPEN_FIRST_S, REOPEN_MAX_S = 1.0, 5.0
#: s before opening again a source that gave frames for GOOD_SESSION_S or longer.
REOPEN_SOON_S, GOOD_SESSION_S = 0.2, 5.0
#: s PyAV waits to open the stream (1.1 s on the real dog), and for a packet once open.
OPEN_TIMEOUT_S, READ_TIMEOUT_S = 3.0, 2.0
#: s of packets that decode to no frame before the source is opened again.
NO_FRAME_S = 2.0
#: s disconnect waits for the reader: opening blocks up to OPEN_TIMEOUT_S
#: twice (the connection, then the stream's probe).
JOIN_S = 2 * OPEN_TIMEOUT_S + 1.0
#: The demuxer's options: TCP, so no packet is lost in transit (a lost one
#: garbles the frames after it), corrupt ones dropped, nothing buffered ahead.
#: The decoder's low delay is set on its codec context (these reach only the
#: demuxer).
RTSP_OPTIONS = {"rtsp_transport": "tcp", "fflags": "nobuffer+discardcorrupt"}


class D1CameraSensorConfig(CameraConfig):
    """The D1 camera's ``sensors.camera``: a CameraConfig, and where the dog serves its stream."""

    #: The dog's RTSP port and path (mediamtx at 8554, path ``test``).
    rtsp_port: int = 8554
    rtsp_path: str = "test"
    #: s without a new frame before reads turn black.
    stale_s: float = STALE_FRAME_S
    #: s between log lines of the camera's rates and frame ages, for measuring
    #: it; 0 logs none.
    report_every_s: float = 0.0


def low_delay(stream) -> None:
    """Each frame out of ``stream``'s decoder as its packet goes in.

    FFmpeg's frame threading holds back a frame per thread: measured on a Mac,
    10 frames, a third of a second at 30 fps, that a frame's age would not show.
    """
    from av.codec.context import Flags

    stream.codec_context.thread_type = "SLICE"
    stream.codec_context.flags |= Flags.low_delay


class _Rates:
    """Counts between reports. Bumped from the reader thread without a lock:
    a lost increment only blurs a rate."""

    def __init__(self):
        self.since = time.monotonic()
        self.received = self.decoded = self.reads = self.new = self.reopens = self.errors = 0
        self.ages: list[float] = []
        self.convert_s = 0.0


class D1CameraBus(CameraBus):
    def __init__(self, port: str, components: Dict[str, Camera], calibration=None):
        super().__init__(port, components, calibration)
        source, _, arg = port.partition(":")
        if source not in ("rtsp", "webcam", "fake") or (source == "webcam") != bool(arg):
            raise ValueError(f"D1 camera: port '{port}' is none of rtsp, webcam:<index> or fake")
        self.source = source
        self.webcam_index = int(arg) if source == "webcam" else None
        self.cfg = next(iter(components.values())).cfg
        self.latest = LatestFrame()
        #: The running reader's own stop: a reader still opening after a
        #: disconnect keeps its set one, so a connect cannot revive it.
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._connected = False
        #: When each kind of warning was last logged: the reader's and the reads'.
        self._warned_at: dict[str, float] = {}
        #: Why the reader last had to open its source again, for the reads' warning.
        self._last_error = ""
        #: LatestFrame.pushed at the last read, to count new frames.
        self._last_pushed = -1
        #: Only the first read after connecting waits for a frame: a source
        #: that never sends one would otherwise hold every read that long.
        self._first_read = True
        self._rates = _Rates()

    @property
    def label(self) -> str:
        return f"the D1's {self.port} camera"

    def url(self) -> str:
        return f"rtsp://{robot_host()}:{self.cfg.rtsp_port}/{self.cfg.rtsp_path}"

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self):
        if self.source != "fake":
            # Fails here, not in the thread, when the address is not set.
            target = self.url() if self.source == "rtsp" else self.webcam_index
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._read_forever, args=(target, self._stop), name=f"d1-camera-{self.source}", daemon=True
            )
            self._thread.start()
        self._first_read = True
        self._connected = True

    def disconnect(self):
        self._connected = False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=JOIN_S)
            if self._thread.is_alive():
                logger.warning(f"{self.label}: its reader is still opening the source; it stops when that returns")
            self._thread = None

    # ---- the reader thread -------------------------------------------------------
    def _read_forever(self, target: Any, stop: threading.Event) -> None:
        pause = 0.0
        while not stop.is_set():
            pushed, opened_at = self.latest.pushed, time.monotonic()
            try:
                if self.source == "rtsp":
                    self._decode_stream(target, stop)
                else:
                    self._read_webcam(target, stop)
            except Exception as error:  # noqa: BLE001 - a broken stream must not end the camera
                self._rates.errors += 1
                self._last_error = str(error) or type(error).__name__
            if stop.is_set():
                return
            # Shortest after a session that streamed a while; growing over
            # openings in a row that did not, so a source that gives a frame
            # and drops does not get a new session at once, again and again.
            streamed = self.latest.pushed != pushed and time.monotonic() - opened_at >= GOOD_SESSION_S
            pause = REOPEN_SOON_S if streamed else min(max(2 * pause, REOPEN_FIRST_S), REOPEN_MAX_S)
            self._warn("reader", f"{self.label}: {self._last_error}; opening it again in {pause:g} s")
            if stop.wait(pause):
                return
            self._rates.reopens += 1

    def _decode_stream(self, url: str, stop: threading.Event) -> None:
        import av

        options = RTSP_OPTIONS if url.startswith("rtsp://") else {}
        with av.open(url, options=options, timeout=(OPEN_TIMEOUT_S, READ_TIMEOUT_S)) as container:
            stream = container.streams.video[0]
            low_delay(stream)
            last_frame_at = time.monotonic()
            for packet in container.demux(stream):
                # A frame's age starts when its packet arrives, so it counts
                # the decoding; the stream's own stamps are on the dog's clock,
                # and receive_latency covers the time before.
                arrived = time.monotonic()
                self._rates.received += 1
                for frame in packet.decode():
                    self._rates.decoded += 1
                    self.latest.push(frame, at=arrived)
                    last_frame_at = arrived
                if stop.is_set():
                    return
                if arrived - last_frame_at > NO_FRAME_S:
                    raise ConnectionError(f"packets but no frame for {NO_FRAME_S:g} s")
        raise ConnectionError("the stream ended")

    def _read_webcam(self, index: int, stop: threading.Event) -> None:
        import cv2

        capture = cv2.VideoCapture(index)
        try:
            if not capture.isOpened():
                raise ConnectionError(f"cannot open webcam {index}")
            while not stop.is_set():
                ok, bgr = capture.read()
                if not ok:
                    raise ConnectionError(f"webcam {index} sent no frame")
                self._rates.decoded += 1
                self.latest.push(bgr)
        finally:
            capture.release()

    # ---- reads -------------------------------------------------------------------
    def read(self, data_type: type[Data], component_names: list[str], normalize: bool = True) -> Dict[str, Any]:
        import cv2

        if not issubclass(data_type, ImageData):
            raise ValueError(f"D1CameraBus only supports ImageData, got {data_type}")
        name = next(iter(self.components))
        cfg = self.cfg
        # Shrunk before the rotation, so the rotated frame is the configured size.
        wide, tall = (cfg.height, cfg.width) if cfg.rotation in (90, -90) else (cfg.width, cfg.height)
        frame, age = None, 0.0
        if self.source != "fake":
            try:
                wait_s, self._first_read = (FIRST_FRAME_TIMEOUT_S if self._first_read else 0.0), False
                image, age = self.latest.get(self.label, timeout_s=wait_s, stale_s=cfg.stale_s)
                pushed = self.latest.pushed
            except ConnectionError as error:
                why = f" (last: {self._last_error})" if self._last_error else ""
                self._warn("read", f"{error}{why}; sending black frames: the hand signs and the open palm see nothing")
            else:
                started = time.monotonic()
                if isinstance(image, np.ndarray):
                    frame = cv2.resize(image, (wide, tall), interpolation=cv2.INTER_AREA)
                else:
                    frame = image.to_ndarray(format="bgr24", width=wide, height=tall)
                self._count_read(pushed, age, time.monotonic() - started)
        if frame is None:
            frame = np.zeros((cfg.height, cfg.width, 3), np.uint8)
        else:
            frame = rotate(frame, cfg.rotation)
            # Aged up to the stamp archive_and_finish takes, so a frame read
            # twice gets one stamp, whatever its conversion took.
            age += time.monotonic() - started
        self.measured_capture_age = age
        return {name: self.archive_and_finish(name, frame, cfg)}

    def _warn(self, kind: str, message: str) -> None:
        now = time.monotonic()
        if now - self._warned_at.get(kind, -math.inf) > WARN_EVERY_S:
            self._warned_at[kind] = now
            logger.warning(message)

    def _count_read(self, pushed: int, age: float, convert_s: float) -> None:
        """Counts a read of the ``pushed``-th frame, and every report_every_s logs the camera's rates."""
        if not self.cfg.report_every_s:
            return
        rates = self._rates
        rates.reads += 1
        rates.convert_s += convert_s
        if pushed != self._last_pushed:
            self._last_pushed = pushed
            rates.new += 1
        rates.ages.append(age)
        span = time.monotonic() - rates.since
        if span < self.cfg.report_every_s:
            return
        ages_ms = np.array(rates.ages) * 1e3
        logger.info(
            f"D1 camera stats {self.port} received_per_s={rates.received / span:.1f}"
            f" decoded_per_s={rates.decoded / span:.1f}"
            f" reads_per_s={rates.reads / span:.1f} new_per_s={rates.new / span:.1f}"
            f" age_ms_mean={ages_ms.mean():.0f} age_ms_max={ages_ms.max():.0f}"
            f" convert_ms_mean={1e3 * rates.convert_s / rates.reads:.1f}"
            f" reopens={rates.reopens} errors={rates.errors}"
        )
        self._rates = _Rates()

    def is_calibrated(self) -> bool:
        return True


class D1Camera(Camera):
    bus_class = D1CameraBus

    rgb_image = ImageData()


class D1CameraConfig(ModuleConfig):
    calibration_file: str | None = None
    sensors: dict[str, D1CameraSensorConfig] = {}


class D1CameraModule(Module):
    """The D1's head camera: the dog's RTSP stream, a webcam or black, by its sensor's ``port``."""

    kind: str = "camera"

    config_class = D1CameraConfig

    camera = D1Camera()

    def control_step(self):
        """Sensor-only: frames are published by ``update_observations``."""
