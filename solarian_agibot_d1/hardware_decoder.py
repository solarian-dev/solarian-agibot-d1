"""H.264 decoding on the D1's own computer, an RK3588, in hardware.

``mppvideodec``, Rockchip's GStreamer element, decodes the stream and has the
chip shrink each picture and turn it into BGR. Measured on the dog, its
1920x1080 stream at 30 fps read at 640x360 ten times a second: 15% of a core,
against 45% with PyAV decoding and converting in software, and frames about
20 ms older.

It needs GStreamer with Rockchip's plugin and its Python bindings (``gi``),
which the dog's Ubuntu has. Anywhere else :class:`HardwareDecoder` raises
:class:`DecoderUnavailable` and the camera decodes in software.
"""

from __future__ import annotations

import atexit
import sys
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

import numpy as np

#: Where Debian and Ubuntu keep the system Python's ``gi``, which a virtual environment hides.
SYSTEM_PACKAGES = "/usr/lib/python3/dist-packages"
ELEMENTS = ("appsrc", "h264parse", "mppvideodec", "appsink")
#: One access unit per buffer, and only the newest picture kept.
PIPELINE = (
    "appsrc name=src is-live=false format=time "
    "caps=video/x-h264,stream-format=byte-stream,alignment=au "
    "! h264parse ! mppvideodec format=BGR width={width} height={height} "
    "! appsink name=sink sync=false max-buffers=1 drop=true emit-signals=true"
)
#: Bytes waiting for the decoder at which it counts as stuck: 2 s at the 4 Mbit/s it was measured with.
MAX_BACKLOG_BYTES = 1_000_000
#: Pictures whose arrival time is remembered while they are being decoded.
MAX_PENDING = 64
#: H.264 NAL unit type of a sequence parameter set.
SPS = 7


class DecoderUnavailable(RuntimeError):
    """This computer or this stream cannot use the hardware decoder; the message says why."""


def load_gst() -> tuple[Any, Any]:
    """The ``Gst`` and ``GstVideo`` bindings, the system's when this environment has none."""
    try:
        try:
            import gi
        except ImportError:
            # Only while gi loads, and last: nothing else may come from there.
            sys.path.append(SYSTEM_PACKAGES)
            try:
                import gi
            finally:
                sys.path.remove(SYSTEM_PACKAGES)
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
    except (ImportError, ValueError) as error:
        raise DecoderUnavailable(f"no GStreamer for Python ({error})") from error
    Gst.init(None)
    missing = [name for name in ELEMENTS if Gst.ElementFactory.find(name) is None]
    if missing:
        raise DecoderUnavailable(f"GStreamer has no {', '.join(missing)}")
    return Gst, GstVideo


def has_sps(access_unit: bytes) -> bool:
    """Whether the Annex-B ``access_unit`` carries its sequence parameter set."""
    at = access_unit.find(b"\x00\x00\x01")
    while 0 <= at < len(access_unit) - 3:
        if access_unit[at + 3] & 0x1F == SPS:
            return True
        at = access_unit.find(b"\x00\x00\x01", at + 3)
    return False


class HardwareDecoder:
    """Decodes access units pushed in order; each picture goes to ``on_frame(bgr, arrived)``.

    ``on_frame`` runs on a GStreamer thread, with an array of its own of
    ``height`` x ``width`` x 3 and the monotonic time its packet arrived.
    ``extradata`` is the stream's parameter sets, for a stream whose
    keyframes do not repeat them.
    """

    def __init__(self, width: int, height: int, extradata: bytes | None, on_frame: Callable[[np.ndarray, float], None]):
        self._extradata = bytes(extradata or b"")
        if self._extradata[:1] == b"\x01":
            raise DecoderUnavailable("the stream is not Annex-B")
        self._gst, self._video = load_gst()
        self._size = (width, height)
        self._on_frame = on_frame
        self._lock = threading.Lock()
        #: pts -> when that packet arrived.
        self._arrived: OrderedDict[int, float] = OrderedDict()
        self._error: Exception | None = None
        #: Whether a keyframe went in: nothing before it can be decoded.
        self.started = False
        self._pipeline = self._gst.parse_launch(PIPELINE.format(width=width, height=height))
        self._src = self._pipeline.get_by_name("src")
        self._pipeline.get_by_name("sink").connect("new-sample", self._new_sample)
        # GStreamer's threads must not call into an interpreter that is ending.
        atexit.register(self.close)
        self._pipeline.set_state(self._gst.State.PLAYING)

    def push(self, access_unit: bytes, keyframe: bool, arrived: float) -> None:
        """Queues ``access_unit``. Raises RuntimeError once the decoder has failed."""
        failure = self._pipeline.get_bus().pop_filtered(self._gst.MessageType.ERROR)
        if failure is not None:
            raise RuntimeError(f"mppvideodec failed: {failure.parse_error()[0].message}")
        if self._error is not None:
            raise RuntimeError(f"mppvideodec failed: {self._error}") from self._error
        if not self.started:
            if not keyframe:
                return
            self.started = True
        if self._src.get_property("current-level-bytes") > MAX_BACKLOG_BYTES:
            raise RuntimeError("mppvideodec stopped taking packets")
        if keyframe and self._extradata and not has_sps(access_unit):
            access_unit = self._extradata + access_unit
        buffer = self._gst.Buffer.new_wrapped(access_unit)
        buffer.pts = int(arrived * 1e9)
        with self._lock:
            self._arrived[buffer.pts] = arrived
            while len(self._arrived) > MAX_PENDING:
                self._arrived.popitem(last=False)
        self._src.emit("push-buffer", buffer)

    def _new_sample(self, sink: Any) -> Any:
        try:
            sample = sink.emit("pull-sample")
            if sample is not None:
                with self._lock:
                    arrived = self._arrived.pop(sample.get_buffer().pts, None)
                self._on_frame(self._picture(sample), time.monotonic() if arrived is None else arrived)
        except Exception as error:  # noqa: BLE001 - PyGObject would only print it; push raises it
            self._error = error
        return self._gst.FlowReturn.OK

    def _picture(self, sample: Any) -> np.ndarray:
        buffer, caps = sample.get_buffer(), sample.get_caps().get_structure(0)
        width, height = caps.get_value("width"), caps.get_value("height")
        if (width, height) != self._size or caps.get_value("format") != "BGR":
            raise RuntimeError(f"it gave {width}x{height} {caps.get_value('format')}, not {self._size} BGR")
        meta = self._video.buffer_get_video_meta(buffer)
        stride = meta.stride[0] if meta is not None else buffer.get_size() // height
        ok, info = buffer.map(self._gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("its buffer could not be mapped")
        try:
            rows = np.frombuffer(info.data, np.uint8, count=stride * height).reshape(height, stride)
            # Copied: the decoder reuses its buffer.
            return rows[:, : 3 * width].reshape(height, width, 3).copy()
        finally:
            buffer.unmap(info)

    def close(self) -> None:
        atexit.unregister(self.close)
        self._pipeline.set_state(self._gst.State.NULL)
