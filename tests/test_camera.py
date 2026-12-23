"""The D1 camera bus decodes a stream in the background, serves its newest frame, and never stops the robot."""

import logging
import os
import threading
import time
import types

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
av = pytest.importorskip("av")

from solarian.core.data import ImageData
from solarian.core.execution import ExecutionMode

from solarian_agibot_d1 import camera
from solarian_agibot_d1.camera import D1CameraBus, D1CameraModule, D1CameraSensorConfig
from solarian_agibot_d1.transport import HOST_ENV

#: BGR red, as the stream's picture.
RED = (0, 0, 255)


def camera_bus(port="rtsp", rotation=0, width=320, height=180, stale_s=1.0, report_every_s=0.0):
    cfg = types.SimpleNamespace(
        rotation=rotation, width=width, height=height, color_mode="bgr", archive_width=None, archive_height=None,
        resize_width=None, resize_height=None, rtsp_port=8554, rtsp_path="test", stale_s=stale_s,
        report_every_s=report_every_s,
    )
    return D1CameraBus(port, {"camera": types.SimpleNamespace(cfg=cfg)})


@pytest.fixture
def stream(tmp_path):
    """An H.264 file of 640x360 red frames, the way the dog's mediamtx serves its stream, at a smaller size."""
    path = tmp_path / "stream.mp4"
    with av.open(str(path), "w") as container:
        # Like a live camera's encoder: no B-frames, which the decoder would hold to reorder.
        video = container.add_stream("libx264", rate=30, options={"tune": "zerolatency"})
        video.width, video.height, video.pix_fmt = 640, 360, "yuv420p"
        picture = np.zeros((360, 640, 3), np.uint8)
        picture[:] = RED
        for _ in range(15):
            for packet in video.encode(av.VideoFrame.from_ndarray(picture, format="bgr24")):
                container.mux(packet)
        for packet in video.encode():
            container.mux(packet)
    return str(path)


def from_file(monkeypatch, bus, path):
    monkeypatch.setattr(bus, "url", lambda: path)
    return bus


def wait_for(condition, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.mark.parametrize("port", ["", "rtsp:x", "webcam", "webcam:", "ros2:front", "udp"])
def test_a_port_is_rtsp_webcam_with_an_index_or_fake(port):
    with pytest.raises(ValueError, match="rtsp, webcam:<index> or fake"):
        camera_bus(port)


def test_the_rtsp_url_comes_from_the_environment_and_needs_it(monkeypatch):
    monkeypatch.delenv(HOST_ENV, raising=False)
    bus = camera_bus()
    with pytest.raises(RuntimeError, match=HOST_ENV):
        bus.connect()
    assert not bus.is_connected and bus._thread is None
    monkeypatch.setenv(HOST_ENV, "dog.local")
    assert bus.url() == "rtsp://dog.local:8554/test"


@pytest.mark.parametrize("rotation,shape", [(0, (180, 320, 3)), (90, (180, 320, 3))])
def test_fake_reads_black_frames_of_the_configured_size(rotation, shape):
    bus = camera_bus("fake", rotation=rotation)
    bus.connect()
    frame = bus.read(ImageData, ["camera"])["camera"]
    assert frame.shape == shape and not frame.any()
    assert bus._thread is None
    bus.disconnect()


def test_a_stream_is_decoded_in_the_background_and_shrunk_on_read(monkeypatch, stream):
    bus = from_file(monkeypatch, camera_bus(), stream)
    bus.connect()
    try:
        wait_for(lambda: bus.latest.pushed > 0)
        frame = bus.read(ImageData, ["camera"])["camera"]
        assert frame.shape == (180, 320, 3)
        assert np.abs(frame.mean(axis=(0, 1)) - RED).max() < 10
        assert 0 <= bus.measured_capture_age < 1.0
    finally:
        bus.disconnect()
    assert bus._thread is None and not bus.is_connected


def test_a_stream_that_ends_turns_black_with_a_warning_and_is_opened_again(monkeypatch, stream, caplog):
    monkeypatch.setattr(camera, "REOPEN_FIRST_S", 0.05)
    bus = from_file(monkeypatch, camera_bus(stale_s=0.2), stream)
    bus.connect()
    try:
        # The file ends at once, and gave frames, so it is opened again at once.
        wait_for(lambda: bus._rates.reopens >= 3 and bus.latest.pushed > 30)
        # Then the source goes away: its newest frame goes stale.
        os.remove(stream)
        wait_for(lambda: time.monotonic() - bus.latest._frame_at > 0.3)
        with caplog.at_level(logging.WARNING, logger=camera.__name__):
            frame = bus.read(ImageData, ["camera"])["camera"]
        assert not frame.any()
        assert "the hand signs and the open palm see nothing" in caplog.text
    finally:
        bus.disconnect()


def test_a_source_that_never_opens_gives_black_and_waits_for_a_frame_only_once(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(camera, "FIRST_FRAME_TIMEOUT_S", 0.2)
    monkeypatch.setattr(camera, "REOPEN_FIRST_S", 0.05)
    bus = from_file(monkeypatch, camera_bus(), str(tmp_path / "missing.mp4"))
    bus.connect()
    try:
        with caplog.at_level(logging.WARNING, logger=camera.__name__):
            started = time.monotonic()
            first = bus.read(ImageData, ["camera"])["camera"]
            waited = time.monotonic() - started
            started = time.monotonic()
            later = [bus.read(ImageData, ["camera"])["camera"] for _ in range(5)]
            after = time.monotonic() - started
        assert waited >= 0.2 and after < 0.1
        assert not first.any() and not any(f.any() for f in later)
        assert caplog.text.count("sending black frames") == 1  # at most every WARN_EVERY_S
        wait_for(lambda: bus._rates.reopens >= 1 and bus._rates.errors >= 2)
    finally:
        bus.disconnect()


def test_without_reports_no_stats_are_kept():
    bus = camera_bus(report_every_s=0.0)
    bus.latest.push(np.zeros((360, 640, 3), np.uint8))
    for _ in range(50):
        bus.read(ImageData, ["camera"])
    assert bus._rates.reads == 0 and bus._rates.ages == []


def test_reading_faster_than_the_stream_counts_each_new_frame_once(caplog):
    bus = camera_bus(report_every_s=3600.0)
    bus.latest.push(np.zeros((360, 640, 3), np.uint8))
    bus.read(ImageData, ["camera"])
    bus.read(ImageData, ["camera"])
    assert (bus._rates.reads, bus._rates.new) == (2, 1)
    bus.latest.push(np.zeros((360, 640, 3), np.uint8))
    bus.read(ImageData, ["camera"])
    assert (bus._rates.reads, bus._rates.new) == (3, 2)
    bus._rates.since -= 3600.0
    with caplog.at_level(logging.INFO, logger=camera.__name__):
        bus.read(ImageData, ["camera"])
    assert "D1 camera stats rtsp" in caplog.text and bus._rates.reads == 0


def test_a_frame_read_again_keeps_its_stamp_and_a_new_one_moves_it_on():
    from solarian_hand_signs.skill import SAME_FRAME_S

    bus = camera_bus(width=640, height=360)
    bus.latest.push(np.zeros((1080, 1920, 3), np.uint8))
    stamps = []
    for _ in range(3):
        bus.read(ImageData, ["camera"])
        stamps.append(bus.capture_timestamps["camera"])
        time.sleep(0.03)
    assert max(stamps) - min(stamps) < SAME_FRAME_S / 2
    bus.latest.push(np.zeros((1080, 1920, 3), np.uint8))
    bus.read(ImageData, ["camera"])
    assert bus.capture_timestamps["camera"] - stamps[-1] > 0.05


def test_the_decoder_gives_each_frame_as_its_packet_goes_in(stream):
    # Frame threading would hold back a frame per thread, unseen in the frame's age.
    with av.open(stream) as container:
        video = container.streams.video[0]
        camera.low_delay(video)
        assert video.codec_context.thread_type.name == "SLICE" and video.codec_context.flags & av.codec.context.Flags.low_delay
        lags = []
        held = 0
        for packet in container.demux(video):
            if packet.size == 0:
                break
            held += 1
            for _ in packet.decode():
                lags.append(held - 1)
                held -= 1
    assert lags and max(lags) == 0


def scripted_reader(monkeypatch, bus, sessions):
    """Runs _read_forever over ``sessions``, (frames, s) each opening gives before it fails; returns the pauses."""
    pauses, clock = [], [1000.0]
    script = iter(sessions)
    monkeypatch.setattr(camera, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))

    def session(target, stop):
        frames, seconds = next(script)
        for _ in range(frames):
            bus.latest.push(np.zeros((4, 4, 3), np.uint8))
        clock[0] += seconds
        raise ConnectionError("the stream ended")

    stop = threading.Event()

    def wait(pause):
        pauses.append(pause)
        return len(pauses) == len(sessions)

    monkeypatch.setattr(bus, "_decode_stream", session)
    monkeypatch.setattr(stop, "wait", wait)
    bus._read_forever("rtsp://unused", stop)
    return pauses


def test_a_source_that_streamed_is_opened_again_soon_and_failures_in_a_row_wait_longer(monkeypatch):
    sessions = [(150, 5.0), (0, 3.0), (0, 3.0), (0, 3.0), (0, 3.0), (90, 60.0), (0, 3.0), (300, 10.0)]
    assert scripted_reader(monkeypatch, camera_bus(), sessions) == [0.2, 1.0, 2.0, 4.0, 5.0, 0.2, 1.0, 0.2]


def test_a_source_that_gives_a_frame_and_drops_is_not_opened_again_at_once(monkeypatch):
    # A mediamtx that sends a keyframe then drops the reader: no session storm against the dog.
    assert scripted_reader(monkeypatch, camera_bus(), [(1, 0.5)] * 5) == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_a_reader_still_opening_after_disconnect_is_not_revived_by_a_connect(monkeypatch, caplog):
    monkeypatch.setenv(HOST_ENV, "dog.local")
    monkeypatch.setattr(camera, "JOIN_S", 0.05)
    release = threading.Event()
    opened = []

    def slow_open(*args, **kwargs):
        opened.append(threading.current_thread())
        release.wait(5.0)
        raise ConnectionError("refused")

    monkeypatch.setattr(av, "open", slow_open)
    bus = camera_bus()
    bus.connect()
    wait_for(lambda: len(opened) == 1)
    with caplog.at_level(logging.WARNING, logger=camera.__name__):
        bus.disconnect()
    assert "still opening the source" in caplog.text
    old = opened[0]
    bus.connect()
    wait_for(lambda: len(opened) == 2)
    release.set()
    old.join(2.0)
    try:
        assert not old.is_alive()
        assert [t for t in threading.enumerate() if t.name == "d1-camera-rtsp"] == [bus._thread]
    finally:
        bus.disconnect()


def test_packets_that_decode_to_no_frame_reopen_the_source(monkeypatch):
    monkeypatch.setattr(camera, "NO_FRAME_S", 0.05)

    class Silent:
        streams = types.SimpleNamespace(video=[types.SimpleNamespace(codec_context=types.SimpleNamespace(thread_type=None, flags=0))])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def demux(self, stream):
            while True:
                time.sleep(0.01)
                yield types.SimpleNamespace(decode=lambda: [])

    monkeypatch.setattr(av, "open", lambda *args, **kwargs: Silent())
    bus = camera_bus()
    with pytest.raises(ConnectionError, match="no frame"):
        bus._decode_stream("rtsp://unused", threading.Event())
    assert bus._rates.received >= 2 and bus._rates.decoded == 0
    # And the reader set its decoder to low delay.
    video = Silent.streams.video[0]
    assert video.codec_context.thread_type == "SLICE" and video.codec_context.flags & av.codec.context.Flags.low_delay


def test_a_webcam_frame_is_resized_on_read():
    bus = camera_bus("webcam:0")
    assert bus.webcam_index == 0
    bus.latest.push(np.full((480, 640, 3), 200, np.uint8))
    frame = bus.read(ImageData, ["camera"])["camera"]
    assert frame.shape == (180, 320, 3) and int(frame[0, 0, 0]) == 200


def test_the_module_is_a_process_of_its_own_and_its_config_has_the_rtsp_fields():
    assert D1CameraModule.execution_mode == ExecutionMode.PROCESS
    assert D1CameraModule.kind == "camera"
    assert D1CameraSensorConfig.model_fields["rtsp_port"].default == 8554
    assert D1CameraSensorConfig.model_fields["rtsp_path"].default == "test"
