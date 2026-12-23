import logging
import math
import re
import threading
import time

import numpy as np
import pytest

from solarian_agibot_d1.common.bridge import (
    BridgeRegistry,
    CycleTiming,
    PeriodicBridge,
    TwistStream,
    integrate_odometry,
    smooth_toward,
)

# The X2's numbers.
PERIOD_S = 0.02
MAX_JOINT_SPEED = 2.0
SMOOTHING_S = 0.04
TWIST_TIMEOUT_S = 0.3
STOP_STREAM_S = 1.0


# ---- PeriodicBridge -----------------------------------------------------------
class Counting(PeriodicBridge):
    period_s = 0.005
    thread_name = "test-bridge"

    def __init__(self, fail_every=0):
        super().__init__()
        self.steps: list[float] = []
        self.fail_every = fail_every

    def step(self, now):
        self.steps.append(now)
        if self.fail_every and len(self.steps) % self.fail_every == 0:
            raise ValueError("bad cycle")


def wait_for(condition, timeout=2.0):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        time.sleep(0.005)
    assert condition()


def test_the_bridge_steps_on_its_own_thread_until_stopped():
    bridge = Counting()
    bridge.start()
    wait_for(lambda: len(bridge.steps) >= 5)
    assert bridge._thread.name == "test-bridge" and bridge._thread.daemon

    bridge.stop()
    assert not bridge._thread.is_alive()
    count = len(bridge.steps)
    time.sleep(0.03)
    assert len(bridge.steps) == count
    assert all(b > a for a, b in zip(bridge.steps, bridge.steps[1:]))


def test_a_failing_cycle_does_not_end_the_stream(caplog):
    bridge = Counting(fail_every=2)
    with caplog.at_level(logging.ERROR):
        bridge.start()
        wait_for(lambda: len(bridge.steps) >= 6)
        bridge.stop()
    assert "test-bridge cycle failed" in caplog.text


def test_a_warning_is_throttled_per_key(caplog):
    bridge = Counting()
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            bridge.warn("mode", "not standing")
        bridge.warn("head", "head waits")
    assert [r.getMessage() for r in caplog.records] == ["not standing", "head waits"]


# ---- CycleTiming and the loop's schedule --------------------------------------
# The line the project's analysis parses (log_formats A and B).
TIMING_LINE = re.compile(
    r"^(?P<name>\S+) timing span_s=(?P<span_s>[\d.]+) cycles=(?P<cycles>\d+) skipped=(?P<skipped>\d+)"
    r" late_ms_p50=(?P<p50>[\d.]+) late_ms_p99=(?P<p99>[\d.]+) late_ms_max=(?P<late_max>[\d.]+)"
    r" over_25ms=(?P<over25>\d+) over_40ms=(?P<over40>\d+) gap_ms_max=(?P<gap_max>[\d.]+)"
    r" step_ms_max=(?P<step_max>[\d.]+) sends=(?P<sends>\d+) send_gap_ms_max=(?P<send_gap_max>[\d.]+)$"
)
GAP_LINE = re.compile(
    r"^(?P<name>\S+) gap gap_ms=(?P<gap>[\d.]+) late_ms=(?P<late>[\d.]+) skipped=(?P<skipped>\d+) moving=(?P<moving>[01])$"
)


def test_cycle_timing_reports_its_window_exactly():
    timing = CycleTiming(0.02, 1.0, "test-bridge")
    lates = [0.001 * (i % 10) for i in range(48)] + [0.030, 0.045]
    for i, late in enumerate(lates):
        gap = timing.woke(i * 0.02, i * 0.02 + late)
        assert gap == (0.0 if i == 0 else pytest.approx(0.02 + late - lates[i - 1]))
    timing.stepped(0.0006)
    timing.stepped(0.0021)
    timing.skipped(3)
    timing.sent(0.100, moving=True)
    timing.sent(0.124, moving=False)  # 24 ms after a nonzero one
    timing.sent(0.500, moving=False)  # after a zero: not a gap
    timing.sent(0.600, moving=True)
    timing.sent(0.610, moving=True)
    assert timing.report(0.999) is None
    line = timing.report(1.0)
    match = TIMING_LINE.match(line)
    assert match, line
    p50, p99 = np.percentile(np.array(lates) * 1e3, [50, 99])
    gap_max = max(0.02 + b - a for a, b in zip(lates, lates[1:]))
    assert match.groupdict() == {
        "name": "test-bridge", "span_s": "1.00", "cycles": "50", "skipped": "3",
        "p50": f"{p50:.1f}", "p99": f"{p99:.1f}", "late_max": "45.0", "over25": "2", "over40": "1",
        "gap_max": f"{gap_max * 1e3:.1f}", "step_max": "2.1", "sends": "5", "send_gap_max": "24.0",
    }
    # The next window starts empty.
    assert timing.report(1.5) is None
    timing.woke(1.6, 1.6)
    assert TIMING_LINE.match(timing.report(2.0)).group("cycles", "skipped", "sends") == ("1", "0", "0")


def test_cycle_timing_never_grows_its_array():
    timing = CycleTiming(0.02, 1.0, "test-bridge")
    late = timing._late
    for i in range(20 * late.size):
        timing.woke(i * 0.02, i * 0.02 + 0.001)
    assert timing._late is late and timing._late.size == math.ceil(1.0 / 0.02) + 64
    assert TIMING_LINE.match(timing.report(20 * late.size * 0.02)).group("cycles") == str(20 * late.size)


def test_cycle_timing_reports_nothing_before_its_span_or_at_zero():
    timing = CycleTiming(0.02, 2.0, "test-bridge")
    assert timing.report(0.0) is None
    timing.woke(0.0, 0.0)
    assert timing.report(1.99) is None
    assert timing.report(2.0) is not None
    off = CycleTiming(0.02, 0.0, "test-bridge")
    for i in range(500):
        off.woke(i * 0.02, i * 0.02)
        assert off.report(i * 0.02) is None


def test_cycle_timing_takes_a_new_span_at_the_next_report():
    timing = CycleTiming(0.02, 0.0, "test-bridge")
    timing.woke(0.0, 0.0)
    timing.report_every_s = 1.0
    assert timing.report(0.5) is None  # the new window starts here
    assert timing._late.size == math.ceil(1.0 / 0.02) + 64
    timing.woke(0.52, 0.52)
    assert timing.report(1.4) is None
    assert TIMING_LINE.match(timing.report(1.5)).group("span_s", "cycles") == ("1.00", "1")


def test_a_send_gap_counts_only_after_a_moving_send():
    timing = CycleTiming(0.02, 1.0, "test-bridge")
    timing.woke(0.0, 0.0)
    timing.sent(0.0, moving=False)
    timing.sent(0.9, moving=False)
    assert TIMING_LINE.match(timing.report(1.0)).group("sends", "send_gap_max") == ("2", "0.0")
    timing.sent(1.1, moving=True)
    assert TIMING_LINE.match(timing.report(2.0)).group("send_gap_max") == "0.0"
    # Counted in the window of the later send.
    timing.sent(2.3, moving=False)
    assert TIMING_LINE.match(timing.report(3.0)).group("sends", "send_gap_max") == ("1", "1200.0")


class Stalling(PeriodicBridge):
    """Its fourth cycle blocks for 0.25 s."""

    period_s = 0.02
    thread_name = "test-bridge"
    gap_warn_s = 0.15

    def __init__(self, report_every_s):
        self.report_every_s = report_every_s
        super().__init__()
        self.steps: list[float] = []
        self.stall_ended: float | None = None

    def step(self, now):
        self.steps.append(now)
        if len(self.steps) == 4:
            self.timing.sent(now, moving=True)
            time.sleep(0.25)
            self.stall_ended = time.monotonic()


def timing_lines(caplog):
    return [TIMING_LINE.match(r.getMessage()) for r in caplog.records if " timing " in r.getMessage()]


def test_a_stall_is_warned_about_and_its_slots_are_dropped_not_run_in_a_burst(caplog):
    bridge = Stalling(report_every_s=1.0)
    with caplog.at_level(logging.INFO, logger="solarian_agibot_d1.common.bridge"):
        bridge.start()
        wait_for(lambda: timing_lines(caplog), timeout=2.0)
        bridge.stop()
    gaps = [GAP_LINE.match(r.getMessage()) for r in caplog.records if r.levelno == logging.WARNING]
    assert len(gaps) == 1 and gaps[0], caplog.text
    assert gaps[0]["name"] == "test-bridge" and float(gaps[0]["gap"]) >= 250.0 and gaps[0]["moving"] == "1"
    after = [t for t in bridge.steps if bridge.stall_ended < t <= bridge.stall_ended + 0.1]
    assert 3 <= len(after) <= 12, after
    line = timing_lines(caplog)[0]
    assert line and int(line["skipped"]) >= 10 and float(line["step_max"]) >= 250.0


def test_no_timing_line_at_zero(caplog):
    bridge = Stalling(report_every_s=0.0)
    bridge.steps = [0.0] * 4  # no stall
    with caplog.at_level(logging.INFO, logger="solarian_agibot_d1.common.bridge"):
        bridge.start()
        time.sleep(0.3)
        bridge.stop()
    assert len(bridge.steps) > 10
    assert not timing_lines(caplog)


def test_a_timing_line_comes_every_report_every_s(caplog):
    bridge = Stalling(report_every_s=1.0)
    bridge.steps = [0.0] * 4  # no stall
    with caplog.at_level(logging.INFO, logger="solarian_agibot_d1.common.bridge"):
        started = time.monotonic()
        bridge.start()
        wait_for(lambda: timing_lines(caplog), timeout=1.5)
        elapsed = time.monotonic() - started
        bridge.stop()
    assert 0.95 <= elapsed <= 1.15
    line = timing_lines(caplog)[0]
    assert line and line["name"] == "test-bridge" and line["skipped"] == "0"
    assert 45 <= int(line["cycles"]) <= 52


# ---- BridgeRegistry -----------------------------------------------------------
class FakeBridge:
    def __init__(self, transport_name, fail=False):
        self.transport_name = transport_name
        self.fail = fail
        self.opened = 0
        self.closed = 0

    def open(self):
        if self.fail:
            raise ConnectionError("no robot")
        self.opened += 1

    def close(self):
        self.closed += 1


@pytest.fixture
def made():
    return []


@pytest.fixture
def registry(tmp_path, made):
    def make(name):
        made.append(FakeBridge(name))
        return made[-1]

    return BridgeRegistry("A3", make, str(tmp_path / "a3.lock"))


def test_every_attach_shares_one_bridge_closed_on_the_last_detach(registry, made):
    first = registry.attach("ros2")
    assert registry.attach("ros2") is first
    assert len(made) == 1 and first.opened == 1

    registry.detach("ros2")
    assert first.closed == 0
    registry.detach("ros2")
    assert first.closed == 1

    assert registry.attach("ros2") is not first, "a fresh bridge after the last detach"


def test_a_second_registry_on_the_same_lock_is_refused(registry, tmp_path):
    registry.attach("ros2")
    other = BridgeRegistry("A3", FakeBridge, str(tmp_path / "a3.lock"))

    with pytest.raises(RuntimeError, match="already commands the A3") as refused:
        other.attach("ros2")
    assert "run as threads" in str(refused.value)

    registry.detach("ros2")
    other.attach("ros2")
    other.detach("ros2")


def test_a_forked_child_does_not_keep_the_robot_locked(registry, tmp_path):
    import os
    import time

    registry.attach("ros2")
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child
        os.close(read)
        os.write(write, b"1")
        time.sleep(2.0)
        os._exit(0)
    try:
        os.close(write)
        assert os.read(read, 1) == b"1"
        registry.detach("ros2")
        other = BridgeRegistry("A3", FakeBridge, str(tmp_path / "a3.lock"))
        other.attach("ros2")  # the child is still alive
        other.detach("ros2")
    finally:
        os.close(read)
        os.kill(pid, 9)
        os.waitpid(pid, 0)


def test_the_lock_is_released_when_the_bridge_does_not_open(tmp_path):
    lock = str(tmp_path / "a3.lock")
    failing = BridgeRegistry("A3", lambda name: FakeBridge(name, fail=True), lock)

    with pytest.raises(ConnectionError):
        failing.attach("ros2")

    working = BridgeRegistry("A3", FakeBridge, lock)
    working.attach("ros2")
    working.detach("ros2")


def test_the_lock_is_released_when_the_bridge_cannot_be_made(tmp_path):
    lock = str(tmp_path / "a3.lock")

    def make(name):
        raise ImportError("no rclpy")

    with pytest.raises(ImportError):
        BridgeRegistry("A3", make, lock).attach("ros2")

    working = BridgeRegistry("A3", FakeBridge, lock)
    working.attach("ros2")
    working.detach("ros2")


def test_a_failing_unlocked_attach_keeps_the_robot_locked(tmp_path):
    lock = str(tmp_path / "a3.lock")
    registry = BridgeRegistry("A3", lambda name: FakeBridge(name, fail=name == "fake"), lock)
    registry.attach("ros2")

    with pytest.raises(ConnectionError):
        registry.attach("fake")

    with pytest.raises(RuntimeError, match="already commands the A3"):
        BridgeRegistry("A3", FakeBridge, lock).attach("ros2")
    registry.detach("ros2")


def test_two_locked_transports_share_one_lock_until_both_detach(tmp_path):
    lock = str(tmp_path / "a3.lock")
    registry = BridgeRegistry("A3", FakeBridge, lock, frozenset({"ros2", "zenoh"}))
    other = BridgeRegistry("A3", FakeBridge, lock)
    registry.attach("ros2")
    registry.attach("zenoh")

    registry.detach("ros2")
    with pytest.raises(RuntimeError, match="already commands the A3"):
        other.attach("ros2")

    registry.detach("zenoh")
    other.attach("ros2")
    other.detach("ros2")


def test_one_process_commands_the_robot_over_one_transport_only(tmp_path):
    opened = []

    class Bridge:
        def __init__(self, name):
            self.name = name

        def open(self):
            opened.append(self.name)

        def close(self):
            pass

    registry = BridgeRegistry(
        "A3",
        Bridge,
        str(tmp_path / "lock"),
        locked_transports=frozenset({"ros2", "ros2_stamp0", "ros2_read_only"}),
        exclusive_transports=frozenset({"ros2", "ros2_stamp0"}),
    )
    registry.attach("ros2")
    registry.attach("ros2")
    registry.attach("ros2_read_only")
    with pytest.raises(RuntimeError, match="already commands the robot over 'ros2'.*a3_transport"):
        registry.attach("ros2_stamp0")
    assert opened == ["ros2", "ros2_read_only"]
    registry.detach("ros2")
    registry.detach("ros2")
    registry.attach("ros2_stamp0")
    assert opened[-1] == "ros2_stamp0"
    registry.detach("ros2_stamp0")
    registry.detach("ros2_read_only")


def test_an_unlocked_transport_takes_no_lock(registry, tmp_path):
    registry.attach("fake")
    other = BridgeRegistry("A3", FakeBridge, str(tmp_path / "a3.lock"))
    other.attach("fake")
    other.attach("ros2")
    other.detach("ros2")


# ---- smooth_toward ------------------------------------------------------------
def test_published_targets_converge_within_the_rate_limit():
    sent, target = np.array([-0.4, 0.0]), np.array([1.0, 0.0])
    path = [sent]
    for _ in range(round(2.0 / PERIOD_S)):
        path.append(smooth_toward(path[-1], target, PERIOD_S, SMOOTHING_S, MAX_JOINT_SPEED))

    first = np.array([p[0] for p in path])
    assert first[1] == pytest.approx(-0.4, abs=MAX_JOINT_SPEED * PERIOD_S)
    assert np.max(np.abs(np.diff(first))) <= MAX_JOINT_SPEED * PERIOD_S + 1e-9
    assert first[-1] == pytest.approx(1.0, abs=0.01)
    assert np.allclose([p[1] for p in path], 0.0), "a joint at its target stays"


def test_a_small_step_is_low_passed_not_jumped():
    sent = smooth_toward(np.zeros(1), np.array([0.01]), PERIOD_S, SMOOTHING_S, MAX_JOINT_SPEED)
    assert sent[0] == pytest.approx(0.01 * PERIOD_S / (SMOOTHING_S + PERIOD_S))


def test_no_time_no_move():
    sent = np.array([0.1, -0.2])
    assert np.array_equal(smooth_toward(sent, np.array([1.0, 1.0]), 0.0, SMOOTHING_S, MAX_JOINT_SPEED), sent)


# ---- integrate_odometry -------------------------------------------------------
def test_odometry_walks_straight_ahead():
    assert np.allclose(integrate_odometry(np.zeros(3), np.array([0.2, 0.0, 0.0]), 0.5), [0.1, 0.0, 0.0])


def test_odometry_is_in_the_odometry_frame_when_turned():
    pose = np.array([1.0, 2.0, math.pi / 2])
    # Facing +y: forward is +y, left is -x.
    assert np.allclose(integrate_odometry(pose, np.array([0.2, 0.1, 0.0]), 1.0), [0.9, 2.2, math.pi / 2])


def test_odometry_of_a_turning_walk():
    pose = np.zeros(3)
    for _ in range(50):
        pose = integrate_odometry(pose, np.array([0.2, 0.0, math.pi / 2]), PERIOD_S)
    x, y, yaw = pose
    assert yaw == pytest.approx(math.pi / 2, abs=0.05)
    assert math.hypot(x, y) == pytest.approx(0.2 * 2 / math.pi * math.sqrt(2), abs=0.02)


# ---- TwistStream --------------------------------------------------------------
@pytest.fixture
def stream():
    return TwistStream(TWIST_TIMEOUT_S, STOP_STREAM_S)


def run(stream, seconds, start=0.0):
    """Step as the bridge does; the cycles that publish, as (t, twist)."""
    t, sent = start, []
    for _ in range(round(seconds / PERIOD_S)):
        t += PERIOD_S
        twist, publish = stream.step(t)
        if publish:
            sent.append((t, tuple(twist)))
    return t, sent


def test_nothing_streams_before_a_twist(stream):
    _, sent = run(stream, 1.0)
    assert sent == [] and not stream.streamed


def test_the_twist_times_out_and_zeros_stream_for_a_while(stream):
    stream.set(0.2, 0.0, 0.3)
    t, sent = run(stream, 0.1)
    assert sent[-1][1] == (0.2, 0.0, 0.3)

    t, sent = run(stream, 0.5, t)
    assert sent[-1][1] == (0.0, 0.0, 0.0)
    last_walking = max(at for at, twist in sent if any(twist))
    assert last_walking == pytest.approx(PERIOD_S + TWIST_TIMEOUT_S, abs=PERIOD_S)

    t, sent = run(stream, STOP_STREAM_S + 0.5, t)
    assert sent and sent[-1][0] <= last_walking + STOP_STREAM_S + 1e-9
    _, sent = run(stream, 0.5, t)
    assert sent == [], "streaming ends after the stop"
    assert stream.streamed


def test_cancel_stops_streaming_at_once(stream):
    stream.set(0.2, 0.0, 0.0)
    t, _ = run(stream, 0.1)
    stream.cancel()
    _, sent = run(stream, 0.5, t)
    assert sent == [] and not stream.streamed


def test_a_twist_set_from_another_thread_is_stamped_at_the_next_step(stream):
    setter = threading.Thread(target=stream.set, args=(0.2, 0.0, 0.0))
    setter.start()
    setter.join()
    # Set long before, by the cycle's clock, it still lasts from the next step.
    twist, publish = stream.step(100.0)
    assert publish and tuple(twist) == (0.2, 0.0, 0.0)
    twist, _ = stream.step(100.0 + TWIST_TIMEOUT_S)
    assert tuple(twist) == (0.2, 0.0, 0.0)
    twist, publish = stream.step(100.0 + TWIST_TIMEOUT_S + PERIOD_S)
    assert publish and not np.any(twist)


def test_the_published_twist_is_a_copy(stream):
    stream.set(0.2, 0.0, 0.0)
    twist, _ = stream.step(0.0)
    twist[0] = 9.0
    assert stream.step(0.01)[0][0] == 0.2
