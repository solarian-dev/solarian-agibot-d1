import time

import pytest
from solarian.core.action import ActionType, ModuleAction
from solarian.core.execution import ExecutionMode
from solarian_agibot.action import AgibotAction
from solarian_agibot.event import AgibotEvent

import math

import numpy as np
from solarian.core.data import SpeedData

from solarian_agibot_d1.actions import D1Action
from solarian_agibot_d1.bridge import D1Bridge, REGISTRY
from solarian_agibot_d1.protocol import Cmd
from solarian_agibot_d1.transport import FakeTransport
from solarian_agibot_d1.bus import D1Bus
from solarian_agibot_d1.module import D1BaseConfig, D1BaseModule

from helpers import wait_for


def make_base():
    cfg = D1BaseModule.config_class(
        frequency=50.0,
        actuators={axis: {"id": i, "port": "fake:base"} for i, axis in enumerate(("x", "y", "yaw"))},
    )
    base = D1BaseModule(cfg, "base")
    base.connect()
    base.events = []
    base.emit = lambda event_type, **data: base.events.append((event_type, data))
    return base


@pytest.fixture
def base():
    base = make_base()
    yield base
    bus = base.module_bus.component_bus_by_port.get("fake:base")
    if bus is not None and bus.is_connected:
        base.disconnect()
    assert REGISTRY._bridges == {}


def take(base):
    bridge = base.bridge()
    wait_for(lambda: bridge.link_ok and bridge.stationary and bridge.firmware_ok)
    act(base, AgibotAction.RESUME_CONTROL)
    wait_for(lambda: bridge.can_command)
    return bridge


def act(base, action_type):
    return base._dispatch_action(ModuleAction(action_type=action_type), time.monotonic())


def test_the_base_is_a_thread_on_the_d1_bus(base):
    assert D1BaseModule.execution_mode == ExecutionMode.THREAD
    assert isinstance(base.bridge(), D1Bridge)
    assert isinstance(base.module_bus.component_bus_by_port["fake:base"], D1Bus)


def test_it_starts_under_the_remote_then_resume_hands_it_to_solarian(base):
    base.control_step()
    assert base.events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "remote"})]
    bridge = base.bridge()
    wait_for(lambda: bridge.link_ok and bridge.stationary and bridge.firmware_ok)
    assert act(base, AgibotAction.RESUME_CONTROL) is True
    wait_for(lambda: bridge.operator is None)
    base.control_step()
    base.control_step()
    assert base.events[1:] == [(AgibotEvent.CONTROL_RESUMED, {})]


def test_a_person_taking_it_back_is_reported_and_close_hands_it_back(base):
    bridge = base.bridge()
    wait_for(lambda: bridge.link_ok and bridge.stationary and bridge.firmware_ok)
    act(base, AgibotAction.RESUME_CONTROL)
    wait_for(lambda: bridge.operator is None)
    base.control_step()
    bridge.transport.dog.remote_app_takes_control()
    wait_for(lambda: bridge.operator == "remote")
    base.control_step()
    assert base.events[-1] == (AgibotEvent.OPERATOR_TOOK_OVER, {"by": "remote"})


def test_postures_reach_the_dog_with_control(base):
    bridge = base.bridge()
    dog = bridge.transport.dog
    wait_for(lambda: bridge.link_ok and bridge.stationary and bridge.firmware_ok)
    act(base, AgibotAction.RESUME_CONTROL)
    wait_for(lambda: bridge.can_command)
    assert act(base, D1Action.STAND_UP) is True
    assert dog.posture == "stand_up"
    assert act(base, D1Action.LIE_DOWN) is True
    assert dog.posture == "stand_down"


def test_a_posture_refused_is_reported_never_queued(base):
    from solarian_agibot_d1.events import D1Event

    bridge = base.bridge()
    dog = bridge.transport.dog
    wait_for(lambda: bridge.link_ok and bridge.stationary)
    # Under the remote: refused, reported, and the module keeps running.
    assert act(base, D1Action.STAND_UP) is True
    assert (D1Event.POSTURE_REFUSED, {"posture": "stand_up", "why": "remote"}) in base.events
    take(base)
    assert dog.posture == "stand_down"


def test_walking_reaches_the_dog_and_disconnect_hands_control_back(base):
    bridge = base.bridge()
    dog = bridge.transport.dog
    dog.posture = "stand_up"
    wait_for(lambda: bridge.link_ok and bridge.stationary and bridge.firmware_ok)
    act(base, AgibotAction.RESUME_CONTROL)
    wait_for(lambda: bridge.can_command)
    action = ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": 0.2, "vy": 0.0, "wz": 0.0})
    for _ in range(30):
        base._dispatch_action(action, time.monotonic())
        base.control_step()
        time.sleep(0.02)
    assert dog.velocity[0] > 0.05
    assert dog.violations == []


def test_disconnect_hands_control_back(base):
    bridge = take(base)
    transport = bridge.transport
    base.disconnect()
    assert transport.motions[-1] == (0.0, 0.0, 0.0)
    assert transport.cmds[-1] == Cmd.REMOTE_CONTROL
    assert transport.dog.right == 1


def test_a_twist_ramped_without_control_does_not_walk_the_dog_once_it_has_it(base):
    bridge = base.bridge()
    action = ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": 0.3, "vy": 0.0, "wz": 0.0})
    for _ in range(10):
        base._dispatch_action(action, time.monotonic())
        base.control_step()
    assert np.all(base.twist == 0.0)
    take(base)
    base.control_step()
    assert np.all(base.twist == 0.0)


def test_a_posture_stops_the_ramp_at_once(base):
    bridge = take(base)
    bridge.transport.dog.posture = "stand_up"
    wait_for(lambda: bridge.standing)
    action = ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": 0.3, "vy": 0.0, "wz": 0.0})
    for _ in range(10):
        base._dispatch_action(action, time.monotonic())
        base.control_step()
        time.sleep(0.02)
    assert base.twist[0] > 0.0
    act(base, D1Action.LIE_DOWN)
    assert np.all(base.twist == 0.0)


def test_world_rates_reach_the_bridge_as_a_body_twist(base):
    bridge = base.bridge()
    bridge.odometry[:] = (0.0, 0.0, math.pi / 2)
    bus = base.module_bus.component_bus_by_port["fake:base"]
    received = []
    bridge.set_twist = lambda *twist: received.append(twist)
    # Facing +y, a world +y rate is walking forward.
    bus.write({"x": SpeedData(value=0.0), "y": SpeedData(value=0.2), "yaw": SpeedData(value=0.1)})
    assert received[-1] == pytest.approx((0.2, 0.0, 0.1))


def test_a_read_only_robot_gets_nothing_from_the_module(monkeypatch):
    transports = []

    def read_only_bridge(name):
        transports.append(FakeTransport(read_only=True))
        return D1Bridge(transports[-1])

    monkeypatch.setattr(REGISTRY, "make_bridge", read_only_bridge)
    base = make_base()
    try:
        bridge = base.bridge()
        wait_for(lambda: bridge.link_ok)
        act(base, AgibotAction.RESUME_CONTROL)
        act(base, D1Action.STAND_UP)
        action = ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": 0.3})
        for _ in range(5):
            base._dispatch_action(action, time.monotonic())
            base.control_step()
    finally:
        base.disconnect()
    assert transports[0].cmds == [] and transports[0].motions == []
    assert transports[0].dog.received == [{"type": "heartbeat", "role": "sdk"}] * len(transports[0].dog.received)


def test_the_bridge_reports_its_timing_as_the_config_says():
    assert D1BaseModule.config_class is D1BaseConfig
    assert D1BaseConfig(frequency=50.0).bridge_report_every_s == 10.0
    assert D1BaseConfig(frequency=50.0, bridge_report_every_s=0).bridge_report_every_s == 0.0
    for wrong in (0.5, 61, -1):
        with pytest.raises(ValueError, match="bridge_report_every_s must be 0"):
            D1BaseConfig(frequency=50.0, bridge_report_every_s=wrong)
    cfg = D1BaseConfig(
        frequency=50.0, bridge_report_every_s=2.0,
        actuators={axis: {"id": i, "port": "fake:base"} for i, axis in enumerate(("x", "y", "yaw"))},
    )
    base = D1BaseModule(cfg, "base")
    base.connect()
    try:
        assert base.bridge().report_every_s == 2.0
    finally:
        base.disconnect()


def make_base_with_height():
    actuators = {axis: {"id": i, "port": "fake:base"} for i, axis in enumerate(("x", "y", "yaw"))}
    actuators["height"] = {"id": 3, "port": "fake:base", "mode": "range_0_100"}
    base = D1BaseModule(D1BaseModule.config_class(frequency=50.0, actuators=actuators), "base")
    base.connect()
    base.events = []
    base.emit = lambda event_type, **data: base.events.append((event_type, data))
    return base


def height(base):
    from solarian.core.data import PosData

    return base.read_sensors(PosData, ["height"])["height"]["value"]


def test_height_reads_how_far_the_dog_stands_and_a_write_to_it_is_dropped():
    from solarian.core.data import PosData

    base = make_base_with_height()
    try:
        bridge = take(base)
        wait_for(lambda: bridge.body_height is not None)
        assert height(base) == pytest.approx(0.0)  # it starts lying, like the real dog
        base.write_actuators({"height": PosData(value=100.0)})
        assert height(base) == pytest.approx(0.0)
        assert act(base, D1Action.STAND_UP) is True
        wait_for(lambda: height(base) == pytest.approx(100.0))
    finally:
        base.disconnect()


class SimBase:
    """A D1BaseModule as it runs under --sim: no bridge, its writes go to the world."""

    def __init__(self, monkeypatch):
        from solarian_agibot_d1 import module

        self.now = [10.0]
        monkeypatch.setattr(module.time, "monotonic", lambda: self.now[0])
        actuators = {axis: {"id": i, "port": "sim:base"} for i, axis in enumerate(("x", "y", "yaw", "height"))}
        self.base = D1BaseModule(D1BaseModule.config_class(frequency=50.0, actuators=actuators), "base")
        self.written = []
        self.base.bridge = lambda: None
        self.base.write_actuators = self.written.append
        self.base.read_sensors = lambda data_type, names: {name: {"value": 0.0} for name in names}

    def step(self, seconds=0.02):
        self.now[0] += seconds
        self.base.control_step()

    def heights(self):
        return [w["height"].value for w in self.written if "height" in w]

    def twists(self):
        return [tuple(w[a].value for a in ("x", "y", "yaw")) for w in self.written if "x" in w]


def test_in_sim_a_posture_moves_the_body_over_its_time_and_the_dog_walks_only_standing(monkeypatch):
    from solarian_agibot_d1.module import SIM_POSTURE_S

    sim = SimBase(monkeypatch)
    sim.step()
    assert sim.heights()[-1] == 100.0  # it starts standing in sim

    assert act(sim.base, D1Action.LIE_DOWN) is True
    for _ in range(int(SIM_POSTURE_S / 0.02 / 2)):
        sim.step()
    assert 30.0 < sim.heights()[-1] < 70.0
    for _ in range(int(SIM_POSTURE_S / 0.02)):
        sim.step()
    assert sim.heights()[-1] == 0.0
    assert all(a >= b for a, b in zip(sim.heights(), sim.heights()[1:]))

    # Lying, a twist does not walk it.
    sim.base._dispatch_action(ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": 0.3}), sim.now[0])
    for _ in range(10):
        sim.step()
    assert sim.twists()[-10:] == [(0.0, 0.0, 0.0)] * 10

    act(sim.base, D1Action.STAND_UP)
    for _ in range(int(SIM_POSTURE_S / 0.02) + 5):
        sim.step()
    assert sim.heights()[-1] == 100.0
    for _ in range(10):
        sim.base._dispatch_action(ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": 0.3}), sim.now[0])
        sim.step()
    assert sim.twists()[-1][0] > 0.0


def walk(base, steps=10, vx=0.3):
    action = ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": vx, "vy": 0.0, "wz": 0.0})
    for _ in range(steps):
        base._dispatch_action(action, time.monotonic())
        base.control_step()
        time.sleep(0.02)


def test_a_locked_dog_is_not_walked_until_it_stands_up(base, caplog):
    import logging

    from solarian_agibot_d1.events import D1Event

    bridge = base.bridge()
    dog = bridge.transport.dog
    dog.posture = "stand_up"
    take(base)
    wait_for(lambda: bridge.standing)
    assert act(base, D1Action.LOCK) is True
    assert dog.posture == "lock" and base.locked
    with caplog.at_level(logging.INFO, logger="module"):
        walk(base)
    assert np.all(base.twist == 0.0) and dog.velocity == [0.0, 0.0, 0.0]
    assert "locked" in caplog.text
    act(base, D1Action.STAND_UP)
    assert not base.locked
    walk(base, 30)
    assert dog.velocity[0] > 0.05
    # Lying it does not lock: refused and reported, and the base is not locked.
    wait_for(lambda: bridge.stationary)
    act(base, D1Action.LIE_DOWN)
    wait_for(lambda: not bridge.standing)
    act(base, D1Action.LOCK)
    assert (D1Event.POSTURE_REFUSED, {"posture": "lock", "why": "not standing"}) in base.events
    assert not base.locked and dog.posture == "stand_down"


def test_a_refused_stand_up_leaves_the_dog_locked(base):
    bridge = base.bridge()
    bridge.transport.dog.posture = "stand_up"
    take(base)
    wait_for(lambda: bridge.standing)
    act(base, D1Action.LOCK)
    bridge.transport.dog.remote_app_takes_control()
    wait_for(lambda: bridge.operator == "remote")
    act(base, D1Action.STAND_UP)
    assert base.locked


def test_in_sim_lock_keeps_the_dog_standing_and_still_until_it_stands_up(monkeypatch):
    from solarian_agibot_d1.events import D1Event
    from solarian_agibot_d1.module import SIM_POSTURE_S

    sim = SimBase(monkeypatch)
    sim.base.events = []
    sim.base.emit = lambda event_type, **data: sim.base.events.append((event_type, data))
    sim.step()
    assert act(sim.base, D1Action.LOCK) is True
    for _ in range(10):
        sim.base._dispatch_action(ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": 0.3}), sim.now[0])
        sim.step()
    assert sim.heights()[-1] == 100.0
    assert sim.twists()[-10:] == [(0.0, 0.0, 0.0)] * 10
    act(sim.base, D1Action.STAND_UP)
    for _ in range(10):
        sim.base._dispatch_action(ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": 0.3}), sim.now[0])
        sim.step()
    assert sim.twists()[-1][0] > 0.0
    # Lying, a lock is refused.
    act(sim.base, D1Action.LIE_DOWN)
    act(sim.base, D1Action.LOCK)
    assert sim.base.events == [(D1Event.POSTURE_REFUSED, {"posture": "lock", "why": "not standing"})]
    assert not sim.base.locked
    for _ in range(int(SIM_POSTURE_S / 0.02) + 5):
        sim.step()
    assert sim.heights()[-1] == 0.0


def request(base, kind, **params):
    base._dispatch_action(ModuleAction(action_type=kind, params=params), time.monotonic())


def results(base):
    from solarian_agibot_d1.events import D1Event
    return [data for kind, data in base.events if kind == D1Event.BASE_RESULT]


def test_new_pose_requires_measured_mode_and_height_after_the_request(base, monkeypatch):
    bridge = take(base)
    request(base, D1Action.LIE_DOWN, request_id="A")
    assert not results(base)
    stamp = time.monotonic()
    sample = [stamp, True, "init", None]
    monkeypatch.setattr(bridge, "measured_pose", lambda: tuple(sample))
    for delta, mode, raw in [(-1, "init", .09), (0, "init", None), (.2, "init", 0),
                             (.4, "init", float("nan")), (.6, "rl", .09), (.8, "init", .325),
                             (1, "init", .09), (1, "init", .09)]:
        sample[:] = [stamp + delta, True, mode, raw]
        base.control_step()
        assert not results(base)
    sample[0] += .18
    base.control_step()
    base.control_step()
    assert results(base) == [dict(command="lie_down", request_id="A", ok=True, why="measured")]


def test_emulator_confirms_actual_postures_once(base):
    take(base)
    for kind, command in [(D1Action.STAND_UP, "stand_up"), (D1Action.LOCK, "lock"),
                          (D1Action.LIE_DOWN, "lie_down")]:
        request(base, kind, request_id=command)
        def observed():
            base.control_step()
            return results(base) and results(base)[-1]["request_id"] == command
        wait_for(observed, timeout=4)
        assert results(base)[-1]["ok"]
    assert len(results(base)) == 3


def test_refused_or_disconnected_request_never_confirms(base):
    request(base, D1Action.STAND_UP, request_id="first")
    assert not results(base)[-1]["ok"]
    take(base)
    request(base, D1Action.STAND_UP, request_id="second")
    act(base, ActionType.HOLD_SAFE)
    assert results(base)[-1] == dict(command="stand_up", request_id="second", ok=False, why="link")


def test_brake_survives_loss_of_controller_and_old_ack(monkeypatch):
    sim = SimBase(monkeypatch)
    b = sim.base
    b.events = []
    b.emit = lambda kind, **data: b.events.append((kind, data))
    sim.step()
    request(b, ActionType.SET_VELOCITY, vx=.3)
    sim.step()
    assert b.twist[0] > 0
    request(b, D1Action.VOICE_BRAKE, request_id="A")
    request(b, D1Action.VOICE_BRAKE, request_id="B")
    request(b, D1Action.VOICE_BRAKE, ack="A")
    for _ in range(90):
        request(b, ActionType.SET_VELOCITY, vx=.3)
        sim.step()
        assert not b.twist.any()
    assert results(b)[-1] == dict(command="stop", request_id="B", ok=True, why="measured")
    request(b, D1Action.LIE_DOWN, request_id="pose")
    assert results(b)[-1]["why"] == "braking"
    request(b, D1Action.VOICE_BRAKE, ack="B")
    request(b, ActionType.SET_VELOCITY, vx=.3)
    sim.step()
    assert b.twist[0] > 0


def test_timeout_in_sim_when_pose_is_commanded_but_not_observed(monkeypatch):
    sim = SimBase(monkeypatch)
    b = sim.base
    b.events = []
    b.emit = lambda kind, **data: b.events.append((kind, data))
    request(b, D1Action.STAND_UP, request_id="A")
    sim.step()
    sim.step(.25)
    assert not results(b)
    sim.step(7)
    assert results(b) == [dict(command="stand_up", request_id="A", ok=False, why="timeout")]


def test_controller_stop_cannot_clear_a_concurrent_local_brake(monkeypatch):
    sim = SimBase(monkeypatch)
    b = sim.base
    b.emit = lambda *args, **data: None
    request(b, D1Action.VOICE_BRAKE, request_id="local")
    request(b, D1Action.VOICE_BRAKE, request_id="planner", controller_stop=True)
    sim.step(1.5)
    assert b._braking()
    request(b, D1Action.VOICE_BRAKE, ack="local")
    assert not b._braking()


def test_lying_ramp_is_discarded_even_if_stand_precedes_next_module_tick(base):
    bridge = take(base)
    action = ModuleAction(action_type=ActionType.SET_VELOCITY, params={"vx": .25})
    base._dispatch_action(action, time.monotonic())
    bridge.transport.dog.posture = "stand_up"
    wait_for(lambda: bridge.standing)
    base.control_step()
    assert not np.any(base.target_twist) and not np.any(base.twist)
    walk(base)
    assert base.twist[0] > 0
    assert act(base, AgibotAction.HAND_OVER)
    assert not np.any(base.target_twist) and not np.any(base.twist)
    wait_for(lambda: bridge.remote_confirmed and not bridge.giving_back)
    assert not bridge.can_command and bridge.link_ok


def test_queued_packet_cannot_cross_a_complete_posture_change(base):
    bridge = take(base)
    bridge.transport.dog.posture = "stand_up"
    wait_for(lambda: bridge.walk_since is not None)
    old = ModuleAction(action_type=ActionType.SET_VELOCITY,
                       params={"vx": .25, "_walk_since": bridge.walk_since})
    bridge.transport.dog.posture = "lie_down"
    wait_for(lambda: bridge.walk_since is None)
    bridge.transport.dog.posture = "stand_up"
    wait_for(lambda: bridge.walk_since is not None)
    base._dispatch_action(old, time.monotonic())
    base.control_step()
    assert not np.any(base.target_twist) and not np.any(base.twist)


def test_a_hand_over_is_reported_as_solarian_agibot_documents_it(base):
    bridge = take(base)
    base.control_step()
    act(base, AgibotAction.HAND_OVER)
    wait_for(lambda: bridge.remote_confirmed and not bridge.giving_back)
    base.control_step()
    assert (AgibotEvent.OPERATOR_TOOK_OVER, {"by": "hand_over"}) in base.events


def test_relax_stops_the_walk_and_does_not_silence_the_base(base):
    bridge = take(base)
    base.control_step()
    base.target_twist = np.array([0.3, 0.0, 0.0])
    act(base, ActionType.RELAX)
    assert not base.relaxed and not np.any(base.target_twist) and not np.any(base.twist)
    bridge.transport.dog.right = 1
    wait_for(lambda: bridge.operator == "remote")
    base.control_step()
    assert base.events[-1] == (AgibotEvent.OPERATOR_TOOK_OVER, {"by": "remote"})


def test_a_brake_without_an_id_stops_and_keeps_a_pending_one(base):
    take(base)
    act(base, D1Action.VOICE_BRAKE)
    assert base._braking() and base._brake_token is None
    base._dispatch_action(ModuleAction(action_type=D1Action.VOICE_BRAKE, params={"request_id": "A"}), time.monotonic())
    act(base, D1Action.VOICE_BRAKE)
    assert base._brake_token == "A"
