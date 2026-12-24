"""The base and signs modules, built from the seeded configs as a project loads them, drive the fake D1.

The configs go through solarian's own loading: ``conf/modules/<name>.yaml``
as ``solarian install`` seeds it, the deployment merged in, the module's
config class. Module, bus, bridge and FakeTransport are the real ones, the
bridge on its own thread. Run this after any change to the command path.
"""

import shutil
import time
from pathlib import Path

import pytest
import solarian_hand_signs
from solarian.core.action import ActionType, ModuleAction
from solarian.core.conf_paths import module_config_path
from solarian.utils import configs
from solarian.utils.configs import load_config_yaml
from solarian_agibot.action import AgibotAction
from solarian_agibot.event import AgibotEvent
from solarian_hand_signs import SignsModule
from solarian_hand_signs.action import HandSignAction
from solarian_hand_signs.event import HandSignEvent

from solarian_agibot_d1.actions import D1Action
from solarian_agibot_d1.bridge import LEVEL_TWIST, REGISTRY
from solarian_agibot_d1.emulator import RIGHT_REMOTE
from solarian_agibot_d1.events import D1Event
from solarian_agibot_d1.module import D1BaseModule
from solarian_agibot_d1.protocol import Cmd
from solarian_agibot_d1.transport import FakeTransport

from helpers import wait_for

TEMPLATES = Path(__file__).resolve().parents[1] / "solarian_agibot_d1" / "templates" / "modules"
SIGNS_TEMPLATES = Path(solarian_hand_signs.__file__).parent / "templates" / "modules"
ZERO = (0.0, 0.0, 0.0)


def project(tmp_path, monkeypatch, deployment: str) -> None:
    """A project with the seeded base and signs configs and one deployment, ``d1``, holding ``deployment``."""
    (tmp_path / "conf" / "modules").mkdir(parents=True)
    (tmp_path / "conf" / "deployment").mkdir()
    for template in (TEMPLATES / "base.yaml", SIGNS_TEMPLATES / "signs.yaml"):
        shutil.copy(template, tmp_path / "conf" / "modules" / template.name)
    (tmp_path / "conf" / "deployment" / "d1.yaml").write_text(deployment)
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(tmp_path / "conf"))
    monkeypatch.setenv("SOLARIAN_DEPLOYMENT", "d1")
    monkeypatch.setattr(configs, "_deployment_cache", {})


def load(cls, name):
    """The module as Robot builds it: its yaml through its config class."""
    return cls(load_config_yaml(str(module_config_path(name)), cls.config_class), name)


@pytest.fixture
def d1(tmp_path, monkeypatch):
    project(tmp_path, monkeypatch, "d1_transport: fake\n")
    base, signs = load(D1BaseModule, "base"), load(SignsModule, "signs")
    events = []
    for module in (base, signs):
        module.emit = lambda event_type, **data: events.append((event_type, data))
        module.connect()
    yield base, signs, events
    if base.bridge() is not None:
        base.disconnect()
    signs.disconnect()
    assert REGISTRY._bridges == {}


def act(module, action_type, **params):
    return module._dispatch_action(ModuleAction(action_type=action_type, params=params), time.monotonic())


def test_the_seeded_base_config_reaches_the_fake_transport(d1):
    base, _, _ = d1
    assert {axis: actuator.cfg.port for axis, actuator in base.actuators.items()} == {
        axis: "fake:base" for axis in ("x", "y", "yaw", "height")
    }
    assert isinstance(base.bridge().transport, FakeTransport)


def test_without_d1_transport_the_seeded_base_is_read_only(tmp_path, monkeypatch):
    # Not connected: udp_read_only would send heartbeats to SOLARIAN_D1_HOST.
    project(tmp_path, monkeypatch, "{}\n")
    base = load(D1BaseModule, "base")
    assert {actuator.cfg.port for actuator in base.actuators.values()} == {"udp_read_only:base"}


def test_resume_postures_walking_and_close_reach_the_dog_in_order(d1):
    base, _, events = d1
    bridge = base.bridge()
    transport, dog = bridge.transport, bridge.transport.dog
    base.control_step()
    assert events == [(AgibotEvent.OPERATOR_TOOK_OVER, {"by": "remote"})]
    wait_for(lambda: bridge.link_ok and bridge.stationary and bridge.firmware_ok)
    # Under the remote nothing is commanded, whatever is asked.
    for _ in range(5):
        act(base, ActionType.SET_VELOCITY, vx=0.2, vy=0.0, wz=0.0)
        base.control_step()
    act(base, D1Action.STAND_UP)
    assert transport.cmds == [] and transport.motions == []
    assert (D1Event.POSTURE_REFUSED, {"posture": "stand_up", "why": "remote"}) in events

    assert act(base, AgibotAction.RESUME_CONTROL) is True
    assert transport.cmds == [Cmd.SDK_CONTROL]
    wait_for(lambda: bridge.can_command)
    base.control_step()
    assert events[-1] == (AgibotEvent.CONTROL_RESUMED, {})

    act(base, D1Action.STAND_UP)
    wait_for(lambda: bridge.standing)
    # Asked for more than the seeded 0.3 m/s: the module's limit holds.
    for _ in range(50):
        act(base, ActionType.SET_VELOCITY, vx=1.0, vy=0.0, wz=0.0)
        base.control_step()
        time.sleep(0.02)
    assert base.cfg.max_forward_speed == 0.3
    forward = [motion[0] for motion in transport.motions]
    assert 0.05 < max(forward) <= base.cfg.max_forward_speed / LEVEL_TWIST["low"][0] + 1e-6
    assert dog.velocity[0] > 0.05
    # The walking command not refreshed: zeros, and the dog stops.
    wait_for(lambda: transport.motions[-1] == ZERO and bridge.stationary)

    act(base, D1Action.LIE_DOWN)
    assert transport.cmds == [Cmd.SDK_CONTROL, Cmd.STAND_UP, Cmd.SIT_DOWN]
    assert dog.posture == "stand_down"

    base.disconnect()
    assert transport.cmds[:3] == [Cmd.SDK_CONTROL, Cmd.STAND_UP, Cmd.SIT_DOWN]
    assert set(transport.cmds[3:]) == {Cmd.REMOTE_CONTROL}
    # A zero joystick before each 0xAA, and control back with the remote.
    sent = [m for m in dog.received if m["type"] != "heartbeat"]
    assert sent[-1] == {"type": "cmd", "role": "sdk", "cmd": int(Cmd.REMOTE_CONTROL)}
    assert sent[-2]["type"] == "remote" and not any(sent[-2]["joystick"])
    assert dog.right == RIGHT_REMOTE
    assert dog.violations == []


def test_a_hand_sign_reaches_the_controller_as_an_event(d1):
    _, signs, events = d1
    assert act(signs, HandSignAction.REPORT, kind="stop", sign="Open_Palm") is True
    assert events[-1] == (HandSignEvent.HAND_SIGN, {"kind": "stop", "sign": "Open_Palm"})


def test_a_moving_sign_reaches_the_controller_with_its_walk(d1):
    _, signs, events = d1
    report = {"kind": "command", "sign": "Thumb_Left", "skill": "walk", "params": {"turn_deg": 45}}
    assert act(signs, HandSignAction.REPORT, **report) is True
    assert events[-1] == (HandSignEvent.HAND_SIGN, report)


def test_lock_reaches_the_dog_and_holds_it_until_stand_up(d1):
    base, _, events = d1
    bridge = base.bridge()
    transport, dog = bridge.transport, bridge.transport.dog
    wait_for(lambda: bridge.link_ok and bridge.stationary and bridge.firmware_ok)
    act(base, AgibotAction.RESUME_CONTROL)
    wait_for(lambda: bridge.can_command)
    act(base, D1Action.STAND_UP)
    wait_for(lambda: bridge.standing)
    act(base, D1Action.LOCK)
    assert transport.cmds[-1] == Cmd.LOCK and dog.posture == "lock"
    for _ in range(20):
        act(base, ActionType.SET_VELOCITY, vx=0.2, vy=0.0, wz=0.0)
        base.control_step()
        time.sleep(0.02)
    assert all(motion == ZERO for motion in transport.motions) and dog.velocity == [0.0, 0.0, 0.0]
    act(base, D1Action.STAND_UP)
    assert transport.cmds[-1] == Cmd.STAND_UP and dog.posture == "stand_up"
    wait_for(lambda: bridge.standing)
    for _ in range(20):
        act(base, ActionType.SET_VELOCITY, vx=0.2, vy=0.0, wz=0.0)
        base.control_step()
        time.sleep(0.02)
    assert dog.velocity[0] > 0.05
    assert dog.violations == []


def test_link_watchdog_hands_back_and_reconnection_alone_cannot_walk(d1):
    base, _, events = d1
    bridge = base.bridge()
    wait_for(lambda: bridge.link_ok and bridge.firmware_ok)
    act(base, AgibotAction.RESUME_CONTROL)
    wait_for(lambda: bridge.can_command)
    base.control_step()
    act(base, ActionType.HOLD_SAFE)
    base.control_step()
    wait_for(lambda: not bridge.took_control)
    assert (AgibotEvent.OPERATOR_TOOK_OVER, {"by": "link"}) in events
    for _ in range(5):
        act(base, ActionType.SET_VELOCITY, vx=0.2, vy=0.0, wz=0.0)
        base.control_step()
    act(base, D1Action.STAND_UP)
    assert bridge.transport.cmds == [Cmd.SDK_CONTROL, Cmd.REMOTE_CONTROL]
    assert not any(any(v) for v in bridge.transport.motions)
    act(base, AgibotAction.RESUME_CONTROL)
    wait_for(lambda: bridge.can_command)
    base.control_step()
    assert events[-1] == (AgibotEvent.CONTROL_RESUMED, {})
