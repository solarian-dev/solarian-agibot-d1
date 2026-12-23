"""D1PostureSkill stops the base, waits until it is still, then sends one posture change."""

from types import SimpleNamespace

import pytest
from solarian.core.action import ActionType
from solarian.core.skill import SkillFailed

from solarian_agibot_d1.actions import D1Action
from solarian_agibot_d1.skills import D1PostureSkill
from solarian_agibot_d1.skills import posture as posture_module

ZERO_TWIST = (ActionType.SET_VELOCITY, {"vx": 0.0, "vy": 0.0, "wz": 0.0})


class Odometry:
    """The base's observation buffer: the pose a test sets, or nothing yet."""

    def __init__(self):
        self.pose = None

    def latest(self):
        if self.pose is None:
            return None
        return {axis: SimpleNamespace(value=v) for axis, v in zip(("x", "y", "yaw"), self.pose)}


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(posture_module.time, "monotonic", lambda: now[0])
    return now


def skill(odometry, **params):
    s = D1PostureSkill(params={"base": "base", **params})
    s.observations = {"base": odometry}
    s.setup()
    return s


def step(s, clock, dt=0.05):
    clock[0] += dt
    action = s.control_step(dt)
    assert action.action_type == ActionType.MODULE_ACTION
    entry = action.data["base"]
    return entry["action_type"], entry["params"]


@pytest.mark.parametrize(("posture", "action_type"), [
    ("stand_up", D1Action.STAND_UP), ("lie_down", D1Action.LIE_DOWN), ("lock", D1Action.LOCK),
])
def test_a_still_base_gets_one_posture_change_then_the_skill_ends(posture, action_type, clock):
    odometry = Odometry()
    odometry.pose = (1.0, 2.0, 0.5)
    s = skill(odometry, posture=posture)

    sent = [step(s, clock) for _ in range(10)]
    assert sent == [ZERO_TWIST] * 10 and not s.finished

    sent = []
    while not s.finished:
        sent.append(step(s, clock))
    assert sent[:-1] == [ZERO_TWIST] * (len(sent) - 1)
    assert sent[-1] == (action_type, {})
    # Still for SETTLE_S from the first pose it saw.
    assert clock[0] - 100.0 >= posture_module.SETTLE_S


def test_a_moving_base_is_stopped_and_waited_for(clock):
    odometry = Odometry()
    s = skill(odometry, posture="lie_down")

    for i in range(20):
        odometry.pose = (0.02 * i, 0.0, 0.0)
        assert step(s, clock) == ZERO_TWIST
    stopped_at = clock[0]
    while not s.finished:
        assert clock[0] - stopped_at < 1.0
        last = step(s, clock)
    assert last == (D1Action.LIE_DOWN, {})
    assert clock[0] - stopped_at >= posture_module.SETTLE_S


def test_yaw_flipping_across_pi_is_still(clock):
    odometry = Odometry()
    s = skill(odometry, posture="lie_down")

    sent = []
    for i in range(30):
        odometry.pose = (0.0, 0.0, 3.14159 if i % 2 else -3.14159)
        sent.append(step(s, clock))
        if s.finished:
            break
    assert sent[-1] == (D1Action.LIE_DOWN, {})


@pytest.mark.parametrize("moving", [True, False])
def test_it_fails_without_sending_when_the_base_never_settles_or_never_reports(moving, clock):
    odometry = Odometry()
    s = skill(odometry, posture="stand_up")

    with pytest.raises(SkillFailed):
        for i in range(200):
            if moving:
                odometry.pose = (0.02 * i, 0.0, 0.0)
            assert step(s, clock) == ZERO_TWIST
    assert clock[0] - 100.0 >= posture_module.GIVE_UP_S


@pytest.mark.parametrize("posture", [None, "jump", "backflip"])
def test_anything_else_fails_before_sending(posture):
    with pytest.raises(SkillFailed):
        skill(Odometry(), posture=posture)


def test_the_agent_sees_only_the_two_postures_and_is_told_nothing_is_confirmed():
    spec = D1PostureSkill.tool_spec({"base": "base"})
    assert spec["parameters"]["properties"]["posture"]["enum"] == ["stand_up", "lie_down", "lock"]
    assert "not that the robot did it" in spec["description"]
    assert spec["max_duration_s"] > posture_module.GIVE_UP_S
    assert D1PostureSkill(params={"base": "base", "posture": "lie_down"}).commanded_module_names() == {"base"}
