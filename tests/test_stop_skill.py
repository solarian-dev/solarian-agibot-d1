"""D1StopSkill streams a zero twist for a while, then ends; it claims the base so it preempts what moves it."""

import pytest
from solarian.core.action import ActionType

from solarian_agibot_d1.skills import D1StopSkill
from solarian_agibot_d1.skills import stop as stop_module


@pytest.fixture
def clock(monkeypatch):
    now = [50.0]
    monkeypatch.setattr(stop_module.time, "monotonic", lambda: now[0])
    return now


def test_zero_twist_every_tick_until_hold_s_then_it_finishes(clock):
    s = D1StopSkill(params={"base": "base"})
    s.setup()
    sent = []
    while not s.finished:
        clock[0] += 0.05
        action = s.control_step(0.05)
        assert action.action_type == ActionType.MODULE_ACTION
        entry = action.data["base"]
        sent.append((entry["action_type"], entry["params"]))
        assert len(sent) < 100
    assert set(map(str, sent)) == {str((ActionType.SET_VELOCITY, {"vx": 0.0, "vy": 0.0, "wz": 0.0}))}
    assert len(sent) == pytest.approx(stop_module.HOLD_S / 0.05, abs=1)


def test_it_claims_the_base_and_is_offered_to_the_agent_with_no_parameters():
    s = D1StopSkill(params={"base": "base"})
    assert s.commanded_module_names() == {"base"}
    assert D1StopSkill.description and D1StopSkill.parameters == {"type": "object", "properties": {}}
    assert D1StopSkill.max_duration_s > stop_module.HOLD_S
