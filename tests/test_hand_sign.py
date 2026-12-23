"""D1HandSignSkill: the dog's own mapping, its caps, and the palm that always stops it."""

import pytest
import yaml
from solarian_hand_signs import skill as base_skill
from solarian_hand_signs.recognizers.base import Hand, SignRecognizer
from solarian_hand_signs.tracker import SignTracker

from solarian_agibot_d1.skills import D1HandSignSkill
from solarian_agibot_d1.skills.hand_sign import check_d1_commands

MAPPING = {
    "Closed_Fist": {"skill": "posture", "params": {"posture": "lock"}},
    "Thumb_Down": {"skill": "posture", "params": {"posture": "lie_down"}},
    "Thumb_Up": {"skill": "posture", "params": {"posture": "stand_up"}},
    "Pointing_Up": {"skill": "walk", "params": {"forward_m": 0.3}},
    "Pointing_Down": {"skill": "walk", "params": {"forward_m": -0.3}},
    "Pointing_Left": {"skill": "walk", "params": {"lateral_m": 0.3}},
    "Pointing_Right": {"skill": "walk", "params": {"lateral_m": -0.3}},
    "Thumb_Left": {"skill": "walk", "params": {"turn_deg": 45}},
    "Thumb_Right": {"skill": "walk", "params": {"turn_deg": -45}},
}


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    """Write a project's conf/skills/hand_sign.yaml; without a call the project has none."""
    monkeypatch.setenv("SOLARIAN_CONF_PATH", str(tmp_path / "conf"))
    folder = tmp_path / "conf" / "skills"
    folder.mkdir(parents=True)
    return lambda **override: (folder / "hand_sign.yaml").write_text(yaml.safe_dump(override))


@pytest.fixture
def recognizers(monkeypatch):
    """Setup without MediaPipe; the names of the recognizers it loaded."""
    loaded = []
    monkeypatch.setattr(base_skill, "load_recognizer", lambda name: loaded.append(name) or SignRecognizer)
    return loaded


def skill():
    return D1HandSignSkill(params={"camera": "head_camera", "signs": "signs"})


def test_the_default_mapping():
    cfg = D1HandSignSkill.load_config()
    assert cfg["commands"] == MAPPING
    assert cfg["hold_s"] == 3.0  # from the base's hand_sign.yaml
    check_d1_commands(cfg["commands"])


def test_it_reads_the_top_middle_of_the_dogs_image_unless_the_deployment_or_the_project_says_otherwise(
        project, tmp_path, monkeypatch):
    assert list(D1HandSignSkill.load_config()["crop"]) == [0.325, 0.0, 0.35, 0.62]
    (tmp_path / "conf" / "deployment").mkdir()
    (tmp_path / "conf" / "deployment" / "desk.yaml").write_text("hand_sign_crop: null\n")
    monkeypatch.setenv("SOLARIAN_DEPLOYMENT", "desk")
    assert D1HandSignSkill.load_config()["crop"] is None
    project(crop=[0.0, 0.0, 0.75])
    assert list(D1HandSignSkill.load_config()["crop"]) == [0.0, 0.0, 0.75]


def test_image_left_is_the_dogs_left_so_it_steps_and_turns_that_way():
    commands = D1HandSignSkill.load_config()["commands"]
    assert commands["Pointing_Left"]["params"]["lateral_m"] > 0 > commands["Pointing_Right"]["params"]["lateral_m"]
    assert commands["Thumb_Left"]["params"]["turn_deg"] > 0 > commands["Thumb_Right"]["params"]["turn_deg"]
    assert commands["Pointing_Up"]["params"]["forward_m"] > 0 > commands["Pointing_Down"]["params"]["forward_m"]


def test_the_default_walks_reach_the_report():
    tracker = SignTracker(D1HandSignSkill.load_config())
    reports = [r for i in range(32) for r in tracker.update([Hand("Pointing_Left", 0.9, 0.05)], i / 10)]
    assert reports[-1] == {
        "kind": "command", "sign": "Pointing_Left", "skill": "walk", "params": {"lateral_m": 0.3},
    }


@pytest.mark.parametrize(("params", "why"), [
    ({"forward_m": 0.31}, "at most"),
    ({"forward_m": -0.5}, "at most"),
    ({"lateral_m": -0.4}, "at most"),
    ({"turn_deg": 46}, "at most"),
    ({"turn_deg": -46}, "at most"),
    ({"forward_m": 0.3, "lateral_m": 0.3}, "at most"),  # 0.42 m on the diagonal
    ({"forward_m": float("nan")}, "number"),
    ({"forward_m": float("inf")}, "number"),
    ({"turn_deg": float("nan")}, "number"),
    ({"forward_m": 10**400}, "number"),  # an int no float can hold
    ({"forward_m": "far"}, "number"),
    ({"forward_m": "0.3"}, "number"),
    ({"forward_m": True}, "number"),
    ({"forward_m": None}, "number"),
    ({}, "walk"),
    ({"forward_m": 0.3, "vx": 1.0}, "walk"),
])
def test_a_walk_is_short(params, why):
    check_d1_commands({"Pointing_Up": {"skill": "walk", "params": {"forward_m": 0.2, "lateral_m": 0.2}}})
    with pytest.raises(ValueError, match=f"Pointing_Up.*{why}"):
        check_d1_commands({"Pointing_Up": {"skill": "walk", "params": params}})


@pytest.mark.parametrize("command", [
    None, "walk", {"skill": "walk", "params": [1]}, {"skill": "walk", "params": {"forward_m": 0.1}, "x": 1},
])
def test_an_entry_the_tracker_would_refuse_is_refused_here_too(command):
    # A controller checks what an event brings with this function alone.
    with pytest.raises(ValueError, match="Thumb_Up"):
        check_d1_commands({"Thumb_Up": command})


def test_a_renamed_tool_cannot_skip_the_caps():
    with pytest.raises(ValueError, match="at most"):
        check_d1_commands({"Thumb_Up": {"skill": "stroll", "params": {"forward_m": 2.0}}})
    with pytest.raises(ValueError, match="Thumb_Up.*stroll"):
        check_d1_commands({"Thumb_Up": {"skill": "stroll", "params": {"forward_m": 0.1}}})


@pytest.mark.parametrize("command", [
    {"skill": "backflip", "params": {}},
    {"skill": "D1PostureSkill", "params": {"posture": "lock"}},
    {"skill": "posture", "params": {"posture": "backflip"}},
    {"skill": "posture", "params": {"posture": ["lock"]}},
    {"skill": "posture", "params": {}},
    {"skill": "posture"},
    {"skill": "walk"},
    {"skill": "posture", "params": {"posture": "lock", "force": True}},
    {"skill": "posture", "params": {"posture": "lock", "forward_m": 0.1}},
    {"skill": "walk", "params": {"posture": "lock"}},
])
def test_only_postures_and_walks(command):
    for posture in ("stand_up", "lie_down", "lock"):
        check_d1_commands({"Victory": {"skill": "posture", "params": {"posture": posture}}})
    with pytest.raises(ValueError, match="Victory"):
        check_d1_commands({"Victory": command})


def test_setup_refuses_what_the_check_refuses(project, recognizers):
    project(commands={"Victory": {"skill": "walk", "params": {"forward_m": 2.0}}})
    with pytest.raises(ValueError, match="Victory.*at most"):
        skill().setup()
    assert recognizers == []


def test_the_palm_is_always_the_d1s_stop(project, recognizers):
    lock = {"skill": "posture", "params": {"posture": "lock"}}
    with pytest.raises(ValueError, match="Open_Palm"):
        check_d1_commands({"Open_Palm": lock})
    project(commands={"Open_Palm": lock})
    with pytest.raises(ValueError, match="Open_Palm"):
        skill().setup()
    for other in ("Victory", None):
        project(stop_sign=other)
        with pytest.raises(ValueError, match="stop_sign.*Open_Palm"):
            skill().setup()
    assert recognizers == []


@pytest.mark.parametrize("old", [{"walks": {"come": {"forward_m": 0.1}}}, {"direction_band_deg": 20}])
def test_a_setting_in_the_old_place_is_refused(project, recognizers, old):
    # Ignored, a project that had shortened its walks would walk the full default.
    project(**old)
    with pytest.raises(ValueError, match=next(iter(old))):
        skill().setup()
    assert recognizers == []


def test_the_old_skill_path_is_gone():
    # An older controller would start the generic skill by it, whose palm it does not hear.
    from solarian_agibot_d1.skills import hand_sign

    assert not hasattr(hand_sign, "HandSignSkill")


def test_a_project_remap_replaces_the_default_whole(project, recognizers):
    remap = {
        "Thumb_Up": {"skill": "walk", "params": {"forward_m": 0.1}},
        "Pointing_Up": {"skill": "walk", "params": {"lateral_m": 0.2}},
    }
    project(commands=remap)
    assert D1HandSignSkill.load_config()["commands"] == {**MAPPING, **remap}
    s = skill()
    s.setup()
    assert s.tracker.commands == {**MAPPING, **remap}
    assert recognizers == ["mediapipe"]
    s.teardown()
