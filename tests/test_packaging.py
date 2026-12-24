"""The package metadata points at classes that exist, and ships its configs."""

import importlib
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
TEMPLATES = ROOT / "solarian_agibot_d1" / "templates"

ENTRY_POINTS = [
    (group, name, target)
    for group, entries in PYPROJECT["project"]["entry-points"].items()
    for name, target in entries.items()
]


def test_the_package_tells_its_version():
    from solarian_agibot_d1 import __version__

    assert __version__ == PYPROJECT["project"]["version"]


def test_entry_points():
    assert sorted(ENTRY_POINTS) == sorted([
        ("solarian.actuators", "agibot-d1", "solarian_agibot_d1.actuator:D1BaseAxis"),
        ("solarian.actuator_buses", "agibot-d1", "solarian_agibot_d1.bus:D1Bus"),
        ("solarian.modules", "agibot-d1-base", "solarian_agibot_d1.module:D1BaseModule"),
        ("solarian.modules", "agibot-d1-camera", "solarian_agibot_d1.camera:D1CameraModule"),
    ])


@pytest.mark.parametrize("group,name,target", ENTRY_POINTS)
def test_entry_point_resolves_to_the_named_class(group, name, target):
    module_name, class_name = target.split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    assert isinstance(cls, type) and cls.__name__ == class_name


def test_the_hand_signs_come_from_their_own_plugin():
    assert "solarian-hand-signs>=0.1.1" in PYPROJECT["project"]["dependencies"]
    assert PYPROJECT["project"]["optional-dependencies"]["signs"] == ["solarian-hand-signs[mediapipe]"]
    assert PYPROJECT["project"]["version"] == "0.2.0"


def test_no_binary_sdk_dependency():
    deps = PYPROJECT["project"]["dependencies"]
    assert any(dep.startswith("solarian-agibot>=") for dep in deps)
    assert not any(name in dep for dep in deps for name in ("zsl", "mc_sdk", "rclpy", "zenoh", "protobuf"))


PACKAGE = ROOT / "solarian_agibot_d1"
PATTERNS = PYPROJECT["tool"]["setuptools"]["package-data"]["solarian_agibot_d1"]


def shipped(folder):
    """The files under ``folder`` that package-data puts in the wheel, relative to the package."""
    return {
        path.relative_to(PACKAGE).as_posix()
        for path in (PACKAGE / folder).rglob("*")
        if path.is_file() and any(path.relative_to(PACKAGE).match(pattern) for pattern in PATTERNS)
    }


def test_templates_and_agent_files_are_package_data():
    for path in [*TEMPLATES.rglob("*.yaml"), PACKAGE / "agent" / "AGENTS.md"]:
        rel = path.relative_to(PACKAGE)
        assert any(rel.match(pattern) for pattern in PATTERNS), rel


def test_only_the_runtime_assets_ship():
    meshes = {f"assets/meshes/{path.name}" for path in (PACKAGE / "assets" / "meshes").iterdir()}
    assert meshes and all(name.endswith(".STL") for name in meshes)
    expected = meshes | {
        "assets/d1_body.xml", "assets/LICENSE-zsibot-model",
    }
    assert shipped("assets") == expected
    # Every file there ships: a stray one is caught here, not in the wheel.
    assert {p.relative_to(PACKAGE).as_posix() for p in (PACKAGE / "assets").rglob("*") if p.is_file()} == expected


def test_the_module_templates_ship():
    assert sorted(p.relative_to(TEMPLATES).as_posix() for p in TEMPLATES.rglob("*.yaml")) == [
        "modules/base.yaml", "modules/head_camera.yaml",
    ]


def test_the_hand_sign_skill_config_ships_next_to_its_class():
    from solarian_agibot_d1.skills import D1HandSignSkill

    assert "skills/hand_sign.yaml" in shipped("skills")
    assert Path(D1HandSignSkill.default_config_path()) == PACKAGE / "skills" / "hand_sign.yaml"


def test_the_license_files_ship():
    assert PYPROJECT["project"]["license"] == "Apache-2.0 AND BSD-3-Clause"
    assert PYPROJECT["project"]["license-files"] == [
        "LICENSE", "NOTICE",
        "solarian_agibot_d1/assets/LICENSE-zsibot-model",
    ]
    assert all((ROOT / name).is_file() for name in PYPROJECT["project"]["license-files"])
    assert not any(c.startswith("License ::") for c in PYPROJECT["project"].get("classifiers", []))


def load_template(name, deployment):
    cfg = OmegaConf.load(TEMPLATES / "modules" / f"{name}.yaml")
    return OmegaConf.to_container(OmegaConf.merge({"deployment": deployment}, cfg), resolve=True)


def test_base_template_defaults_to_the_read_only_transport():
    cfg = load_template("base", {})
    assert cfg["actuator_port"] == "udp_read_only:base"
    assert {axis["port"] for axis in cfg["actuators"].values()} == {"udp_read_only:base"}
    assert [axis["id"] for axis in cfg["actuators"].values()] == [0, 1, 2, 3]
    assert load_template("base", {"d1_transport": "fake"})["actuators"]["x"]["port"] == "fake:base"


def test_camera_template_is_black_unless_a_deployment_names_a_source():
    from solarian_agibot_d1.camera import D1CameraConfig

    cfg = load_template("head_camera", {})
    assert cfg["sensors"]["camera"]["port"] == "fake" and cfg["enabled"] is True
    assert (cfg["sensors"]["camera"]["width"], cfg["sensors"]["camera"]["height"]) == (640, 360)
    assert load_template("head_camera", {"d1_camera": "rtsp"})["sensors"]["camera"]["port"] == "rtsp"
    # No address in the template: rtsp reads SOLARIAN_D1_HOST when it connects.
    assert "rtsp://" not in (TEMPLATES / "modules" / "head_camera.yaml").read_text().replace("rtsp://$SOLARIAN_D1_HOST", "")
    D1CameraConfig.model_validate(cfg)


def test_base_template_limits_stay_inside_the_slowest_level():
    from solarian_agibot_d1.bridge import LEVEL_TWIST

    cfg = load_template("base", {})
    speeds = (cfg["max_forward_speed"], cfg["max_lateral_speed"], cfg["max_angular_speed"])
    assert all(s <= m for s, m in zip(speeds, LEVEL_TWIST["low"]))
    assert cfg["command_timeout_s"] <= 0.3


def test_base_template_reports_the_bridges_timing_by_default():
    from solarian_agibot_d1.module import D1BaseConfig

    cfg = load_template("base", {})
    assert cfg["bridge_report_every_s"] == 10 == D1BaseConfig.model_fields["bridge_report_every_s"].default


def test_sim_body_has_the_joints_the_base_template_names():
    import xml.etree.ElementTree as ET

    from solarian_agibot_d1 import D1_BODY_MJCF

    root = ET.parse(D1_BODY_MJCF).getroot()
    joints = {j.get("name"): j for j in root.find("worldbody").iter("joint")}
    actuators = list(root.find("actuator"))
    by_kind = {}
    for a in actuators:
        by_kind.setdefault(a.tag, set()).add(a.get("joint"))
    axes = load_template("base", {})["actuators"]
    named = {axis["sim_joint"].removeprefix("body/") for axis in axes.values()}
    # The planar axes drive the trunk's planar joints, with velocity actuators.
    assert named == {"base_x", "base_y", "base_yaw", "base_z"}
    assert {"base_x", "base_y", "base_yaw"} == by_kind["velocity"]
    assert [joints[n].get("type") for n in ("base_x", "base_y", "base_yaw", "base_z")] == ["slide", "slide", "hinge", "slide"]
    assert all(j.get("type") != "free" for j in root.iter("joint")) and root.find(".//freejoint") is None
    # The other joints are the twelve leg joints; they and the height are held by position actuators.
    legs = set(joints) - named
    assert len(legs) == 12 and by_kind["position"] == legs | {"base_z"}
    # The height's followers are the hips and knees, each joint once.
    followers = [f["joint"].removeprefix("body/") for f in axes["height"]["sim_followers"]]
    assert sorted(followers) == sorted(j for j in legs if "HIP" in j or "KNEE" in j) and len(followers) == 8
    assert set(by_kind) == {"velocity", "position"}
    assert len(actuators) == len({a.get("joint") for a in actuators}) == len(joints)
    assert "camera" in {s.get("name") for s in root.iter("site")}


def test_sim_body_compiles_standing_with_only_the_trunk_colliding():
    mujoco = pytest.importorskip("mujoco")
    import numpy as np

    from solarian_agibot_d1 import D1_BODY_MJCF

    model = mujoco.MjModel.from_xml_path(D1_BODY_MJCF)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    trunk = model.body("trunk").id
    colliding = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    assert colliding and all(model.geom_bodyid[g] == trunk for g in colliding)
    # Standing at rest: the lowest foot vertex is on the floor.
    lowest = np.inf
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and "foot" in model.body(model.geom_bodyid[g]).name:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            verts = model.mesh_vert[start:start + count] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            lowest = min(lowest, verts[:, 2].min())
    assert abs(lowest) < 0.003
    # The camera site looks along the trunk's +X with image-up +Z.
    # (Lying is checked in test_sim_body_lies_down_with_its_feet_on_the_floor.)
    xmat = data.site("camera").xmat.reshape(3, 3)
    assert np.allclose(-xmat[:, 2], [1, 0, 0], atol=1e-6) and np.allclose(xmat[:, 1], [0, 0, 1], atol=1e-6)


def test_sim_body_lies_down_with_its_feet_on_the_floor():
    """The height axis at 0 (lying) as the sim maps it: base_z, hips and knees at their lying ends."""
    mujoco = pytest.importorskip("mujoco")
    import numpy as np

    from solarian_agibot_d1 import D1_BODY_MJCF

    model = mujoco.MjModel.from_xml_path(D1_BODY_MJCF)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    data = mujoco.MjData(model)
    lying = {"base_z": model.joint("base_z").range[0]}
    for leg in ("FBL", "FAR", "RAR", "RBL"):
        lying[f"{leg}_HIP_JOINT"] = model.joint(f"{leg}_HIP_JOINT").range[1]
        lying[f"{leg}_KNEE_JOINT"] = model.joint(f"{leg}_KNEE_JOINT").range[0]
    for step in range(1500):
        for name, target in lying.items():
            data.ctrl[model.actuator(name).id] = target * min(1.0, step / 750)
        mujoco.mj_step(model, data)
    assert not np.isnan(data.qpos).any()
    assert data.body("trunk").xpos[2] == pytest.approx(0.3384 + lying["base_z"], abs=0.005)
    lowest = np.inf
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and "foot" in model.body(model.geom_bodyid[g]).name:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            verts = model.mesh_vert[start:start + count] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            lowest = min(lowest, verts[:, 2].min())
    assert abs(lowest) < 0.01
