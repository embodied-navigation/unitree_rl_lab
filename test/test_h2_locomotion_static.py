from __future__ import annotations

import ast
from pathlib import Path
import xml.etree.ElementTree as ET


SUBMODULE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SUBMODULE_ROOT.parents[1]
PACKAGE_ROOT = SUBMODULE_ROOT / "source/unitree_rl_lab/unitree_rl_lab"
H2_URDF = WORKSPACE_ROOT / "assets/urdf/h2_description/H2_simple.urdf"
H2_ENV_CFG = PACKAGE_ROOT / "tasks/locomotion/robots/h2/velocity_env_cfg.py"
H2_REGISTRY = PACKAGE_ROOT / "tasks/locomotion/robots/h2/__init__.py"
UNITREE_CFG = PACKAGE_ROOT / "assets/robots/unitree.py"
PPO_CFG = PACKAGE_ROOT / "tasks/locomotion/agents/rsl_rl_ppo_cfg.py"

EXPECTED_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_roll_joint", "left_ankle_pitch_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_roll_joint", "right_ankle_pitch_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
]


def parse_python(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_h2_urdf_contract():
    root = ET.parse(H2_URDF).getroot()
    movable = [
        joint.attrib["name"] for joint in root.findall("joint")
        if joint.attrib["type"] in {"revolute", "continuous", "prismatic"}
    ]
    assert movable == EXPECTED_JOINTS
    assert root.find("./link[@name='left_ankle_pitch_link']") is not None
    assert root.find("./link[@name='right_ankle_pitch_link']") is not None


def test_h2_python_files_exist_and_parse():
    for path in (H2_ENV_CFG, H2_REGISTRY, UNITREE_CFG, PPO_CFG):
        assert path.is_file(), path
        parse_python(path)


def test_h2_registration_and_runner_contract():
    registry = H2_REGISTRY.read_text(encoding="utf-8")
    assert 'id="Unitree-H2-Velocity"' in registry

    registry_tree = parse_python(H2_REGISTRY)
    register_call = next(
        node.value for node in registry_tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "register"
    )
    register_keywords = {keyword.arg: keyword.value for keyword in register_call.keywords}
    registry_kwargs = register_keywords["kwargs"]
    runner_entry_point = next(
        value for key, value in zip(registry_kwargs.keys, registry_kwargs.values)
        if ast.literal_eval(key) == "rsl_rl_cfg_entry_point"
    )
    assert ast.literal_eval(runner_entry_point) == (
        "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:H2PPORunnerCfg"
    )

    tree = parse_python(PPO_CFG)
    runner_cfg = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "H2PPORunnerCfg"
    )
    assert [base.id for base in runner_cfg.bases if isinstance(base, ast.Name)] == ["BasePPORunnerCfg"]
    assert [
        decorator.id for decorator in runner_cfg.decorator_list
        if isinstance(decorator, ast.Name)
    ] == ["configclass"]
    assignments = {
        target.id: ast.literal_eval(node.value)
        for node in runner_cfg.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert assignments == {
        "num_steps_per_env": 24,
        "max_iterations": 5000,
        "save_interval": 100,
        "experiment_name": "h2_velocity",
        "seed": 42,
    }


def test_h2_environment_contract():
    source = H2_ENV_CFG.read_text(encoding="utf-8")
    tree = parse_python(H2_ENV_CFG)
    actions_cfg = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ActionsCfg"
    )
    action_assignment = next(
        node for node in actions_cfg.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "JointPositionAction" for target in node.targets)
    )
    assert sum(
        isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "JointPositionActionCfg"
        for node in actions_cfg.body
    ) == 1
    action_keywords = {keyword.arg: keyword.value for keyword in action_assignment.value.keywords}
    assert ast.literal_eval(action_keywords["joint_names"]) == EXPECTED_JOINTS
    assert ast.literal_eval(action_keywords["preserve_order"]) is True
    assert ast.literal_eval(action_keywords["use_default_offset"]) is True
    assert ast.literal_eval(action_keywords["scale"]) == {
        ".*_hip_.*": 0.25,
        ".*_knee_joint": 0.25,
        ".*_ankle_.*": 0.25,
        "waist_.*_joint": 0.10,
    }

    foot_links = ["left_ankle_pitch_link", "right_ankle_pitch_link"]
    feet_assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "FEET_LINKS" for target in node.targets)
    )
    assert ast.literal_eval(feet_assignment.value) == foot_links
    assert 'body_names=".*ankle.*"' not in source
    assert source.count("body_names=FEET_LINKS") == 5

    assert "height_scanner" not in source
    assert "terrain_levels" not in source
    assert "joint_deviation_arms" not in source
    assert "MeshPlaneTerrainCfg(proportion=1.0)" in source
    assert source.count("MeshPlaneTerrainCfg(") == 1
    assert 'joint_names=["waist_.*_joint"]' in source
    assert 'body_names=["pelvis", "torso_link"]' in source
    commands_cfg = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "CommandsCfg"
    )
    command_assignment = next(
        node for node in commands_cfg.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "base_velocity" for target in node.targets)
    )
    command_keywords = {keyword.arg: keyword.value for keyword in command_assignment.value.keywords}

    def velocity_ranges(keyword_name):
        return {
            keyword.arg: ast.literal_eval(keyword.value)
            for keyword in command_keywords[keyword_name].keywords
        }

    assert velocity_ranges("ranges") == {
        "lin_vel_x": (-0.1, 0.1),
        "lin_vel_y": (-0.1, 0.1),
        "ang_vel_z": (-0.1, 0.1),
    }
    assert velocity_ranges("limit_ranges") == {
        "lin_vel_x": (-0.3, 1.0),
        "lin_vel_y": (-0.3, 0.3),
        "ang_vel_z": (-0.5, 0.5),
    }
    assert "num_envs=4096" in source


def test_h2_articulation_contract():
    source = UNITREE_CFG.read_text(encoding="utf-8")
    assert "def resolve_workspace_asset" in source
    assert "UNITREE_H2_CFG" in source
    assert "H2_simple.urdf" in source
    for group in ("H2_HIP", "H2_KNEE", "H2_ANKLE", "H2_WAIST"):
        assert f'"{group}"' in source


def test_h2_initial_joint_patterns_do_not_overlap_catch_all():
    tree = parse_python(UNITREE_CFG)
    assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "UNITREE_H2_CFG" for target in node.targets)
    )
    init_state = next(keyword.value for keyword in assignment.value.keywords if keyword.arg == "init_state")
    joint_pos = next(keyword.value for keyword in init_state.keywords if keyword.arg == "joint_pos")
    patterns = {ast.literal_eval(key) for key in joint_pos.keys}
    specific_patterns = {".*_hip_pitch_joint", ".*_knee_joint", ".*_ankle_pitch_joint"}
    assert specific_patterns <= patterns
    assert ".*" not in patterns
