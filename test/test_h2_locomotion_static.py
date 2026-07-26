from __future__ import annotations

import ast
import importlib.util
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


SUBMODULE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SUBMODULE_ROOT.parents[1]
PACKAGE_ROOT = SUBMODULE_ROOT / "source/unitree_rl_lab/unitree_rl_lab"
H2_URDF = WORKSPACE_ROOT / "assets/urdf/h2_description/H2_15dof.urdf"
H2_BACKPACK_URDF = WORKSPACE_ROOT / "assets/urdf/h2_description/H2_15dof_backpack.urdf"
H2_SIMPLE_URDF = WORKSPACE_ROOT / "assets/urdf/h2_description/H2_simple.urdf"
H2_FULL_URDF = WORKSPACE_ROOT / "assets/urdf/h2_description/H2_29dof.urdf"
H2_FULL_BACKPACK_URDF = WORKSPACE_ROOT / "assets/urdf/h2_description/H2_29dof_backpack.urdf"
H2_15DOF_ENV_CFG = (
    PACKAGE_ROOT / "tasks/locomotion/robots/h2/h2_15dof/velocity_env_cfg.py"
)
H2_29DOF_ENV_CFG = (
    PACKAGE_ROOT / "tasks/locomotion/robots/h2/h2_29dof/velocity_env_cfg.py"
)
H2_REGISTRY = PACKAGE_ROOT / "tasks/locomotion/robots/h2/__init__.py"
H2_15DOF_REGISTRY = (
    PACKAGE_ROOT / "tasks/locomotion/robots/h2/h2_15dof/__init__.py"
)
H2_29DOF_REGISTRY = (
    PACKAGE_ROOT / "tasks/locomotion/robots/h2/h2_29dof/__init__.py"
)
UNITREE_CFG = PACKAGE_ROOT / "assets/robots/unitree.py"
PPO_CFG = PACKAGE_ROOT / "tasks/locomotion/agents/rsl_rl_ppo_cfg.py"
H2_EVALUATION = PACKAGE_ROOT / "tasks/locomotion/robots/h2/evaluation.py"
H2_EVALUATOR = SUBMODULE_ROOT / "scripts/rsl_rl/evaluate_h2.py"
README = SUBMODULE_ROOT / "README.md"

H2_LEG_WAIST_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_roll_joint", "left_ankle_pitch_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_roll_joint", "right_ankle_pitch_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
]
H2_ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
H2_HEAD_JOINTS = ["head_pitch_joint", "head_yaw_joint"]
H2_29DOF_ACTION_JOINTS = H2_LEG_WAIST_JOINTS + H2_ARM_JOINTS
H2_31DOF_URDF_JOINTS = H2_LEG_WAIST_JOINTS + H2_HEAD_JOINTS + H2_ARM_JOINTS
H2_31DOF_SDK_JOINTS = H2_29DOF_ACTION_JOINTS + H2_HEAD_JOINTS
EXPECTED_JOINTS = H2_LEG_WAIST_JOINTS

EXPECTED_FIXED_POSE = {
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.4,
    "left_shoulder_yaw_joint": -0.4,
    "left_elbow_joint": 1.1,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.4,
    "right_shoulder_yaw_joint": 0.4,
    "right_elbow_joint": 1.1,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
    "head_pitch_joint": 0.0,
    "head_yaw_joint": 0.0,
}

EXPECTED_DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.15,
    ".*_knee_joint": 0.30,
    ".*_ankle_pitch_joint": -0.20,
}


def test_h2_readme_documents_explicit_tasks_and_deployment_boundary():
    readme = README.read_text(encoding="utf-8")

    for task_id in (
        "Unitree-H2-15dof-Velocity",
        "Unitree-H2-29dof-Velocity",
        "Unitree-H2-Velocity",
    ):
        assert task_id in readme

    for contract in (
        "31 physical joints",
        "29 policy-controlled joints",
        "15-DoF deployment",
        "must not load a 29-DoF checkpoint",
    ):
        assert contract in readme

    command_contracts = (
        ("Unitree-H2-15dof-Velocity", 30000),
        ("Unitree-H2-29dof-Velocity", 300),
        ("Unitree-H2-29dof-Velocity", 1000),
        ("Unitree-H2-29dof-Velocity", 5000),
    )
    for task_id, iterations in command_contracts:
        assert re.search(
            rf"python scripts/rsl_rl/train\.py[^\n]*"
            rf"--task {re.escape(task_id)}[^\n]*"
            rf"--max_iterations {iterations}(?:\s|$)",
            readme,
        )

    staged_gate = readme.index("Do not start the 5000-iteration run")
    formal_5000_command = readme.index("--max_iterations 5000")
    assert staged_gate < formal_5000_command


def parse_python(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def assignment_value(tree: ast.Module, name: str) -> ast.expr:
    return next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    )


def call_keyword(call: ast.Call, name: str) -> ast.expr:
    return next(keyword.value for keyword in call.keywords if keyword.arg == name)


def actuator_dict_cfgs(actuator_node: ast.Dict) -> dict[str, dict[str, object]]:
    return {
        ast.literal_eval(key): {
            keyword.arg: ast.literal_eval(keyword.value) for keyword in value.keywords
        }
        for key, value in zip(actuator_node.keys, actuator_node.values)
        if key is not None
    }


def h2_lower_body_actuator_cfgs(tree: ast.Module) -> dict[str, dict[str, object]]:
    factory = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_h2_lower_body_actuators"
    )
    return_node = next(node for node in factory.body if isinstance(node, ast.Return))
    assert isinstance(return_node.value, ast.Dict)
    return actuator_dict_cfgs(return_node.value)


def movable_joint_names(path: Path) -> list[str]:
    root = ET.parse(path).getroot()
    return [
        joint.attrib["name"]
        for joint in root.findall("joint")
        if joint.attrib["type"] in {"revolute", "continuous", "prismatic"}
    ]


def action_cfg_keywords(path: Path) -> dict[str, ast.expr]:
    tree = parse_python(path)
    actions_cfg = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ActionsCfg"
    )
    action_assignment = next(
        node
        for node in actions_cfg.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "JointPositionAction"
            for target in node.targets
        )
    )
    return {keyword.arg: keyword.value for keyword in action_assignment.value.keywords}


def parse_vector(value: str) -> tuple[float, ...]:
    return tuple(float(component) for component in value.split())


def rpy_matrix(rpy: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def axis_angle_matrix(axis: tuple[float, ...], angle: float) -> tuple[tuple[float, ...], ...]:
    norm = math.sqrt(sum(component * component for component in axis))
    x, y, z = (component / norm for component in axis)
    c, s, one_minus_c = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return (
        (c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s),
        (y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s),
        (z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c),
    )


def multiply_matrices(
    left: tuple[tuple[float, ...], ...], right: tuple[tuple[float, ...], ...]
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(sum(left[row][index] * right[index][column] for index in range(3)) for column in range(3))
        for row in range(3)
    )


def test_h2_urdf_contract():
    root = ET.parse(H2_URDF).getroot()
    assert movable_joint_names(H2_URDF) == EXPECTED_JOINTS
    assert root.find("./link[@name='left_ankle_pitch_link']") is not None
    assert root.find("./link[@name='right_ankle_pitch_link']") is not None


def test_h2_15_and_29dof_urdf_contracts():
    assert movable_joint_names(H2_URDF) == H2_LEG_WAIST_JOINTS
    assert movable_joint_names(H2_FULL_URDF) == H2_31DOF_URDF_JOINTS
    assert set(H2_31DOF_SDK_JOINTS) == set(H2_31DOF_URDF_JOINTS)
    assert set(H2_HEAD_JOINTS).isdisjoint(H2_29DOF_ACTION_JOINTS)
    assert len(H2_29DOF_ACTION_JOINTS) == 29
    assert len(set(H2_29DOF_ACTION_JOINTS)) == 29


def test_h2_backpack_asset_contracts():
    asset_dir = H2_URDF.parent
    assert not (asset_dir / "H2_stand.urdf").exists()
    assert not (asset_dir / "H2.urdf").exists()

    for base_path, backpack_path in (
        (H2_URDF, H2_BACKPACK_URDF),
        (H2_FULL_URDF, H2_FULL_BACKPACK_URDF),
    ):
        base_root = ET.parse(base_path).getroot()
        backpack_root = ET.parse(backpack_path).getroot()
        assert movable_joint_names(backpack_path) == movable_joint_names(base_path)
        assert base_root.find("./link[@name='backpack_link']") is None
        assert base_root.find("./joint[@name='backpack_fixed_joint']") is None

        backpack = backpack_root.find("./link[@name='backpack_link']")
        assert backpack is not None
        assert backpack.find("collision") is None
        assert float(backpack.find("inertial/mass").attrib["value"]) == pytest.approx(5.5)
        assert parse_vector(backpack.find("inertial/origin").attrib["xyz"]) == (0.0, 0.0, 0.0)
        assert backpack.find("inertial/inertia").attrib == {
            "ixx": "0.024298",
            "ixy": "0",
            "ixz": "-0.000132",
            "iyy": "0.013846",
            "iyz": "0",
            "izz": "0.014324",
        }
        assert parse_vector(backpack.find("visual/geometry/box").attrib["size"]) == (
            0.16,
            0.30,
            0.36,
        )

        fixed_joint = backpack_root.find("./joint[@name='backpack_fixed_joint']")
        assert fixed_joint is not None
        assert fixed_joint.attrib["type"] == "fixed"
        assert fixed_joint.find("parent").attrib["link"] == "torso_link"
        assert fixed_joint.find("child").attrib["link"] == "backpack_link"
        assert parse_vector(fixed_joint.find("origin").attrib["xyz"]) == (-0.1, 0.0, 0.1)
        assert parse_vector(fixed_joint.find("origin").attrib["rpy"]) == pytest.approx(
            (0.0, 0.0, math.pi)
        )


def test_h2_stand_preserves_movable_joint_kinematics():
    simple_root = ET.parse(H2_SIMPLE_URDF).getroot()
    stand_root = ET.parse(H2_URDF).getroot()
    for joint_name in EXPECTED_JOINTS:
        simple = simple_root.find(f"./joint[@name='{joint_name}']")
        stand = stand_root.find(f"./joint[@name='{joint_name}']")
        assert simple is not None and stand is not None
        assert stand.attrib["type"] == simple.attrib["type"]
        for child_name in ("parent", "child", "origin", "axis", "limit"):
            simple_child = simple.find(child_name)
            stand_child = stand.find(child_name)
            assert simple_child is not None and stand_child is not None
            assert stand_child.attrib == simple_child.attrib


def test_h2_stand_fixed_upper_body_pose_matches_full_urdf():
    full_root = ET.parse(H2_FULL_URDF).getroot()
    stand_root = ET.parse(H2_URDF).getroot()
    for joint_name, joint_position in EXPECTED_FIXED_POSE.items():
        source = full_root.find(f"./joint[@name='{joint_name}']")
        stand = stand_root.find(f"./joint[@name='{joint_name}']")
        assert source is not None and stand is not None
        assert stand.attrib["type"] == "fixed"
        assert stand.find("axis") is None
        assert stand.find("limit") is None
        assert stand.find("parent").attrib == source.find("parent").attrib
        assert stand.find("child").attrib == source.find("child").attrib

        source_origin = source.find("origin")
        stand_origin = stand.find("origin")
        assert source_origin is not None and stand_origin is not None
        assert parse_vector(stand_origin.attrib["xyz"]) == pytest.approx(
            parse_vector(source_origin.attrib["xyz"]), abs=1.0e-9
        )
        source_rotation = rpy_matrix(parse_vector(source_origin.attrib["rpy"]))
        joint_rotation = axis_angle_matrix(parse_vector(source.find("axis").attrib["xyz"]), joint_position)
        expected_rotation = multiply_matrices(source_rotation, joint_rotation)
        actual_rotation = rpy_matrix(parse_vector(stand_origin.attrib["rpy"]))
        for actual_row, expected_row in zip(actual_rotation, expected_rotation):
            assert actual_row == pytest.approx(expected_row, abs=1.0e-8)


def test_h2_python_files_exist_and_parse():
    for path in (H2_15DOF_ENV_CFG, H2_15DOF_REGISTRY, H2_REGISTRY, UNITREE_CFG, PPO_CFG):
        assert path.is_file(), path
        parse_python(path)


def test_h2_split_environment_files_exist_and_parse():
    for path in (H2_15DOF_ENV_CFG, H2_29DOF_ENV_CFG):
        assert path.is_file(), path
        parse_python(path)


def test_h2_action_dimensions_and_order_are_explicit():
    for path, expected_joints in (
        (H2_15DOF_ENV_CFG, H2_LEG_WAIST_JOINTS),
        (H2_29DOF_ENV_CFG, H2_29DOF_ACTION_JOINTS),
    ):
        assert path.is_file(), path
        keywords = action_cfg_keywords(path)
        joint_names = keywords["joint_names"]
        if isinstance(joint_names, ast.Name):
            joint_names = assignment_value(parse_python(path), joint_names.id)
        assert ast.literal_eval(joint_names) == expected_joints
        assert ast.literal_eval(keywords["preserve_order"]) is True


def test_h2_registration_and_runner_contract():
    root_registry = parse_python(H2_REGISTRY)
    imports = [
        alias.name
        for node in root_registry.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]
    assert imports == ["h2_15dof", "h2_29dof"]

    registry_tree = parse_python(H2_15DOF_REGISTRY)
    register_helper = next(
        node
        for node in registry_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_register"
    )
    register_call = next(
        node.value
        for node in register_helper.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "register"
    )
    register_keywords = {keyword.arg: keyword.value for keyword in register_call.keywords}
    assert ast.unparse(register_keywords["id"]) == "task_id"
    registry_kwargs = register_keywords["kwargs"]
    kwargs = {
        ast.literal_eval(key): value
        for key, value in zip(registry_kwargs.keys, registry_kwargs.values)
    }
    assert {
        key: ast.literal_eval(kwargs[key])
        for key in ("env_cfg_entry_point", "play_env_cfg_entry_point")
    } == {
        "env_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.robots.h2.h2_15dof.velocity_env_cfg:"
            "RobotEnvCfg"
        ),
        "play_env_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.robots.h2.h2_15dof.velocity_env_cfg:"
            "RobotPlayEnvCfg"
        ),
    }
    assert ast.unparse(kwargs["rsl_rl_cfg_entry_point"]) == "runner_cfg_entry_point"
    registrations = [
        tuple(ast.literal_eval(argument) for argument in node.value.args)
        for node in registry_tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_register"
    ]
    assert registrations == [
        (
            "Unitree-H2-15dof-Velocity",
            "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:"
            "H2_15DOFPPORunnerCfg",
        ),
        (
            "Unitree-H2-Velocity",
            "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:H2PPORunnerCfg",
        ),
    ]

    registry_tree = parse_python(H2_29DOF_REGISTRY)
    register_call = next(
        node.value
        for node in registry_tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "register"
    )
    register_keywords = {keyword.arg: keyword.value for keyword in register_call.keywords}
    assert ast.literal_eval(register_keywords["id"]) == "Unitree-H2-29dof-Velocity"
    registry_kwargs = register_keywords["kwargs"]
    kwargs = {
        ast.literal_eval(key): ast.literal_eval(value)
        for key, value in zip(registry_kwargs.keys, registry_kwargs.values)
    }
    assert kwargs == {
        "env_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.robots.h2.h2_29dof.velocity_env_cfg:"
            "RobotEnvCfg"
        ),
        "play_env_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.robots.h2.h2_29dof.velocity_env_cfg:"
            "RobotPlayEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": (
            "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:"
            "H2_29DOFPPORunnerCfg"
        ),
    }

    tree = parse_python(PPO_CFG)
    expected_runners = {
        "H2_15DOFPPORunnerCfg": {
            "num_steps_per_env": 24,
            "max_iterations": 30000,
            "save_interval": 100,
            "experiment_name": "h2_15dof_velocity",
        },
        "H2_29DOFPPORunnerCfg": {
            "num_steps_per_env": 24,
            "max_iterations": 5000,
            "save_interval": 100,
            "experiment_name": "h2_29dof_velocity",
        },
        "H2PPORunnerCfg": {
            "num_steps_per_env": 24,
            "max_iterations": 30000,
            "save_interval": 100,
            "experiment_name": "h2_velocity",
        },
    }
    for class_name, expected_assignments in expected_runners.items():
        runner_cfg = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        assert [base.id for base in runner_cfg.bases if isinstance(base, ast.Name)] == [
            "BasePPORunnerCfg"
        ]
        assert [
            decorator.id
            for decorator in runner_cfg.decorator_list
            if isinstance(decorator, ast.Name)
        ] == ["configclass"]
        assignments = {
            target.id: ast.literal_eval(node.value)
            for node in runner_cfg.body
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        assert assignments == expected_assignments
        assert not any(
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id in {"policy", "algorithm", "clip_actions"}
                for target in node.targets
            )
            for node in runner_cfg.body
        )


def test_h2_environment_contract():
    source = H2_15DOF_ENV_CFG.read_text(encoding="utf-8")
    tree = parse_python(H2_15DOF_ENV_CFG)
    assert (
        "from unitree_rl_lab.assets.robots.unitree import "
        "H2_15DOF_URDF_PATH, UNITREE_H2_15DOF_CFG as ROBOT_CFG"
    ) in source
    assert "asset_path = Path(H2_15DOF_URDF_PATH).resolve()" in source
    assert '"Unitree-H2-15dof-Velocity asset not found at "' in source
    assert "from the complete legged_rl workspace." in source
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
    assert source.count("body_names=FEET_LINKS") == 6
    assert 'body_names=".*ankle_roll.*"' not in source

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
        "lin_vel_x": (0.2, 0.3),
        "lin_vel_y": (0.0, 0.0),
        "ang_vel_z": (-0.5, 0.5),
    }
    assert velocity_ranges("limit_ranges") == {
        "lin_vel_x": (-0.3, 0.5),
        "lin_vel_y": (-0.3, 0.3),
        "ang_vel_z": (-0.5, 0.5),
    }
    assert ast.literal_eval(command_keywords["rel_standing_envs"]) == 0.2
    assert "push_robot = None" in source
    assert source.count("self.history_length = 5") == 2
    assert "gait_phase = ObsTerm" not in source
    assert "num_envs=4096" in source


def test_h2_reward_curriculum_and_play_contract():
    source = H2_15DOF_ENV_CFG.read_text(encoding="utf-8")

    assert "track_lin_vel_xy = RewTerm(" in source
    assert "track_ang_vel_z = RewTerm(" in source
    assert "feet_clearance = RewTerm(" in source
    assert "feet_contact_without_cmd = RewTerm(" in source
    assert 'func=mdp.feet_contact_without_cmd' in source
    assert '"command_name": "base_velocity"' in source
    assert "lin_vel_x=(0.2, 0.3)" in source
    assert "weight=1.3" in source
    assert "weight=1.0" in source
    assert "weight=-2.5e-8" in source
    assert "weight=-0.002" in source
    assert "weight=-2.0" in source
    assert 'weight=-10.0, params={"target_height": 0.97}' in source
    assert 'params={"minimum_height": 0.5}' in source
    assert '"period": 0.8' in source
    assert "ang_vel_cmd_levels = CurrTerm(mdp.ang_vel_cmd_levels)" in source

    play_cfg = source.split("class RobotPlayEnvCfg", maxsplit=1)[1]
    assert "self.observations.policy.enable_corruption = False" in play_cfg
    assert "self.events.push_robot = None" in play_cfg
    assert "self.events.physics_material = None" in play_cfg
    assert "self.events.add_base_mass = None" in play_cfg


def test_h2_29dof_observation_reward_and_validation_contract():
    source = H2_29DOF_ENV_CFG.read_text(encoding="utf-8")
    tree = parse_python(H2_29DOF_ENV_CFG)
    robot_import = next(
        node for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "unitree_rl_lab.assets.robots.unitree"
    )
    assert [(alias.name, alias.asname) for alias in robot_import.names] == [
        ("H2_29DOF_URDF_PATH", None),
        ("H2_31DOF_URDF_JOINTS", None),
        ("UNITREE_H2_29DOF_CFG", "ROBOT_CFG"),
    ]
    assert ast.literal_eval(assignment_value(tree, "H2_29DOF_ACTION_JOINTS")) == (
        H2_29DOF_ACTION_JOINTS
    )

    action_keywords = action_cfg_keywords(H2_29DOF_ENV_CFG)
    assert ast.literal_eval(action_keywords["scale"]) == {
        ".*_hip_.*": 0.25,
        ".*_knee_joint": 0.25,
        ".*_ankle_.*": 0.25,
        "waist_.*_joint": 0.10,
        ".*_shoulder_pitch_joint": 0.15,
        ".*_shoulder_(roll|yaw)_joint": 0.12,
        ".*_elbow_joint": 0.15,
        ".*_wrist_roll_joint": 0.08,
        ".*_wrist_(pitch|yaw)_joint": 0.04,
    }
    observations = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ObservationsCfg"
    )
    groups = {
        node.name: node for node in observations.body if isinstance(node, ast.ClassDef)
    }

    def observation_asset_joints(group_name: str, term_name: str) -> tuple[list[str], bool]:
        assignment = next(
            node for node in groups[group_name].body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == term_name for target in node.targets)
        )
        params = call_keyword(assignment.value, "params")
        asset_cfg = next(
            value for key, value in zip(params.keys, params.values)
            if ast.literal_eval(key) == "asset_cfg"
        )
        joint_names = call_keyword(asset_cfg, "joint_names")
        if isinstance(joint_names, ast.Name):
            if joint_names.id == "H2_31DOF_URDF_JOINTS":
                resolved_joint_names = H2_31DOF_URDF_JOINTS
            else:
                resolved_joint_names = ast.literal_eval(assignment_value(tree, joint_names.id))
        else:
            resolved_joint_names = ast.literal_eval(joint_names)
        return (
            resolved_joint_names,
            ast.literal_eval(call_keyword(asset_cfg, "preserve_order")),
        )

    for term_name in ("joint_pos_rel", "joint_vel_rel"):
        assert observation_asset_joints("PolicyCfg", term_name) == (
            H2_29DOF_ACTION_JOINTS, True
        )
    for term_name in ("joint_pos_rel", "joint_vel_rel", "joint_effort"):
        assert observation_asset_joints("CriticCfg", term_name) == (
            H2_31DOF_URDF_JOINTS, True
        )
    policy_term_dimensions = {
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "velocity_commands": 3,
        "joint_pos_rel": len(observation_asset_joints("PolicyCfg", "joint_pos_rel")[0]),
        "joint_vel_rel": len(observation_asset_joints("PolicyCfg", "joint_vel_rel")[0]),
        "last_action": len(H2_29DOF_ACTION_JOINTS),
    }
    assert policy_term_dimensions == {
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "velocity_commands": 3,
        "joint_pos_rel": 29,
        "joint_vel_rel": 29,
        "last_action": 29,
    }
    actor_frame_dimension = sum(policy_term_dimensions.values())
    assert actor_frame_dimension == 96
    history_assignment = next(
        node for node in ast.walk(groups["PolicyCfg"])
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == "history_length"
            for target in node.targets
        )
    )
    assert ast.literal_eval(history_assignment.value) == 5
    assert actor_frame_dimension * ast.literal_eval(history_assignment.value) == 480

    rewards = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RewardsCfg"
    )
    reward_terms = {
        target.id: node.value
        for node in rewards.body if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }
    expected = {
        "joint_deviation_shoulders": (
            "mdp.joint_deviation_l1", -0.10, [".*_shoulder_.*_joint"]
        ),
        "joint_deviation_elbows": ("mdp.joint_deviation_l1", -0.10, [".*_elbow_joint"]),
        "joint_deviation_wrists": (
            "mdp.joint_deviation_l1", -0.20, [".*_wrist_.*_joint"]
        ),
        "head_pose_deviation": (
            "mdp.joint_deviation_l1", -0.50, ["head_(pitch|yaw)_joint"]
        ),
        "upper_body_joint_vel": (
            "mdp.joint_vel_l2", -0.001,
            [".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"],
        ),
        "upper_body_joint_acc": (
            "mdp.joint_acc_l2", -2.5e-8,
            [".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"],
        ),
    }
    for name, (func, weight, selector) in expected.items():
        term = reward_terms[name]
        assert ast.unparse(call_keyword(term, "func")) == func
        assert ast.literal_eval(call_keyword(term, "weight")) == weight
        params = call_keyword(term, "params")
        asset_cfg = next(
            value for key, value in zip(params.keys, params.values)
            if ast.literal_eval(key) == "asset_cfg"
        )
        assert ast.literal_eval(call_keyword(asset_cfg, "joint_names")) == selector
    assert ast.unparse(call_keyword(reward_terms["energy"], "func")) == "mdp.energy"
    assert ast.literal_eval(call_keyword(reward_terms["energy"], "weight")) == -2e-5
    assert sum(name == "action_rate" for name in reward_terms) == 1

    assert "asset_path = Path(H2_29DOF_URDF_PATH).resolve()" in source
    assert '"Unitree-H2-29dof-Velocity asset not found at "' in source
    assert "from the complete legged_rl workspace." in source
    assert "len(H2_31DOF_URDF_JOINTS) != 31" in source
    assert "len(H2_29DOF_ACTION_JOINTS) != 29" in source
    assert "set(H2_31DOF_URDF_JOINTS) - set(H2_29DOF_ACTION_JOINTS)" in source


def test_h2_articulation_contract():
    tree = parse_python(UNITREE_CFG)
    path_calls = {
        name: assignment_value(tree, name)
        for name in ("H2_15DOF_URDF_RELATIVE_PATH", "H2_29DOF_URDF_RELATIVE_PATH")
    }
    assert {
        name: Path(ast.literal_eval(call.args[0])) for name, call in path_calls.items()
    } == {
        "H2_15DOF_URDF_RELATIVE_PATH": Path(
            "assets/urdf/h2_description/H2_15dof_backpack.urdf"
        ),
        "H2_29DOF_URDF_RELATIVE_PATH": Path(
            "assets/urdf/h2_description/H2_29dof_backpack.urdf"
        ),
    }
    assert ast.unparse(assignment_value(tree, "H2_15DOF_URDF_PATH")) == (
        "resolve_workspace_asset(H2_15DOF_URDF_RELATIVE_PATH)"
    )
    assert ast.unparse(assignment_value(tree, "H2_29DOF_URDF_PATH")) == (
        "resolve_workspace_asset(H2_29DOF_URDF_RELATIVE_PATH)"
    )
    assert ast.unparse(assignment_value(tree, "H2_URDF_RELATIVE_PATH")) == (
        "H2_15DOF_URDF_RELATIVE_PATH"
    )
    assert ast.unparse(assignment_value(tree, "H2_URDF_PATH")) == "H2_15DOF_URDF_PATH"
    assert ast.unparse(assignment_value(tree, "UNITREE_H2_CFG")) == "UNITREE_H2_15DOF_CFG.copy()"

    articulation = assignment_value(tree, "UNITREE_H2_15DOF_CFG")
    assert isinstance(articulation, ast.Call)
    spawn = call_keyword(articulation, "spawn")
    assert ast.unparse(call_keyword(spawn, "asset_path")) == "H2_15DOF_URDF_PATH"
    assert ast.unparse(call_keyword(articulation, "actuators")) == "_h2_lower_body_actuators()"
    assert ast.unparse(call_keyword(articulation, "joint_sdk_names")) == (
        "H2_15DOF_SDK_JOINTS.copy()"
    )
    assert ast.unparse(assignment_value(tree, "H2_15DOF_SDK_JOINTS")) == (
        "H2_31DOF_SDK_JOINTS[:15]"
    )
    actuators = h2_lower_body_actuator_cfgs(tree)
    assert actuators == {
        "H2_HIP": {
            "joint_names_expr": [".*_hip_.*"], "effort_limit": 360.0,
            "velocity_limit": 20.0, "stiffness": 300.0, "damping": 5.0, "armature": 0.01,
        },
        "H2_KNEE": {
            "joint_names_expr": [".*_knee_joint"], "effort_limit": 360.0,
            "velocity_limit": 20.0, "stiffness": 300.0, "damping": 5.0, "armature": 0.01,
        },
        "H2_ANKLE_ROLL": {
            "joint_names_expr": [".*_ankle_roll_joint"], "effort_limit": 19.0,
            "velocity_limit": 28.61, "stiffness": 60.0, "damping": 3.0, "armature": 0.01,
        },
        "H2_ANKLE_PITCH": {
            "joint_names_expr": [".*_ankle_pitch_joint"], "effort_limit": 66.88,
            "velocity_limit": 28.61, "stiffness": 60.0, "damping": 3.0, "armature": 0.01,
        },
        "H2_WAIST_YAW": {
            "joint_names_expr": ["waist_yaw_joint"], "effort_limit": 120.0,
            "velocity_limit": 28.375, "stiffness": 300.0, "damping": 5.0, "armature": 0.01,
        },
        "H2_WAIST_ROLL_PITCH": {
            "joint_names_expr": ["waist_(roll|pitch)_joint"], "effort_limit": 180.0,
            "velocity_limit": 28.375, "stiffness": 300.0, "damping": 5.0, "armature": 0.01,
        },
    }


def test_h2_29dof_articulation_pose_sdk_order_and_actuator_limits():
    tree = parse_python(UNITREE_CFG)
    assert ast.literal_eval(assignment_value(tree, "H2_31DOF_URDF_JOINTS")) == H2_31DOF_URDF_JOINTS
    assert ast.literal_eval(assignment_value(tree, "H2_31DOF_SDK_JOINTS")) == H2_31DOF_SDK_JOINTS

    articulation = assignment_value(tree, "UNITREE_H2_29DOF_CFG")
    assert isinstance(articulation, ast.Call)
    spawn = call_keyword(articulation, "spawn")
    assert ast.unparse(call_keyword(spawn, "asset_path")) == "H2_29DOF_URDF_PATH"
    init_state = call_keyword(articulation, "init_state")
    assert ast.literal_eval(call_keyword(init_state, "pos")) == (0.0, 0.0, 1.05)
    assert ast.literal_eval(call_keyword(init_state, "joint_vel")) == {".*": 0.0}
    joint_pos = call_keyword(init_state, "joint_pos")
    positions = {
        ast.literal_eval(key): ast.literal_eval(value)
        for key, value in zip(joint_pos.keys, joint_pos.values)
    }
    assert positions == {
        **EXPECTED_DEFAULT_JOINT_POS,
        "left_shoulder_roll_joint": 0.40,
        "right_shoulder_roll_joint": -0.40,
        "left_shoulder_yaw_joint": -0.40,
        "right_shoulder_yaw_joint": 0.40,
        ".*_elbow_joint": 1.10,
        "head_(pitch|yaw)_joint": 0.0,
    }
    assert ".*" not in positions
    assert ast.unparse(call_keyword(articulation, "joint_sdk_names")) == (
        "H2_31DOF_SDK_JOINTS.copy()"
    )

    expected_upper_actuators = {
        "H2_SHOULDER_PITCH": {
            "joint_names_expr": [".*_shoulder_pitch_joint"], "effort_limit": 130.0,
            "velocity_limit": 21.9, "stiffness": 80.0, "damping": 3.0, "armature": 0.01,
        },
        "H2_SHOULDER_ROLL_YAW": {
            "joint_names_expr": [".*_shoulder_(roll|yaw)_joint"], "effort_limit": 60.0,
            "velocity_limit": 18.7, "stiffness": 60.0, "damping": 2.0, "armature": 0.01,
        },
        "H2_ELBOW_WRIST_ROLL": {
            "joint_names_expr": [".*_(elbow|wrist_roll)_joint"], "effort_limit": 60.0,
            "velocity_limit": 18.7, "stiffness": 40.0, "damping": 2.0, "armature": 0.01,
        },
        "H2_WRIST_PITCH_YAW": {
            "joint_names_expr": [".*_wrist_(pitch|yaw)_joint"], "effort_limit": 10.0,
            "velocity_limit": 37.7, "stiffness": 20.0, "damping": 1.0, "armature": 0.01,
        },
        "H2_HEAD": {
            "joint_names_expr": ["head_(pitch|yaw)_joint"], "effort_limit": 50.0,
            "velocity_limit": 10.0, "stiffness": 40.0, "damping": 4.0, "armature": 0.01,
        },
    }
    actuator_node = call_keyword(articulation, "actuators")
    assert isinstance(actuator_node, ast.Dict)
    assert sum(
        key is None and ast.unparse(value) == "_h2_lower_body_actuators()"
        for key, value in zip(actuator_node.keys, actuator_node.values)
    ) == 1
    lower_actuators = h2_lower_body_actuator_cfgs(tree)
    actuators = {**lower_actuators, **actuator_dict_cfgs(actuator_node)}
    lower_actuator_names = {
        "H2_HIP", "H2_KNEE", "H2_ANKLE_ROLL", "H2_ANKLE_PITCH",
        "H2_WAIST_YAW", "H2_WAIST_ROLL_PITCH",
    }
    assert set(actuators) == {
        "H2_HIP", "H2_KNEE", "H2_ANKLE_ROLL", "H2_ANKLE_PITCH",
        "H2_WAIST_YAW", "H2_WAIST_ROLL_PITCH", *expected_upper_actuators,
    }
    assert {name: actuators[name] for name in lower_actuator_names} == lower_actuators
    for name, expected in expected_upper_actuators.items():
        assert actuators[name] == expected

    urdf_root = ET.parse(H2_FULL_URDF).getroot()
    urdf_limits = {
        joint.attrib["name"]: {
            key: float(joint.find("limit").attrib[key]) for key in ("effort", "velocity")
        }
        for joint in urdf_root.findall("joint")
        if joint.attrib["type"] != "fixed"
    }
    matches = {joint: [] for joint in H2_31DOF_URDF_JOINTS}
    for actuator_name, actuator in actuators.items():
        assert actuator["armature"] == 0.01
        for expression in actuator["joint_names_expr"]:
            for joint_name in matches:
                if re.fullmatch(expression, joint_name):
                    matches[joint_name].append(actuator_name)
                    assert actuator["effort_limit"] <= urdf_limits[joint_name]["effort"]
                    assert actuator["velocity_limit"] <= urdf_limits[joint_name]["velocity"]
    assert all(len(actuator_names) == 1 for actuator_names in matches.values()), matches


def test_h2_evaluation_accumulator_uses_active_valid_samples_and_episode_masks():
    assert H2_EVALUATION.is_file(), H2_EVALUATION
    spec = importlib.util.spec_from_file_location("h2_evaluation", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    accumulator = module.H2EvaluationAccumulator(num_envs=2)
    accumulator.update(
        command_velocity=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        measured_velocity=[[1.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]],
        active_mask=[True, True],
        undesired_contact_mask=[False, True],
    )
    accumulator.update(
        command_velocity=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        measured_velocity=[[0.0, 2.0, 1.0], [9.0, 9.0, 9.0]],
        active_mask=[True, False],
        undesired_contact_mask=[True, True],
    )

    summary = accumulator.summary()
    assert summary.keys() == {
        "survival_rate",
        "linear_velocity_rmse",
        "yaw_velocity_rmse",
        "undesired_contact_episode_rate",
        "invalid_count",
    }
    assert summary["survival_rate"] == 0.5
    assert math.isclose(summary["linear_velocity_rmse"], math.sqrt(2.5))
    assert math.isclose(summary["yaw_velocity_rmse"], math.sqrt(0.5))
    assert summary["undesired_contact_episode_rate"] == 1.0
    assert summary["invalid_count"] == 1


def test_h2_upper_body_diagnostics_formula_and_merge():
    spec = importlib.util.spec_from_file_location("h2_upper_body", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    diagnostics = module.H2UpperBodyDiagnostics(
        shoulder_indices=[0],
        elbow_indices=[1],
        wrist_indices=[2],
        head_indices=[3, 4],
        controlled_joint_indices=[0, 1, 2],
        action_limits=[1.0, 1.0, 1.0],
    )
    diagnostics.update(
        joint_velocity=[[2.0, 3.0, 4.0, 0.1, 0.2]],
        joint_position=[[0.0, 0.0, 0.0, 0.1, -0.1]],
        actions=[[1.0, 0.5, -1.0]],
        joint_effort=[[1.0, 2.0, 3.0, 0.0, 0.0]],
        active_mask=[True],
    )
    summary = diagnostics.summary()
    assert summary["shoulder_rms_velocity"] == pytest.approx(2.0)
    assert summary["elbow_rms_velocity"] == pytest.approx(3.0)
    assert summary["wrist_rms_velocity"] == pytest.approx(4.0)
    assert summary["head_angle_rms"] == pytest.approx(0.1)
    assert summary["action_saturation_rate"] == pytest.approx(2.0 / 3.0)
    assert summary["mean_abs_joint_power"] == pytest.approx(20.0 / 3.0)
    assert summary["invalid_count"] == 0

    other = module.H2UpperBodyDiagnostics(
        shoulder_indices=[0],
        elbow_indices=[1],
        wrist_indices=[2],
        head_indices=[3, 4],
        controlled_joint_indices=[0, 1, 2],
        action_limits=[1.0, 1.0, 1.0],
    )
    other.update(
        joint_velocity=[[4.0, 6.0, 8.0, 0.0, 0.0]],
        joint_position=[[0.0] * 5],
        actions=[[0.0, 0.0, 0.0]],
        joint_effort=[[0.0] * 5],
        active_mask=[True],
    )
    diagnostics.merge(other)
    merged = diagnostics.summary()
    assert merged["shoulder_rms_velocity"] == pytest.approx(math.sqrt(10.0))
    assert merged["elbow_rms_velocity"] == pytest.approx(math.sqrt(22.5))
    assert merged["wrist_rms_velocity"] == pytest.approx(math.sqrt(40.0))
    assert merged["action_saturation_rate"] == pytest.approx(1.0 / 3.0)


def test_h2_upper_body_diagnostics_ignores_inactive_and_nonfinite_scalars():
    spec = importlib.util.spec_from_file_location("h2_upper_body_invalid", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    diagnostics = module.H2UpperBodyDiagnostics(
        shoulder_indices=[0],
        elbow_indices=[1],
        wrist_indices=[2],
        head_indices=[3],
        controlled_joint_indices=[0, 1, 2],
        action_limits=[1.0, 1.0, 1.0],
    )
    diagnostics.update(
        joint_velocity=[[2.0, float("nan"), 4.0, 0.0], [99.0] * 4],
        joint_position=[[0.0, 0.0, 0.0, 0.2], [99.0] * 4],
        actions=[[1.0, float("inf"), 0.0], [99.0] * 3],
        joint_effort=[[1.0, 2.0, float("nan"), 0.0], [99.0] * 4],
        active_mask=[True, False],
    )
    summary = diagnostics.summary()
    assert summary["shoulder_rms_velocity"] == pytest.approx(2.0)
    assert summary["wrist_rms_velocity"] == pytest.approx(4.0)
    assert summary["head_angle_rms"] == pytest.approx(0.2)
    assert summary["action_saturation_rate"] == pytest.approx(0.5)
    assert summary["mean_abs_joint_power"] == pytest.approx(2.0)
    assert summary["invalid_count"] > 0


def test_h2_upper_body_diagnostics_rejects_shapes_and_empty_samples():
    spec = importlib.util.spec_from_file_location("h2_upper_body_empty", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    diagnostics = module.H2UpperBodyDiagnostics(
        shoulder_indices=[0],
        elbow_indices=[1],
        wrist_indices=[2],
        head_indices=[3],
        controlled_joint_indices=[0, 1, 2],
        action_limits=[1.0, 1.0, 1.0],
    )
    with pytest.raises(ValueError, match="one row per environment"):
        diagnostics.update([[0.0] * 4], [[0.0] * 4], [[0.0] * 3], [[0.0] * 4], [])
    diagnostics.update(
        [[0.0] * 4], [[0.0] * 4], [[0.0] * 3], [[0.0] * 4], [False]
    )
    with pytest.raises(ValueError, match="no active finite upper-body samples"):
        diagnostics.summary()


def test_h2_upper_body_diagnostics_device_backend_accepts_tensors():
    torch = pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("h2_upper_body_device", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    diagnostics = module.H2UpperBodyDiagnostics(
        shoulder_indices=[0],
        elbow_indices=[1],
        wrist_indices=[2],
        head_indices=[3],
        controlled_joint_indices=[0, 1, 2],
        action_limits=[1.0, 1.0, 1.0],
        device="cpu",
    )
    diagnostics.update(
        joint_velocity=torch.tensor([[2.0, 3.0, 4.0, 0.0]]),
        joint_position=torch.tensor([[0.0, 0.0, 0.0, 0.1]]),
        actions=torch.tensor([[1.0, 0.5, -1.0]]),
        joint_effort=torch.tensor([[1.0, 2.0, 3.0, 0.0]]),
        active_mask=torch.tensor([True]),
    )
    assert diagnostics.summary()["mean_abs_joint_power"] == pytest.approx(20.0 / 3.0)


def test_h2_upper_body_diagnostics_saturation_boundary_is_inclusive():
    spec = importlib.util.spec_from_file_location("h2_upper_body_boundary", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    diagnostics = module.H2UpperBodyDiagnostics(
        shoulder_indices=[0],
        elbow_indices=[1],
        wrist_indices=[2],
        head_indices=[3],
        controlled_joint_indices=[0, 1, 2, 3],
        action_limits=[1.0, 1.0, 2.0, 2.0],
    )
    diagnostics.update(
        joint_velocity=[[0.0] * 4],
        joint_position=[[0.0] * 4],
        actions=[[0.98, 0.979999, -1.96, -1.959999]],
        joint_effort=[[0.0] * 4],
        active_mask=[True],
    )
    assert diagnostics.summary()["action_saturation_rate"] == pytest.approx(0.5)


def test_h2_joint_index_mapping_handles_interleaved_and_shuffled_robot_order():
    spec = importlib.util.spec_from_file_location("h2_joint_mapping", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    urdf_order = H2_LEG_WAIST_JOINTS + H2_HEAD_JOINTS + H2_ARM_JOINTS
    controlled = module.resolve_joint_indices(urdf_order, H2_29DOF_ACTION_JOINTS)
    heads = module.resolve_joint_indices(urdf_order, H2_HEAD_JOINTS)
    assert [urdf_order[index] for index in controlled] == H2_29DOF_ACTION_JOINTS
    assert controlled == list(range(15)) + list(range(17, 31))
    assert heads == [15, 16]

    shuffled_order = urdf_order[::2] + urdf_order[1::2]
    shuffled_controlled = module.resolve_joint_indices(
        shuffled_order, H2_29DOF_ACTION_JOINTS
    )
    shuffled_heads = module.resolve_joint_indices(shuffled_order, H2_HEAD_JOINTS)
    assert [
        shuffled_order[index] for index in shuffled_controlled
    ] == H2_29DOF_ACTION_JOINTS
    assert [shuffled_order[index] for index in shuffled_heads] == H2_HEAD_JOINTS


def test_h2_joint_index_mapping_rejects_missing_and_duplicate_names():
    spec = importlib.util.spec_from_file_location("h2_joint_mapping_errors", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(ValueError, match="missing robot joint names"):
        module.resolve_joint_indices(["left_elbow_joint"], H2_HEAD_JOINTS)
    with pytest.raises(ValueError, match="duplicate robot joint names"):
        module.resolve_joint_indices(
            ["head_pitch_joint", "head_pitch_joint"], ["head_pitch_joint"]
        )
    with pytest.raises(ValueError, match="duplicate expected joint names"):
        module.resolve_joint_indices(
            H2_HEAD_JOINTS, ["head_pitch_joint", "head_pitch_joint"]
        )


def test_h2_evaluator_cli_scenarios_schema_and_acceptance_contract():
    assert H2_EVALUATOR.is_file(), H2_EVALUATOR
    source = H2_EVALUATOR.read_text(encoding="utf-8")
    parse_python(H2_EVALUATOR)

    assert 'default="Unitree-H2-Velocity"' in source
    assert 'parser.add_argument("--checkpoint", required=True' in source
    assert 'parser.add_argument("--num_envs", type=int, default=256' in source
    assert 'parser.add_argument("--duration", type=float, default=20.0' in source
    assert 'parser.add_argument("--seed", type=int, default=42' in source
    assert 'parser.add_argument("--output", type=str, default=None' in source
    for scenario in (
            '"stand": (0.0, 0.0, 0.0)',
            '"forward": (0.5, 0.0, 0.0)',
            '"backward": (-0.3, 0.0, 0.0)',
            '"left": (0.0, 0.3, 0.0)',
            '"right": (0.0, -0.3, 0.0)',
            '"yaw_left": (0.0, 0.0, 0.5)',
            '"yaw_right": (0.0, 0.0, -0.5)',
        '"mixed": None',
    ):
        assert scenario in source

    assert 'command_manager.get_term("base_velocity").vel_command_b' in source
    assert "root_lin_vel_b" in source
    assert "root_ang_vel_b" in source
    assert "net_forces_w_history" in source
    assert "robot.data.soft_joint_pos_limits" in source
    assert "soft_limits[..., 0] - 1.0e-6" in source
    assert "soft_limits[..., 1] + 1.0e-6" in source
    assert "state_sample_mask=" in source
    assert "manager_env._reset_idx = reset_with_capture" in source
    assert "manager_env._reset_idx = self._original_reset_idx" in source
    assert "capture.restore()" in source
    assert "enable_corruption = False" in source
    for event in ("push_robot", "physics_material", "add_base_mass"):
        assert f"env_cfg.events.{event} = None" in source
    assert '"checkpoint":' in source
    assert '"scenarios":' in source
    assert '"aggregate":' in source
    assert '"passed":' in source
    assert '"survival_rate": 0.95' in source
    assert '"linear_velocity_rmse": 0.25' in source
    assert '"yaw_velocity_rmse": 0.30' in source
    assert '"undesired_contact_episode_rate": 1.0' in source
    assert "return 0 if result[\"passed\"] else 1" in source
    assert "return 2" in source
    assert "finally:" in source


def test_h2_evaluator_upper_body_diagnostics_are_29dof_only_and_name_mapped():
    source = H2_EVALUATOR.read_text(encoding="utf-8")
    assert "H2UpperBodyDiagnostics" in source
    assert 'args_cli.task == "Unitree-H2-29dof-Velocity"' in source
    assert source.count("resolve_joint_indices(") == 5
    assert "H2_29DOF_ACTION_JOINTS" in source
    assert "controlled_joint_indices=list(range(29))" not in source
    assert '"upper_body"' in source
    assert "upper_body is not None" in source
    assert "upper_body_aggregate.merge" in source


def test_h2_evaluation_accumulator_accepts_explicit_invalid_mask():
    spec = importlib.util.spec_from_file_location("h2_evaluation_invalid", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    accumulator = module.H2EvaluationAccumulator(num_envs=1)
    accumulator.update(
        command_velocity=[[0.0, 0.0, 0.0]],
        measured_velocity=[[0.0, 0.0, 0.0]],
        active_mask=[True],
        undesired_contact_mask=[False],
        invalid_mask=[True],
    )
    with pytest.raises(ValueError, match="no active finite"):
        accumulator.summary()


def test_h2_evaluation_counts_terminal_step_but_marks_environment_not_survived():
    spec = importlib.util.spec_from_file_location("h2_evaluation_terminal", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    accumulator = module.H2EvaluationAccumulator(num_envs=2)
    accumulator.update(
        command_velocity=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        measured_velocity=[[100.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        active_mask=[True, True],
        state_sample_mask=[False, True],
        survivor_mask=[False, True],
        undesired_contact_mask=[True, False],
        invalid_mask=[True, False],
    )

    summary = accumulator.summary()
    assert summary == {
        "survival_rate": 0.5,
        "linear_velocity_rmse": 1.0,
        "yaw_velocity_rmse": 0.0,
        "undesired_contact_episode_rate": 0.5,
        "invalid_count": 1,
    }


def test_h2_joint_limit_invalid_mask_handles_tolerance_and_nonfinite_values():
    spec = importlib.util.spec_from_file_location("h2_evaluation_limits", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    invalid = module.joint_limit_invalid_mask(
        joint_positions=[[1.0000005, 0.0], [1.000002, 0.0], [float("nan"), 0.0]],
        soft_joint_position_limits=[[[-1.0, 1.0], [-0.5, 0.5]]] * 3,
        tolerance=1.0e-6,
    )
    assert invalid == [False, True, True]


def test_h2_pre_reset_samples_replace_terminal_reset_rows():
    spec = importlib.util.spec_from_file_location("h2_evaluation_snapshot", H2_EVALUATION)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    measured = module.merge_pre_reset_samples(
        post_reset_values=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        pre_reset_values=[[2.0, 0.0, 0.0], [9.0, 9.0, 9.0]],
        captured_mask=[True, False],
    )
    joints = module.merge_pre_reset_samples(
        post_reset_values=[[0.0, 0.0], [0.0, 0.0]],
        pre_reset_values=[[1.1, 0.0], [9.0, 9.0]],
        captured_mask=[True, False],
    )
    contacts = module.merge_pre_reset_samples(
        post_reset_values=[False, False],
        pre_reset_values=[True, False],
        captured_mask=[True, False],
    )
    assert measured == [[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    assert joints == [[1.1, 0.0], [0.0, 0.0]]
    assert contacts == [True, False]
    assert module.joint_limit_invalid_mask(
        joints,
        [[[-1.0, 1.0], [-1.0, 1.0]]] * 2,
    ) == [True, False]


def test_h2_evaluator_step_loop_has_no_device_to_python_transfers():
    tree = parse_python(H2_EVALUATOR)
    evaluate_scenario = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_evaluate_scenario"
    )
    forbidden = {
        node.attr
        for node in ast.walk(evaluate_scenario)
        if isinstance(node, ast.Attribute) and node.attr in {"cpu", "tolist", "item"}
    }
    assert forbidden == set()


def test_h2_evaluator_uses_public_accumulator_device_backend():
    source = H2_EVALUATOR.read_text(encoding="utf-8")
    assert "_DeviceEvaluationAccumulator" not in source
    assert "H2EvaluationAccumulator(manager_env.num_envs, device=manager_env.device)" in source


def test_h2_evaluator_post_step_tensor_updates_stay_in_inference_mode():
    tree = parse_python(H2_EVALUATOR)
    evaluate_scenario = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_evaluate_scenario"
    )
    inference_scope = next(
        node
        for node in ast.walk(evaluate_scenario)
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and item.context_expr.func.attr == "inference_mode"
            for item in node.items
        )
        and "env.step(actions)" in ast.unparse(node)
    )
    scope_source = ast.unparse(inference_scope)
    assert "env.step(actions)" in scope_source
    assert "measured[capture.captured_mask] =" in scope_source
    assert "joint_positions[capture.captured_mask] =" in scope_source
    assert "accumulator.update(" in scope_source


def test_h2_evaluator_prints_traceback_before_error_summary():
    source = H2_EVALUATOR.read_text(encoding="utf-8")
    traceback_index = source.index("traceback.print_exc()")
    error_index = source.index('print(f"[ERROR] H2 evaluation failed: {error}"')
    assert traceback_index < error_index


def test_h2_evaluator_reports_invalid_breakdown():
    source = H2_EVALUATOR.read_text(encoding="utf-8")

    for key in (
        '"invalid_action_count"',
        '"invalid_contact_count"',
        '"joint_limit_violation_count"',
        '"joint_limit_violation_by_joint"',
        '"undesired_contact_by_body"',
    ):
        assert key in source
    assert '"invalid_rate": 0.01' in source
    assert 'metrics["invalid_rate"] <= THRESHOLDS["invalid_rate"]' in source


def test_h2_evaluator_scenario_reset_stays_in_inference_mode():
    tree = parse_python(H2_EVALUATOR)
    evaluate_scenario = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_evaluate_scenario"
    )
    inference_scopes = [
        node
        for node in ast.walk(evaluate_scenario)
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and item.context_expr.func.attr == "inference_mode"
            for item in node.items
        )
    ]
    assert any(
        "manager_env.reset()" in ast.unparse(scope)
        and "_set_fixed_command(manager_env, commands)" in ast.unparse(scope)
        and "env.get_observations()" in ast.unparse(scope)
        for scope in inference_scopes
    )
