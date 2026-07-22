from __future__ import annotations

import re
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml


SUBMODULE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = SUBMODULE_ROOT.parents[1]
MUJOCO_ROOT = WORKSPACE_ROOT / "modules/unitree_mujoco"
H2_DEPLOY_ROOT = SUBMODULE_ROOT / "deploy/robots/h2"
H2_MJCF = MUJOCO_ROOT / "unitree_robots/h2/h2_mujoco.xml"
H2_CONTACT_METRICS = MUJOCO_ROOT / "simulate/src/h2_metrics.h"
H2_MAIN = H2_DEPLOY_ROOT / "main.cpp"
H2_TYPES = H2_DEPLOY_ROOT / "include/Types.h"
H2_STATE = H2_DEPLOY_ROOT / "src/State_RLBase.cpp"
H2_CONFIG = H2_DEPLOY_ROOT / "config/config.yaml"
PARAM_HEADER = SUBMODULE_ROOT / "deploy/include/param.h"
ALGORITHMS_HEADER = SUBMODULE_ROOT / "deploy/include/isaaclab/algorithms/algorithms.h"
FSM_HEADER = SUBMODULE_ROOT / "deploy/include/FSM/CtrlFSM.h"
GITIGNORE = SUBMODULE_ROOT / ".gitignore"

EXPECTED_POLICY_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_roll_joint",
    "left_ankle_pitch_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_h2_deploy_files_exist():
    expected = [
        H2_DEPLOY_ROOT / "CMakeLists.txt",
        H2_MAIN,
        H2_TYPES,
        H2_STATE,
        H2_CONFIG,
    ]
    for path in expected:
        assert path.is_file(), path


def test_h2_mujoco_first_fifteen_actuators_match_policy_order():
    root = ET.parse(H2_MJCF).getroot()
    motors = root.findall("./actuator/motor")
    assert len(motors) == 31
    assert [motor.attrib["joint"] for motor in motors[:15]] == EXPECTED_POLICY_JOINTS


def test_h2_mujoco_records_contact_classifications():
    source = read(H2_CONTACT_METRICS)
    for marker in (
        "contacts.csv", "foot_contact", "torso_contact",
        "non_foot_ground_contact", "self_contact",
        "left_ankle_pitch_link", "right_ankle_pitch_link",
        "normal_force", "severe", "50.0",
    ):
        assert marker in source


def test_h2_controller_uses_hg_messages():
    source = read(H2_TYPES)
    assert "unitree/dds_wrapper/robots/g1/g1.h" in source
    assert "unitree::robot::g1::publisher::LowCmd" in source
    assert "unitree::robot::g1::subscription::LowState" in source


def test_h2_config_has_31_motor_entries():
    cfg = yaml.safe_load(read(H2_CONFIG))["FSM"]
    assert len(cfg["Passive"]["mode"]) == 31
    assert len(cfg["Passive"]["kd"]) == 31
    assert len(cfg["FixStand"]["kp"]) == 31
    assert len(cfg["FixStand"]["kd"]) == 31
    assert len(cfg["FixStand"]["qs"][-1]) == 31


def test_h2_config_defaults_to_simulation_dds():
    cfg = yaml.safe_load(read(H2_CONFIG))
    assert cfg["DDS"] == {"domain_id": 1, "interface": "lo"}
    source = read(H2_MAIN)
    assert "domain_id" in source
    assert "interface" in source
    assert "allow-real" in source


def test_h2_scripted_scenarios_match_acceptance_sequence():
    cfg = yaml.safe_load(read(H2_CONFIG))["Sim2Sim"]
    scenarios = cfg["scenarios"]
    assert [item["name"] for item in scenarios] == [
        "stand", "forward", "backward", "left", "right",
        "yaw_left", "yaw_right", "stop",
    ]
    assert [item["duration"] for item in scenarios] == [30.0] + [10.0] * 7
    assert [item["command"] for item in scenarios] == [
        [0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [-0.2, 0.0, 0.0],
        [0.0, 0.15, 0.0], [0.0, -0.15, 0.0],
        [0.0, 0.0, 0.3], [0.0, 0.0, -0.3], [0.0, 0.0, 0.0],
    ]


def test_h2_policy_contract_is_checked_at_runtime():
    source = read(H2_STATE)
    for marker in (
        "EXPECTED_OBSERVATION_DIM",
        "EXPECTED_ACTION_DIM",
        "EXPECTED_POLICY_JOINTS",
        "56",
        "15",
        "0.02",
    ):
        assert marker in source
    assert "total_input_size()" in source
    assert "output_size()" in source
    runner_source = read(ALGORITHMS_HEADER)
    assert "size_t total_input_size() const" in runner_source
    assert "size_t output_size() const" in runner_source


def test_h2_cli_contract():
    source = read(PARAM_HEADER)
    for option in ("domain,d", "input", "output-dir", "allow-real"):
        assert option in source


def test_h2_scripted_startup_uses_explicit_fsm_requests():
    main_source = read(H2_MAIN)
    fsm_source = read(FSM_HEADER)
    assert 'input == "scripted"' in main_source
    assert "fsm->request_state(2)" in main_source
    assert "fsm->request_state(3)" in main_source
    assert "void request_state(int state_id)" in fsm_source


def test_h2_runtime_artifacts_are_ignored():
    source = read(GITIGNORE)
    assert "/deploy/robots/h2/config/policy/velocity/exported/" in source
    assert "/deploy/robots/h2/config/policy/velocity/params/deploy.yaml" in source


def test_h2_policy_joint_names_are_present_in_controller():
    source = read(H2_STATE)
    quoted_tokens = set(re.findall(r'"([a-z0-9_]+)"', source))
    assert set(EXPECTED_POLICY_JOINTS) <= quoted_tokens


def test_h2_policy_actions_use_sdk_motor_order_not_observation_map():
    source = read(H2_STATE)
    assert "POLICY_MOTOR_IDS" in source
    assert "POLICY_MOTOR_IDS[i]" in source
    assert "joint_ids_map[i]" not in source.split("void State_RLBase::run()", 1)[1]


def test_scripted_hard_limits_are_recorded_without_stopping_policy():
    source = read(H2_STATE)
    assert 'reason.rfind("hard_limit_", 0) == 0' in source
    assert "record_nonfatal_failure(reason)" in source
    assert "if (metrics.enabled && is_hard_limit)" in source
    assert 'record_nonfatal_failure("bad_orientation")' in source
