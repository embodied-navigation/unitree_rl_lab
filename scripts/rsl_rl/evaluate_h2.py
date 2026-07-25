# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate an H2 locomotion checkpoint with deterministic velocity commands."""

import argparse

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Evaluate an H2 RSL-RL locomotion checkpoint.")
parser.add_argument("--task", type=str, default="Unitree-H2-Velocity", help="Registered Isaac Lab task.")
parser.add_argument("--checkpoint", required=True, help="Checkpoint path or retrievable URI.")
parser.add_argument("--num_envs", type=int, default=256, help="Number of parallel environments.")
parser.add_argument("--duration", type=float, default=20.0, help="Seconds to run each scenario.")
parser.add_argument("--seed", type=int, default=42, help="Deterministic evaluation seed.")
parser.add_argument("--output", type=str, default=None, help="Optional JSON result path.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O."
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(
    resume=None,
    load_run=None,
    run_name=None,
    logger=None,
    log_project_name=None,
)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""The simulator must be launched before the remaining imports."""

import json
import math
import os
import sys
import traceback
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.tasks.locomotion.robots.h2.evaluation import (
    H2EvaluationAccumulator,
    H2UpperBodyDiagnostics,
    resolve_joint_indices,
)
from unitree_rl_lab.tasks.locomotion.robots.h2.h2_29dof.velocity_env_cfg import (
    H2_29DOF_ACTION_JOINTS,
)
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


SCENARIOS = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.5, 0.0, 0.0),
    "backward": (-0.3, 0.0, 0.0),
    "left": (0.0, 0.3, 0.0),
    "right": (0.0, -0.3, 0.0),
    "yaw_left": (0.0, 0.0, 0.5),
    "yaw_right": (0.0, 0.0, -0.5),
    "mixed": None,
}
THRESHOLDS = {
    "survival_rate": 0.95,
    "linear_velocity_rmse": 0.25,
    "yaw_velocity_rmse": 0.30,
    # Fixed upper-body contacts remain diagnostic until collision filtering is
    # separated from genuine non-foot ground contacts.
    "undesired_contact_episode_rate": 1.0,
    "invalid_rate": 0.01,
}
FOOT_LINKS = {"left_ankle_pitch_link", "right_ankle_pitch_link"}
H2_SHOULDER_JOINTS = [
    f"{side}_shoulder_{axis}_joint"
    for side in ("left", "right")
    for axis in ("pitch", "roll", "yaw")
]
H2_ELBOW_JOINTS = [f"{side}_elbow_joint" for side in ("left", "right")]
H2_WRIST_JOINTS = [
    f"{side}_wrist_{axis}_joint"
    for side in ("left", "right")
    for axis in ("roll", "pitch", "yaw")
]
H2_HEAD_JOINTS = ["head_pitch_joint", "head_yaw_joint"]


def _scenario_commands(name: str, num_envs: int, device: str) -> torch.Tensor:
    command = SCENARIOS[name]
    if command is not None:
        return torch.tensor(command, device=device).repeat(num_envs, 1)

    generator = torch.Generator(device=device)
    generator.manual_seed(args_cli.seed)
    samples = torch.rand((num_envs, 3), generator=generator, device=device)
    lower = torch.tensor([-0.3, -0.3, -0.5], device=device)
    upper = torch.tensor([1.0, 0.3, 0.5], device=device)
    return lower + samples * (upper - lower)


def _set_fixed_command(manager_env, commands: torch.Tensor) -> None:
    manager_env.command_manager.get_term("base_velocity").vel_command_b[:] = commands


def _undesired_contact(
    manager_env, body_ids: list[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    forces = manager_env.scene["contact_forces"].data.net_forces_w_history[:, :, body_ids, :]
    invalid = ~torch.isfinite(forces).flatten(1).all(dim=1)
    body_contact = torch.linalg.vector_norm(forces, dim=-1).amax(dim=1) > 1.0
    contact = body_contact.any(dim=1)
    return contact, invalid, body_contact


class _PreResetStateCapture:
    """Capture evaluation state immediately before ManagerBasedRLEnv auto-reset.

    ManagerBasedRLEnv.step calls the private ``_reset_idx(reset_env_ids)``
    before returning. This narrowly scoped hook preserves the terminal sample
    and delegates to the original bound method without changing reset behavior.
    """

    def __init__(self, manager_env, body_ids: list[int]):
        self._manager_env = manager_env
        self._body_ids = body_ids
        self._original_reset_idx = manager_env._reset_idx
        robot = manager_env.scene["robot"]
        self.captured_mask = torch.zeros(
            manager_env.num_envs, dtype=torch.bool, device=manager_env.device
        )
        self.measured_velocity = torch.zeros(
            (manager_env.num_envs, 3), device=manager_env.device
        )
        self.joint_positions = torch.zeros_like(robot.data.joint_pos)
        self.joint_velocities = torch.zeros_like(robot.data.joint_vel)
        self.joint_efforts = torch.zeros_like(robot.data.applied_torque)
        self.undesired_contact = torch.zeros_like(self.captured_mask)
        self.invalid_contact = torch.zeros_like(self.captured_mask)
        self.undesired_contact_by_body = torch.zeros(
            (manager_env.num_envs, len(body_ids)),
            dtype=torch.bool,
            device=manager_env.device,
        )

    def begin_step(self) -> None:
        self.captured_mask[:] = False

    def install(self) -> None:
        manager_env = self._manager_env

        def reset_with_capture(reset_env_ids):
            robot = manager_env.scene["robot"]
            measured = torch.cat(
                (robot.data.root_lin_vel_b[:, :2], robot.data.root_ang_vel_b[:, 2:3]),
                dim=1,
            )
            contact, invalid_contact, contact_by_body = _undesired_contact(
                manager_env, self._body_ids
            )
            self.captured_mask[reset_env_ids] = True
            self.measured_velocity[reset_env_ids] = measured[reset_env_ids]
            self.joint_positions[reset_env_ids] = robot.data.joint_pos[reset_env_ids]
            self.joint_velocities[reset_env_ids] = robot.data.joint_vel[reset_env_ids]
            self.joint_efforts[reset_env_ids] = robot.data.applied_torque[reset_env_ids]
            self.undesired_contact[reset_env_ids] = contact[reset_env_ids]
            self.invalid_contact[reset_env_ids] = invalid_contact[reset_env_ids]
            self.undesired_contact_by_body[reset_env_ids] = contact_by_body[
                reset_env_ids
            ]
            return self._original_reset_idx(reset_env_ids)

        manager_env._reset_idx = reset_with_capture

    def restore(self) -> None:
        manager_env = self._manager_env
        manager_env._reset_idx = self._original_reset_idx


def _evaluate_scenario(
    env, policy, name: str, duration: float, body_ids: list[int], body_names: list[str]
):
    manager_env = env.unwrapped
    commands = _scenario_commands(name, manager_env.num_envs, manager_env.device)
    with torch.inference_mode():
        manager_env.reset()
        _set_fixed_command(manager_env, commands)
        observations = env.get_observations()
    try:
        import importlib.metadata

        if importlib.metadata.version("rsl-rl-lib").startswith("2.3."):
            observations, _ = observations
    except importlib.metadata.PackageNotFoundError:
        pass

    active = torch.ones(manager_env.num_envs, dtype=torch.bool, device=manager_env.device)
    accumulator = H2EvaluationAccumulator(manager_env.num_envs, device=manager_env.device)
    robot = manager_env.scene["robot"]
    upper_body = None
    if args_cli.task == "Unitree-H2-29dof-Velocity":
        # RSL-RL emits normalized JointPositionAction values. Saturation is
        # therefore diagnosed against the unit policy-action bounds, before
        # the action term applies its per-joint physical scale.
        upper_body = H2UpperBodyDiagnostics(
            shoulder_indices=resolve_joint_indices(
                robot.joint_names, H2_SHOULDER_JOINTS
            ),
            elbow_indices=resolve_joint_indices(robot.joint_names, H2_ELBOW_JOINTS),
            wrist_indices=resolve_joint_indices(robot.joint_names, H2_WRIST_JOINTS),
            head_indices=resolve_joint_indices(robot.joint_names, H2_HEAD_JOINTS),
            controlled_joint_indices=resolve_joint_indices(
                robot.joint_names, H2_29DOF_ACTION_JOINTS
            ),
            action_limits=[1.0] * len(H2_29DOF_ACTION_JOINTS),
            device=manager_env.device,
        )
    diagnostics = {
        "invalid_action_count": torch.zeros((), dtype=torch.int64, device=manager_env.device),
        "invalid_contact_count": torch.zeros((), dtype=torch.int64, device=manager_env.device),
        "joint_limit_violation_count": torch.zeros((), dtype=torch.int64, device=manager_env.device),
        "joint_limit_violation_by_joint": torch.zeros(
            len(robot.joint_names), dtype=torch.int64, device=manager_env.device
        ),
        "undesired_contact_by_body": torch.zeros(
            len(body_names), dtype=torch.bool, device=manager_env.device
        ),
    }
    num_steps = max(1, math.ceil(duration / manager_env.step_dt))
    capture = _PreResetStateCapture(manager_env, body_ids)
    capture.install()
    try:
        for _ in range(num_steps):
            capture.begin_step()
            sample_active = active.clone()
            _set_fixed_command(manager_env, commands)
            with torch.inference_mode():
                actions = policy(observations)
                observations, _, _, _ = env.step(actions)
                terminated = manager_env.termination_manager.terminated.to(
                    dtype=torch.bool
                )
                survivors = sample_active & ~terminated
                # Every termination must have passed through _reset_idx. If that
                # private lifecycle changes, exclude its post-step row rather than
                # silently treating reset state as terminal state.
                state_sample_mask = sample_active & (
                    ~terminated | capture.captured_mask
                )
                measured = torch.cat(
                    (
                        robot.data.root_lin_vel_b[:, :2],
                        robot.data.root_ang_vel_b[:, 2:3],
                    ),
                    dim=1,
                )
                sensor_contact, invalid_contact, contact_by_body = _undesired_contact(
                    manager_env, body_ids
                )
                measured[capture.captured_mask] = capture.measured_velocity[
                    capture.captured_mask
                ]
                joint_positions = robot.data.joint_pos.clone()
                joint_velocities = robot.data.joint_vel.clone()
                joint_efforts = robot.data.applied_torque.clone()
                joint_positions[capture.captured_mask] = capture.joint_positions[
                    capture.captured_mask
                ]
                joint_velocities[capture.captured_mask] = capture.joint_velocities[
                    capture.captured_mask
                ]
                joint_efforts[capture.captured_mask] = capture.joint_efforts[
                    capture.captured_mask
                ]
                sensor_contact[capture.captured_mask] = capture.undesired_contact[
                    capture.captured_mask
                ]
                invalid_contact[capture.captured_mask] = capture.invalid_contact[
                    capture.captured_mask
                ]
                contact_by_body[capture.captured_mask] = (
                    capture.undesired_contact_by_body[capture.captured_mask]
                )
                # A 1e-6 rad tolerance avoids classifying round-off at an inclusive
                # soft limit as a violation while still catching meaningful excess.
                soft_limits = robot.data.soft_joint_pos_limits
                finite_joints = torch.isfinite(joint_positions).all(
                    dim=1
                ) & torch.isfinite(soft_limits).flatten(1).all(dim=1)
                joint_limit_violations = (
                    (joint_positions < soft_limits[..., 0] - 1.0e-6)
                    | (joint_positions > soft_limits[..., 1] + 1.0e-6)
                )
                invalid_joint_limits = ~finite_joints | joint_limit_violations.any(dim=1)
                invalid_action = ~torch.isfinite(actions).flatten(1).all(dim=1)
                invalid_state = invalid_contact | invalid_joint_limits
                invalid = invalid_action | (state_sample_mask & invalid_state)
                eligible_state = sample_active & state_sample_mask
                diagnostics["invalid_action_count"] += (
                    sample_active & invalid_action
                ).sum()
                diagnostics["invalid_contact_count"] += (
                    eligible_state & invalid_contact
                ).sum()
                diagnostics["joint_limit_violation_count"] += (
                    eligible_state & invalid_joint_limits
                ).sum()
                diagnostics["joint_limit_violation_by_joint"] += (
                    eligible_state.unsqueeze(1) & joint_limit_violations
                ).sum(dim=0)
                diagnostics["undesired_contact_by_body"] |= (
                    sample_active.unsqueeze(1) & contact_by_body
                ).any(dim=0)
                accumulator.update(
                    command_velocity=commands,
                    measured_velocity=measured,
                    active_mask=sample_active,
                    state_sample_mask=state_sample_mask,
                    survivor_mask=survivors,
                    undesired_contact_mask=sensor_contact,
                    invalid_mask=invalid,
                )
                if upper_body is not None:
                    upper_body.update(
                        joint_velocity=joint_velocities,
                        joint_position=joint_positions,
                        actions=actions,
                        joint_effort=joint_efforts,
                        active_mask=state_sample_mask,
                    )
                active = survivors

                # CommandManager may resample during env.step; restore the scenario
                # and rebuild observations so the next action sees the fixed command.
                _set_fixed_command(manager_env, commands)
                observations = env.get_observations()
                if isinstance(observations, tuple):
                    observations = observations[0]
    finally:
        capture.restore()

    return (
        accumulator,
        accumulator.summary(),
        diagnostics,
        robot.joint_names,
        body_names,
        upper_body,
    )


def _render_diagnostics(diagnostics, joint_names: list[str], body_names: list[str]) -> dict:
    return {
        "invalid_action_count": int(diagnostics["invalid_action_count"].item()),
        "invalid_contact_count": int(diagnostics["invalid_contact_count"].item()),
        "joint_limit_violation_count": int(
            diagnostics["joint_limit_violation_count"].item()
        ),
        "joint_limit_violation_by_joint": {
            joint_name: int(count)
            for joint_name, count in zip(
                joint_names,
                diagnostics["joint_limit_violation_by_joint"].tolist(),
            )
            if count
        },
        "undesired_contact_by_body": [
            body_name
            for body_name, had_contact in zip(
                body_names,
                diagnostics["undesired_contact_by_body"].tolist(),
            )
            if had_contact
        ],
    }


def _passes(metrics: dict[str, float | int]) -> bool:
    return (
        metrics["survival_rate"] >= THRESHOLDS["survival_rate"]
        and metrics["linear_velocity_rmse"] <= THRESHOLDS["linear_velocity_rmse"]
        and metrics["yaw_velocity_rmse"] <= THRESHOLDS["yaw_velocity_rmse"]
        and metrics["undesired_contact_episode_rate"]
        <= THRESHOLDS["undesired_contact_episode_rate"]
        and metrics["invalid_rate"] <= THRESHOLDS["invalid_rate"]
    )


def _write_result(result: dict) -> None:
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args_cli.output:
        output_path = Path(args_cli.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")


def main() -> int:
    """Run all scenarios and return the documented process exit code."""
    env = None
    try:
        if args_cli.num_envs <= 0 or args_cli.duration <= 0:
            raise ValueError("--num_envs and --duration must be positive")

        env_cfg = parse_env_cfg(
            args_cli.task,
            device=args_cli.device,
            num_envs=args_cli.num_envs,
            use_fabric=not args_cli.disable_fabric,
            entry_point_key="play_env_cfg_entry_point",
        )
        env_cfg.seed = args_cli.seed
        env_cfg.observations.policy.enable_corruption = False
        env_cfg.events.push_robot = None
        env_cfg.events.physics_material = None
        env_cfg.events.add_base_mass = None
        agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
        agent_cfg.seed = args_cli.seed

        checkpoint = retrieve_file_path(args_cli.checkpoint)
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

        env = gym.make(args_cli.task, cfg=env_cfg)
        if isinstance(env.unwrapped, DirectMARLEnv):
            env = multi_agent_to_single_agent(env)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        manager_env = env.unwrapped
        contact_sensor = manager_env.scene["contact_forces"]
        undesired_pattern = "^(?!left_ankle_pitch_link$|right_ankle_pitch_link$).*$"
        body_ids, body_names = contact_sensor.find_bodies(undesired_pattern)
        body_ids = [int(body_id) for body_id in body_ids]
        if not body_ids or FOOT_LINKS.intersection(body_names):
            raise RuntimeError("failed to resolve non-foot contact sensor bodies")

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(checkpoint)
        policy = runner.get_inference_policy(device=manager_env.device)

        scenario_results = {}
        accumulators = []
        upper_body_aggregate = None
        for name in SCENARIOS:
            (
                accumulator,
                summary,
                diagnostics,
                joint_names,
                diagnostic_body_names,
                upper_body,
            ) = (
                _evaluate_scenario(
                    env,
                    policy,
                    name,
                    args_cli.duration,
                    body_ids,
                    list(body_names),
                )
            )
            sample_count = accumulator.valid_sample_count + summary["invalid_count"]
            summary["invalid_rate"] = summary["invalid_count"] / sample_count
            summary["diagnostics"] = _render_diagnostics(
                diagnostics, list(joint_names), diagnostic_body_names
            )
            if upper_body is not None:
                summary["upper_body"] = upper_body.summary()
                if upper_body_aggregate is None:
                    upper_body_aggregate = upper_body
                else:
                    upper_body_aggregate.merge(upper_body)
            accumulators.append(accumulator)
            scenario_results[name] = summary

        valid_samples = sum(item.valid_sample_count for item in accumulators)
        if valid_samples == 0:
            raise ValueError("evaluation produced no active finite samples")
        aggregate = {
            "survival_rate": sum(
                item["survival_rate"] for item in scenario_results.values()
            )
            / len(scenario_results),
            "linear_velocity_rmse": math.sqrt(
                sum(item.linear_squared_error for item in accumulators) / valid_samples
            ),
            "yaw_velocity_rmse": math.sqrt(
                sum(item.yaw_squared_error for item in accumulators) / valid_samples
            ),
            "undesired_contact_episode_rate": sum(
                item["undesired_contact_episode_rate"] for item in scenario_results.values()
            )
            / len(scenario_results),
            "invalid_count": sum(item["invalid_count"] for item in scenario_results.values()),
        }
        aggregate["invalid_rate"] = aggregate["invalid_count"] / (
            valid_samples + aggregate["invalid_count"]
        )
        if upper_body_aggregate is not None:
            aggregate["upper_body"] = upper_body_aggregate.summary()
        result = {
            "checkpoint": os.path.abspath(checkpoint),
            "seed": args_cli.seed,
            "scenarios": scenario_results,
            "aggregate": aggregate,
            "passed": _passes(aggregate),
        }
        _write_result(result)
        return 0 if result["passed"] else 1
    except Exception as error:
        traceback.print_exc()
        print(f"[ERROR] H2 evaluation failed: {error}", file=sys.stderr)
        return 2
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    exit_code = main()
    simulation_app.close()
    raise SystemExit(exit_code)
