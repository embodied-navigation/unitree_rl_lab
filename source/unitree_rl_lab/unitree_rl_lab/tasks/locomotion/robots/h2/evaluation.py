"""Pure metric accumulation for H2 fixed-command evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from typing import TypeVar


ValueT = TypeVar("ValueT")


def resolve_joint_indices(
    robot_joint_names: Sequence[str], expected_joint_names: Sequence[str]
) -> list[int]:
    """Map ordered expected names into an arbitrary robot joint ordering."""
    robot_names = tuple(robot_joint_names)
    expected_names = tuple(expected_joint_names)
    duplicate_robot_names = {
        name for name in robot_names if robot_names.count(name) > 1
    }
    duplicate_expected_names = {
        name for name in expected_names if expected_names.count(name) > 1
    }
    if duplicate_robot_names:
        raise ValueError(
            f"duplicate robot joint names: {sorted(duplicate_robot_names)}"
        )
    if duplicate_expected_names:
        raise ValueError(
            f"duplicate expected joint names: {sorted(duplicate_expected_names)}"
        )
    name_to_index = {name: index for index, name in enumerate(robot_names)}
    missing = [name for name in expected_names if name not in name_to_index]
    if missing:
        raise ValueError(f"missing robot joint names: {missing}")
    return [name_to_index[name] for name in expected_names]


def _format_summary(
    survival_rate: float,
    linear_squared_error: float,
    yaw_squared_error: float,
    undesired_contact_episode_rate: float,
    invalid_count: int,
    valid_sample_count: int,
) -> dict[str, float | int]:
    if valid_sample_count == 0:
        raise ValueError("no active finite velocity samples were accumulated")
    return {
        "survival_rate": survival_rate,
        "linear_velocity_rmse": math.sqrt(linear_squared_error / valid_sample_count),
        "yaw_velocity_rmse": math.sqrt(yaw_squared_error / valid_sample_count),
        "undesired_contact_episode_rate": undesired_contact_episode_rate,
        "invalid_count": invalid_count,
    }


def merge_pre_reset_samples(
    post_reset_values: Sequence[ValueT],
    pre_reset_values: Sequence[ValueT],
    captured_mask: Sequence[bool],
) -> list[ValueT]:
    """Replace auto-reset rows with values captured immediately before reset."""
    if not (
        len(post_reset_values) == len(pre_reset_values) == len(captured_mask)
    ):
        raise ValueError("sample values and captured mask must have equal lengths")
    return [
        deepcopy(pre_reset if captured else post_reset)
        for post_reset, pre_reset, captured in zip(
            post_reset_values, pre_reset_values, captured_mask
        )
    ]


def joint_limit_invalid_mask(
    joint_positions: Sequence[Sequence[float]],
    soft_joint_position_limits: Sequence[Sequence[Sequence[float]]],
    tolerance: float = 1.0e-6,
) -> list[bool]:
    """Return per-environment non-finite or soft-limit violation flags.

    ``tolerance`` prevents floating-point noise at an inclusive limit from
    being reported as a violation.
    """
    if tolerance < 0.0 or len(joint_positions) != len(soft_joint_position_limits):
        raise ValueError("invalid tolerance or mismatched environment counts")
    invalid = []
    for positions, limits in zip(joint_positions, soft_joint_position_limits):
        if len(positions) != len(limits):
            raise ValueError("each joint position must have one [lower, upper] limit")
        environment_invalid = False
        for position, limit in zip(positions, limits):
            if len(limit) != 2:
                raise ValueError("joint limits must contain lower and upper values")
            position = float(position)
            lower, upper = (float(value) for value in limit)
            if not all(math.isfinite(value) for value in (position, lower, upper)):
                environment_invalid = True
                break
            if position < lower - tolerance or position > upper + tolerance:
                environment_invalid = True
                break
        invalid.append(environment_invalid)
    return invalid


class H2EvaluationAccumulator:
    """Accumulate metrics across a fixed set of evaluation environments.

    Velocity RMSE uses active, finite environment-step samples. Survival and
    undesired-contact rates use the initial environment count as denominator;
    an environment survives only if it remains active at every update, and an
    episode has undesired contact if any active step reports one.
    """

    def __init__(self, num_envs: int, device: str | None = None):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.num_envs = num_envs
        self._device_backend = device is not None
        if self._device_backend:
            # Lazy import keeps this module directly importable on development
            # laptops that do not have Isaac Lab or Torch installed.
            import torch

            self._torch = torch
            self._survived = torch.ones(num_envs, dtype=torch.bool, device=device)
            self._had_undesired_contact = torch.zeros_like(self._survived)
            self._linear_squared_error = torch.zeros((), dtype=torch.float64, device=device)
            self._yaw_squared_error = torch.zeros((), dtype=torch.float64, device=device)
            self._valid_sample_count = torch.zeros((), dtype=torch.int64, device=device)
            self._invalid_count = torch.zeros((), dtype=torch.int64, device=device)
            return
        self._survived = [True] * num_envs
        self._had_undesired_contact = [False] * num_envs
        self._linear_squared_error = 0.0
        self._yaw_squared_error = 0.0
        self._valid_sample_count = 0
        self._invalid_count = 0

    def update(
        self,
        command_velocity: Sequence[Sequence[float]],
        measured_velocity: Sequence[Sequence[float]],
        active_mask: Sequence[bool],
        undesired_contact_mask: Sequence[bool],
        invalid_mask: Sequence[bool] | None = None,
        survivor_mask: Sequence[bool] | None = None,
        state_sample_mask: Sequence[bool] | None = None,
    ) -> None:
        """Consume one step for every environment.

        ``active_mask`` controls event eligibility, ``state_sample_mask``
        controls whether post-step state may enter RMSE, and ``survivor_mask``
        records survival after the step. This separation lets a terminating
        contact count without admitting Isaac Lab's auto-reset state. Explicit
        invalid events count for active environments; non-finite velocity only
        counts when the state sample is eligible.
        """
        if self._device_backend:
            self._update_device(
                command_velocity,
                measured_velocity,
                active_mask,
                undesired_contact_mask,
                invalid_mask,
                survivor_mask,
                state_sample_mask,
            )
            return
        if invalid_mask is None:
            invalid_mask = [False] * self.num_envs
        if survivor_mask is None:
            survivor_mask = active_mask
        if state_sample_mask is None:
            state_sample_mask = active_mask
        inputs = (
            command_velocity,
            measured_velocity,
            active_mask,
            undesired_contact_mask,
            invalid_mask,
            survivor_mask,
            state_sample_mask,
        )
        if any(len(values) != self.num_envs for values in inputs):
            raise ValueError("all inputs must contain one value per environment")

        for index in range(self.num_envs):
            active = bool(active_mask[index])
            self._survived[index] = self._survived[index] and bool(survivor_mask[index])
            if not active:
                continue

            self._had_undesired_contact[index] |= bool(undesired_contact_mask[index])
            if bool(invalid_mask[index]):
                self._invalid_count += 1
                continue
            if not bool(state_sample_mask[index]):
                continue
            command = command_velocity[index]
            measured = measured_velocity[index]
            if len(command) != 3 or len(measured) != 3:
                raise ValueError("velocity rows must contain x, y, and yaw values")
            values = (*command, *measured)
            if not all(math.isfinite(float(value)) for value in values):
                self._invalid_count += 1
                continue

            error_x = float(measured[0]) - float(command[0])
            error_y = float(measured[1]) - float(command[1])
            error_yaw = float(measured[2]) - float(command[2])
            self._linear_squared_error += error_x**2 + error_y**2
            self._yaw_squared_error += error_yaw**2
            self._valid_sample_count += 1

    def _update_device(
        self,
        command_velocity,
        measured_velocity,
        active_mask,
        undesired_contact_mask,
        invalid_mask,
        survivor_mask,
        state_sample_mask,
    ) -> None:
        torch = self._torch
        if invalid_mask is None:
            invalid_mask = torch.zeros_like(active_mask)
        if survivor_mask is None:
            survivor_mask = active_mask
        if state_sample_mask is None:
            state_sample_mask = active_mask
        self._survived &= survivor_mask
        self._had_undesired_contact |= active_mask & undesired_contact_mask
        finite_velocity = torch.isfinite(command_velocity).all(dim=1) & torch.isfinite(
            measured_velocity
        ).all(dim=1)
        invalid = invalid_mask | (state_sample_mask & ~finite_velocity)
        self._invalid_count += (active_mask & invalid).sum()
        valid = state_sample_mask & finite_velocity & ~invalid
        error = (measured_velocity - command_velocity).to(dtype=torch.float64)
        self._linear_squared_error += (error[valid, :2] ** 2).sum()
        self._yaw_squared_error += (error[valid, 2] ** 2).sum()
        self._valid_sample_count += valid.sum()

    def summary(self) -> dict[str, float | int]:
        """Return JSON-compatible aggregate metrics."""
        if self._device_backend:
            return _format_summary(
                survival_rate=self._survived.float().mean().item(),
                linear_squared_error=self.linear_squared_error,
                yaw_squared_error=self.yaw_squared_error,
                undesired_contact_episode_rate=(
                    self._had_undesired_contact.float().mean().item()
                ),
                invalid_count=int(self._invalid_count.item()),
                valid_sample_count=self.valid_sample_count,
            )
        return _format_summary(
            survival_rate=sum(self._survived) / self.num_envs,
            linear_squared_error=self._linear_squared_error,
            yaw_squared_error=self._yaw_squared_error,
            undesired_contact_episode_rate=(
                sum(self._had_undesired_contact) / self.num_envs
            ),
            invalid_count=self._invalid_count,
            valid_sample_count=self._valid_sample_count,
        )

    @property
    def valid_sample_count(self) -> int:
        if self._device_backend:
            return int(self._valid_sample_count.item())
        return self._valid_sample_count

    @property
    def linear_squared_error(self) -> float:
        if self._device_backend:
            return float(self._linear_squared_error.item())
        return self._linear_squared_error

    @property
    def yaw_squared_error(self) -> float:
        if self._device_backend:
            return float(self._yaw_squared_error.item())
        return self._yaw_squared_error


class H2UpperBodyDiagnostics:
    """Accumulate diagnostic-only upper-body metrics.

    The device backend keeps all reductions on device until :meth:`summary`,
    matching :class:`H2EvaluationAccumulator`. Non-finite active scalars are
    excluded from their corresponding metric and counted in ``invalid_count``.
    """

    _GROUPS = ("shoulder", "elbow", "wrist")

    def __init__(
        self,
        shoulder_indices: Sequence[int],
        elbow_indices: Sequence[int],
        wrist_indices: Sequence[int],
        head_indices: Sequence[int],
        controlled_joint_indices: Sequence[int],
        action_limits: Sequence[float],
        device: str | None = None,
    ):
        self._indices = {
            "shoulder": self._validate_indices(shoulder_indices, "shoulder_indices"),
            "elbow": self._validate_indices(elbow_indices, "elbow_indices"),
            "wrist": self._validate_indices(wrist_indices, "wrist_indices"),
            "head": self._validate_indices(head_indices, "head_indices"),
            "controlled": self._validate_indices(
                controlled_joint_indices, "controlled_joint_indices"
            ),
        }
        if any(not self._indices[name] for name in (*self._GROUPS, "head", "controlled")):
            raise ValueError("diagnostic joint index groups must not be empty")
        self._action_limits = tuple(float(value) for value in action_limits)
        if len(self._action_limits) != len(self._indices["controlled"]):
            raise ValueError("action_limits must match controlled_joint_indices")
        if not all(math.isfinite(value) and value > 0.0 for value in self._action_limits):
            raise ValueError("action_limits must be finite and positive")
        self._required_joint_count = 1 + max(
            index for indices in self._indices.values() for index in indices
        )
        self._device_backend = device is not None
        if self._device_backend:
            import torch

            self._torch = torch
            self._device = device
            self._action_limits_tensor = torch.as_tensor(
                self._action_limits, dtype=torch.float64, device=device
            )
            self._sums = {
                name: torch.zeros((), dtype=torch.float64, device=device)
                for name in (*self._GROUPS, "head", "power", "saturation")
            }
            self._counts = {
                name: torch.zeros((), dtype=torch.int64, device=device)
                for name in (*self._GROUPS, "head", "power", "saturation")
            }
            self._invalid_count = torch.zeros((), dtype=torch.int64, device=device)
        else:
            self._sums = {
                name: 0.0
                for name in (*self._GROUPS, "head", "power", "saturation")
            }
            self._counts = {
                name: 0 for name in (*self._GROUPS, "head", "power", "saturation")
            }
            self._invalid_count = 0

    @staticmethod
    def _validate_indices(values: Sequence[int], name: str) -> tuple[int, ...]:
        indices = tuple(int(value) for value in values)
        if any(index < 0 for index in indices) or len(set(indices)) != len(indices):
            raise ValueError(f"{name} must contain unique non-negative indices")
        return indices

    def update(
        self,
        joint_velocity,
        joint_position,
        actions,
        joint_effort,
        active_mask,
    ) -> None:
        if self._device_backend:
            self._update_device(
                joint_velocity, joint_position, actions, joint_effort, active_mask
            )
            return
        num_envs = len(active_mask)
        if any(
            len(values) != num_envs
            for values in (joint_velocity, joint_position, actions, joint_effort)
        ):
            raise ValueError("all inputs must contain one row per environment")
        for row in range(num_envs):
            if not bool(active_mask[row]):
                continue
            velocity = joint_velocity[row]
            position = joint_position[row]
            action = actions[row]
            effort = joint_effort[row]
            if (
                len(velocity) < self._required_joint_count
                or len(position) < self._required_joint_count
                or len(effort) < self._required_joint_count
                or len(action) != len(self._action_limits)
            ):
                raise ValueError("diagnostic input rows have incompatible shapes")
            for name in self._GROUPS:
                self._accumulate_finite_squares(
                    name, (velocity[index] for index in self._indices[name])
                )
            self._accumulate_finite_squares(
                "head", (position[index] for index in self._indices["head"])
            )
            for value, limit in zip(action, self._action_limits):
                value = float(value)
                if math.isfinite(value):
                    self._sums["saturation"] += abs(value) >= 0.98 * limit
                    self._counts["saturation"] += 1
                else:
                    self._invalid_count += 1
            for index in self._indices["controlled"]:
                velocity_value = float(velocity[index])
                effort_value = float(effort[index])
                if math.isfinite(velocity_value) and math.isfinite(effort_value):
                    self._sums["power"] += abs(velocity_value * effort_value)
                    self._counts["power"] += 1
                else:
                    self._invalid_count += 1

    def _accumulate_finite_squares(self, name: str, values) -> None:
        for value in values:
            value = float(value)
            if math.isfinite(value):
                self._sums[name] += value * value
                self._counts[name] += 1
            else:
                self._invalid_count += 1

    def _update_device(
        self, joint_velocity, joint_position, actions, joint_effort, active_mask
    ) -> None:
        torch = self._torch
        velocity = torch.as_tensor(joint_velocity, device=self._device)
        position = torch.as_tensor(joint_position, device=self._device)
        action = torch.as_tensor(actions, device=self._device)
        effort = torch.as_tensor(joint_effort, device=self._device)
        active = torch.as_tensor(active_mask, dtype=torch.bool, device=self._device)
        if active.ndim != 1:
            raise ValueError("active_mask must be one-dimensional")
        num_envs = active.shape[0]
        tensors = (velocity, position, action, effort)
        if any(tensor.ndim != 2 or tensor.shape[0] != num_envs for tensor in tensors):
            raise ValueError("all inputs must contain one row per environment")
        if (
            velocity.shape[1] < self._required_joint_count
            or position.shape[1] < self._required_joint_count
            or effort.shape[1] < self._required_joint_count
            or action.shape[1] != len(self._action_limits)
        ):
            raise ValueError("diagnostic input rows have incompatible shapes")

        for name in self._GROUPS:
            values = velocity[:, self._indices[name]]
            self._accumulate_device_squares(name, values, active)
        self._accumulate_device_squares(
            "head", position[:, self._indices["head"]], active
        )
        active_scalars = active.unsqueeze(1)
        finite_action = torch.isfinite(action) & active_scalars
        self._invalid_count += (active_scalars & ~torch.isfinite(action)).sum()
        self._sums["saturation"] += (
            finite_action
            & (torch.abs(action) >= 0.98 * self._action_limits_tensor)
        ).sum()
        self._counts["saturation"] += finite_action.sum()

        controlled_velocity = velocity[:, self._indices["controlled"]]
        controlled_effort = effort[:, self._indices["controlled"]]
        finite_power = (
            torch.isfinite(controlled_velocity)
            & torch.isfinite(controlled_effort)
            & active_scalars
        )
        self._invalid_count += (
            active_scalars
            & (~torch.isfinite(controlled_velocity) | ~torch.isfinite(controlled_effort))
        ).sum()
        self._sums["power"] += torch.abs(
            controlled_velocity * controlled_effort
        )[finite_power].to(dtype=torch.float64).sum()
        self._counts["power"] += finite_power.sum()

    def _accumulate_device_squares(self, name: str, values, active) -> None:
        finite = self._torch.isfinite(values)
        eligible = active.unsqueeze(1) & finite
        self._invalid_count += (active.unsqueeze(1) & ~finite).sum()
        self._sums[name] += (values[eligible].to(dtype=self._torch.float64) ** 2).sum()
        self._counts[name] += eligible.sum()

    def merge(self, other: H2UpperBodyDiagnostics) -> None:
        if (
            self._indices != other._indices
            or self._action_limits != other._action_limits
            or self._device_backend != other._device_backend
        ):
            raise ValueError("upper-body diagnostic configurations must match")
        for name in self._sums:
            self._sums[name] += other._sums[name]
            self._counts[name] += other._counts[name]
        self._invalid_count += other._invalid_count

    def summary(self) -> dict[str, float | int]:
        if self._device_backend:
            counts = {name: int(value.item()) for name, value in self._counts.items()}
            sums = {name: float(value.item()) for name, value in self._sums.items()}
            invalid_count = int(self._invalid_count.item())
        else:
            counts = self._counts
            sums = self._sums
            invalid_count = self._invalid_count
        if sum(counts.values()) == 0:
            raise ValueError("no active finite upper-body samples")

        def rms(name: str) -> float:
            return math.sqrt(sums[name] / counts[name]) if counts[name] else 0.0

        return {
            "shoulder_rms_velocity": rms("shoulder"),
            "elbow_rms_velocity": rms("elbow"),
            "wrist_rms_velocity": rms("wrist"),
            "head_angle_rms": rms("head"),
            "action_saturation_rate": (
                sums["saturation"] / counts["saturation"]
                if counts["saturation"]
                else 0.0
            ),
            "mean_abs_joint_power": (
                sums["power"] / counts["power"] if counts["power"] else 0.0
            ),
            "invalid_count": invalid_count,
        }
