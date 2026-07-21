"""Pure metric accumulation for H2 fixed-command evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from typing import TypeVar


ValueT = TypeVar("ValueT")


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
