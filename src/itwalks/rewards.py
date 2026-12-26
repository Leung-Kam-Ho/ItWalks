"""Default and per-object custom reward loading for ItWalks environments.

To customize the reward or termination logic for an object, place a ``reward.py``
file inside ``objects/<name>/`` defining::

    def compute_reward(ctx: RewardContext) -> float | tuple[float, bool] | tuple[float, bool, dict]:
        ...

If ``objects/<name>/reward.py`` is absent, :func:`default_reward` is used.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from itwalks.registry import ObjectSpec
from itwalks.scene_builder import ObjectSlice


@dataclass(frozen=True)
class RewardContext:
    """State and action snapshot passed to per-object ``compute_reward(ctx)`` functions."""

    model: mujoco.MjModel
    data: mujoco.MjData
    obj_slice: ObjectSlice
    spec: ObjectSpec
    action: np.ndarray
    prev_action: np.ndarray
    pos: np.ndarray
    prev_pos: np.ndarray
    start_x: float
    dt: float
    step_count: int
    forward_vel: float
    lateral_vel: float
    root_rot: np.ndarray
    upright: float
    heading_cos: float
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    train_progress: float = 1.0


RewardResult = float | tuple[float, bool] | tuple[float, bool, dict[str, Any]]
RewardFn = Callable[[RewardContext], RewardResult]
ResetFn = Callable[[mujoco.MjModel, mujoco.MjData, ObjectSlice, np.random.Generator], None]


def default_reward(ctx: RewardContext) -> tuple[float, bool]:
    """Standard ItWalks reward: move forward upright along +X with smooth, hardware-friendly control."""
    upright_reward = ctx.spec.upright_reward_weight * float(ctx.upright)
    ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
    action_rate_cost = (
        ctx.spec.action_rate_cost_weight
        * float(np.mean(np.square(ctx.action - ctx.prev_action)))
        if ctx.action.size > 0
        else 0.0
    )
    lateral_cost = ctx.spec.lateral_cost_weight * abs(float(ctx.pos[1]))
    reward = float(
        ctx.forward_vel + upright_reward - ctrl_cost - action_rate_cost - lateral_cost
    )
    return reward, False


def load_reward_and_reset_fns(spec: ObjectSpec) -> tuple[RewardFn, ResetFn | None]:
    """Load ``compute_reward`` and optional ``reset_state`` from ``spec.reward_path``."""
    if spec.reward_path is None:
        return default_reward, None

    reward_path = spec.reward_path
    if not reward_path.is_file():
        raise FileNotFoundError(
            f"Reward file not found for object '{spec.name}': {reward_path}"
        )

    action_suffix = f"_{spec.action}" if spec.action else ""
    module_name = f"itwalks_object_reward_{spec.name}{action_suffix}"
    mod_spec = importlib.util.spec_from_file_location(module_name, reward_path)
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"Could not load reward module from {reward_path}")

    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)

    if not hasattr(module, "compute_reward"):
        raise AttributeError(
            f"Reward module {reward_path} must define a `compute_reward(ctx)` function."
        )
    compute_reward = module.compute_reward
    if not callable(compute_reward):
        raise TypeError(
            f"`compute_reward` in {reward_path} must be callable, got {type(compute_reward).__name__}."
        )

    reset_fn: ResetFn | None = None
    if hasattr(module, "reset_state"):
        candidate_reset = module.reset_state
        if not callable(candidate_reset):
            raise TypeError(
                f"`reset_state` in {reward_path} must be callable, got {type(candidate_reset).__name__}."
            )
        reset_fn = candidate_reset

    return compute_reward, reset_fn


def load_reward_fn(spec: ObjectSpec) -> RewardFn:
    """Load ``compute_reward`` from ``spec.reward_path`` if present, else return default_reward."""
    reward_fn, _ = load_reward_and_reset_fns(spec)
    return reward_fn


def evaluate_reward(
    reward_fn: RewardFn, ctx: RewardContext
) -> tuple[float, bool, dict[str, Any]]:
    """Call ``reward_fn(ctx)`` and normalize its return into ``(reward, terminated, extra_info)``."""
    result = reward_fn(ctx)
    if isinstance(result, tuple):
        if len(result) == 2:
            rew, terminated = result
            return float(rew), bool(terminated), {}
        if len(result) == 3:
            rew, terminated, extra = result
            return float(rew), bool(terminated), dict(extra)
        raise ValueError(
            f"compute_reward must return float, (reward, terminated), or "
            f"(reward, terminated, info); got tuple of length {len(result)}."
        )
    return float(result), False, {}
