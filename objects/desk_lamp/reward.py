"""Custom upright hopping reward for Desk Lamp.

Encourages fast, repeatable Pixar-style upright hops straight along +X while
separating desired forward/backward hop pitch from unwanted lateral roll tilt
and yaw drift, terminating early on sideways tip-overs or turning off-course.
"""

from __future__ import annotations

import numpy as np

from itwalks.rewards import RewardContext

MIN_UPRIGHT = 0.25   # cos(~75 deg): allow vigorous forward/back hop pitch, prevent flipping
MAX_ROLL_SIN = 0.65  # sin(~40 deg): kill lateral roll tip-overs early
MIN_YAW_COS = 0.0    # terminate if turned >= 90 deg away from +X


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward fast, repeatable upright hops straight along +X."""
    upright = float(ctx.upright)
    # Lateral roll projection (|sin(roll)| = |gravity_local[1]|): 0 for pure XZ hopping.
    roll_sin = abs(float(ctx.root_rot[2, 1]))
    # Horizontal heading cosine independent of hop pitch.
    fwd_xy = ctx.root_rot[:2, 0]
    fwd_norm = float(np.linalg.norm(fwd_xy))
    yaw_cos = float(fwd_xy[0] / fwd_norm) if fwd_norm > 1e-6 else float(ctx.heading_cos)

    fallen = bool(upright < MIN_UPRIGHT or roll_sin > MAX_ROLL_SIN or yaw_cos < MIN_YAW_COS)

    # 1. Primary forward speed along +X + upright survival.
    vel_reward = 2.5 * float(ctx.forward_vel)
    alive_reward = 0.0 if fallen else 0.40
    upright_reward = 0.25 * max(0.0, upright)
    heading_reward = 0.25 * max(0.0, yaw_cos)

    # 2. Penalize lateral roll tilt, roll/yaw angular velocity (IMU-observable), and Y drift.
    root_qvel_adr = ctx.obj_slice.root_qvel_adr
    roll_rate = float(ctx.data.qvel[root_qvel_adr + 3])
    yaw_rate = float(ctx.data.qvel[root_qvel_adr + 5])
    roll_cost = 1.0 * roll_sin + 0.15 * abs(roll_rate)
    yaw_cost = 0.25 * abs(yaw_rate)
    lateral_cost = 0.20 * abs(float(ctx.pos[1])) + 0.25 * abs(float(ctx.lateral_vel))

    # 3. Smooth, elastic joint actuation.
    ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
    action_rate_cost = (
        ctx.spec.action_rate_cost_weight
        * float(np.mean(np.square(ctx.action - ctx.prev_action)))
        if ctx.action.size > 0
        else 0.0
    )

    reward = float(
        vel_reward
        + alive_reward
        + upright_reward
        + heading_reward
        - roll_cost
        - yaw_cost
        - lateral_cost
        - ctrl_cost
        - action_rate_cost
    )
    return reward, fallen, {"upright": upright, "yaw_cos": yaw_cos, "roll_sin": roll_sin}
