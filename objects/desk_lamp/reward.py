"""Custom servo-safe periodic hop-and-settle reward for Desk Lamp.

Ties locomotion to the observable 1.0 Hz phase clock in ``obs`` so the lamp
performs calm, repeatable Pixar-style hops instead of frantic full-torque
sprinting:
  - ``0.00–0.45 s`` (hop phase): smooth forward hop capped at a gentle speed.
  - ``0.45–0.60 s`` (landing buffer): soft touchdown transition.
  - ``0.60–0.95 s`` (settle phase): rest flat and upright on the circular base
    until angular/joint velocities settle near zero before the next hop.

Always-on penalties on action rate, joint velocity, and actuator torque protect
real-world servos from bang-bang slams and stall-torque spikes.
"""

from __future__ import annotations

import numpy as np

from itwalks.rewards import RewardContext

GAIT_PERIOD_SEC = 1.0    # Matches the 1.0 Hz phase clock in compute_object_observation
HOP_PHASE_END = 0.45     # Active forward hop window [0.00, 0.45)
SETTLE_PHASE_START = 0.60  # Calm upright rest window [0.60, 0.95)
SETTLE_PHASE_END = 0.95
TARGET_HOP_VEL = 0.70    # m/s gentle capped hop speed (~0.25-0.35 m/s average cruise)
MIN_UPRIGHT = 0.45       # cos(~63 deg): keep the lamp genuinely upright
MAX_ROLL_SIN = 0.50      # sin(30 deg): reject sideways roll wobble
MIN_YAW_COS = 0.20       # cos(~78 deg): reject turning off-course


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward smooth, hardware-safe 1 Hz periodic hop → settle → hop motion."""
    upright = float(ctx.upright)
    # Lateral roll projection (|sin(roll)| = |gravity_local[1]|): 0 for pure XZ hopping.
    roll_sin = abs(float(ctx.root_rot[2, 1]))
    # Horizontal heading cosine independent of hop pitch.
    fwd_xy = ctx.root_rot[:2, 0]
    fwd_norm = float(np.linalg.norm(fwd_xy))
    yaw_cos = float(fwd_xy[0] / fwd_norm) if fwd_norm > 1e-6 else float(ctx.heading_cos)

    fallen = bool(upright < MIN_UPRIGHT or roll_sin > MAX_ROLL_SIN or yaw_cos < MIN_YAW_COS)

    # 1. Phase-scheduled hop -> land -> settle cycle aligned with the 1.0 Hz obs clock.
    phase = (float(ctx.data.time) % GAIT_PERIOD_SEC) / GAIT_PERIOD_SEC
    in_hop = phase < HOP_PHASE_END
    in_settle = SETTLE_PHASE_START <= phase < SETTLE_PHASE_END

    fwd_vel = float(ctx.forward_vel)
    root_qvel_adr = ctx.obj_slice.root_qvel_adr
    roll_rate = float(ctx.data.qvel[root_qvel_adr + 3])
    pitch_rate = float(ctx.data.qvel[root_qvel_adr + 4])
    yaw_rate = float(ctx.data.qvel[root_qvel_adr + 5])

    action_rate_sq = (
        float(np.mean(np.square(ctx.action - ctx.prev_action)))
        if ctx.action.size > 0
        else 0.0
    )
    joint_vel_sq = (
        float(np.mean(np.square(ctx.joint_vel))) if ctx.joint_vel.size > 0 else 0.0
    )
    torques = ctx.data.actuator_force[ctx.obj_slice.actuator_ids]
    torque_sq = float(np.mean(np.square(torques))) if torques.size > 0 else 0.0

    if in_hop:
        # Smooth capped forward speed reward during the hop window.
        capped_vel = min(fwd_vel, TARGET_HOP_VEL)
        overspeed = max(0.0, fwd_vel - TARGET_HOP_VEL)
        phase_reward = 3.2 * capped_vel - 1.5 * overspeed
    elif in_settle:
        # Wait calmly upright on the flat circular base until velocities settle.
        flat_bonus = 1.0 * max(0.0, (upright - 0.85) / 0.15)
        stillness_cost = (
            0.50 * abs(fwd_vel)
            + 0.35 * abs(pitch_rate)
            + 0.35 * abs(roll_rate)
            + 0.35 * abs(yaw_rate)
            + 0.12 * joint_vel_sq
            + 1.00 * action_rate_sq
        )
        phase_reward = flat_bonus - stillness_cost
    else:
        # Soft landing / pre-hop transition: gently discourage backward drift.
        phase_reward = 0.5 * min(fwd_vel, 0.3)

    # 2. Upright survival, straight heading, and anti-wobble penalties.
    alive_reward = 0.0 if fallen else 0.40
    upright_reward = 0.45 * max(0.0, upright)
    heading_reward = 0.25 * max(0.0, yaw_cos)
    roll_cost = 1.20 * roll_sin + 0.20 * abs(roll_rate)
    yaw_cost = 0.25 * abs(yaw_rate)
    lateral_cost = 0.20 * abs(float(ctx.pos[1])) + 0.25 * abs(float(ctx.lateral_vel))

    # 3. Always-on hardware/servo protection (smooth actions, bounded speeds & torque).
    ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
    action_rate_cost = ctx.spec.action_rate_cost_weight * action_rate_sq
    joint_vel_cost = 0.025 * joint_vel_sq
    torque_cost = 0.008 * torque_sq

    reward = float(
        phase_reward
        + alive_reward
        + upright_reward
        + heading_reward
        - roll_cost
        - yaw_cost
        - lateral_cost
        - ctrl_cost
        - action_rate_cost
        - joint_vel_cost
        - torque_cost
    )
    return reward, fallen, {"upright": upright, "yaw_cos": yaw_cos, "roll_sin": roll_sin}
