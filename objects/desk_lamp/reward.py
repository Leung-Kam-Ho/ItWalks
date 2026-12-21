"""Custom servo-safe upright Pixar hopping reward for Desk Lamp.

Ties locomotion to the observable 1.0 Hz phase clock in ``obs`` and strictly
forbids non-base floor contacts (so the lamp can never rest or crawl on its
shade like a worm):
  - ``0.00–0.45 s`` (hop phase): lift the yellow base cleanly off the floor and
    hop forward along +X at a gentle capped speed.
  - ``0.45–0.60 s`` (landing buffer): soft upright touchdown onto the base.
  - ``0.60–0.95 s`` (settle phase): rest flat and upright on the circular yellow
    base (``upright -> 1.0``) until linear, angular, and joint velocities calm
    down before the next hop.

Always-on penalties on action rate, joint velocity, and actuator torque keep
motion smooth and safe for real servos.
"""

from __future__ import annotations

import mujoco
import numpy as np

from itwalks.rewards import RewardContext

GAIT_PERIOD_SEC = 1.0      # Matches the 1.0 Hz phase clock in compute_object_observation
HOP_PHASE_END = 0.45       # Active upright hop window [0.00, 0.45)
SETTLE_PHASE_START = 0.60  # Calm upright rest window [0.60, 0.95)
SETTLE_PHASE_END = 0.95
TARGET_HOP_VEL = 0.65      # m/s gentle capped hop speed
MIN_UPRIGHT = 0.45         # cos(~63 deg): allow dynamic mid-air hop pitch, prevent flipping
MAX_ROLL_SIN = 0.45        # sin(~27 deg): keep hops strictly in the XZ plane
MIN_YAW_COS = 0.30         # cos(~72 deg): stay pointed along +X
BASE_REST_Z = 0.018        # meters: base_link center z when flat on floor

_BODY_ID_CACHE: dict[tuple[int, str], tuple[int, int, int]] = {}


def _get_body_ids(model: mujoco.MjModel, prefix: str) -> tuple[int, int, int]:
    key = (id(model), prefix)
    cached = _BODY_ID_CACHE.get(key)
    if cached is not None:
        return cached
    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}base_link")
    shade_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}shade_head")
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    ids = (int(base_bid), int(shade_bid), int(floor_gid))
    _BODY_ID_CACHE[key] = ids
    return ids


def _has_non_base_floor_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_bid: int,
    floor_gid: int,
) -> bool:
    """Return True if any lamp link other than base_link touches the arena floor."""
    for idx in range(int(data.ncon)):
        con = data.contact[idx]
        if con.geom1 == floor_gid:
            other_bid = int(model.geom_bodyid[con.geom2])
        elif con.geom2 == floor_gid:
            other_bid = int(model.geom_bodyid[con.geom1])
        else:
            continue
        if other_bid != base_bid:
            return True
    return False


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward smooth, servo-safe 1 Hz upright Pixar-style hop → settle → hop motion."""
    base_bid, shade_bid, floor_gid = _get_body_ids(ctx.model, ctx.obj_slice.prefix)
    base_z = float(ctx.data.xpos[base_bid, 2])
    shade_z = float(ctx.data.xpos[shade_bid, 2])
    non_base_contact = _has_non_base_floor_contact(ctx.model, ctx.data, base_bid, floor_gid)

    upright = float(ctx.upright)
    # Lateral roll projection (|sin(roll)| = |gravity_local[1]|): 0 for pure XZ hopping.
    roll_sin = abs(float(ctx.root_rot[2, 1]))
    # Horizontal heading cosine independent of hop pitch.
    fwd_xy = ctx.root_rot[:2, 0]
    fwd_norm = float(np.linalg.norm(fwd_xy))
    yaw_cos = float(fwd_xy[0] / fwd_norm) if fwd_norm > 1e-6 else float(ctx.heading_cos)

    fallen = bool(
        non_base_contact
        or upright < MIN_UPRIGHT
        or roll_sin > MAX_ROLL_SIN
        or yaw_cos < MIN_YAW_COS
    )

    # 1. Phase-scheduled upright hop -> land -> settle cycle aligned with 1.0 Hz obs clock.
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
        # Reward smooth forward motion + gentle controlled base lift (2-5 cm) during hop window.
        capped_vel = min(fwd_vel, TARGET_HOP_VEL)
        overspeed = max(0.0, fwd_vel - TARGET_HOP_VEL)
        lift_frac = min(1.0, max(0.0, (base_z - (BASE_REST_Z + 0.008)) / 0.040))
        hop_lift_bonus = 0.70 * lift_frac if fwd_vel > 0.05 else 0.0
        phase_reward = 4.0 * capped_vel - 1.5 * overspeed + hop_lift_bonus
    elif in_settle:
        # Stand tall and flat on the circular yellow base and wait until calm before next hop.
        flat_bonus = 1.4 * max(0.0, upright)
        tall_bonus = 0.4 * min(1.0, max(0.0, (shade_z - 0.18) / 0.15))
        grounded_bonus = 0.45 * max(0.0, 1.0 - max(0.0, base_z - (BASE_REST_Z + 0.006)) / 0.035)
        stillness_cost = (
            0.70 * abs(fwd_vel)
            + 0.45 * abs(pitch_rate)
            + 0.45 * abs(roll_rate)
            + 0.45 * abs(yaw_rate)
            + 0.14 * joint_vel_sq
            + 1.00 * action_rate_sq
        )
        phase_reward = flat_bonus + tall_bonus + grounded_bonus - stillness_cost
    else:
        # Soft upright touchdown window.
        phase_reward = 0.5 * min(fwd_vel, 0.3)

    # 2. Upright survival, straight heading, and anti-wobble penalties.
    alive_reward = 0.0 if fallen else 0.45
    upright_reward = 0.55 * max(0.0, upright)
    heading_reward = 0.25 * max(0.0, yaw_cos)
    roll_cost = 1.40 * roll_sin + 0.20 * abs(roll_rate)
    yaw_cost = 0.25 * abs(yaw_rate)
    lateral_cost = 0.20 * abs(float(ctx.pos[1])) + 0.25 * abs(float(ctx.lateral_vel))

    # 3. Always-on hardware/servo protection (smooth actions, bounded speeds & torque).
    ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
    action_rate_cost = ctx.spec.action_rate_cost_weight * action_rate_sq
    joint_vel_cost = 0.025 * joint_vel_sq
    torque_cost = 0.005 * torque_sq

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
    return (
        reward,
        fallen,
        {
            "upright": upright,
            "yaw_cos": yaw_cos,
            "roll_sin": roll_sin,
            "base_z": base_z,
            "shade_z": shade_z,
            "non_base_contact": float(non_base_contact),
        },
    )
