"""Custom bipedal walking reward for Poppy.

Uses pelvis & chest orientation (instead of the neck-mounted head root),
ties alternating left/right foot clearance to the observable 1.0 Hz gait clock,
penalizes observable yaw-rate & lateral-velocity drift, and applies stronger
smoothness & upper-body regularization.
"""

from __future__ import annotations

import mujoco
import numpy as np

from itwalks.rewards import RewardContext

TARGET_FORWARD_VEL = 0.85  # m/s target walking speed
MIN_COM_Z = 0.35           # meters (standing CoM is ~0.49 m)
MIN_UPRIGHT = 0.65         # cos(~49 deg) max pelvis/chest tilt
MIN_HEADING = 0.50         # cos(60 deg) max yaw deviation from +X
FOOT_CONTACT_Z = 0.045     # foot geom center z when planted (~0.025 m at rest)
TARGET_FOOT_LIFT_Z = 0.105 # ideal swing-foot apex height (~6 cm above planted)
MAX_FOOT_LIFT_Z = 0.145    # discourage extreme high kicks
GAIT_FREQ_HZ = 1.0         # matches the 1.0 Hz phase clock in compute_object_observation
SWING_PHASE_DEADZONE = 0.15

# Head, chest roll, arms, and spine/abdomen joints (legs are Revolute_16..25).
UPPER_BODY_JOINTS = frozenset(f"Revolute_{i}" for i in range(1, 16))

# Per-model cached MuJoCo IDs & upper-body actuator indices (safe across AsyncVectorEnv workers).
_ID_CACHE: dict[
    tuple[int, str, tuple[int, ...]], tuple[int, int, int, int, np.ndarray]
] = {}


def _get_ids(
    model: mujoco.MjModel, prefix: str, actuator_ids: np.ndarray
) -> tuple[int, int, int, int, np.ndarray]:
    act_jids = tuple(int(model.actuator_trnid[int(aid), 0]) for aid in actuator_ids)
    key = (id(model), prefix, act_jids)
    cached = _ID_CACHE.get(key)
    if cached is not None:
        return cached
    pelvis_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}pelvis_1")
    chest_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}chest_1")
    rf_gid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}simple_foot_right_1_collision"
    )
    lf_gid = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}simple_foot_left_1_collision"
    )
    upper_body_indices = []
    for action_idx, jid in enumerate(act_jids):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jname.removeprefix(prefix) in UPPER_BODY_JOINTS:
            upper_body_indices.append(action_idx)
    ids = (
        pelvis_bid,
        chest_bid,
        rf_gid,
        lf_gid,
        np.asarray(upper_body_indices, dtype=np.int32),
    )
    _ID_CACHE[key] = ids
    return ids


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Compute smooth, symmetric bipedal walking reward and fall termination for Poppy."""
    pelvis_bid, chest_bid, rf_gid, lf_gid, upper_body_indices = _get_ids(
        ctx.model, ctx.obj_slice.prefix, ctx.obj_slice.actuator_ids
    )

    # Measure true torso/pelvis uprightness & heading (+X) rather than head_1.
    # At spawn_yaw=90 deg: pelvis local +X is world +Z, local +Y is world +X;
    # chest local -Y is world +Z, local -Z is world +X.
    r_pelvis = ctx.data.xmat[pelvis_bid].reshape(3, 3)
    r_chest = ctx.data.xmat[chest_bid].reshape(3, 3)
    pelvis_up = float(r_pelvis[2, 0])
    pelvis_heading = float(r_pelvis[0, 1])
    chest_up = float(-r_chest[2, 1])
    chest_heading = float(-r_chest[0, 2])

    upright = 0.5 * (pelvis_up + chest_up)
    heading = 0.5 * (pelvis_heading + chest_heading)
    com_z = float(ctx.pos[2])

    fallen = bool(
        com_z < MIN_COM_Z
        or pelvis_up < MIN_UPRIGHT
        or chest_up < MIN_UPRIGHT
        or pelvis_heading < MIN_HEADING
    )

    # 1. Forward velocity along +X (capped at TARGET_FORWARD_VEL) plus observable
    #    pelvis-frame lateral velocity and yaw-rate penalties (matching yaw-invariant obs).
    capped_vel = min(ctx.forward_vel, TARGET_FORWARD_VEL)
    overspeed = max(0.0, ctx.forward_vel - TARGET_FORWARD_VEL)
    vel_reward = 2.5 * capped_vel - 0.5 * overspeed

    fwd_xy = np.array([r_pelvis[0, 1], r_pelvis[1, 1]], dtype=np.float64)
    fwd_norm = float(np.linalg.norm(fwd_xy))
    if fwd_norm > 1e-6:
        fwd_xy /= fwd_norm
        left_xy = np.array([-fwd_xy[1], fwd_xy[0]], dtype=np.float64)
        vel_xy = (ctx.pos[:2] - ctx.prev_pos[:2]) / ctx.dt
        body_lat_vel = float(np.dot(vel_xy, left_xy))
    else:
        body_lat_vel = float(ctx.lateral_vel)
    yaw_rate = float(ctx.data.qvel[ctx.obj_slice.root_qvel_adr + 5])

    # 2. Survival + vertical pelvis/chest posture + straight +X heading.
    alive_reward = 0.0 if fallen else 1.0
    upright_reward = 1.0 * max(0.0, upright)
    heading_reward = 0.6 * max(0.0, heading)

    # 3. Phase-locked alternating left/right stride shaping (uses the 1.0 Hz clock
    #    already in obs so the policy gets an explicit, Markov left-vs-right step cue).
    rf_z = float(ctx.data.geom_xpos[rf_gid][2])
    lf_z = float(ctx.data.geom_xpos[lf_gid][2])
    r_planted = rf_z < FOOT_CONTACT_Z
    l_planted = lf_z < FOOT_CONTACT_Z

    phase_sin = float(np.sin(2.0 * np.pi * GAIT_FREQ_HZ * float(ctx.data.time)))
    clearance_span = TARGET_FOOT_LIFT_Z - FOOT_CONTACT_Z
    stride_bonus = 0.0
    if ctx.forward_vel > 0.15:
        if phase_sin > SWING_PHASE_DEADZONE and l_planted and not r_planted:
            # Right-foot swing half-cycle
            lift = min(1.0, max(0.0, (rf_z - FOOT_CONTACT_Z) / clearance_span))
            stride_bonus = 0.45 * lift
        elif phase_sin < -SWING_PHASE_DEADZONE and r_planted and not l_planted:
            # Left-foot swing half-cycle
            lift = min(1.0, max(0.0, (lf_z - FOOT_CONTACT_Z) / clearance_span))
            stride_bonus = 0.45 * lift

    high_kick_penalty = 1.5 * (
        max(0.0, rf_z - MAX_FOOT_LIFT_Z) + max(0.0, lf_z - MAX_FOOT_LIFT_Z)
    )

    # 4. Smoothness, drift, and upper-body regularization.
    action_delta = ctx.action - ctx.prev_action
    action_rate_cost = 0.14 * float(np.sum(np.square(action_delta)))
    ctrl_cost = 0.015 * float(np.sum(np.square(ctx.action)))
    joint_vel_cost = 0.002 * float(np.sum(np.square(ctx.joint_vel)))
    # Penalize upper-body actuators resolved by joint name (independent of YAML ordering).
    upper_body_cost = 0.04 * float(np.sum(np.square(ctx.action[upper_body_indices])))
    lateral_vel_cost = 0.35 * abs(body_lat_vel)
    yaw_rate_cost = 0.25 * abs(yaw_rate)
    lateral_pos_cost = 0.15 * abs(float(ctx.pos[1]))

    reward = float(
        vel_reward
        + alive_reward
        + upright_reward
        + heading_reward
        + stride_bonus
        - high_kick_penalty
        - action_rate_cost
        - ctrl_cost
        - joint_vel_cost
        - upper_body_cost
        - lateral_vel_cost
        - yaw_rate_cost
        - lateral_pos_cost
    )
    extra = {
        "upright": upright,
        "heading_cos": heading,
        "com_z": com_z,
        "rf_z": rf_z,
        "lf_z": lf_z,
    }
    return reward, fallen, extra
