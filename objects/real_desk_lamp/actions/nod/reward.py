"""ST3215-HS (12V) servo-safe 0.5 Hz expressive Pixar double-nod gesture for real_desk_lamp.

Centered directly on the lamp's attentive idle_pose [-0.30, 0.55, -1.37] so pressing 'nod'
from idle in the playground or on hardware starts smoothly with zero startup fling, keeping
the 16 g anti-slip base planted flat while performing a crisp double-nod + attentive pause.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from itwalks.rewards import RewardContext
from itwalks.scene_builder import ObjectSlice

GAIT_PERIOD_SEC = 2.0       # Matches 0.5 Hz primary phase clock ([0.5, 1.0] Hz)
BASE_REST_Z = 0.015         # meters: base_link origin z when 4 mm base pad sits flat on floor
STARTUP_RAMP_FAR_SEC = 0.45 # Smoothly blend when starting far from idle (e.g. q=0)
STARTUP_RAMP_NEAR_SEC = 0.08

# Feetech ST3215-HS (12 V) physical envelope limits.
ST3215_STALL_TORQUE = 1.96
ST3215_NOLOAD_RAD_S = 106.0 * 2.0 * math.pi / 60.0  # 11.1003 rad/s

BULB_AXIS_LOCAL = np.array([0.0, 0.0, 1.0], dtype=np.float64)

BASE_BODY_NAMES = (
    "base_link",
    "silicone_base_1",
    "servo_base_mount_1",
    "st3215_hs_2_1",
    "battery_holder_1",
    "battery_1",
    "h30_imu_1",
    "front_ballast_1",
)

# Expressive coordinated 3-joint nod keyframes [lower_arm, upper_arm, shade_head] (rad),
# centered on idle_pose [-0.30, 0.55, -1.37] (level 0 deg gaze, CoM_x = -24.5 mm +- 2.5 mm):
Q_ZERO = np.array([0.0, 0.0, 0.0], dtype=np.float64)
Q_STAND = np.array([-0.30, 0.55, -1.37], dtype=np.float64)
Q_NOD_UP = np.array([-0.34, 0.42, -1.65], dtype=np.float64)
Q_NOD_DOWN = np.array([-0.22, 0.62, -0.78], dtype=np.float64)

POSE_WEIGHTS = np.array([1.6, 1.6, 2.6], dtype=np.float64)

# Target bulb pitch z-component sin(pitch) aligned with keyframes.
PITCH_STAND_SIN = 0.0     # ~0 deg level attentive gaze
PITCH_UP_SIN = 0.434      # ~+26 deg gentle upward lift
PITCH_DOWN_SIN = -0.675   # ~-42.5 deg decisive downward nod

_BODY_ID_CACHE: dict[tuple[int, str], tuple[int, frozenset[int], int, int]] = {}
_ROLLING_STATE: dict[int, tuple[float, float, np.ndarray, float]] = {}


def _get_body_ids(model: mujoco.MjModel, prefix: str) -> tuple[int, frozenset[int], int, int]:
    key = (id(model), prefix)
    cached = _BODY_ID_CACHE.get(key)
    if cached is not None:
        return cached
    base_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}base_link"))
    base_bids = frozenset(
        bid
        for name in BASE_BODY_NAMES
        if (bid := int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{name}"))) >= 0
    )
    shade_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}cone_shade_1"))
    floor_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"))
    ids = (base_bid, base_bids, shade_bid, floor_gid)
    _BODY_ID_CACHE[key] = ids
    return ids


def _inspect_floor_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_bids: frozenset[int],
    floor_gid: int,
) -> tuple[bool, bool]:
    base_contact = False
    non_base_contact = False
    for idx in range(int(data.ncon)):
        con = data.contact[idx]
        if con.geom1 == floor_gid:
            other_bid = int(model.geom_bodyid[con.geom2])
        elif con.geom2 == floor_gid:
            other_bid = int(model.geom_bodyid[con.geom1])
        else:
            continue
        if other_bid in base_bids:
            base_contact = True
        else:
            non_base_contact = True
    return base_contact, non_base_contact


def _smoothstep(u: float) -> float:
    c = float(np.clip(u, 0.0, 1.0))
    return 0.5 - 0.5 * math.cos(math.pi * c)


def reset_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_slice: ObjectSlice,
    np_random: np.random.Generator,
) -> None:
    """Spawn upright across idle_pose (primary), neutral q=0, and varied upright poses.

    Ensures pressing 'nod' from idle_pose or right after another action is strictly
    in-distribution with zero startup fling.
    """
    u = float(np_random.random())
    if u < 0.60:
        q = Q_STAND + np_random.uniform([-0.08, -0.08, -0.12], [0.08, 0.08, 0.12])
    elif u < 0.85:
        q = Q_ZERO + np_random.uniform(-0.04, 0.04, size=3)
    else:
        q = np.array(
            [
                float(np_random.uniform(-0.45, 0.20)),
                float(np_random.uniform(-0.20, 0.60)),
                float(np_random.uniform(-1.65, 0.10)),
            ],
            dtype=np.float64,
        )

    q_adrs = obj_slice.joint_qpos_adrs
    act_ids = obj_slice.actuator_ids
    if len(q_adrs) == 3:
        lo = model.actuator_ctrlrange[act_ids, 0]
        hi = model.actuator_ctrlrange[act_ids, 1]
        q = np.clip(q, lo, hi)
        data.qpos[q_adrs] = q
        data.ctrl[act_ids] = q

    yaw_noise = float(np_random.uniform(-0.05, 0.05))
    half_yaw = 0.5 * yaw_noise
    yaw_quat = np.array([math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)], dtype=np.float64)
    root_quat_slice = slice(obj_slice.root_qpos_adr + 3, obj_slice.root_qpos_adr + 7)
    base_quat = data.qpos[root_quat_slice].copy()
    perturbed_quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(perturbed_quat, yaw_quat, base_quat)
    data.qpos[root_quat_slice] = perturbed_quat

    mujoco.mj_forward(model, data)
    for _ in range(25):
        mujoco.mj_step(model, data)


def _nod_reference(phase: float) -> tuple[np.ndarray, float]:
    """Return smooth (q_target, target_bulb_sin_pitch) for a 2 s double-nod + attentive pause."""
    if phase < 0.12:
        s = _smoothstep(phase / 0.12)
        return (1.0 - s) * Q_STAND + s * Q_NOD_UP, (1.0 - s) * PITCH_STAND_SIN + s * PITCH_UP_SIN
    if phase < 0.32:
        s = _smoothstep((phase - 0.12) / 0.20)
        return (1.0 - s) * Q_NOD_UP + s * Q_NOD_DOWN, (1.0 - s) * PITCH_UP_SIN + s * PITCH_DOWN_SIN
    if phase < 0.46:
        s = _smoothstep((phase - 0.32) / 0.14)
        return (1.0 - s) * Q_NOD_DOWN + s * Q_NOD_UP, (1.0 - s) * PITCH_DOWN_SIN + s * PITCH_UP_SIN
    if phase < 0.66:
        s = _smoothstep((phase - 0.46) / 0.20)
        return (1.0 - s) * Q_NOD_UP + s * Q_NOD_DOWN, (1.0 - s) * PITCH_UP_SIN + s * PITCH_DOWN_SIN
    if phase < 0.82:
        s = _smoothstep((phase - 0.66) / 0.16)
        return (
            (1.0 - s) * Q_NOD_DOWN + s * Q_STAND,
            (1.0 - s) * PITCH_DOWN_SIN + s * PITCH_STAND_SIN,
        )
    return Q_STAND.copy(), PITCH_STAND_SIN


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward a crisp, grounded 0.5 Hz Pixar double-nod strictly inside ST3215-HS limits."""
    base_bid, base_bids, shade_bid, floor_gid = _get_body_ids(ctx.model, ctx.obj_slice.prefix)
    base_z = float(ctx.data.xpos[base_bid, 2])
    clearance = max(0.0, base_z - BASE_REST_Z)
    base_in_contact, non_base_contact = _inspect_floor_contacts(
        ctx.model, ctx.data, base_bids, floor_gid
    )

    shade_rot = ctx.data.xmat[shade_bid].reshape(3, 3)
    bulb_dir = shade_rot @ BULB_AXIS_LOCAL
    bulb_sin_pitch = float(bulb_dir[2])
    bulb_pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, bulb_sin_pitch))))

    upright = float(ctx.upright)
    roll_sin = abs(float(ctx.root_rot[2, 1]))
    pitch_sin = abs(float(ctx.root_rot[2, 0]))
    fwd_xy = ctx.root_rot[:2, 0]
    fwd_norm = float(np.linalg.norm(fwd_xy))
    yaw_cos = float(fwd_xy[0] / fwd_norm) if fwd_norm > 1e-6 else float(ctx.heading_cos)

    fallen = bool(non_base_contact or upright < 0.55 or roll_sin > 0.45 or yaw_cos < 0.35)
    if fallen:
        _ROLLING_STATE.pop(id(ctx.data), None)
        return (
            0.0,
            True,
            {
                "upright": upright,
                "bulb_pitch_deg": bulb_pitch_deg,
                "pose_err": 1.0,
                "base_drift_m": 0.0,
                "st3215_env_max": 0.0,
            },
        )

    q = ctx.joint_pos
    data_key = id(ctx.data)
    if ctx.step_count <= 1 or data_key not in _ROLLING_STATE:
        prev_env_over = 0.0
        prev_sat_over = 0.0
        q_start = q.copy() if q.size == 3 else Q_STAND.copy()
        pitch_start = bulb_sin_pitch
    else:
        prev_env_over, prev_sat_over, q_start, pitch_start = _ROLLING_STATE[data_key]

    sim_t = float(ctx.data.time)
    phase = (sim_t % GAIT_PERIOD_SEC) / GAIT_PERIOD_SEC
    q_cyclic, target_pitch_cyclic = _nod_reference(phase)

    dist_from_stand = float(np.linalg.norm(q_start - Q_STAND))
    ramp_sec = STARTUP_RAMP_FAR_SEC if dist_from_stand > 0.25 else STARTUP_RAMP_NEAR_SEC
    if sim_t < ramp_sec:
        ramp = _smoothstep(sim_t / ramp_sec)
        q_target = (1.0 - ramp) * q_start + ramp * q_cyclic
        target_pitch_sin = (1.0 - ramp) * pitch_start + ramp * target_pitch_cyclic
    else:
        q_target = q_cyclic
        target_pitch_sin = target_pitch_cyclic

    if q.size == q_target.size:
        diff = q - q_target
        weighted_sq = float(np.sum(POSE_WEIGHTS * np.square(diff)))
        pose_err = float(np.sqrt(np.mean(np.square(diff))))
        # Wide basin guides from any spawn (q=0 or idle) + sharp basin nails exact nod keyframes.
        pose_reward = 2.5 * math.exp(-0.45 * weighted_sq) + 5.5 * math.exp(-3.2 * weighted_sq)
    else:
        pose_err = 0.0
        pose_reward = 0.0

    pitch_err = abs(bulb_sin_pitch - target_pitch_sin)
    pitch_reward = 1.5 * math.exp(-1.0 * pitch_err * pitch_err) + 3.5 * math.exp(
        -5.0 * pitch_err * pitch_err
    )

    root_qvel_adr = ctx.obj_slice.root_qvel_adr
    base_vx = float(ctx.data.qvel[root_qvel_adr + 0])
    base_vy = float(ctx.data.qvel[root_qvel_adr + 1])
    base_vz = float(ctx.data.qvel[root_qvel_adr + 2])
    ang_rate_sq = float(np.sum(np.square(ctx.data.qvel[root_qvel_adr + 3 : root_qvel_adr + 6])))

    drift_x = abs(float(ctx.pos[0]) - ctx.start_x)
    drift_y = abs(float(ctx.pos[1]))
    base_drift = math.hypot(drift_x, drift_y)

    grounded_gate = 1.0 if (base_in_contact and clearance < 0.008) else math.exp(-40.0 * clearance)
    still_gate = math.exp(
        -5.0 * base_drift
        - 1.5 * math.hypot(base_vx, base_vy)
        - 1.5 * abs(base_vz)
        - 2.0 * (pitch_sin + roll_sin)
        - 0.2 * min(ang_rate_sq, 15.0)
    )

    action_rate_sq = (
        float(np.mean(np.square(ctx.action - ctx.prev_action)))
        if ctx.action.size > 0
        else 0.0
    )
    torques = ctx.data.qfrc_actuator[ctx.obj_slice.joint_qvel_adrs]
    abs_torques = np.abs(torques)
    abs_jvel = np.abs(ctx.joint_vel)

    curr = float(np.clip((ctx.train_progress - 0.30) / 0.25, 0.0, 1.0))

    if abs_torques.size > 0 and abs_jvel.size == abs_torques.size:
        env_util = abs_torques / ST3215_STALL_TORQUE + abs_jvel / ST3215_NOLOAD_RAD_S
        max_env_util = float(np.max(env_util))
        inst_env_over = max(0.0, max_env_util - 0.80)
        inst_sat_over = float(np.max(np.maximum(0.0, abs_torques - 1.15)))
        recent_env_over = max(inst_env_over, prev_env_over * 0.965)
        recent_sat_over = max(inst_sat_over, prev_sat_over * 0.965)
        _ROLLING_STATE[data_key] = (recent_env_over, recent_sat_over, q_start, pitch_start)

        strict_gate = 1.0 / (
            1.0
            + 8.0 * recent_env_over
            + 10.0 * recent_sat_over
            + 30.0 * (recent_env_over ** 2)
        )
        servo_gate = (1.0 - curr) * (1.0 / (1.0 + 1.5 * inst_env_over)) + curr * strict_gate
        tq_gate = math.exp(-0.25 * float(np.sum(np.square(torques))))
    else:
        max_env_util = 0.0
        servo_gate = 1.0
        tq_gate = 1.0

    smooth_gate = math.exp(-0.85 * action_rate_sq)
    coll_gate = (
        math.exp(
            -6.0
            * (
                max(0.0, float(q[0]) - 0.65)
                + 2.5 * max(0.0, float(q[1]) - 0.64)
                + max(0.0, float(q[2]) - 0.15)
            )
        )
        if q.size >= 3
        else 1.0
    )

    base_alive = (1.0 + 0.5 * upright + 0.5 * max(0.0, yaw_cos)) * (0.2 + 0.8 * servo_gate)
    nod_score = (
        (pose_reward + pitch_reward)
        * grounded_gate
        * still_gate
        * servo_gate
        * tq_gate
        * smooth_gate
        * coll_gate
    )
    reward = float(base_alive + nod_score)
    return (
        reward,
        False,
        {
            "upright": upright,
            "bulb_pitch_deg": bulb_pitch_deg,
            "pose_err": pose_err,
            "base_drift_m": base_drift,
            "st3215_env_max": max_env_util,
        },
    )
