"""ST3215-HS (12V) servo-safe 1 Hz expressive Pixar double-nod gesture for real_desk_lamp.

Coordinated 3-joint "yes!" double-nod keeping the silicone base planted flat and stationary
while bobbing the yellow cone shade and twin-tube neck smoothly within Feetech ST3215-HS limits.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from itwalks.rewards import RewardContext

GAIT_PERIOD_SEC = 1.0       # Matches 1.0 Hz primary phase clock ([1.0, 2.0] Hz)
BASE_REST_Z = 0.015         # meters: base_link origin z when 4 mm silicone foot sits flat on floor
STARTUP_RAMP_SEC = 0.45     # Smoothly blend from spawn q=0 into the cyclic nod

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
)

# Expressive coordinated 3-joint nod keyframes [lower_arm, upper_arm, shade_head] (rad):
Q_ZERO = np.array([0.0, 0.0, 0.0], dtype=np.float64)
Q_STAND = np.array([-0.12, 0.52, -1.52], dtype=np.float64)
Q_NOD_UP = np.array([-0.18, 0.28, -1.72], dtype=np.float64)
Q_NOD_DOWN = np.array([-0.04, 0.58, -0.75], dtype=np.float64)

POSE_WEIGHTS = np.array([1.2, 1.4, 2.6], dtype=np.float64)

# Target bulb pitch z-component sin(pitch) aligned with keyframes.
PITCH_STAND_SIN = 0.0
PITCH_UP_SIN = 0.44      # ~+26 deg upward gaze
PITCH_DOWN_SIN = -0.78   # ~-51 deg decisive nod down

_BODY_ID_CACHE: dict[tuple[int, str], tuple[int, frozenset[int], int, int]] = {}
_ROLLING_STATE: dict[int, tuple[float, float]] = {}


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


def _nod_reference(phase: float) -> tuple[np.ndarray, float]:
    """Return smooth (q_target, target_bulb_sin_pitch) for a 1 Hz double-nod + attentive pause."""
    if phase < 0.16:
        s = _smoothstep(phase / 0.16)
        return (1.0 - s) * Q_STAND + s * Q_NOD_UP, (1.0 - s) * PITCH_STAND_SIN + s * PITCH_UP_SIN
    if phase < 0.38:
        s = _smoothstep((phase - 0.16) / 0.22)
        return (1.0 - s) * Q_NOD_UP + s * Q_NOD_DOWN, (1.0 - s) * PITCH_UP_SIN + s * PITCH_DOWN_SIN
    if phase < 0.56:
        s = _smoothstep((phase - 0.38) / 0.18)
        return (1.0 - s) * Q_NOD_DOWN + s * Q_NOD_UP, (1.0 - s) * PITCH_DOWN_SIN + s * PITCH_UP_SIN
    if phase < 0.78:
        s = _smoothstep((phase - 0.56) / 0.22)
        return (1.0 - s) * Q_NOD_UP + s * Q_NOD_DOWN, (1.0 - s) * PITCH_UP_SIN + s * PITCH_DOWN_SIN
    if phase < 0.94:
        s = _smoothstep((phase - 0.78) / 0.16)
        return (
            (1.0 - s) * Q_NOD_DOWN + s * Q_STAND,
            (1.0 - s) * PITCH_DOWN_SIN + s * PITCH_STAND_SIN,
        )
    return Q_STAND.copy(), PITCH_STAND_SIN


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward a crisp, grounded 1 Hz double-nod strictly inside ST3215-HS servo limits."""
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

    sim_t = float(ctx.data.time)
    phase = (sim_t % GAIT_PERIOD_SEC) / GAIT_PERIOD_SEC
    q_cyclic, target_pitch_cyclic = _nod_reference(phase)
    if sim_t < STARTUP_RAMP_SEC:
        ramp = _smoothstep(sim_t / STARTUP_RAMP_SEC)
        q_target = (1.0 - ramp) * Q_ZERO + ramp * q_cyclic
        target_pitch_sin = (1.0 - ramp) * (-0.90) + ramp * target_pitch_cyclic
    else:
        q_target = q_cyclic
        target_pitch_sin = target_pitch_cyclic

    q = ctx.joint_pos
    if q.size == q_target.size:
        diff = q - q_target
        weighted_sq = float(np.sum(POSE_WEIGHTS * np.square(diff)))
        pose_err = float(np.sqrt(np.mean(np.square(diff))))
        pose_reward = 6.5 * math.exp(-3.2 * weighted_sq)
    else:
        pose_err = 0.0
        pose_reward = 0.0

    pitch_err = abs(bulb_sin_pitch - target_pitch_sin)
    pitch_reward = 4.5 * math.exp(-5.0 * pitch_err * pitch_err)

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

    curr = float(np.clip((ctx.train_progress - 0.15) / 0.25, 0.0, 1.0))

    # Rolling window of envelope violations: a single spike on step 0 suppresses reward for the
    # next ~35 ticks (~0.7s), giving a huge smooth gradient without ever going deeply negative!
    data_key = id(ctx.data)
    if ctx.step_count <= 1 or data_key not in _ROLLING_STATE:
        prev_env_over = 0.0
        prev_sat_over = 0.0
    else:
        prev_env_over, prev_sat_over = _ROLLING_STATE[data_key]

    if abs_torques.size > 0 and abs_jvel.size == abs_torques.size:
        env_util = abs_torques / ST3215_STALL_TORQUE + abs_jvel / ST3215_NOLOAD_RAD_S
        max_env_util = float(np.max(env_util))
        inst_env_over = max(0.0, max_env_util - 0.80)
        inst_sat_over = float(np.max(np.maximum(0.0, abs_torques - 1.15)))
        recent_env_over = max(inst_env_over, prev_env_over * 0.965)
        recent_sat_over = max(inst_sat_over, prev_sat_over * 0.965)
        _ROLLING_STATE[data_key] = (recent_env_over, recent_sat_over)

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

    smooth_gate = math.exp(-0.65 * action_rate_sq)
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

    # Strictly non-negative reward: crisp grounded double-nod with 0% env_out scores highest!
    base_alive = (1.0 + 0.5 * upright + 0.5 * max(0.0, yaw_cos)) * (0.2 + 0.8 * servo_gate)
    nod_score = (pose_reward + pitch_reward) * grounded_gate * still_gate * servo_gate * tq_gate * smooth_gate * coll_gate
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
