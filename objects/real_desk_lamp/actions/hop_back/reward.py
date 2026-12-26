"""ST3215-HS (12V) servo-feasible 1 Hz backward Pixar hopping reward for real_desk_lamp.

Combines:
- smooth startup ramp (t < 0.60 s) easing from spawn q=0 to Q_STAND with zero frame-0 spike,
- crisp 1 Hz backward Pixar hops along -X (+9.5 cm apex lift, -0.95 m/s velocity, level +X gaze),
- purely Markov, bounded per-tick ST3215-HS envelope, saturation, speed, thermal RMS, and
  0-STL-collision barriers (zero critic blow-up, zero suicide trap, exact 1-tick GAE credit).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from itwalks.rewards import RewardContext

GAIT_PERIOD_SEC = 1.0         # Matches 1.0 Hz primary phase clock ([1.0, 2.0] Hz)
STARTUP_RAMP_SEC = 0.60       # Ease smoothly from spawn q=0 to Q_STAND before first hop at t=1.0s
CROUCH_PHASE_END = 0.17       # Coiled rearward anticipation crouch [0.00, 0.17)
HOP_PHASE_END = 0.60          # High-arc parabolic backward launch + flight [0.17, 0.60)
LAND_PHASE_END = 0.72         # Cushioned follow-through touchdown [0.60, 0.72)

TARGET_HOP_CLEARANCE = 0.095  # meters: crisp ST3215-HS-feasible Pixar backward apex (+9.5 cm)
TARGET_HOP_VEL = 0.95         # m/s: brisk backward hop speed target (-X)
MIN_UPRIGHT = 0.48            # cos(~61 deg): allow dynamic pitch, prevent flipping
MAX_ROLL_SIN = 0.42           # sin(~25 deg): keep hops strictly in the XZ plane
MIN_YAW_COS = 0.35            # cos(~70 deg): stay facing +X while hopping backward
BASE_REST_Z = 0.014           # meters: base_link origin z when silicone foot sits flat on floor

# Feetech ST3215-HS (12 V) physical envelope limits.
ST3215_STALL_TORQUE = 1.96
ST3215_NOLOAD_RAD_S = 106.0 * 2.0 * math.pi / 60.0  # 11.1003 rad/s
JOINT_THERM_WEIGHTS = np.array([1.35, 1.00, 0.50], dtype=np.float64)
JOINT_KP = np.array([10.5, 10.0, 4.8], dtype=np.float64)
JOINT_KV = np.array([0.20, 0.16, 0.08], dtype=np.float64)
CTRL_LO = np.array([-1.1, -1.25, -1.85], dtype=np.float64)
CTRL_HI = np.array([1.1, 0.78, 0.85], dtype=np.float64)

BULB_AXIS_LOCAL = np.array([0.0, 0.0, 1.0], dtype=np.float64)

BASE_BODY_NAMES = (
    "base_link",
    "silicone_base_1",
    "servo_base_mount_1",
    "st3215_hs_2_1",
    "battery_1",
    "h30_imu_1",
)

# Backward-hop Pixar reference postures [lower_arm, upper_arm, shade_head] (rad)
# with q[1] kept safely <= 0.60 for >4 mm exact STL clearance.
Q_ZERO = np.array([0.0, 0.0, 0.0], dtype=np.float64)
Q_STAND = np.array([-0.14, 0.50, -1.52], dtype=np.float64)
Q_CROUCH = np.array([-0.65, 0.56, -1.35], dtype=np.float64)
Q_HOP = np.array([0.20, -0.80, -0.88], dtype=np.float64)
Q_TUCK = np.array([-0.28, 0.46, -1.48], dtype=np.float64)
Q_LAND = np.array([-0.14, 0.46, -1.50], dtype=np.float64)
POSE_WEIGHTS = np.array([0.80, 1.20, 0.65], dtype=np.float64)

_BODY_ID_CACHE: dict[tuple[int, str], tuple[int, frozenset[int], int, int]] = {}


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


def _pose_score(q: np.ndarray, q_target: np.ndarray) -> float:
    """Strictly positive posture similarity in (0, 1]."""
    if q.size != q_target.size:
        return 0.0
    diff = q - q_target
    weighted_sq = float(np.sum(POSE_WEIGHTS * np.square(diff)))
    return math.exp(-1.1 * weighted_sq)


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward buoyant 1 Hz backward hopping (-X) strictly inside ST3215-HS (12V) limits."""
    base_bid, base_bids, shade_bid, floor_gid = _get_body_ids(ctx.model, ctx.obj_slice.prefix)
    base_z = float(ctx.data.xpos[base_bid, 2])
    shade_z = float(ctx.data.xpos[shade_bid, 2])
    shade_rot = ctx.data.xmat[shade_bid].reshape(3, 3)
    bulb_dir = shade_rot @ BULB_AXIS_LOCAL
    bulb_fwd_cos = float(bulb_dir[0])
    clearance = max(0.0, base_z - BASE_REST_Z)
    base_in_contact, non_base_contact = _inspect_floor_contacts(
        ctx.model, ctx.data, base_bids, floor_gid
    )
    base_in_air = (not base_in_contact) and (not non_base_contact)

    upright = float(ctx.upright)
    roll_sin = abs(float(ctx.root_rot[2, 1]))
    pitch_sin = abs(float(ctx.root_rot[2, 0]))
    fwd_xy = ctx.root_rot[:2, 0]
    fwd_norm = float(np.linalg.norm(fwd_xy))
    yaw_cos = float(fwd_xy[0] / fwd_norm) if fwd_norm > 1e-6 else float(ctx.heading_cos)

    fallen = bool(
        non_base_contact
        or upright < MIN_UPRIGHT
        or roll_sin > MAX_ROLL_SIN
        or yaw_cos < MIN_YAW_COS
    )

    sim_t = float(ctx.data.time)
    phase = (sim_t % GAIT_PERIOD_SEC) / GAIT_PERIOD_SEC

    root_qvel_adr = ctx.obj_slice.root_qvel_adr
    base_vx = float(ctx.data.qvel[root_qvel_adr + 0])
    back_vx = -base_vx  # Positive when hopping backward along -X
    base_vz = float(ctx.data.qvel[root_qvel_adr + 2])
    roll_rate = float(ctx.data.qvel[root_qvel_adr + 3])
    pitch_rate = float(ctx.data.qvel[root_qvel_adr + 4])
    yaw_rate = float(ctx.data.qvel[root_qvel_adr + 5])

    action_rate_sq = (
        float(np.mean(np.square(ctx.action - ctx.prev_action)))
        if ctx.action.size > 0
        else 0.0
    )
    torques = ctx.data.qfrc_actuator[ctx.obj_slice.joint_qvel_adrs]
    abs_torques = np.abs(torques)
    abs_jvel = np.abs(ctx.joint_vel)
    q = ctx.joint_pos

    curr = float(np.clip((ctx.train_progress - 0.14) / 0.22, 0.0, 1.0))

    # Purely Markov, bounded per-tick ST3215-HS envelope, saturation, speed, and thermal barrier.
    if abs_torques.size > 0 and abs_jvel.size == abs_torques.size:
        env_util = abs_torques / ST3215_STALL_TORQUE + abs_jvel / ST3215_NOLOAD_RAD_S
        max_env_util = float(np.max(env_util))

        env_soft_thr = 0.87 if (sim_t >= STARTUP_RAMP_SEC and phase < 0.48) else 0.82
        env_hard_thr = 0.93 if (sim_t >= STARTUP_RAMP_SEC and phase < 0.48) else 0.87
        speed_thr = 9.4 if (sim_t >= STARTUP_RAMP_SEC and phase < 0.48) else 7.2
        env_soft = np.maximum(0.0, env_util - env_soft_thr)
        env_hard = np.maximum(0.0, env_util - env_hard_thr)
        env_ceil = np.maximum(0.0, env_util - 0.945)
        sat_excess = np.maximum(0.0, abs_torques - 1.48)
        vel_excess = np.maximum(0.0, abs_jvel - speed_thr)
        # Unclipped PD torque demand provides a non-zero restoring gradient whenever an actuator
        # is pinned against its +/-1.85 N·m forcerange clip.
        if ctx.action.size == JOINT_KP.size and q.size == JOINT_KP.size:
            q_des = CTRL_LO + 0.5 * (np.clip(ctx.action, -1.0, 1.0) + 1.0) * (CTRL_HI - CTRL_LO)
            pd_demand = np.abs(JOINT_KP * (q_des - q) - JOINT_KV * ctx.joint_vel)
            pd_excess = np.maximum(0.0, pd_demand - 1.55)
        else:
            pd_excess = np.zeros_like(abs_torques)

        raw_env_pen = float(
            45.0 * np.sum(env_soft)
            + 380.0 * np.sum(env_hard)
            + 1600.0 * np.sum(np.square(np.minimum(env_ceil, 0.5)))
            + 480.0 * np.sum(sat_excess)
            + 65.0 * np.sum(vel_excess)
            + 45.0 * np.sum(pd_excess)
        )
        strict_uncap = float(np.clip((ctx.train_progress - 0.35) / 0.15, 0.0, 1.0))
        knee = 44.0 + 706.0 * strict_uncap
        tail = 10.0 + 50.0 * strict_uncap
        bounded_env_pen = (
            raw_env_pen
            if raw_env_pen <= knee
            else knee + tail * math.log1p((raw_env_pen - knee) / tail)
        )
        if ctx.step_count <= 2:
            bounded_env_pen *= 3.0
            if ctx.action.size >= 3:
                bounded_env_pen += 120.0 * float(np.sum(np.square(ctx.action)))
        elif ctx.step_count <= 12:
            bounded_env_pen *= 2.5
        early_env_pen = min(2.0, float(4.0 * np.sum(env_hard)))
        servo_env_cost = (1.0 - curr) * early_env_pen + curr * bounded_env_pen

        jw = JOINT_THERM_WEIGHTS if abs_torques.size == JOINT_THERM_WEIGHTS.size else 1.0
        if sim_t >= STARTUP_RAMP_SEC and 0.10 <= phase <= 0.34:
            th_ex = np.maximum(0.0, abs_torques - 0.62)
            strict_therm = 1.25 * float(np.sum(jw * np.square(np.minimum(th_ex, 1.5)))) + 0.14 * float(
                np.sum(jw * np.square(torques))
            )
        elif sim_t >= STARTUP_RAMP_SEC and 0.34 < phase < 0.48:
            th_ex = np.maximum(0.0, abs_torques - 0.30)
            strict_therm = 2.40 * float(np.sum(jw * np.square(np.minimum(th_ex, 1.5)))) + 0.30 * float(
                np.sum(jw * np.square(torques))
            )
        else:
            th_ex = np.maximum(0.0, abs_torques - 0.22)
            strict_therm = 4.20 * float(np.sum(jw * np.square(np.minimum(th_ex, 1.5)))) + 0.55 * float(
                np.sum(jw * np.square(torques))
            )
        thermal_cost = curr * strict_therm
    else:
        max_env_util = 0.0
        servo_env_cost = 0.0
        thermal_cost = 0.0

    # Markov exact-STL self-collision guard keeping q[1] <= 0.65 (>4 mm clearance).
    if q.size >= 3:
        self_coll_cost = float(
            18.0 * max(0.0, float(q[0]) - 0.72)
            + 48.0 * max(0.0, float(q[1]) - 0.65)
            + 12.0 * max(0.0, float(q[2]) - 0.15)
        )
    else:
        self_coll_cost = 0.0

    gaze_score = max(0.0, bulb_fwd_cos) * math.exp(-1.5 * abs(float(bulb_dir[2])))

    if sim_t < STARTUP_RAMP_SEC:
        # Smooth spawn ramp from q=0 to Q_STAND before the first cyclic hop at t=1.0 s.
        ramp = _smoothstep(sim_t / STARTUP_RAMP_SEC)
        q_target = (1.0 - ramp) * Q_ZERO + ramp * Q_STAND
        grounded = 1.0 if (base_in_contact and clearance < 0.012) else -1.5 * min(1.0, clearance / 0.025)
        phase_reward = (
            2.2 * _pose_score(q, q_target)
            + grounded
            - 0.8 * abs(base_vx)
            - 0.4 * abs(pitch_rate)
        )

    elif phase < CROUCH_PHASE_END:
        u = min(1.0, phase / (CROUCH_PHASE_END * 0.85))
        q_target = (1.0 - u) * Q_STAND + u * Q_CROUCH
        grounded = 0.80 if (base_in_contact and clearance < 0.012) else -2.0 * min(1.0, clearance / 0.025)
        phase_reward = (
            1.40 * _pose_score(q, q_target)
            + grounded
            - 0.70 * abs(base_vx)
            - 0.40 * max(0.0, base_vz)
        )

    elif phase < HOP_PHASE_END:
        u = (phase - CROUCH_PHASE_END) / (HOP_PHASE_END - CROUCH_PHASE_END)
        target_clear = TARGET_HOP_CLEARANCE * 4.0 * u * (1.0 - u)

        back_dir_gate = float(np.clip((back_vx + 0.05) / 0.22, 0.0, 1.0))

        takeoff = (
            7.0 * min(max(0.0, base_vz), 1.50) * (0.20 + 0.80 * back_dir_gate)
            if u < 0.36
            else 0.0
        )
        arc_track = 2.0 * max(0.0, 1.0 - abs(clearance - target_clear) / 0.095) * back_dir_gate
        lift = (
            18.0 * min(clearance, TARGET_HOP_CLEARANCE) / TARGET_HOP_CLEARANCE
            + 20.0 * min(max(0.0, clearance - 0.035), 0.060) / 0.060
        ) * back_dir_gate

        in_core_flight = 0.08 <= u <= 0.92
        air = (
            5.5
            if (in_core_flight and base_in_air and clearance > 0.022 and back_vx > 0.14)
            else 0.0
        )

        capped_bvx = min(back_vx, TARGET_HOP_VEL)
        air_gate = 1.0 if base_in_air else min(1.0, clearance / 0.020)
        ground_floor = 0.25 - 0.15 * curr
        if capped_bvx >= 0.0:
            vel_reward = 22.0 * capped_bvx * (ground_floor + (1.0 - ground_floor) * air_gate)
        else:
            vel_reward = 3.0 * capped_bvx

        if 0.02 <= u <= 0.30:
            pose = 1.10 * _pose_score(q, Q_HOP)
        elif 0.32 <= u <= 0.72:
            q_mid = (1.0 - curr) * Q_HOP + curr * Q_TUCK
            pose = 0.95 * _pose_score(q, q_mid)
        else:
            pose = 0.60 * _pose_score(q, Q_LAND)

        excess_pitch_cost = (1.0 + curr * 1.4) * max(0.0, pitch_sin - 0.34)
        phase_reward = takeoff + arc_track + lift + air + vel_reward + pose - excess_pitch_cost

    elif phase < LAND_PHASE_END:
        grounded = 1.0 if (base_in_contact and clearance < 0.012) else -1.5 * min(1.0, clearance / 0.025)
        phase_reward = (
            grounded
            + 0.80 * _pose_score(q, Q_LAND)
            - 0.60 * abs(base_vx)
            - 0.35 * (abs(pitch_rate) + abs(roll_rate) + abs(yaw_rate))
        )

    else:
        grounded = 0.80 if (base_in_contact and clearance < 0.010) else -1.5 * min(1.0, clearance / 0.025)
        phase_reward = (
            grounded
            + 1.00 * _pose_score(q, Q_STAND)
            + 1.60 * gaze_score
            - 0.65 * abs(base_vx)
            - 0.40 * (abs(pitch_rate) + abs(roll_rate) + abs(yaw_rate))
            - 0.60 * action_rate_sq
        )

    fall_pen = -1500.0
    alive_reward = fall_pen if fallen else 0.45
    upright_reward = 0.40 * max(0.0, upright)
    heading_reward = 0.45 * max(0.0, yaw_cos)
    camera_reward = 1.40 * gaze_score if phase < LAND_PHASE_END else 0.0
    roll_cost = 1.40 * roll_sin + 0.20 * abs(roll_rate)
    yaw_cost = 0.55 * abs(yaw_rate)
    lateral_cost = 0.40 * abs(float(ctx.pos[1])) + 0.30 * abs(float(ctx.lateral_vel))
    fwd_drift_cost = 2.0 * max(0.0, float(ctx.pos[0]) - ctx.start_x)
    action_rate_cost = ctx.spec.action_rate_cost_weight * action_rate_sq

    reward = float(
        phase_reward
        + alive_reward
        + upright_reward
        + heading_reward
        + camera_reward
        - roll_cost
        - yaw_cost
        - lateral_cost
        - fwd_drift_cost
        - action_rate_cost
        - servo_env_cost
        - thermal_cost
        - self_coll_cost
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
            "bulb_fwd_cos": bulb_fwd_cos,
            "base_in_air": float(base_in_air),
            "non_base_contact": float(non_base_contact),
            "st3215_env_max": max_env_util,
            "back_dist": float(ctx.start_x - float(ctx.pos[0])),
        },
    )
