"""ST3215-HS (12V) servo-feasible self-righting (`get_up`) action for real_desk_lamp.

Spawns the lamp in diverse physically recoverable fallen states (back-falls matching
playground tips, upside-down/forward tumbles, plus tilted/upright recovery poses so
holding the button stays calmly planted) and trains a smooth recovery back to the
balanced upright ``Q_STAND`` posture strictly within Feetech ST3215-HS (12V) torque,
speed, linear envelope, thermal RMS, and 0-STL-self-collision limits.

Uses a purely Markov, bounded per-tick ST3215-HS envelope barrier (same ``knee + log1p``
structure as ``hop_back``) for exact 1-tick GAE credit and zero critic blow-up.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from itwalks.rewards import RewardContext
from itwalks.scene_builder import ObjectSlice, set_neutral_actuator_ctrl

BASE_REST_Z = 0.015  # meters: base_link origin z when 4 mm silicone foot sits flat on floor
STARTUP_RAMP_SEC = 0.60  # Smoothly ramp into Q_STAND so tick-0 starts never spike PD torque

# Feetech ST3215-HS (12 V) physical envelope limits.
ST3215_STALL_TORQUE = 1.96
ST3215_NOLOAD_RAD_S = 106.0 * 2.0 * math.pi / 60.0  # 11.1003 rad/s
JOINT_THERM_WEIGHTS = np.array([1.30, 1.00, 0.55], dtype=np.float64)
JOINT_KP = np.array([10.5, 10.0, 4.8], dtype=np.float64)
JOINT_KV = np.array([0.20, 0.16, 0.08], dtype=np.float64)
CTRL_LO = np.array([-1.1, -1.25, -1.85], dtype=np.float64)
CTRL_HI = np.array([1.1, 0.78, 0.85], dtype=np.float64)
# Safe per-step PD tracking margin |q_des - q| keeping torques & velocities inside ST3215-HS.
SAFE_SLEW_RAD = np.array([0.08, 0.07, 0.08], dtype=np.float64)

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

# Balanced upright Pixar standing posture [lower_arm, upper_arm, shade_head] (rad).
Q_ZERO = np.array([0.0, 0.0, 0.0], dtype=np.float64)
Q_STAND = np.array([-0.14, 0.50, -1.52], dtype=np.float64)
# Wedge-unroll posture that smoothly rolls left/right side-falls (roll ~ +-95 deg, u ~ -0.13)
# out of the planar hinge dead zone into a recoverable back-tilt (u ~ +0.65) at ENV <= 0.75.
Q_SIDE_UNROLL = np.array([-0.78, -1.18, -1.75], dtype=np.float64)
POSE_WEIGHTS = np.array([0.90, 1.20, 0.75], dtype=np.float64)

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


def _euler_to_quat(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Return MuJoCo [w, x, y, z] quaternion for Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    qr = np.array([math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad), 0.0, 0.0], dtype=np.float64)
    qp = np.array([math.cos(0.5 * pitch_rad), 0.0, math.sin(0.5 * pitch_rad), 0.0], dtype=np.float64)
    qy = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=np.float64)
    q_pr = np.zeros(4, dtype=np.float64)
    q_tot = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(q_pr, qp, qr)
    mujoco.mju_mulQuat(q_tot, qy, q_pr)
    return q_tot


def reset_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_slice: ObjectSlice,
    np_random: np.random.Generator,
) -> None:
    """Spawn real_desk_lamp in varied ST3215-HS-recoverable fallen poses.

    Covers back-falls, left/right side-falls (roll ~ +-90 deg, upright ~ -0.13),
    forward nose-dives, upside-down tumbles, and tilted/upright holds.
    """
    u = float(np_random.random())
    wide_joints = False
    if u < 0.28:
        # Back-fall (matching playground / hopping tips onto rear LiPo / neck)
        pitch_deg = float(np_random.uniform(-120.0, -70.0))
        roll_deg = float(np_random.uniform(-25.0, 25.0))
        spawn_z = 0.20
        settle_substeps = 150
    elif u < 0.64:
        # Side-fall onto either left or right rim + shade (roll ~ +-90 deg, upright ~ -0.13)
        side_sign = 1.0 if float(np_random.random()) < 0.5 else -1.0
        roll_deg = side_sign * float(np_random.uniform(75.0, 112.0))
        pitch_deg = float(np_random.uniform(-30.0, 30.0))
        spawn_z = 0.14
        settle_substeps = 180
        wide_joints = True
    elif u < 0.80:
        # Forward nose-dive onto the front rim + shade
        pitch_deg = float(np_random.uniform(75.0, 135.0))
        roll_deg = float(np_random.uniform(-25.0, 25.0))
        spawn_z = 0.16
        settle_substeps = 160
        wide_joints = True
    elif u < 0.90:
        # Upside-down tumble onto the shade
        pitch_deg = float(np_random.uniform(165.0, 180.0))
        roll_deg = float(np_random.uniform(-8.0, 8.0))
        spawn_z = 0.20
        settle_substeps = 150
    else:
        # Tilted / already upright (teaches calm hold when already standing)
        pitch_deg = float(np_random.uniform(-35.0, 35.0))
        roll_deg = float(np_random.uniform(-20.0, 20.0))
        spawn_z = 0.04
        settle_substeps = 45

    yaw_rad = float(np_random.uniform(-0.25, 0.25))
    q_root = _euler_to_quat(math.radians(roll_deg), math.radians(pitch_deg), yaw_rad)

    root_pos_slice = slice(obj_slice.root_qpos_adr, obj_slice.root_qpos_adr + 3)
    root_quat_slice = slice(obj_slice.root_qpos_adr + 3, obj_slice.root_qpos_adr + 7)
    data.qpos[root_pos_slice] = [0.0, 0.0, spawn_z]
    data.qpos[root_quat_slice] = q_root

    if len(obj_slice.joint_qpos_adrs) == 3:
        if wide_joints and float(np_random.random()) < 0.65:
            q_init = np.array(
                [
                    float(np_random.uniform(-0.80, 0.40)),
                    float(np_random.uniform(-0.70, 0.56)),
                    float(np_random.uniform(-1.60, 0.10)),
                ],
                dtype=np.float64,
            )
        else:
            blend = float(np_random.random())
            q_base = (1.0 - blend) * Q_ZERO + blend * Q_STAND
            q_jitter = np_random.uniform(-0.22, 0.22, size=3)
            q_init = np.clip(q_base + q_jitter, obj_slice.ctrl_low, obj_slice.ctrl_high)
            q_init[1] = min(float(q_init[1]), 0.56)
        data.qpos[obj_slice.joint_qpos_adrs] = q_init

    set_neutral_actuator_ctrl(model, data, obj_slice)
    mujoco.mj_forward(model, data)
    for _ in range(settle_substeps):
        mujoco.mj_step(model, data)

    # Hold the settled joint pose cleanly at t = 0 so step 0 starts at rest.
    set_neutral_actuator_ctrl(model, data, obj_slice)
    mujoco.mj_forward(model, data)


def _pose_score(q: np.ndarray, q_target: np.ndarray) -> float:
    """Strictly positive posture similarity in (0, 1]."""
    if q.size != q_target.size:
        return 0.0
    diff = q - q_target
    weighted_sq = float(np.sum(POSE_WEIGHTS * np.square(diff)))
    return math.exp(-1.2 * weighted_sq)


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward smooth self-righting to upright Q_STAND strictly inside ST3215-HS (12V) limits."""
    base_bid, base_bids, shade_bid, floor_gid = _get_body_ids(ctx.model, ctx.obj_slice.prefix)
    base_z = float(ctx.data.xpos[base_bid, 2])
    clearance = max(0.0, base_z - BASE_REST_Z)
    base_in_contact, non_base_contact = _inspect_floor_contacts(
        ctx.model, ctx.data, base_bids, floor_gid
    )

    shade_rot = ctx.data.xmat[shade_bid].reshape(3, 3)
    bulb_dir = shade_rot @ BULB_AXIS_LOCAL
    fwd_xy = ctx.root_rot[:2, 0]
    fwd_norm = float(np.linalg.norm(fwd_xy))
    if fwd_norm > 1e-6:
        local_fwd_xy = fwd_xy / fwd_norm
        bulb_fwd_cos = float(bulb_dir[0] * local_fwd_xy[0] + bulb_dir[1] * local_fwd_xy[1])
    else:
        bulb_fwd_cos = 0.0
    gaze_score = max(0.0, bulb_fwd_cos) * math.exp(-1.5 * abs(float(bulb_dir[2])))

    upright = float(ctx.upright)
    roll_sin = abs(float(ctx.root_rot[2, 1]))
    u01 = 0.5 * (upright + 1.0)
    upright_pos = max(0.0, upright)

    root_qvel_adr = ctx.obj_slice.root_qvel_adr
    lin_speed = float(np.linalg.norm(ctx.data.qvel[root_qvel_adr : root_qvel_adr + 3]))
    ang_speed = float(np.linalg.norm(ctx.data.qvel[root_qvel_adr + 3 : root_qvel_adr + 6]))
    jvel_norm = float(np.linalg.norm(ctx.joint_vel))

    q = ctx.joint_pos
    pose_err = (
        float(np.sqrt(np.mean(np.square(q - Q_STAND))))
        if q.size == Q_STAND.size
        else 0.0
    )
    stand_pose = _pose_score(q, Q_STAND)
    pose_ramp = _smoothstep(float(ctx.data.time) / STARTUP_RAMP_SEC)

    roll_off_reward = 2.5 * (1.0 - roll_sin)
    # Non-vanishing side-fall escape guide: active ONLY while stuck on either side (roll_sin > 0.60,
    # upright < 0.45), smoothly guiding the arm toward Q_SIDE_UNROLL to break the planar dead zone
    # and fading to 0 once rolled onto the back/upright hemisphere.
    side_gate = float(np.clip((roll_sin - 0.60) / 0.25, 0.0, 1.0)) * float(
        np.clip((0.45 - upright) / 0.35, 0.0, 1.0)
    )
    if side_gate > 0.0 and q.size == Q_SIDE_UNROLL.size:
        side_dist = float(np.linalg.norm(q - Q_SIDE_UNROLL))
        side_unroll_reward = side_gate * (
            2.2 * max(0.0, 1.0 - side_dist / 3.0) + 1.8 * math.exp(-0.6 * side_dist * side_dist)
        )
    else:
        side_unroll_reward = 0.0
    upright_reward = (
        4.0 * u01
        + 5.5 * (upright_pos ** 3)
        + 4.5 * math.exp(-12.0 * max(0.0, 1.0 - upright))
    )

    stand_gate = float(np.clip((upright - 0.80) / 0.16, 0.0, 1.0))
    planted = 1.0 if (base_in_contact and not non_base_contact and clearance < 0.015) else 0.0
    stillness = math.exp(-1.8 * lin_speed - 0.9 * ang_speed - 0.25 * jvel_norm)
    stand_reward = stand_gate * (
        4.0 * planted
        + 3.5 * pose_ramp * stand_pose
        + 2.5 * planted * stillness
        + 1.0 * pose_ramp * planted * gaze_score
    )
    stood_up = bool(upright >= 0.92 and base_in_contact and not non_base_contact)

    action_rate_sq = (
        float(np.mean(np.square(ctx.action - ctx.prev_action)))
        if ctx.action.size > 0
        else 0.0
    )
    torques = ctx.data.qfrc_actuator[ctx.obj_slice.joint_qvel_adrs]
    abs_torques = np.abs(torques)
    abs_jvel = np.abs(ctx.joint_vel)

    # Three-stage curriculum with critic-safe log1p tail:
    # 1) [0.00, 0.22): gentle early barrier lets PPO discover 360-deg recovery (side + forward + back).
    # 2) [0.22, 0.48): mid-strict barrier (knee=35) pulls all joints inside ST3215-HS envelope.
    # 3) [0.45, 0.72+): full strict barrier (knee=120) eliminates every remaining >0.95 tick.
    curr = float(np.clip((ctx.train_progress - 0.22) / 0.26, 0.0, 1.0))
    uncap_u = float(np.clip((ctx.train_progress - 0.45) / 0.27, 0.0, 1.0))
    strict_uncap = uncap_u * uncap_u

    if abs_torques.size > 0 and abs_jvel.size == abs_torques.size:
        env_util = abs_torques / ST3215_STALL_TORQUE + abs_jvel / ST3215_NOLOAD_RAD_S
        max_env_util = float(np.max(env_util))

        if ctx.action.size == JOINT_KP.size and q.size == JOINT_KP.size:
            q_des = CTRL_LO + 0.5 * (np.clip(ctx.action, -1.0, 1.0) + 1.0) * (CTRL_HI - CTRL_LO)
            slew_excess = np.maximum(0.0, np.abs(q_des - q) - SAFE_SLEW_RAD)
            pd_demand = np.abs(JOINT_KP * (q_des - q) - JOINT_KV * ctx.joint_vel)
            pd_excess = np.maximum(0.0, pd_demand - 1.42)
            early_pd_excess = np.maximum(0.0, pd_demand - 1.75)
        else:
            slew_excess = np.zeros_like(abs_torques)
            pd_excess = np.zeros_like(abs_torques)
            early_pd_excess = np.zeros_like(abs_torques)

        env_soft = np.maximum(0.0, env_util - 0.78)
        env_hard = np.maximum(0.0, env_util - 0.85)
        env_ceil = np.maximum(0.0, env_util - 0.88)
        sat_excess = np.maximum(0.0, abs_torques - 1.38)
        vel_excess = np.maximum(0.0, abs_jvel - 7.4)

        early_raw = float(
            4.0 * np.sum(env_hard)
            + 2.0 * np.sum(np.maximum(0.0, abs_jvel - 9.5))
            + 2.0 * np.sum(early_pd_excess)
        )
        early_cost = (
            early_raw if early_raw <= 3.0 else 3.0 + 1.5 * math.log1p((early_raw - 3.0) / 1.5)
        )

        raw_env_pen = float(
            35.0 * np.sum(env_soft)
            + 220.0 * np.sum(env_hard)
            + 900.0 * np.sum(env_ceil)
            + 240.0 * np.sum(sat_excess)
            + 50.0 * np.sum(vel_excess)
            + 30.0 * np.sum(pd_excess)
            + 55.0 * np.sum(slew_excess)
        )
        if ctx.step_count <= 8:
            startup_slew = np.maximum(0.0, np.abs(q_des - q) - 0.065) if (
                ctx.action.size == JOINT_KP.size and q.size == JOINT_KP.size
            ) else slew_excess
            raw_env_pen = 2.5 * raw_env_pen + 180.0 * float(np.sum(startup_slew))
        elif ctx.step_count <= 12:
            raw_env_pen *= 1.35

        mid_strict = (
            raw_env_pen
            if raw_env_pen <= 35.0
            else 35.0 + 10.0 * math.log1p((raw_env_pen - 35.0) / 10.0)
        )
        full_strict = (
            raw_env_pen
            if raw_env_pen <= 250.0
            else 250.0 + 60.0 * math.log1p((raw_env_pen - 250.0) / 60.0)
        )
        strict_cost = (1.0 - strict_uncap) * mid_strict + strict_uncap * full_strict
        servo_env_cost = (1.0 - curr) * early_cost + curr * strict_cost

        jw = JOINT_THERM_WEIGHTS if abs_torques.size == JOINT_THERM_WEIGHTS.size else 1.0
        tq_sq = float(np.sum(jw * np.square(torques)))
        thermal_cost = (0.10 + 0.90 * curr) * (0.18 + 0.55 * stand_gate) * tq_sq
    else:
        max_env_util = 0.0
        servo_env_cost = 0.0
        thermal_cost = 0.0

    # Markov exact-STL self-collision guard keeping q[0] in [-0.79, +0.72] (clear of battery_1 /
    # battery_holder_1) and q[1] <= 0.64 (>4 mm elbow clearance).
    if q.size >= 3:
        batt_pen = max(0.0, -0.79 - float(q[0]))
        raw_self_coll = float(
            18.0 * max(0.0, float(q[0]) - 0.72)
            + 600.0 * batt_pen
            + 2500.0 * (batt_pen * batt_pen)
            + 48.0 * max(0.0, float(q[1]) - 0.64)
            + 12.0 * max(0.0, float(q[2]) - 0.15)
        )
        capped_coll = (
            raw_self_coll
            if raw_self_coll <= 15.0
            else 15.0 + 5.0 * math.log1p((raw_self_coll - 15.0) / 5.0)
        )
        full_coll = (
            raw_self_coll
            if raw_self_coll <= 250.0
            else 250.0 + 50.0 * math.log1p((raw_self_coll - 250.0) / 50.0)
        )
        self_coll_cost = (1.0 - strict_uncap) * capped_coll + strict_uncap * full_coll
    else:
        self_coll_cost = 0.0

    jvel_sq = float(np.mean(np.square(ctx.joint_vel))) if ctx.joint_vel.size > 0 else 0.0
    action_rate_cost = (0.25 + 6.0 * stand_gate) * action_rate_sq + (
        0.20 * stand_gate * min(jvel_sq, 20.0)
    )
    reward = float(
        roll_off_reward
        + side_unroll_reward
        + upright_reward
        + stand_reward
        - action_rate_cost
        - servo_env_cost
        - thermal_cost
        - self_coll_cost
    )
    return (
        reward,
        False,
        {
            "upright": upright,
            "stood_up": float(stood_up),
            "base_z": base_z,
            "pose_err": pose_err,
            "non_base_contact": float(non_base_contact),
            "st3215_env_max": max_env_util,
        },
    )
