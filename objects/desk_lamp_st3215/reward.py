"""ST3215-HS (12V) servo-feasible 1 Hz Pixar Luxo Jr. hopping reward for Desk Lamp.

Directly mirrors the proven 4-phase 1 Hz squash-and-stretch reward of
``objects/desk_lamp/reward.py`` (grounded anticipation crouch -> buoyant
single-arc airborne flight -> flat cushioned landing -> alert forward-scan
settle) on the real-build 0.735 kg bolted carbon/PLA lamp (450 g / 61.2%
rear-CoM electronics base, 110 g lower arm, 105 g upper arm, 70 g shade)
while enforcing the Feetech ST3215-HS (12 V) linear torque-speed envelope
(1.96 N·m stall, 106 RPM / 11.10 rad/s no-load, 0.588 N·m continuous RMS).

Uses a smooth survival-safe curriculum driven by ``ctx.train_progress``
(``0.0 -> 1.0`` during fresh training; always ``1.0`` in deterministic eval,
benchmarks, and ``--resume``) so ``uv run itwalks train desk_lamp_st3215``
converges cleanly from scratch in a single run.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from itwalks.rewards import RewardContext

GAIT_PERIOD_SEC = 1.0         # Matches 1.0 Hz primary phase clock ([1.0, 2.0] Hz)
CROUCH_PHASE_END = 0.21       # Grounded anticipation crouch [0.00, 0.21)
HOP_PHASE_END = 0.60          # Extended single buoyant parabolic launch + flight [0.21, 0.60)
LAND_PHASE_END = 0.72         # Cushioned follow-through touchdown [0.60, 0.72)

TARGET_HOP_CLEARANCE = 0.240  # meters: high Pixar apex target
TARGET_HOP_VEL = 2.00         # m/s: brisk forward hop speed target
MIN_UPRIGHT = 0.45            # cos(~63 deg): allow dynamic pitch, prevent flipping
MAX_ROLL_SIN = 0.45           # sin(~27 deg): keep hops strictly in the XZ plane
MIN_YAW_COS = 0.30            # cos(~72 deg): stay pointed along +X
BASE_REST_Z = 0.011           # meters: base_link center z when flat on floor (h = 0.022 m)

# Feetech ST3215-HS (12 V) physical envelope limits used for smooth barrier shaping.
ST3215_STALL_TORQUE = 1.96
ST3215_NOLOAD_RAD_S = 106.0 * 2.0 * math.pi / 60.0  # 11.1003 rad/s
ST3215_CONT_TORQUE = 0.30 * ST3215_STALL_TORQUE     # 0.588 N·m

# Local unit vector along the bulb/camera optical axis (cylinder -Z tilted by -0.45 rad).
BULB_AXIS_LOCAL = np.array([np.sin(0.45), 0.0, -np.cos(0.45)], dtype=np.float64)

# Expressive Pixar lamp reference postures [lower_arm, upper_arm, shade_head] (rad),
# matching objects/desk_lamp/reward.py:
Q_STAND = np.array([-0.04, -0.14, -0.98], dtype=np.float64)
Q_CROUCH = np.array([-0.12, 0.34, -0.34], dtype=np.float64)
Q_HOP = np.array([-0.08, -1.08, -0.55], dtype=np.float64)
Q_TUCK = np.array([0.28, 0.58, -1.25], dtype=np.float64)
Q_LAND = np.array([0.06, 0.20, -0.78], dtype=np.float64)
POSE_WEIGHTS = np.array([0.65, 1.35, 0.75], dtype=np.float64)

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


def _inspect_floor_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_bid: int,
    floor_gid: int,
) -> tuple[bool, bool]:
    """Return ``(base_in_contact, non_base_contact)`` with the arena floor."""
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
        if other_bid == base_bid:
            base_contact = True
        else:
            non_base_contact = True
    return base_contact, non_base_contact


def _pose_reward(q: np.ndarray, q_target: np.ndarray, scale: float) -> float:
    """Broad, non-vanishing posture reward with restoring gradient across the full joint range."""
    if q.size != q_target.size:
        return 0.0
    diff = q - q_target
    weighted_sq = float(np.sum(POSE_WEIGHTS * np.square(diff)))
    weighted_dist = float(np.sqrt(weighted_sq + 1e-8))
    return scale * (max(0.0, 1.0 - weighted_dist / 2.2) - 0.30 * weighted_sq)


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward buoyant 1 Hz Luxo Jr. hopping strictly inside ST3215-HS (12V) servo limits."""
    base_bid, shade_bid, floor_gid = _get_body_ids(ctx.model, ctx.obj_slice.prefix)
    base_z = float(ctx.data.xpos[base_bid, 2])
    shade_z = float(ctx.data.xpos[shade_bid, 2])
    shade_rot = ctx.data.xmat[shade_bid].reshape(3, 3)
    bulb_dir = shade_rot @ BULB_AXIS_LOCAL
    bulb_fwd_cos = float(bulb_dir[0])
    clearance = max(0.0, base_z - BASE_REST_Z)
    base_in_contact, non_base_contact = _inspect_floor_contacts(
        ctx.model, ctx.data, base_bid, floor_gid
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

    phase = (float(ctx.data.time) % GAIT_PERIOD_SEC) / GAIT_PERIOD_SEC

    fwd_vel = float(ctx.forward_vel)
    root_qvel_adr = ctx.obj_slice.root_qvel_adr
    base_vx = float(ctx.data.qvel[root_qvel_adr + 0])
    base_vz = float(ctx.data.qvel[root_qvel_adr + 2])
    roll_rate = float(ctx.data.qvel[root_qvel_adr + 3])
    pitch_rate = float(ctx.data.qvel[root_qvel_adr + 4])
    yaw_rate = float(ctx.data.qvel[root_qvel_adr + 5])

    action_rate_sq = (
        float(np.mean(np.square(ctx.action - ctx.prev_action)))
        if ctx.action.size > 0
        else 0.0
    )
    abs_jvel = np.abs(ctx.joint_vel)
    joint_vel_sq = float(np.mean(np.square(ctx.joint_vel))) if ctx.joint_vel.size > 0 else 0.0

    # Generalized joint actuator torques on the 3 pitch hinges.
    torques = ctx.data.qfrc_actuator[ctx.obj_slice.joint_qvel_adrs]
    abs_torques = np.abs(torques)
    torque_sq = float(np.mean(np.square(torques))) if torques.size > 0 else 0.0

    # Two-phase survival-safe ST3215-HS curriculum on ctx.train_progress:
    # - progress <= 0.14: gentle bounded barrier (discovers buoyant Pixar hopping cleanly).
    # - progress 0.14 -> 0.34: smooth bounded ramp into envelope-compliant regime (zero early-death shock).
    # - progress 0.30 -> 0.44: releases cap into uncapped ST3215-HS wall for final 56% polish at healthy LR.
    # Always 1.0 in deterministic eval, bench, and --resume.
    curr = float(np.clip((ctx.train_progress - 0.14) / 0.20, 0.0, 1.0))
    strict_uncap = float(np.clip((ctx.train_progress - 0.30) / 0.14, 0.0, 1.0))

    if abs_torques.size > 0 and abs_jvel.size == abs_torques.size:
        env_util = abs_torques / ST3215_STALL_TORQUE + abs_jvel / ST3215_NOLOAD_RAD_S
        max_env_util = float(np.max(env_util))
        # Phase-aware envelope barrier: full safe launch margin (<0.48), gentler touchdown (>=0.48)
        # for smooth zero-shot transfer to the lighter CAD arm.
        in_touchdown = phase >= 0.48
        env_soft = np.maximum(0.0, env_util - (0.81 if in_touchdown else 0.87))
        env_hard = np.maximum(0.0, env_util - (0.86 if in_touchdown else 0.915))
        speed_excess = np.maximum(0.0, abs_jvel - (7.2 if in_touchdown else 9.6))

        early_cost = min(2.2, float(8.0 * np.sum(env_hard) + 2.0 * np.sum(speed_excess)))
        raw_strict = float(
            14.0 * np.sum(np.square(np.minimum(env_soft, 0.4)))
            + 120.0 * np.sum(env_hard)
            + 16.0 * np.sum(speed_excess)
        )
        mid_strict = (
            raw_strict
            if raw_strict <= 28.0
            else 28.0 + 8.0 * math.log1p((raw_strict - 28.0) / 8.0)
        )
        strict_cost = (1.0 - strict_uncap) * mid_strict + strict_uncap * raw_strict
        servo_env_cost = (1.0 - curr) * early_cost + curr * strict_cost

        # Phase-aware thermal cooling: lighter during launch impulse, stricter during rest of cycle
        # so every joint stays safely <= 0.588 N·m continuous RMS.
        in_launch = 0.14 <= phase <= 0.34
        therm_w = 1.65 if in_launch else 2.85
        thermal_excess = np.maximum(0.0, abs_torques - 0.49)
        early_therm = min(0.8, 0.35 * float(np.sum(np.square(np.minimum(thermal_excess, 1.5)))))
        strict_therm = therm_w * float(np.sum(np.square(np.minimum(thermal_excess, 1.8))))
        thermal_cost = (1.0 - curr) * early_therm + curr * strict_therm
    else:
        max_env_util = 0.0
        servo_env_cost = 0.0
        thermal_cost = 0.0

    q = ctx.joint_pos

    if phase < CROUCH_PHASE_END:
        # Phase 1: Grounded anticipation crouch ("squash & aim") — matches desk_lamp.
        u = min(1.0, phase / (CROUCH_PHASE_END * 0.85))
        q_target = (1.0 - u) * Q_STAND + u * Q_CROUCH
        crouch_pose_bonus = _pose_reward(q, q_target, scale=1.15)
        if base_in_contact and clearance < 0.012:
            grounded_term = 0.80
        else:
            grounded_term = -2.20 * min(1.0, max(0.25, clearance / 0.025))
        flat_bonus = 0.70 * max(0.0, upright)
        slide_cost = 0.65 * abs(base_vx) + 0.50 * max(0.0, base_vz)
        phase_reward = crouch_pose_bonus + grounded_term + flat_bonus - slide_cost

    elif phase < HOP_PHASE_END:
        # Phase 2: Single cohesive launch & tall true-airborne parabolic flight.
        u = (phase - CROUCH_PHASE_END) / (HOP_PHASE_END - CROUCH_PHASE_END)
        target_clear = TARGET_HOP_CLEARANCE * 4.0 * u * (1.0 - u)

        takeoff_bonus = 9.50 * min(max(0.0, base_vz), 2.35) if u < 0.38 else 0.0
        arc_track = 4.20 * max(0.0, 1.0 - abs(clearance - target_clear) / 0.185)
        lift_gate = 1.0 if base_in_air else 0.25
        lift_grad = (
            36.0 * (min(clearance, TARGET_HOP_CLEARANCE) / TARGET_HOP_CLEARANCE)
            + 95.0 * max(0.0, min(clearance, TARGET_HOP_CLEARANCE) - 0.100)
        ) * lift_gate

        in_core_flight = 0.12 <= u <= 0.88
        air_bonus = (
            3.80
            if (in_core_flight and base_in_air and clearance > 0.030 and base_vx > 0.20)
            else 0.0
        )

        capped_vx = min(base_vx, TARGET_HOP_VEL)
        overspeed = max(0.0, base_vx - TARGET_HOP_VEL)
        # Gate big speed reward strictly on true airborne flight (prevents rim-vault cheating).
        air_gate = 1.0 if base_in_air else 0.0
        if capped_vx >= 0.0:
            vel_reward = 13.0 * capped_vx * (0.18 + 0.82 * air_gate) - 1.5 * overspeed
        else:
            vel_reward = 2.0 * capped_vx

        # Launch skyward stretch during ascent, then mid-air apex tuck to lift base_link
        # relative to CoM and prepare a forward-poised, low-torque flat touchdown.
        if 0.04 <= u <= 0.30:
            stretch_bonus = _pose_reward(q, Q_HOP, scale=1.60)
        elif 0.34 <= u <= 0.74:
            stretch_bonus = _pose_reward(q, Q_TUCK, scale=2.00)
        else:
            stretch_bonus = 0.0
        excess_pitch_cost = (2.20 + curr * 3.20) * max(0.0, pitch_sin - 0.21)
        rim_touch_cost = (
            6.0 * max(0.0, 0.97 - upright) if (u > 0.65 and base_in_contact) else 0.0
        )
        # Prevent snapping lower_arm backward at touchdown (stops heel-tipping on lighter CAD arm).
        jvel0 = float(ctx.joint_vel[0]) if ctx.joint_vel.size > 0 else 0.0
        heel_snap_cost = (
            (6.0 * max(0.0, 0.04 - float(q[0])) + 1.2 * max(0.0, -2.5 - jvel0))
            if (u > 0.52 and q.size > 0)
            else 0.0
        )
        phase_reward = (
            takeoff_bonus
            + arc_track
            + lift_grad
            + air_bonus
            + stretch_bonus
            + vel_reward
            - excess_pitch_cost
            - rim_touch_cost
            - heel_snap_cost
        )

    elif phase < LAND_PHASE_END:
        # Phase 3: Cushioned follow-through landing.
        if base_in_contact and clearance < 0.012:
            land_ground = 1.40
        else:
            land_ground = -2.20 * min(1.0, max(0.25, clearance / 0.025))
        flat_bonus = 1.25 * max(0.0, upright)
        cushion_pose_bonus = _pose_reward(q, Q_LAND, scale=0.85)
        jvel0 = float(ctx.joint_vel[0]) if ctx.joint_vel.size > 0 else 0.0
        heel_snap_cost = (
            (6.0 * max(0.0, 0.04 - float(q[0])) + 1.2 * max(0.0, -2.5 - jvel0))
            if q.size > 0
            else 0.0
        )
        absorb_cost = (
            0.70 * abs(base_vx)
            + 0.65 * max(0.0, base_vz)
            + 0.35 * abs(pitch_rate)
            + 0.40 * abs(roll_rate)
            + 0.40 * abs(yaw_rate)
        )
        phase_reward = (
            land_ground + flat_bonus + cushion_pose_bonus - absorb_cost - heel_snap_cost
        )

    else:
        # Phase 4: Alert upright Luxo Jr. settle [0.68, 1.00) — calm & scan forward (+X).
        if base_in_contact and clearance < 0.010:
            grounded_bonus = 1.00
        else:
            grounded_bonus = -2.00 * min(1.0, max(0.25, clearance / 0.025))
        flat_bonus = 1.25 * max(0.0, upright)
        stand_pose_bonus = _pose_reward(q, Q_STAND, scale=1.40)
        gaze_forward_bonus = 1.95 * max(0.0, bulb_fwd_cos) - 0.45 * abs(float(bulb_dir[2]))
        stillness_cost = (
            0.75 * abs(base_vx)
            + 0.30 * abs(fwd_vel)
            + 0.45 * abs(pitch_rate)
            + 0.45 * abs(roll_rate)
            + 0.45 * abs(yaw_rate)
            + 0.12 * min(joint_vel_sq, 20.0)
            + 0.90 * action_rate_sq
        )
        phase_reward = (
            grounded_bonus + flat_bonus + stand_pose_bonus + gaze_forward_bonus - stillness_cost
        )

    fall_pen = -18.0 - 82.0 * curr
    alive_reward = fall_pen if fallen else (1.50 + 0.90 * curr)
    upright_reward = 0.45 * max(0.0, upright) - curr * min(18.0, 26.0 * max(0.0, 0.905 - upright))
    heading_reward = 0.25 * max(0.0, yaw_cos)
    shade_low_cost = 4.0 * max(0.0, 0.148 - shade_z)
    roll_cost = 1.40 * roll_sin + 0.20 * abs(roll_rate)
    yaw_cost = 0.25 * abs(yaw_rate)
    lateral_cost = 0.20 * abs(float(ctx.pos[1])) + 0.25 * abs(float(ctx.lateral_vel))

    ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
    action_rate_cost = ctx.spec.action_rate_cost_weight * action_rate_sq
    joint_vel_cost = 0.022 * min(joint_vel_sq, 40.0)
    torque_cost = 0.10 * torque_sq

    reward = float(
        phase_reward
        + alive_reward
        + upright_reward
        + heading_reward
        - shade_low_cost
        - roll_cost
        - yaw_cost
        - lateral_cost
        - ctrl_cost
        - action_rate_cost
        - joint_vel_cost
        - torque_cost
        - servo_env_cost
        - thermal_cost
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
        },
    )
