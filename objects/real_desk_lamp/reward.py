"""ST3215-HS (12V) servo-feasible 1 Hz Pixar hopping reward for the real Fusion 360 CAD Desk Lamp.

Mirrors ``objects/desk_lamp_st3215/reward.py`` for the 22-part 8 mm CF tube STL assembly
(``objects/real_desk_lamp/model.urdf``), accounting for:
- ``BASE_REST_Z = 0.015`` (4 mm silicone foot bottom at ``z = -0.015 m`` in ``base_link``),
- fixed-joint base sub-bodies (``silicone_base_1``, ``servo_base_mount_1``, ``st3215_hs_1``,
  ``lipo_3s_1300``) treated as valid base floor contacts, and
- bulb optical axis aligned with ``cone_shade_1``'s local ``+Z`` opening.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from itwalks.rewards import RewardContext

GAIT_PERIOD_SEC = 1.0         # Matches 1.0 Hz primary phase clock ([1.0, 2.0] Hz)
CROUCH_PHASE_END = 0.17       # Crisp coiled anticipation crouch [0.00, 0.17)
HOP_PHASE_END = 0.60          # High-arc parabolic launch + flight [0.17, 0.60)
LAND_PHASE_END = 0.72         # Cushioned follow-through touchdown [0.60, 0.72)

TARGET_HOP_CLEARANCE = 0.250  # meters: high-arc Pixar apex target
TARGET_HOP_VEL = 2.20         # m/s: brisk forward hop speed target
MIN_UPRIGHT = 0.45            # cos(~63 deg): allow dynamic pitch, prevent flipping
MAX_ROLL_SIN = 0.45           # sin(~27 deg): keep hops strictly in the XZ plane
MIN_YAW_COS = 0.30            # cos(~72 deg): stay pointed along +X
BASE_REST_Z = 0.015           # meters: base_link origin z when 4 mm silicone foot sits flat on floor

# Feetech ST3215-HS (12 V) physical envelope limits used for smooth barrier shaping.
ST3215_STALL_TORQUE = 1.96
ST3215_NOLOAD_RAD_S = 106.0 * 2.0 * math.pi / 60.0  # 11.1003 rad/s
ST3215_CONT_TORQUE = 0.30 * ST3215_STALL_TORQUE     # 0.588 N·m
# Per-joint thermal priority: tighter discipline on thermally bottlenecked lower_arm,
# freer vertical whip impulse on upper_arm (which has spare RMS headroom).
JOINT_THERM_WEIGHTS = np.array([2.35, 0.55, 0.50], dtype=np.float64)

# Local unit vector along cone_shade_1's open mouth / bulb optical axis, plus exact
# analytical cone-rim / collar circles in cone_shade_1's local frame (0.00 mm error vs STL).
BULB_AXIS_LOCAL = np.array([0.0, 0.0, 1.0], dtype=np.float64)
SHADE_RIM_CENTER = np.array([0.006, 0.006, 0.080], dtype=np.float64)
SHADE_RIM_RADIUS = 0.054
SHADE_COLLAR_CENTER = np.array([0.006, 0.006, 0.000], dtype=np.float64)
SHADE_COLLAR_RADIUS = 0.019
MIN_SHADE_RIM_CLEARANCE = 0.145  # meters: flat-desk & world cone rim floor (>= 145 mm)

# Rigid sub-bodies rigidly welded to base_link via fixed joints.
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

# Expressive Pixar lamp reference postures [lower_arm, upper_arm, shade_head] (rad)
# tuned for ultra-low static gravity torque at rest, deep spring coil at crouch, explosive launch,
# high-clearance mid-air tuck, and level forward gaze (+X).
Q_STAND = np.array([-0.12, 0.55, -1.55], dtype=np.float64)
Q_CROUCH = np.array([-0.25, 0.62, -1.55], dtype=np.float64)
Q_HOP = np.array([-0.08, -1.08, -0.45], dtype=np.float64)
Q_TUCK = np.array([0.05, 0.35, -1.50], dtype=np.float64)
Q_LAND = np.array([-0.10, 0.45, -1.48], dtype=np.float64)
POSE_WEIGHTS = np.array([0.65, 1.35, 0.75], dtype=np.float64)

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
        if other_bid in base_bids:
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


def _shade_rim_clearances(
    base_pos: np.ndarray,
    base_rot: np.ndarray,
    shade_pos: np.ndarray,
    shade_rot: np.ndarray,
) -> tuple[float, float]:
    """Return ``(rim_z_world, rim_z_base)`` for the lowest point on ``cone_shade_1``.

    ``rim_z_base`` measures height above the silicone foot plane in the base's own
    frame, so backward pitch in mid-air cannot mask a low head tuck that would hit a
    flat or forward-tilted physical desk.
    """
    n_world = shade_rot[2, :]
    xy_world = float(math.hypot(float(n_world[0]), float(n_world[1])))
    rim_world = float(shade_pos[2]) + min(
        float(np.dot(SHADE_RIM_CENTER, n_world)) - SHADE_RIM_RADIUS * xy_world,
        float(np.dot(SHADE_COLLAR_CENTER, n_world)) - SHADE_COLLAR_RADIUS * xy_world,
    )

    up_in_base = base_rot[:, 2]
    rel_z_origin = float(np.dot(shade_pos - base_pos, up_in_base)) + BASE_REST_Z
    n_base = shade_rot.T @ up_in_base
    xy_base = float(math.hypot(float(n_base[0]), float(n_base[1])))
    rim_base = rel_z_origin + min(
        float(np.dot(SHADE_RIM_CENTER, n_base)) - SHADE_RIM_RADIUS * xy_base,
        float(np.dot(SHADE_COLLAR_CENTER, n_base)) - SHADE_COLLAR_RADIUS * xy_base,
    )
    return rim_world, rim_base


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward buoyant 1 Hz Luxo Jr. hopping strictly inside ST3215-HS (12V) servo limits."""
    base_bid, base_bids, shade_bid, floor_gid = _get_body_ids(ctx.model, ctx.obj_slice.prefix)
    base_pos = ctx.data.xpos[base_bid]
    base_rot = ctx.data.xmat[base_bid].reshape(3, 3)
    base_z = float(base_pos[2])
    shade_pos = ctx.data.xpos[shade_bid]
    shade_z = float(shade_pos[2])
    shade_rot = ctx.data.xmat[shade_bid].reshape(3, 3)
    rim_z_world, rim_z_base = _shade_rim_clearances(base_pos, base_rot, shade_pos, shade_rot)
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

    torques = ctx.data.qfrc_actuator[ctx.obj_slice.joint_qvel_adrs]
    abs_torques = np.abs(torques)
    torque_sq = float(np.mean(np.square(torques))) if torques.size > 0 else 0.0

    curr = float(np.clip((ctx.train_progress - 0.14) / 0.20, 0.0, 1.0))
    strict_uncap = float(np.clip((ctx.train_progress - 0.30) / 0.14, 0.0, 1.0))

    if abs_torques.size > 0 and abs_jvel.size == abs_torques.size:
        env_util = abs_torques / ST3215_STALL_TORQUE + abs_jvel / ST3215_NOLOAD_RAD_S
        max_env_util = float(np.max(env_util))
        # Tighter envelope & speed safety buffer during noisy floor-impact touchdown (phase >= 0.48)
        # while allowing crisp 0.945 launch utilization during repeatable push-off, plus a
        # universal ceiling above 0.955 so transient spikes never cross 1.00 on any seed.
        env_soft_thr = 0.895 if phase < 0.48 else 0.82
        env_hard_thr = 0.945 if phase < 0.48 else 0.87
        if CROUCH_PHASE_END <= phase < 0.48:
            speed_thr = 9.9
        elif phase < CROUCH_PHASE_END:
            speed_thr = 5.0
        elif phase < LAND_PHASE_END:
            speed_thr = 3.2
        else:
            speed_thr = 2.6
        env_soft = np.maximum(0.0, env_util - env_soft_thr)
        env_hard = np.maximum(0.0, env_util - env_hard_thr)
        env_ceil = np.maximum(0.0, env_util - 0.955)
        speed_excess = np.maximum(0.0, abs_jvel - speed_thr)

        early_cost = min(2.2, float(8.0 * np.sum(env_hard) + 2.0 * np.sum(speed_excess)))
        raw_strict = float(
            26.0 * np.sum(np.square(np.minimum(env_soft, 0.4)))
            + 230.0 * np.sum(env_hard)
            + 250.0 * np.sum(env_ceil)
            + 1200.0 * np.sum(np.square(np.minimum(env_ceil, 0.4)))
            + 24.0 * np.sum(speed_excess)
        )
        mid_strict = (
            raw_strict
            if raw_strict <= 28.0
            else 28.0 + 8.0 * math.log1p((raw_strict - 28.0) / 8.0)
        )
        strict_cost = (1.0 - strict_uncap) * mid_strict + strict_uncap * raw_strict
        servo_env_cost = (1.0 - curr) * early_cost + curr * strict_cost

        jw = JOINT_THERM_WEIGHTS if abs_torques.size == JOINT_THERM_WEIGHTS.size else 1.0
        # Phase-aware, joint-weighted thermal shaping: favor high-power moderate-torque launch
        # impulse while keeping flight, touchdown, crouch, and settle ultra low-torque (RMS <= 0.588).
        if 0.10 <= phase <= 0.34:
            thermal_excess = np.maximum(0.0, abs_torques - 0.65)
            strict_therm = 1.55 * float(
                np.sum(jw * np.square(np.minimum(thermal_excess, 1.8)))
            ) + 0.18 * float(np.sum(jw * np.square(torques)))
        elif 0.34 < phase < 0.48:
            thermal_excess = np.maximum(0.0, abs_torques - 0.30)
            strict_therm = 2.80 * float(
                np.sum(jw * np.square(np.minimum(thermal_excess, 1.8)))
            ) + 0.35 * float(np.sum(jw * np.square(torques)))
        else:
            thermal_excess = np.maximum(0.0, abs_torques - 0.22)
            strict_therm = 5.00 * float(
                np.sum(jw * np.square(np.minimum(thermal_excess, 1.8)))
            ) + 0.68 * float(np.sum(jw * np.square(torques)))

        early_therm = min(0.8, 0.35 * float(np.sum(np.square(np.minimum(thermal_excess, 1.5)))))
        sat_guard = 6.0 * float(np.sum(np.square(np.maximum(0.0, abs_torques - 1.70))))
        thermal_cost = (1.0 - curr) * early_therm + curr * (strict_therm + sat_guard)
    else:
        max_env_util = 0.0
        servo_env_cost = 0.0
        thermal_cost = 0.0

    q = ctx.joint_pos

    if phase < CROUCH_PHASE_END:
        u = min(1.0, phase / (CROUCH_PHASE_END * 0.85))
        q_target = (1.0 - u) * Q_STAND + u * Q_CROUCH
        crouch_pose_bonus = _pose_reward(q, q_target, scale=1.40)
        if base_in_contact and clearance < 0.012:
            grounded_term = 0.90
        else:
            grounded_term = -3.40 * min(1.0, max(0.30, clearance / 0.025))
        flat_bonus = 0.75 * max(0.0, upright)
        slide_cost = (
            0.70 * abs(base_vx)
            + (0.65 if phase < 0.13 else 0.30) * max(0.0, base_vz)
            + 4.50 * action_rate_sq
            + 0.10 * min(joint_vel_sq, 20.0)
        )
        phase_reward = crouch_pose_bonus + grounded_term + flat_bonus - slide_cost

    elif phase < HOP_PHASE_END:
        u = (phase - CROUCH_PHASE_END) / (HOP_PHASE_END - CROUCH_PHASE_END)
        target_clear = TARGET_HOP_CLEARANCE * 4.0 * u * (1.0 - u)

        takeoff_bonus = 12.50 * min(max(0.0, base_vz), 2.50) if u < 0.34 else 0.0
        arc_track = 2.00 * max(0.0, 1.0 - abs(clearance - target_clear) / 0.180)
        lift_grad = (
            35.00 * min(clearance, TARGET_HOP_CLEARANCE) / TARGET_HOP_CLEARANCE
            + 38.00 * min(max(0.0, clearance - 0.120), 0.130) / 0.130
        )

        in_core_flight = 0.10 <= u <= 0.90
        air_bonus = (
            3.80
            if (in_core_flight and base_in_air and clearance > 0.020 and base_vx > 0.15)
            else 0.0
        )

        capped_vx = min(base_vx, TARGET_HOP_VEL)
        overspeed = max(0.0, base_vx - TARGET_HOP_VEL)
        air_gate = 1.0 if base_in_air else min(1.0, clearance / 0.022)
        ground_vel_floor = 0.28 - 0.16 * curr
        if capped_vx >= 0.0:
            vel_reward = (
                13.0 * capped_vx * (ground_vel_floor + (1.0 - ground_vel_floor) * air_gate)
                - 1.5 * overspeed
            )
        else:
            vel_reward = 2.0 * capped_vx

        # Reward explosive vertical stretch during launch ascent, crisp mid-air tuck around apex
        # to lift the heavy base higher, and gentle pre-land posture hint in late descent.
        if 0.02 <= u <= 0.26:
            stretch_bonus = _pose_reward(q, Q_HOP, scale=1.50)
        elif 0.32 <= u <= 0.72:
            q_mid = (1.0 - curr) * Q_HOP + curr * Q_TUCK
            stretch_bonus = _pose_reward(q, q_mid, scale=1.60)
        elif u > 0.72:
            stretch_bonus = _pose_reward(q, Q_LAND, scale=0.65)
        else:
            stretch_bonus = 0.0
        excess_pitch_cost = (1.20 + curr * 1.60) * max(0.0, pitch_sin - 0.34)
        phase_reward = (
            takeoff_bonus
            + arc_track
            + lift_grad
            + air_bonus
            + stretch_bonus
            + vel_reward
            - excess_pitch_cost
        )

    elif phase < LAND_PHASE_END:
        if base_in_contact and clearance < 0.012:
            land_ground = 1.25
        else:
            land_ground = -2.20 * min(1.0, max(0.25, clearance / 0.025))
        flat_bonus = 1.15 * max(0.0, upright)
        cushion_pose_bonus = _pose_reward(q, Q_LAND, scale=0.65)
        absorb_cost = (
            0.70 * abs(base_vx)
            + 2.40 * max(0.0, base_vz)
            + 0.50 * abs(pitch_rate)
            + 0.40 * abs(roll_rate)
            + 0.40 * abs(yaw_rate)
            + 8.00 * action_rate_sq
            + 0.25 * min(joint_vel_sq, 20.0)
        )
        phase_reward = land_ground + flat_bonus + cushion_pose_bonus - absorb_cost

    else:
        if base_in_contact and clearance < 0.010:
            grounded_bonus = 1.00
        else:
            grounded_bonus = -2.00 * min(1.0, max(0.25, clearance / 0.025))
        flat_bonus = 1.25 * max(0.0, upright)
        stand_pose_bonus = _pose_reward(q, Q_STAND, scale=1.40)
        gaze_forward_bonus = 3.20 * max(0.0, bulb_fwd_cos) - 1.60 * abs(float(bulb_dir[2]))
        stillness_cost = (
            0.75 * abs(base_vx)
            + 0.30 * abs(fwd_vel)
            + 1.80 * max(0.0, base_vz)
            + 0.55 * abs(pitch_rate)
            + 0.45 * abs(roll_rate)
            + 0.45 * abs(yaw_rate)
            + 0.35 * min(joint_vel_sq, 20.0)
            + 10.50 * action_rate_sq
        )
        phase_reward = (
            grounded_bonus + flat_bonus + stand_pose_bonus + gaze_forward_bonus - stillness_cost
        )

    fall_pen = -18.0 - 82.0 * curr
    alive_reward = fall_pen if fallen else (1.50 + 0.90 * curr)
    upright_floor = 0.86 if phase < HOP_PHASE_END else 0.905
    upright_reward = 0.45 * max(0.0, upright) - curr * min(
        3.5, 16.0 * max(0.0, upright_floor - upright)
    )
    heading_reward = 0.90 * max(0.0, yaw_cos)
    # Continuous all-phase forward camera stabilization so an onboard camera always sees ahead (+X).
    camera_horizon_reward = (
        2.60 * max(0.0, bulb_fwd_cos) - 1.50 * abs(float(bulb_dir[2]))
        if phase < LAND_PHASE_END
        else 0.0
    )
    roll_cost = 1.50 * roll_sin + 0.22 * abs(roll_rate)
    yaw_cost = 0.65 * abs(yaw_rate)
    lateral_cost = 0.35 * abs(float(ctx.pos[1])) + 0.35 * abs(float(ctx.lateral_vel))

    ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
    action_rate_cost = ctx.spec.action_rate_cost_weight * action_rate_sq
    joint_vel_cost = 0.022 * min(joint_vel_sq, 40.0)
    torque_cost = 0.14 * torque_sq
    # Soft safety guard keeping joints well inside the verified 0-STL-collision envelope
    # and keeping the lowest yellow cone rim >= 145 mm (hard barrier < 135 mm) above both world
    # floor and base plane so the physical shade never strikes the desk even if the real lamp
    # lands early/flat or pitches forward under servo lag.
    self_coll_guard = (
        4.0 * max(0.0, float(q[0]) - 0.72) + 4.0 * max(0.0, float(q[2]) - 0.15)
        if q.size >= 3
        else 0.0
    )
    rim_min = min(rim_z_world, rim_z_base)
    rim_low = max(0.0, MIN_SHADE_RIM_CLEARANCE - rim_min)
    rim_hard = max(0.0, 0.135 - rim_min)
    land_lean_guard = (
        18.0 * max(0.0, float(q[0]) - 0.18)
        if (q.size >= 1 and 0.38 <= phase <= 0.72)
        else 0.0
    )
    shade_clear_guard = (
        85.0 * rim_low + 2400.0 * (rim_low * rim_low) + 380.0 * rim_hard + land_lean_guard
    )

    reward = float(
        phase_reward
        + alive_reward
        + upright_reward
        + heading_reward
        + camera_horizon_reward
        - roll_cost
        - yaw_cost
        - lateral_cost
        - ctrl_cost
        - action_rate_cost
        - joint_vel_cost
        - torque_cost
        - servo_env_cost
        - thermal_cost
        - self_coll_guard
        - shade_clear_guard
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
            "rim_z_world": rim_z_world,
            "rim_z_base": rim_z_base,
            "bulb_fwd_cos": bulb_fwd_cos,
            "base_in_air": float(base_in_air),
            "non_base_contact": float(non_base_contact),
            "st3215_env_max": max_env_util,
        },
    )
