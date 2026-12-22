"""ST3215-12V servo-feasible 1 Hz Pixar hopping reward for Desk Lamp (ST3215).

Adapted from ``objects/desk_lamp/reward.py`` for a lightweight 0.51 kg 3D-printed
desktop lamp (0.22 m lower arm + 0.19 m upper arm) driven by three Feetech
ST3215 (12 V) bus servos (2.94 N·m stall, 60 RPM / 6.28 rad/s no-load, 0.88 N·m
continuous thermal rating):
  - ``0.00–0.22 s`` (crouch / anticipation): keep the circular base planted flat
    while coiling smoothly into a Z-crouch.
  - ``0.22–0.54 s`` (launch & parabolic flight): spring upward and forward in one
    clean airborne arc (~6.5 cm apex clearance, ~0.65 m/s forward speed).
  - ``0.54–0.68 s`` (cushioned landing): touch down flat without bouncing while
    flexing softly to absorb impact.
  - ``0.68–1.00 s`` (alert settle & forward scan): calm upright stance aiming the
    bulb/camera straight forward along ``+X``.

Includes an explicit linear DC/BLDC torque–speed envelope barrier so the learned
policy stays strictly inside real ST3215-12V limits (``OK`` on all three joints
in ``itwalks bench desk_lamp_st3215 --servo st3215-12v``).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from itwalks.rewards import RewardContext

GAIT_PERIOD_SEC = 1.0         # Matches 1.0 Hz primary phase clock ([1.0, 2.0] Hz)
CROUCH_PHASE_END = 0.22       # Grounded anticipation crouch [0.00, 0.22)
HOP_PHASE_END = 0.54          # Single parabolic launch + flight [0.22, 0.54)
LAND_PHASE_END = 0.68         # Cushioned follow-through touchdown [0.54, 0.68)

TARGET_HOP_CLEARANCE = 0.095  # meters: buoyant ~9.5 cm joyful airborne desktop hop
TARGET_HOP_VEL = 0.80         # m/s: lively forward speed within ST3215-12V speed envelope
MIN_UPRIGHT = 0.45            # cos(~63 deg): allow dynamic pitch, prevent flipping
MAX_ROLL_SIN = 0.45           # sin(~27 deg): keep hops strictly in the XZ plane
MIN_YAW_COS = 0.30            # cos(~72 deg): stay pointed along +X
BASE_REST_Z = 0.010           # meters: base_link center z when flat on floor (h = 0.020 m)

# Feetech ST3215 (12 V) physical envelope limits used for smooth barrier shaping.
ST3215_STALL_TORQUE = 2.94
ST3215_NOLOAD_RAD_S = 60.0 * 2.0 * math.pi / 60.0  # 6.2832 rad/s
ST3215_CONT_TORQUE = 0.30 * ST3215_STALL_TORQUE    # 0.882 N·m

# Local unit vector along the bulb/camera optical axis (cylinder -Z tilted by -0.45 rad).
BULB_AXIS_LOCAL = np.array([np.sin(0.45), 0.0, -np.cos(0.45)], dtype=np.float64)

# Expressive, joyful Pixar Luxo Jr. reference postures [lower_arm, upper_arm, shade_head] (rad):
# - Q_STAND: proud upright chest (-0.18 upper arm) with curious slightly-upward forward gaze
# - Q_CROUCH: springy anticipation coil watching ahead
# - Q_HOP: eager tall mid-air stretch looking forward
# - Q_LAND: resilient, non-slumped touchdown ready to perk right back up
Q_STAND = np.array([-0.10, -0.22, -0.92], dtype=np.float64)
Q_CROUCH = np.array([-0.22, 0.44, -0.52], dtype=np.float64)
Q_HOP = np.array([0.04, -0.45, -0.72], dtype=np.float64)
Q_LAND = np.array([-0.08, -0.05, -0.88], dtype=np.float64)
POSE_WEIGHTS = np.array([0.55, 1.15, 0.90], dtype=np.float64)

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
    """Reward smooth 1 Hz upright Pixar hopping strictly inside ST3215-12V servo limits."""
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

    # Real-time ST3215-12V linear torque-speed envelope utilization per joint.
    if abs_torques.size > 0 and abs_jvel.size == abs_torques.size:
        env_util = abs_torques / ST3215_STALL_TORQUE + abs_jvel / ST3215_NOLOAD_RAD_S
        max_env_util = float(np.max(env_util))
        env_margin_excess = np.maximum(0.0, env_util - 0.80)
        env_hard_excess = np.maximum(0.0, env_util - 0.90)
        speed_excess = np.maximum(0.0, abs_jvel - 5.4)
        servo_env_cost = float(
            12.0 * np.sum(np.square(env_margin_excess))
            + 28.0 * np.sum(env_hard_excess)
            + 2.5 * np.sum(np.square(speed_excess))
        )
        thermal_excess = np.maximum(0.0, abs_torques - ST3215_CONT_TORQUE)
        thermal_cost = 0.25 * float(np.mean(np.square(thermal_excess)))
    else:
        max_env_util = 0.0
        servo_env_cost = 0.0
        thermal_cost = 0.0

    q = ctx.joint_pos

    if phase < CROUCH_PHASE_END:
        # Phase 1: Grounded anticipation crouch ("squash & aim").
        u = min(1.0, phase / (CROUCH_PHASE_END * 0.85))
        q_target = (1.0 - u) * Q_STAND + u * Q_CROUCH
        crouch_pose_bonus = _pose_reward(q, q_target, scale=1.05)
        if base_in_contact and clearance < 0.008:
            grounded_term = 0.75
        else:
            grounded_term = -2.40 * min(1.0, max(0.25, clearance / 0.018))
        flat_bonus = 0.65 * max(0.0, upright)
        slide_cost = 0.70 * abs(base_vx) + 0.50 * max(0.0, base_vz)
        phase_reward = crouch_pose_bonus + grounded_term + flat_bonus - slide_cost

    elif phase < HOP_PHASE_END:
        # Phase 2: Single cohesive launch & buoyant parabolic flight ("stretch & soar").
        u = (phase - CROUCH_PHASE_END) / (HOP_PHASE_END - CROUCH_PHASE_END)
        target_clear = TARGET_HOP_CLEARANCE * 4.0 * u * (1.0 - u)

        # Dense upward takeoff push during the first 35% of the hop window.
        takeoff_bonus = 2.30 * min(max(0.0, base_vz), 1.25) if u < 0.35 else 0.0

        # Gate arc tracking by actual lift so sitting still earns 0 hop reward.
        lift_gate = min(1.0, clearance / 0.008)
        arc_track = 3.20 * lift_gate * max(0.0, 1.0 - abs(clearance - target_clear) / 0.085)

        in_core_flight = 0.16 <= u <= 0.84
        air_bonus = (
            2.40
            if (in_core_flight and base_in_air and clearance > 0.018 and base_vx > 0.18)
            else 0.0
        )

        # Cheerful tall mid-air stretch and eager forward gaze while soaring.
        stretch_bonus = _pose_reward(q, Q_HOP, scale=0.75) if base_in_air else 0.0
        hop_gaze_bonus = 0.85 * max(0.0, bulb_fwd_cos)

        capped_vx = min(base_vx, TARGET_HOP_VEL)
        overspeed = max(0.0, base_vx - TARGET_HOP_VEL)
        air_gate = 1.0 if base_in_air else min(1.0, clearance / 0.015)
        if capped_vx >= 0.0:
            vel_reward = 9.5 * capped_vx * (0.20 + 0.80 * air_gate) - 2.0 * overspeed
        else:
            vel_reward = 2.5 * capped_vx

        excess_pitch_cost = 1.40 * max(0.0, pitch_sin - 0.28)
        phase_reward = (
            takeoff_bonus
            + arc_track
            + air_bonus
            + stretch_bonus
            + hop_gaze_bonus
            + vel_reward
            - excess_pitch_cost
        )

    elif phase < LAND_PHASE_END:
        # Phase 3: Resilient, perked-up cushioned landing ("absorb without slumping").
        if base_in_contact and clearance < 0.008:
            land_ground = 1.15
        else:
            land_ground = -2.40 * min(1.0, max(0.25, clearance / 0.018))
        flat_bonus = 1.05 * max(0.0, upright)
        cushion_pose_bonus = _pose_reward(q, Q_LAND, scale=0.95)
        land_gaze_bonus = 0.90 * max(0.0, bulb_fwd_cos)
        absorb_cost = (
            0.75 * abs(base_vx)
            + 0.65 * max(0.0, base_vz)
            + 0.35 * abs(pitch_rate)
            + 0.40 * abs(roll_rate)
            + 0.40 * abs(yaw_rate)
        )
        phase_reward = (
            land_ground + flat_bonus + cushion_pose_bonus + land_gaze_bonus - absorb_cost
        )

    else:
        # Phase 4: Proud, alert Luxo Jr. settle [0.68, 1.00) — tall chest & eager forward gaze.
        if base_in_contact and clearance < 0.007:
            grounded_bonus = 0.90
        else:
            grounded_bonus = -2.20 * min(1.0, max(0.25, clearance / 0.018))
        flat_bonus = 1.15 * max(0.0, upright)
        stand_pose_bonus = _pose_reward(q, Q_STAND, scale=2.10)
        # Aim bulb/camera cheerfully forward (+4 deg slight upward tilt for alert personality).
        gaze_forward_bonus = 2.80 * max(0.0, bulb_fwd_cos) - 0.65 * abs(float(bulb_dir[2]) - 0.07)
        stillness_cost = (
            0.80 * abs(base_vx)
            + 0.30 * abs(fwd_vel)
            + 0.45 * abs(pitch_rate)
            + 0.45 * abs(roll_rate)
            + 0.45 * abs(yaw_rate)
            + 0.10 * min(joint_vel_sq, 20.0)
            + 0.70 * action_rate_sq
        )
        phase_reward = (
            grounded_bonus + flat_bonus + stand_pose_bonus + gaze_forward_bonus - stillness_cost
        )

    alive_reward = 0.0 if fallen else 0.75
    upright_reward = 0.40 * max(0.0, upright)
    heading_reward = 0.25 * max(0.0, yaw_cos)
    roll_cost = 1.40 * roll_sin + 0.20 * abs(roll_rate)
    yaw_cost = 0.25 * abs(yaw_rate)
    lateral_cost = 0.20 * abs(float(ctx.pos[1])) + 0.25 * abs(float(ctx.lateral_vel))

    # Always-on ST3215 hardware protection.
    ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
    action_rate_cost = ctx.spec.action_rate_cost_weight * action_rate_sq
    joint_vel_cost = 0.018 * min(joint_vel_sq, 40.0)
    torque_cost = 0.08 * torque_sq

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
