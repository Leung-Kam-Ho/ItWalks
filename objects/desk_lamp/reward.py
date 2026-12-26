"""Custom servo-safe 1 Hz Pixar Luxo Jr. hopping reward for Desk Lamp.

Ties locomotion to the observable 1.0 Hz phase clock in ``obs`` and strictly
forbids non-base floor contacts (so the lamp can never rest or crawl on its
shade like a worm), structuring every second into one cohesive squash-and-stretch
hop cycle around the balanced Z-stance URDF (``q = [0, 0, 0]``):
  - ``0.00–0.19 s`` (crouch / anticipation): keep the circular base planted
    flat on the floor while coiling smoothly into a springy Z-crouch.
  - ``0.19–0.595 s`` (launch & parabolic flight): spring upward and forward in
    one buoyant, level airborne arc tracking a single parabolic height profile
    (suppressing choppy double-hops and takeoff rim-scraping).
  - ``0.595–0.715 s`` (cushioned landing follow-through): touch down flat without
    a secondary bounce while flexing the elbow softly to absorb landing shock.
  - ``0.715–1.00 s`` (alert settle & forward scan): rise smoothly back into the
    poised Luxo Jr. stance on the flat base while pitching the bulb/camera
    straight forward along ``+X`` until calm before the next crouch.

Always-on penalties on action rate, joint velocity, and actuator torque keep
motion silky smooth and safe for real servos.
"""

from __future__ import annotations

import mujoco
import numpy as np

from itwalks.rewards import RewardContext

GAIT_PERIOD_SEC = 1.0         # Matches the 1.0 Hz phase clock in compute_object_observation
CROUCH_PHASE_END = 0.19       # Grounded anticipation crouch [0.00, 0.19)
HOP_PHASE_END = 0.595         # Single buoyant parabolic launch + flight [0.19, 0.595)
LAND_PHASE_END = 0.715        # Cushioned follow-through touchdown [0.595, 0.715)
# Alert upright settle window is [0.715, 1.00)

TARGET_HOP_CLEARANCE = 0.290  # meters: bold buoyant apex clearance above rest (~30.4 cm base_z)
TARGET_HOP_VEL = 1.95         # m/s: athletic, poised forward hop speed
MIN_UPRIGHT = 0.45            # cos(~63 deg): allow dynamic pitch, prevent flipping
MAX_ROLL_SIN = 0.45           # sin(~27 deg): keep hops strictly in the XZ plane
MIN_YAW_COS = 0.30            # cos(~72 deg): stay pointed along +X
BASE_REST_Z = 0.014           # meters: base_link center z when flat on floor (h = 0.028 m)

# Local unit vector along the bulb/camera optical axis (cylinder -Z tilted by -0.45 rad).
BULB_AXIS_LOCAL = np.array([np.sin(0.45), 0.0, -np.cos(0.45)], dtype=np.float64)

# Expressive Pixar lamp reference postures [lower_arm, upper_arm, shade_head] (rad)
# relative to the balanced Z-stance neutral pose baked into model.urdf.
Q_STAND = np.array([0.00, 0.00, -1.05], dtype=np.float64)
Q_CROUCH = np.array([-0.24, 0.60, -0.28], dtype=np.float64)
Q_LAND = np.array([-0.14, 0.22, -0.45], dtype=np.float64)
POSE_WEIGHTS = np.array([0.55, 1.00, 0.75], dtype=np.float64)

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


def _has_non_base_floor_contact(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_bid: int,
    floor_gid: int,
) -> bool:
    """Return True if any lamp link other than base_link touches the arena floor."""
    _, non_base_contact = _inspect_floor_contacts(model, data, base_bid, floor_gid)
    return non_base_contact


def _pose_reward(q: np.ndarray, q_target: np.ndarray, scale: float) -> float:
    """Broad, non-vanishing posture reward with restoring gradient across the full joint range."""
    if q.size != q_target.size:
        return 0.0
    diff = q - q_target
    weighted_sq = float(np.sum(POSE_WEIGHTS * np.square(diff)))
    weighted_dist = float(np.sqrt(weighted_sq + 1e-8))
    return scale * (max(0.0, 1.0 - weighted_dist / 2.2) - 0.30 * weighted_sq)


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward smooth, servo-safe 1 Hz Pixar crouch -> single-arc hop -> cushion -> settle."""
    base_bid, shade_bid, floor_gid = _get_body_ids(ctx.model, ctx.obj_slice.prefix)
    base_z = float(ctx.data.xpos[base_bid, 2])
    shade_z = float(ctx.data.xpos[shade_bid, 2])
    shade_rot = ctx.data.xmat[shade_bid].reshape(3, 3)
    bulb_dir = shade_rot @ BULB_AXIS_LOCAL
    bulb_fwd_cos = float(bulb_dir[0])  # +1.0 when bulb/camera faces dead-horizontal +X
    clearance = max(0.0, base_z - BASE_REST_Z)
    base_in_contact, non_base_contact = _inspect_floor_contacts(
        ctx.model, ctx.data, base_bid, floor_gid
    )
    base_in_air = (not base_in_contact) and (not non_base_contact)

    upright = float(ctx.upright)
    # Lateral roll projection (|sin(roll)| = |gravity_local[1]|): 0 for pure XZ hopping.
    roll_sin = abs(float(ctx.root_rot[2, 1]))
    # Pitch magnitude (|sin(pitch)| = |gravity_local[0]|): keep mid-air base poised.
    pitch_sin = abs(float(ctx.root_rot[2, 0]))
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

    # 1. Four-phase 1.0 Hz Pixar hop schedule aligned with the observable 1.0 Hz clock.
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
    joint_vel_sq = (
        float(np.mean(np.square(ctx.joint_vel))) if ctx.joint_vel.size > 0 else 0.0
    )
    torques = ctx.data.actuator_force[ctx.obj_slice.actuator_ids]
    torque_sq = float(np.mean(np.square(torques))) if torques.size > 0 else 0.0

    q = ctx.joint_pos
    # Curriculum factor: 0.0 during initial hop discovery, ramps smoothly to 1.0 (always 1.0 at eval).
    curr = float(np.clip((ctx.train_progress - 0.15) / 0.25, 0.0, 1.0))

    if phase < CROUCH_PHASE_END:
        # Phase 1: Grounded anticipation crouch ("squash & aim") — stay planted flat and coil.
        u = min(1.0, phase / CROUCH_PHASE_END)
        q_target = (1.0 - u) * Q_STAND + u * Q_CROUCH
        crouch_pose_bonus = _pose_reward(q, q_target, scale=1.25)
        if base_in_contact and clearance < 0.008:
            grounded_term = 1.00
        elif not base_in_contact:
            # Strictly forbid any micro-unweighting or early liftoff during crouch.
            grounded_term = -(4.00 + 8.00 * curr)
        else:
            grounded_term = -(3.00 + 1.00 * curr) * min(1.0, max(0.35, clearance / 0.020))
        flat_bonus = 0.85 * max(0.0, upright) - (2.50 + 1.50 * curr) * max(0.0, pitch_sin - 0.08)
        slide_cost = (
            0.75 * abs(base_vx)
            + (0.65 + 0.65 * curr) * max(0.0, base_vz)
            + curr * 0.03 * min(joint_vel_sq, 30.0)
        )
        phase_reward = crouch_pose_bonus + grounded_term + flat_bonus - slide_cost

    elif phase < HOP_PHASE_END:
        # Phase 2: Single cohesive launch & buoyant parabolic flight ("stretch & soar").
        u = (phase - CROUCH_PHASE_END) / (HOP_PHASE_END - CROUCH_PHASE_END)
        target_clear = TARGET_HOP_CLEARANCE * 4.0 * u * (1.0 - u)

        # Dense upward takeoff push during the first 30% of the hop window.
        takeoff_bonus = 2.80 * min(max(0.0, base_vz), 3.0) if u < 0.30 else 0.0

        # Broad linear parabolic arc tracking peaking at u=0.5 (single clean arc).
        arc_track = 2.30 * max(0.0, 1.0 - abs(clearance - target_clear) / 0.21)

        # Dense monotonic clearance gradient to reward bold vertical lift.
        lift_grad = 6.80 * min(clearance, TARGET_HOP_CLEARANCE) / TARGET_HOP_CLEARANCE

        # Reward true airborne forward flight during the core arc [0.12, 0.90].
        in_core_flight = 0.12 <= u <= 0.90
        air_bonus = (
            2.10 if (in_core_flight and base_in_air and clearance > 0.030 and base_vx > 0.30) else 0.0
        )

        # Reward forward base velocity (strongly air-gated so it leaps rather than scoots).
        capped_vx = min(base_vx, TARGET_HOP_VEL)
        overspeed = max(0.0, base_vx - TARGET_HOP_VEL)
        air_gate = 1.0 if base_in_air else min(1.0, clearance / 0.025)
        if capped_vx >= 0.0:
            vel_reward = 6.8 * capped_vx * (0.15 + 0.85 * air_gate) - 0.5 * overspeed
        else:
            vel_reward = 2.0 * capped_vx

        # Prevent rim-scraping during takeoff (base center high while tilted edge touches floor).
        rim_scrape_cost = (
            curr * 8.0 * max(0.0, clearance - 0.040) / 0.040 if base_in_contact else 0.0
        )

        # Keep the base gracefully poised in mid-air (smooth pitch barrier).
        excess_pitch_cost = (
            2.50 * max(0.0, pitch_sin - 0.28)
            + curr * 28.0 * (max(0.0, pitch_sin - 0.45) ** 2)
        )
        phase_reward = (
            takeoff_bonus
            + arc_track
            + lift_grad
            + air_bonus
            + vel_reward
            - rim_scrape_cost
            - excess_pitch_cost
        )

    elif phase < LAND_PHASE_END:
        # Phase 3: Cushioned follow-through landing ("absorb") — touch down flat and flex softly.
        if base_in_contact and clearance < 0.012:
            land_ground = 1.40
        elif not base_in_contact:
            land_ground = -(3.50 + 5.50 * curr)
        else:
            land_ground = -3.00 * min(1.0, max(0.30, clearance / 0.025))
        flat_bonus = 1.25 * max(0.0, upright)
        cushion_pose_bonus = _pose_reward(q, Q_LAND, scale=0.65)
        absorb_cost = (
            0.75 * abs(base_vx)
            + 0.70 * max(0.0, base_vz)
            + 0.40 * abs(pitch_rate)
            + 0.45 * abs(roll_rate)
            + 0.45 * abs(yaw_rate)
        )
        phase_reward = land_ground + flat_bonus + cushion_pose_bonus - absorb_cost

    else:
        # Phase 4: Alert upright Luxo Jr. settle [0.715, 1.00) — calm & scan forward (+X).
        if base_in_contact and clearance < 0.010:
            grounded_bonus = 1.15
        elif not base_in_contact:
            grounded_bonus = -(3.50 + 6.50 * curr)
        else:
            grounded_bonus = -2.80 * min(1.0, max(0.30, clearance / 0.025))
        flat_bonus = 1.35 * max(0.0, upright)
        stand_pose_bonus = _pose_reward(q, Q_STAND, scale=1.55)
        # Aim the bulb/camera straight forward along +X while stopped/waiting.
        gaze_forward_bonus = 2.60 * max(0.0, bulb_fwd_cos) - 0.80 * abs(float(bulb_dir[2]))
        stillness_cost = (
            0.80 * abs(base_vx)
            + 0.35 * abs(fwd_vel)
            + 0.45 * abs(pitch_rate)
            + 0.45 * abs(roll_rate)
            + 0.45 * abs(yaw_rate)
            + 0.14 * min(joint_vel_sq, 20.0)
            + 0.95 * action_rate_sq
        )
        phase_reward = (
            grounded_bonus + flat_bonus + stand_pose_bonus + gaze_forward_bonus - stillness_cost
        )

    # 2. Upright survival, straight heading, and anti-wobble penalties.
    alive_reward = -(12.0 + 6.0 * curr) if fallen else 1.00
    upright_barrier = curr * (
        26.0 * max(0.0, 0.86 - upright) + 90.0 * (max(0.0, 0.82 - upright) ** 2)
    )
    upright_reward = 0.50 * max(0.0, upright) - upright_barrier
    heading_reward = 0.25 * max(0.0, yaw_cos)
    roll_cost = 1.50 * roll_sin + 0.22 * abs(roll_rate)
    yaw_cost = 0.25 * abs(yaw_rate)
    lateral_cost = 0.20 * abs(float(ctx.pos[1])) + 0.25 * abs(float(ctx.lateral_vel))

    # 3. Always-on hardware/servo protection (silky smooth actions, bounded speeds & torque).
    ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
    act_delta_abs = np.abs(ctx.action - ctx.prev_action) if ctx.action.size > 0 else np.empty(0)
    action_spike_cost = (
        curr * 4.5 * float(np.sum(np.square(np.maximum(0.0, act_delta_abs - 0.60))))
        if act_delta_abs.size > 0
        else 0.0
    )
    action_rate_cost = ctx.spec.action_rate_cost_weight * action_rate_sq + action_spike_cost
    v_excess = np.maximum(0.0, np.abs(ctx.joint_vel) - 11.5) if ctx.joint_vel.size > 0 else np.empty(0)
    speed_barrier = (
        curr * (0.55 * float(np.sum(v_excess)) + 0.18 * float(np.sum(np.square(v_excess))))
        if v_excess.size > 0
        else 0.0
    )
    joint_vel_cost = 0.015 * min(joint_vel_sq, 50.0) + speed_barrier
    torque_cost = 0.0035 * torque_sq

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
            "bulb_fwd_cos": bulb_fwd_cos,
            "base_in_air": float(base_in_air),
            "non_base_contact": float(non_base_contact),
        },
    )
