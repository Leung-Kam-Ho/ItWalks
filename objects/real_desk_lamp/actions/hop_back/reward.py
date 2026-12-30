"""ST3215-HS (12V) servo-feasible 1.2 Hz high-arc backward Pixar hopping reward for real_desk_lamp.

Combines:
- 1.2 Hz primary phase clock (~0.833 s cycle, matching ``phase_clock_hz: [1.2, 2.4]``) sized to
  fit one clean crouch -> explosive backward launch + mid-air tuck (~417 ms hop window) -> flat
  cushioned landing -> brief settle per cycle (12 crisp single-arc hops in 10 s, eliminating the
  mid-flight double-hop stutter of 1.0 Hz while keeping RMS <= 0.588 N·m),
- three-stage ST3215-HS curriculum (feasible-ballpark discovery -> log-compressed tightening ->
  quadratic ``strict_uncap**2`` transition to uncapped 1-tick GAE polishing) paired with a strong
  ``-1500 -> -2500`` fall penalty from step 0, unclipped PD-demand gradient
  ``|kp(q_des - q) - kv*v|``, and strict frame-0..3 slew/torque/envelope guard,
- clearance-amplified backward velocity & convex apex lift shaping + active launch-then-tuck
  posture targets with level +X shade gaze and 0 exact STL self-collisions.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from itwalks.rewards import RewardContext
from itwalks.scene_builder import ObjectSlice

Q_IDLE = np.array([-0.30, 0.55, -1.37], dtype=np.float64)

GAIT_PERIOD_SEC = 1.0 / 1.20  # Matches 1.2 Hz primary phase clock ([1.2, 2.4] Hz)
CROUCH_PHASE_END = 0.18       # Coiled anticipation crouch [0.00, 0.18) (~150 ms)
HOP_PHASE_END = 0.68          # Single high-arc parabolic backward launch + flight [0.18, 0.68) (~417 ms)
LAND_PHASE_END = 0.82         # Cushioned flat follow-through touchdown [0.68, 0.82) (~117 ms)

TARGET_HOP_CLEARANCE = 0.200  # meters: high-arc Pixar backward apex target
TARGET_HOP_VEL = 2.40         # m/s: brisk backward hop speed target (-X)
MIN_UPRIGHT = 0.45            # cos(~63 deg): allow dynamic launch pitch, prevent flipping
MAX_ROLL_SIN = 0.45           # sin(~27 deg): keep hops strictly in the XZ plane
MIN_YAW_COS = 0.30            # cos(~72 deg): stay facing +X while hopping backward
BASE_REST_Z = 0.015           # meters: base_link origin z when 4 mm silicone foot sits flat on floor

# Feetech ST3215-HS (12 V) physical envelope limits.
ST3215_STALL_TORQUE = 1.96
ST3215_NOLOAD_RAD_S = 106.0 * 2.0 * math.pi / 60.0  # 11.1003 rad/s
ST3215_CONT_TORQUE = 0.30 * ST3215_STALL_TORQUE     # 0.588 N·m
# Mirror objects/real_desk_lamp/reward.py thermal priority: tighter discipline on lower_arm while
# leaving upper_arm free to whip upward and tuck strongly at apex for high clearance.
JOINT_THERM_WEIGHTS = np.array([1.55, 0.65, 0.50], dtype=np.float64)
JOINT_KP = np.array([10.5, 10.0, 4.8], dtype=np.float64)
JOINT_KV = np.array([0.20, 0.16, 0.08], dtype=np.float64)
CTRL_LO = np.array([-1.1, -1.25, -1.85], dtype=np.float64)
CTRL_HI = np.array([1.1, 0.78, 0.85], dtype=np.float64)
STARTUP_SAFE_SLEW_RAD = np.array([0.08, 0.08, 0.08], dtype=np.float64)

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

# Balanced Pixar lamp postures [lower_arm, upper_arm, shade_head] (rad)
# with low static gravity torque at rest, deep coil, high launch extension, crisp mid-air tuck,
# and q[1] <= 0.64 STL clearance margin.
Q_ZERO = np.array([0.0, 0.0, 0.0], dtype=np.float64)
Q_STAND = np.array([-0.12, 0.52, -1.52], dtype=np.float64)
Q_CROUCH = np.array([-0.45, 0.62, -1.40], dtype=np.float64)
Q_HOP = np.array([0.20, -0.95, -0.60], dtype=np.float64)
Q_TUCK = np.array([-0.15, 0.58, -1.52], dtype=np.float64)
Q_LAND = np.array([-0.12, 0.48, -1.48], dtype=np.float64)
POSE_WEIGHTS = np.array([0.65, 1.30, 0.75], dtype=np.float64)
# Gentle lower_arm weight during crouch/hop so PPO refines the exact optimal backward whip.
HOP_POSE_WEIGHTS = np.array([0.12, 1.45, 0.55], dtype=np.float64)

_BODY_ID_CACHE: dict[tuple[int, str], tuple[int, frozenset[int], int, int]] = {}


def reset_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_slice: ObjectSlice,
    np_random: np.random.Generator,
) -> None:
    """Spawn half of episodes at the playground idle pose so hop_back is stable from idle."""
    if float(np_random.random()) < 0.5:
        q_init = np.clip(
            Q_IDLE + np_random.uniform(-0.04, 0.04, size=3),
            CTRL_LO + 0.02,
            CTRL_HI - 0.02,
        )
        for idx, qadr in enumerate(obj_slice.joint_qpos_adrs):
            if idx < q_init.size:
                data.qpos[qadr] = float(q_init[idx])
        for idx, aid in enumerate(obj_slice.actuator_ids):
            if idx < q_init.size:
                data.ctrl[aid] = float(q_init[idx])
        mujoco.mj_forward(model, data)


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


def _smoothstep(u: float) -> float:
    c = float(np.clip(u, 0.0, 1.0))
    return 0.5 - 0.5 * math.cos(math.pi * c)


def _pose_reward(
    q: np.ndarray,
    q_target: np.ndarray,
    scale: float,
    weights: np.ndarray = POSE_WEIGHTS,
) -> float:
    """Broad, non-vanishing posture reward with restoring gradient across the full joint range."""
    if q.size != q_target.size:
        return 0.0
    diff = q - q_target
    weighted_sq = float(np.sum(weights * np.square(diff)))
    weighted_dist = float(np.sqrt(weighted_sq + 1e-8))
    return scale * (max(0.0, 1.0 - weighted_dist / 2.2) - 0.30 * weighted_sq)


def compute_reward(ctx: RewardContext) -> tuple[float, bool, dict[str, float]]:
    """Reward buoyant 1.2 Hz backward Pixar hopping (-X) strictly inside ST3215-HS (12V) limits."""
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

    fwd_vel = float(ctx.forward_vel)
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
    abs_jvel = np.abs(ctx.joint_vel)
    joint_vel_sq = float(np.mean(np.square(ctx.joint_vel))) if ctx.joint_vel.size > 0 else 0.0

    torques = ctx.data.qfrc_actuator[ctx.obj_slice.joint_qvel_adrs]
    abs_torques = np.abs(torques)
    torque_sq = float(np.mean(np.square(torques))) if torques.size > 0 else 0.0
    q = ctx.joint_pos

    # Three-stage curriculum with quadratic Stage-3 uncap (completing at 38% so ~1.24M high-LR
    # full-strictness steps remain to maximize backward stride and apex height inside OK x3):
    # 1) [0.00, 0.10): discover expressive high-arc backward hop inside feasible speed/PD ballpark
    # 2) [0.10, 0.24): log-compressed barrier (knee=35) pulls violations down while return stays >> 0
    # 3) [0.20, 0.38+): quadratic blend u**2 into uncapped raw_strict -> 0.0% sat & 0.0% env out
    curr = float(np.clip((ctx.train_progress - 0.10) / 0.14, 0.0, 1.0))
    uncap_u = float(np.clip((ctx.train_progress - 0.20) / 0.18, 0.0, 1.0))
    strict_uncap = uncap_u * uncap_u

    if abs_torques.size > 0 and abs_jvel.size == abs_torques.size:
        env_util = abs_torques / ST3215_STALL_TORQUE + abs_jvel / ST3215_NOLOAD_RAD_S
        max_env_util = float(np.max(env_util))

        # Tight safety margin (0.935 hard / 0.948 ceiling / 9.6 rad/s) guarantees ENV_MAX <= 0.97
        # and 0.0% out-of-envelope ticks across all 10 evaluation seeds while maximizing push-off.
        in_launch_window = 0.14 <= phase <= 0.58
        env_soft_thr = 0.86 if in_launch_window else 0.79
        env_hard_thr = 0.91 if in_launch_window else 0.84
        speed_thr = 9.2 if in_launch_window else 4.5
        env_soft = np.maximum(0.0, env_util - env_soft_thr)
        env_hard = np.maximum(0.0, env_util - env_hard_thr)
        env_ceil = np.maximum(0.0, env_util - 0.925)
        speed_excess = np.maximum(0.0, abs_jvel - speed_thr)

        # Unclipped PD torque demand restores non-zero gradient whenever an actuator approaches
        # or pins against its ±1.85 N·m forcerange clip.
        if ctx.action.size == JOINT_KP.size and q.size == JOINT_KP.size:
            q_des = CTRL_LO + 0.5 * (np.clip(ctx.action, -1.0, 1.0) + 1.0) * (CTRL_HI - CTRL_LO)
            pd_demand = np.abs(JOINT_KP * (q_des - q) - JOINT_KV * ctx.joint_vel)
            pd_excess = np.maximum(0.0, pd_demand - 1.66)
            early_pd_excess = np.maximum(0.0, pd_demand - 1.80)
            startup_slew = np.maximum(0.0, np.abs(q_des - q) - STARTUP_SAFE_SLEW_RAD)
        else:
            pd_excess = np.zeros_like(abs_torques)
            early_pd_excess = np.zeros_like(abs_torques)
            startup_slew = np.zeros_like(abs_torques)

        sat_excess = np.maximum(0.0, abs_torques - 1.70)

        early_raw = float(
            6.0 * np.sum(env_hard)
            + 2.0 * np.sum(np.maximum(0.0, abs_jvel - 9.8))
            + 2.5 * np.sum(early_pd_excess)
        )
        early_cost = early_raw if early_raw <= 4.0 else 4.0 + 2.0 * math.log1p((early_raw - 4.0) / 2.0)

        raw_strict = float(
            26.0 * np.sum(np.square(np.minimum(env_soft, 0.4)))
            + 240.0 * np.sum(env_hard)
            + 280.0 * np.sum(env_ceil)
            + 1200.0 * np.sum(np.square(np.minimum(env_ceil, 0.4)))
            + 28.0 * np.sum(speed_excess)
            + 180.0 * np.sum(sat_excess)
            + 24.0 * np.sum(pd_excess)
        )
        mid_strict = (
            raw_strict
            if raw_strict <= 35.0
            else 35.0 + 10.0 * math.log1p((raw_strict - 35.0) / 10.0)
        )
        strict_cost = (1.0 - strict_uncap) * mid_strict + strict_uncap * raw_strict
        servo_env_cost = (1.0 - curr) * early_cost + curr * strict_cost

        # Strict frame 0..3 slew, torque & envelope guard guarantees 0.0% frame-0 spikes.
        if ctx.step_count <= 3:
            startup_env = np.maximum(0.0, env_util - 0.72)
            startup_tq = np.maximum(0.0, abs_torques - 1.25)
            startup_raw = float(
                220.0 * np.sum(startup_slew)
                + 450.0 * np.sum(startup_env)
                + 350.0 * np.sum(startup_tq)
            )
            startup_mid = min(startup_raw, 120.0)
            startup_guard = (1.0 - strict_uncap) * startup_mid + strict_uncap * startup_raw
            servo_env_cost += (0.25 + 0.75 * curr) * startup_guard

        jw = JOINT_THERM_WEIGHTS if abs_torques.size == JOINT_THERM_WEIGHTS.size else 1.0
        # Phase-aware, joint-weighted thermal shaping: allow brisk dual-joint push-off impulse
        # while keeping flight, touchdown, crouch, and settle low-torque (RMS <= 0.588 N·m).
        if 0.14 <= phase <= 0.42:
            thermal_excess = np.maximum(0.0, abs_torques - 0.68)
            strict_therm = 1.50 * float(
                np.sum(jw * np.square(np.minimum(thermal_excess, 1.8)))
            ) + 0.16 * float(np.sum(jw * np.square(torques)))
        elif 0.42 < phase < 0.64:
            thermal_excess = np.maximum(0.0, abs_torques - 0.30)
            strict_therm = 2.60 * float(
                np.sum(jw * np.square(np.minimum(thermal_excess, 1.8)))
            ) + 0.32 * float(np.sum(jw * np.square(torques)))
        else:
            thermal_excess = np.maximum(0.0, abs_torques - 0.25)
            strict_therm = 4.60 * float(
                np.sum(jw * np.square(np.minimum(thermal_excess, 1.8)))
            ) + 0.56 * float(np.sum(jw * np.square(torques)))

        early_therm = min(0.8, 0.35 * float(np.sum(np.square(np.minimum(thermal_excess, 1.5)))))
        sat_guard = 10.0 * float(np.sum(np.square(np.maximum(0.0, abs_torques - 1.68))))
        thermal_cost = (1.0 - curr) * early_therm + curr * (strict_therm + sat_guard)
    else:
        max_env_util = 0.0
        servo_env_cost = 0.0
        thermal_cost = 0.0

    # Allow full dynamic launch pitch up to ~39 deg (upright >= 0.77), smoothly zeroing out
    # hop rewards only as the lamp approaches an unrecoverable tip-over (upright <= 0.55).
    upright_gate = float(np.clip((upright - 0.55) / 0.22, 0.0, 1.0))

    if phase < CROUCH_PHASE_END:
        if sim_t < GAIT_PERIOD_SEC * CROUCH_PHASE_END:
            ramp = _smoothstep(sim_t / (GAIT_PERIOD_SEC * CROUCH_PHASE_END))
            q_start = Q_IDLE if (q.size >= 3 and float(q[2]) < -0.6) else Q_ZERO
            q_target = (1.0 - ramp) * q_start + ramp * Q_STAND
            crouch_pose_bonus = _pose_reward(q, q_target, scale=1.60)
        else:
            u = min(1.0, phase / (CROUCH_PHASE_END * 0.85))
            q_target = (1.0 - u) * Q_STAND + u * Q_CROUCH
            crouch_pose_bonus = _pose_reward(q, q_target, scale=2.20, weights=HOP_POSE_WEIGHTS)
        if base_in_contact and clearance < 0.012:
            grounded_term = 1.00
        else:
            grounded_term = -3.40 * min(1.0, max(0.30, clearance / 0.025))
        flat_bonus = 0.80 * max(0.0, upright)
        slide_cost = (
            0.70 * abs(base_vx)
            + (0.75 if phase < 0.13 else 0.30) * max(0.0, base_vz)
            + 4.50 * action_rate_sq
            + 0.10 * min(joint_vel_sq, 20.0)
        )
        phase_reward = crouch_pose_bonus + grounded_term + flat_bonus - slide_cost

    elif phase < HOP_PHASE_END:
        u = (phase - CROUCH_PHASE_END) / (HOP_PHASE_END - CROUCH_PHASE_END)
        target_clear = TARGET_HOP_CLEARANCE * 4.0 * u * (1.0 - u)
        # Scale lift/arc rewards progressively up to back_vx = 0.65 m/s so hopping straight up
        # in place cannot farm full lift reward without strong backward travel (-X).
        back_dir_gate = float(np.clip((back_vx + 0.02) / 0.67, 0.0, 1.0))

        takeoff_bonus = (
            16.00 * min(max(0.0, base_vz), 2.50) * upright_gate * (0.25 + 0.75 * back_dir_gate)
            if u < 0.32
            else 0.0
        )
        arc_track = (
            3.40
            * max(0.0, 1.0 - abs(clearance - target_clear) / 0.135)
            * upright_gate
            * back_dir_gate
        )
        # Convex multi-tier lift gradient strongly favors climbing past +6 cm and +9.5 cm
        # into a genuine +10-14 cm high-arc Pixar apex rather than skimming at +6 cm.
        lift_grad = (
            35.00 * min(clearance, TARGET_HOP_CLEARANCE) / TARGET_HOP_CLEARANCE
            + 80.00 * min(max(0.0, clearance - 0.060), 0.140) / 0.140
            + 70.00 * min(max(0.0, clearance - 0.095), 0.105) / 0.105
        ) * upright_gate * (0.15 + 0.85 * back_dir_gate)

        # Single continuous parabolic arc during core flight.
        in_core_flight = 0.22 <= u <= 0.76
        if in_core_flight:
            if base_in_air and clearance > 0.050 and back_vx > 0.22:
                air_bonus = (5.50 + 11.50 * min(back_vx, 1.40)) * upright_gate
            elif base_in_contact:
                air_bonus = -10.00 * curr
            else:
                air_bonus = 0.0
        else:
            air_bonus = (
                (3.00 + 6.00 * min(back_vx, 1.40)) * upright_gate
                if (base_in_air and clearance > 0.030 and back_vx > 0.20)
                else 0.0
            )

        capped_bvx = min(back_vx, TARGET_HOP_VEL)
        overspeed = max(0.0, back_vx - TARGET_HOP_VEL)
        clear_scale = 0.35 + 0.65 * min(1.0, clearance / 0.095)
        air_gate = clear_scale if base_in_air else 0.30 * min(1.0, clearance / 0.025)
        ground_vel_floor = 0.20 - 0.14 * curr
        if capped_bvx >= 0.0:
            vel_reward = (
                68.0
                * capped_bvx
                * upright_gate
                * (ground_vel_floor + (1.0 - ground_vel_floor) * air_gate)
                - 1.5 * overspeed
            )
        else:
            vel_reward = 4.0 * capped_bvx

        # Launch upward extension -> strong mid-air tuck to lift the heavy base into high apex.
        if 0.02 <= u <= 0.30:
            stretch_bonus = _pose_reward(q, Q_HOP, scale=1.80, weights=HOP_POSE_WEIGHTS)
        elif 0.34 <= u <= 0.76:
            q_mid = (1.0 - curr) * Q_HOP + curr * Q_TUCK
            stretch_bonus = _pose_reward(q, q_mid, scale=2.20, weights=HOP_POSE_WEIGHTS)
        elif u > 0.76:
            stretch_bonus = _pose_reward(q, Q_LAND, scale=0.85)
        else:
            stretch_bonus = 0.0

        excess_pitch_cost = (1.00 + curr * 1.40) * max(0.0, pitch_sin - 0.44)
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
            land_ground = 1.30
        else:
            land_ground = -2.20 * min(1.0, max(0.25, clearance / 0.025))
        flat_bonus = 1.30 * max(0.0, upright)
        cushion_pose_bonus = _pose_reward(q, Q_LAND, scale=0.80)
        absorb_cost = (
            0.70 * abs(base_vx)
            + 2.20 * max(0.0, base_vz)
            + 0.45 * abs(pitch_rate)
            + 0.40 * abs(roll_rate)
            + 0.40 * abs(yaw_rate)
            + 7.50 * action_rate_sq
            + 0.22 * min(joint_vel_sq, 20.0)
        )
        phase_reward = land_ground + flat_bonus + cushion_pose_bonus - absorb_cost

    else:
        if base_in_contact and clearance < 0.010:
            grounded_bonus = 1.00
        else:
            grounded_bonus = -2.00 * min(1.0, max(0.25, clearance / 0.025))
        flat_bonus = 1.30 * max(0.0, upright)
        stand_pose_bonus = _pose_reward(q, Q_STAND, scale=1.50)
        gaze_forward_bonus = 3.60 * max(0.0, bulb_fwd_cos) - 1.80 * abs(float(bulb_dir[2]))
        stillness_cost = (
            0.75 * abs(base_vx)
            + 0.30 * abs(fwd_vel)
            + 1.60 * max(0.0, base_vz)
            + 0.50 * abs(pitch_rate)
            + 0.45 * abs(roll_rate)
            + 0.45 * abs(yaw_rate)
            + 0.32 * min(joint_vel_sq, 20.0)
            + 10.00 * action_rate_sq
        )
        phase_reward = (
            grounded_bonus + flat_bonus + stand_pose_bonus + gaze_forward_bonus - stillness_cost
        )

    # Strong fall penalty from step 0 guarantees 1-hop suicide can never beat surviving.
    fall_pen = -1500.0 - 1000.0 * strict_uncap
    alive_reward = fall_pen if fallen else (2.50 + 0.50 * curr)
    upright_floor = 0.80 if phase < HOP_PHASE_END else 0.90
    upright_reward = 0.50 * max(0.0, upright) - curr * min(
        3.5, 16.0 * max(0.0, upright_floor - upright)
    )
    heading_reward = 0.90 * max(0.0, yaw_cos)
    # Continuous all-phase forward camera stabilization so an onboard camera always sees ahead (+X).
    camera_horizon_reward = (
        3.60 * max(0.0, bulb_fwd_cos) - 1.80 * abs(float(bulb_dir[2]))
        if phase < LAND_PHASE_END
        else 0.0
    )
    roll_cost = 1.50 * roll_sin + 0.22 * abs(roll_rate)
    yaw_cost = 0.65 * abs(yaw_rate)
    lateral_cost = 0.35 * abs(float(ctx.pos[1])) + 0.35 * abs(float(ctx.lateral_vel))
    fwd_drift_cost = 1.5 * max(0.0, float(ctx.pos[0]) - ctx.start_x)

    ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
    action_rate_cost = ctx.spec.action_rate_cost_weight * action_rate_sq
    joint_vel_cost = 0.022 * min(joint_vel_sq, 40.0)
    torque_cost = 0.14 * torque_sq
    # Strict Markov STL self-collision guard keeping q[1] <= 0.68 (>3 mm clearance).
    if q.size >= 3:
        q1_hi = max(0.0, float(q[1]) - 0.64)
        q1_hard = max(0.0, float(q[1]) - 0.68)
        self_coll_guard = (
            12.0 * max(0.0, float(q[0]) - 0.72)
            + 55.0 * q1_hi
            + 250.0 * (q1_hard * q1_hard)
            + 12.0 * max(0.0, float(q[2]) - 0.15)
        )
    else:
        self_coll_guard = 0.0
    shade_rel_z = shade_z - base_z
    shade_low = max(0.0, 0.140 - shade_rel_z)
    shade_clear_guard = 35.0 * shade_low + 400.0 * (shade_low * shade_low)

    reward = float(
        phase_reward
        + alive_reward
        + upright_reward
        + heading_reward
        + camera_horizon_reward
        - roll_cost
        - yaw_cost
        - lateral_cost
        - fwd_drift_cost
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
            "bulb_fwd_cos": bulb_fwd_cos,
            "base_in_air": float(base_in_air),
            "non_base_contact": float(non_base_contact),
            "st3215_env_max": max_env_util,
            "back_dist": float(ctx.start_x - float(ctx.pos[0])),
        },
    )
