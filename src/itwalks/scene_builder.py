"""MuJoCo MjSpec scene compiler for solo training and multi-object race arenas."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import mujoco
import numpy as np

from itwalks.registry import (
    ObjectSpec,
    ObsMode,
    validate_obs_mode,
    validate_phase_clock_hz,
)
from itwalks.urdf_loader import load_object_mjspec

ARENA_XML = """
<mujoco model="itwalks_arena">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <headlight diffuse="0.55 0.58 0.65" ambient="0.32 0.35 0.42" specular="0.15 0.15 0.18"/>
    <rgba haze="0.10 0.18 0.32 1"/>
    <global offwidth="1920" offheight="1080"/>
    <map znear="0.02" zfar="120"/>
    <quality shadowsize="4096"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient"
             rgb1="0.30 0.48 0.72" rgb2="0.05 0.10 0.20"
             width="512" height="3072"/>
    <texture type="2d" name="floor_tex" builtin="checker" mark="edge"
             rgb1="0.16 0.30 0.48" rgb2="0.23 0.40 0.62"
             markrgb="0.30 0.48 0.70" width="512" height="512"/>
    <material name="floor_mat" texture="floor_tex" texuniform="true"
              texrepeat="2 2" reflectance="0.12" specular="0.15" shininess="0.25"/>
    <material name="start_dot_mat" rgba="0.96 0.44 0.12 1" specular="0.2" shininess="0.3"/>
    <material name="lane_line_mat" rgba="0.55 0.72 0.90 0.25" specular="0.0"/>
  </asset>

  <worldbody>
    <light name="sun" pos="4 -6 10" dir="-0.3 0.4 -1" directional="true"
           diffuse="0.85 0.88 0.92" specular="0.25 0.25 0.28" castshadow="true"/>
    <light name="fill" pos="-5 5 6" dir="0.4 -0.4 -0.8" directional="true"
           diffuse="0.30 0.35 0.45" specular="0.05 0.05 0.05" castshadow="false"/>
    <geom name="floor" type="plane" pos="0 0 0" size="0 0 0.05"
          material="floor_mat" friction="0.95 0.02 0.002"
          contype="1" conaffinity="0"/>
  </worldbody>
</mujoco>
"""


@dataclass
class ObjectSlice:
    """Index mappings for one object inside a compiled MuJoCo model."""

    spec: ObjectSpec
    prefix: str
    lane_y: float
    root_body_id: int
    imu_body_id: int
    root_qpos_adr: int
    root_qvel_adr: int
    joint_qpos_adrs: np.ndarray
    joint_qvel_adrs: np.ndarray
    actuator_ids: np.ndarray
    ctrl_low: np.ndarray
    ctrl_high: np.ndarray


def _add_start_dot(arena: mujoco.MjSpec, name: str, y: float) -> None:
    """Place an orange non-colliding start marker disc at (0, y, 0.002)."""
    geom = arena.worldbody.add_geom()
    geom.name = name
    geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    geom.pos[:] = [0.0, y, 0.0015]
    geom.size[:] = [0.08, 0.0015, 0.0]
    geom.material = "start_dot_mat"
    geom.contype = 0
    geom.conaffinity = 0


def _add_distance_markers(arena: mujoco.MjSpec, max_x: float = 30.0, width: float = 12.0) -> None:
    """Add subtle floor lines every 2 meters along +X for visual speed reference."""
    for x in range(2, int(max_x) + 1, 2):
        geom = arena.worldbody.add_geom()
        geom.name = f"dist_line_{x}m"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.pos[:] = [float(x), 0.0, 0.001]
        geom.size[:] = [0.015, width * 0.5, 0.0005]
        geom.material = "lane_line_mat"
        geom.contype = 0
        geom.conaffinity = 0


def _attach_object_to_arena(
    arena: mujoco.MjSpec,
    spec: ObjectSpec,
    prefix: str,
    lane_y: float,
    collision_layer: int | None = None,
) -> str:
    """Attach a loaded object MjSpec into the arena inside a free-floating wrapper body."""
    obj_spec = load_object_mjspec(spec)

    # Isolate collisions per lane if requested (bit 0 is floor; bit (layer+1) is this racer).
    if collision_layer is not None:
        bit = 1 << (collision_layer + 1)
        for geom in obj_spec.geoms:
            # Preserve intentionally non-colliding visual geoms (contype == 0 and conaffinity == 0).
            if geom.contype == 0 and geom.conaffinity == 0:
                continue
            if spec.self_collision:
                geom.contype = bit
                geom.conaffinity = 1 | bit
            else:
                geom.contype = 0
                geom.conaffinity = 1

    # Create a free-floating root wrapper body at (0, lane_y, spawn_z).
    root_body_name = f"{prefix}root_body"
    root_body = arena.worldbody.add_body()
    root_body.name = root_body_name
    root_body.pos[:] = [0.0, lane_y, spec.spawn_z]
    if spec.spawn_yaw != 0.0:
        half_yaw = 0.5 * np.deg2rad(spec.spawn_yaw)
        root_body.quat[:] = [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)]

    root_joint = root_body.add_freejoint()
    root_joint.name = f"{prefix}root_free"

    # Attach object's worldbody subtree into the wrapper body via a frame.
    frame = root_body.add_frame()
    frame.name = f"{prefix}mount"
    frame.attach_body(obj_spec.worldbody, prefix, "")

    return root_body_name


def _extract_object_slice(
    model: mujoco.MjModel,
    spec: ObjectSpec,
    prefix: str,
    lane_y: float,
) -> ObjectSlice:
    """Resolve MuJoCo IDs and qpos/qvel/actuator slices for an attached object."""
    root_body_name = f"{prefix}root_body"
    root_joint_name = f"{prefix}root_free"

    root_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body_name)
    root_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, root_joint_name)
    if root_body_id < 0 or root_jnt_id < 0:
        raise RuntimeError(f"Failed to locate root body/joint for '{spec.name}' (prefix='{prefix}')")

    if spec.imu_body is None:
        imu_body_id = int(root_body_id)
    else:
        imu_body_id = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{spec.imu_body}")
        )
        if imu_body_id < 0:
            available_bodies = [
                bname.removeprefix(prefix)
                for bid in range(model.nbody)
                if (
                    bname := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
                ).startswith(prefix)
                and bname.removeprefix(prefix) not in ("root_body", "world")
            ]
            raise ValueError(
                f"Unknown imu_body '{spec.imu_body}' for object '{spec.name}'. "
                f"Available bodies: {', '.join(available_bodies)}"
            )

    root_qpos_adr = int(model.jnt_qposadr[root_jnt_id])
    root_qvel_adr = int(model.jnt_dofadr[root_jnt_id])

    joint_qpos_adrs: list[int] = []
    joint_qvel_adrs: list[int] = []
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jid == root_jnt_id:
            continue
        if not jname.startswith(prefix):
            continue
        jtype = int(model.jnt_type[jid])
        if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            joint_qpos_adrs.append(int(model.jnt_qposadr[jid]))
            joint_qvel_adrs.append(int(model.jnt_dofadr[jid]))

    actuator_ids: list[int] = []
    ctrl_low: list[float] = []
    ctrl_high: list[float] = []
    for aid in range(model.nu):
        aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
        if not aname.startswith(prefix):
            continue
        actuator_ids.append(aid)
        if model.actuator_ctrllimited[aid]:
            ctrl_low.append(float(model.actuator_ctrlrange[aid, 0]))
            ctrl_high.append(float(model.actuator_ctrlrange[aid, 1]))
        else:
            ctrl_low.append(-1.0)
            ctrl_high.append(1.0)

    if not actuator_ids:
        raise RuntimeError(
            f"Object '{spec.name}' has 0 actuators! Every trainable object needs at least one actuator."
        )

    return ObjectSlice(
        spec=spec,
        prefix=prefix,
        lane_y=lane_y,
        root_body_id=root_body_id,
        imu_body_id=imu_body_id,
        root_qpos_adr=root_qpos_adr,
        root_qvel_adr=root_qvel_adr,
        joint_qpos_adrs=np.asarray(joint_qpos_adrs, dtype=np.int32),
        joint_qvel_adrs=np.asarray(joint_qvel_adrs, dtype=np.int32),
        actuator_ids=np.asarray(actuator_ids, dtype=np.int32),
        ctrl_low=np.asarray(ctrl_low, dtype=np.float64),
        ctrl_high=np.asarray(ctrl_high, dtype=np.float64),
    )


IMU_UPRIGHT_Z_THRESHOLD = 0.5


def compute_imu_body_resting_z(
    model: mujoco.MjModel,
    obj_slice: ObjectSlice,
    data: mujoco.MjData | None = None,
) -> tuple[float, np.ndarray]:
    """Return resting ``(rot[2, 2], gravity_local)`` for ``obj_slice.imu_body_id``.

    ``rot[2, 2]`` is the dot product between the IMU body's local ``+Z`` axis and
    world ``+Z`` at rest (``+1.0`` = upright, ``0.0`` = 90° tilted, ``-1.0`` = inverted).
    """
    if data is None:
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
    rot_imu = data.xmat[obj_slice.imu_body_id].reshape(3, 3)
    if np.allclose(rot_imu, 0.0):
        mujoco.mj_kinematics(model, data)
        rot_imu = data.xmat[obj_slice.imu_body_id].reshape(3, 3)
    z_dot = float(rot_imu[2, 2])
    gravity_local = rot_imu.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return z_dot, gravity_local


def warn_on_inverted_imu_body(
    model: mujoco.MjModel,
    obj_slice: ObjectSlice,
    data: mujoco.MjData | None = None,
    *,
    min_z_dot: float = IMU_UPRIGHT_Z_THRESHOLD,
    stacklevel: int = 2,
) -> bool:
    """Emit a ``UserWarning`` if ``imu_body`` is upside-down or strongly tilted at rest.

    Checks ``rot[2, 2] < min_z_dot`` (default ``0.5``, i.e. >60° from world ``+Z``) for
    the configured ``imu_body`` link. Returns ``True`` if a warning was emitted.
    """
    z_dot, gravity_local = compute_imu_body_resting_z(model, obj_slice, data=data)
    if z_dot >= min_z_dot:
        return False

    body_label = obj_slice.spec.imu_body or "root_body"
    tilt_deg = math.degrees(math.acos(float(np.clip(z_dot, -1.0, 1.0))))
    orientation_desc = "inverted (upside-down)" if z_dot < -0.5 else "strongly tilted"
    z_disp = 0.0 if abs(z_dot) < 5e-4 else z_dot
    g_disp = [0.0 if abs(float(c)) < 5e-3 else float(c) for c in gravity_local]
    grav_str = f"[{g_disp[0]:+.2f}, {g_disp[1]:+.2f}, {g_disp[2]:+.2f}]"
    warnings.warn(
        f"[ItWalks] imu_body '{body_label}' for object '{obj_slice.spec.name}' is "
        f"{orientation_desc} at rest (rot[2, 2]={z_disp:+.3f}, {tilt_deg:.1f}° from world +Z; "
        f"resting gravity_local={grav_str}, expected ~[0, 0, -1]). "
        "Check the URDF joint/link <origin rpy=...> (e.g. a 180° Fusion 360 mate flip) "
        "or select an upright imu_body link in object.yaml.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return True


def build_single_object_model(spec: ObjectSpec) -> tuple[mujoco.MjModel, ObjectSlice]:
    """Compile a MuJoCo model containing one object in the standard ItWalks arena."""
    arena = mujoco.MjSpec.from_string(ARENA_XML)
    _add_start_dot(arena, "start_dot_0", y=0.0)
    _add_distance_markers(arena, max_x=30.0, width=8.0)

    prefix = "obj_"
    _attach_object_to_arena(arena, spec, prefix=prefix, lane_y=0.0, collision_layer=None)

    model = arena.compile()
    obj_slice = _extract_object_slice(model, spec, prefix=prefix, lane_y=0.0)
    if obj_slice.imu_body_id != obj_slice.root_body_id:
        warn_on_inverted_imu_body(model, obj_slice, stacklevel=3)
    return model, obj_slice


def build_race_model(
    specs: list[ObjectSpec],
    lane_spacing: float = 2.0,
    chaotic: bool = False,
) -> tuple[mujoco.MjModel, list[ObjectSlice]]:
    """Compile a multi-object race arena placing all specs side-by-side in parallel lanes."""
    if not specs:
        raise ValueError("build_race_model requires at least one ObjectSpec.")
    if not chaotic and len(specs) > 30:
        raise ValueError("Lane collision isolation supports up to 30 racers (use chaotic=True for more).")

    arena = mujoco.MjSpec.from_string(ARENA_XML)
    n = len(specs)
    total_width = max(8.0, (n + 1) * lane_spacing)
    _add_distance_markers(arena, max_x=40.0, width=total_width)

    prefixes_and_lanes: list[tuple[ObjectSpec, str, float]] = []
    for idx, spec in enumerate(specs):
        lane_y = (idx - (n - 1) / 2.0) * lane_spacing
        prefix = f"racer{idx}_"
        _add_start_dot(arena, f"start_dot_{idx}", y=lane_y)
        _attach_object_to_arena(
            arena,
            spec,
            prefix=prefix,
            lane_y=lane_y,
            collision_layer=None if chaotic else idx,
        )
        prefixes_and_lanes.append((spec, prefix, lane_y))

    model = arena.compile()
    slices = [
        _extract_object_slice(model, spec, prefix=prefix, lane_y=lane_y)
        for spec, prefix, lane_y in prefixes_and_lanes
    ]
    if any(sl.imu_body_id != sl.root_body_id for sl in slices):
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        for sl in slices:
            if sl.imu_body_id != sl.root_body_id:
                warn_on_inverted_imu_body(model, sl, data=data, stacklevel=3)
    return model, slices


def set_neutral_actuator_ctrl(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_slice: ObjectSlice,
) -> None:
    """Set actuator controls to hold current joint poses for position actuators (0 otherwise)."""
    for aid in obj_slice.actuator_ids:
        is_joint_position = (
            int(model.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_JOINT)
            and int(model.actuator_biastype[aid]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
            and float(model.actuator_biasprm[aid, 1]) != 0.0
        )
        if is_joint_position:
            jid = int(model.actuator_trnid[aid, 0])
            target = float(data.qpos[int(model.jnt_qposadr[jid])])
            if model.actuator_ctrllimited[aid]:
                lo = float(model.actuator_ctrlrange[aid, 0])
                hi = float(model.actuator_ctrlrange[aid, 1])
                target = float(np.clip(target, lo, hi))
            data.ctrl[aid] = target
        else:
            data.ctrl[aid] = 0.0


def describe_observation_layout(
    obs_mode: ObsMode,
    num_joints: int,
    act_dim: int,
) -> list[dict[str, int | str]]:
    """Return ordered field slices for a given observation mode."""
    mode = validate_obs_mode(obs_mode)
    fields: list[tuple[str, int]] = []
    if mode == "full":
        fields.extend(
            [
                ("z", 1),
                ("gravity_local", 3),
                ("lin_vel_local", 3),
                ("ang_vel_local", 3),
            ]
        )
    elif mode == "imu":
        fields.extend(
            [
                ("gravity_local", 3),
                ("ang_vel_local", 3),
            ]
        )
    fields.extend(
        [
            ("joint_pos", int(num_joints)),
            ("joint_vel", int(num_joints)),
            ("prev_action", int(act_dim)),
            ("phase_clock", 4),
        ]
    )
    layout: list[dict[str, int | str]] = []
    cursor = 0
    for name, size in fields:
        layout.append({"name": name, "start": cursor, "end": cursor + size, "size": size})
        cursor += size
    return layout


def compute_object_observation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_slice: ObjectSlice,
    prev_action: np.ndarray,
    obs_mode: ObsMode = "imu",
    phase_clock_hz: tuple[float, float] | None = None,
) -> np.ndarray:
    """Compute the standardized yaw-invariant RL observation vector for an object.

    Supported ``obs_mode`` values:
    - ``"full"``: ``[z, gravity_local, lin_vel_local, ang_vel_local, j_pos, j_vel, prev_action, phase_clock]``
    - ``"imu"``: ``[gravity_local, ang_vel_local, j_pos, j_vel, prev_action, phase_clock]``
    - ``"servo_only"``: ``[j_pos, j_vel, prev_action, phase_clock]``
    """
    mode = validate_obs_mode(obs_mode)
    f1, f2 = validate_phase_clock_hz(
        obj_slice.spec.phase_clock_hz if phase_clock_hz is None else phase_clock_hz
    )

    j_pos = data.qpos[obj_slice.joint_qpos_adrs]
    j_vel = np.clip(data.qvel[obj_slice.joint_qvel_adrs], -20.0, 20.0)

    # Multi-frequency phase clock (default 1.0 Hz & 2.5 Hz; configurable via phase_clock_hz)
    # lets deterministic policies sustain rhythmic shaking, rocking, and hopping gaits instead
    # of getting stuck at a static fixed point or relying on Gaussian exploration noise.
    t = float(data.time)
    phase_clock = np.array(
        [
            np.sin(2.0 * np.pi * f1 * t),
            np.cos(2.0 * np.pi * f1 * t),
            np.sin(2.0 * np.pi * f2 * t),
            np.cos(2.0 * np.pi * f2 * t),
        ],
        dtype=np.float64,
    )

    parts: list[np.ndarray] = []
    if mode in ("full", "imu"):
        qpos_root = data.qpos[obj_slice.root_qpos_adr : obj_slice.root_qpos_adr + 7]
        qvel_root = data.qvel[obj_slice.root_qvel_adr : obj_slice.root_qvel_adr + 6]

        rot_root: np.ndarray | None = None
        if mode == "full" or obj_slice.imu_body_id == obj_slice.root_body_id:
            mat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(mat, qpos_root[3:7])
            rot_root = mat.reshape(3, 3)

        if obj_slice.imu_body_id == obj_slice.root_body_id:
            assert rot_root is not None
            if mode == "full":
                # Keep subtree_com fresh in full mode so root z matches post-mj_step qpos
                # and stays consistent with non-root imu_body kinematics refreshes.
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
            # Projected gravity vector in root frame (encodes roll/pitch without world yaw).
            gravity_local = rot_root.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            # MuJoCo freejoint qvel[3:6] is already angular velocity in the root body (xmat) frame.
            ang_vel_local = qvel_root[3:6].copy()
        else:
            # Refresh kinematics & spatial velocities so xmat and cvel reflect post-mj_step
            # qpos/qvel (mj_step integrates state after its internal forward pass).
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_comVel(model, data)
            # Projected gravity and angular velocity in the configured imu_body's xmat frame.
            rot_imu = data.xmat[obj_slice.imu_body_id].reshape(3, 3)
            gravity_local = rot_imu.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            vel_world = np.zeros(6, dtype=np.float64)
            # flg_local=0 returns [ang_vel_world(3), lin_vel_world(3)] in the world-aligned frame
            # at the body origin; rotating by rot_imu.T transforms into the xmat body frame
            # (whereas flg_local=1 uses the inertial ximat frame, which can differ from xmat).
            mujoco.mj_objectVelocity(
                model,
                data,
                mujoco.mjtObj.mjOBJ_BODY,
                obj_slice.imu_body_id,
                vel_world,
                0,
            )
            ang_vel_local = rot_imu.T @ vel_world[:3]

        if mode == "full":
            assert rot_root is not None
            com = data.subtree_com[obj_slice.root_body_id]
            z = float(com[2])
            lin_vel_local = rot_root.T @ qvel_root[0:3]
            parts.extend(
                [
                    np.array([z], dtype=np.float64),
                    gravity_local,
                    lin_vel_local,
                    ang_vel_local,
                ]
            )
        else:
            parts.extend([gravity_local, ang_vel_local])

    parts.extend(
        [
            j_pos,
            j_vel,
            prev_action.astype(np.float64),
            phase_clock,
        ]
    )
    obs = np.concatenate(parts)
    return obs.astype(np.float32)


def map_normalized_action(obj_slice: ObjectSlice, action: np.ndarray) -> np.ndarray:
    """Map policy action in [-1, 1] into each actuator's [ctrl_low, ctrl_high] range."""
    clipped = np.clip(action, -1.0, 1.0)
    return 0.5 * (clipped + 1.0) * (obj_slice.ctrl_high - obj_slice.ctrl_low) + obj_slice.ctrl_low


def extract_ctrlrange(obj_slice: ObjectSlice) -> list[list[float]]:
    """Return each actuator's effective ``[ctrl_low, ctrl_high]`` pair as plain floats."""
    return [
        [float(lo), float(hi)]
        for lo, hi in zip(obj_slice.ctrl_low, obj_slice.ctrl_high, strict=True)
    ]


def extract_actuator_labels(model: mujoco.MjModel, obj_slice: ObjectSlice) -> list[str]:
    """Return human-readable joint/actuator labels aligned with ``obj_slice.actuator_ids``."""
    prefix = obj_slice.prefix
    labels: list[str] = []
    for idx, aid in enumerate(obj_slice.actuator_ids):
        aid_int = int(aid)
        if int(model.actuator_trntype[aid_int]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            jid = int(model.actuator_trnid[aid_int, 0])
            jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if jname:
                labels.append(jname.removeprefix(prefix))
                continue
        aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid_int)
        labels.append(aname.removeprefix(prefix) if aname else f"act_{idx}")
    return labels
