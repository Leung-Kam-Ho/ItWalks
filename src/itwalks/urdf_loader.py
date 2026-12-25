"""Load standard URDF files into MuJoCo MjSpec and scaffold new URDF objects."""

from __future__ import annotations

import math
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path, PureWindowsPath

import mujoco
import numpy as np
import yaml

from itwalks.registry import ActuatorConfig, ObjectSpec

_MUJOCO_STL_MAX_FACES = 200_000
_BINARY_STL_DTYPE = np.dtype(
    [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
)
_ACTUATABLE_URDF_JOINT_TYPES = frozenset({"revolute", "continuous", "prismatic"})
_ROTATIONAL_URDF_JOINT_TYPES = frozenset({"revolute", "continuous"})
_INTERNAL_JOINT_TYPES = frozenset(
    {
        int(mujoco.mjtJoint.mjJNT_HINGE),
        int(mujoco.mjtJoint.mjJNT_SLIDE),
    }
)
_ARENA_DT = 0.004  # Matches ARENA_XML <option timestep="0.004"/>.
_MAX_EXPLICIT_KV_RATIO = 0.25  # kv * dt / (I + armature) <= 0.25 for explicit actuator damping.
_MAX_EXPLICIT_KP_RATIO = 0.08  # kp * dt^2 / (I + armature) <= 0.08 for explicit stiffness.


def _round_decimal(value: float, digits: int = 4) -> float:
    """Round a scalar to fixed decimal places as a plain float, normalizing -0.0."""
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


def _round_sig(value: float, digits: int = 4) -> float:
    """Round a scalar to significant digits as a plain float, preserving 0.0."""
    val = float(value)
    if val == 0.0:
        return 0.0
    rounded = float(f"{val:.{digits}g}")
    return 0.0 if rounded == 0.0 else rounded


def _round_gain(value: float, digits: int = 4) -> float:
    """Round actuator gains to fixed decimals, falling back to sig figs for tiny non-zero values."""
    rounded = _round_decimal(value, digits)
    if rounded == 0.0 and value != 0.0:
        return _round_sig(value, digits)
    return rounded


def _floor_gain(value: float, digits: int = 4) -> float:
    """Floor a non-negative gain so stability caps remain strictly satisfied after YAML rounding."""
    val = float(value)
    if val <= 0.0:
        return 0.0
    scale = 10**digits
    floored = round(math.floor(val * scale) / scale, digits)
    if floored > 0.0:
        return 0.0 if floored == 0.0 else float(floored)
    exp = math.floor(math.log10(val))
    factor = 10 ** (digits - 1 - exp)
    sig_floored = float(f"{math.floor(val * factor) / factor:.{digits}g}")
    return 0.0 if sig_floored == 0.0 else sig_floored


def _parse_ascii_stl_vertices(raw: bytes) -> np.ndarray | None:
    """Parse an ASCII STL payload into an (N, 3) float32 triangle soup, or None if invalid."""
    if b"\x00" in raw:
        return None
    text = raw.decode("utf-8", errors="replace")

    coords: list[float] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0].lower() == "vertex":
            try:
                coords.extend((float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                return None

    if not coords or len(coords) % 9 != 0:
        return None
    return np.asarray(coords, dtype=np.float32).reshape(-1, 3)


def _deduplicate_triangle_soup(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate (3*F, 3) float32 vertices into flat (uservert, userface) arrays."""
    # Normalize -0.0 to +0.0 so identical coordinates hash to identical bytes.
    v_norm = np.ascontiguousarray(verts + np.float32(0.0), dtype=np.float32)
    v_void = v_norm.view(np.dtype((np.void, 12))).ravel()
    _, first_idx, inverse = np.unique(v_void, return_index=True, return_inverse=True)
    unique_verts = v_norm[first_idx]
    return unique_verts.ravel(), inverse.ravel().astype(np.int32)


def _inline_unsupported_stl_meshes(mj_spec: mujoco.MjSpec) -> None:
    """Inline STL meshes that MuJoCo's built-in stl_decoder rejects (>200k faces or ASCII STL)."""
    cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    meshdir = Path(mj_spec.meshdir) if mj_spec.meshdir else None

    for mesh in mj_spec.meshes:
        if not mesh.file:
            continue
        file_path = Path(mesh.file)
        if file_path.suffix.lower() != ".stl":
            continue
        if not file_path.is_absolute() and meshdir is not None:
            file_path = meshdir / file_path
        if not file_path.is_file():
            continue

        cached = cache.get(file_path)
        if cached is not None:
            mesh.file = ""
            mesh.uservert, mesh.userface = cached
            continue

        raw = file_path.read_bytes()
        is_binary = False
        n_faces = 0
        if len(raw) >= 84:
            n_faces = struct.unpack_from("<I", raw, 80)[0]
            is_binary = len(raw) == 84 + n_faces * _BINARY_STL_DTYPE.itemsize

        if is_binary and 1 <= n_faces <= _MUJOCO_STL_MAX_FACES:
            continue

        if is_binary and n_faces > _MUJOCO_STL_MAX_FACES:
            tris = np.frombuffer(raw, dtype=_BINARY_STL_DTYPE, offset=84, count=n_faces)
            verts = np.ascontiguousarray(tris["vertices"].reshape(-1, 3), dtype=np.float32)
        else:
            verts = _parse_ascii_stl_vertices(raw)
            if verts is None:
                continue

        uservert, userface = _deduplicate_triangle_soup(verts)
        cache[file_path] = (uservert, userface)
        mesh.file = ""
        mesh.uservert = uservert
        mesh.userface = userface


def _prepare_urdf_xml(urdf_text: str) -> str:
    """Ensure MuJoCo preserves URDF visual colors/geoms and balances inertias cleanly."""
    root = ET.fromstring(urdf_text)

    # Inject <mujoco><compiler .../></mujoco> if the URDF does not already define one.
    if root.find("mujoco") is None:
        mj_el = ET.Element("mujoco")
        ET.SubElement(
            mj_el,
            "compiler",
            {
                "balanceinertia": "true",
                "discardvisual": "false",
                "fusestatic": "false",
                "strippath": "false",
            },
        )
        root.insert(0, mj_el)

    # Map named top-level <material name="..."><color rgba="..."/></material>
    material_colors: dict[str, str] = {}
    for mat in root.findall("material"):
        mname = mat.attrib.get("name")
        col = mat.find("color")
        if mname and col is not None and "rgba" in col.attrib:
            material_colors[mname] = col.attrib["rgba"]

    # Collect per-link visual color so collision geoms can inherit nice colors if needed.
    # Also resolve inline visual materials cleanly.
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            mat = vis.find("material")
            if mat is not None and mat.find("color") is None:
                mname = mat.attrib.get("name")
                if mname and mname in material_colors:
                    ET.SubElement(mat, "color", {"rgba": material_colors[mname]})

    return ET.tostring(root, encoding="unicode")


def _extract_urdf_joint_info(urdf_text: str) -> dict[str, dict]:
    """Parse actuatable 1-DOF joint types and limits from a URDF string."""
    root = ET.fromstring(urdf_text)
    joints: dict[str, dict] = {}
    for jnt in root.findall("joint"):
        jname = jnt.attrib.get("name")
        jtype = jnt.attrib.get("type", "fixed")
        if not jname or jtype not in _ACTUATABLE_URDF_JOINT_TYPES:
            continue
        limit = jnt.find("limit")
        lower = float(limit.attrib["lower"]) if (limit is not None and "lower" in limit.attrib) else None
        upper = float(limit.attrib["upper"]) if (limit is not None and "upper" in limit.attrib) else None
        effort = float(limit.attrib["effort"]) if (limit is not None and "effort" in limit.attrib) else 25.0
        joints[jname] = {
            "type": jtype,
            "lower": lower,
            "upper": upper,
            "effort": effort if np.isfinite(effort) and effort > 0 else 5.0,
        }
    return joints


def _actuator_defaults(info: dict) -> dict:
    effort = float(info["effort"])
    # Reach the effort limit at a position error of 0.35 rad (or m for sliders).
    kp = effort / 0.35
    defaults = {"forcerange": [-effort, effort], "kv": _round_gain(0.05 * kp)}
    if info["type"] == "continuous":
        return dict(defaults, type="velocity", ctrlrange=[-10.0, 10.0])
    if info["lower"] is not None and info["upper"] is not None:
        defaults["ctrlrange"] = [float(info["lower"]), float(info["upper"])]
    return dict(defaults, type="position", kp=_round_gain(kp))


def _geom_bottom(model: mujoco.MjModel, data: mujoco.MjData, i: int) -> float:
    """Lowest world Z of a URDF collision shape in its current orientation."""
    z = data.geom_xpos[i, 2]
    vertical = data.geom_xmat[i, 6:9]
    size = model.geom_size[i]
    kind = model.geom_type[i]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[i]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        return z + np.min(vertices @ vertical)
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return z - size[0] * np.linalg.norm(vertical[:2]) - size[1] * abs(vertical[2])
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return z - size[0] - size[1] * abs(vertical[2])
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return z - size[0]
    return z - np.abs(vertical) @ size  # box


def parse_joint_offsets(entries: list[str] | None) -> dict[str, float]:
    """Parse repeatable CLI `--joint-offset NAME=RAD` strings into a dict of offsets."""
    offsets: dict[str, float] = {}
    for entry in entries or []:
        if "=" not in entry:
            raise ValueError(f"Invalid --joint-offset {entry!r}; expected NAME=RAD.")
        name, raw_val = entry.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid --joint-offset {entry!r}; joint name is empty.")
        try:
            value = float(raw_val.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid --joint-offset {entry!r}; value {raw_val!r} is not a float."
            ) from exc
        if not math.isfinite(value):
            raise ValueError(
                f"Invalid --joint-offset {entry!r}; value must be finite, got {value!r}."
            )
        offsets[name] = value
    return offsets


def _parse_urdf_vec3(
    text: str | None,
    default: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, float, float]:
    if not text or not text.strip():
        return default
    parts = [float(v) for v in text.strip().split()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 whitespace-separated floats, got {text!r}")
    return (parts[0], parts[1], parts[2])


def _format_urdf_vec3(vec: tuple[float, float, float]) -> str:
    formatted: list[str] = []
    for val in vec:
        clean = 0.0 if abs(val) < 1e-12 else float(val)
        text = f"{clean:.10f}".rstrip("0").rstrip(".")
        if text in {"", "-0"}:
            text = "0"
        formatted.append(text)
    return " ".join(formatted)


def _rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    """Convert URDF extrinsic XYZ (roll, pitch, yaw) radians to a 3x3 rotation matrix."""
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _axis_angle_to_matrix(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    """Convert an axis-angle rotation (radians) to a 3x3 rotation matrix via Rodrigues' formula."""
    vec = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        raise ValueError(f"Joint axis {axis!r} has zero length.")
    if abs(angle_rad) <= 1e-15:
        return np.eye(3, dtype=np.float64)
    ux, uy, uz = vec / norm
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    one_c = 1.0 - c
    k = np.array(
        [
            [0.0, -uz, uy],
            [uz, 0.0, -ux],
            [-uy, ux, 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + s * k + one_c * (k @ k)


def _matrix_to_rpy(rot: np.ndarray) -> tuple[float, float, float]:
    """Extract URDF extrinsic XYZ (roll, pitch, yaw) radians from a 3x3 rotation matrix."""
    sin_p = float(np.clip(-rot[2, 0], -1.0, 1.0))
    pitch = math.asin(sin_p)
    if abs(math.cos(pitch)) > 1e-9:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(float(-rot[0, 1]), float(rot[1, 1]))
    return (roll, pitch, yaw)


def _apply_joint_offsets(urdf_text: str, joint_offsets: dict[str, float]) -> str:
    """Bake neutral rotational joint offsets (rad) into `<joint><origin rpy>`."""
    if not joint_offsets:
        return urdf_text

    root = ET.fromstring(urdf_text)
    joint_elements: dict[str, ET.Element] = {}
    for jnt in root.findall("joint"):
        jname = jnt.attrib.get("name")
        if jname:
            joint_elements[jname] = jnt

    for jname, raw_offset in joint_offsets.items():
        offset = float(raw_offset)
        if not math.isfinite(offset):
            raise ValueError(f"Joint offset for {jname!r} must be finite, got {raw_offset!r}.")
        jnt_el = joint_elements.get(jname)
        if jnt_el is None:
            raise ValueError(
                f"Unknown joint {jname!r} in joint_offsets. "
                f"Available joints: {sorted(joint_elements)}"
            )
        jtype = jnt_el.attrib.get("type", "fixed")
        if jtype not in _ROTATIONAL_URDF_JOINT_TYPES:
            raise ValueError(
                f"Joint offset is only supported for revolute/continuous joints; "
                f"{jname!r} has type {jtype!r}."
            )

        axis_el = jnt_el.find("axis")
        axis = _parse_urdf_vec3(
            axis_el.attrib.get("xyz") if axis_el is not None else None,
            default=(1.0, 0.0, 0.0),
        )
        rot_offset = _axis_angle_to_matrix(axis, offset)

        origin_el = jnt_el.find("origin")
        if origin_el is None:
            origin_el = ET.Element("origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
            jnt_el.insert(0, origin_el)

        rpy = _parse_urdf_vec3(origin_el.attrib.get("rpy"))
        rot_new = _rpy_to_matrix(rpy) @ rot_offset
        origin_el.attrib["rpy"] = _format_urdf_vec3(_matrix_to_rpy(rot_new))

    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _validate_relative_asset_path(raw_path: str, source_dir: Path, label: str) -> Path:
    """Validate that a URDF asset path is relative and cannot traverse outside source_dir."""
    if "://" in raw_path:
        raise ValueError(
            f"Unsupported URI {label} {raw_path!r}: expected a relative path within {source_dir}."
        )
    normalized = raw_path.replace("\\", "/")
    rel_path = Path(normalized)
    if (
        rel_path.is_absolute()
        or PureWindowsPath(raw_path).is_absolute()
        or ".." in rel_path.parts
    ):
        raise ValueError(
            f"Refusing {label} {raw_path!r}: path must stay within {source_dir}."
        )
    return rel_path


def _collect_urdf_mesh_assets(urdf_text: str, source_dir: Path) -> list[tuple[Path, Path]]:
    """Collect deduplicated `(resolved_src_path, relative_dest_path)` pairs for URDF `<mesh>` assets."""
    source_root = source_dir.resolve()
    root = ET.fromstring(urdf_text)

    meshdir_rel = Path()
    strip_path = False
    mj_el = root.find("mujoco")
    if mj_el is not None:
        compiler_el = mj_el.find("compiler")
        if compiler_el is not None:
            raw_meshdir = compiler_el.attrib.get("meshdir", "").strip()
            if raw_meshdir:
                meshdir_rel = _validate_relative_asset_path(
                    raw_meshdir, source_root, label="compiler meshdir"
                )
                resolved_meshdir = (source_root / meshdir_rel).resolve()
                if not resolved_meshdir.is_relative_to(source_root):
                    raise ValueError(
                        f"Refusing compiler meshdir {raw_meshdir!r}: "
                        f"resolved path {resolved_meshdir} escapes {source_root}."
                    )
            strippath_attr = compiler_el.attrib.get("strippath")
            if strippath_attr is not None:
                strip_path = strippath_attr.strip().lower() == "true"
            else:
                strip_path = True

    assets: dict[Path, Path] = {}
    for mesh_el in root.findall(".//mesh"):
        raw_filename = mesh_el.attrib.get("filename", "").strip()
        if not raw_filename:
            continue
        mesh_rel = _validate_relative_asset_path(raw_filename, source_root, label="mesh path")
        logical_rel = meshdir_rel / (Path(mesh_rel.name) if strip_path else mesh_rel)
        if logical_rel in assets:
            continue
        src_mesh = (source_root / logical_rel).resolve()
        if not src_mesh.is_relative_to(source_root):
            raise ValueError(
                f"Refusing mesh path {raw_filename!r}: "
                f"resolved path {src_mesh} escapes {source_root}."
            )
        if not src_mesh.is_file():
            raise FileNotFoundError(f"Referenced mesh file not found: {source_root / logical_rel}")
        assets[logical_rel] = src_mesh

    return [(src_mesh, logical_rel) for logical_rel, src_mesh in assets.items()]


def _measure_urdf(path: Path, urdf_text: str | None = None) -> tuple[dict, dict[str, float]]:
    """Inspect the source next to its mesh assets before copying the URDF."""
    spec = ObjectSpec(
        name=path.stem,
        display_name=path.stem,
        caption="",
        format="urdf",
        model_path=path,
        model_xml=urdf_text,
    )
    model = load_object_mjspec(spec).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bottoms = [
        _geom_bottom(model, data, i)
        for i in range(model.ngeom)
        if model.geom_contype[i] or model.geom_conaffinity[i]
    ]
    # Measure raw link inertia at rest across internal hinge/slide DOFs only
    # (excluding free/ball root DOFs).
    joint_inertias: dict[str, float] = {}
    for jid in range(model.njnt):
        if int(model.jnt_type[jid]) not in _INTERNAL_JOINT_TYPES:
            continue
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jname:
            joint_inertias[jname] = float(model.dof_M0[int(model.jnt_dofadr[jid])])

    inertia = float(np.mean(list(joint_inertias.values()))) if joint_inertias else 0.0
    spawn_z = float(0.01 - min(bottoms)) if bottoms else 0.45
    camera_distance = max(0.6, 3.0 * float(model.stat.extent))
    measurements = {
        "spawn_z": _round_decimal(spawn_z),
        "camera_distance": _round_decimal(camera_distance),
        "joint_armature": _round_sig(0.1 * inertia),
        "joint_damping": _round_sig(2.0 * inertia),
    }
    return measurements, joint_inertias


def _stabilize_urdf_defaults(
    joint_inertias: dict[str, float],
    actuators: list[dict],
) -> tuple[float, float]:
    """Enforce arena-dt stability bounds on imported armature, damping, and explicit actuator kv.

    MuJoCo's ``implicitfast`` integrator integrates passive ``joint_damping`` and
    ``joint_armature`` implicitly, while actuator position stiffness (``-kp``) and
    damping (``-kv``) are explicit. For lightweight links driven by strong servos,
    this adds a physically realistic armature floor and shifts excess explicit ``kv``
    onto implicit ``joint_damping`` so ``kv * dt / (I + armature) <= 0.25``.
    """
    mean_inertia = float(np.mean(list(joint_inertias.values()))) if joint_inertias else 0.0
    armature = 0.1 * mean_inertia
    damping = 2.0 * mean_inertia

    for act in actuators:
        if act.get("type") != "position":
            continue
        j_inertia = joint_inertias.get(str(act["joint"]))
        if j_inertia is None:
            continue
        min_eff_inertia = (float(act["kp"]) * (_ARENA_DT**2)) / _MAX_EXPLICIT_KP_RATIO
        armature = max(armature, min_eff_inertia - j_inertia)

    armature = _round_sig(armature)

    excess_position_kvs: list[float] = []
    for act in actuators:
        j_inertia = joint_inertias.get(str(act["joint"]))
        if j_inertia is None:
            continue
        kv_max = _MAX_EXPLICIT_KV_RATIO * (j_inertia + armature) / _ARENA_DT
        raw_kv = float(act["kv"])
        if raw_kv > kv_max:
            capped_kv = _floor_gain(kv_max)
            if act.get("type") == "position":
                excess_position_kvs.append(raw_kv - capped_kv)
            act["kv"] = capped_kv

    if excess_position_kvs:
        damping += max(excess_position_kvs)
    damping = _round_sig(damping)
    return armature, damping


def _apply_actuators_and_physics(
    mj_spec: mujoco.MjSpec,
    spec: ObjectSpec,
    urdf_joints: dict[str, dict] | None = None,
) -> None:
    """Attach configured actuators and apply friction/damping tuning to an MjSpec."""
    existing_actuators = {a.target for a in mj_spec.actuators}

    # If no explicit actuators are listed for a URDF, auto-actuate all movable joints.
    actuators_to_add: list[ActuatorConfig] = list(spec.actuators)
    if not actuators_to_add and spec.format == "urdf" and urdf_joints:
        for jname, info in urdf_joints.items():
            actuators_to_add.append(ActuatorConfig(joint=jname, **_actuator_defaults(info)))

    joint_by_name = {j.name: j for j in mj_spec.joints}

    for j in mj_spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if spec.joint_damping is not None:
            damping_arr = np.asarray(j.damping)
            if damping_arr.ndim == 0:
                j.damping = max(float(damping_arr), spec.joint_damping)
            else:
                # MuJoCo 4.x exposes polynomial joint damping [linear, quadratic, cubic];
                # only floor the linear viscous term so nonlinear v^2/v^3 terms stay 0.
                j.damping[0] = max(float(damping_arr[0]), spec.joint_damping)
        if spec.joint_armature is not None:
            armature_arr = np.asarray(j.armature)
            if armature_arr.ndim == 0:
                j.armature = max(float(armature_arr), spec.joint_armature)
            else:
                j.armature[:] = np.maximum(armature_arr, spec.joint_armature)

    if spec.friction is not None:
        for geom in mj_spec.geoms:
            geom.friction[:] = spec.friction

    # Disable internal link-to-link self-collisions if requested (keeps floor contact:
    # arena floor has contype=1, conaffinity=0, so contype=0 / conaffinity=1 hits only the floor).
    if not spec.self_collision:
        for geom in mj_spec.geoms:
            if geom.contype == 0 and geom.conaffinity == 0:
                continue
            geom.contype = 0
            geom.conaffinity = 1

    # For URDFs with both <visual> (non-colliding) and <collision> geoms, hide collision
    # proxy boxes in MuJoCo geom group 3 so they never z-fight with crisp visual geometry.
    if spec.format == "urdf":
        for body in mj_spec.bodies:
            has_visual = any(g.contype == 0 and g.conaffinity == 0 for g in body.geoms)
            if has_visual:
                for g in body.geoms:
                    if g.contype != 0 or g.conaffinity != 0:
                        g.group = 3

    for act_cfg in actuators_to_add:
        if act_cfg.joint in existing_actuators:
            continue
        jnt = joint_by_name.get(act_cfg.joint)
        if jnt is None:
            raise ValueError(
                f"Actuator references unknown joint '{act_cfg.joint}' in object '{spec.name}'. "
                f"Available joints: {sorted(joint_by_name.keys())}"
            )

        if act_cfg.joint_range is not None:
            jnt.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            jnt.range[:] = [act_cfg.joint_range[0], act_cfg.joint_range[1]]

        act = mj_spec.add_actuator()
        act.name = f"act_{act_cfg.joint}"
        act.target = act_cfg.joint
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.forcelimited = True
        act.forcerange[:] = [act_cfg.forcerange[0], act_cfg.forcerange[1]]

        ctrlrange = act_cfg.ctrlrange
        if (
            ctrlrange is None
            and jnt.limited != mujoco.mjtLimited.mjLIMITED_FALSE
            and float(jnt.range[0]) < float(jnt.range[1])
        ):
            ctrlrange = (float(jnt.range[0]), float(jnt.range[1]))

        if act_cfg.type == "position":
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = act_cfg.kp
            act.biasprm[0] = 0.0
            act.biasprm[1] = -act_cfg.kp
            act.biasprm[2] = -act_cfg.kv
            if ctrlrange is not None:
                act.ctrllimited = True
                act.ctrlrange[:] = [ctrlrange[0], ctrlrange[1]]
            else:
                act.ctrllimited = True
                act.ctrlrange[:] = [-1.5, 1.5]
        elif act_cfg.type == "velocity":
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            act.gainprm[0] = act_cfg.kv
            act.biasprm[0] = 0.0
            act.biasprm[1] = 0.0
            act.biasprm[2] = -act_cfg.kv
            act.ctrllimited = True
            act.ctrlrange[:] = list(ctrlrange) if ctrlrange is not None else [-10.0, 10.0]
        else:  # motor
            act.dyntype = mujoco.mjtDyn.mjDYN_NONE
            act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            act.biastype = mujoco.mjtBias.mjBIAS_NONE
            act.gear[0] = act_cfg.gear
            act.ctrllimited = True
            act.ctrlrange[:] = list(ctrlrange) if ctrlrange is not None else [-1.0, 1.0]


def load_object_mjspec(spec: ObjectSpec) -> mujoco.MjSpec:
    """Load an ObjectSpec (URDF or MJCF) into a MuJoCo MjSpec ready to attach to an arena."""
    if spec.model_xml is not None:
        raw_text = spec.model_xml
        base_dir = spec.model_path.parent if spec.model_path is not None else None
    elif spec.model_path is not None:
        raw_text = spec.model_path.read_text(encoding="utf-8")
        base_dir = spec.model_path.parent
    else:
        raise ValueError(f"ObjectSpec '{spec.name}' has neither model_path nor model_xml.")

    if spec.format == "urdf":
        urdf_joints = _extract_urdf_joint_info(raw_text)
        prepared = _prepare_urdf_xml(raw_text)
        # Load from string; if assets/meshes exist next to the URDF, set meshdir.
        mj_spec = mujoco.MjSpec.from_string(prepared)
        if base_dir is not None:
            mj_spec.meshdir = str(base_dir / mj_spec.meshdir) if mj_spec.meshdir else str(base_dir)
        _inline_unsupported_stl_meshes(mj_spec)
        _apply_actuators_and_physics(mj_spec, spec, urdf_joints=urdf_joints)
        return mj_spec

    mj_spec = mujoco.MjSpec.from_string(raw_text)
    if base_dir is not None:
        mj_spec.meshdir = str(base_dir / mj_spec.meshdir) if mj_spec.meshdir else str(base_dir)
    _inline_unsupported_stl_meshes(mj_spec)
    _apply_actuators_and_physics(mj_spec, spec, urdf_joints=None)
    return mj_spec


def scaffold_urdf_object(
    urdf_path: Path,
    name: str,
    objects_dir: Path,
    *,
    joint_offsets: dict[str, float] | None = None,
) -> Path:
    """Import any external URDF into objects/<name>/ with an auto-generated object.yaml."""
    urdf_path = urdf_path.expanduser().resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    source_dir = urdf_path.parent
    raw_urdf_text = urdf_path.read_text(encoding="utf-8")
    mesh_assets = _collect_urdf_mesh_assets(raw_urdf_text, source_dir)
    urdf_text = (
        _apply_joint_offsets(raw_urdf_text, joint_offsets)
        if joint_offsets
        else raw_urdf_text
    )

    measurements, joint_inertias = _measure_urdf(urdf_path, urdf_text=urdf_text)
    dest_dir = objects_dir / name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_dir_resolved = dest_dir.resolve()

    for src_mesh, rel_path in mesh_assets:
        dest_mesh = dest_dir / rel_path
        dest_mesh_resolved = dest_mesh.resolve()
        if not dest_mesh_resolved.is_relative_to(dest_dir_resolved):
            raise ValueError(
                f"Refusing mesh destination {rel_path}: escapes {dest_dir_resolved}."
            )
        dest_mesh.parent.mkdir(parents=True, exist_ok=True)
        if src_mesh != dest_mesh_resolved:
            shutil.copy2(src_mesh, dest_mesh)

    dest_urdf = dest_dir / "model.urdf"
    if joint_offsets:
        dest_urdf.write_text(urdf_text, encoding="utf-8")
    elif urdf_path != dest_urdf.resolve():
        shutil.copy2(urdf_path, dest_urdf)

    joints = _extract_urdf_joint_info(urdf_text)

    actuators = [{"joint": jname, **_actuator_defaults(info)} for jname, info in joints.items()]
    armature, damping = _stabilize_urdf_defaults(joint_inertias, actuators)
    measurements["joint_armature"] = armature
    measurements["joint_damping"] = damping

    config = {
        "name": name,
        "display_name": name.replace("_", " ").title(),
        "caption": "imported from URDF and learning to walk",
        "model": "model.urdf",
        **measurements,
        "friction": [0.9, 0.02, 0.002],
        "self_collision": False,
        "obs_mode": "imu",
        "default_steps": 250000,
        "actuators": actuators,
    }
    (dest_dir / "object.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    return dest_dir
