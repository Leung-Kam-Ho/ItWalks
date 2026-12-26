"""Pre-flight CAD URDF audit: mass, STL density, 3D-print infill, joints, CoM, and IMU frame."""

from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from itwalks.registry import ObjectSpec, get_object_spec, load_object_from_dir
from itwalks.scene_builder import IMU_UPRIGHT_Z_THRESHOLD
from itwalks.urdf_loader import (
    _ACTUATABLE_URDF_JOINT_TYPES,
    _BINARY_STL_DTYPE,
    _parse_ascii_stl_vertices,
    _parse_urdf_vec3,
    _rpy_to_matrix,
)

__all__ = [
    "DEFAULT_FILAMENT_DENSITY_G_CM3",
    "DEFAULT_INFILL",
    "DEFAULT_NOZZLE_MM",
    "DEFAULT_STEEL_DENSITY_THRESHOLD_G_CM3",
    "ActuatedJointAudit",
    "ImuFrameAudit",
    "LinkAudit",
    "RigidGroupAudit",
    "UrdfInspectResult",
    "format_urdf_inspect_report",
    "inspect_urdf",
]

DEFAULT_INFILL = 0.15
DEFAULT_FILAMENT_DENSITY_G_CM3 = 1.24
DEFAULT_NOZZLE_MM = 0.40
DEFAULT_STEEL_DENSITY_THRESHOLD_G_CM3 = 5.0
_STL_CACHE_DTYPE = _BINARY_STL_DTYPE

ImuSource = Literal["cli", "object_yaml", "auto_detected", "root_link"]
ImuStatus = Literal["OK", "TILTED", "INVERTED"]


@dataclass
class LinkAudit:
    """Mass, geometry volume/area, density, and 3D-print slicer estimate for one URDF link."""

    name: str
    rigid_group: str
    mass_kg: float
    mass_g: float
    volume_cm3: float | None
    surface_area_cm2: float | None
    mean_wall_thickness_mm: float | None
    inferred_density_g_cm3: float | None
    suspicious_steel: bool
    print_mass_2p_g: float | None
    print_mass_3p_g: float | None
    effective_density_2p_g_cm3: float | None
    effective_density_3p_g_cm3: float | None
    com_world_m: list[float]
    geometry_kind: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class RigidGroupAudit:
    """Aggregated audit for a rigid body formed by links welded via ``fixed`` joints."""

    name: str
    parent_joint: str | None
    links: list[str]
    mass_kg: float
    mass_g: float
    mass_share_pct: float
    volume_cm3: float | None
    surface_area_cm2: float | None
    inferred_density_g_cm3: float | None
    print_mass_2p_g: float | None
    print_mass_3p_g: float | None
    com_world_m: list[float]
    com_above_floor_m: list[float] | None
    suspicious_links: list[str] = field(default_factory=list)


@dataclass
class ActuatedJointAudit:
    """World kinematics, pivot-to-pivot segment lengths, and limits for an actuated joint."""

    name: str
    joint_type: str
    parent_link: str
    child_link: str
    parent_actuated_joint: str | None
    world_pos_m: list[float]
    z_above_floor_m: float | None
    world_axis: list[float]
    lower: float | None
    upper: float | None
    effort: float | None
    velocity: float | None
    ctrlrange: list[float] | None
    segment_length_from_parent_m: float | None
    planar_segment_length_from_parent_m: float | None


@dataclass
class ImuFrameAudit:
    """Orientation audit for the configured or detected IMU link frame at ``q = 0``."""

    link_name: str
    source: ImuSource
    world_pos_m: list[float]
    rot_z_dot: float
    tilt_deg: float
    gravity_local: list[float]
    status: ImuStatus
    ok: bool
    message: str


@dataclass
class UrdfInspectResult:
    """Complete pre-flight CAD URDF hardware audit report."""

    source_name: str
    robot_name: str
    urdf_path: str
    infill: float
    filament_density_g_cm3: float
    nozzle_mm: float
    steel_threshold_g_cm3: float
    total_mass_kg: float
    total_mass_g: float
    total_volume_cm3: float | None
    total_surface_area_cm2: float | None
    total_print_mass_2p_g: float | None
    total_print_mass_3p_g: float | None
    standing_com_urdf_m: list[float]
    standing_com_above_floor_m: list[float] | None
    min_z_m: float | None
    max_z_m: float | None
    height_m: float | None
    links: list[LinkAudit]
    rigid_groups: list[RigidGroupAudit]
    actuated_joints: list[ActuatedJointAudit]
    imu_audit: ImuFrameAudit
    suspicious_steel_links: list[str]
    warnings: list[str]
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the inspection result into JSON-safe Python primitives."""
        return asdict(self)


@dataclass(frozen=True)
class _ParsedJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float | None
    upper: float | None
    effort: float | None
    velocity: float | None


def _clean_zero(value: float, eps: float = 1e-12) -> float:
    return 0.0 if abs(value) < eps else float(value)


def _transform_matrix(
    xyz: tuple[float, float, float], rpy: tuple[float, float, float]
) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _rpy_to_matrix(rpy)
    mat[:3, 3] = xyz
    return mat


def _resolve_inspect_target(
    target: str | Path,
    *,
    action: str | None = None,
) -> tuple[str, Path, ObjectSpec | None]:
    """Resolve a registered URDF object name (and optional action) or direct ``.urdf`` path."""
    candidate = Path(target).expanduser()
    if candidate.is_file():
        resolved = candidate.resolve()
        spec: ObjectSpec | None = None
        sibling_yaml = resolved.parent / "object.yaml"
        if sibling_yaml.is_file():
            if action is not None:
                loaded = load_object_from_dir(resolved.parent, action=action)
                if loaded.model_path is not None and loaded.model_path.resolve() == resolved:
                    spec = loaded
                else:
                    raise ValueError(
                        f"URDF file {resolved} does not match the model configured in {sibling_yaml}."
                    )
            else:
                try:
                    loaded = load_object_from_dir(resolved.parent)
                except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
                    loaded = None
                if (
                    loaded is not None
                    and loaded.model_path is not None
                    and loaded.model_path.resolve() == resolved
                ):
                    spec = loaded
        elif action is not None:
            raise ValueError(
                f"Cannot resolve --action {action!r} for standalone URDF {resolved} without a sibling object.yaml."
            )
        source_name = spec.name if spec is not None else resolved.stem
        return source_name, resolved, spec

    target_str = str(target)
    if target_str.lower().endswith(".urdf") or "/" in target_str or "\\" in target_str:
        raise FileNotFoundError(f"URDF file not found: {target}")

    spec = get_object_spec(target_str, action=action)
    if spec.format != "urdf" or spec.model_path is None:
        raise ValueError(
            f"Object {spec.name!r} uses format {spec.format!r}; "
            "inspect-urdf supports URDF models only."
        )
    return spec.name, spec.model_path.resolve(), spec


def _parse_compiler_mesh_settings(root: ET.Element) -> tuple[Path, bool]:
    """Read optional ``<mujoco><compiler meshdir=... strippath=.../>`` settings."""
    meshdir_rel = Path()
    strip_path = False
    mj_el = root.find("mujoco")
    if mj_el is not None:
        compiler_el = mj_el.find("compiler")
        if compiler_el is not None:
            raw_meshdir = compiler_el.attrib.get("meshdir", "").strip()
            if raw_meshdir:
                meshdir_rel = Path(raw_meshdir.replace("\\", "/"))
            strippath_attr = compiler_el.attrib.get("strippath")
            if strippath_attr is not None:
                strip_path = strippath_attr.strip().lower() == "true"
            else:
                strip_path = True
    return meshdir_rel, strip_path


def _resolve_mesh_path(
    raw_filename: str,
    urdf_dir: Path,
    meshdir_rel: Path,
    strip_path: bool,
) -> Path | None:
    """Resolve a URDF ``<mesh filename=...>`` relative to the URDF directory."""
    cleaned = raw_filename.strip()
    if not cleaned:
        return None
    if cleaned.startswith("file://"):
        return Path(cleaned.removeprefix("file://"))
    if "://" in cleaned:
        return None
    rel = Path(cleaned.replace("\\", "/"))
    if rel.is_absolute():
        return rel
    logical = meshdir_rel / (Path(rel.name) if strip_path else rel)
    candidate = (urdf_dir / logical).resolve()
    if candidate.is_file():
        return candidate
    fallback = (urdf_dir / rel).resolve()
    if fallback.is_file():
        return fallback
    return candidate


def _load_stl_triangles(
    path: Path,
    cache: dict[Path, np.ndarray | None],
) -> np.ndarray | None:
    """Load binary or ASCII STL triangles as an ``(F, 3, 3)`` float64 array."""
    if path in cache:
        return cache[path]
    if not path.is_file() or path.suffix.lower() != ".stl":
        cache[path] = None
        return None

    raw = path.read_bytes()
    tris: np.ndarray | None = None
    if len(raw) >= 84:
        n_faces = struct.unpack_from("<I", raw, 80)[0]
        if len(raw) == 84 + n_faces * _STL_CACHE_DTYPE.itemsize:
            if n_faces > 0:
                parsed = np.frombuffer(raw, dtype=_STL_CACHE_DTYPE, offset=84, count=n_faces)
                tris = np.asarray(parsed["vertices"], dtype=np.float64)
            else:
                tris = np.zeros((0, 3, 3), dtype=np.float64)

    if tris is None:
        verts = _parse_ascii_stl_vertices(raw)
        if verts is not None and len(verts) > 0:
            tris = np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)

    cache[path] = tris
    return tris


def _stl_volume_and_area(
    tris: np.ndarray,
    scale: tuple[float, float, float],
) -> tuple[float, float, np.ndarray]:
    """Compute exact volume (m³), surface area (m²), and scaled ``(F, 3, 3)`` triangles."""
    scale_arr = np.asarray(scale, dtype=np.float64)
    scaled = tris * scale_arr[None, None, :]
    if len(scaled) == 0:
        return 0.0, 0.0, scaled

    v0 = scaled[:, 0, :]
    v1 = scaled[:, 1, :]
    v2 = scaled[:, 2, :]

    # Shift vertices by an anchor point before divergence-theorem summation for stability.
    anchor = v0[0]
    v0s = v0 - anchor
    v1s = v1 - anchor
    v2s = v2 - anchor
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0s, np.cross(v1s, v2s))) / 6.0)
    volume_m3 = abs(signed_vol)

    cross_edges = np.cross(v1 - v0, v2 - v0)
    area_m2 = float(0.5 * np.sum(np.linalg.norm(cross_edges, axis=1)))
    return volume_m3, area_m2, scaled


def _slicer_estimate(
    volume_cm3: float,
    mean_wall_thickness_mm: float | None,
    *,
    perimeters: int,
    nozzle_mm: float,
    infill: float,
    filament_density_g_cm3: float,
) -> tuple[float, float]:
    """Estimate 3D-printed mass (g) and effective density (g/cm³) from shell + infill.

    Uses exact mean wall thickness ``h = 2V/A``. A part with ``perimeters`` shells of width
    ``nozzle_mm`` has single-side wall thickness ``t = perimeters * nozzle_mm`` and opposing
    walls of combined thickness ``2t``; its shell volume fraction is
    ``f_shell = min(1, 2t / h) = min(1, A * t / V)``.
    """
    if mean_wall_thickness_mm is None or mean_wall_thickness_mm <= 0.0:
        f_shell = 1.0
    else:
        shell_thickness_mm = float(perimeters) * nozzle_mm
        f_shell = min(1.0, (2.0 * shell_thickness_mm) / mean_wall_thickness_mm)
    effective_fill = f_shell + (1.0 - f_shell) * infill
    effective_density = filament_density_g_cm3 * effective_fill
    mass_g = volume_cm3 * effective_density
    return mass_g, effective_density


def _measure_link_geometry(
    link_el: ET.Element,
    link_world_tf: np.ndarray,
    urdf_dir: Path,
    meshdir_rel: Path,
    strip_path: bool,
    stl_cache: dict[Path, np.ndarray | None],
) -> tuple[float | None, float | None, float | None, float | None, str, list[str]]:
    """Measure link volume (m³), surface area (m²), world Z bounds (m), kind, and warnings."""
    geom_elems = link_el.findall("visual")
    if not geom_elems:
        geom_elems = link_el.findall("collision")
    if not geom_elems:
        return None, None, None, None, "none", []

    total_vol_m3 = 0.0
    total_area_m2 = 0.0
    measured_any = False
    min_z = float("inf")
    max_z = float("-inf")
    kinds: set[str] = set()
    link_warnings: list[str] = []

    for elem in geom_elems:
        geom_el = elem.find("geometry")
        if geom_el is None or len(geom_el) == 0:
            continue
        shape_el = geom_el[0]
        tag = shape_el.tag

        origin_el = elem.find("origin")
        g_xyz = _parse_urdf_vec3(origin_el.attrib.get("xyz") if origin_el is not None else None)
        g_rpy = _parse_urdf_vec3(origin_el.attrib.get("rpy") if origin_el is not None else None)
        world_tf = link_world_tf @ _transform_matrix(g_xyz, g_rpy)
        rot_w = world_tf[:3, :3]
        pos_w = world_tf[:3, 3]
        vertical = rot_w[2, :]

        if tag == "mesh":
            raw_fn = shape_el.attrib.get("filename", "")
            scale = _parse_urdf_vec3(shape_el.attrib.get("scale"), default=(1.0, 1.0, 1.0))
            mesh_path = _resolve_mesh_path(raw_fn, urdf_dir, meshdir_rel, strip_path)
            if mesh_path is None:
                kinds.add("missing")
                link_warnings.append(f"unsupported mesh URI {raw_fn!r}")
                continue
            tris = _load_stl_triangles(mesh_path, stl_cache)
            if tris is None:
                kinds.add("missing")
                if not mesh_path.is_file():
                    link_warnings.append(f"missing mesh file {raw_fn!r}")
                else:
                    link_warnings.append(f"unsupported or unreadable mesh {raw_fn!r}")
                continue
            vol_m3, area_m2, scaled = _stl_volume_and_area(tris, scale)
            total_vol_m3 += vol_m3
            total_area_m2 += area_m2
            measured_any = True
            kinds.add("stl")
            if len(scaled) > 0:
                verts = scaled.reshape(-1, 3)
                z_vals = verts @ vertical + pos_w[2]
                min_z = min(min_z, float(z_vals.min()))
                max_z = max(max_z, float(z_vals.max()))
        elif tag == "box":
            sx, sy, sz = _parse_urdf_vec3(shape_el.attrib.get("size"))
            if sx > 0.0 and sy > 0.0 and sz > 0.0:
                total_vol_m3 += sx * sy * sz
                total_area_m2 += 2.0 * (sx * sy + sy * sz + sz * sx)
                measured_any = True
                kinds.add("primitive")
                dz = (
                    abs(float(vertical[0])) * (0.5 * sx)
                    + abs(float(vertical[1])) * (0.5 * sy)
                    + abs(float(vertical[2])) * (0.5 * sz)
                )
                min_z = min(min_z, float(pos_w[2] - dz))
                max_z = max(max_z, float(pos_w[2] + dz))
        elif tag == "cylinder":
            radius = float(shape_el.attrib.get("radius", "0"))
            length = float(shape_el.attrib.get("length", "0"))
            if radius > 0.0 and length > 0.0:
                total_vol_m3 += math.pi * (radius**2) * length
                total_area_m2 += 2.0 * math.pi * radius * (radius + length)
                measured_any = True
                kinds.add("primitive")
                dz = radius * math.hypot(float(vertical[0]), float(vertical[1])) + (
                    0.5 * length
                ) * abs(float(vertical[2]))
                min_z = min(min_z, float(pos_w[2] - dz))
                max_z = max(max_z, float(pos_w[2] + dz))
        elif tag == "sphere":
            radius = float(shape_el.attrib.get("radius", "0"))
            if radius > 0.0:
                total_vol_m3 += (4.0 / 3.0) * math.pi * (radius**3)
                total_area_m2 += 4.0 * math.pi * (radius**2)
                measured_any = True
                kinds.add("primitive")
                min_z = min(min_z, float(pos_w[2] - radius))
                max_z = max(max_z, float(pos_w[2] + radius))
        else:
            link_warnings.append(f"unsupported geometry <{tag}>")

    if not kinds:
        geom_kind = "none"
    elif len(kinds) == 1:
        geom_kind = next(iter(kinds))
    else:
        geom_kind = "mixed"

    if not measured_any:
        return None, None, None, None, geom_kind, link_warnings

    z_lo = min_z if math.isfinite(min_z) else None
    z_hi = max_z if math.isfinite(max_z) else None
    return total_vol_m3, total_area_m2, z_lo, z_hi, geom_kind, link_warnings


def _parse_optional_float(attrib: dict[str, str], key: str) -> float | None:
    if key not in attrib:
        return None
    val = float(attrib[key])
    return val if math.isfinite(val) else None


def _select_imu_link(
    link_names: list[str],
    root_links: list[str],
    *,
    cli_imu_body: str | None,
    spec: ObjectSpec | None,
) -> tuple[str, ImuSource]:
    """Select which link frame to audit as the IMU mount."""
    link_set = set(link_names)
    if cli_imu_body is not None:
        cleaned = cli_imu_body.strip()
        if cleaned not in link_set:
            raise ValueError(
                f"Unknown --imu-body link {cleaned!r}. "
                f"Available links: {', '.join(link_names)}"
            )
        return cleaned, "cli"

    if spec is not None and spec.imu_body is not None:
        if spec.imu_body not in link_set:
            raise ValueError(
                f"Configured imu_body {spec.imu_body!r} in object.yaml not found in URDF. "
                f"Available links: {', '.join(link_names)}"
            )
        return spec.imu_body, "object_yaml"

    # For standalone URDFs without object.yaml, auto-detect a link containing "imu".
    if spec is None:
        imu_candidates = [name for name in link_names if "imu" in name.lower()]
        if imu_candidates:
            return imu_candidates[0], "auto_detected"

    return (root_links[0] if root_links else link_names[0]), "root_link"


def inspect_urdf(
    target: str | Path,
    *,
    infill: float = DEFAULT_INFILL,
    filament_density_g_cm3: float = DEFAULT_FILAMENT_DENSITY_G_CM3,
    nozzle_mm: float = DEFAULT_NOZZLE_MM,
    steel_threshold_g_cm3: float = DEFAULT_STEEL_DENSITY_THRESHOLD_G_CM3,
    imu_body: str | None = None,
) -> UrdfInspectResult:
    """Run a pre-flight CAD hardware audit on a URDF file or registered URDF object.

    Args:
        target: Registered URDF object name (e.g. ``real_desk_lamp``) or path to a ``.urdf`` file.
        infill: 3D-print infill fraction in ``[0.0, 1.0]`` (default ``0.15``).
        filament_density_g_cm3: Solid filament density in ``g/cm³`` (default ``1.24`` for PLA).
        nozzle_mm: Extrusion line width in mm for 2–3 perimeter shell calculation (default ``0.4``).
        steel_threshold_g_cm3: Inferred density threshold (``g/cm³``) above which links are
            flagged as suspicious steel-default CAD parts (default ``5.0``).
        imu_body: Optional link name override for the IMU frame orientation check.
    """
    if not math.isfinite(infill) or not (0.0 <= infill <= 1.0):
        raise ValueError(f"infill must be within [0.0, 1.0], got {infill!r}.")
    if not math.isfinite(filament_density_g_cm3) or filament_density_g_cm3 <= 0.0:
        raise ValueError(
            f"filament_density_g_cm3 must be positive and finite, got {filament_density_g_cm3!r}."
        )
    if not math.isfinite(nozzle_mm) or nozzle_mm <= 0.0:
        raise ValueError(f"nozzle_mm must be positive and finite, got {nozzle_mm!r}.")
    if not math.isfinite(steel_threshold_g_cm3) or steel_threshold_g_cm3 <= 0.0:
        raise ValueError(
            f"steel_threshold_g_cm3 must be positive and finite, got {steel_threshold_g_cm3!r}."
        )

    source_name, urdf_path, spec = _resolve_inspect_target(target)
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root tag in {urdf_path}, found <{root.tag}>.")

    robot_name = root.attrib.get("name") or urdf_path.stem
    meshdir_rel, strip_path = _parse_compiler_mesh_settings(root)

    link_elements: dict[str, ET.Element] = {}
    link_order: list[str] = []
    link_mass_kg: dict[str, float] = {}
    link_com_local: dict[str, np.ndarray] = {}

    for link_el in root.findall("link"):
        lname = link_el.attrib["name"]
        link_elements[lname] = link_el
        link_order.append(lname)
        inertial_el = link_el.find("inertial")
        mass_val = 0.0
        com_xyz = (0.0, 0.0, 0.0)
        if inertial_el is not None:
            mass_el = inertial_el.find("mass")
            if mass_el is not None and "value" in mass_el.attrib:
                mass_val = float(mass_el.attrib["value"])
            orig_el = inertial_el.find("origin")
            if orig_el is not None:
                com_xyz = _parse_urdf_vec3(orig_el.attrib.get("xyz"))
        link_mass_kg[lname] = mass_val
        link_com_local[lname] = np.asarray(com_xyz, dtype=np.float64)

    if not link_order:
        raise ValueError(f"URDF {urdf_path} defines no <link> elements.")

    joints: list[_ParsedJoint] = []
    children_by_parent: dict[str, list[_ParsedJoint]] = {}
    parent_joint_by_child: dict[str, _ParsedJoint] = {}

    for jnt_el in root.findall("joint"):
        parent_el = jnt_el.find("parent")
        child_el = jnt_el.find("child")
        if parent_el is None or child_el is None:
            continue
        origin_el = jnt_el.find("origin")
        axis_el = jnt_el.find("axis")
        limit_el = jnt_el.find("limit")
        parsed = _ParsedJoint(
            name=jnt_el.attrib["name"],
            joint_type=jnt_el.attrib.get("type", "fixed"),
            parent=parent_el.attrib["link"],
            child=child_el.attrib["link"],
            xyz=_parse_urdf_vec3(origin_el.attrib.get("xyz") if origin_el is not None else None),
            rpy=_parse_urdf_vec3(origin_el.attrib.get("rpy") if origin_el is not None else None),
            axis=_parse_urdf_vec3(
                axis_el.attrib.get("xyz") if axis_el is not None else None,
                default=(1.0, 0.0, 0.0),
            ),
            lower=_parse_optional_float(limit_el.attrib, "lower") if limit_el is not None else None,
            upper=_parse_optional_float(limit_el.attrib, "upper") if limit_el is not None else None,
            effort=(
                _parse_optional_float(limit_el.attrib, "effort") if limit_el is not None else None
            ),
            velocity=(
                _parse_optional_float(limit_el.attrib, "velocity") if limit_el is not None else None
            ),
        )
        joints.append(parsed)
        children_by_parent.setdefault(parsed.parent, []).append(parsed)
        parent_joint_by_child[parsed.child] = parsed

    root_links = [name for name in link_order if name not in parent_joint_by_child]
    if not root_links:
        root_links = [link_order[0]]

    # Forward kinematics at q = 0 in the URDF root frame.
    world_tf: dict[str, np.ndarray] = {}
    visited: set[str] = set()

    def _walk_fk(lname: str, tf_world: np.ndarray) -> None:
        if lname in visited:
            return
        visited.add(lname)
        world_tf[lname] = tf_world
        for jnt in children_by_parent.get(lname, []):
            _walk_fk(jnt.child, tf_world @ _transform_matrix(jnt.xyz, jnt.rpy))

    for rlink in root_links:
        _walk_fk(rlink, np.eye(4, dtype=np.float64))
    for lname in link_order:
        world_tf.setdefault(lname, np.eye(4, dtype=np.float64))

    # Partition links into rigid groups welded by `fixed` joints.
    rigid_group_specs: list[tuple[str, str | None, list[str]]] = []
    link_to_group: dict[str, str] = {}

    def _collect_fixed_group(group_root: str, incoming_joint: str | None) -> None:
        if group_root in link_to_group:
            return
        members: list[str] = []
        stack = [group_root]
        while stack:
            curr = stack.pop(0)
            if curr in link_to_group:
                continue
            link_to_group[curr] = group_root
            members.append(curr)
            for jnt in children_by_parent.get(curr, []):
                if jnt.joint_type == "fixed" and jnt.child in link_elements:
                    stack.append(jnt.child)
        rigid_group_specs.append((group_root, incoming_joint, members))

    for rlink in root_links:
        _collect_fixed_group(rlink, None)
    for jnt in joints:
        if jnt.joint_type != "fixed" and jnt.child in link_elements:
            _collect_fixed_group(jnt.child, jnt.name)
    for lname in link_order:
        if lname not in link_to_group:
            _collect_fixed_group(lname, None)

    # Measure every link's STL / primitive geometry, density, and slicer mass estimates.
    stl_cache: dict[Path, np.ndarray | None] = {}
    link_audits: list[LinkAudit] = []
    link_audit_by_name: dict[str, LinkAudit] = {}
    global_min_z = float("inf")
    global_max_z = float("-inf")
    global_warnings: list[str] = []

    for lname in link_order:
        tf_w = world_tf[lname]
        vol_m3, area_m2, z_lo, z_hi, geom_kind, lwarns = _measure_link_geometry(
            link_elements[lname],
            tf_w,
            urdf_path.parent,
            meshdir_rel,
            strip_path,
            stl_cache,
        )
        if z_lo is not None:
            global_min_z = min(global_min_z, z_lo)
        if z_hi is not None:
            global_max_z = max(global_max_z, z_hi)

        mass_kg = link_mass_kg[lname]
        mass_g = mass_kg * 1000.0
        vol_cm3 = vol_m3 * 1e6 if vol_m3 is not None else None
        area_cm2 = area_m2 * 1e4 if area_m2 is not None else None
        h_mm: float | None = None
        if vol_m3 is not None and area_m2 is not None and area_m2 > 0.0 and vol_m3 > 0.0:
            h_mm = (2.0 * vol_m3 / area_m2) * 1000.0

        inferred_rho: float | None = None
        if vol_cm3 is not None and vol_cm3 > 0.0:
            inferred_rho = mass_g / vol_cm3

        suspicious_steel = (
            inferred_rho is not None and inferred_rho > steel_threshold_g_cm3
        )

        print_2p_g: float | None = None
        print_3p_g: float | None = None
        eff_rho_2p: float | None = None
        eff_rho_3p: float | None = None
        if vol_cm3 is not None and vol_cm3 > 0.0:
            print_2p_g, eff_rho_2p = _slicer_estimate(
                vol_cm3,
                h_mm,
                perimeters=2,
                nozzle_mm=nozzle_mm,
                infill=infill,
                filament_density_g_cm3=filament_density_g_cm3,
            )
            print_3p_g, eff_rho_3p = _slicer_estimate(
                vol_cm3,
                h_mm,
                perimeters=3,
                nozzle_mm=nozzle_mm,
                infill=infill,
                filament_density_g_cm3=filament_density_g_cm3,
            )

        com_w = tf_w[:3, :3] @ link_com_local[lname] + tf_w[:3, 3]
        com_w_list = [_clean_zero(float(c)) for c in com_w]

        audit = LinkAudit(
            name=lname,
            rigid_group=link_to_group[lname],
            mass_kg=mass_kg,
            mass_g=mass_g,
            volume_cm3=vol_cm3,
            surface_area_cm2=area_cm2,
            mean_wall_thickness_mm=h_mm,
            inferred_density_g_cm3=inferred_rho,
            suspicious_steel=suspicious_steel,
            print_mass_2p_g=print_2p_g,
            print_mass_3p_g=print_3p_g,
            effective_density_2p_g_cm3=eff_rho_2p,
            effective_density_3p_g_cm3=eff_rho_3p,
            com_world_m=com_w_list,
            geometry_kind=geom_kind,
            warnings=lwarns,
        )
        link_audits.append(audit)
        link_audit_by_name[lname] = audit
        for w in lwarns:
            global_warnings.append(f"Link '{lname}': {w}")

    min_z_m = global_min_z if math.isfinite(global_min_z) else None
    max_z_m = global_max_z if math.isfinite(global_max_z) else None
    height_m = (max_z_m - min_z_m) if (min_z_m is not None and max_z_m is not None) else None

    total_mass_kg = sum(item.mass_kg for item in link_audits)
    total_mass_g = total_mass_kg * 1000.0

    if total_mass_kg > 0.0:
        com_accum = np.zeros(3, dtype=np.float64)
        for item in link_audits:
            com_accum += item.mass_kg * np.asarray(item.com_world_m, dtype=np.float64)
        standing_com_urdf = com_accum / total_mass_kg
    else:
        standing_com_urdf = np.zeros(3, dtype=np.float64)
        global_warnings.append("Total URDF mass is 0.0 kg; CoM is undefined.")

    standing_com_urdf_m = [_clean_zero(float(c)) for c in standing_com_urdf]
    standing_com_above_floor_m = (
        [
            standing_com_urdf_m[0],
            standing_com_urdf_m[1],
            _clean_zero(standing_com_urdf_m[2] - min_z_m),
        ]
        if min_z_m is not None
        else None
    )

    # Aggregate rigid groups.
    rigid_groups: list[RigidGroupAudit] = []
    for group_root, incoming_joint, members in rigid_group_specs:
        member_audits = [link_audit_by_name[m] for m in members]
        g_mass_kg = sum(m.mass_kg for m in member_audits)
        g_mass_g = g_mass_kg * 1000.0
        g_share = (100.0 * g_mass_kg / total_mass_kg) if total_mass_kg > 0.0 else 0.0

        vols = [m.volume_cm3 for m in member_audits if m.volume_cm3 is not None]
        areas = [m.surface_area_cm2 for m in member_audits if m.surface_area_cm2 is not None]
        p2s = [m.print_mass_2p_g for m in member_audits if m.print_mass_2p_g is not None]
        p3s = [m.print_mass_3p_g for m in member_audits if m.print_mass_3p_g is not None]

        g_vol = sum(vols) if vols else None
        g_area = sum(areas) if areas else None
        g_rho = (g_mass_g / g_vol) if (g_vol is not None and g_vol > 0.0) else None
        g_p2 = sum(p2s) if p2s else None
        g_p3 = sum(p3s) if p3s else None

        if g_mass_kg > 0.0:
            g_com = (
                sum(
                    m.mass_kg * np.asarray(m.com_world_m, dtype=np.float64)
                    for m in member_audits
                )
                / g_mass_kg
            )
        else:
            g_com = world_tf[group_root][:3, 3]
        g_com_list = [_clean_zero(float(c)) for c in g_com]
        g_com_floor = (
            [g_com_list[0], g_com_list[1], _clean_zero(g_com_list[2] - min_z_m)]
            if min_z_m is not None
            else None
        )

        rigid_groups.append(
            RigidGroupAudit(
                name=group_root,
                parent_joint=incoming_joint,
                links=members,
                mass_kg=g_mass_kg,
                mass_g=g_mass_g,
                mass_share_pct=g_share,
                volume_cm3=g_vol,
                surface_area_cm2=g_area,
                inferred_density_g_cm3=g_rho,
                print_mass_2p_g=g_p2,
                print_mass_3p_g=g_p3,
                com_world_m=g_com_list,
                com_above_floor_m=g_com_floor,
                suspicious_links=[m.name for m in member_audits if m.suspicious_steel],
            )
        )

    # Actuated joints: world positions, world axes, limits, and pivot-to-pivot segment lengths.
    ctrlrange_by_joint: dict[str, list[float]] = {}
    if spec is not None:
        for act in spec.actuators:
            if act.ctrlrange is not None:
                ctrlrange_by_joint[act.joint] = [
                    float(act.ctrlrange[0]),
                    float(act.ctrlrange[1]),
                ]

    actuated_parsed = [j for j in joints if j.joint_type in _ACTUATABLE_URDF_JOINT_TYPES]
    actuated_by_name = {j.name: j for j in actuated_parsed}

    joint_world_pos: dict[str, np.ndarray] = {}
    joint_world_axis: dict[str, np.ndarray] = {}
    for jnt in actuated_parsed:
        child_tf = world_tf[jnt.child]
        joint_world_pos[jnt.name] = child_tf[:3, 3].copy()
        ax_vec = np.asarray(jnt.axis, dtype=np.float64)
        ax_norm = float(np.linalg.norm(ax_vec))
        if ax_norm <= 1e-12:
            raise ValueError(f"Joint {jnt.name!r} has zero-length axis {jnt.axis!r}.")
        joint_world_axis[jnt.name] = child_tf[:3, :3] @ (ax_vec / ax_norm)

    def _find_parent_actuated_joint(jnt: _ParsedJoint) -> str | None:
        curr_link = jnt.parent
        seen: set[str] = set()
        while curr_link in parent_joint_by_child and curr_link not in seen:
            seen.add(curr_link)
            inc = parent_joint_by_child[curr_link]
            if inc.name in actuated_by_name:
                return inc.name
            curr_link = inc.parent
        return None

    actuated_audits: list[ActuatedJointAudit] = []
    for jnt in actuated_parsed:
        pos = joint_world_pos[jnt.name]
        axis_w = joint_world_axis[jnt.name]
        parent_act = _find_parent_actuated_joint(jnt)
        seg_len: float | None = None
        planar_len: float | None = None
        if parent_act is not None:
            delta = pos - joint_world_pos[parent_act]
            seg_len = float(np.linalg.norm(delta))
            parent_axis = joint_world_axis[parent_act]
            delta_perp = delta - float(np.dot(delta, parent_axis)) * parent_axis
            planar_len = float(np.linalg.norm(delta_perp))

        actuated_audits.append(
            ActuatedJointAudit(
                name=jnt.name,
                joint_type=jnt.joint_type,
                parent_link=jnt.parent,
                child_link=jnt.child,
                parent_actuated_joint=parent_act,
                world_pos_m=[_clean_zero(float(c)) for c in pos],
                z_above_floor_m=(
                    _clean_zero(float(pos[2]) - min_z_m) if min_z_m is not None else None
                ),
                world_axis=[_clean_zero(float(c)) for c in axis_w],
                lower=jnt.lower,
                upper=jnt.upper,
                effort=jnt.effort,
                velocity=jnt.velocity,
                ctrlrange=ctrlrange_by_joint.get(jnt.name),
                segment_length_from_parent_m=seg_len,
                planar_segment_length_from_parent_m=planar_len,
            )
        )

    # IMU orientation check at q = 0.
    imu_link, imu_source = _select_imu_link(
        link_order, root_links, cli_imu_body=imu_body, spec=spec
    )
    imu_tf = world_tf[imu_link]
    rot_imu = imu_tf[:3, :3]
    z_dot = float(rot_imu[2, 2])
    tilt_deg = math.degrees(math.acos(float(np.clip(z_dot, -1.0, 1.0))))
    grav_local = rot_imu.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    grav_list = [_clean_zero(float(c), eps=1e-9) for c in grav_local]

    if z_dot < -0.5:
        imu_status: ImuStatus = "INVERTED"
        imu_ok = False
        imu_msg = (
            f"IMU link '{imu_link}' is inverted (upside-down) at q=0 "
            f"(rot[2,2]={z_dot:+.3f}, tilt={tilt_deg:.1f}°); check <origin rpy> for a 180° flip."
        )
    elif z_dot < IMU_UPRIGHT_Z_THRESHOLD:
        imu_status = "TILTED"
        imu_ok = False
        imu_msg = (
            f"IMU link '{imu_link}' is strongly tilted at q=0 "
            f"(rot[2,2]={z_dot:+.3f}, tilt={tilt_deg:.1f}°); verify IMU frame orientation."
        )
    else:
        imu_status = "OK"
        imu_ok = True
        imu_msg = f"IMU link '{imu_link}' is upright at q=0 (rot[2,2]={z_dot:+.3f}, tilt={tilt_deg:.1f}°)."

    imu_audit = ImuFrameAudit(
        link_name=imu_link,
        source=imu_source,
        world_pos_m=[_clean_zero(float(c)) for c in imu_tf[:3, 3]],
        rot_z_dot=_clean_zero(z_dot, eps=1e-9),
        tilt_deg=_clean_zero(tilt_deg, eps=1e-9),
        gravity_local=grav_list,
        status=imu_status,
        ok=imu_ok,
        message=imu_msg,
    )

    suspicious_steel_links = [item.name for item in link_audits if item.suspicious_steel]
    for lname in suspicious_steel_links:
        rho = link_audit_by_name[lname].inferred_density_g_cm3
        assert rho is not None
        global_warnings.append(
            f"Suspicious steel-default density on link '{lname}': "
            f"{rho:.2f} g/cm³ (> {steel_threshold_g_cm3:.1f} g/cm³)."
        )
    if not imu_ok:
        global_warnings.append(imu_msg)

    all_vols = [item.volume_cm3 for item in link_audits if item.volume_cm3 is not None]
    all_areas = [item.surface_area_cm2 for item in link_audits if item.surface_area_cm2 is not None]
    all_p2 = [item.print_mass_2p_g for item in link_audits if item.print_mass_2p_g is not None]
    all_p3 = [item.print_mass_3p_g for item in link_audits if item.print_mass_3p_g is not None]

    return UrdfInspectResult(
        source_name=source_name,
        robot_name=robot_name,
        urdf_path=str(urdf_path),
        infill=float(infill),
        filament_density_g_cm3=float(filament_density_g_cm3),
        nozzle_mm=float(nozzle_mm),
        steel_threshold_g_cm3=float(steel_threshold_g_cm3),
        total_mass_kg=total_mass_kg,
        total_mass_g=total_mass_g,
        total_volume_cm3=sum(all_vols) if all_vols else None,
        total_surface_area_cm2=sum(all_areas) if all_areas else None,
        total_print_mass_2p_g=sum(all_p2) if all_p2 else None,
        total_print_mass_3p_g=sum(all_p3) if all_p3 else None,
        standing_com_urdf_m=standing_com_urdf_m,
        standing_com_above_floor_m=standing_com_above_floor_m,
        min_z_m=_clean_zero(min_z_m) if min_z_m is not None else None,
        max_z_m=_clean_zero(max_z_m) if max_z_m is not None else None,
        height_m=_clean_zero(height_m) if height_m is not None else None,
        links=link_audits,
        rigid_groups=rigid_groups,
        actuated_joints=actuated_audits,
        imu_audit=imu_audit,
        suspicious_steel_links=suspicious_steel_links,
        warnings=global_warnings,
        ok=(not suspicious_steel_links and imu_ok),
    )


def _fmt_opt(value: float | None, fmt: str, fallback: str = "n/a") -> str:
    return format(value, fmt) if value is not None else fallback


def _fmt_vec3_mm(vec_m: list[float]) -> str:
    vals = [0.0 if abs(c * 1000.0) < 0.05 else c * 1000.0 for c in vec_m]
    return f"({vals[0]:+6.1f}, {vals[1]:+6.1f}, {vals[2]:+6.1f})"


def _fmt_axis(vec: list[float]) -> str:
    vals = [0.0 if abs(c) < 5e-4 else c for c in vec]
    return f"[{vals[0]:+.2f}, {vals[1]:+.2f}, {vals[2]:+.2f}]"


def _fmt_limits(joint: ActuatedJointAudit) -> str:
    unit = "m" if joint.joint_type == "prismatic" else "rad"
    if joint.lower is not None and joint.upper is not None:
        base = f"[{joint.lower:+.2f}, {joint.upper:+.2f}] {unit}"
    else:
        base = "unlimited"
    if joint.ctrlrange is not None:
        differs = (
            joint.lower is None
            or joint.upper is None
            or abs(joint.ctrlrange[0] - joint.lower) > 1e-4
            or abs(joint.ctrlrange[1] - joint.upper) > 1e-4
        )
        if differs:
            base += f" (ctrl=[{joint.ctrlrange[0]:+.2f}, {joint.ctrlrange[1]:+.2f}])"
    if joint.effort is not None:
        base += f" (tau<={joint.effort:.2f})"
    return base


def format_urdf_inspect_report(result: UrdfInspectResult) -> str:
    """Format a :class:`UrdfInspectResult` as a clean pre-flight hardware audit table."""
    issues_summary: list[str] = []
    if result.suspicious_steel_links:
        issues_summary.append(f"{len(result.suspicious_steel_links)} steel-density part(s)")
    if not result.imu_audit.ok:
        issues_summary.append(f"IMU {result.imu_audit.status}")
    badge = "PASS" if result.ok else f"WARN ({', '.join(issues_summary)})"

    vol_str = (
        f"{result.total_volume_cm3:.1f} cm³"
        if result.total_volume_cm3 is not None
        else "n/a"
    )
    height_str = f"{result.height_m * 1000.0:.1f} mm" if result.height_m is not None else "n/a"
    wall_2p = 2.0 * result.nozzle_mm
    wall_3p = 3.0 * result.nozzle_mm

    lines: list[str] = [
        f"ItWalks URDF Hardware Audit: {result.source_name} ({result.robot_name}) [{badge}]",
        f"  URDF:         {result.urdf_path}",
        (
            f"  Totals:       {result.total_mass_g:.1f} g ({result.total_mass_kg:.4f} kg) | "
            f"Volume: {vol_str} | Height: {height_str} | "
            f"Links: {len(result.links)} ({len(result.rigid_groups)} rigid groups)"
        ),
        (
            f"  Slicer Model: infill={100.0 * result.infill:.0f}% | "
            f"filament={result.filament_density_g_cm3:.2f} g/cm³ | "
            f"nozzle={result.nozzle_mm:.2f} mm "
            f"(2p={wall_2p:.2f} mm, 3p={wall_3p:.2f} mm wall; h=2V/A)"
        ),
        "",
        "Rigid Groups (Fixed-Joint Welds)",
    ]

    grp_w = max(16, max(len(g.name) for g in result.rigid_groups))
    jnt_w = max(12, max(len(g.parent_joint or "(root)") for g in result.rigid_groups))
    grp_header = (
        f"  {'GROUP':<{grp_w}}  {'PARENT_JOINT':<{jnt_w}}  {'N':>2}  "
        f"{'MASS_g':>8}  {'SHARE%':>6}  {'VOL_cm3':>8}  {'RHO':>5}  "
        f"{'2P_g':>7}  {'3P_g':>7}  {'COM_mm (X, Y, Z)'}"
    )
    lines.append(grp_header)
    lines.append("  " + "-" * (len(grp_header) - 2))
    for grp in result.rigid_groups:
        flag = "  [STEEL?]" if grp.suspicious_links else ""
        lines.append(
            f"  {grp.name:<{grp_w}}  {(grp.parent_joint or '(root)'):<{jnt_w}}  "
            f"{len(grp.links):2d}  {grp.mass_g:8.1f}  {grp.mass_share_pct:6.1f}  "
            f"{_fmt_opt(grp.volume_cm3, '8.1f'):>8}  "
            f"{_fmt_opt(grp.inferred_density_g_cm3, '5.2f'):>5}  "
            f"{_fmt_opt(grp.print_mass_2p_g, '7.1f'):>7}  "
            f"{_fmt_opt(grp.print_mass_3p_g, '7.1f'):>7}  "
            f"{_fmt_vec3_mm(grp.com_world_m)}{flag}"
        )
    lines.append("  " + "-" * (len(grp_header) - 2))
    total_rho = (
        result.total_mass_g / result.total_volume_cm3
        if result.total_volume_cm3 is not None and result.total_volume_cm3 > 0.0
        else None
    )
    lines.append(
        f"  {'TOTAL':<{grp_w}}  {'':<{jnt_w}}  {len(result.links):2d}  "
        f"{result.total_mass_g:8.1f}  {100.0:6.1f}  "
        f"{_fmt_opt(result.total_volume_cm3, '8.1f'):>8}  "
        f"{_fmt_opt(total_rho, '5.2f'):>5}  "
        f"{_fmt_opt(result.total_print_mass_2p_g, '7.1f'):>7}  "
        f"{_fmt_opt(result.total_print_mass_3p_g, '7.1f'):>7}  "
        f"{_fmt_vec3_mm(result.standing_com_urdf_m)}"
    )

    lines.extend(["", "Per-Link Mass, Density & 3D-Print Slicer Audit"])
    lnk_w = max(18, max(len(item.name) for item in result.links))
    lnk_header = (
        f"  {'LINK':<{lnk_w}}  {'MASS_g':>8}  {'VOL_cm3':>8}  {'AREA_cm2':>8}  "
        f"{'RHO':>5}  {'h_mm':>5}  {'2P_g':>8}  {'3P_g':>8}  STATUS"
    )
    lines.append(lnk_header)
    lines.append("  " + "-" * (len(lnk_header) - 2))
    for item in result.links:
        if item.suspicious_steel:
            status = f"WARN: >{result.steel_threshold_g_cm3:.1f} g/cm³ (steel?)"
        elif item.warnings:
            status = f"WARN: {'; '.join(item.warnings)}"
        else:
            status = "OK"
        lines.append(
            f"  {item.name:<{lnk_w}}  {item.mass_g:8.2f}  "
            f"{_fmt_opt(item.volume_cm3, '8.2f'):>8}  "
            f"{_fmt_opt(item.surface_area_cm2, '8.2f'):>8}  "
            f"{_fmt_opt(item.inferred_density_g_cm3, '5.2f'):>5}  "
            f"{_fmt_opt(item.mean_wall_thickness_mm, '5.2f'):>5}  "
            f"{_fmt_opt(item.print_mass_2p_g, '8.2f'):>8}  "
            f"{_fmt_opt(item.print_mass_3p_g, '8.2f'):>8}  {status}"
        )

    lines.extend(["", "Actuated Joints & Pivot-to-Pivot Segments (q = 0)"])
    if result.actuated_joints:
        aj_w = max(14, max(len(j.name) for j in result.actuated_joints))
        aj_header = (
            f"  {'JOINT':<{aj_w}}  {'TYPE':<9}  {'POS_mm (X, Y, Z)':<24}  "
            f"{'Z_FLR':>6}  {'AXIS_W (X, Y, Z)':<20}  {'SEG_mm':<16}  LIMITS"
        )
        lines.append(aj_header)
        lines.append("  " + "-" * (len(aj_header) - 2))
        for jnt in result.actuated_joints:
            z_flr_str = (
                f"{jnt.z_above_floor_m * 1000.0:6.1f}"
                if jnt.z_above_floor_m is not None
                else "   n/a"
            )
            if jnt.segment_length_from_parent_m is not None:
                seg_3d = jnt.segment_length_from_parent_m * 1000.0
                seg_pl = (
                    jnt.planar_segment_length_from_parent_m * 1000.0
                    if jnt.planar_segment_length_from_parent_m is not None
                    else seg_3d
                )
                if abs(seg_3d - seg_pl) > 0.5:
                    seg_str = f"{seg_3d:.1f} ({seg_pl:.1f}p)"
                else:
                    seg_str = f"{seg_3d:.1f}"
            else:
                seg_str = "-"
            lines.append(
                f"  {jnt.name:<{aj_w}}  {jnt.joint_type:<9}  "
                f"{_fmt_vec3_mm(jnt.world_pos_m):<24}  {z_flr_str}  "
                f"{_fmt_axis(jnt.world_axis):<20}  {seg_str:<16}  {_fmt_limits(jnt)}"
            )
    else:
        lines.append("  (no actuated hinge/slide joints)")

    lines.extend(["", "Standing CoM & IMU Orientation Check (q = 0)"])
    cx, cy, cz = (c * 1000.0 for c in result.standing_com_urdf_m)
    lines.append(
        f"  Standing CoM (URDF frame):  "
        f"X = {cx:+.1f} mm, Y = {cy:+.1f} mm, Z = {cz:+.1f} mm"
    )
    if result.standing_com_above_floor_m is not None and result.min_z_m is not None:
        fx, fy, fz = (c * 1000.0 for c in result.standing_com_above_floor_m)
        lines.append(
            f"  Standing CoM (above floor): "
            f"X = {fx:+.1f} mm, Y = {fy:+.1f} mm, Z = {fz:+.1f} mm  "
            f"(z_min = {result.min_z_m * 1000.0:+.1f} mm)"
        )

    imu = result.imu_audit
    lines.append(
        f"  IMU Frame ({imu.link_name}, {imu.source}): "
        f"{imu.status} — rot[2,2]={imu.rot_z_dot:+.3f}, tilt={imu.tilt_deg:.1f}°, "
        f"gravity_local={_fmt_axis(imu.gravity_local)}"
    )

    if result.warnings:
        lines.extend(["", "Warnings"])
        for warn in result.warnings:
            lines.append(f"  ! {warn}")

    return "\n".join(lines)
