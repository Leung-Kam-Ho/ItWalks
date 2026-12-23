"""Export analytic-primitive URDF models to CAD STEP files (per link and assembly)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from itwalks.registry import get_object_spec

GeometrySource = Literal["visual", "collision"]

DEFAULT_SCALE_MM = 1000.0  # URDF meters -> STEP millimeters


@dataclass(frozen=True)
class StepExportResult:
    """Metadata returned by :func:`export_urdf_to_step`."""

    source_name: str
    robot_name: str
    urdf_path: Path
    output_dir: Path
    geometry_source: GeometrySource
    scale: float
    fused: bool
    link_files: dict[str, Path]
    assembly_file: Path | None
    files: list[Path]


@dataclass(frozen=True)
class _URDFPrimitive:
    geom_type: Literal["box", "cylinder", "sphere"]
    params: tuple[float, ...]
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    label: str
    rgba: tuple[float, float, float, float] | None


@dataclass(frozen=True)
class _URDFJoint:
    name: str
    joint_type: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]


def _require_build123d() -> Any:
    """Lazily import build123d with an actionable install message if missing."""
    try:
        import build123d
    except ImportError as exc:
        raise ImportError(
            "STEP export requires the optional 'cad' dependency (`build123d`). "
            "Install it with: uv sync --extra cad  (or: pip install 'itwalks[cad]')"
        ) from exc
    return build123d


def _parse_vec3(
    text: str | None,
    default: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[float, float, float]:
    if not text or not text.strip():
        return default
    parts = [float(v) for v in text.strip().split()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 whitespace-separated floats, got {text!r}")
    return (parts[0], parts[1], parts[2])


def _parse_rgba(text: str | None) -> tuple[float, float, float, float] | None:
    if not text or not text.strip():
        return None
    parts = [float(v) for v in text.strip().split()]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 RGBA floats, got {text!r}")
    return (parts[0], parts[1], parts[2], parts[3])


def _axis_angle_to_extrinsic_xyz_deg(
    axis: tuple[float, float, float],
    angle_rad: float,
) -> tuple[float, float, float]:
    """Convert an arbitrary axis-angle rotation into extrinsic XYZ Euler angles (degrees)."""
    vec = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12 or abs(angle_rad) <= 1e-15:
        return (0.0, 0.0, 0.0)
    ux, uy, uz = vec / norm

    # Rodrigues rotation matrix R = I + sin(q) K + (1 - cos(q)) K^2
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
    rot = np.eye(3, dtype=np.float64) + s * k + one_c * (k @ k)

    # Extract extrinsic XYZ (R = Rz(y) @ Ry(p) @ Rx(r))
    sin_p = float(np.clip(-rot[2, 0], -1.0, 1.0))
    pitch = math.asin(sin_p)
    if abs(math.cos(pitch)) > 1e-9:
        roll = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(rot[1, 0], rot[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-rot[0, 1], rot[1, 1])

    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def _origin_to_location(
    bd: Any,
    xyz: tuple[float, float, float],
    rpy: tuple[float, float, float],
    scale: float,
) -> Any:
    """Convert URDF origin (xyz, rpy) to a build123d Location (T(xyz*scale) @ Rz(y) @ Ry(p) @ Rx(r))."""
    pos = bd.Vector(xyz[0] * scale, xyz[1] * scale, xyz[2] * scale)
    rot_deg = (math.degrees(rpy[0]), math.degrees(rpy[1]), math.degrees(rpy[2]))
    return bd.Location(pos, rot_deg, bd.Extrinsic.XYZ)


def _joint_motion_location(bd: Any, joint: _URDFJoint, q: float, scale: float) -> Any:
    """Return the local joint motion transform for joint displacement q (rad or m)."""
    if abs(q) <= 1e-15 or joint.joint_type == "fixed":
        return bd.Location()

    if joint.joint_type in {"revolute", "continuous"}:
        rot_deg = _axis_angle_to_extrinsic_xyz_deg(joint.axis, q)
        return bd.Location(bd.Vector(0.0, 0.0, 0.0), rot_deg, bd.Extrinsic.XYZ)

    if joint.joint_type == "prismatic":
        vec = np.asarray(joint.axis, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            raise ValueError(f"Prismatic joint {joint.name!r} has zero-length axis.")
        offset = (vec / norm) * (q * scale)
        return bd.Location(bd.Vector(float(offset[0]), float(offset[1]), float(offset[2])))

    raise ValueError(
        f"Joint position override is not supported for joint {joint.name!r} "
        f"of type {joint.joint_type!r}."
    )


def _parse_urdf(
    urdf_path: Path,
    geometry_source: GeometrySource,
) -> tuple[str, dict[str, list[_URDFPrimitive]], list[_URDFJoint]]:
    """Parse a URDF file into robot name, per-link primitives, and joints."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root tag in {urdf_path}, found <{root.tag}>.")

    robot_name = root.attrib.get("name") or urdf_path.stem

    # Top-level material table
    materials: dict[str, tuple[float, float, float, float]] = {}
    for mat_el in root.findall("material"):
        mat_name = mat_el.attrib.get("name")
        color_el = mat_el.find("color")
        rgba = _parse_rgba(color_el.attrib.get("rgba")) if color_el is not None else None
        if mat_name and rgba is not None:
            materials[mat_name] = rgba

    links: dict[str, list[_URDFPrimitive]] = {}
    for link_el in root.findall("link"):
        link_name = link_el.attrib["name"]
        prims: list[_URDFPrimitive] = []

        for idx, elem in enumerate(link_el.findall(geometry_source), start=1):
            geom_el = elem.find("geometry")
            if geom_el is None or len(geom_el) == 0:
                continue
            shape_el = geom_el[0]
            shape_tag = shape_el.tag

            if shape_tag == "box":
                sx, sy, sz = _parse_vec3(shape_el.attrib.get("size"))
                if sx <= 0 or sy <= 0 or sz <= 0:
                    raise ValueError(
                        f"Link {link_name!r} has non-positive box size {(sx, sy, sz)}."
                    )
                params: tuple[float, ...] = (sx, sy, sz)
            elif shape_tag == "cylinder":
                radius = float(shape_el.attrib["radius"])
                length = float(shape_el.attrib["length"])
                if radius <= 0 or length <= 0:
                    raise ValueError(
                        f"Link {link_name!r} has non-positive cylinder dimensions "
                        f"(radius={radius}, length={length})."
                    )
                params = (radius, length)
            elif shape_tag == "sphere":
                radius = float(shape_el.attrib["radius"])
                if radius <= 0:
                    raise ValueError(
                        f"Link {link_name!r} has non-positive sphere radius {radius}."
                    )
                params = (radius,)
            elif shape_tag == "mesh":
                mesh_file = shape_el.attrib.get("filename", "<unknown>")
                raise ValueError(
                    f"Link {link_name!r} uses <mesh filename={mesh_file!r}> in <{geometry_source}>. "
                    "STEP export only supports analytic URDF primitives (<box>, <cylinder>, <sphere>). "
                    + (
                        "Try `--geometry collision` if collision shapes use primitives."
                        if geometry_source == "visual"
                        else ""
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported URDF geometry <{shape_tag}> on link {link_name!r}."
                )

            origin_el = elem.find("origin")
            xyz = _parse_vec3(origin_el.attrib.get("xyz") if origin_el is not None else None)
            rpy = _parse_vec3(origin_el.attrib.get("rpy") if origin_el is not None else None)

            rgba: tuple[float, float, float, float] | None = None
            mat_name: str | None = None
            mat_el = elem.find("material")
            if mat_el is not None:
                mat_name = mat_el.attrib.get("name")
                inline_color = mat_el.find("color")
                if inline_color is not None:
                    rgba = _parse_rgba(inline_color.attrib.get("rgba"))
                if rgba is None and mat_name and mat_name in materials:
                    rgba = materials[mat_name]

            elem_name = elem.attrib.get("name")
            label = elem_name or f"{link_name}_{idx:02d}_{mat_name or shape_tag}"
            prims.append(
                _URDFPrimitive(
                    geom_type=shape_tag,  # type: ignore[arg-type]
                    params=params,
                    xyz=xyz,
                    rpy=rpy,
                    label=label,
                    rgba=rgba,
                )
            )

        links[link_name] = prims

    joints: list[_URDFJoint] = []
    for joint_el in root.findall("joint"):
        parent_el = joint_el.find("parent")
        child_el = joint_el.find("child")
        if parent_el is None or child_el is None:
            continue
        origin_el = joint_el.find("origin")
        axis_el = joint_el.find("axis")
        joints.append(
            _URDFJoint(
                name=joint_el.attrib["name"],
                joint_type=joint_el.attrib.get("type", "fixed"),
                parent=parent_el.attrib["link"],
                child=child_el.attrib["link"],
                xyz=_parse_vec3(origin_el.attrib.get("xyz") if origin_el is not None else None),
                rpy=_parse_vec3(origin_el.attrib.get("rpy") if origin_el is not None else None),
                axis=_parse_vec3(
                    axis_el.attrib.get("xyz") if axis_el is not None else None,
                    default=(1.0, 0.0, 0.0),
                ),
            )
        )

    return robot_name, links, joints


def _build_primitive_solid(bd: Any, prim: _URDFPrimitive, scale: float) -> Any:
    if prim.geom_type == "box":
        sx, sy, sz = prim.params
        solid = bd.Box(sx * scale, sy * scale, sz * scale)
    elif prim.geom_type == "cylinder":
        radius, length = prim.params
        solid = bd.Cylinder(radius * scale, length * scale)
    elif prim.geom_type == "sphere":
        (radius,) = prim.params
        solid = bd.Sphere(radius * scale)
    else:
        raise ValueError(f"Unsupported geometry type: {prim.geom_type!r}")

    solid = solid.locate(_origin_to_location(bd, prim.xyz, prim.rpy, scale))
    solid.label = prim.label
    if prim.rgba is not None:
        solid.color = bd.Color(*prim.rgba)
    return solid


def _build_link_shape(
    bd: Any,
    link_name: str,
    prims: list[_URDFPrimitive],
    scale: float,
    fuse_links: bool,
) -> Any:
    solids = [_build_primitive_solid(bd, prim, scale) for prim in prims]
    if fuse_links and len(solids) > 1:
        fused = solids[0]
        for other in solids[1:]:
            fused = fused.fuse(other)
        fused.label = link_name
        if solids[0].color is not None:
            fused.color = solids[0].color
        return fused

    if fuse_links and len(solids) == 1:
        solids[0].label = link_name
        return solids[0]

    return bd.Compound(label=link_name, children=solids)


def _resolve_target(target: str | Path) -> tuple[str, Path]:
    """Resolve an object name or direct .urdf path into (source_name, urdf_path)."""
    candidate = Path(target)
    if candidate.is_file():
        return candidate.stem, candidate.resolve()
    if str(target).lower().endswith(".urdf") or "/" in str(target) or "\\" in str(target):
        raise FileNotFoundError(f"URDF file not found: {target}")

    spec = get_object_spec(str(target))
    if spec.format != "urdf":
        raise ValueError(
            f"Object {spec.name!r} uses format {spec.format!r}; "
            "STEP export currently supports URDF objects only."
        )
    return spec.name, spec.model_path.resolve()


def parse_joint_overrides(entries: list[str] | None) -> dict[str, float]:
    """Parse CLI `--joint name=value` strings into a dict of joint positions."""
    overrides: dict[str, float] = {}
    for entry in entries or []:
        if "=" not in entry:
            raise ValueError(f"Invalid --joint override {entry!r}; expected NAME=VALUE.")
        name, raw_val = entry.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid --joint override {entry!r}; joint name is empty.")
        try:
            value = float(raw_val.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid --joint override {entry!r}; value {raw_val!r} is not a float."
            ) from exc
        overrides[name] = value
    return overrides


def export_urdf_to_step(
    target: str | Path,
    output_dir: Path | None = None,
    *,
    geometry: GeometrySource = "visual",
    scale: float = DEFAULT_SCALE_MM,
    fuse_links: bool = False,
    export_links: bool = True,
    export_assembly: bool = True,
    joint_positions: dict[str, float] | None = None,
) -> StepExportResult:
    """Export each link and/or the assembled URDF robot to analytic B-Rep STEP files (mm).

    Args:
        target: Registered URDF object name (e.g. ``desk_lamp_st3215``) or path to a ``.urdf`` file.
        output_dir: Destination directory (default: ``exports/<name>/step``).
        geometry: Export ``"visual"`` (default) or ``"collision"`` shapes.
        scale: Linear scale factor from URDF coordinates to STEP millimeters (default: ``1000.0``,
            converting standard URDF meters to millimeters).
        fuse_links: If True, boolean-union touching sub-solids within each link.
        export_links: Export one ``<link_name>.step`` per non-empty link in its link-local frame.
        export_assembly: Export ``<robot_name>_assembly.step`` with all links positioned via FK.
        joint_positions: Optional ``{joint_name: value}`` overrides (radians or meters) for the
            assembled STEP pose.
    """
    if geometry not in ("visual", "collision"):
        raise ValueError(f"Unsupported geometry source {geometry!r}; use 'visual' or 'collision'.")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be a positive finite number, got {scale!r}.")
    if not export_links and not export_assembly:
        raise ValueError("At least one of export_links or export_assembly must be True.")

    source_name, urdf_path = _resolve_target(target)
    robot_name, links, joints = _parse_urdf(urdf_path, geometry_source=geometry)

    non_empty_links = {name: prims for name, prims in links.items() if prims}
    if not non_empty_links:
        raise ValueError(
            f"No <{geometry}> geometry found in {urdf_path}."
        )

    overrides = dict(joint_positions or {})
    known_joints = {j.name for j in joints}
    unknown = sorted(set(overrides) - known_joints)
    if unknown:
        raise ValueError(
            f"Unknown joint(s) in joint_positions: {', '.join(unknown)}. "
            f"Available joints: {', '.join(sorted(known_joints)) or '(none)'}"
        )

    bd = _require_build123d()
    step_unit = bd.Unit.MM

    link_shapes: dict[str, Any] = {
        link_name: _build_link_shape(bd, link_name, prims, scale=scale, fuse_links=fuse_links)
        for link_name, prims in non_empty_links.items()
    }

    dest_dir = Path(output_dir) if output_dir is not None else Path("exports") / source_name / "step"
    dest_dir.mkdir(parents=True, exist_ok=True)

    link_files: dict[str, Path] = {}
    exported_files: list[Path] = []

    if export_links:
        for link_name, shape in link_shapes.items():
            out_path = dest_dir / f"{link_name}.step"
            bd.export_step(shape, str(out_path), unit=step_unit)
            link_files[link_name] = out_path
            exported_files.append(out_path)

    assembly_file: Path | None = None
    if export_assembly:
        children_by_parent: dict[str, list[_URDFJoint]] = {}
        child_links: set[str] = set()
        for joint in joints:
            children_by_parent.setdefault(joint.parent, []).append(joint)
            child_links.add(joint.child)

        root_links = [name for name in links if name not in child_links]
        if not root_links and links:
            root_links = [next(iter(links))]

        world_locations: dict[str, Any] = {}
        visited: set[str] = set()

        def _walk(link_name: str, loc_world: Any) -> None:
            if link_name in visited:
                return
            visited.add(link_name)
            world_locations[link_name] = loc_world
            for joint in children_by_parent.get(link_name, []):
                loc_origin = _origin_to_location(bd, joint.xyz, joint.rpy, scale=scale)
                loc_motion = _joint_motion_location(
                    bd, joint, overrides.get(joint.name, 0.0), scale=scale
                )
                _walk(joint.child, loc_world * loc_origin * loc_motion)

        for root_link in root_links:
            _walk(root_link, bd.Location())

        # Include any disconnected links at identity transform
        for link_name in link_shapes:
            world_locations.setdefault(link_name, bd.Location())

        assembly_children = []
        for link_name, shape in link_shapes.items():
            placed = shape.moved(world_locations[link_name])
            placed.label = link_name
            assembly_children.append(placed)

        assembly = bd.Compound(label=robot_name, children=assembly_children)
        assembly_file = dest_dir / f"{robot_name}_assembly.step"
        bd.export_step(assembly, str(assembly_file), unit=step_unit)
        exported_files.append(assembly_file)

    return StepExportResult(
        source_name=source_name,
        robot_name=robot_name,
        urdf_path=urdf_path,
        output_dir=dest_dir,
        geometry_source=geometry,
        scale=scale,
        fused=fuse_links,
        link_files=link_files,
        assembly_file=assembly_file,
        files=exported_files,
    )
