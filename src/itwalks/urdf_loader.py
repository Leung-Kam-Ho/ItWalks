"""Load standard URDF files into MuJoCo MjSpec and scaffold new URDF objects."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml

from itwalks.registry import ActuatorConfig, ObjectSpec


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
    """Parse joint types and limits from a URDF string."""
    root = ET.fromstring(urdf_text)
    joints: dict[str, dict] = {}
    for jnt in root.findall("joint"):
        jname = jnt.attrib.get("name")
        jtype = jnt.attrib.get("type", "fixed")
        if not jname or jtype == "fixed":
            continue
        limit = jnt.find("limit")
        lower = float(limit.attrib["lower"]) if (limit is not None and "lower" in limit.attrib) else None
        upper = float(limit.attrib["upper"]) if (limit is not None and "upper" in limit.attrib) else None
        effort = float(limit.attrib["effort"]) if (limit is not None and "effort" in limit.attrib) else 25.0
        joints[jname] = {
            "type": jtype,
            "lower": lower,
            "upper": upper,
            "effort": effort,
        }
    return joints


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
            effort = max(5.0, float(info["effort"]))
            if info["type"] == "continuous":
                actuators_to_add.append(
                    ActuatorConfig(
                        joint=jname,
                        type="velocity",
                        kv=4.0,
                        forcerange=(-effort, effort),
                        ctrlrange=(-10.0, 10.0),
                    )
                )
            else:
                ctrlrange = (
                    (info["lower"], info["upper"])
                    if info["lower"] is not None and info["upper"] is not None
                    else (-1.5, 1.5)
                )
                actuators_to_add.append(
                    ActuatorConfig(
                        joint=jname,
                        type="position",
                        kp=40.0 if info["type"] == "revolute" else 80.0,
                        kv=2.0 if info["type"] == "revolute" else 4.0,
                        forcerange=(-effort, effort),
                        ctrlrange=ctrlrange,
                    )
                )

    joint_by_name = {j.name: j for j in mj_spec.joints}

    for j in mj_spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if spec.joint_damping is not None:
            damping_arr = np.asarray(j.damping)
            if np.all(damping_arr == 0.0):
                if damping_arr.ndim == 0:
                    j.damping = spec.joint_damping
                else:
                    j.damping[:] = spec.joint_damping
        if spec.joint_armature is not None:
            armature_arr = np.asarray(j.armature)
            if np.all(armature_arr == 0.0):
                if armature_arr.ndim == 0:
                    j.armature = spec.joint_armature
                else:
                    j.armature[:] = spec.joint_armature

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
        base_dir = None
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
            mj_spec.meshdir = str(base_dir)
        _apply_actuators_and_physics(mj_spec, spec, urdf_joints=urdf_joints)
        return mj_spec

    mj_spec = mujoco.MjSpec.from_string(raw_text)
    if base_dir is not None:
        mj_spec.meshdir = str(base_dir)
    _apply_actuators_and_physics(mj_spec, spec, urdf_joints=None)
    return mj_spec


def scaffold_urdf_object(urdf_path: Path, name: str, objects_dir: Path) -> Path:
    """Import any external URDF into objects/<name>/ with an auto-generated object.yaml."""
    urdf_path = urdf_path.expanduser().resolve()
    if not urdf_path.is_file():
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    dest_dir = objects_dir / name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_urdf = dest_dir / "model.urdf"
    shutil.copy2(urdf_path, dest_urdf)

    urdf_text = dest_urdf.read_text(encoding="utf-8")
    joints = _extract_urdf_joint_info(urdf_text)

    actuators = []
    for jname, info in joints.items():
        effort = max(5.0, float(info["effort"]))
        if info["type"] == "continuous":
            entry: dict = {
                "joint": jname,
                "type": "velocity",
                "kv": 4.0,
                "forcerange": [-effort, effort],
                "ctrlrange": [-10.0, 10.0],
            }
        else:
            entry = {
                "joint": jname,
                "type": "position",
                "kp": 40.0 if info["type"] == "revolute" else 80.0,
                "kv": 2.0 if info["type"] == "revolute" else 4.0,
                "forcerange": [-effort, effort],
            }
            if info["lower"] is not None and info["upper"] is not None:
                entry["ctrlrange"] = [info["lower"], info["upper"]]
        actuators.append(entry)

    config = {
        "name": name,
        "display_name": name.replace("_", " ").title(),
        "caption": "imported from URDF and learning to walk",
        "model": "model.urdf",
        "spawn_z": 0.45,
        "friction": [0.9, 0.02, 0.002],
        "joint_damping": 0.3,
        "default_steps": 250000,
        "camera_distance": 2.4,
        "actuators": actuators,
    }
    (dest_dir / "object.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    return dest_dir
