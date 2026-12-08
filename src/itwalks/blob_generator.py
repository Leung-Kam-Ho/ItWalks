"""Seeded procedural generator for weird articulated 'Random blob #N' objects."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

from itwalks.registry import ObjectSpec

BLOB_PALETTE = [
    (0.22, 0.52, 0.88, 1.0),  # bright blue
    (0.95, 0.78, 0.22, 1.0),  # warm yellow
    (0.92, 0.94, 0.96, 1.0),  # crisp white
    (0.92, 0.36, 0.28, 1.0),  # coral red
    (0.20, 0.76, 0.64, 1.0),  # teal
    (0.68, 0.42, 0.88, 1.0),  # purple
]


def generate_blob_mjcf(seed: int) -> tuple[str, float]:
    """Generate a deterministic articulated MJCF creature and its recommended spawn_z."""
    rng = np.random.default_rng(seed)
    n_parts = int(rng.integers(4, 7))

    mj = ET.Element("mujoco", {"model": f"random_blob_{seed}"})
    ET.SubElement(mj, "compiler", {"angle": "radian", "autolimits": "true"})
    wb = ET.SubElement(mj, "worldbody")
    actuators = ET.SubElement(mj, "actuator")

    # Core torso block
    core_hx, core_hy, core_hz = rng.uniform(0.08, 0.16, size=3)
    c0 = BLOB_PALETTE[int(rng.integers(0, len(BLOB_PALETTE)))]
    core = ET.SubElement(wb, "body", {"name": "core", "pos": "0 0 0"})
    ET.SubElement(
        core,
        "geom",
        {
            "name": "core_geom",
            "type": "box",
            "size": f"{core_hx:.3f} {core_hy:.3f} {core_hz:.3f}",
            "density": "750",
            "rgba": f"{c0[0]:.2f} {c0[1]:.2f} {c0[2]:.2f} 1",
            "friction": "0.95 0.02 0.002",
        },
    )

    bodies: list[tuple[ET.Element, np.ndarray]] = [(core, np.array([core_hx, core_hy, core_hz]))]
    max_extent = float(core_hz)

    for i in range(1, n_parts):
        parent_idx = int(rng.integers(0, len(bodies)))
        parent_el, parent_half = bodies[parent_idx]

        # Attach onto a random face of the parent block.
        face_axis = int(rng.integers(0, 3))
        face_sign = float(rng.choice([-1.0, 1.0]))
        attach_pos = np.zeros(3)
        attach_pos[face_axis] = face_sign * parent_half[face_axis]

        shape = str(rng.choice(["box", "capsule", "cylinder"]))
        color = BLOB_PALETTE[(seed + i) % len(BLOB_PALETTE)]
        rgba = f"{color[0]:.2f} {color[1]:.2f} {color[2]:.2f} 1"

        part_body = ET.SubElement(
            parent_el,
            "body",
            {
                "name": f"part_{i}",
                "pos": f"{attach_pos[0]:.3f} {attach_pos[1]:.3f} {attach_pos[2]:.3f}",
            },
        )

        # Pick hinge (80%) or slide (20%) joint.
        joint_name = f"joint_{i}"
        is_hinge = bool(rng.random() < 0.8)
        axis_vec = np.zeros(3)
        # Prefer perpendicular axis for hinges so limbs actually swing!
        j_axis = (face_axis + int(rng.choice([1, 2]))) % 3 if is_hinge else face_axis
        axis_vec[j_axis] = 1.0

        if is_hinge:
            limit = float(rng.uniform(1.0, 1.8))
            ET.SubElement(
                part_body,
                "joint",
                {
                    "name": joint_name,
                    "type": "hinge",
                    "axis": f"{axis_vec[0]:.0f} {axis_vec[1]:.0f} {axis_vec[2]:.0f}",
                    "range": f"{-limit:.2f} {limit:.2f}",
                    "damping": "0.6",
                },
            )
            ET.SubElement(
                actuators,
                "position",
                {
                    "name": f"act_{joint_name}",
                    "joint": joint_name,
                    "kp": "35",
                    "kv": "2.5",
                    "ctrlrange": f"{-limit:.2f} {limit:.2f}",
                    "forcerange": "-18 18",
                },
            )
        else:
            slide_lim = float(rng.uniform(0.08, 0.18))
            ET.SubElement(
                part_body,
                "joint",
                {
                    "name": joint_name,
                    "type": "slide",
                    "axis": f"{axis_vec[0]:.0f} {axis_vec[1]:.0f} {axis_vec[2]:.0f}",
                    "range": f"0.0 {slide_lim:.2f}",
                    "damping": "2.0",
                },
            )
            ET.SubElement(
                actuators,
                "position",
                {
                    "name": f"act_{joint_name}",
                    "joint": joint_name,
                    "kp": "90",
                    "kv": "6.0",
                    "ctrlrange": f"0.0 {slide_lim:.2f}",
                    "forcerange": "-35 35",
                },
            )

        # Build the limb geom offset outward from the joint pivot.
        if shape == "box":
            hx, hy, hz = rng.uniform(0.05, 0.14, size=3)
            offset = np.zeros(3)
            offset[face_axis] = face_sign * [hx, hy, hz][face_axis]
            ET.SubElement(
                part_body,
                "geom",
                {
                    "name": f"geom_{i}",
                    "type": "box",
                    "pos": f"{offset[0]:.3f} {offset[1]:.3f} {offset[2]:.3f}",
                    "size": f"{hx:.3f} {hy:.3f} {hz:.3f}",
                    "density": "650",
                    "rgba": rgba,
                    "friction": "0.95 0.02 0.002",
                },
            )
            half = np.array([hx, hy, hz])
        elif shape == "capsule":
            rad = float(rng.uniform(0.035, 0.065))
            length = float(rng.uniform(0.10, 0.22))
            p2 = np.zeros(3)
            p2[face_axis] = face_sign * length
            ET.SubElement(
                part_body,
                "geom",
                {
                    "name": f"geom_{i}",
                    "type": "capsule",
                    "fromto": f"0 0 0 {p2[0]:.3f} {p2[1]:.3f} {p2[2]:.3f}",
                    "size": f"{rad:.3f}",
                    "density": "650",
                    "rgba": rgba,
                    "friction": "0.95 0.02 0.002",
                },
            )
            half = np.array([rad, rad, rad])
            half[face_axis] = length * 0.5
        else:
            rad = float(rng.uniform(0.045, 0.09))
            hh = float(rng.uniform(0.04, 0.10))
            offset = np.zeros(3)
            offset[face_axis] = face_sign * (hh + 0.02)
            ET.SubElement(
                part_body,
                "geom",
                {
                    "name": f"geom_{i}",
                    "type": "cylinder",
                    "pos": f"{offset[0]:.3f} {offset[1]:.3f} {offset[2]:.3f}",
                    "size": f"{rad:.3f} {hh:.3f}",
                    "density": "650",
                    "rgba": rgba,
                    "friction": "0.95 0.02 0.002",
                },
            )
            half = np.array([rad, rad, hh])

        bodies.append((part_body, half))
        max_extent = max(max_extent, float(np.linalg.norm(attach_pos) + np.max(half)))

    ET.indent(mj, space="  ")
    xml_str = ET.tostring(mj, encoding="unicode")
    spawn_z = round(min(0.65, max(0.28, max_extent + 0.08)), 3)
    return xml_str, spawn_z


def build_random_blob_spec(seed: int) -> ObjectSpec:
    """Create an in-memory ObjectSpec for `random_blob_<seed>`."""
    xml_str, spawn_z = generate_blob_mjcf(seed)
    return ObjectSpec(
        name=f"random_blob_{seed}",
        display_name=f"Random blob #{seed}",
        caption="hops and rolls",
        format="mjcf",
        model_path=None,
        model_xml=xml_str,
        spawn_z=spawn_z,
        default_steps=250_000,
        camera_distance=2.2,
    )


def save_random_blob(seed: int, objects_dir: Path) -> Path:
    """Persist a generated random blob into objects/random_blob_<seed>/."""
    xml_str, spawn_z = generate_blob_mjcf(seed)
    name = f"random_blob_{seed}"
    dest = objects_dir / name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "model.xml").write_text(xml_str + "\n", encoding="utf-8")

    cfg = {
        "name": name,
        "display_name": f"Random blob #{seed}",
        "caption": "hops and rolls",
        "model": "model.xml",
        "spawn_z": spawn_z,
        "default_steps": 250000,
        "camera_distance": 2.2,
    }
    (dest / "object.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dest
