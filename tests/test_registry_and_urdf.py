"""Object registry, YAML config parsing, URDF importer, and repo hygiene tests."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from itwalks.cli import app as cli_app
from itwalks.env import ItWalksEnv
from itwalks.ppo import resolve_object_ppo_defaults
from itwalks.registry import (
    DomainRandomizationConfig,
    ObjectSpec,
    get_object_spec,
    list_objects,
)
from itwalks.urdf_loader import load_object_mjspec, parse_joint_offsets, scaffold_urdf_object


def test_registry_discovers_builtin_objects() -> None:
    names = {spec.name for spec in list_objects()}
    expected = {
        "3d_printer",
        "desk_lamp",
        "desk_lamp_st3215",
        "filing_cabinet",
        "laptop",
        "office_chair",
        "real_desk_lamp",
        "stapler",
    }
    assert expected.issubset(names)


def test_urdf_importer_scaffolds_runnable_object(tmp_path: Path) -> None:
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="custom_laptop", objects_dir=tmp_path)
    assert (dest / "model.urdf").is_file()
    assert (dest / "object.yaml").is_file()

    spec = get_object_spec("custom_laptop", objects_dir=tmp_path)
    env = ItWalksEnv(spec)
    try:
        obs, _ = env.reset(seed=1)
        assert np.all(np.isfinite(obs))
    finally:
        env.close()


@pytest.mark.parametrize("size, effort", [(0.02, 0.2), (1.0, 35.0)])
def test_import_uses_urdf_effort_and_model_scale(tmp_path: Path, size: float, effort: float) -> None:
    source = tmp_path / "arm.urdf"
    source.write_text(
        f"""<robot name="arm">
  <link name="base">
    <collision><geometry><sphere radius="{size}"/></geometry></collision>
    <visual><origin xyz="0 0 -2"/><geometry><sphere radius="0.01"/></geometry></visual>
  </link>
  <link name="tip">
    <collision><geometry><box size="{size} {size} {2 * size}"/></geometry></collision>
  </link>
  <joint name="elbow" type="revolute">
    <parent link="base"/><child link="tip"/>
    <origin xyz="0 0 {-2 * size}" rpy="0 1.5707963267948966 0"/>
    <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="{effort}" velocity="1"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    scaffold_urdf_object(source, "arm", tmp_path)
    spec = get_object_spec("arm", objects_dir=tmp_path)
    actuator = spec.actuators[0]
    assert actuator.forcerange == pytest.approx((-effort, effort))
    assert actuator.kp == pytest.approx(effort / 0.35, abs=1e-4)
    assert actuator.kv <= 0.05 * actuator.kp + 1e-4
    # The rotated tip extends another half-width down. Ignore the lower visual.
    assert spec.spawn_z == pytest.approx(2.5 * size + 0.01, abs=1e-4)
    assert spec.joint_armature is not None and spec.joint_armature > 0
    assert spec.joint_damping is not None and spec.joint_damping > 0
    env = ItWalksEnv(spec)
    try:
        env.reset(seed=0)
        assert env.model.actuator_forcerange[0] == pytest.approx((-effort, effort))
        for step in range(100):
            obs, _, _, _, info = env.step(np.full(1, (-1.0) ** step, dtype=np.float32))
            assert not info.get("unstable", False)
            assert np.all(np.isfinite(obs))
    finally:
        env.close()

    # A hand-written config with no actuators uses the same URDF defaults.
    spec.actuators.clear()
    armature = spec.joint_armature
    spec.joint_armature = None
    model = load_object_mjspec(spec).compile()
    raw_inertia = float(model.dof_M0[0])
    assert model.actuator_forcerange[0] == pytest.approx((-effort, effort))
    assert model.actuator_gainprm[0, 0] == pytest.approx(actuator.kp)
    assert spec.camera_distance == pytest.approx(max(0.6, 3 * model.stat.extent), abs=1e-4)
    # Explicit damping stability bound must always hold at arena dt = 0.004 s.
    assert actuator.kv * 0.004 / (raw_inertia + armature) <= 0.25 + 1e-9
    if size >= 1.0:
        assert actuator.kv == pytest.approx(0.05 * actuator.kp, abs=1e-4)
        assert armature < raw_inertia


@pytest.mark.parametrize(
    "shape, pitch, depth",
    [
        ('<capsule radius="0.1" length="0.4"/>', 0.0, 0.3),
        ('<capsule radius="0.1" length="0.4"/>', np.pi / 3, 0.2),
        ('<cylinder radius="0.1" length="0.4"/>', 0.0, 0.2),
        ('<sphere radius="0.1"/>', 0.0, 0.1),
    ],
)
def test_import_primitive_floor_clearance(
    tmp_path: Path, shape: str, pitch: float, depth: float
) -> None:
    source = tmp_path / "solid.urdf"
    source.write_text(
        f'<robot name="solid"><link name="base"><collision><origin rpy="0 {pitch} 0"/>'
        f'<geometry>{shape}'
        '</geometry></collision></link></robot>',
        encoding="utf-8",
    )
    scaffold_urdf_object(source, "solid", tmp_path)
    spec = get_object_spec("solid", objects_dir=tmp_path)
    assert spec.spawn_z == pytest.approx(depth + 0.01, abs=1e-4)


def test_import_floating_root_ignores_free_dofs_and_skips_floating_actuator(
    tmp_path: Path,
) -> None:
    source = tmp_path / "floater.urdf"
    source.write_text(
        """<?xml version="1.0"?>
<robot name="floater">
  <link name="world"/>
  <link name="base">
    <inertial><mass value="10.0"/><inertia ixx="1.0" iyy="1.0" izz="1.0" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.4 0.4 0.2"/></geometry></collision>
  </link>
  <link name="finger">
    <inertial><mass value="0.01"/><inertia ixx="1e-5" iyy="1e-5" izz="1e-5" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.02 0.02 0.04"/></geometry></collision>
  </link>
  <joint name="root_free" type="floating">
    <parent link="world"/>
    <child link="base"/>
  </joint>
  <joint name="finger_joint" type="revolute">
    <parent link="base"/>
    <child link="finger"/>
    <origin xyz="0 0 0.12"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="0.002" velocity="5.0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    dest = scaffold_urdf_object(source, "floater", tmp_path)
    raw_cfg = yaml.safe_load((dest / "object.yaml").read_text(encoding="utf-8"))
    spec = get_object_spec("floater", objects_dir=tmp_path)

    # Floating root joint must not receive an actuator in object.yaml or ObjectSpec.
    assert [a["joint"] for a in raw_cfg["actuators"]] == ["finger_joint"]
    assert [a.joint for a in spec.actuators] == ["finger_joint"]

    armature = spec.joint_armature
    damping = spec.joint_damping
    assert armature is not None and armature > 0
    assert damping is not None and damping > 0

    # Verify auto-actuation fallback also skips floating joints and measure raw revolute inertia.
    spec.actuators.clear()
    spec.joint_armature = None
    spec.joint_damping = None
    model = load_object_mjspec(spec).compile()
    assert model.nu == 1
    act_jnt = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[0, 0])
    assert act_jnt == "finger_joint"

    finger_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint")
    finger_inertia = float(model.dof_M0[model.jnt_dofadr[finger_jnt_id]])
    assert finger_inertia == pytest.approx(1e-5)
    # Armature/damping must reflect only the internal revolute DOF, not the 6 heavy floating DOFs.
    assert armature == pytest.approx(0.1 * finger_inertia, rel=1e-3)
    assert damping == pytest.approx(2.0 * finger_inertia, rel=1e-3)
    assert armature < 1e-4
    assert damping < 1e-3


@pytest.mark.parametrize(
    "name, urdf_xml",
    [
        (
            "fixed_only",
            """<robot name="fixed_only">
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.2 0.2 0.2"/></geometry></collision>
  </link>
  <link name="cap">
    <inertial><mass value="0.5"/><inertia ixx="0.005" iyy="0.005" izz="0.005" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <joint name="weld" type="fixed"><parent link="base"/><child link="cap"/></joint>
</robot>""",
        ),
        (
            "floating_only",
            """<robot name="floating_only">
  <link name="world"/>
  <link name="base">
    <inertial><mass value="10.0"/><inertia ixx="1.0" iyy="1.0" izz="1.0" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.3 0.3 0.2"/></geometry></collision>
  </link>
  <joint name="root_free" type="floating"><parent link="world"/><child link="base"/></joint>
</robot>""",
        ),
    ],
)
def test_import_without_internal_joints_zeroes_armature_and_damping(
    tmp_path: Path, name: str, urdf_xml: str
) -> None:
    source = tmp_path / f"{name}.urdf"
    source.write_text(urdf_xml, encoding="utf-8")
    scaffold_urdf_object(source, name, tmp_path)
    spec = get_object_spec(name, objects_dir=tmp_path)
    assert spec.joint_armature == 0.0
    assert spec.joint_damping == 0.0
    assert spec.actuators == []
    assert load_object_mjspec(spec).compile().nu == 0


def test_import_yaml_float_rounding_and_tiny_inertia_precision(tmp_path: Path) -> None:
    source = tmp_path / "tiny_clean.urdf"
    source.write_text(
        """<?xml version="1.0"?>
<robot name="tiny_clean">
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.42 0.31 0.032"/></geometry></collision>
  </link>
  <link name="pin">
    <inertial><mass value="0.001"/><inertia ixx="1.23456e-5" iyy="1.23456e-5" izz="1.23456e-5" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><sphere radius="0.005"/></geometry></collision>
  </link>
  <joint name="pin_hinge" type="revolute">
    <parent link="base"/>
    <child link="pin"/>
    <origin xyz="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="0.002" velocity="5.0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    dest = scaffold_urdf_object(source, "tiny_clean", tmp_path)
    yaml_text = (dest / "object.yaml").read_text(encoding="utf-8")
    raw_cfg = yaml.safe_load(yaml_text)

    # No numpy tags, negative zero, or raw IEEE-754 noise in object.yaml.
    assert "!!python" not in yaml_text
    assert "numpy" not in yaml_text
    assert all(
        line.strip() != "-0.0" and not line.endswith(": -0.0") for line in yaml_text.splitlines()
    )
    assert "0.026000000" not in yaml_text

    # 4-decimal rounding for spawn_z, camera_distance, kp, and kv.
    assert raw_cfg["spawn_z"] == 0.026
    assert "spawn_z: 0.026\n" in yaml_text
    assert raw_cfg["camera_distance"] == round(raw_cfg["camera_distance"], 4)
    assert raw_cfg["camera_distance"] == pytest.approx(1.569, abs=1e-3)
    act = raw_cfg["actuators"][0]
    assert act["kp"] == 0.0057
    assert act["kv"] == 0.0003

    # 4-significant-digit rounding preserves tiny inertias instead of truncating to 0.0.
    armature = raw_cfg["joint_armature"]
    damping = raw_cfg["joint_damping"]
    assert armature > 0
    assert damping > 0
    assert armature == float(f"{armature:.4g}")
    assert damping == float(f"{damping:.4g}")
    assert armature == pytest.approx(1.235e-6)
    assert damping == pytest.approx(2.469e-5)

    # Also verify 4-decimal rounding of larger unguarded kp/kv (25/0.35 = 71.428571...).
    heavy_src = tmp_path / "heavy_clean.urdf"
    heavy_src.write_text(
        """<?xml version="1.0"?>
<robot name="heavy_clean">
  <link name="base">
    <inertial><mass value="5.0"/><inertia ixx="0.2" iyy="0.2" izz="0.2" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.4 0.4 0.2"/></geometry></collision>
  </link>
  <link name="boom">
    <inertial><mass value="2.0"/><inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.4 0.1 0.1"/></geometry></collision>
  </link>
  <joint name="boom_hinge" type="revolute">
    <parent link="base"/>
    <child link="boom"/>
    <origin xyz="0 0 0.1"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="25.0" velocity="5.0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    heavy_dest = scaffold_urdf_object(heavy_src, "heavy_clean", tmp_path)
    heavy_yaml = (heavy_dest / "object.yaml").read_text(encoding="utf-8")
    heavy_cfg = yaml.safe_load(heavy_yaml)
    assert "71.428571" not in heavy_yaml
    assert heavy_cfg["actuators"][0]["kp"] == 71.4286
    assert heavy_cfg["actuators"][0]["kv"] == 3.5714
    assert "kp: 71.4286\n" in heavy_yaml
    assert "kv: 3.5714\n" in heavy_yaml


@pytest.mark.parametrize("seed", [0, 7])
def test_import_real_desk_lamp_stays_stable_at_full_actuation(tmp_path: Path, seed: int) -> None:
    source = Path("objects/real_desk_lamp/model.urdf").resolve()
    dest = scaffold_urdf_object(source, "imported", tmp_path)
    spec = get_object_spec("imported", objects_dir=tmp_path)
    # Referenced STL meshes must be copied into dest/meshes/ so ItWalksEnv runs standalone.
    assert spec.model_path == dest / "model.urdf"
    assert (dest / "meshes" / "base_link.stl").is_file()
    assert (dest / "meshes" / "cone_shade_1.stl").is_file()
    env = ItWalksEnv(spec)
    try:
        env.reset(seed=seed)
        for step in range(100):
            _, _, _, _, info = env.step(np.full(env.act_dim, (-1.0) ** step))
            assert not info.get("unstable", False)
    finally:
        env.close()


def _write_tetra_binary_stl(path: Path, scale: float = 0.05) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tris = np.array(
        [
            [[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, scale]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, scale], [scale, 0.0, 0.0]],
            [[scale, 0.0, 0.0], [0.0, 0.0, scale], [0.0, scale, 0.0]],
        ],
        dtype=np.float32,
    )
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    records = np.zeros(len(tris), dtype=dtype)
    records["vertices"] = tris
    with path.open("wb") as f:
        f.write(b"\x00" * 80)
        f.write(struct.pack("<I", len(tris)))
        f.write(records.tobytes())


def test_import_urdf_copies_nested_mesh_assets_and_runs_standalone(tmp_path: Path) -> None:
    """Imported STL-mesh URDF preserves nested layout and runs even after deleting the source."""
    src_dir = tmp_path / "source_cad"
    _write_tetra_binary_stl(src_dir / "meshes" / "body" / "base.stl", scale=0.08)
    _write_tetra_binary_stl(src_dir / "assets" / "arm.stl", scale=0.05)
    urdf_path = src_dir / "cad_bot.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="cad_bot">
  <link name="base">
    <inertial><mass value="0.5"/><inertia ixx="0.002" iyy="0.002" izz="0.002" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/body/base.stl"/></geometry></visual>
    <collision><geometry><mesh filename="meshes/body/base.stl"/></geometry></collision>
  </link>
  <link name="arm">
    <inertial><mass value="0.1"/><inertia ixx="0.0005" iyy="0.0005" izz="0.0005" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="./assets/arm.stl"/></geometry></visual>
    <collision><geometry><mesh filename="assets/arm.stl"/></geometry></collision>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0.06 0 0.02"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="2.0" velocity="5.0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    objects_dir = tmp_path / "objects"
    dest = scaffold_urdf_object(urdf_path, name="cad_bot", objects_dir=objects_dir)
    assert (dest / "meshes" / "body" / "base.stl").is_file()
    assert (dest / "assets" / "arm.stl").is_file()

    # Delete source completely so the imported object must rely exclusively on copied assets.
    shutil.rmtree(src_dir)

    spec = get_object_spec("cad_bot", objects_dir=objects_dir)
    env = ItWalksEnv(spec)
    try:
        obs, _ = env.reset(seed=0)
        assert np.all(np.isfinite(obs))
        for _ in range(10):
            obs, reward, _, _, info = env.step(np.array([0.3], dtype=np.float32))
            assert not info.get("unstable", False)
            assert np.all(np.isfinite(obs)) and np.isfinite(reward)
    finally:
        env.close()


def test_import_urdf_rejects_mesh_path_traversal_and_missing_meshes(tmp_path: Path) -> None:
    """Mesh paths escaping the source directory or missing on disk fail cleanly before scaffolding."""
    outside_stl = tmp_path / "outside.stl"
    _write_tetra_binary_stl(outside_stl)

    src_dir = tmp_path / "src_robot"
    (src_dir / "meshes").mkdir(parents=True)
    symlink_escape = src_dir / "meshes" / "escape.stl"
    symlink_escape.symlink_to(outside_stl)

    objects_dir = tmp_path / "objects"

    def _make_urdf(mesh_filename: str, extra_head: str = "") -> Path:
        p = src_dir / "bad.urdf"
        p.write_text(
            f"""<?xml version="1.0"?>
<robot name="bad">
  {extra_head}
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="{mesh_filename}"/></geometry></visual>
  </link>
</robot>""",
            encoding="utf-8",
        )
        return p

    traversal_cases = [
        ("../outside.stl", ""),
        ("meshes/../../outside.stl", ""),
        (outside_stl.as_posix(), ""),
        ("meshes/escape.stl", ""),
        ("package://my_pkg/meshes/base.stl", ""),
        ("outside.stl", '<mujoco><compiler meshdir=".."/></mujoco>'),
    ]
    for idx, (bad_mesh, extra_head) in enumerate(traversal_cases):
        name = f"bad_{idx}"
        with pytest.raises(ValueError, match="Refusing|Unsupported URI"):
            scaffold_urdf_object(_make_urdf(bad_mesh, extra_head), name=name, objects_dir=objects_dir)
        assert not (objects_dir / name).exists()

    with pytest.raises(FileNotFoundError, match="Referenced mesh file not found"):
        scaffold_urdf_object(
            _make_urdf("meshes/does_not_exist.stl"), name="missing_mesh", objects_dir=objects_dir
        )
    assert not (objects_dir / "missing_mesh").exists()


def test_import_urdf_joint_offsets_bake_neutral_pose_and_match_kinematics(tmp_path: Path) -> None:
    """joint_offsets bake neutral poses into <joint><origin rpy> with exact 3D kinematics and spawn_z."""
    src_urdf = tmp_path / "arm2.urdf"
    src_urdf.write_text(
        """<?xml version="1.0"?>
<robot name="arm2">
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <link name="link1">
    <inertial><mass value="0.3"/><inertia ixx="0.002" iyy="0.002" izz="0.002" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0.15 0 0"/><geometry><box size="0.3 0.04 0.04"/></geometry></collision>
  </link>
  <link name="link2">
    <inertial><mass value="0.2"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0.1 0 0"/><geometry><box size="0.2 0.04 0.04"/></geometry></collision>
  </link>
  <link name="cap">
    <inertial><mass value="0.05"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><sphere radius="0.02"/></geometry></collision>
  </link>
  <joint name="hinge_y" type="revolute">
    <parent link="base"/><child link="link1"/>
    <origin xyz="0.05 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="5.0" velocity="5.0"/>
  </joint>
  <joint name="hinge_tilted" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="0.3 0 0" rpy="0.4 -0.3 0.7"/>
    <axis xyz="1 2 -1"/>
    <limit lower="-2.0" upper="2.0" effort="5.0" velocity="5.0"/>
  </joint>
  <joint name="weld_cap" type="fixed">
    <parent link="link2"/><child link="cap"/>
    <origin xyz="0.2 0 0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    offsets = {"hinge_y": math.pi / 2, "hinge_tilted": -0.65}
    dest_plain = scaffold_urdf_object(src_urdf, name="arm2_plain", objects_dir=tmp_path)
    dest_baked = scaffold_urdf_object(
        src_urdf, name="arm2_baked", objects_dir=tmp_path, joint_offsets=offsets
    )

    plain_spec = get_object_spec("arm2_plain", objects_dir=tmp_path)
    baked_spec = get_object_spec("arm2_baked", objects_dir=tmp_path)

    # Rotating link1 downward by +pi/2 around Y drops the arm below base -> larger spawn_z.
    assert baked_spec.spawn_z > plain_spec.spawn_z + 0.15

    # Verify exact forward kinematics match at q=0 and at non-zero delta displacements.
    plain_model = load_object_mjspec(plain_spec).compile()
    baked_model = load_object_mjspec(baked_spec).compile()
    plain_data = mujoco.MjData(plain_model)
    baked_data = mujoco.MjData(baked_model)

    for delta in ((0.0, 0.0), (0.3, -0.45)):
        plain_data.qpos[:] = [offsets["hinge_y"] + delta[0], offsets["hinge_tilted"] + delta[1]]
        baked_data.qpos[:] = [delta[0], delta[1]]
        mujoco.mj_forward(plain_model, plain_data)
        mujoco.mj_forward(baked_model, baked_data)
        for body_name in ("link1", "link2", "cap"):
            bid_p = mujoco.mj_name2id(plain_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            bid_b = mujoco.mj_name2id(baked_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            assert baked_data.xpos[bid_b] == pytest.approx(plain_data.xpos[bid_p], abs=1e-6)
            assert baked_data.xmat[bid_b] == pytest.approx(plain_data.xmat[bid_p], abs=1e-6)

    # Original URDF without offsets is copied verbatim; invalid offset inputs raise ValueError.
    assert (dest_plain / "model.urdf").read_text(encoding="utf-8") == src_urdf.read_text(
        encoding="utf-8"
    )
    assert (dest_baked / "model.urdf").is_file()

    with pytest.raises(ValueError, match="Unknown joint"):
        scaffold_urdf_object(
            src_urdf, name="bad_unknown", objects_dir=tmp_path, joint_offsets={"nope": 0.2}
        )
    with pytest.raises(ValueError, match="revolute/continuous"):
        scaffold_urdf_object(
            src_urdf, name="bad_fixed", objects_dir=tmp_path, joint_offsets={"weld_cap": 0.2}
        )
    with pytest.raises(ValueError, match="must be finite"):
        scaffold_urdf_object(
            src_urdf, name="bad_nan", objects_dir=tmp_path, joint_offsets={"hinge_y": float("nan")}
        )

    assert parse_joint_offsets(["a=0.5", "b=-1.25"]) == {"a": 0.5, "b": -1.25}
    for bad_entry in ("missing_equals", "=0.5", "a=not_a_float", "a=nan", "a=inf"):
        with pytest.raises(ValueError, match="--joint-offset"):
            parse_joint_offsets([bad_entry])


def test_cli_import_urdf_copies_meshes_and_applies_joint_offsets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`itwalks import-urdf` copies STL meshes and supports repeatable --joint-offset flags."""
    objects_dir = tmp_path / "objects"
    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))

    source = Path("objects/real_desk_lamp/model.urdf").resolve()
    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        [
            "import-urdf",
            str(source),
            "--name",
            "cli_lamp",
            "--joint-offset",
            "lower_arm_hinge=0.20",
            "--joint-offset",
            "upper_arm_hinge=-0.30",
        ],
    )
    assert res.exit_code == 0, res.output
    dest = objects_dir / "cli_lamp"
    assert (dest / "model.urdf").is_file()
    assert (dest / "meshes" / "base_link.stl").is_file()

    # lower_arm_hinge had rpy="0 0 -0.20" and Z axis -> +0.20 offset zeroes its yaw.
    root = ET.fromstring((dest / "model.urdf").read_text(encoding="utf-8"))
    lower_joint = next(j for j in root.findall("joint") if j.attrib.get("name") == "lower_arm_hinge")
    origin_el = lower_joint.find("origin")
    assert origin_el is not None
    rpy = [float(v) for v in origin_el.attrib["rpy"].split()]
    assert rpy == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)

    spec = get_object_spec("cli_lamp", objects_dir=objects_dir)
    env = ItWalksEnv(spec)
    try:
        obs, _ = env.reset(seed=0)
        assert np.all(np.isfinite(obs))
    finally:
        env.close()

    bad_res = runner.invoke(
        cli_app,
        ["import-urdf", str(source), "--name", "cli_bad", "--joint-offset", "not_valid"],
    )
    assert bad_res.exit_code == 1
    assert "Invalid --joint-offset" in bad_res.output


def test_urdf_continuous_joint_without_limits_compiles(tmp_path: Path) -> None:
    urdf_path = tmp_path / "spinner.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="spinner">
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.2 0.2 0.1"/></geometry></collision>
  </link>
  <link name="wheel">
    <inertial><mass value="0.2"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><cylinder radius="0.05" length="0.04"/></geometry></collision>
  </link>
  <joint name="spin_joint" type="continuous">
    <parent link="base"/>
    <child link="wheel"/>
    <origin xyz="0 0.12 0"/>
    <axis xyz="0 1 0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    scaffold_urdf_object(urdf_path, name="spinner", objects_dir=tmp_path)
    spec = get_object_spec("spinner", objects_dir=tmp_path)
    assert spec.actuators[0].type == "velocity"

    # Also verify a position actuator with ctrlrange=None on an unlimited joint falls back safely.
    spec.actuators[0].type = "position"
    spec.actuators[0].ctrlrange = None
    spec.self_collision = False
    spec.joint_armature = 0.05
    env = ItWalksEnv(spec)
    try:
        obs, _ = env.reset(seed=0)
        # Armature applied to non-free joint and self-collision disabled on object geoms.
        assert np.allclose(env.model.dof_armature[6:], 0.05)
        for gid in range(env.model.ngeom):
            bname = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, env.model.geom_bodyid[gid])
            if bname != "world" and (env.model.geom_contype[gid] or env.model.geom_conaffinity[gid]):
                assert env.model.geom_contype[gid] == 0
                assert env.model.geom_conaffinity[gid] == 1
        obs, reward, _, _, _ = env.step(np.array([0.5], dtype=np.float32))
        assert np.all(np.isfinite(obs)) and np.isfinite(reward)
    finally:
        env.close()


def test_urdf_large_binary_and_ascii_stl_meshes_compile(tmp_path: Path) -> None:
    """STL meshes rejected by MuJoCo's stl_decoder (>200k faces or ASCII) still compile cleanly."""
    meshes_dir = tmp_path / "stl_bot" / "meshes"
    meshes_dir.mkdir(parents=True)

    # 1. Binary STL with 200,001 faces (above MuJoCo's 200,000-face limit).
    # Build a valid closed tetrahedron repeated to exceed 200k faces with minimal distinct vertices.
    base_tris = np.array(
        [
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [0.1, 0.0, 0.0]],
            [[0.1, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.1, 0.0]],
        ],
        dtype=np.float32,
    )
    n_faces = 200_004
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    records = np.zeros(n_faces, dtype=dtype)
    records["vertices"] = np.tile(base_tris, (n_faces // 4, 1, 1))
    large_stl = meshes_dir / "large.stl"
    with large_stl.open("wb") as f:
        f.write(b"\x00" * 80)
        f.write(struct.pack("<I", n_faces))
        f.write(records.tobytes())

    # 2. ASCII STL tetrahedron (MuJoCo's stl_decoder only supports binary STL).
    ascii_stl = meshes_dir / "ascii.stl"
    lines = ["solid tetra"]
    for tri in base_tris:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        for v in tri:
            lines.append(f"      vertex {v[0]} {v[1]} {v[2]}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid tetra")
    ascii_stl.write_text("\n".join(lines), encoding="utf-8")

    urdf_path = tmp_path / "stl_bot" / "model.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="stl_bot">
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/large.stl"/></geometry></visual>
    <collision><geometry><mesh filename="meshes/large.stl"/></geometry></collision>
  </link>
  <link name="arm">
    <inertial><mass value="0.2"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/ascii.stl"/></geometry></visual>
    <collision><geometry><mesh filename="meshes/ascii.stl"/></geometry></collision>
  </link>
  <joint name="hinge" type="revolute">
    <parent link="base"/>
    <child link="arm"/>
    <origin xyz="0 0.15 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="10" velocity="5"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    (tmp_path / "stl_bot" / "object.yaml").write_text(
        "name: stl_bot\nmodel: model.urdf\nspawn_z: 0.3\n",
        encoding="utf-8",
    )

    spec = get_object_spec("stl_bot", objects_dir=tmp_path)
    env = ItWalksEnv(spec)
    try:
        obs, _ = env.reset(seed=0)
        assert np.all(np.isfinite(obs))
        obs, reward, _, _, _ = env.step(np.array([0.25], dtype=np.float32))
        assert np.all(np.isfinite(obs)) and np.isfinite(reward)
    finally:
        env.close()


def test_self_collision_defaults_to_false_and_can_be_opted_in(tmp_path: Path) -> None:
    """ObjectSpec and hand-written object.yaml default self_collision=False unless opted in."""
    assert ObjectSpec(name="x", display_name="X", caption="", format="urdf").self_collision is False

    obj_dir = tmp_path / "mini_bot"
    obj_dir.mkdir()
    (obj_dir / "model.urdf").write_text(
        """<?xml version="1.0"?>
<robot name="mini_bot">
  <link name="base">
    <inertial><mass value="0.5"/><inertia ixx="0.002" iyy="0.002" izz="0.002" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.1 0.1 0.05"/></geometry></collision>
  </link>
  <link name="arm">
    <inertial><mass value="0.1"/><inertia ixx="0.0005" iyy="0.0005" izz="0.0005" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.08 0.04 0.02"/></geometry></collision>
  </link>
  <joint name="hinge" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0.05 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="2.0" velocity="5.0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    # Omitting self_collision in hand-written object.yaml disables internal link collisions.
    (obj_dir / "object.yaml").write_text(
        "name: mini_bot\nmodel: model.urdf\nspawn_z: 0.1\n",
        encoding="utf-8",
    )
    spec_default = get_object_spec("mini_bot", objects_dir=tmp_path)
    assert spec_default.self_collision is False
    model_default = load_object_mjspec(spec_default).compile()
    colliding_default = [
        gid
        for gid in range(model_default.ngeom)
        if model_default.geom_contype[gid] or model_default.geom_conaffinity[gid]
    ]
    assert colliding_default
    for gid in colliding_default:
        assert model_default.geom_contype[gid] == 0
        assert model_default.geom_conaffinity[gid] == 1

    # Explicitly setting self_collision: true preserves internal collision masks.
    (obj_dir / "object.yaml").write_text(
        "name: mini_bot\nmodel: model.urdf\nspawn_z: 0.1\nself_collision: true\n",
        encoding="utf-8",
    )
    spec_enabled = get_object_spec("mini_bot", objects_dir=tmp_path)
    assert spec_enabled.self_collision is True
    model_enabled = load_object_mjspec(spec_enabled).compile()
    assert any(model_enabled.geom_contype[gid] != 0 for gid in range(model_enabled.ngeom))


def test_import_lightweight_crawler_stability_guard_and_tiny_urdf_damping(tmp_path: Path) -> None:
    """Imported lightweight 45g-link / 2.0 N*m-servo URDF stays QACC-stable for 500+ harsh steps."""
    urdf_path = tmp_path / "st3215_crawler.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="st3215_crawler">
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.26"/>
      <inertia ixx="0.000144" ixy="0" ixz="0" iyy="0.000300" iyz="0" izz="0.000368"/>
    </inertial>
    <collision><geometry><box size="0.110 0.070 0.042"/></geometry></collision>
  </link>
  <link name="front_leg">
    <inertial>
      <origin xyz="0.0425 0 0" rpy="0 0 0"/>
      <mass value="0.045"/>
      <inertia ixx="0.000018" ixy="0" ixz="0" iyy="0.000028" iyz="0" izz="0.000044"/>
    </inertial>
    <collision><origin xyz="0.0425 0 0"/><geometry><box size="0.085 0.068 0.014"/></geometry></collision>
    <collision><origin xyz="0.085 0 0" rpy="1.57079632679 0 0"/><geometry><cylinder radius="0.009" length="0.068"/></geometry></collision>
  </link>
  <link name="rear_leg">
    <inertial>
      <origin xyz="-0.0425 0 0" rpy="0 0 0"/>
      <mass value="0.045"/>
      <inertia ixx="0.000018" ixy="0" ixz="0" iyy="0.000028" iyz="0" izz="0.000044"/>
    </inertial>
    <collision><origin xyz="-0.0425 0 0"/><geometry><box size="0.085 0.068 0.014"/></geometry></collision>
    <collision><origin xyz="-0.085 0 0" rpy="1.57079632679 0 0"/><geometry><cylinder radius="0.009" length="0.068"/></geometry></collision>
  </link>
  <joint name="front_hinge" type="revolute">
    <parent link="base_link"/><child link="front_leg"/>
    <origin xyz="0.055 0 0" rpy="0 0.6 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.9" upper="0.9" effort="2.0" velocity="6.0"/>
    <dynamics damping="0.001" friction="0.0"/>
  </joint>
  <joint name="rear_hinge" type="revolute">
    <parent link="base_link"/><child link="rear_leg"/>
    <origin xyz="-0.055 0 0" rpy="0 -0.6 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.9" upper="0.9" effort="2.0" velocity="6.0"/>
    <dynamics damping="0.001" friction="0.0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    scaffold_urdf_object(urdf_path, name="st3215_crawler", objects_dir=tmp_path)
    spec = get_object_spec("st3215_crawler", objects_dir=tmp_path)
    assert spec.self_collision is False
    assert spec.joint_armature is not None and spec.joint_armature > 0.0
    assert spec.joint_damping is not None and spec.joint_damping > 0.05

    # Measure raw link inertia without armature and verify the explicit kv stability bound.
    raw_spec = replace(spec, joint_armature=None, joint_damping=None)
    raw_model = load_object_mjspec(raw_spec).compile()
    raw_min_inertia = float(np.min(raw_model.dof_M0))
    for act in spec.actuators:
        assert act.kv * 0.004 / (raw_min_inertia + spec.joint_armature) <= 0.25 + 1e-9

    warnings_seen: list[str] = []
    mujoco.set_mju_user_warning(warnings_seen.append)
    env = ItWalksEnv(spec)
    try:
        # Tiny URDF <dynamics damping="0.001"/> must NOT prevent spec.joint_damping from applying,
        # and polynomial quadratic/cubic damping terms must stay 0 in MuJoCo 4.x.
        assert np.allclose(env.model.dof_damping[env.obj_slice.joint_qvel_adrs], spec.joint_damping)
        if hasattr(env.model, "dof_dampingpoly"):
            assert np.all(env.model.dof_dampingpoly == 0.0)
        assert np.allclose(env.model.dof_armature[env.obj_slice.joint_qvel_adrs], spec.joint_armature)

        # 1. 600 steps of harsh 50 Hz (-1)^step bang-bang actuation.
        env.reset(seed=0)
        for step in range(600):
            obs, rew, _, _, info = env.step(np.full(env.act_dim, (-1.0) ** step, dtype=np.float32))
            assert not info.get("unstable", False)
            assert np.all(np.isfinite(obs))
            assert np.isfinite(rew)

        # 2. 600 steps of random full-range actuation.
        env.reset(seed=1)
        rng = np.random.default_rng(123)
        for _ in range(600):
            act = rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32)
            obs, rew, _, _, info = env.step(act)
            assert not info.get("unstable", False)
            assert np.all(np.isfinite(obs))
            assert np.isfinite(rew)

        assert not warnings_seen, f"Unexpected MuJoCo warnings: {warnings_seen}"
    finally:
        env.close()
        mujoco.set_mju_user_warning(None)


@pytest.mark.parametrize(
    "object_name",
    ["laptop", "stapler", "desk_lamp", "desk_lamp_st3215", "real_desk_lamp", "filing_cabinet"],
)
def test_builtin_urdf_joint_damping_only_sets_linear_term(object_name: str) -> None:
    """spec.joint_damping sets only linear damping (never MuJoCo 4.x quadratic/cubic damping)."""
    warnings_seen: list[str] = []
    mujoco.set_mju_user_warning(warnings_seen.append)
    env = ItWalksEnv(object_name)
    try:
        if hasattr(env.model, "dof_dampingpoly"):
            assert np.all(env.model.dof_dampingpoly == 0.0)
        rng = np.random.default_rng(0)
        env.reset(seed=0)
        for step in range(400):
            act = (
                np.full(env.act_dim, (-1.0) ** step, dtype=np.float32)
                if step < 200
                else rng.uniform(-1.0, 1.0, size=env.act_dim).astype(np.float32)
            )
            obs, rew, _, _, info = env.step(act)
            assert not info.get("unstable", False)
            assert np.all(np.isfinite(obs))
            assert np.isfinite(rew)
        assert not warnings_seen, f"Unexpected MuJoCo warnings on {object_name}: {warnings_seen}"
    finally:
        env.close()
        mujoco.set_mju_user_warning(None)


def test_object_yaml_ppo_defaults_parsing_and_validation(tmp_path: Path) -> None:
    """object.yaml parses optional default_envs and default_hidden_dim and rejects invalid values."""
    # Built-in defaults match tuned per-object configs.
    desk_lamp = get_object_spec("desk_lamp")
    assert desk_lamp.default_envs == 16
    assert desk_lamp.default_hidden_dim is None

    real_lamp = get_object_spec("real_desk_lamp")
    assert real_lamp.default_envs == 16
    assert real_lamp.default_hidden_dim is None

    laptop = get_object_spec("laptop")
    assert laptop.default_envs is None
    assert laptop.default_hidden_dim is None

    # Custom object.yaml specifying both fields.
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="custom_defaults_bot", objects_dir=tmp_path)
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["default_steps"] = 123456
    raw_cfg["default_envs"] = 12
    raw_cfg["default_hidden_dim"] = 96
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    spec = get_object_spec("custom_defaults_bot", objects_dir=tmp_path)
    assert spec.default_steps == 123456
    assert spec.default_envs == 12
    assert spec.default_hidden_dim == 96
    assert resolve_object_ppo_defaults(spec) == (123456, 12, 96)
    assert resolve_object_ppo_defaults(spec, steps=500, envs=2, hidden_dim=32) == (500, 2, 32)

    # Invalid values (non-positive ints or bools) raise ValueError / TypeError.
    for key in ("default_envs", "default_hidden_dim"):
        for bad_value, exc_type in ((0, ValueError), (-4, ValueError), (True, TypeError)):
            bad_cfg = dict(raw_cfg)
            bad_cfg[key] = bad_value
            cfg_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
            with pytest.raises(exc_type, match=key):
                get_object_spec("custom_defaults_bot", objects_dir=tmp_path)


def test_gitignore_allows_objects_and_readme_documents_checkpoint_metric() -> None:
    """Built-in/new object files under objects/ are not git-ignored, while caches stay ignored, and README matches default best.pt selection."""
    repo_root = Path(__file__).resolve().parents[1]

    gitignore_lines = [
        line.strip()
        for line in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert "objects/" not in gitignore_lines
    assert "/objects/" not in gitignore_lines

    if shutil.which("git") and (repo_root / ".git").exists():
        for tracked_or_new in (
            "objects/desk_lamp/reward.py",
            "objects/new_object/object.yaml",
        ):
            res = subprocess.run(
                ["git", "check-ignore", tracked_or_new],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 1, f"{tracked_or_new} should not be git-ignored"

        for generated_clutter in (
            "objects/desk_lamp/__pycache__/",
            "objects/desk_lamp/__pycache__/reward.cpython-311.pyc",
            "objects/.DS_Store",
        ):
            res = subprocess.run(
                ["git", "check-ignore", generated_clutter],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"{generated_clutter} should remain git-ignored"

    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "whenever mean distance improves" not in readme
    assert "--checkpoint-metric" in readme
    assert "`return` by default, or `distance` with `--checkpoint-metric distance`" in readme


def test_domain_randomization_yaml_parsing_and_validation(tmp_path: Path) -> None:
    """object.yaml parses optional domain_randomization (default None) and rejects invalid configs."""
    for builtin in ("laptop", "desk_lamp", "3d_printer"):
        assert get_object_spec(builtin).domain_randomization is None

    real_lamp_dr = get_object_spec("real_desk_lamp").domain_randomization
    assert real_lamp_dr is not None
    assert real_lamp_dr.is_active is True
    assert real_lamp_dr.imu_noise_std == pytest.approx(0.04)

    # Experimental DR variant shares real_desk_lamp's URDF and configures active domain randomization.
    real_dr_spec = get_object_spec("real_desk_lamp_dr")
    assert real_dr_spec.model_path == get_object_spec("real_desk_lamp").model_path
    assert real_dr_spec.domain_randomization is not None
    assert real_dr_spec.domain_randomization.is_active is True
    assert real_dr_spec.domain_randomization.friction_scale == (0.6, 1.4)
    assert real_dr_spec.domain_randomization.mass_scale == (0.85, 1.15)
    assert real_dr_spec.domain_randomization.action_delay_steps == 2
    assert real_dr_spec.domain_randomization.imu_noise_std == pytest.approx(0.03)

    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="dr_laptop", objects_dir=tmp_path)
    cfg_path = dest / "object.yaml"
    base_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # Omitted -> None.
    assert get_object_spec("dr_laptop", objects_dir=tmp_path).domain_randomization is None

    # Empty mapping -> inactive default config.
    cfg = dict(base_cfg, domain_randomization={})
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    spec_empty = get_object_spec("dr_laptop", objects_dir=tmp_path)
    assert spec_empty.domain_randomization == DomainRandomizationConfig()
    assert spec_empty.domain_randomization is not None
    assert spec_empty.domain_randomization.is_active is False

    # Full valid config parses cleanly.
    cfg = dict(
        base_cfg,
        domain_randomization={
            "friction_scale": [0.6, 1.4],
            "mass_scale": [0.85, 1.15],
            "action_delay_min_steps": 1,
            "action_delay_steps": 2,
            "imu_noise_std": 0.02,
            "push_interval_steps": 100,
            "push_vel_std": 0.15,
        },
    )
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    spec_full = get_object_spec("dr_laptop", objects_dir=tmp_path)
    dr = spec_full.domain_randomization
    assert dr is not None
    assert dr.enabled is True
    assert dr.is_active is True
    assert dr.friction_scale == (0.6, 1.4)
    assert dr.mass_scale == (0.85, 1.15)
    assert dr.action_delay_min_steps == 1
    assert dr.action_delay_steps == 2
    assert dr.imu_noise_std == pytest.approx(0.02)
    assert dr.push_interval_steps == 100
    assert dr.push_vel_std == pytest.approx(0.15)

    # Explicit enabled: false parses and marks config inactive.
    cfg["domain_randomization"]["enabled"] = False
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    spec_disabled = get_object_spec("dr_laptop", objects_dir=tmp_path)
    assert spec_disabled.domain_randomization is not None
    assert spec_disabled.domain_randomization.enabled is False
    assert spec_disabled.domain_randomization.is_active is False

    # Invalid YAML structures and values raise clear TypeError / ValueError.
    invalid_cases: list[tuple[object, type[Exception]]] = [
        (["not", "a", "dict"], TypeError),
        (True, TypeError),
        ({"unknown_field": 1}, ValueError),
        ({"enabled": "yes"}, TypeError),
        ({"friction_scale": [0.5]}, ValueError),
        ({"friction_scale": [1.2, 0.8]}, ValueError),
        ({"friction_scale": [0.0, 1.2]}, ValueError),
        ({"friction_scale": [-0.5, 1.2]}, ValueError),
        ({"friction_scale": [True, 1.2]}, TypeError),
        ({"friction_scale": [0.5, float("inf")]}, ValueError),
        ({"mass_scale": [0.8, 0.7]}, ValueError),
        ({"mass_scale": [0.0, 1.0]}, ValueError),
        ({"action_delay_steps": -1}, ValueError),
        ({"action_delay_steps": 1.5}, TypeError),
        ({"action_delay_steps": True}, TypeError),
        ({"action_delay_min_steps": -1, "action_delay_steps": 1}, ValueError),
        ({"action_delay_min_steps": 2, "action_delay_steps": 1}, ValueError),
        ({"action_delay_min_steps": True, "action_delay_steps": 1}, TypeError),
        ({"imu_noise_std": -0.01}, ValueError),
        ({"imu_noise_std": float("nan")}, ValueError),
        ({"imu_noise_std": False}, TypeError),
        ({"push_interval_steps": -5}, ValueError),
        ({"push_interval_steps": True}, TypeError),
        ({"push_vel_std": -0.1}, ValueError),
        ({"push_vel_std": float("inf")}, ValueError),
        ({"push_vel_std": False}, TypeError),
    ]
    for bad_dr, exc_type in invalid_cases:
        bad_cfg = dict(base_cfg, domain_randomization=bad_dr)
        cfg_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
        with pytest.raises(exc_type):
            get_object_spec("dr_laptop", objects_dir=tmp_path)
