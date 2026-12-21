"""Physics, URDF/MJCF loader, CleanRL PPO, and multi-object race tests."""

from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml
from typer.testing import CliRunner

from itwalks.bench import (
    MAX_EXPLICIT_KP_RATIO,
    MAX_EXPLICIT_KV_RATIO,
    audit_implicitfast_stability,
    benchmark_object,
    format_benchmark_report,
)
from itwalks.cli import app as cli_app
from itwalks.env import ItWalksEnv
from itwalks.export import export_policy
from itwalks.ppo import (
    DeterministicEvalResult,
    PPOConfig,
    _compute_gae,
    evaluate_policy_deterministic,
    load_policy,
    resolve_object_ppo_defaults,
    select_policy_action,
    train_ppo,
)
from itwalks.race import run_race
from itwalks.registry import ActuatorConfig, ObjectSpec, get_object_spec, list_objects
from itwalks.render import draw_video_overlay
from itwalks.rewards import RewardContext, default_reward
from itwalks.scene_builder import (
    build_race_model,
    build_single_object_model,
    compute_object_observation,
    describe_observation_layout,
    map_normalized_action,
)
from itwalks.urdf_loader import load_object_mjspec, scaffold_urdf_object

ALL_OBJECT_NAMES = [
    "3d_printer",
    "desk_lamp",
    "filing_cabinet",
    "laptop",
    "office_chair",
    "poppy",
    "stapler",
    "random_blob_4",
]


def test_registry_discovers_builtin_objects() -> None:
    names = {spec.name for spec in list_objects()}
    expected = {
        "3d_printer",
        "desk_lamp",
        "filing_cabinet",
        "laptop",
        "office_chair",
        "poppy",
        "stapler",
    }
    assert expected.issubset(names)


@pytest.mark.parametrize("object_name", ALL_OBJECT_NAMES)
def test_object_env_steps_without_nans(object_name: str) -> None:
    env = ItWalksEnv(object_name)
    try:
        obs, info = env.reset(seed=0)
        assert obs.shape == env.observation_space.shape
        assert np.all(np.isfinite(obs))
        assert env.act_dim >= 1
        assert len(env.obj_slice.joint_qpos_adrs) >= 1
        assert len(env.obj_slice.joint_qvel_adrs) == len(env.obj_slice.joint_qpos_adrs)

        for step in range(40):
            action = np.sin(np.full(env.act_dim, step * 0.25, dtype=np.float32))
            obs, reward, terminated, truncated, info = env.step(action)
            assert np.all(np.isfinite(obs))
            assert np.isfinite(reward)
            assert not info.get("unstable", False)
            if terminated or truncated:
                break
    finally:
        env.close()


def test_race_model_matches_solo_observation_dimensions() -> None:
    racers = ["laptop", "3d_printer", "office_chair", "stapler", "random_blob_4"]
    specs = [get_object_spec(n) for n in racers]
    model, slices = build_race_model(specs, lane_spacing=1.8, chaotic=False)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    for obj_slice in slices:
        solo_env = ItWalksEnv(obj_slice.spec)
        try:
            solo_obs, _ = solo_env.reset(seed=0)
            race_obs = compute_object_observation(
                model, data, obj_slice, np.zeros(len(obj_slice.actuator_ids), dtype=np.float32)
            )
            assert race_obs.shape == solo_obs.shape
            assert len(obj_slice.actuator_ids) == solo_env.act_dim
        finally:
            solo_env.close()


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
def test_import_poppy_stays_stable_at_full_actuation(tmp_path: Path, seed: int) -> None:
    source = Path("objects/poppy/model.urdf").resolve()
    scaffold_urdf_object(source, "imported", tmp_path)
    spec = get_object_spec("imported", objects_dir=tmp_path)
    # The importer copies the URDF only. Resolve the original relative mesh paths.
    spec.model_path = source
    env = ItWalksEnv(spec)
    try:
        env.reset(seed=seed)
        for step in range(100):
            _, _, _, _, info = env.step(np.full(env.act_dim, (-1.0) ** step))
            assert not info.get("unstable", False)
    finally:
        env.close()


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


def test_cleanrl_ppo_smoke_train_and_reload(tmp_path: Path) -> None:
    cfg = PPOConfig(
        total_timesteps=256,
        num_envs=1,
        num_steps=128,
        num_minibatches=4,
        update_epochs=2,
        hidden_dim=32,
        seed=7,
        checkpoint_dir=str(tmp_path),
    )
    ckpt_path = train_ppo("laptop", config=cfg)
    assert ckpt_path.is_file()

    # Verify --resume reloads weights & obs normalizer cleanly.
    resume_cfg = PPOConfig(
        total_timesteps=128,
        num_envs=1,
        num_steps=128,
        num_minibatches=4,
        update_epochs=1,
        seed=8,
        checkpoint_dir=str(tmp_path),
        resume=True,
    )
    resumed_path = train_ppo("laptop", config=resume_cfg)
    assert resumed_path.is_file()

    agent, obs_rms, meta = load_policy(resumed_path)
    assert meta["object_name"] == "laptop"

    env = ItWalksEnv("laptop")
    try:
        obs, _ = env.reset(seed=0)
        norm_obs = torch.tensor(obs_rms.normalize(obs), dtype=torch.float32).unsqueeze(0)
        action = agent.get_deterministic_action(norm_obs).squeeze(0).numpy()
        assert action.shape == (env.act_dim,)
        assert np.all(action >= -1.0) and np.all(action <= 1.0)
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


def test_per_object_custom_reward_py_is_discovered_and_used(tmp_path: Path) -> None:
    """An objects/<name>/reward.py overrides the default reward and termination logic."""
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="custom_rew_laptop", objects_dir=tmp_path)

    # Without reward.py, reward_path is None (falls back to default_reward).
    spec_default = get_object_spec("custom_rew_laptop", objects_dir=tmp_path)
    assert spec_default.reward_path is None

    # Adding reward.py auto-enables it on load.
    (dest / "reward.py").write_text(
        """from __future__ import annotations

def compute_reward(ctx):
    return 42.5 + float(ctx.step_count), ctx.step_count >= 2, {"custom_tag": 1.0}
""",
        encoding="utf-8",
    )
    spec_custom = get_object_spec("custom_rew_laptop", objects_dir=tmp_path)
    assert spec_custom.reward_path == (dest / "reward.py").resolve()

    env = ItWalksEnv(spec_custom)
    try:
        env.reset(seed=0)
        _, rew1, term1, _, info1 = env.step(np.zeros(env.act_dim, dtype=np.float32))
        assert rew1 == pytest.approx(43.5)
        assert not term1
        assert info1["custom_tag"] == 1.0

        _, rew2, term2, _, _ = env.step(np.zeros(env.act_dim, dtype=np.float32))
        assert rew2 == pytest.approx(44.5)
        assert term2
    finally:
        env.close()


def test_video_overlay_preserves_shape() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    out = draw_video_overlay(
        frame,
        title="Making non-walking objects walk (weirdly)",
        caption="Office chair\nrolls on its casters... then throws itself over",
        badge="Office chair  +1.25m",
        leaderboard=[("Office chair", 1.25), ("Stapler", -0.02)],
    )
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_gae_bootstraps_timeout_truncation_without_leaking_across_episodes() -> None:
    """Timeout truncations bootstrap V(final_obs) while still resetting GAE recursion."""
    gamma = 0.99
    gae_lambda = 0.95
    # 3 steps, 2 envs:
    # - env 0: truncated at step 1 (done at step 2 = 1.0) with final_obs value = 10.0
    # - env 1: truly terminated at step 1 (done at step 2 = 1.0) with bootstrap = 0.0
    rewards = torch.tensor([[1.0, 1.0], [1.0, 1.0], [5.0, 5.0]], dtype=torch.float32)
    values = torch.tensor([[2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=torch.float32)
    dones = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    bootstraps = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
    next_value = torch.tensor([6.0, 6.0], dtype=torch.float32)
    next_done = torch.tensor([0.0, 0.0], dtype=torch.float32)

    advantages, returns = _compute_gae(
        rewards=rewards,
        values=values,
        dones=dones,
        bootstraps=bootstraps,
        next_value=next_value,
        next_done=next_done,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    # Step 1 (episode boundary): env 0 bootstraps gamma * 10.0; env 1 gets 0 bootstrap.
    # Neither env leaks step 2's advantage backward across the episode boundary.
    expected_adv1_trunc = 1.0 + gamma * 10.0 - 3.0
    expected_adv1_term = 1.0 - 3.0
    assert float(advantages[1, 0]) == pytest.approx(expected_adv1_trunc, rel=1e-5)
    assert float(advantages[1, 1]) == pytest.approx(expected_adv1_term, rel=1e-5)
    assert float(returns[1, 0]) == pytest.approx(1.0 + gamma * 10.0, rel=1e-5)
    assert float(returns[1, 1]) == pytest.approx(1.0, rel=1e-5)

    # Step 0 propagates step 1's advantage with gamma * gae_lambda.
    expected_adv0_trunc = (1.0 + gamma * 3.0 - 2.0) + gamma * gae_lambda * expected_adv1_trunc
    expected_adv0_term = (1.0 + gamma * 3.0 - 2.0) + gamma * gae_lambda * expected_adv1_term
    assert float(advantages[0, 0]) == pytest.approx(expected_adv0_trunc, rel=1e-5)
    assert float(advantages[0, 1]) == pytest.approx(expected_adv0_term, rel=1e-5)


def test_ppo_checkpoint_metric_and_async_same_step_autoreset(tmp_path: Path) -> None:
    """PPO supports configurable checkpoint_metric and AsyncVectorEnv SAME_STEP autoreset."""
    for metric in ("return", "distance"):
        ckpt_dir = tmp_path / metric
        cfg = PPOConfig(
            total_timesteps=256,
            num_envs=2,
            num_steps=64,
            num_minibatches=4,
            update_epochs=1,
            hidden_dim=32,
            seed=11,
            checkpoint_dir=str(ckpt_dir),
            checkpoint_metric=metric,  # type: ignore[arg-type]
        )
        best_path = train_ppo("laptop", config=cfg)
        assert best_path.is_file()
        _, _, meta = load_policy(best_path)
        assert meta["config"]["checkpoint_metric"] == metric

    with pytest.raises(ValueError, match="Unsupported checkpoint_metric"):
        train_ppo(
            "laptop",
            config=PPOConfig(
                total_timesteps=16,
                num_envs=1,
                num_steps=16,
                checkpoint_dir=str(tmp_path / "bad"),
                checkpoint_metric="bogus",  # type: ignore[arg-type]
            ),
        )


def test_reset_clamps_joint_limits_perturbs_yaw_and_holds_asymmetric_ctrl() -> None:
    """reset() clamps perturbed joints to limits, perturbs root yaw, and holds asymmetric ctrl."""
    # Asymmetric joint whose neutral qpos0=1.0 sits inside [0.8, 1.2], far from 0.0,
    # plus a boundary-limited joint starting right at its lower limit 0.0.
    mjcf = """<mujoco model="asym_arm">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <geom type="box" size="0.2 0.2 0.1" mass="5.0"/>
      <body name="arm" pos="0 0 0.12">
        <joint name="shoulder" type="hinge" axis="0 1 0" limited="true" range="0.8 1.2" ref="1.0"/>
        <geom type="box" pos="0.15 0 0" size="0.15 0.02 0.02" mass="0.2"/>
        <body name="tip" pos="0.30 0 0">
          <joint name="wrist" type="hinge" axis="0 1 0" limited="true" range="0.0 0.5" ref="0.0"/>
          <geom type="box" pos="0.05 0 0" size="0.05 0.015 0.015" mass="0.05"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>"""
    spec = ObjectSpec(
        name="asym_arm",
        display_name="Asym Arm",
        caption="test",
        format="mjcf",
        model_xml=mjcf,
        spawn_z=0.11,
        actuators=[
            ActuatorConfig(
                joint="shoulder",
                type="position",
                kp=80.0,
                kv=4.0,
                forcerange=(-40.0, 40.0),
                ctrlrange=(0.8, 1.2),
            ),
            ActuatorConfig(
                joint="wrist",
                type="position",
                kp=40.0,
                kv=2.0,
                forcerange=(-20.0, 20.0),
                ctrlrange=(0.0, 0.5),
            ),
        ],
    )
    env = ItWalksEnv(spec)
    try:
        yaws: list[float] = []
        for seed in range(12):
            env.reset(seed=seed)
            q_shoulder = float(env.data.qpos[env.obj_slice.joint_qpos_adrs[0]])
            q_wrist = float(env.data.qpos[env.obj_slice.joint_qpos_adrs[1]])
            # Clamped inside limits and held near 1.0 (not pulled toward 0.0 during settling).
            assert 0.8 <= q_shoulder <= 1.2
            assert 0.9 <= q_shoulder <= 1.1
            assert 0.8 <= float(env.data.ctrl[env.obj_slice.actuator_ids[0]]) <= 1.2
            # Boundary joint starting at 0.0 must not have a negative settling target.
            assert 0.0 <= float(env.data.ctrl[env.obj_slice.actuator_ids[1]]) <= 0.5
            assert q_wrist >= -1e-2

            quat = env.data.qpos[env.obj_slice.root_qpos_adr + 3 : env.obj_slice.root_qpos_adr + 7]
            yaw = float(2.0 * np.arctan2(quat[3], quat[0]))
            yaws.append(yaw)
            assert abs(yaw) <= 0.08
        # Different seeds should produce distinct root yaw perturbations.
        assert max(yaws) - min(yaws) > 1e-3
    finally:
        env.close()


def test_observation_is_yaw_and_lateral_position_invariant() -> None:
    """Rotating root pose & velocities around world Z and shifting XY leaves obs unchanged."""
    env = ItWalksEnv("laptop")
    try:
        env.reset(seed=0)
        qpos_adr = env.obj_slice.root_qpos_adr
        qvel_adr = env.obj_slice.root_qvel_adr

        # Give non-zero linear & angular velocity and an arbitrary action.
        env.data.qvel[qvel_adr : qvel_adr + 6] = [0.6, -0.2, 0.1, 0.05, -0.1, 0.3]
        mujoco.mj_forward(env.model, env.data)
        prev_action = np.array([0.25], dtype=np.float32)
        obs_base = compute_object_observation(env.model, env.data, env.obj_slice, prev_action)

        # Rotate root quaternion and world velocities by +73 deg around world Z, and shift X/Y.
        yaw = np.deg2rad(73.0)
        c, s = np.cos(yaw), np.sin(yaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        yaw_quat = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)

        env.data.qpos[qpos_adr] += 3.5
        env.data.qpos[qpos_adr + 1] -= 2.2
        rotated_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(rotated_quat, yaw_quat, env.data.qpos[qpos_adr + 3 : qpos_adr + 7])
        env.data.qpos[qpos_adr + 3 : qpos_adr + 7] = rotated_quat
        # MuJoCo freejoint qvel[0:3] is world-frame linear velocity, while qvel[3:6]
        # is already in the root body's local frame (unchanged by a rigid world-Z yaw).
        env.data.qvel[qvel_adr : qvel_adr + 3] = rz @ env.data.qvel[qvel_adr : qvel_adr + 3]
        mujoco.mj_forward(env.model, env.data)

        obs_rotated = compute_object_observation(env.model, env.data, env.obj_slice, prev_action)
        assert np.allclose(obs_base, obs_rotated, atol=1e-5)
    finally:
        env.close()


def test_race_respects_per_object_frame_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_race queries each racer's policy at its own spec.frame_skip cadence."""
    base_laptop = get_object_spec("laptop")
    fast_spec = replace(base_laptop, name="fast_laptop", frame_skip=2)
    slow_spec = replace(base_laptop, name="slow_laptop", frame_skip=5)
    spec_map = {"fast_laptop": fast_spec, "slow_laptop": slow_spec}

    monkeypatch.setattr("itwalks.race.get_object_spec", lambda name: spec_map[name])

    call_counts = [0, 0]
    sentinel_agents = [object(), object()]

    def fake_load_policy(ckpt_path: Path, device: str = "cpu"):
        idx = 0 if "fast_laptop" in str(ckpt_path) else 1
        return sentinel_agents[idx], object(), {}

    def fake_select_action(agent, rms, obs, stochastic: bool = False):
        idx = 0 if agent is sentinel_agents[0] else 1
        call_counts[idx] += 1
        return np.zeros(1, dtype=np.float32)

    monkeypatch.setattr("itwalks.race.load_policy", fake_load_policy)
    monkeypatch.setattr("itwalks.race.select_policy_action", fake_select_action)
    monkeypatch.setattr(Path, "is_file", lambda self: True)

    # 4 steps * tick_substeps(=5 at 50 fps, dt=0.004) = 20 total substeps (0..19):
    # - fast_laptop (frame_skip=2) acts on 0,2,4,...,18 -> 10 calls
    # - slow_laptop (frame_skip=5) acts on 0,5,10,15 -> 4 calls
    results = run_race(
        ["fast_laptop", "slow_laptop"],
        output_path=None,
        steps=4,
        fps=50,
    )
    assert len(results) == 2
    assert call_counts == [10, 4]


def test_poppy_reward_upper_body_cost_independent_of_actuator_order() -> None:
    """Poppy's upper-body action penalty resolves joints by name rather than action[:15]."""
    spec_normal = get_object_spec("poppy")
    spec_reversed = replace(spec_normal, actuators=list(reversed(spec_normal.actuators)))

    env_normal = ItWalksEnv(spec_normal)
    env_reversed = ItWalksEnv(spec_reversed)
    try:
        env_normal.reset(seed=0)
        env_reversed.reset(seed=0)
        # Synchronize exact MuJoCo state between both envs.
        env_reversed.data.qpos[:] = env_normal.data.qpos
        env_reversed.data.qvel[:] = env_normal.data.qvel
        mujoco.mj_forward(env_reversed.model, env_reversed.data)
        env_reversed.prev_pos = env_normal.prev_pos.copy()
        env_reversed.start_x = env_normal.start_x

        # Non-zero action only on leg joints (Revolute_16..25) vs upper body (Revolute_1..15).
        rng = np.random.default_rng(123)
        action_normal = rng.uniform(-0.5, 0.5, size=env_normal.act_dim).astype(np.float32)
        action_reversed = action_normal[::-1].copy()

        _, rew_normal, term_normal, _, _ = env_normal.step(action_normal)
        _, rew_reversed, term_reversed, _, _ = env_reversed.step(action_reversed)
        assert term_normal == term_reversed
        assert rew_normal == pytest.approx(rew_reversed, rel=1e-5, abs=1e-5)
    finally:
        env_normal.close()
        env_reversed.close()


def test_obs_modes_dimensions_and_sensor_invariance(tmp_path: Path) -> None:
    """full, imu, and servo_only expose only the sensors available in each mode."""
    # Hardware-ready defaults out of the box.
    default_cfg = PPOConfig()
    assert default_cfg.hidden_dim == 64
    assert default_cfg.num_steps == 128
    assert default_cfg.ent_coef == 0.0
    assert get_object_spec("laptop").obs_mode == "imu"

    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="imu_laptop", objects_dir=tmp_path)
    cfg = yaml.safe_load((dest / "object.yaml").read_text(encoding="utf-8"))
    assert cfg["obs_mode"] == "imu"
    cfg["obs_mode"] = "servo_only"
    (dest / "object.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    spec_yaml = get_object_spec("imu_laptop", objects_dir=tmp_path)
    assert spec_yaml.obs_mode == "servo_only"

    cfg["obs_mode"] = "invalid_mode"
    (dest / "object.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported obs_mode"):
        get_object_spec("imu_laptop", objects_dir=tmp_path)

    env = ItWalksEnv("laptop")
    try:
        env.reset(seed=0)
        qpos_adr = env.obj_slice.root_qpos_adr
        qvel_adr = env.obj_slice.root_qvel_adr
        n_j = len(env.obj_slice.joint_qpos_adrs)
        n_a = len(env.obj_slice.actuator_ids)
        prev = np.array([0.3], dtype=np.float32)

        obs_full_0 = compute_object_observation(env.model, env.data, env.obj_slice, prev, "full")
        obs_imu_0 = compute_object_observation(env.model, env.data, env.obj_slice, prev, "imu")
        obs_srv_0 = compute_object_observation(
            env.model, env.data, env.obj_slice, prev, "servo_only"
        )
        assert obs_full_0.shape == (describe_observation_layout("full", n_j, n_a)[-1]["end"],)
        assert obs_imu_0.shape == (describe_observation_layout("imu", n_j, n_a)[-1]["end"],)
        assert obs_srv_0.shape == (describe_observation_layout("servo_only", n_j, n_a)[-1]["end"],)
        assert obs_full_0.shape[0] - obs_imu_0.shape[0] == 4  # z(1) + lin_vel(3)
        assert obs_imu_0.shape[0] - obs_srv_0.shape[0] == 6  # gravity(3) + ang_vel(3)

        # Changing z and linear velocity affects only `full`, not `imu` or `servo_only`.
        env.data.qpos[qpos_adr + 2] += 0.5
        env.data.qvel[qvel_adr : qvel_adr + 3] = [1.2, -0.4, 0.8]
        mujoco.mj_forward(env.model, env.data)
        obs_full_1 = compute_object_observation(env.model, env.data, env.obj_slice, prev, "full")
        obs_imu_1 = compute_object_observation(env.model, env.data, env.obj_slice, prev, "imu")
        obs_srv_1 = compute_object_observation(
            env.model, env.data, env.obj_slice, prev, "servo_only"
        )
        assert not np.allclose(obs_full_0, obs_full_1)
        assert np.allclose(obs_imu_0, obs_imu_1)
        assert np.allclose(obs_srv_0, obs_srv_1)

        # Pitching the base and adding angular velocity affects `imu`, not `servo_only`.
        pitch = 0.4
        env.data.qpos[qpos_adr + 3 : qpos_adr + 7] = [np.cos(0.5 * pitch), 0.0, np.sin(0.5 * pitch), 0.0]
        env.data.qvel[qvel_adr + 3 : qvel_adr + 6] = [0.2, -0.7, 0.5]
        mujoco.mj_forward(env.model, env.data)
        obs_imu_2 = compute_object_observation(env.model, env.data, env.obj_slice, prev, "imu")
        obs_srv_2 = compute_object_observation(
            env.model, env.data, env.obj_slice, prev, "servo_only"
        )
        assert not np.allclose(obs_imu_1, obs_imu_2)
        assert np.allclose(obs_srv_1, obs_srv_2)
    finally:
        env.close()


@pytest.mark.parametrize("obs_mode", ["full", "imu", "servo_only"])
def test_train_resume_and_export_parity_python_and_c99(tmp_path: Path, obs_mode: str) -> None:
    """Train with obs_mode, export standalone bundle, and verify PyTorch == Python == C99."""
    ckpt_dir = tmp_path / "ckpts"
    cfg = PPOConfig(
        total_timesteps=128,
        num_envs=1,
        num_steps=64,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=5,
        checkpoint_dir=str(ckpt_dir),
        obs_mode=obs_mode,  # type: ignore[arg-type]
    )
    ckpt_path = train_ppo("laptop", config=cfg)
    agent, obs_rms, meta = load_policy(ckpt_path)
    assert meta["obs_mode"] == obs_mode

    # Resuming with obs_mode=None inherits checkpoint obs_mode; conflicting mode raises ValueError.
    train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=6,
            checkpoint_dir=str(ckpt_dir),
            resume=True,
        ),
    )
    other_mode = "imu" if obs_mode != "imu" else "servo_only"
    with pytest.raises(ValueError, match="obs_mode"):
        train_ppo(
            "laptop",
            config=PPOConfig(
                total_timesteps=64,
                num_envs=1,
                num_steps=64,
                num_minibatches=2,
                update_epochs=1,
                hidden_dim=16,
                seed=7,
                checkpoint_dir=str(ckpt_dir),
                obs_mode=other_mode,  # type: ignore[arg-type]
                resume=True,
            ),
        )

    # Race runner loads checkpoint and honors its saved obs_mode.
    race_results = run_race(["laptop"], output_path=None, checkpoint_dir=ckpt_dir, steps=3)
    assert len(race_results) == 1 and race_results[0].trained

    # Export via CLI command and verify generated artifacts.
    out_dir = tmp_path / f"export_{obs_mode}"
    runner = CliRunner()
    cli_res = runner.invoke(
        cli_app,
        ["export", "laptop", "--out", str(out_dir), "--checkpoint-dir", str(ckpt_dir)],
    )
    assert cli_res.exit_code == 0, cli_res.output
    for fname in ("policy.json", "policy.h", "policy.py", "policy_torch.py", "policy.pt", "README.md"):
        assert (out_dir / fname).is_file()
    readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "policy.pt" in readme_text
    assert "policy_torch.py" in readme_text

    # Verify standalone policy_torch.py has no itwalks/mujoco imports and runs with only policy.pt.
    torch_runner_src = (out_dir / "policy_torch.py").read_text(encoding="utf-8")
    assert "import itwalks" not in torch_runner_src
    assert "from itwalks" not in torch_runner_src
    assert "import mujoco" not in torch_runner_src
    isolated_torch_dir = tmp_path / f"isolated_torch_{obs_mode}"
    isolated_torch_dir.mkdir()
    shutil.copy2(out_dir / "policy_torch.py", isolated_torch_dir / "policy_torch.py")
    shutil.copy2(out_dir / "policy.pt", isolated_torch_dir / "policy.pt")

    torch_mod_spec = importlib.util.spec_from_file_location(
        f"exported_policy_torch_{obs_mode}", isolated_torch_dir / "policy_torch.py"
    )
    assert torch_mod_spec is not None and torch_mod_spec.loader is not None
    exported_torch_mod = importlib.util.module_from_spec(torch_mod_spec)
    torch_mod_spec.loader.exec_module(exported_torch_mod)
    torch_policy = exported_torch_mod.ItWalksTorchPolicy()
    assert torch_policy.obs_mode == obs_mode
    assert torch_policy.obs_dim == meta["obs_dim"]
    assert torch_policy.act_dim == meta["act_dim"]

    # Smoke-test policy_torch.py as a standalone CLI script.
    torch_cli_res = subprocess.run(
        [sys.executable, str(isolated_torch_dir / "policy_torch.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "(PyTorch)" in torch_cli_res.stdout

    payload = json.loads((out_dir / "policy.json").read_text(encoding="utf-8"))
    assert payload["obs_mode"] == obs_mode
    assert payload["imu_body"] is None
    assert payload["obs_dim"] == meta["obs_dim"]
    assert payload["act_dim"] == meta["act_dim"]
    assert payload["hidden_dim"] == 16
    assert '#define ITWALKS_IMU_BODY "root_body"' in (out_dir / "policy.h").read_text(encoding="utf-8")
    assert "root_body" in (out_dir / "README.md").read_text(encoding="utf-8")

    # Reload freshly exported checkpoint weights for exact parity comparison.
    agent, obs_rms, _ = load_policy(ckpt_path)

    # Load standalone policy.py dynamically (no ItWalks/PyTorch imports).
    mod_spec = importlib.util.spec_from_file_location(f"exported_policy_{obs_mode}", out_dir / "policy.py")
    assert mod_spec is not None and mod_spec.loader is not None
    exported_mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(exported_mod)
    py_policy = exported_mod.ItWalksPolicy(out_dir / "policy.json")

    env = ItWalksEnv("laptop", obs_mode=obs_mode)  # type: ignore[arg-type]
    try:
        env.reset(seed=3)
        dt = env.dt
        z_val = 0.25
        grav = [0.1, -0.05, -0.99]
        lin_vel = [0.3, -0.1, 0.02]
        ang_vel = [0.05, -0.2, 0.15]
        j_pos = [0.8]
        j_vel = [-1.4]

        # Multi-step parity across standalone policy.py, policy_torch.py, and select_policy_action.
        py_policy.reset()
        torch_policy.reset()
        prev_act = np.zeros(env.act_dim, dtype=np.float32)
        py_ctrls: list[list[float]] = []
        torch_ctrls: list[np.ndarray] = []
        for step_idx in range(3):
            t_sec = step_idx * dt
            obs_py = py_policy.build_obs(
                j_pos,
                j_vel,
                gravity_local=grav,
                ang_vel_local=ang_vel,
                z=z_val,
                lin_vel_local=lin_vel,
                prev_action=prev_act.tolist(),
                time_sec=t_sec,
            )
            obs_np = np.asarray(obs_py, dtype=np.float32)
            torch_act = select_policy_action(agent, obs_rms, obs_np, stochastic=False)
            py_act = np.asarray(py_policy.forward(obs_py), dtype=np.float32)
            pt_act = np.asarray(torch_policy.forward(obs_py), dtype=np.float32)
            assert np.allclose(py_act, torch_act, atol=1e-5)
            assert np.allclose(pt_act, torch_act, atol=1e-5)

            py_ctrl = py_policy.step(
                j_pos,
                j_vel,
                gravity_local=grav,
                ang_vel_local=ang_vel,
                z=z_val,
                lin_vel_local=lin_vel,
                dt=dt,
            )
            pt_ctrl = torch_policy.step(
                j_pos,
                j_vel,
                gravity_local=grav,
                ang_vel_local=ang_vel,
                z=z_val,
                lin_vel_local=lin_vel,
                dt=dt,
            )
            torch_ctrl = map_normalized_action(env.obj_slice, torch_act)
            assert np.allclose(py_ctrl, torch_ctrl, atol=1e-5)
            assert np.allclose(pt_ctrl, torch_ctrl, atol=1e-5)
            py_ctrls.append(py_ctrl)
            torch_ctrls.append(torch_ctrl)
            prev_act = torch_act
    finally:
        env.close()

    # Compile and execute generated C99 policy.h if a C compiler is installed.
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is not None:
        if obs_mode == "servo_only":
            c_step = "itwalks_policy_step(&st, jpos, jvel, dt, ctrl);"
        elif obs_mode == "imu":
            c_step = "itwalks_policy_step(&st, grav, avel, jpos, jvel, dt, ctrl);"
        else:
            c_step = "itwalks_policy_step(&st, 0.25f, grav, lvel, avel, jpos, jvel, dt, ctrl);"

        c_src = tmp_path / f"test_{obs_mode}.c"
        c_bin = tmp_path / f"test_{obs_mode}"
        c_src.write_text(
            f"""#include <stdio.h>
#include "policy.h"

int main(void) {{
    itwalks_policy_state_t st;
    itwalks_policy_reset(&st);
    const float grav[3] = {{0.1f, -0.05f, -0.99f}};
    const float lvel[3] = {{0.3f, -0.1f, 0.02f}};
    const float avel[3] = {{0.05f, -0.2f, 0.15f}};
    const float jpos[1] = {{0.8f}};
    const float jvel[1] = {{-1.4f}};
    const float dt = ITWALKS_CONTROL_DT;
    float ctrl[ITWALKS_ACT_DIM];
    (void)grav; (void)lvel; (void)avel;
    for (int k = 0; k < 3; ++k) {{
        {c_step}
        printf("%.8f\\n", ctrl[0]);
    }}
    return 0;
}}
""",
            encoding="utf-8",
        )
        compile_res = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", f"-I{out_dir}", str(c_src), "-lm", "-o", str(c_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"C99 compile failed:\n{compile_res.stderr}"
        run_res = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
        c_vals = [float(line.strip()) for line in run_res.stdout.strip().splitlines()]
        assert len(c_vals) == 3
        for c_val, torch_ctrl in zip(c_vals, torch_ctrls):
            assert c_val == pytest.approx(float(torch_ctrl[0]), abs=1e-4)

    # Also exercise export_policy() directly with explicit checkpoint path.
    direct_res = export_policy("laptop", output_dir=tmp_path / f"direct_{obs_mode}", checkpoint_path=ckpt_path)
    assert direct_res.obs_mode == obs_mode
    assert direct_res.fp32_bytes > 0


def test_imu_body_yaml_parsing_and_validation(tmp_path: Path) -> None:
    """object.yaml parses optional imu_body (default None) and rejects unknown body names."""
    assert get_object_spec("laptop").imu_body is None
    assert get_object_spec("poppy").imu_body is None

    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="imu_cfg_laptop", objects_dir=tmp_path)
    cfg_path = dest / "object.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # Missing or whitespace-only imu_body normalizes to None.
    assert get_object_spec("imu_cfg_laptop", objects_dir=tmp_path).imu_body is None
    cfg["imu_body"] = "   "
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    assert get_object_spec("imu_cfg_laptop", objects_dir=tmp_path).imu_body is None

    # Valid link name resolves to the prefixed MuJoCo body ID.
    cfg["imu_body"] = "screen_link"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    spec_valid = get_object_spec("imu_cfg_laptop", objects_dir=tmp_path)
    assert spec_valid.imu_body == "screen_link"
    model, obj_slice = build_single_object_model(spec_valid)
    expected_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{obj_slice.prefix}screen_link")
    assert expected_bid >= 0
    assert obj_slice.imu_body_id == expected_bid
    assert obj_slice.imu_body_id != obj_slice.root_body_id

    # Unknown imu_body raises a clear ValueError when compiling the model or creating the env.
    cfg["imu_body"] = "nonexistent_imu_link"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    spec_bad = get_object_spec("imu_cfg_laptop", objects_dir=tmp_path)
    assert spec_bad.imu_body == "nonexistent_imu_link"
    with pytest.raises(ValueError, match="nonexistent_imu_link"):
        build_single_object_model(spec_bad)
    with pytest.raises(ValueError, match="nonexistent_imu_link"):
        ItWalksEnv(spec_bad)


def test_imu_body_observation_tracks_mounted_link_frame() -> None:
    """gravity_local and ang_vel_local reflect imu_body's xmat frame and match root_body parity."""
    spec_default = get_object_spec("laptop")
    spec_screen = replace(spec_default, imu_body="screen_link")
    spec_base = replace(spec_default, imu_body="base_link")

    model_def, slice_def = build_single_object_model(spec_default)
    model_scr, slice_scr = build_single_object_model(spec_screen)
    model_base, slice_base = build_single_object_model(spec_base)

    data_def = mujoco.MjData(model_def)
    data_scr = mujoco.MjData(model_scr)
    data_base = mujoco.MjData(model_base)
    for m, d in ((model_def, data_def), (model_scr, data_scr), (model_base, data_base)):
        mujoco.mj_resetData(m, d)

    # 1. Stationary base_link (identity quat, zero root vel), rotated + moving lid_hinge.
    lid_angle = 1.2
    lid_omega = 2.5
    prev_action = np.array([0.15], dtype=np.float32)
    for m, d, sl in (
        (model_def, data_def, slice_def),
        (model_scr, data_scr, slice_scr),
    ):
        d.qpos[sl.root_qpos_adr + 3 : sl.root_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[sl.root_qvel_adr : sl.root_qvel_adr + 6] = 0.0
        d.qpos[sl.joint_qpos_adrs[0]] = lid_angle
        d.qvel[sl.joint_qvel_adrs[0]] = lid_omega
        mujoco.mj_forward(m, d)

    obs_def_imu = compute_object_observation(model_def, data_def, slice_def, prev_action, "imu")
    obs_scr_imu = compute_object_observation(model_scr, data_scr, slice_scr, prev_action, "imu")

    # Default root_body sees stationary upright gravity and zero angular velocity.
    assert np.allclose(obs_def_imu[0:3], [0.0, 0.0, -1.0], atol=1e-5)
    assert np.allclose(obs_def_imu[3:6], [0.0, 0.0, 0.0], atol=1e-5)

    # screen_link rotates around lid_hinge axis [0, -1, 0]: check against both xmat/mj_objectVelocity
    # and the closed-form analytical rotation.
    screen_bid = slice_scr.imu_body_id
    rot_screen = data_scr.xmat[screen_bid].reshape(3, 3)
    vel6_world = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model_scr, data_scr, mujoco.mjtObj.mjOBJ_BODY, screen_bid, vel6_world, 0)
    expected_grav = rot_screen.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    expected_ang = rot_screen.T @ vel6_world[:3]
    analytical_grav = np.array([-np.sin(lid_angle), 0.0, -np.cos(lid_angle)], dtype=np.float64)
    analytical_ang = np.array([0.0, -lid_omega, 0.0], dtype=np.float64)

    assert not np.allclose(obs_scr_imu[0:3], obs_def_imu[0:3], atol=1e-3)
    assert not np.allclose(obs_scr_imu[3:6], obs_def_imu[3:6], atol=1e-3)
    assert np.allclose(obs_scr_imu[0:3], expected_grav, atol=1e-5)
    assert np.allclose(obs_scr_imu[3:6], expected_ang, atol=1e-5)
    assert np.allclose(obs_scr_imu[0:3], analytical_grav, atol=1e-5)
    assert np.allclose(obs_scr_imu[3:6], analytical_ang, atol=1e-5)

    # In "full" obs_mode, z and lin_vel_local stay on root_body while gravity/ang_vel use imu_body.
    data_def.qvel[slice_def.root_qvel_adr : slice_def.root_qvel_adr + 3] = [0.4, -0.2, 0.1]
    data_scr.qvel[slice_scr.root_qvel_adr : slice_scr.root_qvel_adr + 3] = [0.4, -0.2, 0.1]
    mujoco.mj_forward(model_def, data_def)
    mujoco.mj_forward(model_scr, data_scr)
    obs_def_full = compute_object_observation(model_def, data_def, slice_def, prev_action, "full")
    obs_scr_full = compute_object_observation(model_scr, data_scr, slice_scr, prev_action, "full")
    assert obs_scr_full[0] == pytest.approx(float(obs_def_full[0]), abs=1e-5)  # z
    assert np.allclose(obs_scr_full[4:7], obs_def_full[4:7], atol=1e-5)  # lin_vel_local
    assert np.allclose(obs_scr_full[1:4], expected_grav, atol=1e-5)
    assert np.allclose(obs_scr_full[7:10], expected_ang, atol=1e-5)

    # 2. Setting imu_body to the root link ("base_link") matches imu_body=None even with
    # non-identity root orientation and non-zero linear + angular velocities.
    root_quat = np.array([0.7, 0.3, -0.4, 0.5], dtype=np.float64)
    root_quat /= np.linalg.norm(root_quat)
    root_vel = np.array([0.6, -0.3, 0.2, 0.35, -0.55, 0.75], dtype=np.float64)
    for m, d, sl in (
        (model_def, data_def, slice_def),
        (model_base, data_base, slice_base),
    ):
        d.qpos[sl.root_qpos_adr + 3 : sl.root_qpos_adr + 7] = root_quat
        d.qvel[sl.root_qvel_adr : sl.root_qvel_adr + 6] = root_vel
        d.qpos[sl.joint_qpos_adrs[0]] = lid_angle
        d.qvel[sl.joint_qvel_adrs[0]] = lid_omega
        mujoco.mj_forward(m, d)

    for mode in ("imu", "full"):
        o_def = compute_object_observation(model_def, data_def, slice_def, prev_action, mode)  # type: ignore[arg-type]
        o_base = compute_object_observation(model_base, data_base, slice_base, prev_action, mode)  # type: ignore[arg-type]
        assert np.allclose(o_base, o_def, atol=1e-5)

    # 3. Live ItWalksEnv.step() parity without manual mj_forward (catches post-mj_step staleness).
    env_def = ItWalksEnv(spec_default)
    env_base = ItWalksEnv(spec_base)
    try:
        obs_def_0, _ = env_def.reset(seed=42)
        obs_base_0, _ = env_base.reset(seed=42)
        assert np.allclose(obs_base_0, obs_def_0, atol=1e-5)
        for step_idx in range(15):
            act = np.array([np.sin(0.6 * (step_idx + 1))], dtype=np.float32)
            obs_def_step, _, term_def, trunc_def, _ = env_def.step(act)
            obs_base_step, _, term_base, trunc_base, _ = env_base.step(act)
            assert np.allclose(obs_base_step, obs_def_step, atol=1e-5)
            assert term_def == term_base and trunc_def == trunc_base
    finally:
        env_def.close()
        env_base.close()

    # 4. Race arena resolves per-racer prefixed imu_body_id cleanly.
    race_model, race_slices = build_race_model([spec_default, spec_screen], lane_spacing=1.8)
    assert race_slices[0].imu_body_id == race_slices[0].root_body_id
    racer1_screen_bid = mujoco.mj_name2id(
        race_model, mujoco.mjtObj.mjOBJ_BODY, f"{race_slices[1].prefix}screen_link"
    )
    assert race_slices[1].imu_body_id == racer1_screen_bid


@pytest.mark.parametrize("imu_body", ["chest_1", "pelvis_1"])
def test_imu_body_poppy_chest_and_pelvis_yaw_and_xy_invariance(imu_body: str) -> None:
    """Poppy with imu_body on chest_1 or pelvis_1 is exact and yaw-/XY-invariant."""
    spec = replace(get_object_spec("poppy"), imu_body=imu_body)
    env = ItWalksEnv(spec)
    try:
        env.reset(seed=0)
        expected_bid = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, f"{env.obj_slice.prefix}{imu_body}"
        )
        assert expected_bid >= 0
        assert env.obj_slice.imu_body_id == expected_bid
        assert env.obj_slice.imu_body_id != env.obj_slice.root_body_id

        qpos_adr = env.obj_slice.root_qpos_adr
        qvel_adr = env.obj_slice.root_qvel_adr
        q0 = np.array([0.85, 0.2, -0.3, 0.35], dtype=np.float64)
        q0 /= np.linalg.norm(q0)
        env.data.qpos[qpos_adr + 3 : qpos_adr + 7] = q0
        env.data.qvel[qvel_adr : qvel_adr + 6] = [0.6, -0.2, 0.1, 0.3, -0.5, 0.7]
        env.data.qpos[env.obj_slice.joint_qpos_adrs[:5]] = [0.1, -0.15, 0.2, -0.1, 0.12]
        env.data.qvel[env.obj_slice.joint_qvel_adrs[:5]] = [0.4, -0.6, 0.8, -0.3, 0.5]
        mujoco.mj_forward(env.model, env.data)

        prev_action = np.zeros(env.act_dim, dtype=np.float32)
        obs_imu_base = compute_object_observation(env.model, env.data, env.obj_slice, prev_action, "imu")
        obs_full_base = compute_object_observation(env.model, env.data, env.obj_slice, prev_action, "full")

        # Verify against analytical xmat / mj_objectVelocity on the chosen IMU link.
        rot_imu = env.data.xmat[expected_bid].reshape(3, 3)
        vel6_world = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            env.model, env.data, mujoco.mjtObj.mjOBJ_BODY, expected_bid, vel6_world, 0
        )
        assert np.allclose(obs_imu_base[0:3], rot_imu.T @ np.array([0.0, 0.0, -1.0]), atol=1e-5)
        assert np.allclose(obs_imu_base[3:6], rot_imu.T @ vel6_world[:3], atol=1e-5)

        # Rotate the whole robot by +73 deg around world Z and shift XY.
        yaw = np.deg2rad(73.0)
        c, s = np.cos(yaw), np.sin(yaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        yaw_quat = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)

        env.data.qpos[qpos_adr] += 3.5
        env.data.qpos[qpos_adr + 1] -= 2.2
        rotated_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(rotated_quat, yaw_quat, q0)
        env.data.qpos[qpos_adr + 3 : qpos_adr + 7] = rotated_quat
        env.data.qvel[qvel_adr : qvel_adr + 3] = rz @ env.data.qvel[qvel_adr : qvel_adr + 3]
        mujoco.mj_forward(env.model, env.data)

        obs_imu_rot = compute_object_observation(env.model, env.data, env.obj_slice, prev_action, "imu")
        obs_full_rot = compute_object_observation(env.model, env.data, env.obj_slice, prev_action, "full")
        assert np.allclose(obs_imu_base, obs_imu_rot, atol=1e-5)
        assert np.allclose(obs_full_base, obs_full_rot, atol=1e-5)
    finally:
        env.close()


def test_imu_body_checkpoint_resume_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checkpoints persist imu_body, --resume rejects mismatches, and export emits IMU metadata."""
    objects_dir = tmp_path / "objects"
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="screen_imu_laptop", objects_dir=objects_dir)
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["imu_body"] = "screen_link"
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))

    ckpt_dir = tmp_path / "ckpts"
    train_cfg = PPOConfig(
        total_timesteps=128,
        num_envs=1,
        num_steps=64,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=9,
        checkpoint_dir=str(ckpt_dir),
    )
    ckpt_path = train_ppo("screen_imu_laptop", config=train_cfg)
    _, _, meta = load_policy(ckpt_path)
    assert meta["imu_body"] == "screen_link"

    # Resuming with matching imu_body succeeds.
    train_ppo(
        "screen_imu_laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=10,
            checkpoint_dir=str(ckpt_dir),
            resume=True,
        ),
    )

    # Resuming with a different imu_body (another link or None) raises ValueError.
    for mismatched in ("base_link", None):
        bad_cfg = dict(raw_cfg)
        if mismatched is None:
            bad_cfg.pop("imu_body", None)
        else:
            bad_cfg["imu_body"] = mismatched
        cfg_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
        with pytest.raises(ValueError, match="imu_body"):
            train_ppo(
                "screen_imu_laptop",
                config=PPOConfig(
                    total_timesteps=64,
                    num_envs=1,
                    num_steps=64,
                    num_minibatches=2,
                    update_epochs=1,
                    hidden_dim=16,
                    seed=11,
                    checkpoint_dir=str(ckpt_dir),
                    resume=True,
                ),
            )

    # Restore matching imu_body and verify legacy checkpoints lacking "imu_body" still export & resume.
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    legacy_ckpt_dir = tmp_path / "legacy_ckpts"
    legacy_ckpt_path = legacy_ckpt_dir / "screen_imu_laptop" / "best.pt"
    legacy_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    legacy_state.pop("imu_body", None)
    torch.save(legacy_state, legacy_ckpt_path)

    legacy_export_dir = tmp_path / "export_legacy"
    export_policy("screen_imu_laptop", output_dir=legacy_export_dir, checkpoint_path=legacy_ckpt_path)
    legacy_payload = json.loads((legacy_export_dir / "policy.json").read_text(encoding="utf-8"))
    assert legacy_payload["imu_body"] == "screen_link"

    train_ppo(
        "screen_imu_laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=12,
            checkpoint_dir=str(legacy_ckpt_dir),
            resume=True,
        ),
    )

    # Verify exported policy.json, policy.h, and README.md from the current checkpoint.
    out_dir = tmp_path / "export_screen_imu"
    export_res = export_policy("screen_imu_laptop", output_dir=out_dir, checkpoint_path=ckpt_path)
    assert export_res.object_name == "screen_imu_laptop"

    payload = json.loads((out_dir / "policy.json").read_text(encoding="utf-8"))
    assert payload["imu_body"] == "screen_link"

    header_text = (out_dir / "policy.h").read_text(encoding="utf-8")
    assert '#define ITWALKS_IMU_BODY "screen_link"' in header_text
    assert "IMU body: screen_link" in header_text

    readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "screen_link" in readme_text

    # Verify generated C99 header compiles cleanly with -Wall -Wextra -Werror.
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is not None:
        c_src = tmp_path / "test_imu_body.c"
        c_bin = tmp_path / "test_imu_body"
        c_src.write_text(
            """#include <stdio.h>
#include <string.h>
#include "policy.h"

int main(void) {
    if (strcmp(ITWALKS_IMU_BODY, "screen_link") != 0) {
        return 1;
    }
    itwalks_policy_state_t st;
    itwalks_policy_reset(&st);
    const float grav[3] = {0.0f, 0.0f, -1.0f};
    const float avel[3] = {0.0f, 0.0f, 0.0f};
    const float jpos[1] = {0.8f};
    const float jvel[1] = {0.0f};
    float ctrl[ITWALKS_ACT_DIM];
    itwalks_policy_step(&st, grav, avel, jpos, jvel, ITWALKS_CONTROL_DT, ctrl);
    printf("%s %.4f\\n", ITWALKS_IMU_BODY, ctrl[0]);
    return 0;
}
""",
            encoding="utf-8",
        )
        compile_res = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", f"-I{out_dir}", str(c_src), "-lm", "-o", str(c_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"C99 compile failed:\n{compile_res.stderr}"
        run_res = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
        assert run_res.stdout.startswith("screen_link ")


def test_default_reward_penalizes_action_rate_jitter(tmp_path: Path) -> None:
    """default_reward penalizes bang-bang action deltas via configurable action_rate_cost_weight."""
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="smooth_laptop", objects_dir=tmp_path)
    cfg = yaml.safe_load((dest / "object.yaml").read_text(encoding="utf-8"))
    cfg["action_rate_cost_weight"] = 0.1
    (dest / "object.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    spec = get_object_spec("smooth_laptop", objects_dir=tmp_path)
    assert spec.action_rate_cost_weight == pytest.approx(0.1)
    assert get_object_spec("laptop").action_rate_cost_weight == pytest.approx(0.08)

    env = ItWalksEnv(spec)
    try:
        env.reset(seed=0)
        base_kwargs = {
            "model": env.model,
            "data": env.data,
            "obj_slice": env.obj_slice,
            "spec": spec,
            "pos": np.array([0.0, 0.0, 0.05], dtype=np.float64),
            "prev_pos": np.array([0.0, 0.0, 0.05], dtype=np.float64),
            "start_x": 0.0,
            "dt": env.dt,
            "step_count": 1,
            "forward_vel": 0.5,
            "lateral_vel": 0.0,
            "root_rot": np.eye(3, dtype=np.float64),
            "upright": 1.0,
            "heading_cos": 1.0,
            "joint_pos": np.zeros(1, dtype=np.float64),
            "joint_vel": np.zeros(1, dtype=np.float64),
        }
        rew_smooth, term_s = default_reward(
            RewardContext(
                action=np.array([0.5], dtype=np.float32),
                prev_action=np.array([0.5], dtype=np.float32),
                **base_kwargs,
            )
        )
        rew_jitter, term_j = default_reward(
            RewardContext(
                action=np.array([0.5], dtype=np.float32),
                prev_action=np.array([-0.5], dtype=np.float32),
                **base_kwargs,
            )
        )
        assert not term_s and not term_j
        # Same action magnitude & velocity, but |delta|=1.0 incurs action_rate_cost_weight * 1.0^2 = 0.1.
        assert rew_smooth - rew_jitter == pytest.approx(0.1, abs=1e-6)

        # Default upright_reward_weight rewards staying upright (+1) over sideways (0) or inverted (-1).
        assert get_object_spec("laptop").upright_reward_weight == pytest.approx(0.10)
        rew_upright, _ = default_reward(
            RewardContext(
                action=np.array([0.0], dtype=np.float32),
                prev_action=np.array([0.0], dtype=np.float32),
                **{**base_kwargs, "upright": 1.0},
            )
        )
        rew_sideways, _ = default_reward(
            RewardContext(
                action=np.array([0.0], dtype=np.float32),
                prev_action=np.array([0.0], dtype=np.float32),
                **{**base_kwargs, "upright": 0.0},
            )
        )
        rew_inverted, _ = default_reward(
            RewardContext(
                action=np.array([0.0], dtype=np.float32),
                prev_action=np.array([0.0], dtype=np.float32),
                **{**base_kwargs, "upright": -1.0},
            )
        )
        assert rew_upright - rew_sideways == pytest.approx(spec.upright_reward_weight, abs=1e-6)
        assert rew_sideways - rew_inverted == pytest.approx(spec.upright_reward_weight, abs=1e-6)

        # Custom upright_reward_weight in object.yaml overrides the default (including 0.0 to disable).
        cfg["upright_reward_weight"] = 0.4
        (dest / "object.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        assert get_object_spec("smooth_laptop", objects_dir=tmp_path).upright_reward_weight == pytest.approx(0.4)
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


@pytest.mark.parametrize("object_name", ["laptop", "stapler", "desk_lamp", "poppy", "filing_cabinet"])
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


def test_desk_lamp_custom_reward_separates_hop_pitch_from_roll_and_yaw() -> None:
    """desk_lamp/reward.py allows forward hop pitch while terminating sideways roll and yaw reversal."""
    from itwalks.rewards import evaluate_reward, load_reward_fn

    spec = get_object_spec("desk_lamp")
    assert spec.reward_path is not None and spec.reward_path.name == "reward.py"
    reward_fn = load_reward_fn(spec)

    env = ItWalksEnv(spec)
    try:
        env.reset(seed=0)
        base_kwargs = {
            "model": env.model,
            "data": env.data,
            "obj_slice": env.obj_slice,
            "spec": spec,
            "action": np.zeros(env.act_dim, dtype=np.float32),
            "prev_action": np.zeros(env.act_dim, dtype=np.float32),
            "pos": np.array([0.5, 0.0, 0.15], dtype=np.float64),
            "prev_pos": np.array([0.48, 0.0, 0.15], dtype=np.float64),
            "start_x": 0.0,
            "dt": env.dt,
            "step_count": 10,
            "forward_vel": 0.8,
            "lateral_vel": 0.0,
            "joint_pos": np.zeros(env.act_dim, dtype=np.float64),
            "joint_vel": np.zeros(env.act_dim, dtype=np.float64),
        }

        # 60 deg forward pitch (zero roll, zero yaw): upright=0.5, roll_sin=0, yaw_cos=1 -> NOT fallen.
        pitch = np.deg2rad(60.0)
        rot_pitch = np.array(
            [
                [np.cos(pitch), 0.0, np.sin(pitch)],
                [0.0, 1.0, 0.0],
                [-np.sin(pitch), 0.0, np.cos(pitch)],
            ],
            dtype=np.float64,
        )
        rew_pitch, term_pitch, extra_pitch = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_pitch,
                upright=float(rot_pitch[2, 2]),
                heading_cos=float(rot_pitch[0, 0]),
                **base_kwargs,
            ),
        )
        assert not term_pitch
        assert extra_pitch["yaw_cos"] == pytest.approx(1.0, abs=1e-6)
        assert extra_pitch["roll_sin"] == pytest.approx(0.0, abs=1e-6)

        # 55 deg sideways roll: |roll_sin| ~ 0.819 > 0.65 -> terminated as fallen.
        roll = np.deg2rad(55.0)
        rot_roll = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(roll), -np.sin(roll)],
                [0.0, np.sin(roll), np.cos(roll)],
            ],
            dtype=np.float64,
        )
        rew_roll, term_roll, extra_roll = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_roll,
                upright=float(rot_roll[2, 2]),
                heading_cos=float(rot_roll[0, 0]),
                **base_kwargs,
            ),
        )
        assert term_roll
        assert extra_roll["roll_sin"] == pytest.approx(np.sin(roll), abs=1e-6)
        assert rew_pitch > rew_roll

        # 120 deg yaw turn away from +X -> terminated as fallen.
        yaw = np.deg2rad(120.0)
        rot_yaw = np.array(
            [
                [np.cos(yaw), -np.sin(yaw), 0.0],
                [np.sin(yaw), np.cos(yaw), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        _, term_yaw, extra_yaw = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_yaw,
                upright=float(rot_yaw[2, 2]),
                heading_cos=float(rot_yaw[0, 0]),
                **base_kwargs,
            ),
        )
        assert term_yaw
        assert extra_yaw["yaw_cos"] == pytest.approx(np.cos(yaw), abs=1e-6)

        # During the settle window (phase in [0.68, 1.00)), calm flat posture beats frantic motion.
        env.data.time = 0.75
        rot_flat = np.eye(3, dtype=np.float64)
        rew_calm, term_calm, _ = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_flat,
                upright=1.0,
                heading_cos=1.0,
                **{**base_kwargs, "forward_vel": 0.0},
            ),
        )
        rew_frantic, term_frantic, _ = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_flat,
                upright=1.0,
                heading_cos=1.0,
                **{
                    **base_kwargs,
                    "forward_vel": 0.8,
                    "action": np.ones(env.act_dim, dtype=np.float32),
                    "prev_action": -np.ones(env.act_dim, dtype=np.float32),
                    "joint_vel": np.full(env.act_dim, 6.0, dtype=np.float64),
                },
            ),
        )
        assert not term_calm and not term_frantic
        assert rew_calm > rew_frantic

        # During the crouch window (phase in [0.00, 0.22)), staying grounded beats lifting early,
        # and coiling toward the Z-crouch beats staying hyper-extended.
        env.data.time = 0.18
        rew_grounded_crouch, term_gc, _ = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_flat,
                upright=1.0,
                heading_cos=1.0,
                **{
                    **base_kwargs,
                    "forward_vel": 0.0,
                    "joint_pos": np.array([-0.24, 0.60, -0.28], dtype=np.float64),
                },
            ),
        )
        rew_grounded_stiff, _, _ = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_flat,
                upright=1.0,
                heading_cos=1.0,
                **{
                    **base_kwargs,
                    "forward_vel": 0.0,
                    "joint_pos": np.array([0.20, -1.10, -0.34], dtype=np.float64),
                },
            ),
        )
        assert not term_gc
        assert rew_grounded_crouch > rew_grounded_stiff

        # During the settle window (phase in [0.68, 1.00)), aiming the bulb/camera forward (+X)
        # beats staring downward at the floor.
        saved_qpos_gaze = env.data.qpos.copy()
        try:
            env.data.time = 0.82
            env.data.qpos[env.obj_slice.root_qpos_adr + 2] = 0.0135
            env.data.qpos[env.obj_slice.joint_qpos_adrs] = np.array([0.0, 0.0, -1.05])
            mujoco.mj_forward(env.model, env.data)
            rew_gaze_fwd, term_gf, extra_gf = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{
                        **base_kwargs,
                        "forward_vel": 0.0,
                        "joint_pos": np.array([0.0, 0.0, -1.05], dtype=np.float64),
                    },
                ),
            )
            env.data.qpos[env.obj_slice.joint_qpos_adrs] = np.array([0.0, 0.0, 0.0])
            mujoco.mj_forward(env.model, env.data)
            rew_gaze_down, _, extra_gd = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{
                        **base_kwargs,
                        "forward_vel": 0.0,
                        "joint_pos": np.array([0.0, 0.0, 0.0], dtype=np.float64),
                    },
                ),
            )
            assert not term_gf
            assert extra_gf["bulb_fwd_cos"] > 0.95
            assert extra_gf["bulb_fwd_cos"] > extra_gd["bulb_fwd_cos"]
            assert rew_gaze_fwd > rew_gaze_down
        finally:
            env.data.qpos[:] = saved_qpos_gaze
            mujoco.mj_forward(env.model, env.data)

        # Verify balanced Z-stance URDF: CoM sits well inside the 0.12 m base footprint at q=0,
        # and upper_arm_hinge enforces its downward mechanical stop (<= 0.78 rad).
        assert abs(float(env.data.subtree_com[env.obj_slice.root_body_id, 0])) < 0.06
        upper_jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_upper_arm_hinge")
        assert float(env.model.jnt_range[upper_jid, 1]) <= 0.80 + 1e-6

        # Lift the lamp cleanly off the floor: at hop apex (phase=0.38) airborne forward flight
        # beats staying on the floor, whereas in landing (phase=0.60) bouncing airborne is penalized.
        saved_qpos = env.data.qpos.copy()
        saved_qvel = env.data.qvel.copy()
        try:
            # Place base_link firmly in floor contact first.
            env.data.qpos[env.obj_slice.root_qpos_adr + 2] = 0.0135
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            grounded_qpos = env.data.qpos.copy()

            env.data.time = 0.38
            rew_apex_ground, _, extra_ground = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{**base_kwargs, "forward_vel": 0.0},
                ),
            )
            assert extra_ground["base_in_air"] == 0.0

            env.data.qpos[env.obj_slice.root_qpos_adr + 2] = 0.147
            env.data.qvel[env.obj_slice.root_qvel_adr + 0] = 0.85
            mujoco.mj_forward(env.model, env.data)
            rew_apex_air, term_air, extra_air = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{**base_kwargs, "forward_vel": 0.85},
                ),
            )
            assert not term_air
            assert extra_air["base_in_air"] == 1.0
            assert rew_apex_air > rew_apex_ground

            # In the landing window (phase=0.60), being airborne loses to staying grounded.
            env.data.time = 0.60
            rew_land_air, _, _ = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{**base_kwargs, "forward_vel": 0.0},
                ),
            )
            env.data.qpos[:] = grounded_qpos
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            rew_land_ground, _, _ = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{**base_kwargs, "forward_vel": 0.0},
                ),
            )
            assert rew_land_ground > rew_land_air
        finally:
            env.data.qpos[:] = saved_qpos
            env.data.qvel[:] = saved_qvel
            mujoco.mj_forward(env.model, env.data)
    finally:
        env.close()


def test_reset_settles_10mm_spawn_to_floor_and_zeros_clock(tmp_path: Path) -> None:
    """reset() settles objects spawned 10 mm above the floor, resets time=0.0, and refreshes data."""
    urdf_path = tmp_path / "drop_bot.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="drop_bot">
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.20 0.20 0.10"/></geometry></collision>
  </link>
  <link name="arm">
    <inertial><mass value="0.2"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.10 0.04 0.04"/></geometry></collision>
  </link>
  <joint name="hinge" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0.10 0 0.02"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="5.0" velocity="5.0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    scaffold_urdf_object(urdf_path, name="drop_bot", objects_dir=tmp_path)
    spec = get_object_spec("drop_bot", objects_dir=tmp_path)
    # Importer spawns 10 mm above floor (half-height 0.05 + 0.01 = 0.06).
    assert spec.spawn_z == pytest.approx(0.06, abs=1e-4)

    for obj in (spec, "desk_lamp", "laptop"):
        env = ItWalksEnv(obj)
        try:
            obs, _ = env.reset(seed=0)
            assert env.data.time == 0.0
            assert env.data.ncon > 0
            # Phase clock at t=0.0 is [sin(0), cos(0), sin(0), cos(0)] = [0, 1, 0, 1].
            assert np.allclose(obs[-4:], [0.0, 1.0, 0.0, 1.0], atol=1e-6)

            # Derived kinematics/contacts match a clean mj_forward at the returned state.
            ref = mujoco.MjData(env.model)
            ref.qpos[:] = env.data.qpos
            ref.qvel[:] = env.data.qvel
            ref.ctrl[:] = env.data.ctrl
            ref.time = env.data.time
            mujoco.mj_forward(env.model, ref)
            assert np.allclose(env.data.xpos, ref.xpos, atol=1e-9)
            assert np.allclose(env.data.xmat, ref.xmat, atol=1e-9)
            assert np.allclose(env.data.subtree_com, ref.subtree_com, atol=1e-9)
            assert env.data.ncon == ref.ncon

            # First step advances time by exactly env.dt and phase_clock tracks t = env.dt.
            obs1, _, _, _, _ = env.step(np.zeros(env.act_dim, dtype=np.float32))
            assert env.data.time == pytest.approx(env.dt, abs=1e-9)
            expected_clock_1 = np.array(
                [
                    np.sin(2.0 * np.pi * 1.0 * env.dt),
                    np.cos(2.0 * np.pi * 1.0 * env.dt),
                    np.sin(2.0 * np.pi * 2.5 * env.dt),
                    np.cos(2.0 * np.pi * 2.5 * env.dt),
                ],
                dtype=np.float32,
            )
            assert np.allclose(obs1[-4:], expected_clock_1, atol=1e-6)
        finally:
            env.close()


@pytest.mark.parametrize("obs_mode", ["servo_only", "imu", "full"])
def test_step_refreshes_kinematics_contacts_and_preserves_actuator_force(
    obs_mode: str,
) -> None:
    """step() refreshes xpos/xmat/subtree_com/contacts to post-mj_step qpos while keeping actuator_force valid."""
    env = ItWalksEnv("desk_lamp", obs_mode=obs_mode)  # type: ignore[arg-type]
    checked_steps = 0

    def inspecting_reward(ctx: RewardContext) -> tuple[float, bool]:
        nonlocal checked_steps
        ref = mujoco.MjData(ctx.model)
        ref.qpos[:] = ctx.data.qpos
        ref.qvel[:] = ctx.data.qvel
        ref.ctrl[:] = ctx.data.ctrl
        ref.time = ctx.data.time
        mujoco.mj_forward(ctx.model, ref)

        assert np.allclose(ctx.data.xpos, ref.xpos, atol=1e-9)
        assert np.allclose(ctx.data.xmat, ref.xmat, atol=1e-9)
        assert np.allclose(ctx.data.subtree_com, ref.subtree_com, atol=1e-9)
        assert np.allclose(ctx.pos, ref.subtree_com[ctx.obj_slice.root_body_id], atol=1e-9)
        assert ctx.data.ncon == ref.ncon

        forces = ctx.data.actuator_force[ctx.obj_slice.actuator_ids]
        assert np.all(np.isfinite(forces))
        assert np.any(np.abs(forces) > 1e-2)
        checked_steps += 1
        return 0.0, False

    env._reward_fn = inspecting_reward
    try:
        env.reset(seed=0)
        actions = [
            np.array([0.8, -0.7, 0.6], dtype=np.float32),
            np.array([-0.8, 0.7, -0.6], dtype=np.float32),
            np.array([0.5, 0.8, -0.4], dtype=np.float32),
        ]
        for idx, action in enumerate(actions, start=1):
            obs, _, terminated, truncated, _ = env.step(action)
            assert not terminated and not truncated
            assert env.data.time == pytest.approx(idx * env.dt, abs=1e-9)

            # Returned observation must match a freshly forwarded copy of the post-step state.
            ref = mujoco.MjData(env.model)
            ref.qpos[:] = env.data.qpos
            ref.qvel[:] = env.data.qvel
            ref.ctrl[:] = env.data.ctrl
            ref.time = env.data.time
            mujoco.mj_forward(env.model, ref)
            expected_obs = compute_object_observation(
                env.model, ref, env.obj_slice, action, obs_mode=obs_mode  # type: ignore[arg-type]
            )
            assert np.allclose(obs, expected_obs, atol=1e-6)
        assert checked_steps == len(actions)
    finally:
        env.close()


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


def test_bench_stability_audit_thresholds_and_armature_accounting() -> None:
    """Stability audit uses compiled dof_M0 without double-counting armature and flags kp/kv violations."""
    # All four joints attach identical 0.2 kg cubes (I_about_joint = m*(a^2/6 + d^2) ≈ 0.002 + ...),
    # with explicit armature=0.01 so effective inertia is I + 0.01 (~0.01013).
    # At dt = 0.004 s:
    # - kv_ratio = kv * 0.004 / eff_I <= 0.25  <=>  kv <= ~0.633
    # - kp_ratio = kp * 0.004^2 / eff_I <= 0.08  <=>  kp <= ~50.6
    mjcf = """<mujoco model="audit_rig">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <geom type="box" size="0.2 0.2 0.1" mass="5.0"/>
      <body name="l_ok" pos="0.2 0 0">
        <joint name="j_ok" type="hinge" axis="0 1 0" range="-1 1" armature="0.01"/>
        <geom type="box" pos="0 0 0" size="0.02 0.02 0.02" mass="0.2"/>
      </body>
      <body name="l_bad_kv" pos="-0.2 0 0">
        <joint name="j_bad_kv" type="hinge" axis="0 1 0" range="-1 1" armature="0.01"/>
        <geom type="box" pos="0 0 0" size="0.02 0.02 0.02" mass="0.2"/>
      </body>
      <body name="l_bad_kp" pos="0 0.2 0">
        <joint name="j_bad_kp" type="hinge" axis="1 0 0" range="-1 1" armature="0.01"/>
        <geom type="box" pos="0 0 0" size="0.02 0.02 0.02" mass="0.2"/>
      </body>
      <body name="l_motor" pos="0 -0.2 0">
        <joint name="j_motor" type="hinge" axis="1 0 0" range="-1 1" armature="0.01"/>
        <geom type="box" pos="0 0 0" size="0.02 0.02 0.02" mass="0.2"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
    spec = ObjectSpec(
        name="audit_rig",
        display_name="Audit Rig",
        caption="stability audit test",
        format="mjcf",
        model_xml=mjcf,
        spawn_z=0.11,
        episode_steps=10,
        actuators=[
            ActuatorConfig(joint="j_ok", type="position", kp=20.0, kv=0.4, forcerange=(-10.0, 10.0)),
            ActuatorConfig(joint="j_bad_kv", type="position", kp=20.0, kv=2.0, forcerange=(-10.0, 10.0)),
            ActuatorConfig(joint="j_bad_kp", type="position", kp=120.0, kv=0.4, forcerange=(-10.0, 10.0)),
            ActuatorConfig(joint="j_motor", type="motor", gear=1.0, forcerange=(-10.0, 10.0)),
        ],
    )
    model, obj_slice = build_single_object_model(spec)
    audits = {a.joint: a for a in audit_implicitfast_stability(model, obj_slice)}
    assert set(audits.keys()) == {"j_ok", "j_bad_kv", "j_bad_kp", "j_motor"}

    # Verify armature is NOT double-counted: effective_inertia == model.dof_M0[dof] == inertia + armature.
    for jname, audit in audits.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{obj_slice.prefix}{jname}")
        dof = int(model.jnt_dofadr[jid])
        assert audit.armature == pytest.approx(0.01, abs=1e-9)
        assert audit.effective_inertia == pytest.approx(float(model.dof_M0[dof]), abs=1e-9)
        assert audit.inertia + audit.armature == pytest.approx(audit.effective_inertia, abs=1e-9)
        assert audit.dt == pytest.approx(float(model.opt.timestep), abs=1e-9)

    assert audits["j_ok"].kv_ok and audits["j_ok"].kp_ok and audits["j_ok"].ok
    assert audits["j_ok"].kv_ratio <= MAX_EXPLICIT_KV_RATIO
    assert audits["j_ok"].kp_ratio <= MAX_EXPLICIT_KP_RATIO

    assert not audits["j_bad_kv"].kv_ok and audits["j_bad_kv"].kp_ok and not audits["j_bad_kv"].ok
    assert audits["j_bad_kv"].kv_ratio > MAX_EXPLICIT_KV_RATIO

    assert audits["j_bad_kp"].kv_ok and not audits["j_bad_kp"].kp_ok and not audits["j_bad_kp"].ok
    assert audits["j_bad_kp"].kp_ratio > MAX_EXPLICIT_KP_RATIO

    assert audits["j_motor"].kp == 0.0 and audits["j_motor"].kv == 0.0 and audits["j_motor"].ok

    # Running benchmark_object with steps=None uses spec.episode_steps (10) and formats warnings cleanly.
    res = benchmark_object(spec, seeds=2, steps=None, random_policy=True)
    assert res.max_steps == 10
    assert not res.stability_ok
    report = format_benchmark_report(res)
    assert "WARN (kv)" in report
    assert "WARN (kp)" in report
    assert "2/4 joints exceed bounds" in report


def test_bench_random_audit_and_custom_reward_extra_info(tmp_path: Path) -> None:
    """benchmark_object(--random) aggregates desk_lamp extra_info, stability audit, and partial survival."""
    res = benchmark_object("desk_lamp", seeds=3, steps=25, random_policy=True)
    assert res.object_name == "desk_lamp"
    assert res.policy_mode == "random"
    assert res.checkpoint is None
    assert res.num_seeds == 3
    assert res.max_steps == 25
    assert len(res.episodes) == 3
    assert res.stability_ok
    assert len(res.stability_audit) == 3

    # Telemetry invariants
    assert np.isfinite(res.telemetry.max_abs_joint_vel)
    assert res.telemetry.max_abs_joint_vel >= res.telemetry.mean_abs_joint_vel >= 0.0
    assert res.telemetry.max_abs_torque >= res.telemetry.rms_torque >= 0.0
    assert res.telemetry.max_abs_action_delta >= res.telemetry.mean_abs_action_delta > 0.0

    # Custom reward.py extra_info keys are aggregated; standard env keys are excluded.
    for key in ("upright", "non_base_contact", "base_in_air", "bulb_fwd_cos"):
        assert key in res.extra_info
        stats = res.extra_info[key]
        assert stats.min <= stats.mean <= stats.max
    for std_key in ("distance_x", "forward_vel", "y_offset", "unstable"):
        assert std_key not in res.extra_info

    # Verify partial survival, mean episode length, and extra_info filtering on a synthetic custom reward.
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="bench_custom", objects_dir=tmp_path)
    (dest / "reward.py").write_text(
        """from __future__ import annotations

def compute_reward(ctx):
    # Terminate early whenever initial root yaw perturbation pushed heading slightly negative in Y.
    terminate_early = (ctx.step_count >= 4) and (float(ctx.root_rot[1, 0]) < 0.0)
    return (
        2.0,
        terminate_early,
        {
            "custom_score": float(ctx.step_count),
            "flag_bool": ctx.step_count % 2 == 0,
            "ignored_text": "hello",
            "ignored_nan": float("nan"),
        },
    )
""",
        encoding="utf-8",
    )
    custom_spec = get_object_spec("bench_custom", objects_dir=tmp_path)
    custom_res = benchmark_object(custom_spec, seeds=6, steps=10, random_policy=True)
    assert custom_res.num_seeds == 6
    assert 0 <= custom_res.survived <= 6
    assert custom_res.survival_rate == pytest.approx(custom_res.survived / 6.0)
    expected_mean_len = float(np.mean([ep.steps for ep in custom_res.episodes]))
    assert custom_res.episode_length.mean == pytest.approx(expected_mean_len)
    # Every episode ran at least 4 steps and terminated episodes stopped at step 4.
    for ep in custom_res.episodes:
        assert ep.steps == (10 if ep.survived else 4)
        assert ep.episode_return == pytest.approx(2.0 * ep.steps)
    assert "custom_score" in custom_res.extra_info
    assert "flag_bool" in custom_res.extra_info
    assert "ignored_text" not in custom_res.extra_info
    assert "ignored_nan" not in custom_res.extra_info
    # Must serialize cleanly to strict JSON (no NaN / Infinity).
    serialized = json.dumps(custom_res.to_dict(), allow_nan=False)
    parsed = json.loads(serialized)
    assert parsed["object_name"] == "bench_custom"
    assert len(parsed["episodes"]) == 6


def test_bench_trained_checkpoint_and_cli(tmp_path: Path) -> None:
    """`itwalks bench` runs cleanly on trained checkpoints, supports --stochastic/--random/--json, and errors without a checkpoint."""
    missing_dir = tmp_path / "empty_ckpts"
    with pytest.raises(FileNotFoundError, match="--random"):
        benchmark_object("laptop", seeds=1, steps=5, checkpoint_dir=missing_dir)

    ckpt_dir = tmp_path / "ckpts"
    cfg = PPOConfig(
        total_timesteps=64,
        num_envs=1,
        num_steps=32,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=3,
        checkpoint_dir=str(ckpt_dir),
    )
    ckpt_path = train_ppo("laptop", config=cfg)

    runner = CliRunner()

    # 1. Human-readable report with --random on desk_lamp (includes extra_info table).
    res_table = runner.invoke(
        cli_app,
        ["bench", "desk_lamp", "--random", "--seeds", "2", "--steps", "20"],
    )
    assert res_table.exit_code == 0, res_table.output
    assert "Rollout Summary" in res_table.output
    assert "Servo & Hardware Telemetry" in res_table.output
    assert "implicitfast Stability Audit" in res_table.output
    assert "Reward Extra Info" in res_table.output
    assert "bulb_fwd_cos" in res_table.output

    # 2. Machine-readable --json with --random on desk_lamp.
    res_json_random = runner.invoke(
        cli_app,
        ["bench", "desk_lamp", "--random", "--seeds", "2", "--steps", "20", "--json"],
    )
    assert res_json_random.exit_code == 0, res_json_random.output
    payload_rand = json.loads(res_json_random.output)
    assert payload_rand["object_name"] == "desk_lamp"
    assert payload_rand["policy_mode"] == "random"
    assert payload_rand["num_seeds"] == 2
    assert payload_rand["max_steps"] == 20
    assert payload_rand["stability_ok"] is True
    assert "upright" in payload_rand["extra_info"]

    # 3. Trained checkpoint via --checkpoint-dir (deterministic).
    res_det = runner.invoke(
        cli_app,
        [
            "bench",
            "laptop",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--seeds",
            "2",
            "--steps",
            "15",
            "--json",
        ],
    )
    assert res_det.exit_code == 0, res_det.output
    payload_det = json.loads(res_det.output)
    assert payload_det["object_name"] == "laptop"
    assert payload_det["policy_mode"] == "deterministic"
    assert payload_det["checkpoint"] == str(ckpt_path)
    assert payload_det["survived"] == 2
    assert payload_det["survival_rate"] == pytest.approx(1.0)
    assert payload_det["episode_length"]["mean"] == pytest.approx(15.0)
    assert payload_det["extra_info"] == {}

    # 4. Explicit --checkpoint path + --stochastic mode.
    res_stoch = runner.invoke(
        cli_app,
        [
            "bench",
            "laptop",
            "--checkpoint",
            str(ckpt_path),
            "--stochastic",
            "--seeds",
            "2",
            "--steps",
            "15",
            "--json",
        ],
    )
    assert res_stoch.exit_code == 0, res_stoch.output
    payload_stoch = json.loads(res_stoch.output)
    assert payload_stoch["policy_mode"] == "stochastic"
    assert payload_stoch["checkpoint"] == str(ckpt_path)
    assert len(payload_stoch["episodes"]) == 2


def test_object_yaml_ppo_defaults_parsing_and_validation(tmp_path: Path) -> None:
    """object.yaml parses optional default_envs and default_hidden_dim and rejects invalid values."""
    # Built-in defaults match tuned per-object configs.
    desk_lamp = get_object_spec("desk_lamp")
    assert desk_lamp.default_envs == 16
    assert desk_lamp.default_hidden_dim is None

    poppy = get_object_spec("poppy")
    assert poppy.default_envs is None
    assert poppy.default_hidden_dim == 128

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


def test_cli_train_honors_object_yaml_defaults_and_cli_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit CLI flags override object.yaml defaults; omitted flags inherit object.yaml then PPOConfig."""
    import itwalks.cli as cli_mod

    objects_dir = tmp_path / "objects"
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="tuned_bot", objects_dir=objects_dir)
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["default_steps"] = 320_000
    raw_cfg["default_envs"] = 16
    raw_cfg["default_hidden_dim"] = 128
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    # Also create an object without default_envs / default_hidden_dim to verify fallback to PPOConfig defaults.
    scaffold_urdf_object(laptop_urdf, name="plain_bot", objects_dir=objects_dir)
    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))

    captured: list[tuple[str, PPOConfig]] = []

    def fake_train_ppo(object_name: str, config: PPOConfig | None = None) -> Path:
        assert config is not None
        captured.append((object_name, config))
        return tmp_path / "best.pt"

    monkeypatch.setattr(cli_mod, "train_ppo", fake_train_ppo)
    runner = CliRunner()

    # 1. Omitted flags inherit object.yaml defaults + eval defaults.
    res = runner.invoke(cli_app, ["train", "tuned_bot"])
    assert res.exit_code == 0, res.output
    name, cfg = captured[-1]
    assert name == "tuned_bot"
    assert cfg.total_timesteps == 320_000
    assert cfg.num_envs == 16
    assert cfg.hidden_dim == 128
    assert cfg.eval_interval == 25
    assert cfg.eval_seeds == 3

    # 2. Explicit CLI flags always override object.yaml defaults.
    res = runner.invoke(
        cli_app,
        [
            "train",
            "tuned_bot",
            "--steps",
            "512",
            "--envs",
            "2",
            "--hidden-dim",
            "32",
            "--eval-interval",
            "0",
            "--eval-seeds",
            "5",
        ],
    )
    assert res.exit_code == 0, res.output
    _, cfg = captured[-1]
    assert cfg.total_timesteps == 512
    assert cfg.num_envs == 2
    assert cfg.hidden_dim == 32
    assert cfg.eval_interval == 0
    assert cfg.eval_seeds == 5

    # 3. Unset fields in object.yaml fall back to PPOConfig defaults (envs=8, hidden_dim=64).
    res = runner.invoke(cli_app, ["train", "plain_bot"])
    assert res.exit_code == 0, res.output
    _, cfg = captured[-1]
    assert cfg.num_envs == PPOConfig().num_envs
    assert cfg.hidden_dim == PPOConfig().hidden_dim


def test_deterministic_eval_selects_best_pt_and_supports_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Periodic deterministic evaluation drives best.pt selection and --eval-interval 0 disables it."""
    import itwalks.ppo as ppo_mod

    # 1. Real end-to-end deterministic eval matches reloaded best.pt exactly and preserves obs_rms.
    e2e_dir = tmp_path / "e2e"
    e2e_cfg = PPOConfig(
        total_timesteps=64,
        num_envs=1,
        num_steps=32,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=3,
        checkpoint_dir=str(e2e_dir),
        eval_interval=1,
        eval_seeds=2,
    )
    best_path = train_ppo("laptop", config=e2e_cfg)
    agent, obs_rms, meta = load_policy(best_path)
    assert meta["eval_deterministic"] is True
    assert meta["config"]["eval_interval"] == 1
    assert meta["config"]["eval_seeds"] == 2

    count_before = obs_rms.count
    mean_before = obs_rms.mean.copy()
    env = ItWalksEnv("laptop", obs_mode=meta["obs_mode"])
    try:
        agent.train()
        eval_res_1 = evaluate_policy_deterministic(agent, obs_rms, env, num_seeds=2)
        assert agent.training is True
        eval_res_2 = evaluate_policy_deterministic(agent, obs_rms, env, num_seeds=2)
        assert eval_res_1 == eval_res_2
        assert eval_res_1.mean_return == pytest.approx(meta["mean_return"], rel=1e-5, abs=1e-5)
        assert eval_res_1.mean_distance == pytest.approx(meta["mean_distance"], rel=1e-5, abs=1e-5)
        assert obs_rms.count == count_before
        assert np.allclose(obs_rms.mean, mean_before)
    finally:
        env.close()

    # 2. Synthetic eval scores verify best.pt keeps the highest deterministic eval iteration,
    #    ignores worse subsequent iterations, and runs on cadence + final iteration.
    for metric, scripted in (
        (
            "return",
            [
                DeterministicEvalResult(10.0, 0.2, (10.0,), (0.2,)),
                DeterministicEvalResult(25.0, 0.1, (25.0,), (0.1,)),
                DeterministicEvalResult(12.0, 0.9, (12.0,), (0.9,)),
            ],
        ),
        (
            "distance",
            [
                DeterministicEvalResult(50.0, 0.4, (50.0,), (0.4,)),
                DeterministicEvalResult(10.0, 1.5, (10.0,), (1.5,)),
                DeterministicEvalResult(99.0, 0.8, (99.0,), (0.8,)),
            ],
        ),
    ):
        call_count = 0

        def scripted_eval(
            _agent,
            _obs_rms,
            _env,
            num_seeds: int = 3,
            seed_offset: int = 0,
            device=None,
            results: list[DeterministicEvalResult] = scripted,
        ) -> DeterministicEvalResult:
            nonlocal call_count
            res = results[call_count]
            call_count += 1
            return res

        monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", scripted_eval)
        ckpt_dir = tmp_path / f"scripted_{metric}"
        best = train_ppo(
            "laptop",
            config=PPOConfig(
                total_timesteps=96,
                num_envs=1,
                num_steps=32,
                num_minibatches=2,
                update_epochs=1,
                hidden_dim=16,
                seed=4,
                checkpoint_dir=str(ckpt_dir),
                checkpoint_metric=metric,  # type: ignore[arg-type]
                eval_interval=1,
                eval_seeds=2,
            ),
        )
        assert call_count == 3
        _, _, best_meta = load_policy(best)
        _, _, latest_meta = load_policy(ckpt_dir / "laptop" / "latest.pt")
        # Iteration 2 (global_step=64) won in both cases; iteration 3 (global_step=96) must not overwrite it.
        assert best_meta["global_step"] == 64
        assert best_meta["eval_deterministic"] is True
        assert best_meta["mean_return"] == pytest.approx(scripted[1].mean_return)
        assert best_meta["mean_distance"] == pytest.approx(scripted[1].mean_distance)
        assert latest_meta["global_step"] == 96
        assert latest_meta["mean_return"] == pytest.approx(scripted[2].mean_return)
        assert latest_meta["mean_distance"] == pytest.approx(scripted[2].mean_distance)

    # 3. Cadence eval_interval=2 on 3 iterations evaluates at iter 2 and iter 3 (final), not iter 1.
    cadence_calls = 0

    def counting_eval(
        _agent, _obs_rms, _env, num_seeds: int = 3, seed_offset: int = 0, device=None
    ) -> DeterministicEvalResult:
        nonlocal cadence_calls
        cadence_calls += 1
        return DeterministicEvalResult(float(cadence_calls), 0.1 * cadence_calls, (1.0,), (0.1,))

    monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", counting_eval)
    train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=96,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=5,
            checkpoint_dir=str(tmp_path / "cadence"),
            eval_interval=2,
            eval_seeds=2,
        ),
    )
    assert cadence_calls == 2

    # 4. Resume from deterministic best.pt preserves best_metric and does not overwrite with worse eval.
    resume_calls = 0

    def worse_eval(
        _agent, _obs_rms, _env, num_seeds: int = 3, seed_offset: int = 0, device=None
    ) -> DeterministicEvalResult:
        nonlocal resume_calls
        resume_calls += 1
        return DeterministicEvalResult(0.5, 0.05, (0.5,), (0.05,))

    monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", worse_eval)
    train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=32,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=6,
            checkpoint_dir=str(tmp_path / "cadence"),
            eval_interval=1,
            eval_seeds=2,
            resume=True,
        ),
    )
    # Same eval_seeds=2 on a deterministic checkpoint reuses stored best_metric (no extra baseline eval).
    assert resume_calls == 1
    _, _, preserved_meta = load_policy(tmp_path / "cadence" / "laptop" / "best.pt")
    assert preserved_meta["mean_return"] == pytest.approx(2.0)

    # 5. eval_interval=0 disables deterministic evaluation completely.
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("evaluate_policy_deterministic must not run when eval_interval=0")

    monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", fail_if_called)
    disabled_dir = tmp_path / "disabled"
    disabled_best = train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=7,
            checkpoint_dir=str(disabled_dir),
            eval_interval=0,
        ),
    )
    _, _, disabled_meta = load_policy(disabled_best)
    assert disabled_meta["eval_deterministic"] is False

    # 6. Resuming a non-deterministic checkpoint with eval_interval > 0 runs a baseline eval first.
    legacy_resume_calls = 0

    def legacy_baseline_eval(
        _agent, _obs_rms, _env, num_seeds: int = 3, seed_offset: int = 0, device=None
    ) -> DeterministicEvalResult:
        nonlocal legacy_resume_calls
        legacy_resume_calls += 1
        # Baseline (call 1) gets 5.0; training iter 1 (call 2) gets 2.0 -> should not overwrite.
        score = 5.0 if legacy_resume_calls == 1 else 2.0
        return DeterministicEvalResult(score, score * 0.1, (score,), (score * 0.1,))

    monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", legacy_baseline_eval)
    train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=32,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=8,
            checkpoint_dir=str(disabled_dir),
            eval_interval=1,
            eval_seeds=2,
            resume=True,
        ),
    )
    assert legacy_resume_calls == 2
    _, _, still_legacy_meta = load_policy(disabled_best)
    assert still_legacy_meta["eval_deterministic"] is False

    # 7. Validation rejects invalid eval_interval / eval_seeds.
    with pytest.raises(ValueError, match="eval_interval"):
        train_ppo("laptop", config=PPOConfig(total_timesteps=32, num_envs=1, num_steps=32, eval_interval=-1))
    with pytest.raises(ValueError, match="eval_seeds"):
        train_ppo("laptop", config=PPOConfig(total_timesteps=32, num_envs=1, num_steps=32, eval_seeds=0))
