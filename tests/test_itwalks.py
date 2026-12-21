"""Physics, URDF/MJCF loader, CleanRL PPO, and multi-object race tests."""

from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import subprocess
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml
from typer.testing import CliRunner

from itwalks.cli import app as cli_app
from itwalks.env import ItWalksEnv
from itwalks.export import export_policy
from itwalks.ppo import PPOConfig, _compute_gae, load_policy, select_policy_action, train_ppo
from itwalks.race import run_race
from itwalks.registry import ActuatorConfig, ObjectSpec, get_object_spec, list_objects
from itwalks.render import draw_video_overlay
from itwalks.scene_builder import (
    build_race_model,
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
    assert actuator.kv == pytest.approx(0.05 * actuator.kp, abs=1e-4)
    # The rotated tip extends another half-width down. Ignore the lower visual.
    assert spec.spawn_z == pytest.approx(2.5 * size + 0.01, abs=1e-4)
    assert spec.joint_armature is not None and spec.joint_armature > 0
    env = ItWalksEnv(spec)
    try:
        env.reset(seed=0)
        assert env.model.actuator_forcerange[0] == pytest.approx((-effort, effort))
        obs, _, _, _, info = env.step(np.ones(1, dtype=np.float32))
        assert not info.get("unstable", False)
        assert np.all(np.isfinite(obs))
    finally:
        env.close()

    # A hand-written config with no actuators uses the same URDF defaults.
    spec.actuators.clear()
    armature = spec.joint_armature
    spec.joint_armature = None
    model = load_object_mjspec(spec).compile()
    assert model.actuator_forcerange[0] == pytest.approx((-effort, effort))
    assert model.actuator_gainprm[0, 0] == pytest.approx(actuator.kp)
    assert spec.camera_distance == pytest.approx(max(0.6, 3 * model.stat.extent), abs=1e-4)
    assert armature < model.dof_M0[0]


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
    <limit lower="-1.0" upper="1.0" effort="25.0" velocity="5.0"/>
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
    <limit lower="-1.0" upper="1.0" effort="25.0" velocity="5.0"/>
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
    assert "-0.0" not in yaml_text
    assert "71.428571" not in yaml_text
    assert "0.026000000" not in yaml_text

    # 4-decimal rounding for spawn_z, camera_distance, kp, kv.
    assert raw_cfg["spawn_z"] == 0.026
    assert "spawn_z: 0.026\n" in yaml_text
    assert raw_cfg["camera_distance"] == round(raw_cfg["camera_distance"], 4)
    assert raw_cfg["camera_distance"] == pytest.approx(1.569, abs=1e-3)
    act = raw_cfg["actuators"][0]
    assert act["kp"] == 71.4286
    assert act["kv"] == 3.5714
    assert "kp: 71.4286\n" in yaml_text
    assert "kv: 3.5714\n" in yaml_text

    # 4-significant-digit rounding preserves tiny inertias instead of truncating to 0.0.
    armature = raw_cfg["joint_armature"]
    damping = raw_cfg["joint_damping"]
    assert armature > 0
    assert damping > 0
    assert armature == float(f"{armature:.4g}")
    assert damping == float(f"{damping:.4g}")
    assert armature == pytest.approx(1.235e-6)
    assert damping == pytest.approx(2.469e-5)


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
        env.data.qvel[qvel_adr : qvel_adr + 3] = rz @ env.data.qvel[qvel_adr : qvel_adr + 3]
        env.data.qvel[qvel_adr + 3 : qvel_adr + 6] = rz @ env.data.qvel[qvel_adr + 3 : qvel_adr + 6]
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
    for fname in ("policy.json", "policy.h", "policy.py", "README.md"):
        assert (out_dir / fname).is_file()

    payload = json.loads((out_dir / "policy.json").read_text(encoding="utf-8"))
    assert payload["obs_mode"] == obs_mode
    assert payload["obs_dim"] == meta["obs_dim"]
    assert payload["act_dim"] == meta["act_dim"]
    assert payload["hidden_dim"] == 16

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

        # Multi-step parity between standalone policy.py and PyTorch select_policy_action.
        py_policy.reset()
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
            assert np.allclose(py_act, torch_act, atol=1e-5)

            py_ctrl = py_policy.step(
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
