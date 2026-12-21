"""Physics, URDF/MJCF loader, CleanRL PPO, and multi-object race tests."""

from __future__ import annotations

import struct
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml

from itwalks.env import ItWalksEnv
from itwalks.ppo import PPOConfig, load_policy, train_ppo
from itwalks.registry import get_object_spec, list_objects
from itwalks.render import draw_video_overlay
from itwalks.scene_builder import build_race_model, compute_object_observation
from itwalks.urdf_loader import load_object_mjspec, scaffold_urdf_object

ALL_OBJECT_NAMES = [
    "3d_printer",
    "desk_lamp",
    "filing_cabinet",
    "laptop",
    "office_chair",
    "stapler",
    "random_blob_4",
]


def test_registry_discovers_builtin_objects() -> None:
    names = {spec.name for spec in list_objects()}
    expected = {"3d_printer", "desk_lamp", "filing_cabinet", "laptop", "office_chair", "stapler"}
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
