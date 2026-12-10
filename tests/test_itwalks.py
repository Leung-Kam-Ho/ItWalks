"""Physics, URDF/MJCF loader, CleanRL PPO, and multi-object race tests."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from itwalks.env import ItWalksEnv
from itwalks.ppo import PPOConfig, load_policy, train_ppo
from itwalks.registry import get_object_spec, list_objects
from itwalks.render import draw_video_overlay
from itwalks.scene_builder import build_race_model, compute_object_observation
from itwalks.urdf_loader import scaffold_urdf_object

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
