"""ItWalksEnv physics, reset settling, observation modes, and IMU invariance tests."""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import pytest
import yaml

from itwalks.bench import benchmark_object
from itwalks.env import ItWalksEnv
from itwalks.ppo import PPOConfig
from itwalks.registry import (
    ActuatorConfig,
    DomainRandomizationConfig,
    ObjectSpec,
    get_object_spec,
)
from itwalks.rewards import RewardContext
from itwalks.scene_builder import (
    IMU_UPRIGHT_Z_THRESHOLD,
    build_race_model,
    build_single_object_model,
    compute_imu_body_resting_z,
    compute_object_observation,
    describe_observation_layout,
    map_normalized_action,
    warn_on_inverted_imu_body,
)
from itwalks.urdf_loader import scaffold_urdf_object

ALL_OBJECT_NAMES = [
    "3d_printer",
    "desk_lamp",
    "desk_lamp_st3215",
    "filing_cabinet",
    "laptop",
    "office_chair",
    "real_desk_lamp",
    "stapler",
    "random_blob_4",
]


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


def test_imu_body_yaml_parsing_and_validation(tmp_path: Path) -> None:
    """object.yaml parses optional imu_body (default None) and rejects unknown body names."""
    assert get_object_spec("laptop").imu_body is None
    assert get_object_spec("real_desk_lamp").imu_body == "h30_imu_1"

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


@pytest.mark.parametrize("imu_body", ["h30_imu_1", "tube_servo_mount_1", "servo_head_mount_1"])
def test_imu_body_real_desk_lamp_non_root_links_yaw_and_xy_invariance(imu_body: str) -> None:
    """real_desk_lamp with imu_body on a non-root link is exact and yaw-/XY-invariant."""
    spec = replace(get_object_spec("real_desk_lamp"), imu_body=imu_body)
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
        env.data.qpos[env.obj_slice.joint_qpos_adrs[:3]] = [0.1, -0.15, 0.2]
        env.data.qvel[env.obj_slice.joint_qvel_adrs[:3]] = [0.4, -0.6, 0.8]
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


def test_domain_randomization_disabled_preserves_exact_determinism() -> None:
    """Omitting or disabling domain_randomization produces bit-for-bit identical rollouts."""
    base_spec = get_object_spec("laptop")
    dr_cfg = DomainRandomizationConfig(
        friction_scale=(0.5, 1.5),
        mass_scale=(0.8, 1.2),
        action_delay_steps=2,
        imu_noise_std=0.05,
        push_interval_steps=5,
        push_vel_std=0.2,
    )
    dr_spec = replace(base_spec, domain_randomization=dr_cfg)
    disabled_spec = replace(base_spec, domain_randomization=replace(dr_cfg, enabled=False))

    env_nominal = ItWalksEnv(base_spec)
    env_forced_off = ItWalksEnv(dr_spec, domain_randomization=False)
    env_yaml_off = ItWalksEnv(disabled_spec)
    try:
        assert not env_nominal.domain_randomization_enabled
        assert not env_forced_off.domain_randomization_enabled
        assert not env_yaml_off.domain_randomization_enabled

        obs_a, _ = env_nominal.reset(seed=7)
        obs_b, _ = env_forced_off.reset(seed=7)
        obs_c, _ = env_yaml_off.reset(seed=7)
        assert np.array_equal(obs_a, obs_b)
        assert np.array_equal(obs_a, obs_c)

        for step_idx in range(25):
            act = np.array([np.sin(0.4 * (step_idx + 1))], dtype=np.float32)
            out_a = env_nominal.step(act)
            out_b = env_forced_off.step(act)
            out_c = env_yaml_off.step(act)
            assert np.array_equal(out_a[0], out_b[0])
            assert np.array_equal(out_a[0], out_c[0])
            assert out_a[1] == out_b[1] == out_c[1]
            assert np.array_equal(env_nominal.data.qpos, env_forced_off.data.qpos)
            assert np.array_equal(env_nominal.data.qvel, env_yaml_off.data.qvel)
    finally:
        env_nominal.close()
        env_forced_off.close()
        env_yaml_off.close()


def test_domain_randomization_seeded_reproducibility_mass_friction_and_restoration() -> None:
    """DR samples friction & mass/inertia deterministically per seed and restores nominal cleanly."""
    base_spec = get_object_spec("laptop")
    dr_cfg = DomainRandomizationConfig(
        friction_scale=(0.55, 1.45),
        mass_scale=(0.80, 1.25),
        action_delay_steps=2,
        imu_noise_std=0.03,
        push_interval_steps=10,
        push_vel_std=0.15,
    )
    dr_spec = replace(base_spec, domain_randomization=dr_cfg)

    env_ref = ItWalksEnv(base_spec)
    env = ItWalksEnv(dr_spec)
    warnings_seen: list[str] = []
    mujoco.set_mju_user_warning(warnings_seen.append)
    try:
        assert env.domain_randomization_enabled
        nominal_friction = env_ref.model.geom_friction.copy()
        nominal_mass = env_ref.model.body_mass.copy()
        nominal_inertia = env_ref.model.body_inertia.copy()
        nominal_subtreemass = env_ref.model.body_subtreemass.copy()
        nominal_dof_m0 = env_ref.model.dof_M0.copy()

        # 1. Seeded reproducibility: seed=17 -> seed=99 -> seed=17 reproduces bit-for-bit.
        obs_17_a, _ = env.reset(seed=17)
        state_17_a = env.domain_randomization_state
        friction_17_a = env.model.geom_friction.copy()
        mass_17_a = env.model.body_mass.copy()
        inertia_17_a = env.model.body_inertia.copy()
        traj_17_a = []
        for s in range(25):
            act = np.array([np.cos(0.3 * s)], dtype=np.float32)
            o, r, _, _, _ = env.step(act)
            traj_17_a.append((o.copy(), r))

        # Verify scales stay strictly within bounds and inertia scales proportionally with mass.
        assert 0.55 <= state_17_a["friction_scale"] <= 1.45
        assert np.allclose(friction_17_a, nominal_friction * state_17_a["friction_scale"])
        mass_ids = np.where(nominal_mass > 0.0)[0]
        assert len(mass_ids) >= 2
        assert np.all(state_17_a["mass_scales"] >= 0.80)
        assert np.all(state_17_a["mass_scales"] <= 1.25)
        assert np.allclose(mass_17_a[mass_ids], nominal_mass[mass_ids] * state_17_a["mass_scales"])
        assert np.allclose(
            inertia_17_a[mass_ids],
            nominal_inertia[mass_ids] * state_17_a["mass_scales"][:, None],
        )
        # Derived MuJoCo mass constants (mj_setConst) reflect the randomized masses.
        assert env.model.body_subtreemass[0] == pytest.approx(float(np.sum(mass_17_a)))

        # Run a different seed and confirm parameters actually vary across seeds.
        env.reset(seed=99)
        state_99 = env.domain_randomization_state
        assert state_99["friction_scale"] != state_17_a["friction_scale"]
        assert not np.allclose(state_99["mass_scales"], state_17_a["mass_scales"])

        # Re-seed with 17: must match run A bit-for-bit (no compounding across resets).
        obs_17_b, _ = env.reset(seed=17)
        assert np.array_equal(obs_17_a, obs_17_b)
        assert np.array_equal(env.model.geom_friction, friction_17_a)
        assert np.array_equal(env.model.body_mass, mass_17_a)
        assert np.array_equal(env.model.body_inertia, inertia_17_a)
        for s in range(25):
            act = np.array([np.cos(0.3 * s)], dtype=np.float32)
            o, r, _, _, _ = env.step(act)
            assert np.array_equal(o, traj_17_a[s][0])
            assert r == traj_17_a[s][1]

        # 2. Per-episode disable via reset(options=...) restores nominal physics cleanly.
        obs_opt_off, _ = env.reset(seed=5, options={"domain_randomization": False})
        obs_ref_5, _ = env_ref.reset(seed=5)
        assert not env.domain_randomization_state["active"]
        assert np.array_equal(env.model.geom_friction, nominal_friction)
        assert np.array_equal(env.model.body_mass, nominal_mass)
        assert np.array_equal(env.model.body_inertia, nominal_inertia)
        assert np.allclose(env.model.body_subtreemass, nominal_subtreemass, atol=0.0)
        assert np.allclose(env.model.dof_M0, nominal_dof_m0, atol=0.0)
        assert np.array_equal(obs_opt_off, obs_ref_5)

        # Next reset without options re-applies configured DR.
        env.reset(seed=17)
        assert env.domain_randomization_state["active"]
        assert np.array_equal(env.model.body_mass, mass_17_a)

        # 3. Persistent disable via set_domain_randomization(False) immediately restores nominal.
        env.set_domain_randomization(False)
        assert not env.domain_randomization_enabled
        assert np.array_equal(env.model.geom_friction, nominal_friction)
        assert np.array_equal(env.model.body_mass, nominal_mass)
        assert np.array_equal(env.model.body_inertia, nominal_inertia)
        obs_off, _ = env.reset(seed=5)
        assert np.array_equal(obs_off, obs_ref_5)

        # Re-enabling works cleanly.
        env.set_domain_randomization(True)
        assert env.domain_randomization_enabled
        obs_reenabled, _ = env.reset(seed=17)
        assert np.array_equal(obs_reenabled, obs_17_a)
        assert not warnings_seen, f"Unexpected MuJoCo warnings: {warnings_seen}"
    finally:
        env.close()
        env_ref.close()
        mujoco.set_mju_user_warning(None)


def test_domain_randomization_action_delay_fifo() -> None:
    """action_delay_steps simulates 0..N step servo latency via an exact FIFO action queue."""
    base_spec = get_object_spec("laptop")
    dr_spec = replace(
        base_spec,
        domain_randomization=DomainRandomizationConfig(action_delay_steps=3),
    )
    env = ItWalksEnv(dr_spec)
    try:
        seen_delays: set[int] = set()
        seed_with_delay_ge_2: int | None = None
        for seed in range(40):
            env.reset(seed=seed)
            delay = env.domain_randomization_state["action_delay_steps"]
            assert 0 <= delay <= 3
            seen_delays.add(delay)
            if delay >= 2 and seed_with_delay_ge_2 is None:
                seed_with_delay_ge_2 = seed
        assert seen_delays == {0, 1, 2, 3}
        assert seed_with_delay_ge_2 is not None

        env.reset(seed=seed_with_delay_ge_2)
        delay = env.domain_randomization_state["action_delay_steps"]
        assert delay >= 2

        actions = [
            np.array([0.9], dtype=np.float32),
            np.array([-0.6], dtype=np.float32),
            np.array([0.4], dtype=np.float32),
            np.array([-0.2], dtype=np.float32),
            np.array([0.75], dtype=np.float32),
            np.array([-0.85], dtype=np.float32),
        ]
        zero_ctrl = map_normalized_action(env.obj_slice, np.zeros(env.act_dim, dtype=np.float32))
        for idx, act in enumerate(actions):
            env.step(act)
            # prev_action reflects the commanded action (as on real hardware).
            assert np.allclose(env.prev_action, act)
            expected_ctrl = (
                zero_ctrl
                if idx < delay
                else map_normalized_action(env.obj_slice, actions[idx - delay])
            )
            assert np.allclose(env.data.ctrl[env.obj_slice.actuator_ids], expected_ctrl, atol=1e-6)
    finally:
        env.close()


def test_domain_randomization_fixed_action_delay_and_bounds() -> None:
    """action_delay_min_steps supports exact fixed latency (e.g. 2 steps) and lower-bounded ranges."""
    base_spec = get_object_spec("laptop")
    fixed_env = ItWalksEnv(
        replace(
            base_spec,
            domain_randomization=DomainRandomizationConfig(
                action_delay_min_steps=2, action_delay_steps=2
            ),
        )
    )
    bounded_env = ItWalksEnv(
        replace(
            base_spec,
            domain_randomization=DomainRandomizationConfig(
                action_delay_min_steps=1, action_delay_steps=2
            ),
        )
    )
    try:
        for seed in range(10):
            fixed_env.reset(seed=seed)
            assert fixed_env.domain_randomization_state["action_delay_steps"] == 2

        bounded_seen: set[int] = set()
        for seed in range(30):
            bounded_env.reset(seed=seed)
            d = bounded_env.domain_randomization_state["action_delay_steps"]
            assert d in (1, 2)
            bounded_seen.add(d)
        assert bounded_seen == {1, 2}
    finally:
        fixed_env.close()
        bounded_env.close()


@pytest.mark.parametrize("obs_mode", ["imu", "full", "servo_only"])
def test_domain_randomization_imu_noise_targets_only_imu_channels(obs_mode: str) -> None:
    """imu_noise_std adds Gaussian noise exclusively to gravity_local and ang_vel_local."""
    std = 0.08
    base_spec = get_object_spec("laptop")
    dr_spec = replace(
        base_spec,
        domain_randomization=DomainRandomizationConfig(imu_noise_std=std),
    )
    env = ItWalksEnv(dr_spec, obs_mode=obs_mode)  # type: ignore[arg-type]
    try:
        layout = describe_observation_layout(
            obs_mode,  # type: ignore[arg-type]
            len(env.obj_slice.joint_qpos_adrs),
            env.act_dim,
        )
        imu_mask = np.zeros(env.observation_space.shape[0], dtype=bool)
        for entry in layout:
            if entry["name"] in ("gravity_local", "ang_vel_local"):
                imu_mask[int(entry["start"]) : int(entry["end"])] = True

        obs, _ = env.reset(seed=42)
        clean_0 = compute_object_observation(
            env.model, env.data, env.obj_slice, env.prev_action, obs_mode=obs_mode  # type: ignore[arg-type]
        )
        assert np.array_equal(obs[~imu_mask], clean_0[~imu_mask])

        deltas: list[np.ndarray] = []
        if np.any(imu_mask):
            deltas.append(obs[imu_mask] - clean_0[imu_mask])
        for step_idx in range(60):
            act = np.array([np.sin(0.2 * step_idx)], dtype=np.float32)
            obs, _, term, trunc, _ = env.step(act)
            assert not term and not trunc
            clean = compute_object_observation(
                env.model, env.data, env.obj_slice, env.prev_action, obs_mode=obs_mode  # type: ignore[arg-type]
            )
            # Non-IMU channels must remain completely untouched.
            assert np.array_equal(obs[~imu_mask], clean[~imu_mask])
            if np.any(imu_mask):
                deltas.append(obs[imu_mask] - clean[imu_mask])

        if obs_mode == "servo_only":
            assert not np.any(imu_mask)
        else:
            stacked = np.concatenate(deltas)
            assert np.any(np.abs(stacked) > 1e-3)
            # Empirical std over 61 * 6 = 366 samples should closely track configured std=0.08.
            assert float(np.std(stacked)) == pytest.approx(std, rel=0.35)
    finally:
        env.close()


def test_domain_randomization_velocity_pushes() -> None:
    """push_interval_steps and push_vel_std inject horizontal root velocity perturbations on cadence."""
    base_spec = get_object_spec("laptop")
    dr_spec = replace(
        base_spec,
        domain_randomization=DomainRandomizationConfig(
            push_interval_steps=5,
            push_vel_std=0.3,
        ),
    )
    env_nom = ItWalksEnv(base_spec)
    env_push = ItWalksEnv(dr_spec)
    try:
        obs_n, _ = env_nom.reset(seed=3)
        obs_p, _ = env_push.reset(seed=3)
        assert np.array_equal(obs_n, obs_p)

        zero_act = np.zeros(env_nom.act_dim, dtype=np.float32)
        for step_idx in range(1, 5):
            on, _, _, _, _ = env_nom.step(zero_act)
            op, _, _, _, _ = env_push.step(zero_act)
            assert env_push.domain_randomization_state["push_count"] == 0
            assert np.array_equal(on, op)
            assert np.array_equal(env_nom.data.qvel, env_push.data.qvel)

        # Step 5 triggers the first push -> horizontal root velocity / position diverges cleanly.
        env_nom.step(zero_act)
        obs_p5, rew_p5, _, _, info_p5 = env_push.step(zero_act)
        assert env_push.domain_randomization_state["push_count"] == 1
        assert np.all(np.isfinite(obs_p5)) and np.isfinite(rew_p5)
        assert not info_p5.get("unstable", False)
        qvel_adr = env_push.obj_slice.root_qvel_adr
        assert not np.allclose(
            env_push.data.qvel[qvel_adr : qvel_adr + 2],
            env_nom.data.qvel[qvel_adr : qvel_adr + 2],
            atol=1e-4,
        )

        # Steps 6..10 trigger the second push on step 10.
        for _ in range(5):
            env_push.step(zero_act)
        assert env_push.domain_randomization_state["push_count"] == 2
    finally:
        env_nom.close()
        env_push.close()


@pytest.mark.parametrize("object_name", ["laptop", "desk_lamp", "3d_printer", "real_desk_lamp"])
def test_domain_randomization_all_features_stable_without_warnings(object_name: str) -> None:
    """Enabling all DR features together produces finite states and zero MuJoCo warnings."""
    dr_cfg = DomainRandomizationConfig(
        friction_scale=(0.6, 1.4),
        mass_scale=(0.85, 1.15),
        action_delay_steps=2,
        imu_noise_std=0.02,
        push_interval_steps=15,
        push_vel_std=0.15,
    )
    spec = replace(get_object_spec(object_name), domain_randomization=dr_cfg)
    warnings_seen: list[str] = []
    mujoco.set_mju_user_warning(warnings_seen.append)
    env = ItWalksEnv(spec)
    try:
        for seed in (0, 1):
            obs, _ = env.reset(seed=seed)
            assert np.all(np.isfinite(obs))
            for step_idx in range(35):
                act = np.sin(np.full(env.act_dim, step_idx * 0.2, dtype=np.float32))
                obs, reward, terminated, truncated, info = env.step(act)
                assert np.all(np.isfinite(obs))
                assert np.isfinite(reward)
                assert not info.get("unstable", False)
                if terminated or truncated:
                    break
        assert not warnings_seen, f"Unexpected MuJoCo warnings on {object_name}: {warnings_seen}"
    finally:
        env.close()
        mujoco.set_mju_user_warning(None)


def test_phase_clock_hz_yaml_parsing_validation_and_env_obs(tmp_path: Path) -> None:
    """object.yaml parses optional phase_clock_hz, rejects invalid specs, and drives ItWalksEnv obs."""
    assert get_object_spec("laptop").phase_clock_hz == (1.0, 2.5)
    assert get_object_spec("desk_lamp").phase_clock_hz == (1.0, 2.5)

    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="harmonic_laptop", objects_dir=tmp_path)
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # Default when omitted is (1.0, 2.5).
    assert get_object_spec("harmonic_laptop", objects_dir=tmp_path).phase_clock_hz == (1.0, 2.5)

    # Custom integer harmonics parse cleanly as tuple[float, float].
    raw_cfg["phase_clock_hz"] = [1.0, 2.0]
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    spec = get_object_spec("harmonic_laptop", objects_dir=tmp_path)
    assert spec.phase_clock_hz == (1.0, 2.0)

    # Invalid values raise ValueError or TypeError.
    for bad_val, exc_type in (
        ([1.0], ValueError),
        ([1.0, 2.0, 3.0], ValueError),
        ([0.0, 2.0], ValueError),
        ([1.0, -2.0], ValueError),
        ([float("nan"), 2.0], ValueError),
        ([1.0, float("inf")], ValueError),
        ([True, 2.0], TypeError),
        ("1.0, 2.0", TypeError),
        (1.0, TypeError),
        ({"f1": 1.0, "f2": 2.0}, TypeError),
    ):
        bad_cfg = dict(raw_cfg)
        bad_cfg["phase_clock_hz"] = bad_val
        cfg_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
        with pytest.raises(exc_type, match="phase_clock_hz"):
            get_object_spec("harmonic_laptop", objects_dir=tmp_path)

    # ItWalksEnv uses spec.phase_clock_hz and repeats cleanly at t=1.0 s for [1.0, 2.0].
    env = ItWalksEnv(spec)
    try:
        assert env.phase_clock_hz == (1.0, 2.0)
        obs0, _ = env.reset(seed=0)
        assert np.allclose(obs0[-4:], [0.0, 1.0, 0.0, 1.0], atol=1e-6)

        for step_idx in range(1, 6):
            obs, _, _, _, _ = env.step(np.zeros(env.act_dim, dtype=np.float32))
            t = step_idx * env.dt
            expected_clock = np.array(
                [
                    np.sin(2.0 * np.pi * 1.0 * t),
                    np.cos(2.0 * np.pi * 1.0 * t),
                    np.sin(2.0 * np.pi * 2.0 * t),
                    np.cos(2.0 * np.pi * 2.0 * t),
                ],
                dtype=np.float32,
            )
            assert np.allclose(obs[-4:], expected_clock, atol=1e-6)

        # At t=1.0 s, (1.0, 2.0) returns to [0, 1, 0, 1] while (1.0, 2.5) flips sign to [0, 1, 0, -1].
        env.data.time = 1.0
        obs_1s = compute_object_observation(
            env.model, env.data, env.obj_slice, np.zeros(env.act_dim, dtype=np.float32)
        )
        assert np.allclose(obs_1s[-4:], [0.0, 1.0, 0.0, 1.0], atol=1e-6)
        obs_1s_default = compute_object_observation(
            env.model,
            env.data,
            env.obj_slice,
            np.zeros(env.act_dim, dtype=np.float32),
            phase_clock_hz=(1.0, 2.5),
        )
        assert np.allclose(obs_1s_default[-4:], [0.0, 1.0, 0.0, -1.0], atol=1e-6)
    finally:
        env.close()

    # Explicit phase_clock_hz override on ItWalksEnv takes precedence over spec.phase_clock_hz.
    env_override = ItWalksEnv(spec, phase_clock_hz=(0.5, 1.5))
    try:
        assert env_override.phase_clock_hz == (0.5, 1.5)
        env_override.reset(seed=0)
        obs1, _, _, _, _ = env_override.step(np.zeros(env_override.act_dim, dtype=np.float32))
        t = env_override.dt
        expected_override = np.array(
            [
                np.sin(2.0 * np.pi * 0.5 * t),
                np.cos(2.0 * np.pi * 0.5 * t),
                np.sin(2.0 * np.pi * 1.5 * t),
                np.cos(2.0 * np.pi * 1.5 * t),
            ],
            dtype=np.float32,
        )
        assert np.allclose(obs1[-4:], expected_override, atol=1e-6)
    finally:
        env_override.close()


def test_inverted_or_tilted_imu_body_emits_warning(tmp_path: Path) -> None:
    """Building an env or model with an inverted or strongly tilted imu_body emits a clear warning."""
    # Built-in real_desk_lamp has upright h30_imu_1 and must not warn.
    with warnings.catch_warnings(record=True) as built_in_warns:
        warnings.simplefilter("always", UserWarning)
        env_lamp = ItWalksEnv("real_desk_lamp")
        env_lamp.close()
    assert not [w for w in built_in_warns if "imu_body" in str(w.message)]

    # Build a laptop variant with fixed child IMU links at 0°, 45°, 75°, and 180° roll.
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="imu_orient_laptop", objects_dir=tmp_path)
    urdf_path = dest / "model.urdf"
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    for link_name, roll_rad in (
        ("imu_upright", "0 0 0"),
        ("imu_tilted_45", "0.7853981634 0 0"),
        ("imu_tilted_75", "1.3089969390 0 0"),
        ("imu_inverted", "3.1415926536 0 0"),
    ):
        link_el = ET.SubElement(root, "link", {"name": link_name})
        inertial = ET.SubElement(link_el, "inertial")
        ET.SubElement(inertial, "mass", {"value": "0.01"})
        ET.SubElement(
            inertial,
            "inertia",
            {"ixx": "1e-5", "iyy": "1e-5", "izz": "1e-5", "ixy": "0", "ixz": "0", "iyz": "0"},
        )
        joint_el = ET.SubElement(root, "joint", {"name": f"fix_{link_name}", "type": "fixed"})
        ET.SubElement(joint_el, "origin", {"xyz": "0 0 0.02", "rpy": roll_rad})
        ET.SubElement(joint_el, "parent", {"link": "base_link"})
        ET.SubElement(joint_el, "child", {"link": link_name})
    tree.write(urdf_path, encoding="utf-8", xml_declaration=True)

    base_spec = get_object_spec("imu_orient_laptop", objects_dir=tmp_path)

    # 1. Default (None), 0°, and 45° (rot[2,2] ≈ 0.707 >= 0.5) must NOT warn.
    for ok_body, expected_z in (
        (None, 1.0),
        ("imu_upright", 1.0),
        ("imu_tilted_45", float(np.cos(np.deg2rad(45.0)))),
    ):
        spec_ok = replace(base_spec, imu_body=ok_body)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            env_ok = ItWalksEnv(spec_ok)
            try:
                z_dot, _grav = compute_imu_body_resting_z(env_ok.model, env_ok.obj_slice)
                assert z_dot == pytest.approx(expected_z, abs=1e-4)
                assert z_dot >= IMU_UPRIGHT_Z_THRESHOLD
                assert not warn_on_inverted_imu_body(env_ok.model, env_ok.obj_slice)
            finally:
                env_ok.close()
        assert not [w for w in caught if "imu_body" in str(w.message)]

    # 2. 180° inverted imu_body (rot[2,2] ≈ -1.0, gravity_local ≈ [0, 0, +1]) warns on
    #    env build, model build, race build, and benchmark_object.
    spec_inv = replace(base_spec, imu_body="imu_inverted")
    with pytest.warns(UserWarning, match=r"imu_inverted.*inverted.*rot\[2, 2\]=-1\.000"):
        env_inv = ItWalksEnv(spec_inv)
    try:
        z_dot, grav = compute_imu_body_resting_z(env_inv.model, env_inv.obj_slice)
        assert z_dot == pytest.approx(-1.0, abs=1e-4)
        assert np.allclose(grav, [0.0, 0.0, 1.0], atol=1e-4)
    finally:
        env_inv.close()

    with pytest.warns(UserWarning, match=r"imu_inverted.*inverted"):
        build_single_object_model(spec_inv)

    spec_up = replace(base_spec, imu_body="imu_upright")
    with pytest.warns(UserWarning, match=r"imu_inverted.*inverted"):
        build_race_model([spec_up, spec_inv], lane_spacing=1.5)

    with pytest.warns(UserWarning, match=r"imu_inverted.*inverted"):
        benchmark_object(spec_inv, seeds=1, steps=2, random_policy=True)

    # 3. 75° tilted imu_body (rot[2,2] ≈ 0.259 < 0.5) warns as strongly tilted.
    spec_tilted = replace(base_spec, imu_body="imu_tilted_75")
    with pytest.warns(UserWarning, match=r"imu_tilted_75.*strongly tilted"):
        env_tilted = ItWalksEnv(spec_tilted)
    env_tilted.close()
