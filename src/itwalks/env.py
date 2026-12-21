"""Gymnasium environment for training non-walking objects to move in MuJoCo."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np

from itwalks.registry import (
    ObjectSpec,
    ObsMode,
    get_object_spec,
    validate_obs_mode,
    validate_phase_clock_hz,
)
from itwalks.rewards import RewardContext, evaluate_reward, load_reward_fn
from itwalks.scene_builder import (
    build_single_object_model,
    compute_object_observation,
    map_normalized_action,
    set_neutral_actuator_ctrl,
)

RESET_SETTLE_SUBSTEPS = 25


class ItWalksEnv(gym.Env):
    """Single-object MuJoCo locomotion environment.

    Every object spawns on an unactuated 6-DoF free joint and can only actuate its
    own realistic internal hinges, drawers, and motors. There is no uprightness
    termination—tipping, rolling, flipping, and hopping are all encouraged!
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        object_spec: str | ObjectSpec,
        render_mode: str | None = None,
        render_width: int = 1280,
        render_height: int = 720,
        obs_mode: ObsMode | None = None,
        phase_clock_hz: tuple[float, float] | None = None,
    ) -> None:
        super().__init__()
        self.spec_obj: ObjectSpec = (
            get_object_spec(object_spec) if isinstance(object_spec, str) else object_spec
        )
        self.obs_mode: ObsMode = validate_obs_mode(
            obs_mode if obs_mode is not None else self.spec_obj.obs_mode
        )
        self.phase_clock_hz: tuple[float, float] = validate_phase_clock_hz(
            phase_clock_hz if phase_clock_hz is not None else self.spec_obj.phase_clock_hz
        )
        self.render_mode = render_mode
        self.render_width = render_width
        self.render_height = render_height

        self.model, self.obj_slice = build_single_object_model(self.spec_obj)
        self.data = mujoco.MjData(self.model)

        self.frame_skip = self.spec_obj.frame_skip
        self.dt = float(self.model.opt.timestep) * self.frame_skip
        self.max_steps = self.spec_obj.episode_steps

        self.act_dim = len(self.obj_slice.actuator_ids)
        self.prev_action = np.zeros(self.act_dim, dtype=np.float32)
        self.step_count = 0
        self.prev_pos = np.zeros(3, dtype=np.float64)
        self.start_x = 0.0
        self._reward_fn = load_reward_fn(self.spec_obj)

        yaw_rad = np.deg2rad(self.spec_obj.spawn_yaw)
        # Body-local unit vector that points along world +X at spawn orientation.
        self._spawn_forward_local = np.array(
            [np.cos(yaw_rad), -np.sin(yaw_rad), 0.0], dtype=np.float64
        )

        # Precompute internal joint limits aligned with obj_slice.joint_qpos_adrs for reset clamping.
        qpos_adr_to_jid = {
            int(self.model.jnt_qposadr[jid]): jid
            for jid in range(self.model.njnt)
            if int(self.model.jnt_type[jid])
            in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
        }
        self._joint_limited = np.zeros(len(self.obj_slice.joint_qpos_adrs), dtype=bool)
        self._joint_low = np.full(len(self.obj_slice.joint_qpos_adrs), -np.inf, dtype=np.float64)
        self._joint_high = np.full(len(self.obj_slice.joint_qpos_adrs), np.inf, dtype=np.float64)
        for idx, qadr in enumerate(self.obj_slice.joint_qpos_adrs):
            jid = qpos_adr_to_jid.get(int(qadr))
            if jid is not None and bool(self.model.jnt_limited[jid]):
                lo, hi = float(self.model.jnt_range[jid, 0]), float(self.model.jnt_range[jid, 1])
                if lo <= hi:
                    self._joint_limited[idx] = True
                    self._joint_low[idx] = lo
                    self._joint_high[idx] = hi

        # Compute exact observation dimension via a dummy forward pass.
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        sample_obs = self._get_obs()

        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.act_dim,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=sample_obs.shape, dtype=np.float32
        )

        self._renderer: mujoco.Renderer | None = None
        self._camera = mujoco.MjvCamera()
        self._init_camera()

    def _init_camera(self) -> None:
        mujoco.mjv_defaultCamera(self._camera)
        self._camera.distance = self.spec_obj.camera_distance
        self._camera.azimuth = 115.0
        self._camera.elevation = self.spec_obj.camera_elevation
        self._camera.lookat[:] = [0.0, 0.0, 0.25]

    def _get_obs(self) -> np.ndarray:
        return compute_object_observation(
            self.model,
            self.data,
            self.obj_slice,
            self.prev_action,
            obs_mode=self.obs_mode,
            phase_clock_hz=self.phase_clock_hz,
        )

    def _root_pos(self) -> np.ndarray:
        return self.data.subtree_com[self.obj_slice.root_body_id].copy()

    def _bad_warning_count(self) -> int:
        return (
            int(self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
            + int(self.data.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number)
            + int(self.data.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number)
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Small random perturbation to internal joints (clamped to limits) & root yaw.
        if len(self.obj_slice.joint_qpos_adrs) > 0:
            noise = self.np_random.uniform(-0.02, 0.02, size=len(self.obj_slice.joint_qpos_adrs))
            q = self.data.qpos[self.obj_slice.joint_qpos_adrs] + noise
            if np.any(self._joint_limited):
                q = np.where(
                    self._joint_limited,
                    np.clip(q, self._joint_low, self._joint_high),
                    q,
                )
            self.data.qpos[self.obj_slice.joint_qpos_adrs] = q

        yaw_noise = float(self.np_random.uniform(-0.05, 0.05))
        half_yaw = 0.5 * yaw_noise
        yaw_quat = np.array([np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)], dtype=np.float64)
        root_quat_slice = slice(self.obj_slice.root_qpos_adr + 3, self.obj_slice.root_qpos_adr + 7)
        base_quat = self.data.qpos[root_quat_slice].copy()
        perturbed_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(perturbed_quat, yaw_quat, base_quat)
        self.data.qpos[root_quat_slice] = perturbed_quat

        # Hold neutral/initial poses on position actuators while settling cleanly on the floor.
        set_neutral_actuator_ctrl(self.model, self.data, self.obj_slice)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(RESET_SETTLE_SUBSTEPS):
            mujoco.mj_step(self.model, self.data)

        # Reset simulation time to 0.0 so phase_clock aligns with exported runners, and refresh
        # derived kinematics/contacts to match post-settling qpos/qvel.
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.prev_action = np.zeros(self.act_dim, dtype=np.float32)
        self.step_count = 0
        pos = self._root_pos()
        self.start_x = float(pos[0])
        self.prev_pos = pos.copy()

        return self._get_obs(), {"distance_x": 0.0}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        ctrl = map_normalized_action(self.obj_slice, action)
        self.data.ctrl[self.obj_slice.actuator_ids] = ctrl

        bad_warnings_before = self._bad_warning_count()
        unstable = False
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if self._bad_warning_count() > bad_warnings_before or not (
                np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))
            ):
                unstable = True
                break

        if not unstable:
            # Refresh derived kinematics, CoM, velocities, contacts, and actuator forces
            # so RewardContext and _get_obs() match post-integration qpos/qvel.
            mujoco.mj_forward(self.model, self.data)
            if self._bad_warning_count() > bad_warnings_before or not (
                np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))
            ):
                unstable = True

        self.step_count += 1
        prev_action = self.prev_action
        self.prev_action = action.copy()

        if unstable:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return obs, -5.0, True, False, {"distance_x": 0.0, "unstable": True}

        pos = self._root_pos()
        prev_pos = self.prev_pos
        self.prev_pos = pos.copy()

        curr_x = float(pos[0])
        curr_y = float(pos[1])
        curr_z = float(pos[2])

        forward_vel = (curr_x - float(prev_pos[0])) / self.dt
        lateral_vel = (curr_y - float(prev_pos[1])) / self.dt

        quat = self.data.qpos[self.obj_slice.root_qpos_adr + 3 : self.obj_slice.root_qpos_adr + 7]
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, quat)
        root_rot = mat.reshape(3, 3)
        upright = float(root_rot[2, 2])
        heading_cos = float((root_rot @ self._spawn_forward_local)[0])

        ctx = RewardContext(
            model=self.model,
            data=self.data,
            obj_slice=self.obj_slice,
            spec=self.spec_obj,
            action=action,
            prev_action=prev_action,
            pos=pos,
            prev_pos=prev_pos,
            start_x=self.start_x,
            dt=self.dt,
            step_count=self.step_count,
            forward_vel=forward_vel,
            lateral_vel=lateral_vel,
            root_rot=root_rot,
            upright=upright,
            heading_cos=heading_cos,
            joint_pos=self.data.qpos[self.obj_slice.joint_qpos_adrs].copy(),
            joint_vel=self.data.qvel[self.obj_slice.joint_qvel_adrs].copy(),
        )
        reward, custom_terminated, extra_info = evaluate_reward(self._reward_fn, ctx)

        terminated = bool(custom_terminated or curr_z > 12.0 or abs(curr_x) > 100.0)
        truncated = bool(self.step_count >= self.max_steps)

        obs = self._get_obs()
        info = {
            "distance_x": curr_x - self.start_x,
            "forward_vel": forward_vel,
            "y_offset": curr_y,
            **extra_info,
        }
        return obs, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        pos = self._root_pos()
        # Smoothly follow the object along X and Y.
        target = np.array([pos[0], pos[1], max(0.20, min(0.8, pos[2] + 0.12))])
        self._camera.lookat[:] = 0.85 * self._camera.lookat + 0.15 * target
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
