"""Gymnasium environment for training non-walking objects to move in MuJoCo."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np

from itwalks.registry import ObjectSpec, get_object_spec
from itwalks.scene_builder import (
    build_single_object_model,
    compute_object_observation,
    map_normalized_action,
)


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
    ) -> None:
        super().__init__()
        self.spec_obj: ObjectSpec = (
            get_object_spec(object_spec) if isinstance(object_spec, str) else object_spec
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
        self.prev_x = 0.0
        self.start_x = 0.0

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
        return compute_object_observation(self.model, self.data, self.obj_slice, self.prev_action)

    def _root_pos(self) -> np.ndarray:
        adr = self.obj_slice.root_qpos_adr
        return self.data.qpos[adr : adr + 3].copy()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        # Small random perturbation to internal joints & root yaw for generalization.
        if len(self.obj_slice.joint_qpos_adrs) > 0:
            noise = self.np_random.uniform(-0.02, 0.02, size=len(self.obj_slice.joint_qpos_adrs))
            self.data.qpos[self.obj_slice.joint_qpos_adrs] += noise

        # Settle briefly on the floor before starting episode tracking.
        mujoco.mj_forward(self.model, self.data)
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self.prev_action = np.zeros(self.act_dim, dtype=np.float32)
        self.step_count = 0
        pos = self._root_pos()
        self.start_x = float(pos[0])
        self.prev_x = float(pos[0])

        return self._get_obs(), {"distance_x": 0.0}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        ctrl = map_normalized_action(self.obj_slice, action)
        self.data.ctrl[self.obj_slice.actuator_ids] = ctrl

        unstable = False
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            if not (
                np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))
            ):
                unstable = True
                break

        self.step_count += 1
        self.prev_action = action.copy()

        if unstable:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return obs, -5.0, True, False, {"distance_x": 0.0, "unstable": True}

        pos = self._root_pos()
        curr_x = float(pos[0])
        curr_y = float(pos[1])
        curr_z = float(pos[2])

        forward_vel = (curr_x - self.prev_x) / self.dt
        self.prev_x = curr_x

        ctrl_cost = self.spec_obj.ctrl_cost_weight * float(np.sum(np.square(action)))
        lateral_cost = self.spec_obj.lateral_cost_weight * abs(curr_y)
        reward = float(forward_vel - ctrl_cost - lateral_cost)

        terminated = bool(curr_z > 12.0 or abs(curr_x) > 100.0)
        truncated = bool(self.step_count >= self.max_steps)

        obs = self._get_obs()
        info = {
            "distance_x": curr_x - self.start_x,
            "forward_vel": forward_vel,
            "y_offset": curr_y,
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
