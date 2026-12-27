"""Gymnasium environment for training non-walking objects to move in MuJoCo."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np

from itwalks.registry import (
    DomainRandomizationConfig,
    ObjectSpec,
    ObsMode,
    get_object_spec,
    validate_action_name,
    validate_obs_mode,
    validate_phase_clock_hz,
)
from itwalks.rewards import RewardContext, evaluate_reward, load_reward_and_reset_fns
from itwalks.scene_builder import (
    build_single_object_model,
    compute_object_observation,
    describe_observation_layout,
    extract_actuator_labels,
    extract_ctrlrange,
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
        domain_randomization: bool | DomainRandomizationConfig | None = None,
        pov_body: str | None = None,
        pov_axis: str = "+x",
        pov_fov: float = 70.0,
        action: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(object_spec, str):
            self.spec_obj: ObjectSpec = get_object_spec(object_spec, action=action)
        else:
            if action is not None and validate_action_name(action) != object_spec.action:
                raise ValueError(
                    f"Conflicting action={action!r} passed with ObjectSpec(name={object_spec.name!r}, "
                    f"action={object_spec.action!r})."
                )
            self.spec_obj = object_spec
        self.obs_mode: ObsMode = validate_obs_mode(
            obs_mode if obs_mode is not None else self.spec_obj.obs_mode
        )
        self.phase_clock_hz: tuple[float, float] = validate_phase_clock_hz(
            phase_clock_hz if phase_clock_hz is not None else self.spec_obj.phase_clock_hz
        )
        self.render_mode = render_mode
        self.render_width = render_width
        self.render_height = render_height

        self.model, self.obj_slice = build_single_object_model(
            self.spec_obj,
            pov_body=pov_body,
            pov_axis=pov_axis,
            pov_fov=pov_fov,
        )
        self.data = mujoco.MjData(self.model)

        # Snapshot nominal MuJoCo physics parameters so domain randomization can be
        # sampled per episode and cleanly restored whenever disabled.
        self._nominal_geom_friction = self.model.geom_friction.copy()
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_body_inertia = self.model.body_inertia.copy()
        self._mass_body_ids = np.where(self._nominal_body_mass > 0.0)[0].astype(np.int32)
        self._dr_dirty = False
        self._dr_config: DomainRandomizationConfig | None = None
        self._episode_dr_config: DomainRandomizationConfig | None = None
        self._active_friction_scale: float = 1.0
        self._active_mass_scales = np.ones(len(self._mass_body_ids), dtype=np.float64)
        self._active_action_delay: int = 0
        self._action_delay_queue: deque[np.ndarray] = deque()
        self._push_count: int = 0

        self.frame_skip = self.spec_obj.frame_skip
        self.dt = float(self.model.opt.timestep) * self.frame_skip
        self.max_steps = self.spec_obj.episode_steps

        self.act_dim = len(self.obj_slice.actuator_ids)
        self.prev_action = np.zeros(self.act_dim, dtype=np.float32)
        self.step_count = 0
        self._train_progress: float = 1.0
        self.prev_pos = np.zeros(3, dtype=np.float64)
        self.start_x = 0.0
        self._reward_fn, self._reset_fn = load_reward_and_reset_fns(self.spec_obj)

        # Precompute observation slice indices for IMU channels (projected gravity + gyro).
        obs_layout = describe_observation_layout(
            self.obs_mode, len(self.obj_slice.joint_qpos_adrs), self.act_dim
        )
        self._imu_obs_slices: tuple[tuple[int, int], ...] = tuple(
            (int(entry["start"]), int(entry["end"]))
            for entry in obs_layout
            if entry["name"] in ("gravity_local", "ang_vel_local")
        )
        self.set_domain_randomization(domain_randomization)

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
        sample_obs = self._get_obs(apply_noise=False)

        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(self.act_dim,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=sample_obs.shape, dtype=np.float32
        )

        self._renderer: mujoco.Renderer | None = None
        self._pov_renderer: mujoco.Renderer | None = None
        self._pov_render_size: tuple[int, int] | None = None
        self._pov_own_geom_ids: np.ndarray = (
            np.where(self.model.geom_bodyid == self.obj_slice.pov_body_id)[0].astype(np.int32)
            if self.obj_slice.pov_body_id is not None and self.obj_slice.pov_body_id >= 0
            else np.empty(0, dtype=np.int32)
        )
        self._camera = mujoco.MjvCamera()
        self._init_camera()

    def _resolve_dr_config(
        self, domain_randomization: bool | DomainRandomizationConfig | None
    ) -> DomainRandomizationConfig | None:
        if domain_randomization is False:
            return None
        if domain_randomization is None:
            cfg = self.spec_obj.domain_randomization
            return cfg if (cfg is not None and cfg.is_active) else None
        if domain_randomization is True:
            cfg = self.spec_obj.domain_randomization
            if cfg is None:
                return None
            enabled_cfg = cfg if cfg.enabled else replace(cfg, enabled=True)
            return enabled_cfg if enabled_cfg.is_active else None
        if isinstance(domain_randomization, DomainRandomizationConfig):
            return domain_randomization if domain_randomization.is_active else None
        raise TypeError(
            "domain_randomization must be bool, DomainRandomizationConfig, or None; "
            f"got {type(domain_randomization).__name__}"
        )

    @property
    def domain_randomization_enabled(self) -> bool:
        """Whether domain randomization is configured and enabled on this environment."""
        return self._dr_config is not None

    @property
    def domain_randomization_state(self) -> dict[str, Any]:
        """Snapshot of the currently active episode's domain randomization parameters."""
        return {
            "active": self._episode_dr_config is not None,
            "friction_scale": float(self._active_friction_scale),
            "mass_scales": self._active_mass_scales.copy(),
            "action_delay_steps": int(self._active_action_delay),
            "push_count": int(self._push_count),
        }

    def _restore_nominal_physics(self) -> None:
        """Restore MuJoCo friction, body masses, and inertias to exact nominal values."""
        if self._dr_dirty:
            self.model.geom_friction[:] = self._nominal_geom_friction
            self.model.body_mass[:] = self._nominal_body_mass
            self.model.body_inertia[:] = self._nominal_body_inertia
            mujoco.mj_setConst(self.model, self.data)
            self._dr_dirty = False
        self._active_friction_scale = 1.0
        self._active_mass_scales = np.ones(len(self._mass_body_ids), dtype=np.float64)
        self._active_action_delay = 0
        self._action_delay_queue.clear()
        self._push_count = 0

    def set_train_progress(self, progress: float) -> None:
        """Set normalized training curriculum progress in ``[0.0, 1.0]`` (default ``1.0``)."""
        self._train_progress = float(np.clip(progress, 0.0, 1.0))

    def set_domain_randomization(
        self, domain_randomization: bool | DomainRandomizationConfig | None
    ) -> None:
        """Enable, disable, or replace domain randomization on this environment."""
        self._dr_config = self._resolve_dr_config(domain_randomization)
        if self._dr_config is None:
            self._episode_dr_config = None
            self._restore_nominal_physics()

    def _apply_episode_domain_randomization(
        self, dr: DomainRandomizationConfig | None
    ) -> None:
        """Restore nominal physics and apply freshly sampled per-episode randomization."""
        self._restore_nominal_physics()
        self._episode_dr_config = dr
        if dr is None:
            return

        mass_changed = False
        if dr.friction_scale is not None:
            lo, hi = dr.friction_scale
            friction_scale = float(lo) if lo == hi else float(self.np_random.uniform(lo, hi))
            self.model.geom_friction[:] = self._nominal_geom_friction * friction_scale
            self._active_friction_scale = friction_scale
            self._dr_dirty = True

        if dr.mass_scale is not None and len(self._mass_body_ids) > 0:
            lo, hi = dr.mass_scale
            if lo == hi:
                scales = np.full(len(self._mass_body_ids), float(lo), dtype=np.float64)
            else:
                scales = self.np_random.uniform(lo, hi, size=len(self._mass_body_ids))
            self.model.body_mass[self._mass_body_ids] = (
                self._nominal_body_mass[self._mass_body_ids] * scales
            )
            self.model.body_inertia[self._mass_body_ids] = (
                self._nominal_body_inertia[self._mass_body_ids] * scales[:, None]
            )
            self._active_mass_scales = scales.astype(np.float64)
            self._dr_dirty = True
            mass_changed = True

        if mass_changed:
            mujoco.mj_setConst(self.model, self.data)

        if dr.action_delay_steps > 0:
            if dr.action_delay_min_steps == dr.action_delay_steps:
                delay = int(dr.action_delay_steps)
            else:
                delay = int(
                    self.np_random.integers(dr.action_delay_min_steps, dr.action_delay_steps + 1)
                )
            self._active_action_delay = delay
            self._action_delay_queue = deque(
                np.zeros(self.act_dim, dtype=np.float32) for _ in range(delay)
            )

    def _init_camera(self) -> None:
        mujoco.mjv_defaultCamera(self._camera)
        self._camera.distance = self.spec_obj.camera_distance
        self._camera.azimuth = 115.0
        self._camera.elevation = self.spec_obj.camera_elevation
        self._camera.lookat[:] = [0.0, 0.0, 0.25]

    def _get_obs(self, *, apply_noise: bool = True) -> np.ndarray:
        obs = compute_object_observation(
            self.model,
            self.data,
            self.obj_slice,
            self.prev_action,
            obs_mode=self.obs_mode,
            phase_clock_hz=self.phase_clock_hz,
        )
        dr = self._episode_dr_config
        if apply_noise and dr is not None and dr.imu_noise_std > 0.0 and self._imu_obs_slices:
            obs = obs.copy()
            for start, end in self._imu_obs_slices:
                noise = self.np_random.normal(0.0, dr.imu_noise_std, size=end - start)
                obs[start:end] = (obs[start:end].astype(np.float64) + noise).astype(np.float32)
        return obs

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

        if options is not None and "domain_randomization" in options:
            episode_dr = self._resolve_dr_config(options["domain_randomization"])
        else:
            episode_dr = self._dr_config
        self._apply_episode_domain_randomization(episode_dr)

        mujoco.mj_resetData(self.model, self.data)

        if self._reset_fn is not None:
            self._reset_fn(self.model, self.data, self.obj_slice, self.np_random)
        else:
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
            root_quat_slice = slice(
                self.obj_slice.root_qpos_adr + 3, self.obj_slice.root_qpos_adr + 7
            )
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

        if self._active_action_delay > 0:
            self._action_delay_queue.append(action.copy())
            applied_action = self._action_delay_queue.popleft()
        else:
            applied_action = action

        ctrl = map_normalized_action(self.obj_slice, applied_action)
        self.data.ctrl[self.obj_slice.actuator_ids] = ctrl

        dr = self._episode_dr_config
        if (
            dr is not None
            and dr.push_interval_steps > 0
            and dr.push_vel_std > 0.0
            and (self.step_count + 1) % dr.push_interval_steps == 0
        ):
            push_vel = self.np_random.normal(0.0, dr.push_vel_std, size=2)
            qvel_adr = self.obj_slice.root_qvel_adr
            self.data.qvel[qvel_adr : qvel_adr + 2] += push_vel
            self._push_count += 1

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
            train_progress=self._train_progress,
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

    def update_camera(self) -> None:
        """Advance the smooth tracking camera lookat target for the current simulation step."""
        pos = self._root_pos()
        target = np.array([pos[0], pos[1], max(0.20, min(0.8, pos[2] + 0.12))])
        self._camera.lookat[:] = 0.85 * self._camera.lookat + 0.15 * target

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        self.update_camera()
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render()

    def render_pov(self, width: int, height: int) -> np.ndarray | None:
        """Render an RGB frame from the attached onboard PoV camera, if configured."""
        cam_name = self.obj_slice.pov_camera_name
        if cam_name is None:
            return None
        if width < 1 or height < 1:
            raise ValueError(f"PoV render dimensions must be positive; got {width}x{height}.")

        target_size = (int(height), int(width))
        if self._pov_renderer is None or self._pov_render_size != target_size:
            if self._pov_renderer is not None:
                self._pov_renderer.close()
            self._pov_renderer = mujoco.Renderer(self.model, height=target_size[0], width=target_size[1])
            self._pov_render_size = target_size

        saved_znear = float(self.model.vis.map.znear)
        own_gids = self._pov_own_geom_ids
        saved_matids = self.model.geom_matid[own_gids].copy() if own_gids.size > 0 else None
        saved_alphas = self.model.geom_rgba[own_gids, 3].copy() if own_gids.size > 0 else None
        try:
            # Clamp near clipping plane to ~2.5 cm so low onboard cameras do not clip the floor.
            extent = max(float(self.model.stat.extent), 1.0)
            self.model.vis.map.znear = min(saved_znear, 0.025 / extent)
            if own_gids.size > 0:
                self.model.geom_matid[own_gids] = -1
                self.model.geom_rgba[own_gids, 3] = 0.0
            self._pov_renderer.update_scene(self.data, camera=cam_name)
            return self._pov_renderer.render()
        finally:
            self.model.vis.map.znear = saved_znear
            if own_gids.size > 0 and saved_matids is not None and saved_alphas is not None:
                self.model.geom_matid[own_gids] = saved_matids
                self.model.geom_rgba[own_gids, 3] = saved_alphas

    def get_ctrlrange(self) -> list[list[float]]:
        """Return effective ``[[ctrl_low, ctrl_high], ...]`` ranges for this object's actuators."""
        return extract_ctrlrange(self.obj_slice)

    def get_actuator_labels(self) -> list[str]:
        """Return human-readable joint/actuator labels aligned with ``get_ctrlrange()``."""
        return extract_actuator_labels(self.model, self.obj_slice)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._pov_renderer is not None:
            self._pov_renderer.close()
            self._pov_renderer = None
            self._pov_render_size = None
