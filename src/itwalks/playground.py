"""Interactive local web-based MuJoCo playground with dynamic joint sliders.

Launches a FastAPI + uvicorn local web server serving a self-contained web UI and live
MJPEG stream of any registered ItWalks object. Running MuJoCo offscreen on a single
owner thread avoids macOS ``mjpython`` main-thread viewer constraints while remaining
cross-platform on macOS, Linux, and Windows, and lays a clean foundation for file
uploads and WebSocket hold-to-run policy streaming.
"""

from __future__ import annotations

import asyncio
import io
import math
import os
import socket
import tempfile
import threading
import time
import warnings
import webbrowser
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

import mujoco
import numpy as np
import uvicorn
from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel

from itwalks.env import ItWalksEnv
from itwalks.ppo import (
    ActorCritic,
    RunningMeanStd,
    default_checkpoint_path,
    load_policy,
    resolve_checkpoint_phase_clock_hz,
    select_policy_action,
    warn_on_ctrlrange_drift,
)
from itwalks.registry import (
    ObsMode,
    list_object_actions,
    validate_action_name,
    validate_obs_mode,
)
from itwalks.scene_builder import (
    compute_object_observation,
    describe_observation_layout,
    extract_actuator_labels,
    extract_ctrlrange,
    map_normalized_action,
    set_neutral_actuator_ctrl,
)
from itwalks.servo import (
    JointActuatorBinding,
    ServoSpec,
    is_actuator_saturated,
    resolve_joint_actuators,
    resolve_servo_spec,
)
from itwalks.st3215_bridge import (
    DEFAULT_BAUDRATE,
    DEFAULT_TRANSPORT,
    DriverFactory,
    ST3215Bridge,
    SyncSource,
    TransportMode,
    extract_urdf_joint_offsets_deg,
    get_env_serial_defaults,
    list_serial_ports,
)

DEFAULT_PLAYGROUND_HOST = "127.0.0.1"
DEFAULT_PLAYGROUND_PORT = 8765
DEFAULT_PLAYGROUND_WIDTH = 960
DEFAULT_PLAYGROUND_HEIGHT = 600
DEFAULT_PLAYGROUND_FPS = 30
DEFAULT_JPEG_QUALITY = 82
MAX_POLICY_UPLOAD_BYTES = 100 * 1024 * 1024
DEFAULT_IDLE_RETURN_DELAY_SEC = 0.20
DEFAULT_IDLE_RETURN_SPEED_RAD_S = 2.4
DEFAULT_IDLE_MIN_UPRIGHT = 0.70

CameraPreset = Literal["3/4", "front", "side", "back", "top"]
CAMERA_PRESETS: tuple[CameraPreset, ...] = ("3/4", "front", "side", "back", "top")

MIN_CAMERA_DISTANCE = 0.25
MAX_CAMERA_DISTANCE = 12.0
MIN_CAMERA_ELEVATION = -89.0
MAX_CAMERA_ELEVATION = 45.0


def clamp_ctrl(value: float, ctrl_low: float, ctrl_high: float) -> float:
    """Validate that ``value`` is finite and clamp it to ``[ctrl_low, ctrl_high]``."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"Joint target must be finite; got {value!r}.")
    lo = float(ctrl_low)
    hi = float(ctrl_high)
    if hi < lo:
        lo, hi = hi, lo
    return float(min(max(v, lo), hi))


def ctrl_to_normalized(value: float, ctrl_low: float, ctrl_high: float) -> float:
    """Map a physical control value in ``[ctrl_low, ctrl_high]`` into ``[-1.0, 1.0]``."""
    v = clamp_ctrl(value, ctrl_low, ctrl_high)
    span = float(ctrl_high) - float(ctrl_low)
    if span <= 1e-12:
        return 0.0
    return float(np.clip(2.0 * (v - float(ctrl_low)) / span - 1.0, -1.0, 1.0))


def normalized_to_ctrl(normalized: float, ctrl_low: float, ctrl_high: float) -> float:
    """Map a normalized value in ``[-1.0, 1.0]`` into ``[ctrl_low, ctrl_high]``."""
    n = float(normalized)
    if not math.isfinite(n):
        raise ValueError(f"Normalized joint target must be finite; got {normalized!r}.")
    n_clamped = float(np.clip(n, -1.0, 1.0))
    lo = float(ctrl_low)
    hi = float(ctrl_high)
    return float(0.5 * (n_clamped + 1.0) * (hi - lo) + lo)


@dataclass(frozen=True)
class JointSliderSpec:
    """Metadata and control bounds for a single actuated joint slider."""

    index: int
    actuator_id: int
    label: str
    joint_name: str
    actuator_name: str
    joint_type: str
    unit: str
    torque_unit: str
    ctrl_low: float
    ctrl_high: float
    neutral: float
    torque_limit: float | None
    is_position: bool
    binding: JointActuatorBinding | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "actuator_id": self.actuator_id,
            "label": self.label,
            "joint_name": self.joint_name,
            "actuator_name": self.actuator_name,
            "joint_type": self.joint_type,
            "unit": self.unit,
            "torque_unit": self.torque_unit,
            "ctrl_low": self.ctrl_low,
            "ctrl_high": self.ctrl_high,
            "neutral": self.neutral,
            "torque_limit": self.torque_limit,
            "is_position": self.is_position,
        }


@dataclass
class CameraState:
    """Mutable orbit/zoom camera state for the interactive playground viewport."""

    azimuth: float = 115.0
    elevation: float = -22.0
    distance: float = 1.65
    follow: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "azimuth": round(self.azimuth, 2),
            "elevation": round(self.elevation, 2),
            "distance": round(self.distance, 3),
            "follow": self.follow,
            "presets": list(CAMERA_PRESETS),
        }


def parse_policy_overrides(raw_policies: Sequence[str] | None) -> list[tuple[str, Path]]:
    """Parse repeatable ``NAME=PATH`` CLI ``--policy`` entries into ``[(name, Path), ...]``."""
    if not raw_policies:
        return []
    parsed: list[tuple[str, Path]] = []
    for raw in raw_policies:
        if "=" not in raw:
            raise ValueError(
                f"Invalid --policy value {raw!r}. "
                "Expected NAME=PATH (e.g. --policy hop=checkpoints/obj/hop/best.pt)."
            )
        raw_name, raw_path = raw.split("=", 1)
        name = raw_name.strip()
        path_str = raw_path.strip()
        if not name:
            raise ValueError(f"Invalid --policy value {raw!r}: policy name must be non-empty.")
        if not path_str:
            raise ValueError(f"Invalid --policy value {raw!r}: checkpoint path must be non-empty.")
        parsed.append((name, Path(path_str)))
    return parsed


def discover_object_checkpoints(
    object_name: str,
    checkpoint_dir: str | Path = "checkpoints",
) -> list[tuple[str, Path]]:
    """Discover default and named-action ``.pt`` checkpoints under ``checkpoint_dir/<object>/``.

    Returns an ordered list of ``(policy_name, checkpoint_path)`` pairs: ``"default"`` first
    when ``best.pt`` or ``latest.pt`` exists at the object root, followed by alphabetically
    sorted action names containing ``best.pt`` or ``latest.pt``.
    """
    base = Path(checkpoint_dir) / object_name
    discovered: list[tuple[str, Path]] = []
    if not base.is_dir():
        return discovered

    default_ckpt = default_checkpoint_path(object_name, checkpoint_dir)
    if default_ckpt.is_file():
        discovered.append(("default", default_ckpt))

    action_names: set[str] = set()
    try:
        action_names.update(list_object_actions(object_name))
    except (FileNotFoundError, KeyError, ValueError):
        pass

    for child in sorted(base.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith("."):
            continue
        try:
            validated = validate_action_name(child.name)
        except ValueError:
            continue
        action_names.add(validated)

    for action_name in sorted(action_names):
        action_ckpt = default_checkpoint_path(object_name, checkpoint_dir, action=action_name)
        if action_ckpt.is_file():
            discovered.append((action_name, action_ckpt))

    return discovered


@dataclass(frozen=True)
class LoadedPolicy:
    """Validated PPO checkpoint loaded into a ``PlaygroundSession``."""

    agent: ActorCritic
    obs_rms: RunningMeanStd
    obs_mode: ObsMode
    phase_clock_hz: tuple[float, float]
    obs_dim: int
    act_dim: int
    hidden_dim: int
    label: str
    path: str
    source: Literal["path", "upload"]
    name: str = "default"
    ckpt_object_name: str | None = None
    action: str | None = None
    mean_distance: float | None = None
    mean_return: float | None = None
    global_step: int | None = None
    warnings: tuple[str, ...] = ()


class PlaygroundSession:
    """Thread-safe interactive MuJoCo sandbox session for any registered ItWalks object."""

    def __init__(
        self,
        object_name: str,
        *,
        width: int = DEFAULT_PLAYGROUND_WIDTH,
        height: int = DEFAULT_PLAYGROUND_HEIGHT,
        fps: int = DEFAULT_PLAYGROUND_FPS,
        servo: str | ServoSpec | None = None,
        seed: int = 0,
        checkpoint_path: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        policies: Sequence[tuple[str, str | Path]] | Mapping[str, str | Path] | None = None,
        stochastic: bool = False,
        auto_idle: bool = True,
        idle_return_delay_sec: float = DEFAULT_IDLE_RETURN_DELAY_SEC,
        idle_return_speed: float = DEFAULT_IDLE_RETURN_SPEED_RAD_S,
        idle_min_upright: float = DEFAULT_IDLE_MIN_UPRIGHT,
        hardware_driver_factory: DriverFactory | None = None,
    ) -> None:
        if width < 64 or height < 64:
            raise ValueError(f"Viewport size must be at least 64x64; got {width}x{height}.")
        if fps < 1 or fps > 120:
            raise ValueError(f"fps must be between 1 and 120; got {fps}.")
        if not math.isfinite(idle_return_delay_sec) or idle_return_delay_sec < 0.0:
            raise ValueError(
                f"idle_return_delay_sec must be finite and >= 0; got {idle_return_delay_sec!r}."
            )
        if not math.isfinite(idle_return_speed) or idle_return_speed <= 0.0:
            raise ValueError(
                f"idle_return_speed must be positive finite; got {idle_return_speed!r}."
            )
        if not math.isfinite(idle_min_upright) or not (-1.0 <= idle_min_upright <= 1.0):
            raise ValueError(
                f"idle_min_upright must be finite in [-1, 1]; got {idle_min_upright!r}."
            )

        self.object_name = object_name
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.seed = int(seed)
        self.servo_spec: ServoSpec | None = resolve_servo_spec(servo=servo)

        self._lock = threading.RLock()
        self.env = ItWalksEnv(
            object_name,
            render_mode="rgb_array",
            render_width=self.width,
            render_height=self.height,
            domain_randomization=False,
        )
        self._default_distance = float(self.env.spec_obj.camera_distance)
        self._default_elevation = float(self.env.spec_obj.camera_elevation)
        self.camera_state = CameraState(
            azimuth=115.0,
            elevation=self._default_elevation,
            distance=self._default_distance,
            follow=True,
        )

        self.joint_specs: tuple[JointSliderSpec, ...] = self._build_joint_specs()
        urdf_offsets = (
            extract_urdf_joint_offsets_deg(self.env.spec_obj.model_path)
            if self.env.spec_obj.format == "urdf"
            else {}
        )
        default_offsets_deg = [
            float(urdf_offsets.get(spec.joint_name, 0.0)) for spec in self.joint_specs
        ]
        self.hardware = ST3215Bridge(
            [spec.label for spec in self.joint_specs],
            default_offsets_deg=default_offsets_deg,
            driver_factory=hardware_driver_factory,
        )
        self._targets = np.array([spec.neutral for spec in self.joint_specs], dtype=np.float64)
        self._idle_pose: np.ndarray = self._build_idle_pose()
        self._auto_idle: bool = bool(auto_idle)
        self._idle_return_delay_sec: float = float(idle_return_delay_sec)
        self._idle_return_speed: float = float(idle_return_speed)
        self._idle_min_upright: float = float(idle_min_upright)
        self._idle_pending: bool = False
        self._idle_returning: bool = False
        self._idle_bypass_upright: bool = False
        self._idle_wait_steps: int = 0
        self._paused: bool = False
        self._unstable: bool = False
        self._step_count: int = 0
        self._closed: bool = False

        self._policies: dict[str, LoadedPolicy] = {}
        self._selected_policy_name: str | None = None
        self._active_policy_name: str | None = None
        self._stochastic: bool = bool(stochastic)
        self._policy_prev_action = np.zeros(len(self.joint_specs), dtype=np.float32)
        self._policy_step_count: int = 0
        self._policy_lease_deadline: float | None = None

        self.reset(seed=self.seed)

        if checkpoint_path is not None:
            self.load_policy_checkpoint(checkpoint_path)
        elif checkpoint_dir is not None:
            for action_name, auto_ckpt in discover_object_checkpoints(
                self.env.spec_obj.name, checkpoint_dir
            ):
                try:
                    self.load_policy_checkpoint(
                        auto_ckpt,
                        name=action_name,
                        select=(self._selected_policy_name is None),
                    )
                except ValueError as exc:
                    warnings.warn(
                        f"[ItWalks] Skipping incompatible auto-discovered checkpoint "
                        f"'{auto_ckpt}' for action '{action_name}': {exc}",
                        UserWarning,
                        stacklevel=2,
                    )

        if policies is not None:
            policy_items = list(policies.items()) if isinstance(policies, Mapping) else list(policies)
            for policy_name, policy_path in policy_items:
                self.load_policy_checkpoint(
                    policy_path,
                    name=policy_name,
                    select=(self._selected_policy_name is None),
                )

    def _build_joint_specs(self) -> tuple[JointSliderSpec, ...]:
        model = self.env.model
        obj_slice = self.env.obj_slice
        labels = extract_actuator_labels(model, obj_slice)
        ctrlranges = extract_ctrlrange(obj_slice)
        bindings_by_aid = {
            b.actuator_id: b for b in resolve_joint_actuators(model, obj_slice)
        }
        servo_stall = (
            self.servo_spec.stall_torque
            if (self.servo_spec is not None and self.servo_spec.stall_torque is not None)
            else None
        )

        specs: list[JointSliderSpec] = []
        for idx, (aid_raw, label, bounds) in enumerate(
            zip(obj_slice.actuator_ids, labels, ctrlranges, strict=True)
        ):
            aid = int(aid_raw)
            lo, hi = float(bounds[0]), float(bounds[1])
            binding = bindings_by_aid.get(aid)
            is_pos = (
                int(model.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_JOINT)
                and int(model.actuator_biastype[aid]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                and float(model.actuator_biasprm[aid, 1]) != 0.0
            )
            neutral = clamp_ctrl(0.0, lo, hi)
            if binding is not None:
                jtype = binding.joint_type
                unit = "rad" if jtype == "hinge" else "m"
                torque_unit = "N·m" if jtype == "hinge" else "N"
                torque_limit = (
                    servo_stall if servo_stall is not None else binding.forcerange_torque_limit
                )
                joint_name = binding.joint
                actuator_name = binding.actuator
            else:
                jtype = "actuator"
                unit = ""
                torque_unit = "N·m"
                torque_limit = servo_stall
                joint_name = label
                actuator_name = label

            specs.append(
                JointSliderSpec(
                    index=idx,
                    actuator_id=aid,
                    label=label,
                    joint_name=joint_name,
                    actuator_name=actuator_name,
                    joint_type=jtype,
                    unit=unit,
                    torque_unit=torque_unit,
                    ctrl_low=lo,
                    ctrl_high=hi,
                    neutral=neutral,
                    torque_limit=torque_limit,
                    is_position=is_pos,
                    binding=binding,
                )
            )
        return tuple(specs)

    def _build_idle_pose(self) -> np.ndarray:
        """Resolve per-joint resting idle pose from ``ObjectSpec.idle_pose`` or neutral."""
        pose = np.array([spec.neutral for spec in self.joint_specs], dtype=np.float64)
        raw_idle = self.env.spec_obj.idle_pose
        if raw_idle is None or len(self.joint_specs) == 0:
            return pose
        if isinstance(raw_idle, Mapping):
            for spec in self.joint_specs:
                if spec.joint_name in raw_idle:
                    pose[spec.index] = clamp_ctrl(
                        raw_idle[spec.joint_name], spec.ctrl_low, spec.ctrl_high
                    )
                elif spec.label in raw_idle:
                    pose[spec.index] = clamp_ctrl(
                        raw_idle[spec.label], spec.ctrl_low, spec.ctrl_high
                    )
        else:
            for spec, raw_val in zip(self.joint_specs, raw_idle, strict=False):
                pose[spec.index] = clamp_ctrl(raw_val, spec.ctrl_low, spec.ctrl_high)
        return pose

    @property
    def auto_idle(self) -> bool:
        with self._lock:
            return self._auto_idle

    @property
    def idle_pose(self) -> np.ndarray:
        with self._lock:
            return self._idle_pose.copy()

    @property
    def idle_returning(self) -> bool:
        with self._lock:
            return self._idle_returning

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def targets(self) -> np.ndarray:
        with self._lock:
            return self._targets.copy()

    @property
    def policy(self) -> LoadedPolicy | None:
        with self._lock:
            key = self._active_policy_name or self._selected_policy_name
            return self._policies.get(key) if key is not None else None

    @property
    def policies(self) -> dict[str, LoadedPolicy]:
        with self._lock:
            return dict(self._policies)

    @property
    def active_policy_name(self) -> str | None:
        with self._lock:
            return self._active_policy_name

    @property
    def policy_active(self) -> bool:
        with self._lock:
            return self._active_policy_name is not None

    @property
    def stochastic(self) -> bool:
        with self._lock:
            return self._stochastic

    def _sync_prev_action_from_targets_locked(self) -> np.ndarray:
        return np.array(
            [
                ctrl_to_normalized(float(self._targets[spec.index]), spec.ctrl_low, spec.ctrl_high)
                for spec in self.joint_specs
            ],
            dtype=np.float32,
        )

    def _sync_targets_to_current_joints_locked(self) -> None:
        """Hold current physical joint angles for position actuators (neutral otherwise)."""
        data = self.env.data
        for spec in self.joint_specs:
            if spec.is_position and spec.binding is not None:
                raw_q = float(data.qpos[spec.binding.qpos_adr])
                if math.isfinite(raw_q):
                    self._targets[spec.index] = clamp_ctrl(raw_q, spec.ctrl_low, spec.ctrl_high)
                else:
                    self._targets[spec.index] = spec.neutral
            else:
                self._targets[spec.index] = spec.neutral
        if len(self.env.obj_slice.actuator_ids) > 0:
            data.ctrl[self.env.obj_slice.actuator_ids] = self._targets
            if not self._unstable:
                mujoco.mj_forward(self.env.model, data)

    def _cancel_idle_return_locked(self) -> None:
        self._idle_pending = False
        self._idle_returning = False
        self._idle_bypass_upright = False
        self._idle_wait_steps = 0

    def _current_upright_locked(self) -> float:
        quat = self.env.data.qpos[
            self.env.obj_slice.root_qpos_adr + 3 : self.env.obj_slice.root_qpos_adr + 7
        ]
        mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, quat)
        return float(mat.reshape(3, 3)[2, 2])

    def _step_idle_return_locked(self) -> None:
        """Smoothly slew joint targets toward ``_idle_pose`` when upright and no policy is held."""
        if len(self.joint_specs) == 0:
            self._cancel_idle_return_locked()
            return

        dt = float(self.env.dt)
        delay_steps = max(0, round(self._idle_return_delay_sec / max(dt, 1e-6)))
        if not self._idle_returning:
            self._idle_wait_steps += 1
            if self._idle_wait_steps <= delay_steps:
                return
            if (
                not self._idle_bypass_upright
                and self._current_upright_locked() < self._idle_min_upright
            ):
                # Object is currently tipped/fallen: stay calm instead of thrashing on the floor.
                self._cancel_idle_return_locked()
                return
            self._idle_returning = True

        if (
            not self._idle_bypass_upright
            and self._current_upright_locked() < self._idle_min_upright
        ):
            self._cancel_idle_return_locked()
            self._sync_targets_to_current_joints_locked()
            return

        done = True
        for spec in self.joint_specs:
            idx = spec.index
            target_idle = float(self._idle_pose[idx])
            cur = float(self._targets[idx])
            diff = target_idle - cur
            if spec.joint_type == "hinge":
                max_step = self._idle_return_speed * dt
            else:
                span = max(1e-6, spec.ctrl_high - spec.ctrl_low)
                max_step = min(self._idle_return_speed * dt, 0.8 * span * dt)
            if abs(diff) <= max_step:
                self._targets[idx] = target_idle
            else:
                self._targets[idx] = clamp_ctrl(
                    cur + math.copysign(max_step, diff), spec.ctrl_low, spec.ctrl_high
                )
                done = False

        if self.hardware.sync_source == "target":
            self.hardware.enqueue_all(self._targets)

        if done:
            self._cancel_idle_return_locked()

    def _release_policy_locked(self) -> None:
        if self._active_policy_name is not None:
            self._active_policy_name = None
            self._policy_lease_deadline = None
            self._sync_targets_to_current_joints_locked()
            if (
                self._auto_idle
                and len(self.joint_specs) > 0
                and not np.allclose(self._targets, self._idle_pose, atol=1e-4)
            ):
                self._idle_pending = True
                self._idle_returning = False
                self._idle_bypass_upright = False
                self._idle_wait_steps = 0
            else:
                self._cancel_idle_return_locked()

    def _infer_policy_name(
        self,
        path: Path,
        *,
        explicit_name: str | None,
        label: str | None,
        source: Literal["path", "upload"],
        ckpt_action: str | None,
    ) -> str:
        if explicit_name is not None:
            cleaned = explicit_name.strip()
            if not cleaned:
                raise ValueError("Policy name must be non-empty.")
            return cleaned
        if ckpt_action:
            return ckpt_action
        if source == "upload":
            stem = Path(label or path.name).stem.strip()
            return stem or "uploaded"
        if path.stem in ("best", "latest"):
            parent_name = path.parent.name.strip()
            if not parent_name or parent_name == self.env.spec_obj.name:
                return "default"
            return parent_name
        return path.stem.strip() or "default"

    def load_policy_checkpoint(
        self,
        checkpoint_path: str | Path,
        *,
        name: str | None = None,
        label: str | None = None,
        source: Literal["path", "upload"] = "path",
        select: bool = True,
    ) -> dict[str, Any]:
        """Load and validate a `.pt` PPO checkpoint into the session's policy registry."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Policy checkpoint not found: {path}")

        try:
            agent, obs_rms, ckpt_meta = load_policy(path, device="cpu")
        except Exception as exc:
            raise ValueError(f"Failed to load policy checkpoint '{label or path}': {exc}") from exc

        obs_mode = validate_obs_mode(str(ckpt_meta.get("obs_mode", "full")))
        phase_clock_hz = resolve_checkpoint_phase_clock_hz(ckpt_meta)
        ckpt_act_dim = int(agent.actor_logstd.shape[1])
        expected_act_dim = len(self.joint_specs)
        if ckpt_act_dim != expected_act_dim:
            raise ValueError(
                f"Checkpoint act_dim ({ckpt_act_dim}) does not match object "
                f"'{self.env.spec_obj.name}' act_dim ({expected_act_dim})."
            )

        obs_layout = describe_observation_layout(
            obs_mode, len(self.env.obj_slice.joint_qpos_adrs), expected_act_dim
        )
        env_obs_dim = sum(int(entry["size"]) for entry in obs_layout)
        ckpt_obs_dim = int(obs_rms.mean.shape[0])
        if ckpt_obs_dim != env_obs_dim and ckpt_obs_dim + 4 != env_obs_dim:
            raise ValueError(
                f"Checkpoint obs_dim ({ckpt_obs_dim}) for obs_mode='{obs_mode}' does not match "
                f"object '{self.env.spec_obj.name}' obs_dim ({env_obs_dim})."
            )

        display_path = label if (source == "upload" and label is not None) else str(path)
        display_label = label if label is not None else path.name
        ckpt_action = str(ckpt_meta["action"]) if ckpt_meta.get("action") is not None else None
        policy_name = self._infer_policy_name(
            path,
            explicit_name=name,
            label=label,
            source=source,
            ckpt_action=ckpt_action,
        )

        warning_messages: list[str] = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            warn_on_ctrlrange_drift(
                ckpt_meta,
                extract_ctrlrange(self.env.obj_slice),
                object_name=self.env.spec_obj.name,
                checkpoint_path=display_path,
                actuator_labels=extract_actuator_labels(self.env.model, self.env.obj_slice),
                stacklevel=2,
            )
        for item in caught:
            msg = str(item.message)
            warning_messages.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        if "imu_body" in ckpt_meta:
            ckpt_imu_body = ckpt_meta.get("imu_body")
            if ckpt_imu_body != self.env.spec_obj.imu_body:
                imu_msg = (
                    f"[ItWalks] Checkpoint '{display_path}' was trained with "
                    f"imu_body={ckpt_imu_body!r}, but '{self.env.spec_obj.name}' uses "
                    f"imu_body={self.env.spec_obj.imu_body!r}."
                )
                warning_messages.append(imu_msg)
                warnings.warn(imu_msg, UserWarning, stacklevel=2)

        raw_mean_dist = ckpt_meta.get("mean_distance")
        raw_mean_ret = ckpt_meta.get("mean_return")
        raw_global_step = ckpt_meta.get("global_step")

        loaded = LoadedPolicy(
            agent=agent,
            obs_rms=obs_rms,
            obs_mode=obs_mode,
            phase_clock_hz=phase_clock_hz,
            obs_dim=ckpt_obs_dim,
            act_dim=ckpt_act_dim,
            hidden_dim=int(ckpt_meta.get("hidden_dim", 128)),
            label=display_label,
            path=display_path,
            source=source,
            name=policy_name,
            ckpt_object_name=(
                str(ckpt_meta["object_name"]) if ckpt_meta.get("object_name") is not None else None
            ),
            action=ckpt_action,
            mean_distance=(
                float(raw_mean_dist)
                if raw_mean_dist is not None and math.isfinite(float(raw_mean_dist))
                else None
            ),
            mean_return=(
                float(raw_mean_ret)
                if raw_mean_ret is not None and math.isfinite(float(raw_mean_ret))
                else None
            ),
            global_step=int(raw_global_step) if raw_global_step is not None else None,
            warnings=tuple(warning_messages),
        )

        with self._lock:
            if self._active_policy_name == policy_name:
                self._release_policy_locked()
            self._policies[policy_name] = loaded
            if select or self._selected_policy_name is None:
                self._selected_policy_name = policy_name
            if self._active_policy_name is None:
                self._policy_step_count = 0
                self._policy_prev_action = self._sync_prev_action_from_targets_locked()
            return self.get_state()

    def load_policy_bytes(
        self,
        payload: bytes,
        *,
        filename: str = "uploaded.pt",
        name: str | None = None,
    ) -> dict[str, Any]:
        """Load a `.pt` checkpoint from raw bytes (e.g. browser file upload)."""
        if not payload:
            raise ValueError("Uploaded policy file is empty.")
        if len(payload) > MAX_POLICY_UPLOAD_BYTES:
            raise ValueError(
                f"Uploaded policy exceeds maximum size of {MAX_POLICY_UPLOAD_BYTES // (1024 * 1024)} MB."
            )
        clean_name = Path(filename or "uploaded.pt").name or "uploaded.pt"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                tmp.write(payload)
                tmp_path = tmp.name
            return self.load_policy_checkpoint(
                tmp_path,
                name=name,
                label=clean_name,
                source="upload",
                select=True,
            )
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def unload_policy(self, name: str | None = None) -> dict[str, Any]:
        """Unload a single named policy (or all loaded policies when ``name`` is ``None``)."""
        with self._lock:
            if name is None:
                self._release_policy_locked()
                self._policies.clear()
                self._selected_policy_name = None
                self._policy_step_count = 0
                self._policy_prev_action = np.zeros(len(self.joint_specs), dtype=np.float32)
            else:
                if name not in self._policies:
                    raise ValueError(f"Unknown policy {name!r}.")
                if self._active_policy_name == name:
                    self._release_policy_locked()
                del self._policies[name]
                if self._selected_policy_name == name:
                    self._selected_policy_name = next(iter(self._policies), None)
                if not self._policies:
                    self._policy_step_count = 0
                    self._policy_prev_action = np.zeros(len(self.joint_specs), dtype=np.float32)
            return self.get_state()

    def set_stochastic(self, stochastic: bool) -> dict[str, Any]:
        """Switch between deterministic mean actions and stochastic sampling."""
        with self._lock:
            self._stochastic = bool(stochastic)
            return self.get_state()

    def set_auto_idle(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable smooth automatic return to idle pose after releasing a policy."""
        with self._lock:
            self._auto_idle = bool(enabled)
            if not self._auto_idle and not self._idle_bypass_upright:
                self._cancel_idle_return_locked()
            return self.get_state()

    def go_to_idle(self, *, immediate: bool = False) -> dict[str, Any]:
        """Smoothly glide (or immediately snap when ``immediate=True`` or paused) to idle pose."""
        with self._lock:
            was_policy_active = self._active_policy_name is not None
            self._active_policy_name = None
            self._policy_lease_deadline = None
            if len(self.joint_specs) == 0:
                self._cancel_idle_return_locked()
                return self.get_state()

            if immediate or self._paused:
                self._cancel_idle_return_locked()
                self._targets[:] = self._idle_pose
                self.env.data.ctrl[self.env.obj_slice.actuator_ids] = self._targets
                if not self._unstable:
                    mujoco.mj_forward(self.env.model, self.env.data)
                if self.hardware.sync_source == "target":
                    self.hardware.enqueue_all(self._targets)
            else:
                if was_policy_active:
                    self._sync_targets_to_current_joints_locked()
                if np.allclose(self._targets, self._idle_pose, atol=1e-4):
                    self._cancel_idle_return_locked()
                else:
                    self._idle_pending = True
                    self._idle_returning = True
                    self._idle_bypass_upright = True
                    self._idle_wait_steps = 0
            return self.get_state()

    def set_policy_active(
        self,
        active: bool,
        *,
        name: str | None = None,
        resume_if_paused: bool = False,
        lease_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Press (``active=True``) or release (``active=False``) hold-to-run policy execution.

        On press or when switching directly from one policy to another mid-simulation:
        ``prev_action`` is synced from the current actuator targets and the active policy's local
        phase clock starts cleanly at ``0.0`` seconds without resetting the MuJoCo world.
        On release (matching the currently active policy or ``name=None``), inference stops
        immediately and position actuator slider targets sync to the object's current joint angles
        so servos hold smoothly without jumping.
        """
        with self._lock:
            if active:
                if not self._policies:
                    raise ValueError("No policy checkpoint is loaded.")
                if self._unstable:
                    raise ValueError(
                        "Simulation is unstable; reset the object before running a policy."
                    )
                if name is not None:
                    if name not in self._policies:
                        avail = ", ".join(self._policies.keys())
                        raise ValueError(f"Unknown policy {name!r}. Available policies: {avail}.")
                    target_name = name
                else:
                    target_name = (
                        self._active_policy_name
                        or self._selected_policy_name
                        or next(iter(self._policies))
                    )

                if lease_seconds is not None:
                    ls = float(lease_seconds)
                    if not math.isfinite(ls) or ls <= 0.0:
                        raise ValueError(
                            f"lease_seconds must be positive finite; got {lease_seconds!r}."
                        )
                    deadline: float | None = time.monotonic() + ls
                else:
                    deadline = None

                if resume_if_paused and self._paused:
                    self._paused = False

                self._cancel_idle_return_locked()
                if self._active_policy_name != target_name:
                    self._policy_prev_action = self._sync_prev_action_from_targets_locked()
                    self._policy_step_count = 0
                    self._active_policy_name = target_name
                    self._selected_policy_name = target_name
                self._policy_lease_deadline = deadline
            else:
                if name is None or self._active_policy_name == name:
                    self._release_policy_locked()
            return self.get_state()

    def _sync_camera_to_env(self, *, snap_lookat: bool = False) -> None:
        cam = self.env._camera
        cam.azimuth = float(self.camera_state.azimuth)
        cam.elevation = float(self.camera_state.elevation)
        cam.distance = float(self.camera_state.distance)
        if snap_lookat:
            pos = self.env._root_pos()
            cam.lookat[:] = [pos[0], pos[1], max(0.18, min(0.8, pos[2] + 0.12))]
        elif self.camera_state.follow:
            self.env.update_camera()

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        """Respawn the object on the floor with neutral joint targets."""
        with self._lock:
            use_seed = self.seed if seed is None else int(seed)
            self.seed = use_seed
            self.env.reset(seed=use_seed)
            set_neutral_actuator_ctrl(self.env.model, self.env.data, self.env.obj_slice)
            # Sync sliders to the settled neutral controls clamped to each actuator's ctrlrange.
            for spec in self.joint_specs:
                raw_ctrl = float(self.env.data.ctrl[spec.actuator_id])
                self._targets[spec.index] = clamp_ctrl(raw_ctrl, spec.ctrl_low, spec.ctrl_high)
            self.env.data.ctrl[self.env.obj_slice.actuator_ids] = self._targets
            mujoco.mj_forward(self.env.model, self.env.data)
            self._step_count = 0
            self._unstable = False
            self._active_policy_name = None
            self._policy_lease_deadline = None
            self._cancel_idle_return_locked()
            self._policy_step_count = 0
            self._policy_prev_action = self._sync_prev_action_from_targets_locked()
            self._sync_camera_to_env(snap_lookat=True)
            if self.hardware.sync_source == "sim_pos":
                self.hardware.enqueue_all(self._current_joint_positions_locked())
            else:
                self.hardware.enqueue_all(self._targets)
            return self.get_state()

    def _current_joint_positions_locked(self) -> list[float]:
        data = self.env.data
        positions: list[float] = []
        for spec in self.joint_specs:
            if spec.binding is not None:
                q_val = float(data.qpos[spec.binding.qpos_adr])
                positions.append(q_val if math.isfinite(q_val) else float(self._targets[spec.index]))
            else:
                positions.append(float(self._targets[spec.index]))
        return positions

    def zero_joints(self) -> dict[str, Any]:
        """Reset all joint slider targets to their clamped neutral (0.0) values."""
        with self._lock:
            self._active_policy_name = None
            self._policy_lease_deadline = None
            self._cancel_idle_return_locked()
            for spec in self.joint_specs:
                self._targets[spec.index] = spec.neutral
            if len(self.env.obj_slice.actuator_ids) > 0:
                self.env.data.ctrl[self.env.obj_slice.actuator_ids] = self._targets
                mujoco.mj_forward(self.env.model, self.env.data)
            if self.hardware.sync_source == "target":
                self.hardware.enqueue_all(self._targets)
            return self.get_state()

    def set_target(self, index: int, value: float) -> dict[str, Any]:
        """Update a single joint's control target, clamping to ``[ctrl_low, ctrl_high]``."""
        with self._lock:
            if index < 0 or index >= len(self.joint_specs):
                raise IndexError(
                    f"Joint index {index} out of range (0..{len(self.joint_specs) - 1})."
                )
            self._active_policy_name = None
            self._policy_lease_deadline = None
            self._cancel_idle_return_locked()
            spec = self.joint_specs[index]
            clamped = clamp_ctrl(value, spec.ctrl_low, spec.ctrl_high)
            self._targets[index] = clamped
            self.env.data.ctrl[spec.actuator_id] = clamped
            if self.hardware.sync_source == "target":
                self.hardware.enqueue_joint(index, clamped)
            return self.get_state()

    def set_targets(self, targets: list[float] | np.ndarray) -> dict[str, Any]:
        """Replace all joint control targets in one atomic update."""
        with self._lock:
            if len(targets) != len(self.joint_specs):
                raise ValueError(
                    f"Expected {len(self.joint_specs)} joint targets, got {len(targets)}."
                )
            self._active_policy_name = None
            self._policy_lease_deadline = None
            self._cancel_idle_return_locked()
            clamped = np.array(
                [
                    clamp_ctrl(val, spec.ctrl_low, spec.ctrl_high)
                    for val, spec in zip(targets, self.joint_specs, strict=True)
                ],
                dtype=np.float64,
            )
            self._targets[:] = clamped
            if len(self.env.obj_slice.actuator_ids) > 0:
                self.env.data.ctrl[self.env.obj_slice.actuator_ids] = self._targets
            if self.hardware.sync_source == "target":
                self.hardware.enqueue_all(self._targets)
            return self.get_state()

    def set_normalized_targets(self, normalized: list[float] | np.ndarray) -> dict[str, Any]:
        """Update all joint targets from normalized ``[-1.0, 1.0]`` slider coordinates."""
        with self._lock:
            if len(normalized) != len(self.joint_specs):
                raise ValueError(
                    f"Expected {len(self.joint_specs)} normalized targets, got {len(normalized)}."
                )
            ctrl_vals = [
                normalized_to_ctrl(val, spec.ctrl_low, spec.ctrl_high)
                for val, spec in zip(normalized, self.joint_specs, strict=True)
            ]
            return self.set_targets(ctrl_vals)

    def set_paused(self, paused: bool) -> dict[str, Any]:
        """Pause or resume live MuJoCo physics stepping."""
        with self._lock:
            self._paused = bool(paused)
            return self.get_state()

    def toggle_pause(self) -> dict[str, Any]:
        """Toggle paused state."""
        with self._lock:
            self._paused = not self._paused
            return self.get_state()

    def update_camera(
        self,
        *,
        preset: str | None = None,
        azimuth: float | None = None,
        elevation: float | None = None,
        distance: float | None = None,
        delta_azimuth: float | None = None,
        delta_elevation: float | None = None,
        zoom_factor: float | None = None,
        follow: bool | None = None,
    ) -> dict[str, Any]:
        """Update orbit, zoom, follow mode, or jump to a named camera preset."""
        with self._lock:
            if preset is not None:
                p = preset.strip().lower()
                if p == "3/4":
                    self.camera_state.azimuth = 115.0
                    self.camera_state.elevation = self._default_elevation
                    self.camera_state.distance = self._default_distance
                elif p == "front":
                    self.camera_state.azimuth = 0.0
                    self.camera_state.elevation = -14.0
                    self.camera_state.distance = self._default_distance
                elif p == "side":
                    self.camera_state.azimuth = 90.0
                    self.camera_state.elevation = -14.0
                    self.camera_state.distance = self._default_distance
                elif p == "back":
                    self.camera_state.azimuth = 180.0
                    self.camera_state.elevation = -14.0
                    self.camera_state.distance = self._default_distance
                elif p == "top":
                    self.camera_state.azimuth = 90.0
                    self.camera_state.elevation = -85.0
                    self.camera_state.distance = min(
                        MAX_CAMERA_DISTANCE, self._default_distance * 1.15
                    )
                else:
                    raise ValueError(
                        f"Unknown camera preset {preset!r}. Choose from: {', '.join(CAMERA_PRESETS)}"
                    )

            if azimuth is not None:
                if not math.isfinite(float(azimuth)):
                    raise ValueError(f"azimuth must be finite; got {azimuth!r}.")
                self.camera_state.azimuth = float(azimuth) % 360.0
            if delta_azimuth is not None:
                if not math.isfinite(float(delta_azimuth)):
                    raise ValueError(f"delta_azimuth must be finite; got {delta_azimuth!r}.")
                self.camera_state.azimuth = (self.camera_state.azimuth + float(delta_azimuth)) % 360.0

            if elevation is not None:
                if not math.isfinite(float(elevation)):
                    raise ValueError(f"elevation must be finite; got {elevation!r}.")
                self.camera_state.elevation = float(
                    np.clip(float(elevation), MIN_CAMERA_ELEVATION, MAX_CAMERA_ELEVATION)
                )
            if delta_elevation is not None:
                if not math.isfinite(float(delta_elevation)):
                    raise ValueError(f"delta_elevation must be finite; got {delta_elevation!r}.")
                self.camera_state.elevation = float(
                    np.clip(
                        self.camera_state.elevation + float(delta_elevation),
                        MIN_CAMERA_ELEVATION,
                        MAX_CAMERA_ELEVATION,
                    )
                )

            if distance is not None:
                d = float(distance)
                if not math.isfinite(d) or d <= 0.0:
                    raise ValueError(f"distance must be positive finite; got {distance!r}.")
                self.camera_state.distance = float(
                    np.clip(d, MIN_CAMERA_DISTANCE, MAX_CAMERA_DISTANCE)
                )
            if zoom_factor is not None:
                zf = float(zoom_factor)
                if not math.isfinite(zf) or zf <= 0.0:
                    raise ValueError(f"zoom_factor must be positive finite; got {zoom_factor!r}.")
                self.camera_state.distance = float(
                    np.clip(
                        self.camera_state.distance * zf,
                        MIN_CAMERA_DISTANCE,
                        MAX_CAMERA_DISTANCE,
                    )
                )

            if follow is not None:
                self.camera_state.follow = bool(follow)

            self._sync_camera_to_env(snap_lookat=(preset is not None))
            return self.get_state()

    def step_once(self, *, force: bool = False) -> bool:
        """Advance MuJoCo physics by one control step (``env.dt``).

        When hold-to-run policy execution is active, computes a fresh closed-loop observation
        (using the loaded checkpoint's ``obs_mode``, ``obs_rms``, and local ``phase_clock_hz``),
        infers the next action via ``select_policy_action``, maps it into actuator ``ctrlrange``,
        and keeps slider targets synced live.

        Returns ``True`` when physics advanced, ``False`` if paused or unstable.
        """
        with self._lock:
            if (
                self._active_policy_name is not None
                and self._policy_lease_deadline is not None
                and time.monotonic() > self._policy_lease_deadline
            ):
                self._release_policy_locked()

            if self._closed or self._unstable:
                return False
            if self._paused and not force:
                return False

            if self._active_policy_name is not None:
                active_policy = self._policies.get(self._active_policy_name)
                if active_policy is None:
                    self._active_policy_name = None
                    self._policy_lease_deadline = None
                else:
                    phase_time = float(self._policy_step_count) * float(self.env.dt)
                    obs = compute_object_observation(
                        self.env.model,
                        self.env.data,
                        self.env.obj_slice,
                        self._policy_prev_action,
                        obs_mode=active_policy.obs_mode,
                        phase_clock_hz=active_policy.phase_clock_hz,
                        phase_time=phase_time,
                    )
                    action = select_policy_action(
                        active_policy.agent,
                        active_policy.obs_rms,
                        obs,
                        stochastic=self._stochastic,
                    )
                    ctrl = map_normalized_action(self.env.obj_slice, action)
                    self._targets[:] = ctrl
                    self._policy_prev_action = action.astype(np.float32, copy=True)
                    self._policy_step_count += 1
                    if self.hardware.sync_source == "target":
                        self.hardware.enqueue_all(self._targets)
            elif self._idle_pending:
                self._step_idle_return_locked()

            if len(self.env.obj_slice.actuator_ids) > 0:
                self.env.data.ctrl[self.env.obj_slice.actuator_ids] = self._targets

            bad_before = self.env._bad_warning_count()
            unstable = False
            for _ in range(self.env.frame_skip):
                mujoco.mj_step(self.env.model, self.env.data)
                if self.env._bad_warning_count() > bad_before or not (
                    np.all(np.isfinite(self.env.data.qpos))
                    and np.all(np.isfinite(self.env.data.qvel))
                ):
                    unstable = True
                    break

            if not unstable:
                mujoco.mj_forward(self.env.model, self.env.data)
                if self.env._bad_warning_count() > bad_before or not (
                    np.all(np.isfinite(self.env.data.qpos))
                    and np.all(np.isfinite(self.env.data.qvel))
                ):
                    unstable = True

            if unstable:
                self._unstable = True
                self._paused = True
                self._active_policy_name = None
                self._policy_lease_deadline = None
                self._cancel_idle_return_locked()
                return False

            self._step_count += 1
            self._sync_camera_to_env(snap_lookat=False)
            if self.hardware.sync_source == "sim_pos":
                self.hardware.enqueue_all(self._current_joint_positions_locked())
            return True

    def render_rgb(self) -> np.ndarray:
        """Render the current MuJoCo scene as an ``(H, W, 3)`` uint8 RGB array."""
        with self._lock:
            if self._closed:
                raise RuntimeError("PlaygroundSession is closed.")
            if self.env._renderer is None:
                self.env._renderer = mujoco.Renderer(
                    self.env.model, height=self.height, width=self.width
                )
            self._sync_camera_to_env(snap_lookat=False)
            self.env._renderer.update_scene(self.env.data, camera=self.env._camera)
            return self.env._renderer.render()

    def render_jpeg(self, *, quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
        """Render the current MuJoCo frame and encode it as JPEG bytes."""
        rgb = self.render_rgb()
        buf = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=int(quality))
        return buf.getvalue()

    def get_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of object telemetry and slider state."""
        with self._lock:
            data = self.env.data
            pos = self.env._root_pos()
            quat = data.qpos[
                self.env.obj_slice.root_qpos_adr + 3 : self.env.obj_slice.root_qpos_adr + 7
            ]
            mat = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(mat, quat)
            upright = float(mat.reshape(3, 3)[2, 2])

            joints_payload: list[dict[str, Any]] = []
            for spec in self.joint_specs:
                target = float(self._targets[spec.index])
                if spec.binding is not None:
                    qpos_val = float(data.qpos[spec.binding.qpos_adr])
                    qvel_val = float(data.qvel[spec.binding.dof_adr])
                    raw_tq = float(data.qfrc_actuator[spec.binding.dof_adr])
                    torque = raw_tq if math.isfinite(raw_tq) else 0.0
                    raw_force = float(data.actuator_force[spec.binding.actuator_id])
                    saturated = is_actuator_saturated(raw_force, spec.binding)
                else:
                    qpos_val = 0.0
                    qvel_val = 0.0
                    torque = 0.0
                    saturated = False

                if not math.isfinite(qpos_val):
                    qpos_val = 0.0
                if not math.isfinite(qvel_val):
                    qvel_val = 0.0

                utilization = (
                    float(abs(torque) / spec.torque_limit)
                    if (spec.torque_limit is not None and spec.torque_limit > 0.0)
                    else None
                )
                entry = spec.to_metadata_dict()
                entry.update(
                    {
                        "target": target,
                        "normalized_target": ctrl_to_normalized(
                            target, spec.ctrl_low, spec.ctrl_high
                        ),
                        "position": qpos_val,
                        "velocity": qvel_val,
                        "torque": torque,
                        "utilization": utilization,
                        "saturated": saturated,
                    }
                )
                joints_payload.append(entry)

            policies_payload: list[dict[str, Any]] = []
            for idx, (pname, p) in enumerate(self._policies.items()):
                hotkey = str(idx + 1) if idx < 9 else None
                policies_payload.append(
                    {
                        "name": pname,
                        "hotkey": hotkey,
                        "active": self._active_policy_name == pname,
                        "selected": (self._active_policy_name or self._selected_policy_name) == pname,
                        "label": p.label,
                        "path": p.path,
                        "source": p.source,
                        "object_name": p.ckpt_object_name,
                        "action": p.action,
                        "obs_mode": p.obs_mode,
                        "obs_dim": p.obs_dim,
                        "act_dim": p.act_dim,
                        "hidden_dim": p.hidden_dim,
                        "phase_clock_hz": [float(p.phase_clock_hz[0]), float(p.phase_clock_hz[1])],
                        "mean_distance": p.mean_distance,
                        "mean_return": p.mean_return,
                        "global_step": p.global_step,
                        "warnings": list(p.warnings),
                    }
                )

            primary_key = self._active_policy_name or self._selected_policy_name
            primary_policy = self._policies.get(primary_key) if primary_key is not None else None
            policy_payload: dict[str, Any]
            if primary_policy is not None:
                p = primary_policy
                policy_payload = {
                    "loaded": True,
                    "active": self._active_policy_name is not None,
                    "name": p.name,
                    "active_name": self._active_policy_name,
                    "selected_name": self._selected_policy_name,
                    "stochastic": self._stochastic,
                    "label": p.label,
                    "path": p.path,
                    "source": p.source,
                    "object_name": p.ckpt_object_name,
                    "action": p.action,
                    "obs_mode": p.obs_mode,
                    "obs_dim": p.obs_dim,
                    "act_dim": p.act_dim,
                    "hidden_dim": p.hidden_dim,
                    "phase_clock_hz": [float(p.phase_clock_hz[0]), float(p.phase_clock_hz[1])],
                    "mean_distance": p.mean_distance,
                    "mean_return": p.mean_return,
                    "global_step": p.global_step,
                    "step_count": self._policy_step_count,
                    "phase_time": float(self._policy_step_count) * float(self.env.dt),
                    "warnings": list(p.warnings),
                }
            else:
                policy_payload = {
                    "loaded": False,
                    "active": False,
                    "name": None,
                    "active_name": None,
                    "selected_name": None,
                    "stochastic": self._stochastic,
                    "label": None,
                    "path": None,
                    "source": None,
                    "object_name": None,
                    "action": None,
                    "obs_mode": None,
                    "obs_dim": None,
                    "act_dim": None,
                    "hidden_dim": None,
                    "phase_clock_hz": None,
                    "mean_distance": None,
                    "mean_return": None,
                    "global_step": None,
                    "step_count": 0,
                    "phase_time": 0.0,
                    "warnings": [],
                }

            return {
                "object_name": self.env.spec_obj.name,
                "display_name": self.env.spec_obj.display_name,
                "caption": self.env.spec_obj.caption,
                "servo": self.servo_spec.label if self.servo_spec is not None else None,
                "paused": self._paused,
                "unstable": self._unstable,
                "sim_time": float(data.time),
                "step_count": self._step_count,
                "dt": float(self.env.dt),
                "fps": self.fps,
                "width": self.width,
                "height": self.height,
                "base_pos": [float(pos[0]), float(pos[1]), float(pos[2])],
                "distance_x": float(pos[0] - self.env.start_x),
                "upright": upright,
                "camera": self.camera_state.to_dict(),
                "idle": {
                    "auto_return": self._auto_idle,
                    "pending": self._idle_pending,
                    "returning": self._idle_returning,
                    "pose": [float(v) for v in self._idle_pose],
                    "delay_sec": float(self._idle_return_delay_sec),
                    "speed_rad_s": float(self._idle_return_speed),
                },
                "policy": policy_payload,
                "policies": policies_payload,
                "hardware": self.hardware.get_status(),
                "joints": joints_payload,
            }

    def connect_hardware(
        self,
        port: str,
        *,
        transport: TransportMode | None = None,
        baudrate: int = DEFAULT_BAUDRATE,
        half_duplex_echo: bool | None = None,
        speed: int | None = None,
        acc: int | None = None,
        sync_source: SyncSource | None = None,
        channels: Sequence[Mapping[str, Any]] | None = None,
        live_sync: bool = True,
        require_any_online: bool = True,
    ) -> dict[str, Any]:
        """Connect to real ST3215-HS servos over ESP32-S3 USB or a USB-TTL converter."""
        self.hardware.connect(
            port,
            transport=transport,
            baudrate=baudrate,
            half_duplex_echo=half_duplex_echo,
            speed=speed,
            acc=acc,
            sync_source=sync_source,
            channels=channels,
            live_sync=live_sync,
            require_any_online=require_any_online,
        )
        return self.get_state()

    def disconnect_hardware(self, *, disable_torque: bool = False) -> dict[str, Any]:
        """Disconnect from the ST3215-HS USB-TTL converter."""
        self.hardware.disconnect(disable_torque=disable_torque)
        return self.get_state()

    def configure_hardware(
        self,
        *,
        speed: int | None = None,
        acc: int | None = None,
        sync_source: SyncSource | None = None,
        live_sync: bool | None = None,
        half_duplex_echo: bool | None = None,
        channels: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Update ST3215-HS mapping, motion parameters, or live sync toggle."""
        self.hardware.configure(
            speed=speed,
            acc=acc,
            sync_source=sync_source,
            live_sync=live_sync,
            half_duplex_echo=half_duplex_echo,
            channels=channels,
        )
        return self.get_state()

    def sync_hardware_now(self) -> dict[str, Any]:
        """Immediately send the current playground joint pose to connected ST3215 servos."""
        if self.hardware.sync_source == "sim_pos":
            with self._lock:
                pose = self._current_joint_positions_locked()
            self.hardware.sync_now(pose)
        else:
            self.hardware.sync_now(self.targets)
        return self.get_state()

    def set_hardware_torque(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable holding torque on connected ST3215 servos."""
        self.hardware.set_torque(enabled)
        return self.get_state()

    def ping_hardware(self) -> dict[str, Any]:
        """Re-ping selected ST3215 servos on the open USB-TTL port."""
        self.hardware.ping_servos()
        return self.get_state()

    def read_hardware_positions(self) -> dict[str, Any]:
        """Read present step positions from all online ST3215 servos."""
        self.hardware.read_positions()
        return self.get_state()

    def calibrate_hardware_offsets(self) -> dict[str, Any]:
        """Calibrate servo zero offsets so the real robot's current pose matches MuJoCo."""
        with self._lock:
            sim_pose = (
                self._current_joint_positions_locked()
                if self.hardware.sync_source == "sim_pos"
                else list(self._targets)
            )
        self.hardware.calibrate_offsets_from_present(sim_pose)
        return self.get_state()

    def close(self) -> None:
        self.hardware.close()
        with self._lock:
            if not self._closed:
                self._closed = True
                self.env.close()


class _FrameHub:
    """Thread-safe latest-JPEG buffer for fanning out frames to MJPEG HTTP clients."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq: int = 0
        self._closed: bool = False

    def publish(self, jpeg_bytes: bytes) -> None:
        with self._cond:
            self._jpeg = jpeg_bytes
            self._seq += 1
            self._cond.notify_all()

    def latest(self) -> bytes | None:
        with self._cond:
            return self._jpeg

    def wait_next(self, last_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int, bool]:
        with self._cond:
            if not self._closed and self._seq == last_seq:
                self._cond.wait(timeout=timeout)
            return self._jpeg, self._seq, self._closed

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class JointUpdateRequest(BaseModel):
    """Request payload for updating one or all actuated joint targets."""

    index: int | None = None
    value: float | None = None
    targets: list[float] | None = None
    normalized: list[float] | None = None


class ControlRequest(BaseModel):
    """Request payload for sandbox simulation controls."""

    action: str
    seed: int | None = None


class CameraRequest(BaseModel):
    """Request payload for viewport camera orbit, zoom, presets, and tracking."""

    preset: str | None = None
    azimuth: float | None = None
    elevation: float | None = None
    distance: float | None = None
    delta_azimuth: float | None = None
    delta_elevation: float | None = None
    zoom_factor: float | None = None
    follow: bool | None = None


class PolicyLoadRequest(BaseModel):
    """Request payload for loading a local `.pt` policy checkpoint by path."""

    path: str
    name: str | None = None


class PolicyUnloadRequest(BaseModel):
    """Request payload for unloading a single named policy (or all policies)."""

    name: str | None = None


class PolicyHoldRequest(BaseModel):
    """Request payload for starting or stopping hold-to-run policy execution."""

    active: bool
    name: str | None = None
    resume_if_paused: bool = True
    lease_seconds: float | None = None


class PolicyModeRequest(BaseModel):
    """Request payload for toggling stochastic vs deterministic policy inference."""

    stochastic: bool


class PolicyIdleRequest(BaseModel):
    """Request payload for toggling automatic return to idle pose after policy release."""

    auto_return: bool


class HardwareChannelPayload(BaseModel):
    """Per-joint ST3215 servo mapping payload."""

    joint_index: int
    servo_id: int | None = None
    enabled: bool | None = None
    invert: bool | None = None
    offset_deg: float | None = None
    center_step: int | None = None
    role: str | None = None


class HardwareConnectRequest(BaseModel):
    """Request payload for connecting to ST3215-HS servos via ESP32-S3 or USB-TTL."""

    port: str
    transport: TransportMode = DEFAULT_TRANSPORT
    baudrate: int = DEFAULT_BAUDRATE
    half_duplex_echo: bool | None = None
    speed: int | None = None
    acc: int | None = None
    sync_source: SyncSource | None = None
    live_sync: bool = True
    channels: list[HardwareChannelPayload] | None = None


class HardwareDisconnectRequest(BaseModel):
    """Request payload for disconnecting from the ST3215-HS USB-TTL bus."""

    disable_torque: bool = False


class HardwareConfigRequest(BaseModel):
    """Request payload for updating ST3215-HS mapping or motion settings."""

    speed: int | None = None
    acc: int | None = None
    sync_source: SyncSource | None = None
    live_sync: bool | None = None
    half_duplex_echo: bool | None = None
    channels: list[HardwareChannelPayload] | None = None


class HardwareTorqueRequest(BaseModel):
    """Request payload for enabling or disabling ST3215-HS holding torque."""

    enabled: bool


def create_playground_app(
    session: PlaygroundSession,
    hub: _FrameHub,
) -> FastAPI:
    """Create the FastAPI ASGI application wired to ``session`` and ``hub``."""
    app = FastAPI(title="ItWalks Playground", docs_url=None, redoc_url=None)

    def _no_store_json(payload: dict[str, Any]) -> JSONResponse:
        return JSONResponse(content=payload, headers={"Cache-Control": "no-store"})

    @app.get("/", response_class=HTMLResponse)
    @app.get("/index.html", response_class=HTMLResponse)
    def get_index() -> HTMLResponse:
        return HTMLResponse(content=_PLAYGROUND_HTML, headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    def get_state() -> JSONResponse:
        return _no_store_json(session.get_state())

    @app.get("/frame.jpg")
    def get_frame() -> Response:
        frame = hub.latest()
        if frame is None:
            raise HTTPException(status_code=503, detail="No frame rendered yet.")
        return Response(
            content=frame,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/stream.mjpg")
    async def stream_mjpeg(request: Request) -> StreamingResponse:
        async def _frame_chunks() -> AsyncIterator[bytes]:
            last_seq = -1
            while True:
                if await request.is_disconnected():
                    break
                frame, seq, closed = await asyncio.to_thread(hub.wait_next, last_seq, 0.25)
                if closed:
                    break
                if frame is None or seq == last_seq:
                    continue
                last_seq = seq
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
                )
                yield header + frame + b"\r\n"

        return StreamingResponse(
            _frame_chunks(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
            },
        )

    @app.post("/api/joints")
    def post_joints(req: JointUpdateRequest) -> JSONResponse:
        try:
            if req.targets is not None:
                state = session.set_targets(req.targets)
            elif req.normalized is not None:
                state = session.set_normalized_targets(req.normalized)
            elif req.index is not None and req.value is not None:
                state = session.set_target(req.index, req.value)
            else:
                raise ValueError(
                    "Provide either {'index', 'value'}, {'targets': [...]}, or {'normalized': [...]}."
                )
        except (IndexError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/control")
    def post_control(req: ControlRequest) -> JSONResponse:
        action_name = req.action.strip().lower()
        try:
            if action_name == "reset":
                state = session.reset(seed=req.seed)
            elif action_name == "zero":
                state = session.zero_joints()
            elif action_name == "idle":
                state = session.go_to_idle(immediate=False)
            elif action_name == "pause":
                state = session.set_paused(True)
            elif action_name == "resume":
                state = session.set_paused(False)
            elif action_name == "toggle_pause":
                state = session.toggle_pause()
            elif action_name == "step":
                session.step_once(force=True)
                state = session.get_state()
            else:
                raise ValueError(
                    f"Unknown control action {action_name!r}. "
                    "Expected reset, zero, idle, pause, resume, toggle_pause, or step."
                )
        except (IndexError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/camera")
    def post_camera(req: CameraRequest) -> JSONResponse:
        try:
            state = session.update_camera(
                preset=req.preset,
                azimuth=req.azimuth,
                elevation=req.elevation,
                distance=req.distance,
                delta_azimuth=req.delta_azimuth,
                delta_elevation=req.delta_elevation,
                zoom_factor=req.zoom_factor,
                follow=req.follow,
            )
        except (IndexError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/policy/load")
    def post_policy_load(req: PolicyLoadRequest) -> JSONResponse:
        try:
            state = session.load_policy_checkpoint(req.path, name=req.name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/policy/upload")
    async def post_policy_upload(file: UploadFile, name: str | None = None) -> JSONResponse:
        payload = await file.read()
        try:
            state = await asyncio.to_thread(
                session.load_policy_bytes,
                payload,
                filename=file.filename or "uploaded.pt",
                name=name,
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/policy/unload")
    def post_policy_unload(req: PolicyUnloadRequest | None = None) -> JSONResponse:
        try:
            state = session.unload_policy(name=req.name if req is not None else None)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/policy/mode")
    def post_policy_mode(req: PolicyModeRequest) -> JSONResponse:
        return _no_store_json(session.set_stochastic(req.stochastic))

    @app.post("/api/policy/idle")
    def post_policy_idle(req: PolicyIdleRequest) -> JSONResponse:
        return _no_store_json(session.set_auto_idle(req.auto_return))

    @app.post("/api/policy/hold")
    def post_policy_hold(req: PolicyHoldRequest) -> JSONResponse:
        try:
            state = session.set_policy_active(
                req.active,
                name=req.name,
                resume_if_paused=req.resume_if_paused,
                lease_seconds=req.lease_seconds,
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.get("/api/hardware/ports")
    def get_hardware_ports(usb_only: bool = False) -> JSONResponse:
        return _no_store_json(
            {
                "ports": list_serial_ports(usb_only=usb_only),
                "defaults": get_env_serial_defaults(),
                "hardware": session.hardware.get_status(),
            }
        )

    @app.post("/api/hardware/connect")
    def post_hardware_connect(req: HardwareConnectRequest) -> JSONResponse:
        channels_dicts = (
            [ch.model_dump(exclude_none=True) for ch in req.channels]
            if req.channels is not None
            else None
        )
        try:
            state = session.connect_hardware(
                req.port,
                transport=req.transport,
                baudrate=req.baudrate,
                half_duplex_echo=req.half_duplex_echo,
                speed=req.speed,
                acc=req.acc,
                sync_source=req.sync_source,
                channels=channels_dicts,
                live_sync=req.live_sync,
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/hardware/disconnect")
    def post_hardware_disconnect(req: HardwareDisconnectRequest | None = None) -> JSONResponse:
        disable_torque = bool(req.disable_torque) if req is not None else False
        return _no_store_json(session.disconnect_hardware(disable_torque=disable_torque))

    @app.post("/api/hardware/config")
    def post_hardware_config(req: HardwareConfigRequest) -> JSONResponse:
        channels_dicts = (
            [ch.model_dump(exclude_none=True) for ch in req.channels]
            if req.channels is not None
            else None
        )
        try:
            state = session.configure_hardware(
                speed=req.speed,
                acc=req.acc,
                sync_source=req.sync_source,
                live_sync=req.live_sync,
                half_duplex_echo=req.half_duplex_echo,
                channels=channels_dicts,
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/hardware/sync")
    def post_hardware_sync() -> JSONResponse:
        try:
            state = session.sync_hardware_now()
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/hardware/torque")
    def post_hardware_torque(req: HardwareTorqueRequest) -> JSONResponse:
        try:
            state = session.set_hardware_torque(req.enabled)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/hardware/ping")
    def post_hardware_ping() -> JSONResponse:
        try:
            state = session.ping_hardware()
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/hardware/read")
    def post_hardware_read() -> JSONResponse:
        try:
            state = session.read_hardware_positions()
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.post("/api/hardware/calibrate")
    def post_hardware_calibrate() -> JSONResponse:
        try:
            state = session.calibrate_hardware_offsets()
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _no_store_json(state)

    @app.websocket("/ws/policy")
    async def ws_policy(websocket: WebSocket) -> None:
        await websocket.accept()
        held_policy_by_ws: str | None = None
        try:
            initial_state = await asyncio.to_thread(session.get_state)
            await websocket.send_json({"type": "state", "state": initial_state})
            while True:
                msg = await websocket.receive_json()
                if not isinstance(msg, dict):
                    continue
                msg_type = str(msg.get("type", "")).strip().lower()
                if msg_type == "hold":
                    active = bool(msg.get("active", False))
                    raw_name = msg.get("name")
                    policy_name = str(raw_name) if raw_name is not None else None
                    resume_if_paused = bool(msg.get("resume_if_paused", True))
                    try:
                        state = await asyncio.to_thread(
                            session.set_policy_active,
                            active,
                            name=policy_name,
                            resume_if_paused=resume_if_paused,
                        )
                        active_name = state["policy"]["active_name"]
                        if active:
                            held_policy_by_ws = active_name
                        elif active_name is None or policy_name == held_policy_by_ws:
                            held_policy_by_ws = None
                        await websocket.send_json({"type": "state", "state": state})
                    except (TypeError, ValueError) as exc:
                        await websocket.send_json({"type": "error", "detail": str(exc)})
                elif msg_type == "ping":
                    pong_state = await asyncio.to_thread(session.get_state)
                    await websocket.send_json({"type": "pong", "state": pong_state})
        except WebSocketDisconnect:
            pass
        finally:
            if held_policy_by_ws is not None:
                await asyncio.to_thread(session.set_policy_active, False, name=held_policy_by_ws)

    return app


class _ThreadedUvicornServer(uvicorn.Server):
    """Uvicorn server subclass that skips OS signal handler registration in worker threads."""

    def install_signal_handlers(self) -> None:
        return


class PlaygroundServer:
    """Manages the FastAPI + uvicorn server lifecycle paired with a ``PlaygroundSession``."""

    def __init__(
        self,
        session: PlaygroundSession,
        *,
        host: str = DEFAULT_PLAYGROUND_HOST,
        port: int = DEFAULT_PLAYGROUND_PORT,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ) -> None:
        self.session = session
        self.jpeg_quality = int(jpeg_quality)
        self.hub = _FrameHub()
        self.app = create_playground_app(session, self.hub)

        # Bind the listening socket eagerly so port=0 resolves synchronously before startup.
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, int(port)))
        sock.listen(128)
        self._socket: socket.socket | None = sock
        bound_host, bound_port = sock.getsockname()[:2]
        self.host = str(bound_host)
        self.port = int(bound_port)

        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
            timeout_keep_alive=2,
            timeout_graceful_shutdown=1,
        )
        self._server = _ThreadedUvicornServer(config)
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        display_host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{display_host}:{self.port}/"

    def publish_current_frame(self) -> bytes:
        """Render the current MuJoCo scene and publish it to all MJPEG stream viewers."""
        jpeg = self.session.render_jpeg(quality=self.jpeg_quality)
        self.hub.publish(jpeg)
        return jpeg

    def start(self) -> Self:
        """Start serving FastAPI HTTP/WebSocket requests in a background daemon thread."""
        if self._thread is not None:
            return self
        assert self._socket is not None
        sock = self._socket
        self._thread = threading.Thread(
            target=self._server.run,
            kwargs={"sockets": [sock]},
            name="itwalks-playground-uvicorn",
            daemon=True,
        )
        self._thread.start()
        # Wait briefly until uvicorn finishes ASGI startup so immediate requests succeed.
        deadline = time.monotonic() + 5.0
        while not self._server.started and time.monotonic() < deadline:
            if not self._thread.is_alive():
                break
            time.sleep(0.01)
        return self

    def stop(self) -> None:
        """Shut down uvicorn and wake any active MJPEG stream generators."""
        self.hub.close()
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            if self._thread.is_alive():
                self._server.force_exit = True
                self._thread.join(timeout=1.5)
            self._thread = None
        if self._socket is not None:
            try:
                self._socket.close()
            except OSError:
                pass
            self._socket = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        self.stop()
        return False


def run_playground(
    object_name: str,
    *,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path = "checkpoints",
    policies: Sequence[tuple[str, str | Path]] | Mapping[str, str | Path] | None = None,
    stochastic: bool = False,
    host: str = DEFAULT_PLAYGROUND_HOST,
    port: int = DEFAULT_PLAYGROUND_PORT,
    width: int = DEFAULT_PLAYGROUND_WIDTH,
    height: int = DEFAULT_PLAYGROUND_HEIGHT,
    fps: int = DEFAULT_PLAYGROUND_FPS,
    servo: str | ServoSpec | None = None,
    seed: int = 0,
    open_browser: bool = True,
) -> None:
    """Launch the interactive web-based MuJoCo playground and block until Ctrl+C."""
    session = PlaygroundSession(
        object_name,
        width=width,
        height=height,
        fps=fps,
        servo=servo,
        seed=seed,
        checkpoint_path=checkpoint_path,
        checkpoint_dir=checkpoint_dir,
        policies=policies,
        stochastic=stochastic,
    )
    server = PlaygroundServer(session, host=host, port=port)
    try:
        # Render the initial frame on the main thread before opening the browser so the
        # first request to /stream.mjpg or /frame.jpg gets an immediate image.
        server.publish_current_frame()
        server.start()

        label = session.env.spec_obj.display_name
        joint_count = len(session.joint_specs)
        print(
            f"[ItWalks Playground] Serving '{label}' ({object_name}, {joint_count} joint(s)) "
            f"at {server.url}",
            flush=True,
        )
        loaded_policies = session.policies
        mode_label = "stochastic" if session.stochastic else "deterministic"
        if len(loaded_policies) == 1:
            loaded_policy = next(iter(loaded_policies.values()))
            f1, f2 = loaded_policy.phase_clock_hz
            print(
                f"[ItWalks Playground] Policy loaded: {loaded_policy.name} <- {loaded_policy.path} "
                f"(obs_mode={loaded_policy.obs_mode}, phase_clock={f1:g}/{f2:g} Hz, {mode_label})",
                flush=True,
            )
            for warn_msg in loaded_policy.warnings:
                print(f"[ItWalks Playground] WARNING: {warn_msg}", flush=True)
            print(
                "[ItWalks Playground] Hold 'Hold to Run Policy' (key 1 or Space) to run closed-loop inference. "
                "Press Ctrl+C to stop.",
                flush=True,
            )
        elif len(loaded_policies) > 1:
            print(
                f"[ItWalks Playground] Loaded {len(loaded_policies)} policies ({mode_label}):",
                flush=True,
            )
            max_name_len = max(len(pname) for pname in loaded_policies)
            for idx, (pname, pol) in enumerate(loaded_policies.items()):
                hotkey_tag = f"[{idx + 1}]" if idx < 9 else "[ ]"
                f1, f2 = pol.phase_clock_hz
                print(
                    f"  {hotkey_tag} {pname:<{max_name_len}}  <- {pol.path} "
                    f"(obs_mode={pol.obs_mode}, phase_clock={f1:g}/{f2:g} Hz)",
                    flush=True,
                )
                for warn_msg in pol.warnings:
                    print(f"      WARNING: {warn_msg}", flush=True)
            max_key = min(len(loaded_policies), 9)
            print(
                f"[ItWalks Playground] Hold any action button (keys 1-{max_key} or Space) to run closed-loop inference. "
                "Press Ctrl+C to stop.",
                flush=True,
            )
        else:
            print(
                "[ItWalks Playground] Policy: none loaded (pass --checkpoint / --policy or load a .pt file in the UI).",
                flush=True,
            )
            print("[ItWalks Playground] Press Ctrl+C to stop.", flush=True)

        if open_browser:
            webbrowser.open(server.url)

        frame_period = 1.0 / float(session.fps)
        dt = float(session.env.dt)
        accumulator = 0.0
        last_tick = time.perf_counter()

        while True:
            now = time.perf_counter()
            elapsed = min(now - last_tick, 0.1)
            last_tick = now

            if not session.paused:
                accumulator += elapsed
                # Cap catch-up substeps per frame so heavy meshes stay responsive.
                max_steps = max(1, math.ceil(frame_period / dt) + 1)
                steps_run = 0
                while accumulator >= dt and steps_run < max_steps:
                    if not session.step_once():
                        accumulator = 0.0
                        break
                    accumulator -= dt
                    steps_run += 1
            else:
                accumulator = 0.0

            server.publish_current_frame()

            render_elapsed = time.perf_counter() - now
            sleep_for = frame_period - render_elapsed
            if sleep_for > 0.001:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\n[ItWalks Playground] Shutting down...")
    finally:
        server.stop()
        session.close()


_PLAYGROUND_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ItWalks Playground</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --card: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-hover: #7dd3fc;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    gap: 12px;
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: baseline;
    gap: 10px;
    min-width: 0;
  }
  .brand h1 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.2px;
    white-space: nowrap;
  }
  .brand .obj-badge {
    font-size: 12px;
    padding: 2px 8px;
    border-radius: 999px;
    background: #172554;
    color: var(--accent);
    border: 1px solid #1d4ed8;
    white-space: nowrap;
  }
  .brand .caption {
    font-size: 12px;
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .status-pills {
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    flex-shrink: 0;
  }
  .pill {
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--text);
  }
  .pill.live { border-color: #15803d; color: #86efac; }
  .pill.policy { border-color: #10b981; background: #064e3b; color: #a7f3d0; }
  .pill.paused { border-color: #b45309; color: #fde68a; }
  .pill.unstable { border-color: #b91c1c; color: #fca5a5; }
  main {
    flex: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr) 390px;
    min-height: 0;
  }
  @media (max-width: 960px) {
    body { height: auto; overflow: auto; }
    main { grid-template-columns: 1fr; }
  }
  .viewport-col {
    display: flex;
    flex-direction: column;
    padding: 14px;
    gap: 10px;
    min-height: 0;
  }
  .canvas-wrap {
    position: relative;
    flex: 1;
    min-height: 320px;
    background: #020617;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
    cursor: grab;
  }
  .canvas-wrap.dragging { cursor: grabbing; }
  #stream {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    pointer-events: none;
  }
  .hud-hint {
    position: absolute;
    left: 12px;
    bottom: 10px;
    padding: 4px 10px;
    border-radius: 8px;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: var(--muted);
    font-size: 11px;
    pointer-events: none;
  }
  .hud-telemetry {
    position: absolute;
    right: 12px;
    bottom: 10px;
    padding: 4px 10px;
    border-radius: 8px;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    pointer-events: none;
  }
  .cam-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    padding: 8px 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  .cam-group {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .cam-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: var(--muted);
    margin-right: 4px;
  }
  button {
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 11px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover:not(:disabled) {
    background: #273549;
    border-color: var(--accent);
  }
  button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  button.primary {
    background: #0284c7;
    border-color: #0ea5e9;
  }
  button.primary:hover:not(:disabled) { background: #0369a1; }
  button.warn {
    background: #92400e;
    border-color: #d97706;
  }
  button.active-toggle {
    border-color: var(--accent);
    color: var(--accent);
  }
  .controls-col {
    display: flex;
    flex-direction: column;
    background: var(--panel);
    border-left: 1px solid var(--border);
    min-height: 0;
    overflow-y: auto;
  }
  .sandbox-actions {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
    padding: 14px;
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .policy-panel {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 9px;
    flex-shrink: 0;
    background: #0f172a;
  }
  .policy-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .policy-title-group {
    display: flex;
    align-items: center;
    gap: 7px;
    min-width: 0;
  }
  .policy-title {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--muted);
  }
  .policy-chip {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--card);
    color: var(--muted);
  }
  .policy-chip.ready { border-color: #0284c7; color: #7dd3fc; background: #0c4a6e; }
  .policy-chip.running { border-color: #10b981; color: #a7f3d0; background: #064e3b; }
  .policy-file-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }
  .policy-meta {
    display: flex;
    flex-direction: column;
    gap: 5px;
    font-size: 11px;
    color: var(--muted);
  }
  .policy-path {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--text);
    font-size: 11px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .policy-badges {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
  }
  .policy-tags {
    display: flex;
    align-items: center;
    gap: 5px;
    flex-wrap: wrap;
  }
  .stochastic-toggle {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 11px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }
  .stochastic-toggle input {
    accent-color: var(--accent);
    cursor: pointer;
    margin: 0;
  }
  .policy-banner {
    display: none;
    font-size: 11px;
    line-height: 1.4;
    padding: 7px 9px;
    border-radius: 7px;
    word-break: break-word;
    white-space: pre-line;
  }
  .policy-banner.show { display: block; }
  .policy-banner.warn {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid #d97706;
    color: #fde68a;
  }
  .policy-banner.err {
    background: rgba(239, 68, 68, 0.16);
    border: 1px solid var(--red);
    color: #fecaca;
  }
  .hold-btn {
    width: 100%;
    padding: 11px 14px;
    font-size: 13px;
    font-weight: 700;
    border-radius: 9px;
    background: #1d4ed8;
    border: 1px solid #3b82f6;
    color: #eff6ff;
    user-select: none;
    -webkit-user-select: none;
    touch-action: none;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    transition: background 0.08s, border-color 0.08s, transform 0.06s, box-shadow 0.08s;
  }
  .hold-btn:hover:not(:disabled) {
    background: #1e40af;
    border-color: #60a5fa;
  }
  .hold-btn.holding {
    background: #059669;
    border-color: #34d399;
    color: #ecfdf5;
    transform: translateY(1px);
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.28);
  }
  .hold-btn .kbd-hint {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 4px;
    background: rgba(15, 23, 42, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.22);
  }
  .policy-actions-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 7px;
  }
  .policy-actions-grid.single-action {
    grid-template-columns: 1fr;
  }
  .action-hold-btn {
    width: 100%;
    padding: 9px 10px;
    border-radius: 9px;
    background: #1e3a8a;
    border: 1px solid #3b82f6;
    color: #eff6ff;
    user-select: none;
    -webkit-user-select: none;
    touch-action: none;
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: 4px;
    text-align: left;
    transition: background 0.08s, border-color 0.08s, transform 0.06s, box-shadow 0.08s;
  }
  .action-hold-btn:hover:not(:disabled) {
    background: #1d4ed8;
    border-color: #60a5fa;
  }
  .action-hold-btn.selected:not(.holding) {
    border-color: var(--accent);
    box-shadow: inset 0 0 0 1px rgba(56, 189, 248, 0.35);
  }
  .action-hold-btn.holding {
    background: #059669;
    border-color: #34d399;
    color: #ecfdf5;
    transform: translateY(1px);
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.28);
  }
  .action-btn-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .action-btn-name {
    font-size: 12px;
    font-weight: 700;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .action-btn-sub {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    color: rgba(226, 232, 240, 0.8);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .action-warn-dot {
    color: #fbbf24;
    font-weight: 700;
    margin-left: 3px;
  }
  .joints-list.policy-driven .slider-row input[type="range"] {
    accent-color: var(--green);
  }
  .hw-panel {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
    flex-shrink: 0;
    background: #0d1628;
  }
  .hw-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .hw-body {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .hw-body.collapsed {
    display: none;
  }
  .hw-row {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .hw-select, .hw-num {
    background: #0f172a;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 7px;
    font-size: 11px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    min-width: 0;
  }
  .hw-select { flex: 1; }
  .hw-baud { width: 102px; flex: 0 0 auto; }
  .hw-num { width: 52px; text-align: right; padding: 3px 5px; }
  .hw-num.id-input { width: 42px; text-align: center; }
  .hw-num.off-input { width: 58px; }
  .hw-opts-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    flex-wrap: wrap;
    font-size: 11px;
    color: var(--muted);
  }
  .hw-param-group {
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .hw-channels {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .hw-ch-row {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 5px 7px;
    border-radius: 7px;
    background: var(--card);
    border: 1px solid #263244;
    font-size: 11px;
  }
  .hw-ch-row.disabled {
    opacity: 0.55;
  }
  .hw-dot {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: #475569;
    flex-shrink: 0;
  }
  .hw-dot.online { background: var(--green); box-shadow: 0 0 6px rgba(34, 197, 94, 0.7); }
  .hw-dot.offline { background: var(--red); }
  .hw-ch-name {
    display: flex;
    flex-direction: column;
    min-width: 0;
    flex: 1;
    line-height: 1.15;
  }
  .hw-ch-role {
    font-weight: 700;
    color: var(--text);
    text-transform: capitalize;
    font-size: 11px;
  }
  .hw-ch-joint {
    font-size: 9px;
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .hw-ch-meta {
    display: flex;
    align-items: center;
    gap: 4px;
    flex-shrink: 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    color: var(--muted);
  }
  .hw-ch-step {
    min-width: 34px;
    text-align: right;
    color: var(--accent);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
  }
  .hw-live-bar {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px;
  }
  .hw-joint-tag {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    padding: 1px 6px;
    border-radius: 5px;
    background: #064e3b;
    color: #a7f3d0;
    border: 1px solid #10b981;
  }
  button.danger {
    background: #991b1b;
    border-color: #ef4444;
    color: #fef2f2;
  }
  button.danger:hover:not(:disabled) {
    background: #7f1d1d;
    border-color: #f87171;
  }
  .section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 14px 6px;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--muted);
    flex-shrink: 0;
  }
  .joints-list {
    flex: 1 0 auto;
    padding: 6px 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .joint-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }
  .joint-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .joint-name {
    font-size: 13px;
    font-weight: 700;
    color: var(--text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .joint-meta {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }
  .tag {
    font-size: 10px;
    text-transform: uppercase;
    padding: 1px 6px;
    border-radius: 5px;
    background: #0f172a;
    color: var(--muted);
    border: 1px solid var(--border);
  }
  .mini-btn {
    padding: 2px 7px;
    font-size: 11px;
    border-radius: 5px;
  }
  .slider-row {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .slider-row input[type="range"] {
    flex: 1;
    accent-color: var(--accent);
    cursor: pointer;
    height: 6px;
  }
  .bounds-row {
    display: flex;
    justify-content: space-between;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 10px;
    color: var(--muted);
    margin-top: -4px;
  }
  .readouts {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
  }
  .readout-box {
    background: #0f172a;
    border: 1px solid #263244;
    border-radius: 6px;
    padding: 4px 7px;
    display: flex;
    justify-content: space-between;
    gap: 4px;
  }
  .readout-box span.k { color: var(--muted); }
  .tq-bar-track {
    height: 6px;
    border-radius: 999px;
    background: #0f172a;
    border: 1px solid #263244;
    overflow: hidden;
  }
  .tq-bar-fill {
    height: 100%;
    width: 0%;
    background: var(--green);
    transition: width 0.06s linear, background-color 0.08s linear;
  }
  .tq-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
  }
  .sat-badge {
    display: none;
    font-size: 10px;
    font-weight: 700;
    padding: 0px 5px;
    border-radius: 4px;
    background: rgba(239, 68, 68, 0.2);
    color: #fca5a5;
    border: 1px solid var(--red);
  }
  .sat-badge.on { display: inline-block; }
  .empty-note {
    color: var(--muted);
    font-size: 13px;
    padding: 12px;
    text-align: center;
  }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>ItWalks Playground</h1>
      <span class="obj-badge" id="obj-badge">loading...</span>
      <span class="caption" id="obj-caption"></span>
    </div>
    <div class="status-pills">
      <span class="pill" id="hw-pill" style="display:none"></span>
      <span class="pill" id="servo-pill" style="display:none"></span>
      <span class="pill" id="time-pill">t = 0.00s</span>
      <span class="pill live" id="status-pill">LIVE</span>
    </div>
  </header>

  <main>
    <section class="viewport-col">
      <div class="canvas-wrap" id="canvas-wrap">
        <img id="stream" src="/frame.jpg" alt="Live MuJoCo viewport" />
        <div class="hud-hint">Drag: Orbit &middot; Scroll: Zoom &middot; Double-click: Reset View</div>
        <div class="hud-telemetry" id="base-telemetry">x: +0.00m &middot; z: 0.00m &middot; upright: 1.00</div>
      </div>

      <div class="cam-bar">
        <div class="cam-group">
          <span class="cam-label">Camera</span>
          <button data-preset="3/4" title="Shortcut: Shift+1">3/4</button>
          <button data-preset="front" title="Shortcut: Shift+2">Front</button>
          <button data-preset="side" title="Shortcut: Shift+3">Side</button>
          <button data-preset="back" title="Shortcut: Shift+4">Back</button>
          <button data-preset="top" title="Shortcut: Shift+5">Top</button>
        </div>
        <div class="cam-group">
          <button id="zoom-in-btn" title="Zoom in">Zoom +</button>
          <button id="zoom-out-btn" title="Zoom out">Zoom &minus;</button>
          <button id="follow-btn" class="active-toggle" title="Track object root">Follow: ON</button>
        </div>
      </div>
    </section>

    <aside class="controls-col">
      <div class="sandbox-actions">
        <button id="reset-btn" class="primary" title="Shortcut: R">Reset Object</button>
        <button id="zero-btn" title="Shortcut: Z">Zero / Neutral</button>
        <button id="pause-btn" title="Shortcut: P">Pause</button>
        <button id="step-btn" disabled title="Advance 1 control step while paused">Step +1</button>
      </div>

      <div class="policy-panel" id="policy-panel">
        <div class="policy-head">
          <div class="policy-title-group">
            <span class="policy-title">Policies</span>
            <span class="policy-chip" id="policy-chip">NONE</span>
          </div>
          <div class="policy-file-actions">
            <input id="policy-file-input" type="file" accept=".pt" hidden />
            <button id="idle-pose-btn" class="mini-btn" title="Smoothly glide to the resting idle pose (Shortcut: I)">Idle</button>
            <button id="load-policy-btn" class="mini-btn" title="Upload a trained .pt policy checkpoint">Load .pt</button>
            <button id="unload-policy-btn" class="mini-btn" style="display:none" title="Unload all policies">Clear</button>
          </div>
        </div>
        <div class="policy-meta" id="policy-meta">
          <div class="policy-path" id="policy-path">No policy loaded — choose a .pt file or pass --checkpoint / --policy.</div>
          <div class="policy-badges" id="policy-badges" style="display:none">
            <div class="policy-tags" id="policy-tags"></div>
            <div style="display:flex;align-items:center;gap:10px">
              <label class="stochastic-toggle" title="Smoothly return to the resting idle pose after releasing a policy button (when upright)">
                <input type="checkbox" id="auto-idle-checkbox" checked />
                <span>Auto Idle</span>
              </label>
              <label class="stochastic-toggle" title="Sample actions from policy std instead of deterministic mean">
                <input type="checkbox" id="stochastic-checkbox" />
                <span>Stochastic</span>
              </label>
            </div>
          </div>
        </div>
        <div class="policy-banner warn" id="policy-warnings"></div>
        <div class="policy-banner err" id="policy-error"></div>
        <div class="policy-actions-grid single-action" id="policy-actions-grid">
          <button id="hold-policy-btn" class="hold-btn" disabled title="Press and hold (or hold Space) to run closed-loop policy">
            <span id="hold-policy-label">Load a .pt Policy to Run</span>
            <span class="kbd-hint">Space</span>
          </button>
        </div>
      </div>

      <div class="hw-panel" id="hw-panel">
        <div class="hw-head">
          <div class="policy-title-group">
            <span class="policy-title">ST3215-HS Servos</span>
            <span class="policy-chip" id="hw-chip">OFFLINE</span>
          </div>
          <div class="policy-file-actions">
            <button id="hw-toggle-btn" class="mini-btn" title="Show or hide ST3215 servo controls">Hide</button>
          </div>
        </div>

        <div class="hw-body" id="hw-body">
          <div class="hw-row">
            <select id="hw-transport-select" class="hw-select" title="Hardware bridge connection mode">
              <option value="esp32_s3" selected>ESP32-S3 (Single-Pin USB)</option>
              <option value="usb_ttl">USB-TTL (Direct scservo_sdk)</option>
            </select>
            <button id="hw-refresh-ports-btn" class="mini-btn" title="Refresh serial ports">&#8635;</button>
          </div>
          <div class="hw-row">
            <select id="hw-port-select" class="hw-select" title="ESP32-S3 or USB-TTL serial port"></select>
          </div>
          <div class="hw-row">
            <select id="hw-baud-select" class="hw-select hw-baud" title="ST3215 servo bus baudrate">
              <option value="1000000" selected>1000000</option>
              <option value="500000">500000</option>
              <option value="250000">250000</option>
              <option value="128000">128000</option>
              <option value="115200">115200</option>
              <option value="57600">57600</option>
              <option value="38400">38400</option>
            </select>
            <button id="hw-connect-btn" class="primary" style="flex:1" title="Connect to selected ST3215-HS servos">Connect Servos</button>
          </div>

          <div class="hw-opts-row">
            <label class="stochastic-toggle" id="hw-echo-wrap" style="display:none" title="Strip TX->RX echo when using a resistor/diode half-duplex USB-TTL adapter">
              <input type="checkbox" id="hw-echo-checkbox" />
              <span>Half-duplex</span>
            </label>
            <span id="hw-esp32-hint" style="font-size:10px;color:var(--muted)">GPIO17 · 115200 USB</span>
            <span class="hw-param-group">
              <label for="hw-speed-input" title="0 = max ST3215-HS speed (instant)">Spd</label>
              <input type="number" id="hw-speed-input" class="hw-num" min="0" max="32766" step="200" value="0" title="Moving speed in steps/s (0 = max ST3215-HS speed)" />
              <label for="hw-acc-input" title="0 = instant (no acceleration ramp)">Acc</label>
              <input type="number" id="hw-acc-input" class="hw-num" min="0" max="254" step="5" value="0" title="Acceleration ramp (0 = instant / no smoothing; 1-254 = x100 steps/s²)" />
            </span>
          </div>
          <div class="hw-row">
            <span class="cam-label" style="margin:0;white-space:nowrap">Track</span>
            <select id="hw-sync-source-select" class="hw-select" title="Target sends slider/policy commands directly at full servo speed; Sim Pose mirrors MuJoCo's simulated joint trajectory">
              <option value="target" selected>Target (Instant, 0=max speed/acc)</option>
              <option value="sim_pos">Sim Joint Pose (Mirror MuJoCo speed)</option>
            </select>
          </div>

          <div class="hw-channels" id="hw-channels-list"></div>

          <div class="hw-live-bar">
            <button id="hw-live-sync-btn" class="mini-btn active-toggle" disabled title="Automatically move real servos when joints move">Live Sync: ON</button>
            <button id="hw-sync-now-btn" class="mini-btn" disabled title="Send current sim joint angles to all connected servos">Sync All</button>
            <button id="hw-torque-btn" class="mini-btn" disabled title="Enable or disable holding torque on connected servos">Torque: ON</button>
            <button id="hw-calibrate-btn" class="mini-btn" disabled title="Read physical servo positions and set Off (°) so the current physical pose matches MuJoCo">Match Pose</button>
            <button id="hw-read-btn" class="mini-btn" style="grid-column:span 2" disabled title="Read present step positions from connected servos">Read Servo Positions</button>
          </div>

          <div class="policy-banner err" id="hw-error"></div>
        </div>
      </div>

      <div class="section-head">
        <span id="joints-heading">Actuated Joints</span>
        <span style="font-size:10px;">Double-click slider to neutral</span>
      </div>
      <div class="joints-list" id="joints-list">
        <div class="empty-note">Loading joints...</div>
      </div>
    </aside>
  </main>

<script>
(() => {
  const jointsListEl = document.getElementById("joints-list");
  const jointsHeadingEl = document.getElementById("joints-heading");
  const objBadgeEl = document.getElementById("obj-badge");
  const objCaptionEl = document.getElementById("obj-caption");
  const servoPillEl = document.getElementById("servo-pill");
  const timePillEl = document.getElementById("time-pill");
  const statusPillEl = document.getElementById("status-pill");
  const baseTelemetryEl = document.getElementById("base-telemetry");
  const pauseBtn = document.getElementById("pause-btn");
  const stepBtn = document.getElementById("step-btn");
  const followBtn = document.getElementById("follow-btn");
  const canvasWrap = document.getElementById("canvas-wrap");
  const policyChipEl = document.getElementById("policy-chip");
  const policyPathEl = document.getElementById("policy-path");
  const policyBadgesEl = document.getElementById("policy-badges");
  const policyTagsEl = document.getElementById("policy-tags");
  const policyWarningsEl = document.getElementById("policy-warnings");
  const policyErrorEl = document.getElementById("policy-error");
  const loadPolicyBtn = document.getElementById("load-policy-btn");
  const unloadPolicyBtn = document.getElementById("unload-policy-btn");
  const idlePoseBtn = document.getElementById("idle-pose-btn");
  const policyFileInput = document.getElementById("policy-file-input");
  const autoIdleCheckbox = document.getElementById("auto-idle-checkbox");
  const stochasticCheckbox = document.getElementById("stochastic-checkbox");
  const policyActionsGrid = document.getElementById("policy-actions-grid");
  const hwPillEl = document.getElementById("hw-pill");
  const hwChipEl = document.getElementById("hw-chip");
  const hwToggleBtn = document.getElementById("hw-toggle-btn");
  const hwBodyEl = document.getElementById("hw-body");
  const hwTransportSelect = document.getElementById("hw-transport-select");
  const hwPortSelect = document.getElementById("hw-port-select");
  const hwRefreshPortsBtn = document.getElementById("hw-refresh-ports-btn");
  const hwBaudSelect = document.getElementById("hw-baud-select");
  const hwConnectBtn = document.getElementById("hw-connect-btn");
  const hwEchoWrap = document.getElementById("hw-echo-wrap");
  const hwEsp32Hint = document.getElementById("hw-esp32-hint");
  const hwEchoCheckbox = document.getElementById("hw-echo-checkbox");
  const hwSpeedInput = document.getElementById("hw-speed-input");
  const hwAccInput = document.getElementById("hw-acc-input");
  const hwSyncSourceSelect = document.getElementById("hw-sync-source-select");
  const hwChannelsList = document.getElementById("hw-channels-list");
  const hwLiveSyncBtn = document.getElementById("hw-live-sync-btn");
  const hwSyncNowBtn = document.getElementById("hw-sync-now-btn");
  const hwTorqueBtn = document.getElementById("hw-torque-btn");
  const hwCalibrateBtn = document.getElementById("hw-calibrate-btn");
  const hwReadBtn = document.getElementById("hw-read-btn");
  const hwErrorEl = document.getElementById("hw-error");

  let builtJointCount = -1;
  let sliderEls = [];
  const activeDrag = new Set();
  const inflight = new Map();
  const pendingValue = new Map();
  let lastFollow = true;
  let policyLoaded = false;
  let simUnstable = false;
  let loadedPolicies = [];
  let builtPolicySig = "";
  let actionButtonMap = new Map();
  let heldPolicyName = null;
  let holdHeartbeatId = null;
  let policyWs = null;
  let hwConnected = false;
  let hwLiveSync = true;
  let hwTorqueEnabled = true;
  let hwInitialized = false;
  let hwBusy = false;
  let builtHwSig = "";
  let hwChannelRows = [];

  function showPolicyError(msg) {
    if (!msg) {
      policyErrorEl.textContent = "";
      policyErrorEl.classList.remove("show");
      return;
    }
    policyErrorEl.textContent = msg;
    policyErrorEl.classList.add("show");
  }

  function showHwError(msg) {
    if (!msg) {
      hwErrorEl.textContent = "";
      hwErrorEl.classList.remove("show");
      return;
    }
    hwErrorEl.textContent = msg;
    hwErrorEl.classList.add("show");
  }

  function collectHwChannels() {
    return hwChannelRows.map((row) => ({
      joint_index: row.jointIndex,
      servo_id: Math.max(0, Math.min(252, parseInt(row.idInput.value, 10) || 0)),
      enabled: Boolean(row.enInput.checked),
      invert: Boolean(row.invInput.checked),
      offset_deg: Number.isFinite(parseFloat(row.offInput.value)) ? parseFloat(row.offInput.value) : 0.0,
    }));
  }

  async function postHwAction(url, payload) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payload !== undefined ? JSON.stringify(payload) : undefined,
      });
      const data = await res.json();
      if (!res.ok) {
        showHwError(data.detail || `Hardware request failed (${res.status}).`);
        return null;
      }
      showHwError("");
      renderState(data);
      return data;
    } catch (err) {
      showHwError(`Hardware request failed: ${err}`);
      return null;
    }
  }

  async function pushHwConfig(overrides = {}) {
    const speedVal = parseInt(hwSpeedInput.value, 10);
    const accVal = parseInt(hwAccInput.value, 10);
    const payload = {
      speed: Number.isFinite(speedVal) ? speedVal : 0,
      acc: Number.isFinite(accVal) ? accVal : 0,
      sync_source: hwSyncSourceSelect.value || "target",
      half_duplex_echo: Boolean(hwEchoCheckbox.checked),
      channels: collectHwChannels(),
      ...overrides,
    };
    return postHwAction("/api/hardware/config", payload);
  }

  function updateHwTransportUi() {
    const isEsp32 = (hwTransportSelect.value || "esp32_s3") === "esp32_s3";
    hwEchoWrap.style.display = isEsp32 ? "none" : "inline-flex";
    hwEsp32Hint.style.display = isEsp32 ? "inline" : "none";
  }

  async function refreshHardwarePorts() {
    try {
      const res = await fetch("/api/hardware/ports", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const ports = Array.isArray(data.ports) ? data.ports : [];
      const transport = hwTransportSelect.value || (data.hardware && data.hardware.transport) || "esp32_s3";
      const prevVal = hwPortSelect.value;
      const defaultPortForTransport =
        transport === "esp32_s3"
          ? ((data.defaults && data.defaults.esp32_port) || "")
          : ((data.defaults && data.defaults.usb_ttl_port) || "");
      const preferred =
        prevVal ||
        (data.hardware && data.hardware.port) ||
        defaultPortForTransport ||
        (data.defaults && data.defaults.port) ||
        "";

      hwPortSelect.innerHTML = "";
      if (ports.length === 0) {
        const opt = document.createElement("option");
        opt.value = preferred || "";
        opt.textContent = preferred ? `${preferred} (configured)` : "No serial ports detected";
        hwPortSelect.appendChild(opt);
      } else {
        let matched = false;
        for (const p of ports) {
          const opt = document.createElement("option");
          opt.value = p.device;
          const tag = p.is_esp32 ? " [ESP32]" : (p.is_usb ? " [USB]" : "");
          const desc = p.description && p.description !== "n/a" ? ` — ${p.description}` : "";
          opt.textContent = `${p.device}${tag}${desc}`;
          if (preferred && p.device === preferred) {
            opt.selected = true;
            matched = true;
          }
          hwPortSelect.appendChild(opt);
        }
        if (preferred && !matched) {
          const opt = document.createElement("option");
          opt.value = preferred;
          opt.textContent = `${preferred} (configured)`;
          opt.selected = true;
          hwPortSelect.insertBefore(opt, hwPortSelect.firstChild);
        }
      }

      if (!hwInitialized && data.hardware) {
        hwTransportSelect.value = data.hardware.transport || "esp32_s3";
        updateHwTransportUi();
        hwBaudSelect.value = String(data.hardware.baudrate || 1000000);
        hwEchoCheckbox.checked = Boolean(data.hardware.half_duplex_echo);
        hwSpeedInput.value = String(data.hardware.speed ?? 0);
        hwAccInput.value = String(data.hardware.acc ?? 0);
        hwSyncSourceSelect.value = data.hardware.sync_source || "target";
        hwInitialized = true;
      }
    } catch (_) {}
  }

  function buildHwChannelRows(channels) {
    hwChannelsList.innerHTML = "";
    hwChannelRows = [];
    if (!channels || channels.length === 0) {
      hwChannelsList.innerHTML = '<div class="empty-note" style="padding:4px">No joints to map.</div>';
      return;
    }
    for (const ch of channels) {
      const rowEl = document.createElement("div");
      rowEl.className = `hw-ch-row${ch.enabled ? "" : " disabled"}`;
      rowEl.innerHTML = `
        <input type="checkbox" class="hw-en" ${ch.enabled ? "checked" : ""} title="Select servo for connection" />
        <span class="hw-dot" title="Disconnected"></span>
        <div class="hw-ch-name">
          <span class="hw-ch-role"></span>
          <span class="hw-ch-joint"></span>
        </div>
        <div class="hw-ch-meta">
          <span>ID</span>
          <input type="number" class="hw-num id-input hw-id" min="0" max="252" value="${ch.servo_id}" title="ST3215 servo ID (0-252)" />
          <label class="stochastic-toggle" title="Invert servo direction">
            <input type="checkbox" class="hw-inv" ${ch.invert ? "checked" : ""} />
            <span>Inv</span>
          </label>
          <input type="number" class="hw-num off-input hw-off" min="-180" max="180" step="0.5" value="${ch.offset_deg}" title="Neutral pose offset from servo 0° (auto-loaded from URDF)" />
          <span>&deg;</span>
          <span class="hw-ch-step">--</span>
        </div>
      `;
      rowEl.querySelector(".hw-ch-role").textContent = ch.role;
      const jSpan = rowEl.querySelector(".hw-ch-joint");
      jSpan.textContent = ch.joint_label;
      jSpan.title = ch.joint_label;

      const enInput = rowEl.querySelector(".hw-en");
      const dotEl = rowEl.querySelector(".hw-dot");
      const idInput = rowEl.querySelector(".hw-id");
      const invInput = rowEl.querySelector(".hw-inv");
      const offInput = rowEl.querySelector(".hw-off");
      const stepEl = rowEl.querySelector(".hw-ch-step");

      const onChannelEdit = () => {
        rowEl.classList.toggle("disabled", !enInput.checked);
        if (hwConnected) pushHwConfig();
      };
      enInput.addEventListener("change", onChannelEdit);
      idInput.addEventListener("change", onChannelEdit);
      invInput.addEventListener("change", onChannelEdit);
      offInput.addEventListener("change", onChannelEdit);

      hwChannelsList.appendChild(rowEl);
      hwChannelRows.push({
        jointIndex: ch.joint_index,
        rowEl,
        enInput,
        dotEl,
        idInput,
        invInput,
        offInput,
        stepEl,
      });
    }
  }

  function renderHardware(hw) {
    if (!hw) return;
    hwConnected = Boolean(hw.connected);
    hwLiveSync = Boolean(hw.live_sync);
    hwTorqueEnabled = Boolean(hw.torque_enabled);

    const channels = Array.isArray(hw.channels) ? hw.channels : [];
    const sig = channels.map((c) => `${c.joint_index}:${c.joint_label}:${c.role}`).join("|");
    if (sig !== builtHwSig) {
      builtHwSig = sig;
      buildHwChannelRows(channels);
    }

    if (!hwInitialized) {
      hwTransportSelect.value = hw.transport || "esp32_s3";
      updateHwTransportUi();
      hwBaudSelect.value = String(hw.baudrate || 1000000);
      hwEchoCheckbox.checked = Boolean(hw.half_duplex_echo);
      hwSpeedInput.value = String(hw.speed ?? 0);
      hwAccInput.value = String(hw.acc ?? 0);
      hwSyncSourceSelect.value = hw.sync_source || "target";
      hwInitialized = true;
    }

    hwChipEl.classList.remove("ready", "running");
    if (hwConnected) {
      const ratio = `${hw.online_count}/${hw.enabled_count}`;
      const modeTag = hw.transport === "esp32_s3" ? "ESP32" : "USB";
      if (hwLiveSync) {
        hwChipEl.textContent = `LIVE · ${ratio}`;
        hwChipEl.classList.add("running");
      } else {
        hwChipEl.textContent = `PAUSED · ${ratio}`;
        hwChipEl.classList.add("ready");
      }
      hwPillEl.textContent = `${modeTag} ${ratio}`;
      hwPillEl.className = `pill ${hwLiveSync ? "policy" : "paused"}`;
      hwPillEl.style.display = "inline-block";
    } else {
      hwChipEl.textContent = hw.sdk_available ? "OFFLINE" : "NO SDK";
      hwPillEl.style.display = "none";
    }

    if (!hwBusy) {
      hwConnectBtn.disabled = !hw.sdk_available;
      hwConnectBtn.textContent = hwConnected ? "Disconnect" : "Connect Servos";
      hwConnectBtn.classList.toggle("danger", hwConnected);
      hwConnectBtn.classList.toggle("primary", !hwConnected);
    }

    hwTransportSelect.disabled = hwConnected || hwBusy;
    hwPortSelect.disabled = hwConnected || hwBusy;
    hwBaudSelect.disabled = hwConnected || hwBusy;
    hwRefreshPortsBtn.disabled = hwConnected || hwBusy;

    hwLiveSyncBtn.disabled = !hwConnected;
    hwLiveSyncBtn.textContent = `Live Sync: ${hwLiveSync ? "ON" : "OFF"}`;
    hwLiveSyncBtn.classList.toggle("active-toggle", hwConnected && hwLiveSync);

    hwSyncNowBtn.disabled = !hwConnected;

    hwTorqueBtn.disabled = !hwConnected;
    hwTorqueBtn.textContent = `Torque: ${hwTorqueEnabled ? "ON" : "OFF"}`;
    hwTorqueBtn.classList.toggle("warn", hwConnected && !hwTorqueEnabled);

    hwCalibrateBtn.disabled = !hwConnected;
    hwReadBtn.disabled = !hwConnected;

    if (hwConnected && hw.last_error) {
      showHwError(hw.last_error);
    }

    for (let i = 0; i < channels.length; i++) {
      const ch = channels[i];
      const row = hwChannelRows[i];
      if (!row) continue;

      row.dotEl.classList.remove("online", "offline");
      if (hwConnected && ch.enabled) {
        row.dotEl.classList.add(ch.online ? "online" : "offline");
        row.dotEl.title = ch.online
          ? `Online (model ${ch.model_number ?? "?"})`
          : (ch.error || "No response");
      } else {
        row.dotEl.title = ch.enabled ? "Disconnected" : "Disabled";
      }

      if (hwConnected && ch.enabled && ch.online) {
        if (ch.last_sent_steps != null) {
          row.stepEl.textContent = String(ch.last_sent_steps);
          row.stepEl.title = `Commanded step ${ch.last_sent_steps}`;
        } else if (ch.present_steps != null) {
          row.stepEl.textContent = String(ch.present_steps);
          row.stepEl.title = `Present step ${ch.present_steps} (${ch.present_deg ?? 0}°)`;
        } else {
          row.stepEl.textContent = "OK";
          row.stepEl.title = "Online";
        }
      } else {
        row.stepEl.textContent = "--";
        row.stepEl.title = "";
      }

      const jointUi = sliderEls[ch.joint_index];
      if (jointUi && jointUi.hwTag) {
        if (hwConnected && ch.enabled && ch.online) {
          const stp = ch.last_sent_steps != null ? ch.last_sent_steps : ch.present_steps;
          jointUi.hwTag.textContent = stp != null ? `ID ${ch.servo_id} · ${stp}` : `ID ${ch.servo_id}`;
          jointUi.hwTag.style.display = "inline-block";
        } else {
          jointUi.hwTag.style.display = "none";
        }
      }
    }
  }

  function connectPolicyWs() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/policy`;
    try {
      const ws = new WebSocket(wsUrl);
      policyWs = ws;
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "state" && msg.state) {
            renderState(msg.state);
          } else if (msg.type === "error" && msg.detail) {
            showPolicyError(msg.detail);
            heldPolicyName = null;
            clearHoldHeartbeat();
          }
        } catch (_) {}
      };
      ws.onclose = () => {
        if (policyWs === ws) policyWs = null;
        if (heldPolicyName !== null) {
          heldPolicyName = null;
          clearHoldHeartbeat();
        }
        setTimeout(connectPolicyWs, 1200);
      };
      ws.onerror = () => {
        try { ws.close(); } catch (_) {}
      };
    } catch (_) {}
  }

  function clearHoldHeartbeat() {
    if (holdHeartbeatId !== null) {
      clearInterval(holdHeartbeatId);
      holdHeartbeatId = null;
    }
  }

  async function sendHoldState(active, name = null) {
    if (policyWs && policyWs.readyState === WebSocket.OPEN) {
      policyWs.send(JSON.stringify({ type: "hold", active, name, resume_if_paused: true }));
      return;
    }
    const res = await fetch("/api/policy/hold", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        active,
        name,
        resume_if_paused: true,
        lease_seconds: active ? 1.5 : null,
      }),
    });
    if (res.ok) {
      renderState(await res.json());
    } else {
      try {
        const err = await res.json();
        showPolicyError(err.detail || "Failed to toggle policy.");
      } catch (_) {}
    }
  }

  function startPolicyHold(name = null) {
    if (!policyLoaded || simUnstable) return;
    const targetName = name || (loadedPolicies.find((p) => p.selected)?.name ?? loadedPolicies[0]?.name ?? null);
    if (!targetName) return;
    if (heldPolicyName === targetName) return;
    showPolicyError("");
    heldPolicyName = targetName;
    activeDrag.clear();
    for (const [pname, btn] of actionButtonMap.entries()) {
      btn.classList.toggle("holding", pname === targetName);
    }
    sendHoldState(true, targetName);
    clearHoldHeartbeat();
    holdHeartbeatId = setInterval(() => {
      if (heldPolicyName === null) {
        clearHoldHeartbeat();
        return;
      }
      if (!policyWs || policyWs.readyState !== WebSocket.OPEN) {
        sendHoldState(true, heldPolicyName);
      }
    }, 400);
  }

  function stopPolicyHold(name = null) {
    if (heldPolicyName === null) return;
    if (name !== null && heldPolicyName !== name) return;
    const releaseName = heldPolicyName;
    heldPolicyName = null;
    clearHoldHeartbeat();
    for (const btn of actionButtonMap.values()) {
      btn.classList.remove("holding");
    }
    sendHoldState(false, releaseName);
  }

  function wireHoldButton(btn, policyName) {
    btn.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || btn.disabled) return;
      e.preventDefault();
      try { btn.setPointerCapture(e.pointerId); } catch (_) {}
      startPolicyHold(policyName);
    });
    btn.addEventListener("pointerup", () => stopPolicyHold(policyName));
    btn.addEventListener("pointercancel", () => stopPolicyHold(policyName));
    btn.addEventListener("lostpointercapture", () => stopPolicyHold(policyName));
    btn.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  function buildPolicyButtons(policies) {
    policyActionsGrid.innerHTML = "";
    actionButtonMap = new Map();
    if (!policies || policies.length === 0) {
      policyActionsGrid.className = "policy-actions-grid single-action";
      const btn = document.createElement("button");
      btn.id = "hold-policy-btn";
      btn.className = "hold-btn";
      btn.disabled = true;
      btn.title = "Press and hold (or hold Space) to run closed-loop policy";
      btn.innerHTML = '<span id="hold-policy-label">Load a .pt Policy to Run</span><span class="kbd-hint">Space</span>';
      policyActionsGrid.appendChild(btn);
      return;
    }
    if (policies.length === 1) {
      const p = policies[0];
      policyActionsGrid.className = "policy-actions-grid single-action";
      const btn = document.createElement("button");
      btn.id = "hold-policy-btn";
      btn.className = "hold-btn";
      btn.dataset.policyName = p.name;
      btn.title = `Press and hold (or hold 1 / Space) to run '${p.name}'`;
      const baseText = p.name === "default" ? "Hold to Run Policy" : `Hold: ${p.name}`;
      btn.innerHTML = `<span class="action-btn-label">${baseText}</span><span class="kbd-hint">1 / Space</span>`;
      wireHoldButton(btn, p.name);
      policyActionsGrid.appendChild(btn);
      actionButtonMap.set(p.name, btn);
      return;
    }

    policyActionsGrid.className = "policy-actions-grid";
    for (const p of policies) {
      const btn = document.createElement("button");
      btn.className = "action-hold-btn";
      btn.dataset.policyName = p.name;
      const keyLabel = p.hotkey ? p.hotkey : "·";
      const hz = p.phase_clock_hz ? `${p.phase_clock_hz[0]}/${p.phase_clock_hz[1]}Hz` : "";
      const warnDot = p.warnings && p.warnings.length > 0 ? '<span class="action-warn-dot" title="Checkpoint warning">!</span>' : "";
      btn.title = `Hold to run '${p.name}' (${p.obs_mode}, ${hz})${p.hotkey ? ` — Hotkey: ${p.hotkey}` : ""}`;
      btn.innerHTML = `
        <div class="action-btn-top">
          <span class="action-btn-name"></span>
          <span class="kbd-hint">${keyLabel}</span>
        </div>
        <div class="action-btn-sub">${p.obs_mode}${hz ? " · " + hz : ""}${warnDot}</div>
      `;
      btn.querySelector(".action-btn-name").textContent = p.name;
      wireHoldButton(btn, p.name);
      policyActionsGrid.appendChild(btn);
      actionButtonMap.set(p.name, btn);
    }
  }

  async function postJson(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return null;
    return res.json();
  }

  function formatAngleOrPos(val, jointType, unit) {
    if (jointType === "hinge") {
      const deg = (val * 180) / Math.PI;
      return `${val >= 0 ? "+" : ""}${val.toFixed(2)} rad (${deg >= 0 ? "+" : ""}${deg.toFixed(0)}°)`;
    }
    if (jointType === "slide") {
      return `${val >= 0 ? "+" : ""}${val.toFixed(3)} m`;
    }
    return `${val >= 0 ? "+" : ""}${val.toFixed(2)}${unit ? " " + unit : ""}`;
  }

  function sendJointTarget(index, value) {
    pendingValue.set(index, value);
    if (inflight.get(index)) return;
    const flush = async () => {
      if (!pendingValue.has(index)) {
        inflight.set(index, false);
        return;
      }
      inflight.set(index, true);
      const nextVal = pendingValue.get(index);
      pendingValue.delete(index);
      try {
        await postJson("/api/joints", { index, value: nextVal });
      } finally {
        if (pendingValue.has(index)) {
          flush();
        } else {
          inflight.set(index, false);
        }
      }
    };
    flush();
  }

  function buildJointCards(joints) {
    jointsListEl.innerHTML = "";
    sliderEls = [];
    if (!joints || joints.length === 0) {
      jointsListEl.innerHTML = '<div class="empty-note">This object has no actuated joints.</div>';
      builtJointCount = 0;
      return;
    }
    jointsHeadingEl.textContent = `Actuated Joints (${joints.length})`;

    for (const j of joints) {
      const card = document.createElement("div");
      card.className = "joint-card";
      const step = Math.max(0.001, Number(((j.ctrl_high - j.ctrl_low) / 400).toFixed(4)));

      card.innerHTML = `
        <div class="joint-top">
          <span class="joint-name" title="${j.label}">${j.label}</span>
          <div class="joint-meta">
            <span class="hw-joint-tag" style="display:none"></span>
            <span class="tag">${j.joint_type}</span>
            <button class="mini-btn" data-neutral="${j.neutral}" title="Reset joint to neutral">0</button>
          </div>
        </div>
        <div class="slider-row">
          <input type="range" min="${j.ctrl_low}" max="${j.ctrl_high}" step="${step}" value="${j.target}" />
        </div>
        <div class="bounds-row">
          <span>${j.ctrl_low.toFixed(2)} ${j.unit}</span>
          <span class="tgt-label">${formatAngleOrPos(j.target, j.joint_type, j.unit)}</span>
          <span>${j.ctrl_high.toFixed(2)} ${j.unit}</span>
        </div>
        <div class="readouts">
          <div class="readout-box"><span class="k">pos</span><span class="pos-val">0.00</span></div>
          <div class="readout-box"><span class="k">vel</span><span class="vel-val">0.00</span></div>
        </div>
        <div class="tq-row">
          <span style="color:var(--muted)">torque</span>
          <span>
            <span class="sat-badge">SAT</span>
            <span class="tq-val">0.00 ${j.torque_unit}</span>
          </span>
        </div>
        <div class="tq-bar-track"><div class="tq-bar-fill"></div></div>
      `;

      const range = card.querySelector('input[type="range"]');
      const tgtLabel = card.querySelector(".tgt-label");
      const posVal = card.querySelector(".pos-val");
      const velVal = card.querySelector(".vel-val");
      const tqVal = card.querySelector(".tq-val");
      const satBadge = card.querySelector(".sat-badge");
      const tqFill = card.querySelector(".tq-bar-fill");
      const zeroBtn = card.querySelector("button[data-neutral]");
      const hwTag = card.querySelector(".hw-joint-tag");

      range.addEventListener("pointerdown", () => activeDrag.add(j.index));
      const release = () => activeDrag.delete(j.index);
      range.addEventListener("pointerup", release);
      range.addEventListener("pointercancel", release);
      range.addEventListener("blur", release);

      range.addEventListener("input", () => {
        const val = parseFloat(range.value);
        tgtLabel.textContent = formatAngleOrPos(val, j.joint_type, j.unit);
        sendJointTarget(j.index, val);
      });

      const snapNeutral = () => {
        range.value = String(j.neutral);
        tgtLabel.textContent = formatAngleOrPos(j.neutral, j.joint_type, j.unit);
        sendJointTarget(j.index, j.neutral);
      };
      range.addEventListener("dblclick", snapNeutral);
      zeroBtn.addEventListener("click", snapNeutral);

      jointsListEl.appendChild(card);
      sliderEls.push({ spec: j, range, tgtLabel, posVal, velVal, tqVal, satBadge, tqFill, hwTag });
    }
    builtJointCount = joints.length;
  }

  function renderState(state) {
    if (!state) return;
    const label = state.action ? `${state.object_name} · ${state.action}` : state.object_name;
    objBadgeEl.textContent = label;
    objCaptionEl.textContent = state.caption || state.display_name || "";
    document.title = `ItWalks Playground — ${label}`;

    if (state.servo) {
      servoPillEl.textContent = state.servo;
      servoPillEl.style.display = "inline-block";
    }
    timePillEl.textContent = `t = ${state.sim_time.toFixed(2)}s`;

    statusPillEl.classList.remove("live", "policy", "paused", "unstable");
    const pol = state.policy || null;
    const idleInfo = state.idle || null;
    const idleReturning = Boolean(idleInfo && idleInfo.returning);
    loadedPolicies = Array.isArray(state.policies) ? state.policies : [];
    policyLoaded = Boolean(pol && pol.loaded);
    simUnstable = Boolean(state.unstable);
    const polActive = Boolean(pol && pol.active);
    const activeName = pol && pol.active_name ? pol.active_name : null;
    if (!polActive && heldPolicyName !== null && simUnstable) {
      heldPolicyName = null;
      clearHoldHeartbeat();
    }

    if (state.unstable) {
      statusPillEl.textContent = "UNSTABLE (RESET)";
      statusPillEl.classList.add("unstable");
    } else if (polActive) {
      statusPillEl.textContent = activeName ? `POLICY · ${activeName}` : "POLICY";
      statusPillEl.classList.add("policy");
    } else if (state.paused) {
      statusPillEl.textContent = "PAUSED";
      statusPillEl.classList.add("paused");
    } else if (idleReturning) {
      statusPillEl.textContent = "LIVE · IDLE";
      statusPillEl.classList.add("live");
    } else {
      statusPillEl.textContent = "LIVE";
      statusPillEl.classList.add("live");
    }

    // Policy panel state
    const policySig = loadedPolicies
      .map((p) => `${p.name}|${p.hotkey}|${p.obs_mode}|${(p.phase_clock_hz || []).join(",")}|${(p.warnings || []).length}`)
      .join(";");
    if (policySig !== builtPolicySig) {
      builtPolicySig = policySig;
      buildPolicyButtons(loadedPolicies);
    }

    policyChipEl.classList.remove("ready", "running");
    if (polActive) {
      const nameTag = activeName && loadedPolicies.length > 1 ? `${activeName} · ` : "";
      policyChipEl.textContent = `RUNNING · ${nameTag}${pol.phase_time.toFixed(1)}s`;
      policyChipEl.classList.add("running");
    } else if (idleReturning) {
      policyChipEl.textContent = "IDLE…";
      policyChipEl.classList.add("ready");
    } else if (policyLoaded) {
      policyChipEl.textContent = loadedPolicies.length > 1 ? `${loadedPolicies.length} READY` : "READY";
      policyChipEl.classList.add("ready");
    } else {
      policyChipEl.textContent = "NONE";
    }
    if (idleInfo) {
      autoIdleCheckbox.checked = Boolean(idleInfo.auto_return);
    }

    unloadPolicyBtn.style.display = policyLoaded ? "inline-block" : "none";
    if (policyLoaded && pol) {
      policyPathEl.textContent = pol.path || pol.label || "loaded.pt";
      policyPathEl.title = pol.path || pol.label || "";
      policyBadgesEl.style.display = "flex";
      const hz = pol.phase_clock_hz ? `${pol.phase_clock_hz[0]}/${pol.phase_clock_hz[1]} Hz` : "";
      const dist = pol.mean_distance != null ? `${pol.mean_distance >= 0 ? "+" : ""}${pol.mean_distance.toFixed(2)}m` : "";
      const tags = [pol.name, pol.obs_mode, hz, dist].filter(Boolean);
      policyTagsEl.innerHTML = tags.map((t) => `<span class="tag">${t}</span>`).join("");
      stochasticCheckbox.checked = Boolean(pol.stochastic);
    } else {
      policyPathEl.textContent = "No policy loaded — choose a .pt file or pass --checkpoint / --policy.";
      policyPathEl.title = "";
      policyBadgesEl.style.display = "none";
      policyTagsEl.innerHTML = "";
      stochasticCheckbox.checked = Boolean(pol && pol.stochastic);
    }

    const allWarns = [];
    if (loadedPolicies.length > 1) {
      for (const p of loadedPolicies) {
        for (const w of (p.warnings || [])) {
          allWarns.push(`[${p.name}] ${w}`);
        }
      }
    } else if (pol && Array.isArray(pol.warnings)) {
      allWarns.push(...pol.warnings);
    }
    if (allWarns.length > 0) {
      policyWarningsEl.textContent = allWarns.join("\n");
      policyWarningsEl.classList.add("show");
    } else {
      policyWarningsEl.textContent = "";
      policyWarningsEl.classList.remove("show");
    }

    for (const p of loadedPolicies) {
      const btn = actionButtonMap.get(p.name);
      if (!btn) continue;
      btn.disabled = simUnstable;
      const isThisHeld = (polActive && activeName === p.name) || heldPolicyName === p.name;
      btn.classList.toggle("holding", isThisHeld);
      btn.classList.toggle("selected", Boolean(p.selected));
      if (loadedPolicies.length === 1) {
        const lbl = btn.querySelector(".action-btn-label");
        if (lbl) {
          if (simUnstable) {
            lbl.textContent = "Reset Object Required";
          } else if (isThisHeld) {
            lbl.textContent = "Running Policy… (Release to Hold)";
          } else {
            lbl.textContent = p.name === "default" ? "Hold to Run Policy" : `Hold: ${p.name}`;
          }
        }
      }
    }
    jointsListEl.classList.toggle("policy-driven", polActive);

    pauseBtn.textContent = state.paused ? "Resume" : "Pause";
    pauseBtn.classList.toggle("warn", state.paused);
    stepBtn.disabled = !state.paused || state.unstable;

    lastFollow = Boolean(state.camera && state.camera.follow);
    followBtn.textContent = `Follow: ${lastFollow ? "ON" : "OFF"}`;
    followBtn.classList.toggle("active-toggle", lastFollow);

    const bp = state.base_pos || [0, 0, 0];
    baseTelemetryEl.textContent =
      `dx: ${state.distance_x >= 0 ? "+" : ""}${state.distance_x.toFixed(2)}m · ` +
      `z: ${bp[2].toFixed(2)}m · upright: ${state.upright.toFixed(2)}`;

    if (builtJointCount !== (state.joints ? state.joints.length : 0)) {
      buildJointCards(state.joints || []);
    }

    for (const j of state.joints || []) {
      const ui = sliderEls[j.index];
      if (!ui) continue;
      if (!activeDrag.has(j.index)) {
        ui.range.value = String(j.target);
        ui.tgtLabel.textContent = formatAngleOrPos(j.target, j.joint_type, j.unit);
      }
      ui.posVal.textContent = j.joint_type === "hinge"
        ? `${j.position >= 0 ? "+" : ""}${j.position.toFixed(2)}r`
        : `${j.position >= 0 ? "+" : ""}${j.position.toFixed(3)}m`;
      ui.velVal.textContent = `${j.velocity >= 0 ? "+" : ""}${j.velocity.toFixed(2)}`;

      const limStr = j.torque_limit ? ` / ${j.torque_limit.toFixed(2)}` : "";
      ui.tqVal.textContent = `${j.torque >= 0 ? "+" : ""}${j.torque.toFixed(2)}${limStr} ${j.torque_unit}`;
      ui.satBadge.classList.toggle("on", Boolean(j.saturated));

      const util = j.utilization != null ? j.utilization : Math.min(1.0, Math.abs(j.torque) / 2.0);
      const pct = Math.min(100, Math.max(0, util * 100));
      ui.tqFill.style.width = `${pct.toFixed(1)}%`;
      if (j.saturated || util >= 0.9) {
        ui.tqFill.style.backgroundColor = "var(--red)";
      } else if (util >= 0.55) {
        ui.tqFill.style.backgroundColor = "var(--amber)";
      } else {
        ui.tqFill.style.backgroundColor = "var(--green)";
      }
    }

    if (state.hardware) {
      renderHardware(state.hardware);
    }
  }

  // Policy upload / unload / mode / hold-to-run controls
  loadPolicyBtn.addEventListener("click", () => {
    policyFileInput.value = "";
    policyFileInput.click();
  });
  policyFileInput.addEventListener("change", async () => {
    const file = policyFileInput.files && policyFileInput.files[0];
    if (!file) return;
    showPolicyError("");
    const form = new FormData();
    form.append("file", file, file.name);
    try {
      const res = await fetch("/api/policy/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        showPolicyError(data.detail || "Failed to load .pt checkpoint.");
        return;
      }
      renderState(data);
    } catch (err) {
      showPolicyError(`Upload failed: ${err}`);
    }
  });
  unloadPolicyBtn.addEventListener("click", async () => {
    stopPolicyHold();
    showPolicyError("");
    renderState(await postJson("/api/policy/unload", {}));
  });
  idlePoseBtn.addEventListener("click", async () => {
    stopPolicyHold();
    renderState(await postJson("/api/control", { action: "idle" }));
  });
  autoIdleCheckbox.addEventListener("change", async () => {
    renderState(await postJson("/api/policy/idle", { auto_return: autoIdleCheckbox.checked }));
  });
  stochasticCheckbox.addEventListener("change", async () => {
    renderState(await postJson("/api/policy/mode", { stochastic: stochasticCheckbox.checked }));
  });

  // ST3215-HS USB-TTL hardware controls
  hwToggleBtn.addEventListener("click", () => {
    const collapsed = hwBodyEl.classList.toggle("collapsed");
    hwToggleBtn.textContent = collapsed ? "Show" : "Hide";
  });
  hwTransportSelect.addEventListener("change", () => {
    updateHwTransportUi();
    refreshHardwarePorts();
  });
  hwRefreshPortsBtn.addEventListener("click", () => {
    refreshHardwarePorts();
  });
  hwConnectBtn.addEventListener("click", async () => {
    if (hwBusy) return;
    hwBusy = true;
    showHwError("");
    try {
      if (hwConnected) {
        hwConnectBtn.disabled = true;
        hwConnectBtn.textContent = "Disconnecting…";
        await postHwAction("/api/hardware/disconnect", { disable_torque: false });
      } else {
        const port = hwPortSelect.value;
        if (!port) {
          showHwError("Select a serial port first (click refresh if just plugged in).");
          return;
        }
        hwConnectBtn.disabled = true;
        hwConnectBtn.textContent = "Connecting…";
        const speedVal = parseInt(hwSpeedInput.value, 10);
        const accVal = parseInt(hwAccInput.value, 10);
        await postHwAction("/api/hardware/connect", {
          port,
          transport: hwTransportSelect.value || "esp32_s3",
          baudrate: parseInt(hwBaudSelect.value, 10) || 1000000,
          half_duplex_echo: Boolean(hwEchoCheckbox.checked),
          speed: Number.isFinite(speedVal) ? speedVal : 0,
          acc: Number.isFinite(accVal) ? accVal : 0,
          sync_source: hwSyncSourceSelect.value || "target",
          live_sync: true,
          channels: collectHwChannels(),
        });
      }
    } finally {
      hwBusy = false;
      hwConnectBtn.disabled = false;
      hwConnectBtn.textContent = hwConnected ? "Disconnect" : "Connect Servos";
      hwConnectBtn.classList.toggle("danger", hwConnected);
      hwConnectBtn.classList.toggle("primary", !hwConnected);
    }
  });
  hwEchoCheckbox.addEventListener("change", () => {
    if (hwConnected) pushHwConfig();
  });
  hwSpeedInput.addEventListener("change", () => {
    if (hwConnected) pushHwConfig();
  });
  hwAccInput.addEventListener("change", () => {
    if (hwConnected) pushHwConfig();
  });
  hwSyncSourceSelect.addEventListener("change", () => {
    if (hwConnected) pushHwConfig();
  });
  hwLiveSyncBtn.addEventListener("click", () => {
    if (!hwConnected) return;
    pushHwConfig({ live_sync: !hwLiveSync });
  });
  hwSyncNowBtn.addEventListener("click", () => {
    if (!hwConnected) return;
    postHwAction("/api/hardware/sync");
  });
  hwTorqueBtn.addEventListener("click", () => {
    if (!hwConnected) return;
    postHwAction("/api/hardware/torque", { enabled: !hwTorqueEnabled });
  });
  hwCalibrateBtn.addEventListener("click", async () => {
    if (!hwConnected) return;
    const data = await postHwAction("/api/hardware/calibrate");
    if (data && data.hardware && Array.isArray(data.hardware.channels)) {
      for (let i = 0; i < data.hardware.channels.length; i++) {
        const row = hwChannelRows[i];
        if (row) row.offInput.value = String(data.hardware.channels[i].offset_deg);
      }
    }
  });
  hwReadBtn.addEventListener("click", () => {
    if (!hwConnected) return;
    postHwAction("/api/hardware/read");
  });

  window.addEventListener("blur", () => stopPolicyHold());
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopPolicyHold();
  });

  // Control buttons
  document.getElementById("reset-btn").addEventListener("click", async () => {
    stopPolicyHold();
    renderState(await postJson("/api/control", { action: "reset" }));
  });
  document.getElementById("zero-btn").addEventListener("click", async () => {
    stopPolicyHold();
    renderState(await postJson("/api/control", { action: "zero" }));
  });
  pauseBtn.addEventListener("click", async () => {
    renderState(await postJson("/api/control", { action: "toggle_pause" }));
  });
  stepBtn.addEventListener("click", async () => {
    renderState(await postJson("/api/control", { action: "step" }));
  });

  // Camera buttons
  document.querySelectorAll("button[data-preset]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      renderState(await postJson("/api/camera", { preset: btn.dataset.preset }));
    });
  });
  document.getElementById("zoom-in-btn").addEventListener("click", async () => {
    renderState(await postJson("/api/camera", { zoom_factor: 0.85 }));
  });
  document.getElementById("zoom-out-btn").addEventListener("click", async () => {
    renderState(await postJson("/api/camera", { zoom_factor: 1.18 }));
  });
  followBtn.addEventListener("click", async () => {
    renderState(await postJson("/api/camera", { follow: !lastFollow }));
  });

  // Mouse orbit & scroll zoom on viewport
  let orbiting = false;
  let lastX = 0;
  let lastY = 0;
  let pendingAz = 0;
  let pendingEl = 0;
  let camInflight = false;

  async function flushCameraDrag() {
    if (camInflight || (pendingAz === 0 && pendingEl === 0)) return;
    camInflight = true;
    const da = pendingAz;
    const de = pendingEl;
    pendingAz = 0;
    pendingEl = 0;
    try {
      await postJson("/api/camera", { delta_azimuth: da, delta_elevation: de });
    } finally {
      camInflight = false;
      if (pendingAz !== 0 || pendingEl !== 0) flushCameraDrag();
    }
  }

  canvasWrap.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    orbiting = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvasWrap.classList.add("dragging");
    canvasWrap.setPointerCapture(e.pointerId);
  });
  canvasWrap.addEventListener("pointermove", (e) => {
    if (!orbiting) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    pendingAz -= dx * 0.45;
    pendingEl -= dy * 0.35;
    flushCameraDrag();
  });
  const stopOrbit = () => {
    orbiting = false;
    canvasWrap.classList.remove("dragging");
  };
  canvasWrap.addEventListener("pointerup", stopOrbit);
  canvasWrap.addEventListener("pointercancel", stopOrbit);
  canvasWrap.addEventListener("dblclick", async () => {
    renderState(await postJson("/api/camera", { preset: "3/4" }));
  });
  canvasWrap.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 1.1 : 0.91;
    postJson("/api/camera", { zoom_factor: factor });
  }, { passive: false });

  // Keyboard shortcuts
  function digitHotkeyIndex(code) {
    if (code && code.startsWith("Digit") && code.length === 6) {
      const n = Number(code[5]);
      if (n >= 1 && n <= 9) return n - 1;
    }
    return -1;
  }

  window.addEventListener("keydown", async (e) => {
    const tag = e.target ? e.target.tagName : "";
    const isTextInput =
      tag === "TEXTAREA" ||
      tag === "SELECT" ||
      (tag === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox");
    if (isTextInput) return;

    if (e.code === "Space") {
      e.preventDefault();
      if (!e.repeat) startPolicyHold();
      return;
    }
    const dIdx = digitHotkeyIndex(e.code);
    if (dIdx >= 0 && !e.ctrlKey && !e.metaKey && !e.altKey) {
      if (e.shiftKey) {
        if (dIdx < 5) {
          e.preventDefault();
          const presets = ["3/4", "front", "side", "back", "top"];
          renderState(await postJson("/api/camera", { preset: presets[dIdx] }));
        }
        return;
      }
      if (dIdx < loadedPolicies.length) {
        e.preventDefault();
        if (!e.repeat) startPolicyHold(loadedPolicies[dIdx].name);
        return;
      }
    }
    if (tag === "INPUT") return;

    if (e.key === "p" || e.key === "P") {
      renderState(await postJson("/api/control", { action: "toggle_pause" }));
    } else if (e.key === "r" || e.key === "R") {
      stopPolicyHold();
      renderState(await postJson("/api/control", { action: "reset" }));
    } else if (e.key === "z" || e.key === "Z") {
      stopPolicyHold();
      renderState(await postJson("/api/control", { action: "zero" }));
    } else if (e.key === "i" || e.key === "I") {
      stopPolicyHold();
      renderState(await postJson("/api/control", { action: "idle" }));
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space") {
      e.preventDefault();
      stopPolicyHold();
      return;
    }
    const dIdx = digitHotkeyIndex(e.code);
    if (dIdx >= 0 && dIdx < loadedPolicies.length) {
      stopPolicyHold(loadedPolicies[dIdx].name);
    }
  });

  // Attach live MJPEG stream and policy WebSocket after initial page load so tab spinners finish cleanly.
  window.addEventListener("load", () => {
    const streamEl = document.getElementById("stream");
    if (streamEl) streamEl.src = "/stream.mjpg";
    connectPolicyWs();
    refreshHardwarePorts();
  });

  // Periodic telemetry polling
  async function poll() {
    try {
      const res = await fetch("/api/state", { cache: "no-store" });
      if (res.ok) renderState(await res.json());
    } catch (_) {}
    setTimeout(poll, 80);
  }
  poll();
})();
</script>
</body>
</html>
"""
