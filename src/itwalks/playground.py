"""Interactive local web-based MuJoCo playground with dynamic joint sliders.

Launches a lightweight stdlib HTTP server serving a self-contained web UI and live
MJPEG stream of any registered ItWalks object. Running MuJoCo offscreen on a single
owner thread avoids macOS ``mjpython`` main-thread viewer constraints while remaining
cross-platform on macOS, Linux, and Windows.
"""

from __future__ import annotations

import io
import json
import math
import threading
import time
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any, Literal, Self
from urllib.parse import urlparse

import mujoco
import numpy as np
from PIL import Image

from itwalks.env import ItWalksEnv
from itwalks.scene_builder import (
    extract_actuator_labels,
    extract_ctrlrange,
    set_neutral_actuator_ctrl,
)
from itwalks.servo import (
    JointActuatorBinding,
    ServoSpec,
    is_actuator_saturated,
    resolve_joint_actuators,
    resolve_servo_spec,
)

DEFAULT_PLAYGROUND_HOST = "127.0.0.1"
DEFAULT_PLAYGROUND_PORT = 8765
DEFAULT_PLAYGROUND_WIDTH = 960
DEFAULT_PLAYGROUND_HEIGHT = 600
DEFAULT_PLAYGROUND_FPS = 30
DEFAULT_JPEG_QUALITY = 82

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
    ) -> None:
        if width < 64 or height < 64:
            raise ValueError(f"Viewport size must be at least 64x64; got {width}x{height}.")
        if fps < 1 or fps > 120:
            raise ValueError(f"fps must be between 1 and 120; got {fps}.")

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
        self._targets = np.array([spec.neutral for spec in self.joint_specs], dtype=np.float64)
        self._paused: bool = False
        self._unstable: bool = False
        self._step_count: int = 0
        self._closed: bool = False

        self.reset(seed=self.seed)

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

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def targets(self) -> np.ndarray:
        with self._lock:
            return self._targets.copy()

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
            self._sync_camera_to_env(snap_lookat=True)
            return self.get_state()

    def zero_joints(self) -> dict[str, Any]:
        """Reset all joint slider targets to their clamped neutral (0.0) values."""
        with self._lock:
            for spec in self.joint_specs:
                self._targets[spec.index] = spec.neutral
            if len(self.env.obj_slice.actuator_ids) > 0:
                self.env.data.ctrl[self.env.obj_slice.actuator_ids] = self._targets
                mujoco.mj_forward(self.env.model, self.env.data)
            return self.get_state()

    def set_target(self, index: int, value: float) -> dict[str, Any]:
        """Update a single joint's control target, clamping to ``[ctrl_low, ctrl_high]``."""
        with self._lock:
            if index < 0 or index >= len(self.joint_specs):
                raise IndexError(
                    f"Joint index {index} out of range (0..{len(self.joint_specs) - 1})."
                )
            spec = self.joint_specs[index]
            clamped = clamp_ctrl(value, spec.ctrl_low, spec.ctrl_high)
            self._targets[index] = clamped
            self.env.data.ctrl[spec.actuator_id] = clamped
            return self.get_state()

    def set_targets(self, targets: list[float] | np.ndarray) -> dict[str, Any]:
        """Replace all joint control targets in one atomic update."""
        with self._lock:
            if len(targets) != len(self.joint_specs):
                raise ValueError(
                    f"Expected {len(self.joint_specs)} joint targets, got {len(targets)}."
                )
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

        Returns ``True`` when physics advanced, ``False`` if paused or unstable.
        """
        with self._lock:
            if self._closed or self._unstable:
                return False
            if self._paused and not force:
                return False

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
                return False

            self._step_count += 1
            self._sync_camera_to_env(snap_lookat=False)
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
                "joints": joints_payload,
            }

    def close(self) -> None:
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


def _make_handler(
    session: PlaygroundSession,
    hub: _FrameHub,
) -> type[BaseHTTPRequestHandler]:
    class PlaygroundRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Silence per-request access spam in the user's terminal.
            return

        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if length < 0 or length > 1_048_576:
                raise ValueError("Request body size out of bounds.")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON payload: {exc}") from exc
            if not isinstance(parsed, dict):
                raise TypeError("JSON request body must be an object.")
            return parsed

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = _PLAYGROUND_HTML.encode("utf-8")
                self.send_response(int(HTTPStatus.OK))
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/state":
                self._send_json(session.get_state())
                return

            if path == "/frame.jpg":
                frame = hub.latest()
                if frame is None:
                    self._send_json({"error": "No frame rendered yet."}, HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self.send_response(int(HTTPStatus.OK))
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(frame)))
                self.end_headers()
                self.wfile.write(frame)
                return

            if path == "/stream.mjpg":
                self.send_response(int(HTTPStatus.OK))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        frame, seq, closed = hub.wait_next(last_seq, timeout=0.5)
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
                        self.wfile.write(header)
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json_body()
            except (TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/api/joints":
                    if "targets" in body:
                        targets = body["targets"]
                        if not isinstance(targets, list):
                            raise ValueError("'targets' must be a list of numbers.")
                        state = session.set_targets(targets)
                    elif "normalized" in body:
                        norm = body["normalized"]
                        if not isinstance(norm, list):
                            raise ValueError("'normalized' must be a list of numbers.")
                        state = session.set_normalized_targets(norm)
                    elif "index" in body and "value" in body:
                        state = session.set_target(int(body["index"]), float(body["value"]))
                    else:
                        raise ValueError(
                            "Provide either {'index', 'value'}, {'targets': [...]}, or {'normalized': [...]}."
                        )
                    self._send_json(state)
                    return

                if path == "/api/control":
                    action_name = str(body.get("action", "")).strip().lower()
                    if action_name == "reset":
                        seed_val = body.get("seed")
                        state = session.reset(seed=int(seed_val) if seed_val is not None else None)
                    elif action_name == "zero":
                        state = session.zero_joints()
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
                            "Expected reset, zero, pause, resume, toggle_pause, or step."
                        )
                    self._send_json(state)
                    return

                if path == "/api/camera":
                    state = session.update_camera(
                        preset=body.get("preset"),
                        azimuth=body.get("azimuth"),
                        elevation=body.get("elevation"),
                        distance=body.get("distance"),
                        delta_azimuth=body.get("delta_azimuth"),
                        delta_elevation=body.get("delta_elevation"),
                        zoom_factor=body.get("zoom_factor"),
                        follow=body.get("follow"),
                    )
                    self._send_json(state)
                    return

                self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)
            except (IndexError, TypeError, ValueError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    return PlaygroundRequestHandler


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class PlaygroundServer:
    """Manages the HTTP server lifecycle paired with a ``PlaygroundSession``."""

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
        handler_cls = _make_handler(session, self.hub)
        self._httpd = _QuietThreadingHTTPServer((host, int(port)), handler_cls)
        bound_host, bound_port = self._httpd.server_address[:2]
        self.host = str(bound_host)
        self.port = int(bound_port)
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
        """Start serving HTTP requests in a background daemon thread."""
        if self._thread is not None:
            return self
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="itwalks-playground-http",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Shut down the HTTP server and wake any active MJPEG stream handlers."""
        self.hub.close()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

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


_PLAYGROUND_HTML = """<!doctype html>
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
  }
  .sandbox-actions {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
    padding: 14px;
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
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
    flex: 1;
    overflow-y: auto;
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
          <button data-preset="3/4" title="Shortcut: 1">3/4</button>
          <button data-preset="front" title="Shortcut: 2">Front</button>
          <button data-preset="side" title="Shortcut: 3">Side</button>
          <button data-preset="back" title="Shortcut: 4">Back</button>
          <button data-preset="top" title="Shortcut: 5">Top</button>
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
        <button id="pause-btn" title="Shortcut: Space">Pause</button>
        <button id="step-btn" disabled title="Advance 1 control step while paused">Step +1</button>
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

  let builtJointCount = -1;
  let sliderEls = [];
  const activeDrag = new Set();
  const inflight = new Map();
  const pendingValue = new Map();
  let lastFollow = true;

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
      sliderEls.push({ spec: j, range, tgtLabel, posVal, velVal, tqVal, satBadge, tqFill });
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

    statusPillEl.classList.remove("live", "paused", "unstable");
    if (state.unstable) {
      statusPillEl.textContent = "UNSTABLE (RESET)";
      statusPillEl.classList.add("unstable");
    } else if (state.paused) {
      statusPillEl.textContent = "PAUSED";
      statusPillEl.classList.add("paused");
    } else {
      statusPillEl.textContent = "LIVE";
      statusPillEl.classList.add("live");
    }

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
  }

  // Control buttons
  document.getElementById("reset-btn").addEventListener("click", async () => {
    renderState(await postJson("/api/control", { action: "reset" }));
  });
  document.getElementById("zero-btn").addEventListener("click", async () => {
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
  window.addEventListener("keydown", async (e) => {
    if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) {
      if (e.code === "Space") {
        e.preventDefault();
        renderState(await postJson("/api/control", { action: "toggle_pause" }));
      }
      return;
    }
    if (e.code === "Space") {
      e.preventDefault();
      renderState(await postJson("/api/control", { action: "toggle_pause" }));
    } else if (e.key === "r" || e.key === "R") {
      renderState(await postJson("/api/control", { action: "reset" }));
    } else if (e.key === "z" || e.key === "Z") {
      renderState(await postJson("/api/control", { action: "zero" }));
    } else if (e.key >= "1" && e.key <= "5") {
      const presets = ["3/4", "front", "side", "back", "top"];
      renderState(await postJson("/api/camera", { preset: presets[Number(e.key) - 1] }));
    }
  });

  // Attach live MJPEG stream after initial page load so browser tab spinners finish cleanly.
  window.addEventListener("load", () => {
    const streamEl = document.getElementById("stream");
    if (streamEl) streamEl.src = "/stream.mjpg";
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
