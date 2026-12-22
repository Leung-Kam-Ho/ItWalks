"""Object specification and auto-discovery registry for ItWalks."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

ObsMode = Literal["full", "imu", "servo_only"]
VALID_OBS_MODES: tuple[ObsMode, ...] = ("full", "imu", "servo_only")
DEFAULT_PHASE_CLOCK_HZ: tuple[float, float] = (1.0, 2.5)


def validate_obs_mode(obs_mode: str) -> ObsMode:
    """Validate an observation mode string and return it typed as ObsMode."""
    if obs_mode not in VALID_OBS_MODES:
        raise ValueError(
            f"Unsupported obs_mode '{obs_mode}'. Expected one of: {', '.join(VALID_OBS_MODES)}."
        )
    return obs_mode  # type: ignore[return-value]


def validate_phase_clock_hz(phase_clock_hz: Iterable[float]) -> tuple[float, float]:
    """Validate a 2-element phase clock frequency pair in Hz and return ``(f1, f2)``."""
    if isinstance(phase_clock_hz, (str, bytes, Mapping)):
        raise TypeError(
            "phase_clock_hz must be a 2-element sequence of finite positive numbers, "
            f"got {phase_clock_hz!r}."
        )
    try:
        items = list(phase_clock_hz)
    except TypeError as exc:
        raise TypeError(
            "phase_clock_hz must be a 2-element sequence of finite positive numbers, "
            f"got {phase_clock_hz!r}."
        ) from exc

    if len(items) != 2:
        raise ValueError(
            f"phase_clock_hz must have exactly 2 frequencies, got {len(items)}: {items!r}."
        )

    parsed: list[float] = []
    for idx, raw in enumerate(items):
        if isinstance(raw, bool):
            raise TypeError(
                f"phase_clock_hz[{idx}] must be a finite positive number, got {raw!r}."
            )
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(
                f"phase_clock_hz[{idx}] must be a finite positive frequency in Hz (> 0), "
                f"got {raw!r}."
            )
        parsed.append(val)
    return (parsed[0], parsed[1])


@dataclass
class ActuatorConfig:
    """Configuration for a MuJoCo actuator attached to a URDF or MJCF joint."""

    joint: str
    type: Literal["position", "motor", "velocity"] = "position"
    kp: float = 40.0
    kv: float = 2.0
    gear: float = 1.0
    forcerange: tuple[float, float] = (-25.0, 25.0)
    ctrlrange: tuple[float, float] | None = None
    joint_range: tuple[float, float] | None = None


@dataclass
class ObjectSpec:
    """Metadata and simulation configuration for a trainable non-walking object."""

    name: str
    display_name: str
    caption: str
    format: Literal["urdf", "mjcf"]
    model_path: Path | None = None
    model_xml: str | None = None
    reward_path: Path | None = None
    spawn_z: float = 0.5
    spawn_yaw: float = 0.0
    actuators: list[ActuatorConfig] = field(default_factory=list)
    friction: tuple[float, float, float] | None = None
    joint_damping: float | None = None
    joint_armature: float | None = None
    self_collision: bool = False
    default_steps: int = 250_000
    default_envs: int | None = None
    default_hidden_dim: int | None = None
    frame_skip: int = 5
    episode_steps: int = 500
    obs_mode: ObsMode = "imu"
    imu_body: str | None = None
    phase_clock_hz: tuple[float, float] = DEFAULT_PHASE_CLOCK_HZ
    ctrl_cost_weight: float = 0.001
    action_rate_cost_weight: float = 0.08
    lateral_cost_weight: float = 0.05
    upright_reward_weight: float = 0.10
    camera_distance: float = 2.6
    camera_elevation: float = -22.0

    def __post_init__(self) -> None:
        self.phase_clock_hz = validate_phase_clock_hz(self.phase_clock_hz)


def get_objects_dir() -> Path:
    """Locate the objects/ directory in the repo or via ITWALKS_OBJECTS_DIR."""
    env_dir = os.environ.get("ITWALKS_OBJECTS_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    cwd_objects = Path.cwd() / "objects"
    if cwd_objects.is_dir():
        return cwd_objects

    repo_objects = Path(__file__).resolve().parents[2] / "objects"
    if repo_objects.is_dir():
        return repo_objects

    return cwd_objects


def _parse_optional_positive_int(data: dict, key: str, cfg_path: Path) -> int | None:
    raw = data.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise TypeError(f"{key} must be a positive integer, got {raw!r} in {cfg_path}")
    val = int(raw)
    if val < 1:
        raise ValueError(f"{key} must be >= 1, got {val} in {cfg_path}")
    return val


def _parse_actuator(raw: dict) -> ActuatorConfig:
    fr = raw.get("forcerange", [-25.0, 25.0])
    cr = raw.get("ctrlrange")
    jr = raw.get("joint_range")
    return ActuatorConfig(
        joint=str(raw["joint"]),
        type=raw.get("type", "position"),
        kp=float(raw.get("kp", 40.0)),
        kv=float(raw.get("kv", 2.0)),
        gear=float(raw.get("gear", 1.0)),
        forcerange=(float(fr[0]), float(fr[1])),
        ctrlrange=(float(cr[0]), float(cr[1])) if cr is not None else None,
        joint_range=(float(jr[0]), float(jr[1])) if jr is not None else None,
    )


def load_object_from_dir(obj_dir: Path) -> ObjectSpec:
    """Load an ObjectSpec from an object directory containing object.yaml + model.{urdf,xml}."""
    cfg_path = obj_dir / "object.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing object.yaml in {obj_dir}")

    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    name = str(data.get("name", obj_dir.name))

    model_file = data.get("model")
    if model_file:
        model_path = (obj_dir / model_file).resolve()
    elif (obj_dir / "model.urdf").is_file():
        model_path = (obj_dir / "model.urdf").resolve()
    elif (obj_dir / "model.xml").is_file():
        model_path = (obj_dir / "model.xml").resolve()
    else:
        raise FileNotFoundError(f"No model.urdf or model.xml found in {obj_dir}")

    fmt: Literal["urdf", "mjcf"] = "urdf" if model_path.suffix.lower() == ".urdf" else "mjcf"
    friction_raw = data.get("friction")
    friction = (
        (float(friction_raw[0]), float(friction_raw[1]), float(friction_raw[2]))
        if friction_raw is not None
        else None
    )

    reward_file = data.get("reward")
    if reward_file:
        reward_path: Path | None = (obj_dir / reward_file).resolve()
        if not reward_path.is_file():
            raise FileNotFoundError(f"Configured reward file not found: {reward_path}")
    elif (obj_dir / "reward.py").is_file():
        reward_path = (obj_dir / "reward.py").resolve()
    else:
        reward_path = None

    actuators = [_parse_actuator(a) for a in data.get("actuators", [])]
    obs_mode = validate_obs_mode(str(data.get("obs_mode", "imu")))
    imu_body_raw = data.get("imu_body")
    imu_body = str(imu_body_raw).strip() or None if imu_body_raw is not None else None
    phase_clock_raw = data.get("phase_clock_hz")
    phase_clock_hz = (
        validate_phase_clock_hz(phase_clock_raw)
        if phase_clock_raw is not None
        else DEFAULT_PHASE_CLOCK_HZ
    )

    return ObjectSpec(
        name=name,
        display_name=str(data.get("display_name", name.replace("_", " ").title())),
        caption=str(data.get("caption", "trying its best to walk")),
        format=fmt,
        model_path=model_path,
        reward_path=reward_path,
        spawn_z=float(data.get("spawn_z", 0.5)),
        spawn_yaw=float(data.get("spawn_yaw", 0.0)),
        actuators=actuators,
        friction=friction,
        joint_damping=(
            float(data["joint_damping"]) if data.get("joint_damping") is not None else None
        ),
        joint_armature=(
            float(data["joint_armature"]) if data.get("joint_armature") is not None else None
        ),
        self_collision=bool(data.get("self_collision", False)),
        default_steps=int(data.get("default_steps", 250_000)),
        default_envs=_parse_optional_positive_int(data, "default_envs", cfg_path),
        default_hidden_dim=_parse_optional_positive_int(data, "default_hidden_dim", cfg_path),
        frame_skip=int(data.get("frame_skip", 5)),
        episode_steps=int(data.get("episode_steps", 500)),
        obs_mode=obs_mode,
        imu_body=imu_body,
        phase_clock_hz=phase_clock_hz,
        ctrl_cost_weight=float(data.get("ctrl_cost_weight", 0.001)),
        action_rate_cost_weight=float(data.get("action_rate_cost_weight", 0.08)),
        lateral_cost_weight=float(data.get("lateral_cost_weight", 0.05)),
        upright_reward_weight=float(data.get("upright_reward_weight", 0.10)),
        camera_distance=float(data.get("camera_distance", 2.6)),
        camera_elevation=float(data.get("camera_elevation", -22.0)),
    )


def list_objects(objects_dir: Path | None = None) -> list[ObjectSpec]:
    """Return all registered objects sorted by name."""
    root = objects_dir or get_objects_dir()
    if not root.is_dir():
        return []

    specs: list[ObjectSpec] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / "object.yaml").is_file():
            specs.append(load_object_from_dir(child))
    return specs


def get_object_spec(name: str, objects_dir: Path | None = None) -> ObjectSpec:
    """Resolve an object by directory name, or dynamically build `random_blob_<seed>`."""
    root = objects_dir or get_objects_dir()
    candidate = root / name
    if candidate.is_dir() and (candidate / "object.yaml").is_file():
        return load_object_from_dir(candidate)

    if name.startswith("random_blob_"):
        seed_str = name.removeprefix("random_blob_")
        if seed_str.isdigit():
            from itwalks.blob_generator import build_random_blob_spec

            return build_random_blob_spec(seed=int(seed_str))

    available = [s.name for s in list_objects(root)]
    raise KeyError(
        f"Unknown object '{name}'. Available objects: {', '.join(available)} "
        f"(or any 'random_blob_<seed>' such as 'random_blob_4')."
    )
