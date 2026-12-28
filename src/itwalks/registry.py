"""Object specification and auto-discovery registry for ItWalks."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

ObsMode = Literal["full", "imu", "servo_only"]
VALID_OBS_MODES: tuple[ObsMode, ...] = ("full", "imu", "servo_only")
DEFAULT_PHASE_CLOCK_HZ: tuple[float, float] = (1.0, 2.5)
ACTIONS_SUBDIR = "actions"
_ACTION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_DISALLOWED_ACTION_YAML_KEYS = frozenset({"name", "model"})


def validate_action_name(action: str) -> str:
    """Validate an action name for ``objects/<object>/actions/<action>/``."""
    if not isinstance(action, str):
        raise TypeError(f"action must be a string, got {type(action).__name__}.")
    cleaned = action.strip()
    if not cleaned or cleaned != action or not _ACTION_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid action name {action!r}. Action names must start with an alphanumeric "
            "character and contain only letters, digits, underscores, or hyphens."
        )
    return cleaned


def format_cli_target(object_name: str, action: str | None = None) -> str:
    """Format an object (and optional ``--action``) for CLI hints and messages."""
    if action is not None:
        return f"{object_name} --action {action}"
    return object_name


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
class DomainRandomizationConfig:
    """Optional opt-in sim-to-real domain randomization settings for training."""

    enabled: bool = True
    friction_scale: tuple[float, float] | None = None
    mass_scale: tuple[float, float] | None = None
    action_delay_steps: int = 0
    action_delay_min_steps: int = 0
    imu_noise_std: float = 0.0
    push_interval_steps: int = 0
    push_vel_std: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(
                f"domain_randomization.enabled must be a bool, got {self.enabled!r}"
            )
        if self.friction_scale is not None:
            self.friction_scale = _validate_positive_scale_range(
                self.friction_scale, "domain_randomization.friction_scale"
            )
        if self.mass_scale is not None:
            self.mass_scale = _validate_positive_scale_range(
                self.mass_scale, "domain_randomization.mass_scale"
            )
        self.action_delay_steps = _validate_non_negative_int(
            self.action_delay_steps, "domain_randomization.action_delay_steps"
        )
        self.action_delay_min_steps = _validate_non_negative_int(
            self.action_delay_min_steps, "domain_randomization.action_delay_min_steps"
        )
        if self.action_delay_min_steps > self.action_delay_steps:
            raise ValueError(
                "domain_randomization.action_delay_min_steps must be <= action_delay_steps, "
                f"got {self.action_delay_min_steps} > {self.action_delay_steps}"
            )
        self.imu_noise_std = _validate_non_negative_float(
            self.imu_noise_std, "domain_randomization.imu_noise_std"
        )
        self.push_interval_steps = _validate_non_negative_int(
            self.push_interval_steps, "domain_randomization.push_interval_steps"
        )
        self.push_vel_std = _validate_non_negative_float(
            self.push_vel_std, "domain_randomization.push_vel_std"
        )

    @property
    def is_active(self) -> bool:
        """Return True if enabled and at least one randomization term is configured."""
        return bool(
            self.enabled
            and (
                self.friction_scale is not None
                or self.mass_scale is not None
                or self.action_delay_steps > 0
                or self.imu_noise_std > 0.0
                or (self.push_interval_steps > 0 and self.push_vel_std > 0.0)
            )
        )


_DOMAIN_RANDOMIZATION_KEYS = frozenset(
    {
        "enabled",
        "friction_scale",
        "mass_scale",
        "action_delay_steps",
        "action_delay_min_steps",
        "imu_noise_std",
        "push_interval_steps",
        "push_vel_std",
    }
)


def _validate_positive_scale_range(raw: Any, field_name: str) -> tuple[float, float]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 2:
        raise ValueError(f"{field_name} must be a 2-element [min, max] sequence, got {raw!r}")
    lo_raw, hi_raw = raw[0], raw[1]
    if isinstance(lo_raw, bool) or isinstance(hi_raw, bool):
        raise TypeError(f"{field_name} bounds must be numbers, got {raw!r}")
    if not isinstance(lo_raw, (int, float)) or not isinstance(hi_raw, (int, float)):
        raise TypeError(f"{field_name} bounds must be numbers, got {raw!r}")
    lo, hi = float(lo_raw), float(hi_raw)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{field_name} bounds must be finite, got {raw!r}")
    if lo <= 0.0 or hi <= 0.0:
        raise ValueError(f"{field_name} bounds must be > 0, got {raw!r}")
    if lo > hi:
        raise ValueError(f"{field_name} requires min <= max, got {raw!r}")
    return (lo, hi)


def _validate_non_negative_int(raw: Any, field_name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError(f"{field_name} must be a non-negative integer, got {raw!r}")
    if raw < 0:
        raise ValueError(f"{field_name} must be >= 0, got {raw!r}")
    return int(raw)


def _validate_non_negative_float(raw: Any, field_name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{field_name} must be a non-negative number, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {raw!r}")
    return val


def _parse_domain_randomization(
    raw: Any, cfg_path: Path
) -> DomainRandomizationConfig | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError(
            f"domain_randomization must be a mapping in {cfg_path}, got {type(raw).__name__}"
        )
    unknown = sorted(set(raw.keys()) - _DOMAIN_RANDOMIZATION_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown domain_randomization key(s) {', '.join(unknown)} in {cfg_path}. "
            f"Allowed keys: {', '.join(sorted(_DOMAIN_RANDOMIZATION_KEYS))}."
        )
    return DomainRandomizationConfig(
        enabled=raw.get("enabled", True),
        friction_scale=raw.get("friction_scale"),
        mass_scale=raw.get("mass_scale"),
        action_delay_steps=raw.get("action_delay_steps", 0),
        action_delay_min_steps=raw.get("action_delay_min_steps", 0),
        imu_noise_std=raw.get("imu_noise_std", 0.0),
        push_interval_steps=raw.get("push_interval_steps", 0),
        push_vel_std=raw.get("push_vel_std", 0.0),
    )


def _parse_idle_pose(
    raw: Any, cfg_path: Path
) -> tuple[float, ...] | dict[str, float] | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        parsed_map: dict[str, float] = {}
        for k, v in raw.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(
                    f"idle_pose mapping keys must be non-empty joint names in {cfg_path}, got {k!r}"
                )
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(
                    f"idle_pose[{k!r}] must be a finite number in {cfg_path}, got {v!r}"
                )
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(
                    f"idle_pose[{k!r}] must be finite in {cfg_path}, got {v!r}"
                )
            parsed_map[k.strip()] = fv
        return parsed_map
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError(
            f"idle_pose must be a list of numbers or a joint-name mapping in {cfg_path}, "
            f"got {type(raw).__name__}"
        )
    parsed_seq: list[float] = []
    for idx, v in enumerate(raw):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(
                f"idle_pose[{idx}] must be a finite number in {cfg_path}, got {v!r}"
            )
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(
                f"idle_pose[{idx}] must be finite in {cfg_path}, got {v!r}"
            )
        parsed_seq.append(fv)
    return tuple(parsed_seq)


@dataclass
class ObjectSpec:
    """Metadata and simulation configuration for a trainable non-walking object."""

    name: str
    display_name: str
    caption: str
    format: Literal["urdf", "mjcf"]
    action: str | None = None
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
    idle_pose: tuple[float, ...] | dict[str, float] | None = None
    domain_randomization: DomainRandomizationConfig | None = None

    def __post_init__(self) -> None:
        if self.action is not None:
            self.action = validate_action_name(self.action)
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


def _is_action_dir(path: Path) -> bool:
    """Return True if ``path`` is a valid action directory with reward.py or action.yaml."""
    return (
        path.is_dir()
        and _ACTION_NAME_RE.match(path.name) is not None
        and ((path / "reward.py").is_file() or (path / "action.yaml").is_file())
    )


def list_object_actions(
    name_or_dir: str | Path,
    objects_dir: Path | None = None,
) -> list[str]:
    """Return sorted action names defined under ``objects/<name>/actions/``."""
    if isinstance(name_or_dir, Path):
        obj_dir = name_or_dir
    else:
        root = objects_dir or get_objects_dir()
        obj_dir = root / name_or_dir

    actions_root = obj_dir / ACTIONS_SUBDIR
    if not actions_root.is_dir():
        return []

    return [child.name for child in sorted(actions_root.iterdir()) if _is_action_dir(child)]


def load_object_from_dir(obj_dir: Path, action: str | None = None) -> ObjectSpec:
    """Load an ObjectSpec from an object directory containing object.yaml + model.{urdf,xml}.

    When ``action`` is provided, loads ``actions/<action>/`` overrides (optional ``action.yaml``
    and/or ``reward.py``) merged onto the base ``object.yaml``.
    """
    cfg_path = obj_dir / "object.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing object.yaml in {obj_dir}")

    base_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(base_data, dict):
        raise TypeError(f"object.yaml must be a mapping in {cfg_path}, got {type(base_data).__name__}")
    name = str(base_data.get("name", obj_dir.name))

    resolved_action: str | None = None
    action_dir: Path | None = None
    action_cfg_path: Path | None = None
    action_data: dict[str, Any] = {}
    if action is not None:
        resolved_action = validate_action_name(action)
        action_dir = obj_dir / ACTIONS_SUBDIR / resolved_action
        if not _is_action_dir(action_dir):
            available = list_object_actions(obj_dir)
            if available:
                raise KeyError(
                    f"Unknown action '{resolved_action}' for object '{name}'. "
                    f"Available actions: {', '.join(available)}."
                )
            raise KeyError(
                f"Unknown action '{resolved_action}' for object '{name}'. "
                f"Object '{name}' defines no actions under {obj_dir / ACTIONS_SUBDIR}."
            )
        candidate_action_cfg = action_dir / "action.yaml"
        if candidate_action_cfg.is_file():
            action_cfg_path = candidate_action_cfg
            loaded_action = yaml.safe_load(candidate_action_cfg.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded_action, dict):
                raise TypeError(
                    f"action.yaml must be a mapping in {candidate_action_cfg}, "
                    f"got {type(loaded_action).__name__}"
                )
            disallowed = sorted(set(loaded_action.keys()) & _DISALLOWED_ACTION_YAML_KEYS)
            if disallowed:
                raise ValueError(
                    f"action.yaml in {candidate_action_cfg} cannot override "
                    f"{', '.join(disallowed)}; actions share the parent object's identity and model."
                )
            action_data = loaded_action

    data: dict[str, Any] = {**base_data, **action_data}

    model_file = base_data.get("model")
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

    reward_path: Path | None = None
    if action_dir is not None:
        if "reward" in action_data:
            action_reward_file = action_data["reward"]
            if action_reward_file is not None:
                reward_path = (action_dir / str(action_reward_file)).resolve()
                if not reward_path.is_file():
                    raise FileNotFoundError(f"Configured action reward file not found: {reward_path}")
        elif (action_dir / "reward.py").is_file():
            reward_path = (action_dir / "reward.py").resolve()
        else:
            base_reward_file = base_data.get("reward")
            if base_reward_file:
                reward_path = (obj_dir / base_reward_file).resolve()
                if not reward_path.is_file():
                    raise FileNotFoundError(f"Configured reward file not found: {reward_path}")
            elif (obj_dir / "reward.py").is_file():
                reward_path = (obj_dir / "reward.py").resolve()
    else:
        reward_file = base_data.get("reward")
        if reward_file:
            reward_path = (obj_dir / reward_file).resolve()
            if not reward_path.is_file():
                raise FileNotFoundError(f"Configured reward file not found: {reward_path}")
        elif (obj_dir / "reward.py").is_file():
            reward_path = (obj_dir / "reward.py").resolve()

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
    dr_source_path = (
        action_cfg_path
        if action_cfg_path is not None and "domain_randomization" in action_data
        else cfg_path
    )
    domain_randomization = _parse_domain_randomization(
        data.get("domain_randomization"), dr_source_path
    )
    envs_source_path = (
        action_cfg_path
        if action_cfg_path is not None and "default_envs" in action_data
        else cfg_path
    )
    hidden_source_path = (
        action_cfg_path
        if action_cfg_path is not None and "default_hidden_dim" in action_data
        else cfg_path
    )
    idle_pose_source_path = (
        action_cfg_path
        if action_cfg_path is not None and "idle_pose" in action_data
        else cfg_path
    )
    idle_pose = _parse_idle_pose(data.get("idle_pose"), idle_pose_source_path)

    return ObjectSpec(
        name=name,
        display_name=str(data.get("display_name", name.replace("_", " ").title())),
        caption=str(data.get("caption", "trying its best to walk")),
        format=fmt,
        action=resolved_action,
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
        default_envs=_parse_optional_positive_int(data, "default_envs", envs_source_path),
        default_hidden_dim=_parse_optional_positive_int(
            data, "default_hidden_dim", hidden_source_path
        ),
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
        idle_pose=idle_pose,
        domain_randomization=domain_randomization,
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


def get_object_spec(
    name: str,
    objects_dir: Path | None = None,
    action: str | None = None,
) -> ObjectSpec:
    """Resolve an object by directory name (with optional action), or build `random_blob_<seed>`."""
    root = objects_dir or get_objects_dir()
    candidate = root / name
    if candidate.is_dir() and (candidate / "object.yaml").is_file():
        return load_object_from_dir(candidate, action=action)

    if name.startswith("random_blob_"):
        seed_str = name.removeprefix("random_blob_")
        if seed_str.isdigit():
            if action is not None:
                validated_action = validate_action_name(action)
                raise KeyError(
                    f"Unknown action '{validated_action}' for procedural object '{name}'. "
                    f"Save the blob first with `itwalks generate-blob --seed {seed_str}` "
                    f"and add `objects/{name}/{ACTIONS_SUBDIR}/{validated_action}/`."
                )
            from itwalks.blob_generator import build_random_blob_spec

            return build_random_blob_spec(seed=int(seed_str))

    available = [s.name for s in list_objects(root)]
    raise KeyError(
        f"Unknown object '{name}'. Available objects: {', '.join(available)} "
        f"(or any 'random_blob_<seed>' such as 'random_blob_4')."
    )
