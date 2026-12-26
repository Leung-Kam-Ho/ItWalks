"""CleanRL-style single-file PyTorch PPO for continuous-control MuJoCo objects.

Inspired by CleanRL's `ppo_continuous_action.py` (https://github.com/vwxyzjn/cleanrl):
transparent, self-contained, beginner-friendly, and free of external tracking APIs.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions.normal import Normal

from itwalks.env import ItWalksEnv
from itwalks.registry import (
    DEFAULT_PHASE_CLOCK_HZ,
    ObjectSpec,
    ObsMode,
    format_cli_target,
    get_object_spec,
    validate_action_name,
    validate_obs_mode,
    validate_phase_clock_hz,
)
from itwalks.scene_builder import build_single_object_model, extract_ctrlrange

# ---------------------------------------------------------------------------
# Online Observation & Reward Normalization (stored cleanly in checkpoints)
# ---------------------------------------------------------------------------


class RunningMeanStd:
    """Welford online running mean and variance tracker (NumPy)."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        normed = (np.asarray(x, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normed, -clip, clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.astype(np.float64),
            "var": self.var.astype(np.float64),
            "count": float(self.count),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> RunningMeanStd:
        mean = np.asarray(state["mean"], dtype=np.float64)
        rms = cls(shape=mean.shape)
        rms.mean = mean
        rms.var = np.asarray(state["var"], dtype=np.float64)
        rms.count = float(state["count"])
        return rms


# ---------------------------------------------------------------------------
# CleanRL Continuous-Action Actor-Critic Network
# ---------------------------------------------------------------------------


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Standard CleanRL Tanh MLP Actor-Critic with learnable log_std."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, act_dim), std=0.01),
            nn.Tanh(),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -0.5))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(torch.clamp(action_logstd, -5.0, 2.0))
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return (
            action,
            probs.log_prob(action).sum(1),
            probs.entropy().sum(1),
            self.critic(x),
        )

    @torch.no_grad()
    def get_deterministic_action(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor_mean(x), -1.0, 1.0)


# ---------------------------------------------------------------------------
# PPO Hyperparameters & Training Loop
# ---------------------------------------------------------------------------


@dataclass
class PPOConfig:
    total_timesteps: int = 250_000
    num_envs: int = 8
    num_steps: int = 128
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_dim: int = 64
    seed: int = 42
    device: str = "cpu"
    checkpoint_dir: str = "checkpoints"
    checkpoint_metric: Literal["return", "distance"] = "return"
    action: str | None = None
    obs_mode: ObsMode | None = None
    eval_interval: int = 25
    eval_seeds: int = 3
    domain_randomization: bool = True
    resume: bool = False
    reset_best: bool = False
    init_from: str | None = None


@dataclass(frozen=True)
class DeterministicEvalResult:
    """Aggregated metrics from deterministic multi-seed policy evaluation."""

    mean_return: float
    mean_distance: float
    returns: tuple[float, ...]
    distances: tuple[float, ...]


def resolve_object_ppo_defaults(
    spec: ObjectSpec,
    *,
    steps: int | None = None,
    envs: int | None = None,
    hidden_dim: int | None = None,
) -> tuple[int, int, int]:
    """Resolve (steps, envs, hidden_dim) with precedence: explicit > object.yaml > PPOConfig."""
    defaults = PPOConfig()
    resolved_steps = steps if steps is not None else spec.default_steps
    resolved_envs = (
        envs
        if envs is not None
        else (spec.default_envs if spec.default_envs is not None else defaults.num_envs)
    )
    resolved_hidden_dim = (
        hidden_dim
        if hidden_dim is not None
        else (
            spec.default_hidden_dim
            if spec.default_hidden_dim is not None
            else defaults.hidden_dim
        )
    )
    return resolved_steps, resolved_envs, resolved_hidden_dim


def evaluate_policy_deterministic(
    agent: ActorCritic,
    obs_rms: RunningMeanStd,
    env: ItWalksEnv,
    num_seeds: int = 3,
    seed_offset: int = 0,
    device: torch.device | str | None = None,
) -> DeterministicEvalResult:
    """Evaluate a policy deterministically across fixed seeds without mutating obs_rms."""
    if num_seeds < 1:
        raise ValueError(f"num_seeds must be >= 1, got {num_seeds}.")

    target_device = (
        torch.device(device) if device is not None else next(agent.parameters()).device
    )
    was_training = agent.training
    agent.eval()

    ep_returns: list[float] = []
    ep_distances: list[float] = []
    try:
        with torch.no_grad():
            for seed_idx in range(num_seeds):
                obs, info = env.reset(seed=seed_offset + seed_idx)
                ep_ret = 0.0
                terminated = False
                truncated = False
                while not (terminated or truncated):
                    norm_obs = torch.tensor(
                        obs_rms.normalize(obs),
                        dtype=torch.float32,
                        device=target_device,
                    ).unsqueeze(0)
                    action = (
                        agent.get_deterministic_action(norm_obs)
                        .squeeze(0)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    obs, reward, terminated, truncated, info = env.step(action)
                    ep_ret += float(reward)
                ep_returns.append(ep_ret)
                ep_distances.append(float(info.get("distance_x", 0.0)))
    finally:
        if was_training:
            agent.train()

    return DeterministicEvalResult(
        mean_return=float(np.mean(ep_returns)),
        mean_distance=float(np.mean(ep_distances)),
        returns=tuple(ep_returns),
        distances=tuple(ep_distances),
    )


def _make_env_fn(
    object_name: str,
    seed: int,
    obs_mode: ObsMode | None = None,
    phase_clock_hz: tuple[float, float] | None = None,
    domain_randomization: bool = True,
    action: str | None = None,
):
    def _thunk() -> ItWalksEnv:
        env = ItWalksEnv(
            object_name,
            obs_mode=obs_mode,
            phase_clock_hz=phase_clock_hz,
            domain_randomization=None if domain_randomization else False,
            action=action,
        )
        env.action_space.seed(seed)
        return env

    return _thunk


def resolve_checkpoint_phase_clock_hz(ckpt_meta: dict[str, Any]) -> tuple[float, float]:
    """Return a checkpoint's ``phase_clock_hz``, defaulting to ``(1.0, 2.5)`` for legacy checkpoints."""
    raw = ckpt_meta.get("phase_clock_hz")
    if raw is None:
        return DEFAULT_PHASE_CLOCK_HZ
    return validate_phase_clock_hz(raw)


def normalize_ctrlrange(raw: Sequence[Sequence[float]]) -> list[list[float]]:
    """Normalize an actuator ``ctrlrange`` sequence to ``[[low, high], ...]`` plain floats."""
    pairs: list[list[float]] = []
    for entry in raw:
        if len(entry) != 2:
            raise ValueError(
                f"Each ctrlrange entry must contain 2 numbers [low, high], got {entry!r}."
            )
        pairs.append([float(entry[0]), float(entry[1])])
    return pairs


def resolve_object_ctrlrange(spec: ObjectSpec) -> list[list[float]]:
    """Compile ``spec`` once to extract its effective actuator ``[[low, high], ...]`` ranges."""
    _, obj_slice = build_single_object_model(spec)
    return extract_ctrlrange(obj_slice)


def warn_on_ctrlrange_drift(
    ckpt_meta: dict[str, Any],
    current_ctrlrange: Sequence[Sequence[float]],
    *,
    object_name: str,
    checkpoint_path: str | Path | None = None,
    actuator_labels: Sequence[str] | None = None,
    tol: float = 1e-6,
    stacklevel: int = 2,
) -> bool:
    """Emit a ``UserWarning`` when loaded object ``ctrlrange`` differs from checkpoint metadata.

    Legacy checkpoints without a ``ctrlrange`` key are silently accepted without warning.
    Returns ``True`` if drift was detected and a warning was emitted, else ``False``.
    """
    raw_ckpt = ckpt_meta.get("ctrlrange")
    if raw_ckpt is None:
        return False

    ckpt_ranges = normalize_ctrlrange(raw_ckpt)
    curr_ranges = normalize_ctrlrange(current_ctrlrange)
    ckpt_label = f" (checkpoint '{checkpoint_path}')" if checkpoint_path is not None else ""

    if len(ckpt_ranges) != len(curr_ranges):
        warnings.warn(
            f"[ItWalks] ctrlrange drift for '{object_name}'{ckpt_label}: "
            f"checkpoint has {len(ckpt_ranges)} actuator range(s), but current object has "
            f"{len(curr_ranges)}.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return True

    diffs: list[str] = []
    for idx, (c_pair, cur_pair) in enumerate(zip(ckpt_ranges, curr_ranges, strict=True)):
        if not (
            math.isclose(c_pair[0], cur_pair[0], rel_tol=tol, abs_tol=tol)
            and math.isclose(c_pair[1], cur_pair[1], rel_tol=tol, abs_tol=tol)
        ):
            label = (
                actuator_labels[idx]
                if actuator_labels is not None and idx < len(actuator_labels)
                else f"act[{idx}]"
            )
            diffs.append(
                f"{label}: checkpoint [{c_pair[0]:g}, {c_pair[1]:g}] != "
                f"current [{cur_pair[0]:g}, {cur_pair[1]:g}]"
            )

    if not diffs:
        return False

    details = "; ".join(diffs)
    warnings.warn(
        f"[ItWalks] ctrlrange drift detected for '{object_name}'{ckpt_label}: {details}. "
        "Policy outputs in [-1, 1] will be rescaled to the current object.yaml ctrlrange; "
        "retrain or fine-tune if this change was unintentional.",
        UserWarning,
        stacklevel=stacklevel,
    )
    return True


def save_checkpoint(
    path: Path,
    agent: ActorCritic,
    obs_rms: RunningMeanStd,
    spec: ObjectSpec,
    config: PPOConfig,
    global_step: int,
    mean_distance: float,
    mean_return: float,
    obs_mode: ObsMode = "imu",
    eval_deterministic: bool = False,
    phase_clock_hz: tuple[float, float] | None = None,
    ctrlrange: Sequence[Sequence[float]] | None = None,
) -> None:
    resolved_phase_clock_hz = validate_phase_clock_hz(
        spec.phase_clock_hz if phase_clock_hz is None else phase_clock_hz
    )
    resolved_ctrlrange = (
        normalize_ctrlrange(ctrlrange)
        if ctrlrange is not None
        else resolve_object_ctrlrange(spec)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "object_name": spec.name,
            "action": spec.action,
            "obs_mode": obs_mode,
            "imu_body": spec.imu_body,
            "phase_clock_hz": resolved_phase_clock_hz,
            "ctrlrange": resolved_ctrlrange,
            "obs_dim": int(obs_rms.mean.shape[0]),
            "act_dim": int(agent.actor_logstd.shape[1]),
            "hidden_dim": config.hidden_dim,
            "model_state_dict": agent.state_dict(),
            "obs_rms": obs_rms.state_dict(),
            "config": asdict(config),
            "global_step": global_step,
            "mean_distance": float(mean_distance),
            "mean_return": float(mean_return),
            "eval_deterministic": bool(eval_deterministic),
        },
        path,
    )


def load_policy(
    checkpoint_path: str | Path, device: str = "cpu"
) -> tuple[ActorCritic, RunningMeanStd, dict[str, Any]]:
    """Load a trained CleanRL PPO policy + observation normalizer from a .pt file."""
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    agent = ActorCritic(
        obs_dim=int(ckpt["obs_dim"]),
        act_dim=int(ckpt["act_dim"]),
        hidden_dim=int(ckpt.get("hidden_dim", 128)),
    ).to(device)
    agent.load_state_dict(ckpt["model_state_dict"])
    agent.eval()
    obs_rms = RunningMeanStd.from_state_dict(ckpt["obs_rms"])
    return agent, obs_rms, ckpt


def _compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    bootstraps: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns with timeout truncation value bootstrapping."""
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    lastgaelam = torch.zeros_like(next_value)
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            nextnonterminal = 1.0 - next_done
            nextvalues = next_value
        else:
            nextnonterminal = 1.0 - dones[t + 1]
            nextvalues = values[t + 1]
        delta = rewards[t] + gamma * (nextvalues * nextnonterminal + bootstraps[t]) - values[t]
        advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
    returns = advantages + values
    return advantages, returns


def select_policy_action(
    agent: ActorCritic,
    obs_rms: RunningMeanStd,
    obs: np.ndarray,
    stochastic: bool = False,
) -> np.ndarray:
    """Run policy inference on a single observation (supports legacy checkpoints cleanly)."""
    expected_dim = int(obs_rms.mean.shape[0])
    if obs.shape[-1] == expected_dim + 4:
        # Backward compatibility for checkpoints trained before the 4-dim phase clock.
        obs = obs[:-4]
    elif obs.shape[-1] != expected_dim:
        raise ValueError(
            f"Checkpoint observation dimension ({expected_dim}) does not match environment "
            f"observation dimension ({obs.shape[-1]}). Please retrain the checkpoint."
        )
    norm_obs = torch.tensor(obs_rms.normalize(obs), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        if stochastic:
            action, _, _, _ = agent.get_action_and_value(norm_obs)
            return np.clip(action.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float32)
        return agent.get_deterministic_action(norm_obs).squeeze(0).cpu().numpy().astype(np.float32)


def checkpoint_dir_for(
    object_name: str,
    checkpoint_dir: str | Path = "checkpoints",
    action: str | None = None,
) -> Path:
    """Return the checkpoint directory for an object (and optional named action)."""
    base = Path(checkpoint_dir) / object_name
    if action is not None:
        return base / validate_action_name(action)
    return base


def default_checkpoint_path(
    object_name: str,
    checkpoint_dir: str | Path = "checkpoints",
    action: str | None = None,
) -> Path:
    """Return best.pt if it exists, otherwise latest.pt."""
    base = checkpoint_dir_for(object_name, checkpoint_dir, action=action)
    best = base / "best.pt"
    if best.is_file():
        return best
    return base / "latest.pt"


def train_ppo(
    object_name: str,
    config: PPOConfig | None = None,
    *,
    action: str | None = None,
) -> Path:
    """Train a CleanRL-style PPO policy for any registered ItWalks object (and optional action)."""
    if (
        config is not None
        and action is not None
        and config.action is not None
        and validate_action_name(action) != validate_action_name(config.action)
    ):
        raise ValueError(
            f"Conflicting actions passed to train_ppo: action={action!r} vs "
            f"config.action={config.action!r}."
        )
    resolved_action = action if action is not None else (config.action if config is not None else None)
    spec = get_object_spec(object_name, action=resolved_action)
    if config is None:
        resolved_steps, resolved_envs, resolved_hidden_dim = resolve_object_ppo_defaults(spec)
        cfg = PPOConfig(
            total_timesteps=resolved_steps,
            num_envs=resolved_envs,
            hidden_dim=resolved_hidden_dim,
            action=spec.action,
        )
    else:
        cfg = config
        cfg.action = spec.action
    if cfg.checkpoint_metric not in ("return", "distance"):
        raise ValueError(
            f"Unsupported checkpoint_metric '{cfg.checkpoint_metric}'. "
            "Expected 'return' or 'distance'."
        )
    if cfg.eval_interval < 0:
        raise ValueError(f"eval_interval must be >= 0, got {cfg.eval_interval}.")
    if cfg.eval_seeds < 1:
        raise ValueError(f"eval_seeds must be >= 1, got {cfg.eval_seeds}.")
    if cfg.resume and cfg.init_from is not None:
        raise ValueError(
            "Cannot combine --resume and --init-from; use --resume to continue the same "
            "object's checkpoint or --init-from to warm-start from an explicit checkpoint."
        )

    # Seed everything for reproducibility.
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)

    save_dir = checkpoint_dir_for(spec.name, cfg.checkpoint_dir, action=spec.action)
    best_path = save_dir / "best.pt"
    latest_path = save_dir / "latest.pt"

    is_resume = bool(cfg.resume)
    is_init_from = cfg.init_from is not None
    loaded_from: Path | None = None
    best_metric = -float("inf")
    needs_resume_baseline_eval = False
    loaded_agent: ActorCritic | None = None
    loaded_obs_rms: RunningMeanStd | None = None
    loaded_ckpt_meta: dict[str, Any] | None = None

    if is_resume or is_init_from:
        if is_resume:
            ckpt_path = default_checkpoint_path(spec.name, cfg.checkpoint_dir, action=spec.action)
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"Cannot resume: no checkpoint found at {ckpt_path}. "
                    f"Run `itwalks train {format_cli_target(spec.name, spec.action)}` without --resume first."
                )
        else:
            assert cfg.init_from is not None
            ckpt_path = Path(cfg.init_from)
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"Cannot warm-start: no checkpoint found at {ckpt_path}."
                )

        loaded_agent, loaded_obs_rms, ckpt_meta = load_policy(ckpt_path, device=str(device))
        loaded_ckpt_meta = ckpt_meta
        ckpt_obs_mode = validate_obs_mode(str(ckpt_meta.get("obs_mode", "full")))
        action_verb = "resume" if is_resume else "warm-start"

        if cfg.obs_mode is not None:
            resolved_obs_mode = validate_obs_mode(cfg.obs_mode)
            if resolved_obs_mode != ckpt_obs_mode:
                raise ValueError(
                    f"Cannot {action_verb} from {ckpt_path}: checkpoint obs_mode='{ckpt_obs_mode}' "
                    f"does not match requested obs_mode='{resolved_obs_mode}'."
                )
        elif is_resume:
            resolved_obs_mode = ckpt_obs_mode
        else:
            resolved_obs_mode = validate_obs_mode(spec.obs_mode)
            if resolved_obs_mode != ckpt_obs_mode:
                raise ValueError(
                    f"Cannot warm-start from {ckpt_path}: checkpoint obs_mode='{ckpt_obs_mode}' "
                    f"does not match object spec obs_mode='{resolved_obs_mode}'. "
                    f"Pass --obs-mode {ckpt_obs_mode} to override."
                )

        if "imu_body" in ckpt_meta:
            ckpt_imu_body = ckpt_meta.get("imu_body")
            if ckpt_imu_body != spec.imu_body:
                if is_resume:
                    raise ValueError(
                        f"Cannot resume from {ckpt_path}: checkpoint imu_body={ckpt_imu_body!r} "
                        f"does not match object spec imu_body={spec.imu_body!r}. "
                        "Run without --resume to train fresh."
                    )
                warnings.warn(
                    f"[ItWalks] Warm-starting '{spec.name}' from '{ckpt_path}' with different "
                    f"imu_body: checkpoint={ckpt_imu_body!r} vs target={spec.imu_body!r}.",
                    UserWarning,
                    stacklevel=2,
                )

        ckpt_phase_clock_hz = resolve_checkpoint_phase_clock_hz(ckpt_meta)
        if not all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
            for a, b in zip(ckpt_phase_clock_hz, spec.phase_clock_hz, strict=True)
        ):
            if is_resume:
                raise ValueError(
                    f"Cannot resume from {ckpt_path}: checkpoint phase_clock_hz={ckpt_phase_clock_hz!r} "
                    f"does not match object spec phase_clock_hz={spec.phase_clock_hz!r}. "
                    "Run without --resume to train fresh."
                )
            warnings.warn(
                f"[ItWalks] Warm-starting '{spec.name}' from '{ckpt_path}' with different "
                f"phase_clock_hz: checkpoint={ckpt_phase_clock_hz!r} vs target={spec.phase_clock_hz!r}.",
                UserWarning,
                stacklevel=2,
            )

        cfg.hidden_dim = int(ckpt_meta.get("hidden_dim", cfg.hidden_dim))
        if is_resume and not cfg.reset_best:
            metric_key = "mean_return" if cfg.checkpoint_metric == "return" else "mean_distance"
            ckpt_eval_seeds = ckpt_meta.get("config", {}).get("eval_seeds")
            if cfg.eval_interval > 0 and (
                not bool(ckpt_meta.get("eval_deterministic", False))
                or ckpt_eval_seeds != cfg.eval_seeds
            ):
                needs_resume_baseline_eval = True
            else:
                best_metric = float(ckpt_meta.get(metric_key, -float("inf")))
        loaded_from = ckpt_path
    else:
        resolved_obs_mode = validate_obs_mode(
            cfg.obs_mode if cfg.obs_mode is not None else spec.obs_mode
        )
    cfg.obs_mode = resolved_obs_mode
    resolved_phase_clock_hz = validate_phase_clock_hz(spec.phase_clock_hz)

    # Parallel vectorized environments (Sync for 1 env, Async multiprocessing for >=2 envs).
    # Use SAME_STEP autoreset so done steps expose final_obs/final_info without dummy transitions.
    env_fns = [
        _make_env_fn(
            spec.name,
            cfg.seed + i,
            obs_mode=resolved_obs_mode,
            phase_clock_hz=resolved_phase_clock_hz,
            domain_randomization=cfg.domain_randomization,
            action=spec.action,
        )
        for i in range(cfg.num_envs)
    ]
    if cfg.num_envs == 1:
        envs: gym.vector.VectorEnv = gym.vector.SyncVectorEnv(
            env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
        )
    else:
        envs = gym.vector.AsyncVectorEnv(
            env_fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
        )

    obs_dim = int(envs.single_observation_space.shape[0])
    act_dim = int(envs.single_action_space.shape[0])

    batch_size = cfg.num_envs * cfg.num_steps
    minibatch_size = max(1, batch_size // cfg.num_minibatches)
    num_iterations = max(1, cfg.total_timesteps // batch_size)

    if loaded_agent is not None and loaded_obs_rms is not None:
        action_verb = "resume" if is_resume else "warm-start"
        ckpt_obs_dim = int(loaded_obs_rms.mean.shape[0])
        ckpt_act_dim = int(loaded_agent.actor_logstd.shape[1])
        if ckpt_obs_dim != obs_dim:
            envs.close()
            raise ValueError(
                f"Cannot {action_verb} from {loaded_from}: checkpoint obs_dim={ckpt_obs_dim} "
                f"does not match environment obs_dim={obs_dim}."
            )
        if ckpt_act_dim != act_dim:
            envs.close()
            raise ValueError(
                f"Cannot {action_verb} from {loaded_from}: checkpoint act_dim={ckpt_act_dim} "
                f"does not match environment act_dim={act_dim}."
            )
        agent = loaded_agent
        obs_rms = loaded_obs_rms
        agent.train()
    else:
        agent = ActorCritic(obs_dim, act_dim, hidden_dim=cfg.hidden_dim).to(device)
        obs_rms = RunningMeanStd(shape=(obs_dim,))

    resolved_ctrlrange = normalize_ctrlrange(envs.call("get_ctrlrange")[0])
    actuator_labels = list(envs.call("get_actuator_labels")[0])
    if loaded_ckpt_meta is not None:
        warn_on_ctrlrange_drift(
            loaded_ckpt_meta,
            resolved_ctrlrange,
            object_name=spec.name,
            checkpoint_path=loaded_from,
            actuator_labels=actuator_labels,
            stacklevel=2,
        )

    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)
    ret_rms = RunningMeanStd(shape=())
    discounted_returns = np.zeros(cfg.num_envs, dtype=np.float64)

    # Rollout buffers
    obs_buf = torch.zeros((cfg.num_steps, cfg.num_envs, obs_dim), device=device)
    actions_buf = torch.zeros((cfg.num_steps, cfg.num_envs, act_dim), device=device)
    logprobs_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    rewards_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    dones_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    values_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
    bootstrap_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)

    # Episode tracking
    ep_returns = np.zeros(cfg.num_envs, dtype=np.float64)
    recent_returns: list[float] = []
    recent_distances: list[float] = []

    if is_resume and loaded_from is not None:
        reset_note = " (reset_best)" if cfg.reset_best else ""
        resume_note = f", resumed={loaded_from}{reset_note}"
    elif is_init_from and loaded_from is not None:
        resume_note = f", init_from={loaded_from}"
    else:
        resume_note = ""
    dr_active = bool(
        cfg.domain_randomization
        and spec.domain_randomization is not None
        and spec.domain_randomization.is_active
    )
    dr_note = ", dr=on" if dr_active else ""
    eval_note = (
        f", eval=every {cfg.eval_interval} iters ({cfg.eval_seeds} seeds)"
        if cfg.eval_interval > 0
        else ", eval=off"
    )
    action_note = f", action={spec.action}" if spec.action is not None else ""
    print(
        f"[ItWalks CleanRL PPO] Training '{spec.display_name}' ({spec.name}{action_note}) | "
        f"obs_mode={resolved_obs_mode}, obs_dim={obs_dim}, act_dim={act_dim}, "
        f"hidden_dim={cfg.hidden_dim}, envs={cfg.num_envs}, steps={cfg.total_timesteps:,}, "
        f"iters={num_iterations}{dr_note}{eval_note}{resume_note}"
    )

    global_step = 0
    start_time = time.time()

    raw_obs, _ = envs.reset(seed=cfg.seed)
    obs_rms.update(raw_obs)
    next_obs = torch.tensor(obs_rms.normalize(raw_obs), dtype=torch.float32, device=device)
    next_done = torch.zeros(cfg.num_envs, dtype=torch.float32, device=device)

    eval_env: ItWalksEnv | None = None
    last_eval_res: DeterministicEvalResult | None = None
    best_saved = False

    try:
        if cfg.eval_interval > 0:
            eval_env = ItWalksEnv(
                spec,
                obs_mode=resolved_obs_mode,
                phase_clock_hz=resolved_phase_clock_hz,
                domain_randomization=False,
            )
            if needs_resume_baseline_eval:
                baseline_eval = evaluate_policy_deterministic(
                    agent,
                    obs_rms,
                    eval_env,
                    num_seeds=cfg.eval_seeds,
                    device=device,
                )
                best_metric = (
                    baseline_eval.mean_return
                    if cfg.checkpoint_metric == "return"
                    else baseline_eval.mean_distance
                )
        for iteration in range(1, num_iterations + 1):
            progress = (
                1.0
                if loaded_from is not None
                else (iteration - 1.0) / max(1, num_iterations - 1)
            )
            envs.call("set_train_progress", progress)
            if cfg.anneal_lr:
                frac = 1.0 - (iteration - 1.0) / num_iterations
                optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate

            # ---- 1. Collect rollout ----
            for step in range(cfg.num_steps):
                global_step += cfg.num_envs
                obs_buf[step] = next_obs
                dones_buf[step] = next_done

                with torch.no_grad():
                    sampled_action, logprob, _, value = agent.get_action_and_value(next_obs)
                    values_buf[step] = value.flatten()
                actions_buf[step] = sampled_action
                logprobs_buf[step] = logprob

                env_action = np.clip(sampled_action.cpu().numpy(), -1.0, 1.0)
                raw_next_obs, raw_reward, terminations, truncations, infos = envs.step(env_action)
                done_np = np.logical_or(terminations, truncations)

                # Track raw episodic return & distance for logging.
                ep_returns += raw_reward
                if np.any(done_np):
                    final_info = infos.get("final_info")
                    distances = (
                        final_info.get("distance_x")
                        if isinstance(final_info, dict)
                        else infos.get("distance_x")
                    )
                    for env_i in np.where(done_np)[0]:
                        recent_returns.append(float(ep_returns[env_i]))
                        ep_returns[env_i] = 0.0
                        if distances is not None:
                            recent_distances.append(float(distances[env_i]))

                # Normalize observations & rewards (CleanRL continuous-control recipe).
                obs_rms.update(raw_next_obs)
                discounted_returns = discounted_returns * cfg.gamma + raw_reward
                ret_rms.update(discounted_returns)
                norm_reward = np.clip(
                    raw_reward / np.sqrt(ret_rms.var + 1e-8), -10.0, 10.0
                )
                discounted_returns[done_np] = 0.0

                # Bootstrap final-observation value on timeout truncations (not true terminals).
                bootstrap_buf[step] = 0.0
                truncated_only = np.logical_and(truncations, np.logical_not(terminations))
                if np.any(truncated_only):
                    final_obs_arr = infos.get("final_obs")
                    if final_obs_arr is not None:
                        trunc_indices = [
                            int(env_i)
                            for env_i in np.where(truncated_only)[0]
                            if final_obs_arr[env_i] is not None
                        ]
                        if trunc_indices:
                            final_obs_batch = np.stack(
                                [final_obs_arr[i] for i in trunc_indices], axis=0
                            )
                            final_obs_tensor = torch.tensor(
                                obs_rms.normalize(final_obs_batch),
                                dtype=torch.float32,
                                device=device,
                            )
                            with torch.no_grad():
                                final_vals = agent.get_value(final_obs_tensor).flatten()
                            bootstrap_buf[step, trunc_indices] = final_vals

                rewards_buf[step] = torch.tensor(norm_reward, dtype=torch.float32, device=device)
                next_obs = torch.tensor(
                    obs_rms.normalize(raw_next_obs), dtype=torch.float32, device=device
                )
                next_done = torch.tensor(done_np, dtype=torch.float32, device=device)

            # ---- 2. Compute GAE advantages ----
            with torch.no_grad():
                next_value = agent.get_value(next_obs).reshape(-1)
                advantages, returns = _compute_gae(
                    rewards=rewards_buf,
                    values=values_buf,
                    dones=dones_buf,
                    bootstraps=bootstrap_buf,
                    next_value=next_value,
                    next_done=next_done,
                    gamma=cfg.gamma,
                    gae_lambda=cfg.gae_lambda,
                )

            # ---- 3. Flatten rollout batch & run PPO epochs ----
            b_obs = obs_buf.reshape((-1, obs_dim))
            b_logprobs = logprobs_buf.reshape(-1)
            b_actions = actions_buf.reshape((-1, act_dim))
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values_buf.reshape(-1)

            b_inds = np.arange(batch_size)
            for _ in range(cfg.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]

                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        b_obs[mb_inds], b_actions[mb_inds]
                    )
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    mb_advantages = b_advantages[mb_inds]
                    if cfg.norm_adv:
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                            mb_advantages.std() + 1e-8
                        )

                    # Policy clipped surrogate loss
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(
                        ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef
                    )
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Value loss (optionally clipped)
                    newvalue = newvalue.view(-1)
                    if cfg.clip_vloss:
                        v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                        v_clipped = b_values[mb_inds] + torch.clamp(
                            newvalue - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                        v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                    optimizer.step()

            # ---- 4. Log progress & checkpoint ----
            elapsed = max(1e-6, time.time() - start_time)
            sps = int(global_step / elapsed)
            mean_ret = float(np.mean(recent_returns[-20:])) if recent_returns else 0.0
            mean_dist = float(np.mean(recent_distances[-20:])) if recent_distances else 0.0

            ran_eval = False
            iter_eval_res: DeterministicEvalResult | None = None
            if cfg.eval_interval > 0:
                if iteration % cfg.eval_interval == 0 or iteration == num_iterations:
                    assert eval_env is not None
                    iter_eval_res = evaluate_policy_deterministic(
                        agent,
                        obs_rms,
                        eval_env,
                        num_seeds=cfg.eval_seeds,
                        device=device,
                    )
                    last_eval_res = iter_eval_res
                    ran_eval = True
                    eval_metric = (
                        iter_eval_res.mean_return
                        if cfg.checkpoint_metric == "return"
                        else iter_eval_res.mean_distance
                    )
                    if eval_metric > best_metric:
                        best_metric = eval_metric
                        save_checkpoint(
                            best_path,
                            agent,
                            obs_rms,
                            spec,
                            cfg,
                            global_step,
                            iter_eval_res.mean_distance,
                            iter_eval_res.mean_return,
                            obs_mode=resolved_obs_mode,
                            eval_deterministic=True,
                            phase_clock_hz=resolved_phase_clock_hz,
                            ctrlrange=resolved_ctrlrange,
                        )
                        best_saved = True
            else:
                current_metric = mean_ret if cfg.checkpoint_metric == "return" else mean_dist
                has_metric = (
                    bool(recent_returns)
                    if cfg.checkpoint_metric == "return"
                    else bool(recent_distances)
                )
                if has_metric and current_metric > best_metric:
                    best_metric = current_metric
                    save_checkpoint(
                        best_path,
                        agent,
                        obs_rms,
                        spec,
                        cfg,
                        global_step,
                        mean_dist,
                        mean_ret,
                        obs_mode=resolved_obs_mode,
                        eval_deterministic=False,
                        phase_clock_hz=resolved_phase_clock_hz,
                        ctrlrange=resolved_ctrlrange,
                    )
                    best_saved = True

            if (
                ran_eval
                or iteration == 1
                or iteration % max(1, num_iterations // 20) == 0
                or iteration == num_iterations
            ):
                if np.isfinite(best_metric):
                    best_label = (
                        f"best_ret {best_metric:+7.1f}"
                        if cfg.checkpoint_metric == "return"
                        else f"best_dist {best_metric:+6.2f}m"
                    )
                else:
                    best_label = (
                        "best_ret     n/a"
                        if cfg.checkpoint_metric == "return"
                        else "best_dist     n/a"
                    )
                eval_segment = (
                    f"eval_dist {iter_eval_res.mean_distance:+6.2f}m | "
                    f"eval_ret {iter_eval_res.mean_return:+7.1f} | "
                    if iter_eval_res is not None
                    else ""
                )
                print(
                    f"  iter {iteration:4d}/{num_iterations} | "
                    f"step {global_step:7,d} | sps {sps:5d} | "
                    f"dist {mean_dist:+6.2f}m | ret {mean_ret:+7.1f} | "
                    f"{eval_segment}{best_label}"
                )

        final_dist = last_eval_res.mean_distance if last_eval_res is not None else mean_dist
        final_ret = last_eval_res.mean_return if last_eval_res is not None else mean_ret
        final_eval_deterministic = last_eval_res is not None
        save_checkpoint(
            latest_path,
            agent,
            obs_rms,
            spec,
            cfg,
            global_step,
            final_dist,
            final_ret,
            obs_mode=resolved_obs_mode,
            eval_deterministic=final_eval_deterministic,
            phase_clock_hz=resolved_phase_clock_hz,
            ctrlrange=resolved_ctrlrange,
        )
        if not best_path.is_file() or ((cfg.reset_best or is_init_from) and not best_saved):
            save_checkpoint(
                best_path,
                agent,
                obs_rms,
                spec,
                cfg,
                global_step,
                final_dist,
                final_ret,
                obs_mode=resolved_obs_mode,
                eval_deterministic=final_eval_deterministic,
                phase_clock_hz=resolved_phase_clock_hz,
                ctrlrange=resolved_ctrlrange,
            )
    finally:
        if eval_env is not None:
            eval_env.close()
        envs.close()

    best_summary = (
        f"best ret: {best_metric:+.1f}"
        if cfg.checkpoint_metric == "return"
        else f"best dist: {best_metric:+.2f}m"
    )
    print(f"[ItWalks] Saved checkpoints to {save_dir}/ ({best_summary})")
    return best_path
