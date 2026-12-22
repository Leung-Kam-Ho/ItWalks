"""Headless multi-seed benchmark, servo telemetry, and stability audit for ItWalks."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
import torch

from itwalks.env import ItWalksEnv
from itwalks.ppo import (
    default_checkpoint_path,
    load_policy,
    resolve_checkpoint_phase_clock_hz,
    select_policy_action,
)
from itwalks.registry import ObjectSpec, ObsMode, get_object_spec, validate_obs_mode
from itwalks.scene_builder import ObjectSlice

MAX_EXPLICIT_KV_RATIO = 0.25
MAX_EXPLICIT_KP_RATIO = 0.08
_STABILITY_EPS = 1e-9

_STANDARD_INFO_KEYS = frozenset({"distance_x", "forward_vel", "y_offset", "unstable"})
_INTERNAL_JOINT_TYPES = frozenset(
    {
        int(mujoco.mjtJoint.mjJNT_HINGE),
        int(mujoco.mjtJoint.mjJNT_SLIDE),
    }
)


@dataclass
class ScalarStats:
    """Summary statistics (mean, min, max) for a scalar metric."""

    mean: float
    min: float
    max: float


@dataclass
class EpisodeMetrics:
    """Outcome of a single seeded benchmark rollout."""

    seed: int
    steps: int
    survived: bool
    unstable: bool
    distance_x: float
    episode_return: float


@dataclass
class JointStabilityAudit:
    """Per-joint ``implicitfast`` explicit stiffness/damping stability check."""

    joint: str
    actuator: str
    kp: float
    kv: float
    inertia: float
    armature: float
    effective_inertia: float
    dt: float
    kv_ratio: float
    kp_ratio: float
    kv_ok: bool
    kp_ok: bool
    ok: bool


@dataclass
class ServoTelemetry:
    """Aggregated hardware / servo safety telemetry across all rollout steps."""

    max_abs_joint_vel: float
    mean_abs_joint_vel: float
    max_abs_torque: float
    rms_torque: float
    max_abs_action_delta: float
    mean_abs_action_delta: float


@dataclass
class BenchmarkResult:
    """Complete multi-seed benchmark, servo telemetry, and stability audit report."""

    object_name: str
    display_name: str
    policy_mode: Literal["deterministic", "stochastic", "random"]
    checkpoint: str | None
    obs_mode: ObsMode
    num_seeds: int
    max_steps: int
    control_dt: float
    physics_dt: float
    survived: int
    survival_rate: float
    unstable_episodes: int
    distance: ScalarStats
    episode_return: ScalarStats
    episode_length: ScalarStats
    telemetry: ServoTelemetry
    stability_audit: list[JointStabilityAudit]
    stability_ok: bool
    extra_info: dict[str, ScalarStats]
    episodes: list[EpisodeMetrics]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the benchmark result into JSON-safe Python primitives."""
        return asdict(self)


def _summarize_scalars(values: list[float]) -> ScalarStats:
    if not values:
        return ScalarStats(mean=0.0, min=0.0, max=0.0)
    arr = np.asarray(values, dtype=np.float64)
    return ScalarStats(
        mean=float(np.mean(arr)),
        min=float(np.min(arr)),
        max=float(np.max(arr)),
    )


def audit_implicitfast_stability(
    model: mujoco.MjModel,
    obj_slice: ObjectSlice,
) -> list[JointStabilityAudit]:
    """Audit each joint actuator against MuJoCo ``implicitfast`` explicit stability bounds.

    Checks ``kv * dt / (I + armature) <= 0.25`` and ``kp * dt^2 / (I + armature) <= 0.08``
    using the compiled model's physics timestep ``dt = model.opt.timestep`` and diagonal
    reference inertia ``model.dof_M0[dof]`` (which already includes ``model.dof_armature[dof]``).
    """
    dt = float(model.opt.timestep)
    prefix = obj_slice.prefix
    audits: list[JointStabilityAudit] = []

    for aid_raw in obj_slice.actuator_ids:
        aid = int(aid_raw)
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[aid, 0])
        if jid < 0 or int(model.jnt_type[jid]) not in _INTERNAL_JOINT_TYPES:
            continue

        aname = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f"actuator_{aid}"
        ).removeprefix(prefix)
        jname = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        ).removeprefix(prefix)

        dof = int(model.jnt_dofadr[jid])
        effective_inertia = float(model.dof_M0[dof])
        armature = float(model.dof_armature[dof])
        raw_inertia = max(0.0, effective_inertia - armature)

        gear = float(model.actuator_gear[aid, 0])
        biastype = int(model.actuator_biastype[aid])
        if biastype == int(mujoco.mjtBias.mjBIAS_AFFINE):
            kp = max(0.0, -float(model.actuator_biasprm[aid, 1])) * (gear**2)
            kv = max(0.0, -float(model.actuator_biasprm[aid, 2])) * (gear**2)
        else:
            kp = 0.0
            kv = 0.0

        if effective_inertia > 0.0:
            kv_ratio = kv * dt / effective_inertia
            kp_ratio = kp * (dt**2) / effective_inertia
        else:
            kv_ratio = 0.0 if kv == 0.0 else float("inf")
            kp_ratio = 0.0 if kp == 0.0 else float("inf")

        kv_ok = bool(math.isfinite(kv_ratio) and kv_ratio <= MAX_EXPLICIT_KV_RATIO + _STABILITY_EPS)
        kp_ok = bool(math.isfinite(kp_ratio) and kp_ratio <= MAX_EXPLICIT_KP_RATIO + _STABILITY_EPS)

        audits.append(
            JointStabilityAudit(
                joint=jname,
                actuator=aname,
                kp=kp,
                kv=kv,
                inertia=raw_inertia,
                armature=armature,
                effective_inertia=effective_inertia,
                dt=dt,
                kv_ratio=kv_ratio,
                kp_ratio=kp_ratio,
                kv_ok=kv_ok,
                kp_ok=kp_ok,
                ok=kv_ok and kp_ok,
            )
        )

    return audits


def _random_sinusoidal_action(step: int, control_dt: float, act_dim: int) -> np.ndarray:
    """Smooth sinusoidal test motion matching `eval --random` and `render --random`."""
    t = step * control_dt
    phases = np.arange(act_dim, dtype=np.float32) * 1.1
    return np.sin(4.0 * t + phases).astype(np.float32)


def benchmark_object(
    object_name: str | ObjectSpec,
    *,
    seeds: int = 10,
    steps: int | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path = "checkpoints",
    random_policy: bool = False,
    stochastic: bool = False,
    seed_start: int = 0,
    domain_randomization: bool = False,
) -> BenchmarkResult:
    """Run headless multi-seed rollouts and collect servo telemetry + stability audit."""
    if seeds < 1:
        raise ValueError(f"seeds must be >= 1, got {seeds}")

    spec = get_object_spec(object_name) if isinstance(object_name, str) else object_name
    eval_steps = spec.episode_steps if steps is None else int(steps)
    if eval_steps < 1:
        raise ValueError(f"steps must be >= 1, got {eval_steps}")

    agent = None
    obs_rms = None
    obs_mode: ObsMode = spec.obs_mode
    phase_clock_hz = spec.phase_clock_hz
    resolved_ckpt: str | None = None
    policy_mode: Literal["deterministic", "stochastic", "random"]

    if random_policy:
        policy_mode = "random"
    else:
        ckpt_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else default_checkpoint_path(spec.name, checkpoint_dir)
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path}. "
                f"Train first with `itwalks train {spec.name}` or pass `--random` to audit physics."
            )
        agent, obs_rms, ckpt_meta = load_policy(ckpt_path, device="cpu")
        obs_mode = validate_obs_mode(str(ckpt_meta.get("obs_mode", "full")))
        phase_clock_hz = resolve_checkpoint_phase_clock_hz(ckpt_meta)
        resolved_ckpt = str(ckpt_path)
        policy_mode = "stochastic" if stochastic else "deterministic"

    env = ItWalksEnv(
        spec,
        obs_mode=obs_mode,
        phase_clock_hz=phase_clock_hz,
        domain_randomization=domain_randomization,
    )
    env.max_steps = eval_steps

    # Telemetry accumulators across all valid steps & seeds.
    max_abs_joint_vel = 0.0
    sum_abs_joint_vel = 0.0
    count_joint_vel = 0

    max_abs_torque = 0.0
    sum_sq_torque = 0.0
    count_torque = 0

    max_abs_action_delta = 0.0
    sum_abs_action_delta = 0.0
    count_action_delta = 0

    # Custom reward extra_info accumulators: key -> [sum, count, min, max]
    extra_accum: dict[str, list[float]] = {}
    episodes: list[EpisodeMetrics] = []

    try:
        stability_audit = audit_implicitfast_stability(env.model, env.obj_slice)
        physics_dt = float(env.model.opt.timestep)
        control_dt = float(env.dt)

        for seed in range(seed_start, seed_start + seeds):
            obs, _ = env.reset(seed=seed)
            prev_action = np.zeros(env.act_dim, dtype=np.float32)

            ep_return = 0.0
            ep_steps = 0
            final_distance = 0.0
            terminated = False
            unstable = False

            with torch.random.fork_rng(devices=[]):
                if stochastic and not random_policy:
                    torch.manual_seed(seed)

                for step in range(eval_steps):
                    if agent is not None and obs_rms is not None:
                        action = select_policy_action(agent, obs_rms, obs, stochastic=stochastic)
                    else:
                        action = _random_sinusoidal_action(step, control_dt, env.act_dim)

                    clipped_action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
                    action_delta = np.abs(clipped_action - prev_action)
                    if action_delta.size > 0:
                        max_abs_action_delta = max(max_abs_action_delta, float(np.max(action_delta)))
                        sum_abs_action_delta += float(np.sum(action_delta))
                        count_action_delta += int(action_delta.size)
                    prev_action = clipped_action.copy()

                    obs, reward, term, trunc, info = env.step(clipped_action)
                    ep_steps += 1
                    ep_return += float(reward)
                    final_distance = float(info.get("distance_x", 0.0))
                    step_unstable = bool(info.get("unstable", False))

                    if not step_unstable:
                        j_vel = env.data.qvel[env.obj_slice.joint_qvel_adrs]
                        if j_vel.size > 0 and np.all(np.isfinite(j_vel)):
                            abs_jv = np.abs(j_vel)
                            max_abs_joint_vel = max(max_abs_joint_vel, float(np.max(abs_jv)))
                            sum_abs_joint_vel += float(np.sum(abs_jv))
                            count_joint_vel += int(abs_jv.size)

                        torques = env.data.actuator_force[env.obj_slice.actuator_ids]
                        if torques.size > 0 and np.all(np.isfinite(torques)):
                            abs_tq = np.abs(torques)
                            max_abs_torque = max(max_abs_torque, float(np.max(abs_tq)))
                            sum_sq_torque += float(np.sum(np.square(torques)))
                            count_torque += int(torques.size)

                        for key, val in info.items():
                            if key in _STANDARD_INFO_KEYS:
                                continue
                            if isinstance(val, (bool, int, float, np.bool_, np.number)):
                                fval = float(val)
                                if math.isfinite(fval):
                                    acc = extra_accum.get(key)
                                    if acc is None:
                                        extra_accum[key] = [fval, 1.0, fval, fval]
                                    else:
                                        acc[0] += fval
                                        acc[1] += 1.0
                                        acc[2] = min(acc[2], fval)
                                        acc[3] = max(acc[3], fval)

                    if term:
                        terminated = True
                        unstable = step_unstable
                        break
                    if trunc:
                        break

            episodes.append(
                EpisodeMetrics(
                    seed=seed,
                    steps=ep_steps,
                    survived=not terminated,
                    unstable=unstable,
                    distance_x=final_distance,
                    episode_return=ep_return,
                )
            )
    finally:
        env.close()

    survived_count = sum(1 for ep in episodes if ep.survived)
    unstable_count = sum(1 for ep in episodes if ep.unstable)

    telemetry = ServoTelemetry(
        max_abs_joint_vel=max_abs_joint_vel,
        mean_abs_joint_vel=(sum_abs_joint_vel / count_joint_vel) if count_joint_vel > 0 else 0.0,
        max_abs_torque=max_abs_torque,
        rms_torque=math.sqrt(sum_sq_torque / count_torque) if count_torque > 0 else 0.0,
        max_abs_action_delta=max_abs_action_delta,
        mean_abs_action_delta=(
            sum_abs_action_delta / count_action_delta if count_action_delta > 0 else 0.0
        ),
    )

    extra_info = {
        key: ScalarStats(mean=acc[0] / acc[1], min=acc[2], max=acc[3])
        for key, acc in sorted(extra_accum.items())
    }

    return BenchmarkResult(
        object_name=spec.name,
        display_name=spec.display_name,
        policy_mode=policy_mode,
        checkpoint=resolved_ckpt,
        obs_mode=obs_mode,
        num_seeds=seeds,
        max_steps=eval_steps,
        control_dt=control_dt,
        physics_dt=physics_dt,
        survived=survived_count,
        survival_rate=survived_count / seeds,
        unstable_episodes=unstable_count,
        distance=_summarize_scalars([ep.distance_x for ep in episodes]),
        episode_return=_summarize_scalars([ep.episode_return for ep in episodes]),
        episode_length=_summarize_scalars([float(ep.steps) for ep in episodes]),
        telemetry=telemetry,
        stability_audit=stability_audit,
        stability_ok=all(item.ok for item in stability_audit),
        extra_info=extra_info,
        episodes=episodes,
    )


def format_benchmark_report(result: BenchmarkResult) -> str:
    """Format a BenchmarkResult as a concise, human-readable terminal report."""
    policy_desc = (
        f"{result.policy_mode} ({result.checkpoint})"
        if result.checkpoint is not None
        else f"{result.policy_mode} (sinusoidal test motion)"
    )

    lines: list[str] = [
        f"ItWalks Benchmark: {result.display_name} ({result.object_name})",
        f"  Policy:       {policy_desc}",
        (
            f"  Obs mode:     {result.obs_mode} | Seeds: {result.num_seeds} | "
            f"Max steps: {result.max_steps} "
            f"(dt={result.control_dt:.3f}s, sim_dt={result.physics_dt:.4f}s)"
        ),
        "",
        "Rollout Summary",
        (
            f"  Survival:     {result.survived}/{result.num_seeds} "
            f"({100.0 * result.survival_rate:.1f}%) | Unstable: {result.unstable_episodes}"
        ),
        (
            f"  Distance (m): mean {result.distance.mean:+.3f} | "
            f"min {result.distance.min:+.3f} | max {result.distance.max:+.3f}"
        ),
        (
            f"  Return:       mean {result.episode_return.mean:+.1f} | "
            f"min {result.episode_return.min:+.1f} | max {result.episode_return.max:+.1f}"
        ),
        (
            f"  Length:       mean {result.episode_length.mean:.1f} | "
            f"min {int(result.episode_length.min)} | max {int(result.episode_length.max)}"
        ),
        "",
        "Servo & Hardware Telemetry",
        (
            f"  |joint_vel| (rad/s): mean {result.telemetry.mean_abs_joint_vel:.3f} | "
            f"max {result.telemetry.max_abs_joint_vel:.3f}"
        ),
        (
            f"  |torque| (N·m):      RMS  {result.telemetry.rms_torque:.3f} | "
            f"max {result.telemetry.max_abs_torque:.3f}"
        ),
        (
            f"  |action_delta|:      mean {result.telemetry.mean_abs_action_delta:.3f} | "
            f"max {result.telemetry.max_abs_action_delta:.3f}"
        ),
        "",
    ]

    bad_count = sum(1 for item in result.stability_audit if not item.ok)
    if result.stability_ok:
        audit_badge = "PASS"
    else:
        audit_badge = f"WARN: {bad_count}/{len(result.stability_audit)} joints exceed bounds"
    lines.append(
        f"implicitfast Stability Audit ({audit_badge} — "
        f"kv*dt/(I+arm) <= {MAX_EXPLICIT_KV_RATIO:.2f}, "
        f"kp*dt^2/(I+arm) <= {MAX_EXPLICIT_KP_RATIO:.2f})"
    )
    if result.stability_audit:
        name_w = max(14, max(len(item.joint) for item in result.stability_audit))
        header = (
            f"  {'JOINT':<{name_w}}  {'KP':>7}  {'KV':>7}  {'I+ARM':>9}  "
            f"{'KV_RATIO':>8}  {'KP_RATIO':>8}  STATUS"
        )
        lines.append(header)
        lines.append("  " + "-" * (len(header) - 2))
        for item in result.stability_audit:
            if item.ok:
                status = "OK"
            else:
                failed = []
                if not item.kv_ok:
                    failed.append("kv")
                if not item.kp_ok:
                    failed.append("kp")
                status = f"WARN ({', '.join(failed)})"
            lines.append(
                f"  {item.joint:<{name_w}}  {item.kp:7.2f}  {item.kv:7.2f}  "
                f"{item.effective_inertia:9.3e}  {item.kv_ratio:8.4f}  "
                f"{item.kp_ratio:8.4f}  {status}"
            )
    else:
        lines.append("  (no actuated internal hinge/slide joints)")

    if result.extra_info:
        lines.append("")
        lines.append("Reward Extra Info")
        key_w = max(16, max(len(k) for k in result.extra_info))
        ex_header = f"  {'KEY':<{key_w}}  {'MEAN':>9}  {'MIN':>9}  {'MAX':>9}"
        lines.append(ex_header)
        lines.append("  " + "-" * (len(ex_header) - 2))
        for key, stats in result.extra_info.items():
            lines.append(
                f"  {key:<{key_w}}  {stats.mean:+9.3f}  {stats.min:+9.3f}  {stats.max:+9.3f}"
            )

    return "\n".join(lines)
