"""Headless multi-seed benchmark, servo telemetry, and stability audit for ItWalks."""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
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
    warn_on_ctrlrange_drift,
)
from itwalks.registry import (
    DomainRandomizationConfig,
    ObjectSpec,
    ObsMode,
    format_cli_target,
    get_object_spec,
    validate_action_name,
    validate_obs_mode,
)
from itwalks.scene_builder import ObjectSlice, extract_actuator_labels, extract_ctrlrange
from itwalks.servo import (
    DEFAULT_CONTINUOUS_RATIO,
    SERVO_PRESETS,
    FeasibilityStatus,
    JointActuatorBinding,
    JointFeasibility,
    JointTelemetry,
    ServoSpec,
    evaluate_joint_feasibility,
    is_actuator_saturated,
    render_torque_envelope_plot,
    resolve_joint_actuators,
    resolve_servo_spec,
)

__all__ = [
    "DEFAULT_CONTINUOUS_RATIO",
    "MAX_EXPLICIT_KP_RATIO",
    "MAX_EXPLICIT_KV_RATIO",
    "SERVO_PRESETS",
    "SIM2REAL_DEFAULT_MIN_DISTANCE_RATIO",
    "SIM2REAL_DEFAULT_MIN_SURVIVAL",
    "BenchmarkResult",
    "EpisodeMetrics",
    "JointFeasibility",
    "JointStabilityAudit",
    "JointTelemetry",
    "ScalarStats",
    "ServoSpec",
    "ServoTelemetry",
    "Sim2RealConditionResult",
    "Sim2RealConditionSpec",
    "Sim2RealMatrixResult",
    "Sim2RealStatus",
    "audit_implicitfast_stability",
    "benchmark_object",
    "default_sim2real_conditions",
    "evaluate_joint_feasibility",
    "format_benchmark_report",
    "render_torque_envelope_plot",
    "resolve_servo_spec",
]

MAX_EXPLICIT_KV_RATIO = 0.25
MAX_EXPLICIT_KP_RATIO = 0.08
_STABILITY_EPS = 1e-9

SIM2REAL_DEFAULT_MIN_SURVIVAL = 0.80
SIM2REAL_DEFAULT_MIN_DISTANCE_RATIO = 0.50
SIM2REAL_DISTANCE_BASELINE_MIN_M = 0.10

Sim2RealStatus = Literal["PASS", "WARN", "FAIL"]
Sim2RealCategory = Literal["baseline", "mass", "friction", "latency", "imu_noise", "combined"]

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


@dataclass(frozen=True)
class Sim2RealConditionSpec:
    """Definition of a single stress-test condition in the ``--sim2real`` matrix."""

    name: str
    label: str
    category: Sim2RealCategory
    dr_config: DomainRandomizationConfig | None = None


@dataclass
class Sim2RealConditionResult:
    """Evaluation metrics and pass/fail verdict for one ``--sim2real`` stress condition."""

    name: str
    label: str
    category: Sim2RealCategory
    perturbation: dict[str, Any]
    survived: int
    num_seeds: int
    survival_rate: float
    unstable_episodes: int
    distance_mean: float
    distance_min: float
    distance_max: float
    distance_ratio: float | None
    episode_return_mean: float
    rms_torque: float
    max_joint_rms_torque: float
    peak_torque: float
    max_env_util: float | None
    max_env_out_pct: float | None
    servo_status: FeasibilityStatus | None
    servo_ok: bool | None
    status: Sim2RealStatus
    passed: bool
    reasons: list[str]
    joint_telemetry: list[JointTelemetry] = field(default_factory=list)


@dataclass
class Sim2RealMatrixResult:
    """Aggregated sim-to-real deployment stress matrix across all conditions."""

    conditions: list[Sim2RealConditionResult]
    passed_count: int
    warn_count: int
    failed_count: int
    total_count: int
    all_passed: bool
    min_survival_rate: float
    min_distance_ratio: float
    imu_channels_present: bool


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
    joint_telemetry: list[JointTelemetry] = field(default_factory=list)
    servo: ServoSpec | None = None
    servo_feasibility_ok: bool | None = None
    sim2real: Sim2RealMatrixResult | None = None
    action: str | None = None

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


def default_sim2real_conditions(control_dt: float = 0.02) -> list[Sim2RealConditionSpec]:
    """Return the default sim-to-real deployment stress matrix conditions.

    Covers nominal baseline (1.0x friction/mass, 0 delay, 0 IMU noise), +/-15% mass
    perturbation, floor friction sweep (0.6x, 1.0x via nominal, 1.4x), 1-2 control step
    servo bus latency (20-40 ms at 50 Hz), IMU noise (0.02-0.05 std), and combined stress.
    """
    step1_ms = round(1 * control_dt * 1000.0)
    step2_ms = round(2 * control_dt * 1000.0)
    return [
        Sim2RealConditionSpec(
            name="nominal",
            label="Nominal (1.0x)",
            category="baseline",
            dr_config=None,
        ),
        Sim2RealConditionSpec(
            name="mass_minus_15",
            label="Mass -15% (0.85x)",
            category="mass",
            dr_config=DomainRandomizationConfig(mass_scale=(0.85, 0.85)),
        ),
        Sim2RealConditionSpec(
            name="mass_plus_15",
            label="Mass +15% (1.15x)",
            category="mass",
            dr_config=DomainRandomizationConfig(mass_scale=(1.15, 1.15)),
        ),
        Sim2RealConditionSpec(
            name="friction_0.6x",
            label="Friction 0.6x",
            category="friction",
            dr_config=DomainRandomizationConfig(friction_scale=(0.6, 0.6)),
        ),
        Sim2RealConditionSpec(
            name="friction_1.4x",
            label="Friction 1.4x",
            category="friction",
            dr_config=DomainRandomizationConfig(friction_scale=(1.4, 1.4)),
        ),
        Sim2RealConditionSpec(
            name="latency_1step",
            label=f"Latency 1 step ({step1_ms}ms)",
            category="latency",
            dr_config=DomainRandomizationConfig(
                action_delay_min_steps=1,
                action_delay_steps=1,
            ),
        ),
        Sim2RealConditionSpec(
            name="latency_2step",
            label=f"Latency 2 steps ({step2_ms}ms)",
            category="latency",
            dr_config=DomainRandomizationConfig(
                action_delay_min_steps=2,
                action_delay_steps=2,
            ),
        ),
        Sim2RealConditionSpec(
            name="imu_noise_0.02",
            label="IMU noise 0.02 std",
            category="imu_noise",
            dr_config=DomainRandomizationConfig(imu_noise_std=0.02),
        ),
        Sim2RealConditionSpec(
            name="imu_noise_0.05",
            label="IMU noise 0.05 std",
            category="imu_noise",
            dr_config=DomainRandomizationConfig(imu_noise_std=0.05),
        ),
        Sim2RealConditionSpec(
            name="combined",
            label="Combined stress",
            category="combined",
            dr_config=DomainRandomizationConfig(
                mass_scale=(0.85, 1.15),
                friction_scale=(0.6, 1.4),
                action_delay_min_steps=1,
                action_delay_steps=2,
                imu_noise_std=0.03,
            ),
        ),
    ]


def _serialize_dr_perturbation(dr: DomainRandomizationConfig | None) -> dict[str, Any]:
    """Serialize active fields of a DomainRandomizationConfig to JSON-safe primitives."""
    if dr is None or not dr.is_active:
        return {}
    out: dict[str, Any] = {}
    if dr.mass_scale is not None:
        out["mass_scale"] = [float(dr.mass_scale[0]), float(dr.mass_scale[1])]
    if dr.friction_scale is not None:
        out["friction_scale"] = [float(dr.friction_scale[0]), float(dr.friction_scale[1])]
    if dr.action_delay_steps > 0:
        if dr.action_delay_min_steps == dr.action_delay_steps:
            out["action_delay_steps"] = int(dr.action_delay_steps)
        else:
            out["action_delay_steps"] = [
                int(dr.action_delay_min_steps),
                int(dr.action_delay_steps),
            ]
    if dr.imu_noise_std > 0.0:
        out["imu_noise_std"] = float(dr.imu_noise_std)
    if dr.push_interval_steps > 0 and dr.push_vel_std > 0.0:
        out["push_interval_steps"] = int(dr.push_interval_steps)
        out["push_vel_std"] = float(dr.push_vel_std)
    return out


_USE_ENV_DR = object()


@dataclass
class _RolloutStats:
    episodes: list[EpisodeMetrics]
    survived: int
    survival_rate: float
    unstable_episodes: int
    distance: ScalarStats
    episode_return: ScalarStats
    episode_length: ScalarStats
    telemetry: ServoTelemetry
    joint_telemetry: list[JointTelemetry]
    servo_feasibility_ok: bool | None
    extra_info: dict[str, ScalarStats]
    all_speeds_np: dict[str, np.ndarray]
    all_torques_np: dict[str, np.ndarray]
    all_saturated_np: dict[str, np.ndarray]
    waveform_times: list[float]
    waveform_torques: dict[str, list[float]]
    waveform_saturated: dict[str, list[bool]]


def _run_benchmark_rollouts(
    env: ItWalksEnv,
    *,
    joint_bindings: list[JointActuatorBinding],
    unbound_aids: list[int],
    seeds: int,
    seed_start: int,
    eval_steps: int,
    control_dt: float,
    agent: Any,
    obs_rms: Any,
    random_policy: bool,
    stochastic: bool,
    servo_spec: ServoSpec | None,
    dr_override: Any = _USE_ENV_DR,
    csv_path: str | Path | None = None,
    record_waveforms: bool = False,
) -> _RolloutStats:
    """Run multi-seed rollouts on an already-compiled env and aggregate all telemetry."""
    max_abs_joint_vel = 0.0
    sum_abs_joint_vel = 0.0
    count_joint_vel = 0

    max_abs_torque = 0.0
    sum_sq_torque = 0.0
    count_torque = 0

    max_abs_action_delta = 0.0
    sum_abs_action_delta = 0.0
    count_action_delta = 0

    extra_accum: dict[str, list[float]] = {}
    episodes: list[EpisodeMetrics] = []

    joint_torques: dict[str, list[float]] = {b.joint: [] for b in joint_bindings}
    joint_vels: dict[str, list[float]] = {b.joint: [] for b in joint_bindings}
    joint_saturated: dict[str, list[bool]] = {b.joint: [] for b in joint_bindings}
    waveform_times: list[float] = []
    waveform_torques: dict[str, list[float]] = {b.joint: [] for b in joint_bindings}
    waveform_saturated: dict[str, list[bool]] = {b.joint: [] for b in joint_bindings}

    reset_options: dict[str, Any] | None = (
        None if dr_override is _USE_ENV_DR else {"domain_randomization": dr_override}
    )

    with ExitStack() as stack:
        csv_writer: csv.writer | None = None
        if csv_path is not None:
            csv_dest = Path(csv_path)
            csv_dest.parent.mkdir(parents=True, exist_ok=True)
            csv_file = stack.enter_context(csv_dest.open("w", newline="", encoding="utf-8"))
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(
                ["seed", "step", "time", "joint", "pos", "vel", "torque", "power", "saturated"]
            )

        for seed in range(seed_start, seed_start + seeds):
            obs, _ = env.reset(seed=seed, options=reset_options)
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
                        max_abs_action_delta = max(
                            max_abs_action_delta, float(np.max(action_delta))
                        )
                        sum_abs_action_delta += float(np.sum(action_delta))
                        count_action_delta += int(action_delta.size)
                    prev_action = clipped_action.copy()

                    obs, reward, term, trunc, info = env.step(clipped_action)
                    ep_steps += 1
                    ep_return += float(reward)
                    final_distance = float(info.get("distance_x", 0.0))
                    step_unstable = bool(info.get("unstable", False))

                    if not step_unstable:
                        sim_time = float(env.data.time)
                        j_vel = env.data.qvel[env.obj_slice.joint_qvel_adrs]
                        if j_vel.size > 0 and np.all(np.isfinite(j_vel)):
                            abs_jv = np.abs(j_vel)
                            max_abs_joint_vel = max(max_abs_joint_vel, float(np.max(abs_jv)))
                            sum_abs_joint_vel += float(np.sum(abs_jv))
                            count_joint_vel += int(abs_jv.size)

                        # Generalized actuator torques (accounts for gear != 1.0).
                        step_agg_torques: list[float] = []
                        record_waveform = record_waveforms and (seed == seed_start)
                        waveform_step_valid = True
                        waveform_step_vals: list[tuple[str, float, bool]] = []

                        for b in joint_bindings:
                            pos_val = float(env.data.qpos[b.qpos_adr])
                            vel_val = float(env.data.qvel[b.dof_adr])
                            tq_val = float(env.data.qfrc_actuator[b.dof_adr])
                            act_f = float(env.data.actuator_force[b.actuator_id])
                            if (
                                math.isfinite(pos_val)
                                and math.isfinite(vel_val)
                                and math.isfinite(tq_val)
                            ):
                                sat = is_actuator_saturated(act_f, b)
                                pwr_val = abs(tq_val * vel_val)
                                joint_torques[b.joint].append(tq_val)
                                joint_vels[b.joint].append(vel_val)
                                joint_saturated[b.joint].append(sat)
                                step_agg_torques.append(tq_val)
                                if record_waveform:
                                    waveform_step_vals.append((b.joint, tq_val, sat))
                                if csv_writer is not None:
                                    csv_writer.writerow(
                                        [
                                            seed,
                                            ep_steps,
                                            f"{sim_time:.6f}",
                                            b.joint,
                                            f"{pos_val:.6f}",
                                            f"{vel_val:.6f}",
                                            f"{tq_val:.6f}",
                                            f"{pwr_val:.6f}",
                                            int(sat),
                                        ]
                                    )
                            else:
                                waveform_step_valid = False

                        if record_waveform and waveform_step_valid and math.isfinite(sim_time):
                            waveform_times.append(sim_time)
                            for jname, tq_val, sat in waveform_step_vals:
                                waveform_torques[jname].append(tq_val)
                                waveform_saturated[jname].append(sat)

                        for aid in unbound_aids:
                            act_f = float(env.data.actuator_force[aid])
                            if math.isfinite(act_f):
                                step_agg_torques.append(act_f)

                        if step_agg_torques:
                            tq_arr = np.asarray(step_agg_torques, dtype=np.float64)
                            abs_tq = np.abs(tq_arr)
                            max_abs_torque = max(max_abs_torque, float(np.max(abs_tq)))
                            sum_sq_torque += float(np.sum(np.square(tq_arr)))
                            count_torque += int(tq_arr.size)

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

    joint_telemetry: list[JointTelemetry] = []
    all_speeds_np: dict[str, np.ndarray] = {}
    all_torques_np: dict[str, np.ndarray] = {}
    all_saturated_np: dict[str, np.ndarray] = {}
    for b in joint_bindings:
        tq_np = np.asarray(joint_torques.get(b.joint, []), dtype=np.float64)
        vel_np = np.asarray(joint_vels.get(b.joint, []), dtype=np.float64)
        sat_np = np.asarray(joint_saturated.get(b.joint, []), dtype=bool)
        all_torques_np[b.joint] = tq_np
        all_speeds_np[b.joint] = vel_np
        all_saturated_np[b.joint] = sat_np

        if tq_np.size > 0:
            abs_tq = np.abs(tq_np)
            abs_vel = np.abs(vel_np)
            pwr = abs_tq * abs_vel
            peak_torque = float(np.max(abs_tq))
            p95_torque = float(np.percentile(abs_tq, 95))
            rms_torque = float(np.sqrt(np.mean(np.square(tq_np))))
            saturation_pct = float(100.0 * np.mean(sat_np))
            peak_vel = float(np.max(abs_vel))
            p95_vel = float(np.percentile(abs_vel, 95))
            peak_power = float(np.max(pwr))
            mean_power = float(np.mean(pwr))
        else:
            abs_tq = np.empty(0, dtype=np.float64)
            abs_vel = np.empty(0, dtype=np.float64)
            peak_torque = 0.0
            p95_torque = 0.0
            rms_torque = 0.0
            saturation_pct = 0.0
            peak_vel = 0.0
            p95_vel = 0.0
            peak_power = 0.0
            mean_power = 0.0

        feasibility = (
            evaluate_joint_feasibility(
                abs_tq,
                abs_vel,
                peak_torque=peak_torque,
                rms_torque=rms_torque,
                peak_vel=peak_vel,
                servo=servo_spec,
            )
            if servo_spec is not None
            else None
        )
        joint_telemetry.append(
            JointTelemetry(
                joint=b.joint,
                actuator=b.actuator,
                joint_type=b.joint_type,
                gear=b.gear,
                forcerange_torque_limit=b.forcerange_torque_limit,
                peak_torque=peak_torque,
                p95_torque=p95_torque,
                rms_torque=rms_torque,
                saturation_pct=saturation_pct,
                peak_vel=peak_vel,
                p95_vel=p95_vel,
                peak_power=peak_power,
                mean_power=mean_power,
                feasibility=feasibility,
            )
        )

    servo_feasibility_ok: bool | None = None
    if servo_spec is not None:
        servo_feasibility_ok = all(
            jt.feasibility.status == "OK"
            for jt in joint_telemetry
            if jt.feasibility is not None
        )

    extra_info = {
        key: ScalarStats(mean=acc[0] / acc[1], min=acc[2], max=acc[3])
        for key, acc in sorted(extra_accum.items())
    }

    return _RolloutStats(
        episodes=episodes,
        survived=survived_count,
        survival_rate=survived_count / seeds,
        unstable_episodes=unstable_count,
        distance=_summarize_scalars([ep.distance_x for ep in episodes]),
        episode_return=_summarize_scalars([ep.episode_return for ep in episodes]),
        episode_length=_summarize_scalars([float(ep.steps) for ep in episodes]),
        telemetry=telemetry,
        joint_telemetry=joint_telemetry,
        servo_feasibility_ok=servo_feasibility_ok,
        extra_info=extra_info,
        all_speeds_np=all_speeds_np,
        all_torques_np=all_torques_np,
        all_saturated_np=all_saturated_np,
        waveform_times=waveform_times,
        waveform_torques=waveform_torques,
        waveform_saturated=waveform_saturated,
    )


def _evaluate_sim2real_condition(
    cond: Sim2RealConditionSpec,
    rollout: _RolloutStats,
    *,
    nominal_distance: float | None,
    servo_spec: ServoSpec | None,
    min_survival_rate: float,
    min_distance_ratio: float,
) -> Sim2RealConditionResult:
    """Classify one stress-test condition against survival, distance, stability, and servo bounds."""
    if rollout.joint_telemetry:
        max_joint_rms_torque = max(jt.rms_torque for jt in rollout.joint_telemetry)
    else:
        max_joint_rms_torque = rollout.telemetry.rms_torque

    max_env_util: float | None = None
    max_env_out_pct: float | None = None
    servo_status: FeasibilityStatus | None = None
    servo_ok: bool | None = None

    if servo_spec is not None:
        feas_list = [jt.feasibility for jt in rollout.joint_telemetry if jt.feasibility is not None]
        if feas_list:
            max_env_util = max(f.max_envelope_utilization for f in feas_list)
            max_env_out_pct = max(f.envelope_violation_pct for f in feas_list)
            statuses = [f.status for f in feas_list]
            if any(s == "OVERLOAD" for s in statuses):
                servo_status = "OVERLOAD"
            elif any(s == "THERMAL WARN" for s in statuses):
                servo_status = "THERMAL WARN"
            else:
                servo_status = "OK"
            servo_ok = servo_status == "OK"
        else:
            max_env_util = 0.0
            max_env_out_pct = 0.0
            servo_status = "OK"
            servo_ok = True

    distance_ratio: float | None = None
    if nominal_distance is not None and nominal_distance > SIM2REAL_DISTANCE_BASELINE_MIN_M:
        distance_ratio = rollout.distance.mean / nominal_distance

    hard_reasons: list[str] = []
    if rollout.unstable_episodes > 0:
        hard_reasons.append("unstable")
    if rollout.survival_rate + _STABILITY_EPS < min_survival_rate:
        hard_reasons.append("surv")
    if (
        cond.category != "baseline"
        and distance_ratio is not None
        and distance_ratio + _STABILITY_EPS < min_distance_ratio
    ):
        hard_reasons.append("dist")
    if servo_status == "OVERLOAD":
        hard_reasons.append("overload")

    warn_reasons: list[str] = []
    if servo_status == "THERMAL WARN":
        warn_reasons.append("thermal")

    if hard_reasons:
        status: Sim2RealStatus = "FAIL"
        reasons = hard_reasons + warn_reasons
    elif warn_reasons:
        status = "WARN"
        reasons = warn_reasons
    else:
        status = "PASS"
        reasons = []

    return Sim2RealConditionResult(
        name=cond.name,
        label=cond.label,
        category=cond.category,
        perturbation=_serialize_dr_perturbation(cond.dr_config),
        survived=rollout.survived,
        num_seeds=len(rollout.episodes),
        survival_rate=rollout.survival_rate,
        unstable_episodes=rollout.unstable_episodes,
        distance_mean=rollout.distance.mean,
        distance_min=rollout.distance.min,
        distance_max=rollout.distance.max,
        distance_ratio=distance_ratio,
        episode_return_mean=rollout.episode_return.mean,
        rms_torque=rollout.telemetry.rms_torque,
        max_joint_rms_torque=max_joint_rms_torque,
        peak_torque=rollout.telemetry.max_abs_torque,
        max_env_util=max_env_util,
        max_env_out_pct=max_env_out_pct,
        servo_status=servo_status,
        servo_ok=servo_ok,
        status=status,
        passed=(status == "PASS"),
        reasons=reasons,
        joint_telemetry=rollout.joint_telemetry,
    )


def benchmark_object(
    object_name: str | ObjectSpec,
    *,
    action: str | None = None,
    seeds: int = 10,
    steps: int | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path = "checkpoints",
    random_policy: bool = False,
    stochastic: bool = False,
    seed_start: int = 0,
    domain_randomization: bool = False,
    servo: str | ServoSpec | None = None,
    stall_torque: float | None = None,
    no_load_rpm: float | None = None,
    continuous_ratio: float = DEFAULT_CONTINUOUS_RATIO,
    csv_path: str | Path | None = None,
    plot_path: str | Path | None = None,
    sim2real: bool = False,
    sim2real_conditions: Sequence[Sim2RealConditionSpec] | None = None,
    sim2real_min_survival: float = SIM2REAL_DEFAULT_MIN_SURVIVAL,
    sim2real_min_distance_ratio: float = SIM2REAL_DEFAULT_MIN_DISTANCE_RATIO,
) -> BenchmarkResult:
    """Run headless multi-seed rollouts and collect servo telemetry + stability audit."""
    if seeds < 1:
        raise ValueError(f"seeds must be >= 1, got {seeds}")
    if sim2real_conditions is not None and len(sim2real_conditions) == 0:
        raise ValueError("sim2real_conditions must contain at least one condition")
    if not (0.0 <= sim2real_min_survival <= 1.0):
        raise ValueError(f"sim2real_min_survival must be in [0, 1], got {sim2real_min_survival}")
    if not math.isfinite(sim2real_min_distance_ratio) or sim2real_min_distance_ratio < 0.0:
        raise ValueError(
            f"sim2real_min_distance_ratio must be finite and >= 0, got {sim2real_min_distance_ratio}"
        )

    servo_spec = resolve_servo_spec(
        servo=servo,
        stall_torque=stall_torque,
        no_load_rpm=no_load_rpm,
        continuous_ratio=continuous_ratio,
    )

    if isinstance(object_name, str):
        spec = get_object_spec(object_name, action=action)
    else:
        if action is not None and validate_action_name(action) != object_name.action:
            raise ValueError(
                f"Conflicting action={action!r} passed with ObjectSpec(name={object_name.name!r}, "
                f"action={object_name.action!r})."
            )
        spec = object_name
    eval_steps = spec.episode_steps if steps is None else int(steps)
    if eval_steps < 1:
        raise ValueError(f"steps must be >= 1, got {eval_steps}")

    agent = None
    obs_rms = None
    ckpt_meta: dict[str, Any] | None = None
    ckpt_path: Path | None = None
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
            else default_checkpoint_path(spec.name, checkpoint_dir, action=spec.action)
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path}. "
                f"Train first with `itwalks train {format_cli_target(spec.name, spec.action)}` or pass `--random` to audit physics."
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
    if ckpt_meta is not None:
        warn_on_ctrlrange_drift(
            ckpt_meta,
            extract_ctrlrange(env.obj_slice),
            object_name=spec.name,
            checkpoint_path=ckpt_path,
            actuator_labels=extract_actuator_labels(env.model, env.obj_slice),
            stacklevel=2,
        )
    env.max_steps = eval_steps

    sim2real_result: Sim2RealMatrixResult | None = None
    try:
        stability_audit = audit_implicitfast_stability(env.model, env.obj_slice)
        joint_bindings = resolve_joint_actuators(env.model, env.obj_slice)
        bound_aids = {b.actuator_id for b in joint_bindings}
        unbound_aids = [int(aid) for aid in env.obj_slice.actuator_ids if int(aid) not in bound_aids]

        physics_dt = float(env.model.opt.timestep)
        control_dt = float(env.dt)

        primary = _run_benchmark_rollouts(
            env,
            joint_bindings=joint_bindings,
            unbound_aids=unbound_aids,
            seeds=seeds,
            seed_start=seed_start,
            eval_steps=eval_steps,
            control_dt=control_dt,
            agent=agent,
            obs_rms=obs_rms,
            random_policy=random_policy,
            stochastic=stochastic,
            servo_spec=servo_spec,
            dr_override=_USE_ENV_DR,
            csv_path=csv_path,
            record_waveforms=plot_path is not None,
        )

        if sim2real or sim2real_conditions is not None:
            cond_specs = (
                list(sim2real_conditions)
                if sim2real_conditions is not None
                else default_sim2real_conditions(control_dt)
            )
            primary_is_nominal = not env.domain_randomization_enabled
            cond_rollouts: list[tuple[Sim2RealConditionSpec, _RolloutStats]] = []
            for cond in cond_specs:
                cond_is_nominal = cond.dr_config is None or not cond.dr_config.is_active
                if cond_is_nominal and primary_is_nominal:
                    cond_rollouts.append((cond, primary))
                else:
                    dr_opt: bool | DomainRandomizationConfig = (
                        False if cond.dr_config is None else cond.dr_config
                    )
                    rollout_stats = _run_benchmark_rollouts(
                        env,
                        joint_bindings=joint_bindings,
                        unbound_aids=unbound_aids,
                        seeds=seeds,
                        seed_start=seed_start,
                        eval_steps=eval_steps,
                        control_dt=control_dt,
                        agent=agent,
                        obs_rms=obs_rms,
                        random_policy=random_policy,
                        stochastic=stochastic,
                        servo_spec=servo_spec,
                        dr_override=dr_opt,
                        csv_path=None,
                        record_waveforms=False,
                    )
                    cond_rollouts.append((cond, rollout_stats))

            nominal_distance: float | None = None
            for cond, rstats in cond_rollouts:
                if cond.category == "baseline":
                    nominal_distance = rstats.distance.mean
                    break

            evaluated: list[Sim2RealConditionResult] = [
                _evaluate_sim2real_condition(
                    cond,
                    rstats,
                    nominal_distance=nominal_distance,
                    servo_spec=servo_spec,
                    min_survival_rate=sim2real_min_survival,
                    min_distance_ratio=sim2real_min_distance_ratio,
                )
                for cond, rstats in cond_rollouts
            ]
            passed_count = sum(1 for c in evaluated if c.status == "PASS")
            warn_count = sum(1 for c in evaluated if c.status == "WARN")
            failed_count = sum(1 for c in evaluated if c.status == "FAIL")
            sim2real_result = Sim2RealMatrixResult(
                conditions=evaluated,
                passed_count=passed_count,
                warn_count=warn_count,
                failed_count=failed_count,
                total_count=len(evaluated),
                all_passed=(passed_count == len(evaluated)),
                min_survival_rate=sim2real_min_survival,
                min_distance_ratio=sim2real_min_distance_ratio,
                imu_channels_present=bool(env._imu_obs_slices),
            )
    finally:
        env.close()

    if plot_path is not None:
        render_torque_envelope_plot(
            plot_path,
            object_name=spec.name,
            display_name=spec.display_name,
            policy_mode=policy_mode,
            num_seeds=seeds,
            max_steps=eval_steps,
            joint_telemetry=primary.joint_telemetry,
            servo=servo_spec,
            all_speeds=primary.all_speeds_np,
            all_torques=primary.all_torques_np,
            all_saturated=primary.all_saturated_np,
            waveform_times=np.asarray(primary.waveform_times, dtype=np.float64),
            waveform_torques={
                j: np.asarray(vals, dtype=np.float64)
                for j, vals in primary.waveform_torques.items()
            },
            waveform_saturated={
                j: np.asarray(vals, dtype=bool)
                for j, vals in primary.waveform_saturated.items()
            },
        )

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
        survived=primary.survived,
        survival_rate=primary.survival_rate,
        unstable_episodes=primary.unstable_episodes,
        distance=primary.distance,
        episode_return=primary.episode_return,
        episode_length=primary.episode_length,
        telemetry=primary.telemetry,
        stability_audit=stability_audit,
        stability_ok=all(item.ok for item in stability_audit),
        extra_info=primary.extra_info,
        episodes=primary.episodes,
        joint_telemetry=primary.joint_telemetry,
        servo=servo_spec,
        servo_feasibility_ok=primary.servo_feasibility_ok,
        sim2real=sim2real_result,
        action=spec.action,
    )


def format_benchmark_report(result: BenchmarkResult) -> str:
    """Format a BenchmarkResult as a concise, human-readable terminal report."""
    policy_desc = (
        f"{result.policy_mode} ({result.checkpoint})"
        if result.checkpoint is not None
        else f"{result.policy_mode} (sinusoidal test motion)"
    )
    action_suffix = f", action={result.action}" if result.action is not None else ""

    lines: list[str] = [
        f"ItWalks Benchmark: {result.display_name} ({result.object_name}{action_suffix})",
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

    if result.servo is not None:
        servo_parts = [result.servo.label]
        if result.servo.stall_torque is not None:
            servo_parts.append(f"stall={result.servo.stall_torque:.2f} N·m")
        if result.servo.no_load_rpm is not None and result.servo.no_load_rad_s is not None:
            servo_parts.append(
                f"no-load={result.servo.no_load_rpm:.0f} RPM ({result.servo.no_load_rad_s:.2f} rad/s)"
            )
        if result.servo.continuous_torque is not None:
            servo_parts.append(
                f"cont={100.0 * result.servo.continuous_ratio:.0f}% ({result.servo.continuous_torque:.2f} N·m)"
            )
        statuses = [
            jt.feasibility.status for jt in result.joint_telemetry if jt.feasibility is not None
        ]
        if any(s == "OVERLOAD" for s in statuses):
            servo_badge = "OVERLOAD"
        elif any(s == "THERMAL WARN" for s in statuses):
            servo_badge = "THERMAL WARN"
        else:
            servo_badge = "PASS"
        lines.append(f"Per-Joint Torque & Speed ({servo_badge} — {', '.join(servo_parts)})")
    else:
        lines.append("Per-Joint Torque & Speed")

    if result.joint_telemetry:
        jt_w = max(14, max(len(jt.joint) for jt in result.joint_telemetry))
        if result.servo is not None:
            jt_header = (
                f"  {'JOINT':<{jt_w}}  {'PEAK_TQ':>7}  {'P95_TQ':>7}  {'RMS_TQ':>7}  "
                f"{'SAT%':>5}  {'PEAK_VEL':>8}  {'PEAK_PWR':>8}  {'ENV_MAX':>7}  "
                f"{'ENV_OUT%':>8}  STATUS"
            )
            lines.append(jt_header)
            lines.append("  " + "-" * (len(jt_header) - 2))
            for jt in result.joint_telemetry:
                feas = jt.feasibility
                env_max = feas.max_envelope_utilization if feas is not None else 0.0
                env_out = feas.envelope_violation_pct if feas is not None else 0.0
                status = feas.status if feas is not None else "OK"
                lines.append(
                    f"  {jt.joint:<{jt_w}}  {jt.peak_torque:7.3f}  {jt.p95_torque:7.3f}  "
                    f"{jt.rms_torque:7.3f}  {jt.saturation_pct:5.1f}  {jt.peak_vel:8.3f}  "
                    f"{jt.peak_power:8.2f}  {env_max:7.2f}  {env_out:8.1f}  {status}"
                )
        else:
            jt_header = (
                f"  {'JOINT':<{jt_w}}  {'PEAK_TQ':>7}  {'P95_TQ':>7}  {'RMS_TQ':>7}  "
                f"{'SAT%':>5}  {'PEAK_VEL':>8}  {'P95_VEL':>7}  {'PEAK_PWR':>8}  {'MEAN_PWR':>8}"
            )
            lines.append(jt_header)
            lines.append("  " + "-" * (len(jt_header) - 2))
            for jt in result.joint_telemetry:
                lines.append(
                    f"  {jt.joint:<{jt_w}}  {jt.peak_torque:7.3f}  {jt.p95_torque:7.3f}  "
                    f"{jt.rms_torque:7.3f}  {jt.saturation_pct:5.1f}  {jt.peak_vel:8.3f}  "
                    f"{jt.p95_vel:7.3f}  {jt.peak_power:8.2f}  {jt.mean_power:8.2f}"
                )
    else:
        lines.append("  (no actuated internal hinge/slide joints)")

    lines.append("")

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

    if result.sim2real is not None:
        matrix = result.sim2real
        if matrix.failed_count > 0:
            summary_parts = [f"{matrix.passed_count}/{matrix.total_count} passed"]
            if matrix.warn_count > 0:
                summary_parts.append(f"{matrix.warn_count} warn")
            summary_parts.append(f"{matrix.failed_count} fail")
            matrix_badge = f"FAIL — {', '.join(summary_parts)}"
        elif matrix.warn_count > 0:
            matrix_badge = (
                f"WARN — {matrix.passed_count}/{matrix.total_count} passed, "
                f"{matrix.warn_count} thermal warn"
            )
        else:
            matrix_badge = f"PASS — {matrix.passed_count}/{matrix.total_count} conditions"

        header_suffix = f" | {result.servo.label}" if result.servo is not None else ""
        lines.append("")
        lines.append(f"Sim-to-Real Deployment Stress Matrix ({matrix_badge}{header_suffix})")

        if matrix.conditions:
            cond_w = max(21, max(len(c.label) for c in matrix.conditions))
            surv_w = max(11, 2 * len(str(result.num_seeds)) + 6)
            s2r_header = (
                f"  {'CONDITION':<{cond_w}}  {'SURVIVAL':>{surv_w}}  {'DIST (m)':>8}  "
                f"{'VS_NOM':>6}  {'RMS_TQ':>7}  {'PEAK_TQ':>7}  {'ENV_OUT%':>8}  STATUS"
            )
            lines.append(s2r_header)
            lines.append("  " + "-" * (len(s2r_header) - 2))
            for c in matrix.conditions:
                surv_str = f"{c.survived}/{c.num_seeds} {100.0 * c.survival_rate:3.0f}%"
                vs_nom_str = (
                    f"{100.0 * c.distance_ratio:5.0f}%"
                    if c.distance_ratio is not None
                    else "    --"
                )
                env_out_str = (
                    f"{c.max_env_out_pct:7.1f}%"
                    if c.max_env_out_pct is not None
                    else "      --"
                )
                status_str = f"{c.status} ({', '.join(c.reasons)})" if c.reasons else c.status
                lines.append(
                    f"  {c.label:<{cond_w}}  {surv_str:>{surv_w}}  {c.distance_mean:+8.3f}  "
                    f"{vs_nom_str:>6}  {c.max_joint_rms_torque:7.3f}  {c.peak_torque:7.3f}  "
                    f"{env_out_str:>8}  {status_str}"
                )

            criteria = (
                f"survival >= {100.0 * matrix.min_survival_rate:.0f}%, "
                f"distance >= {100.0 * matrix.min_distance_ratio:.0f}% nominal, "
                "no instability"
            )
            if result.servo is not None:
                lines.append(
                    f"  Pass criteria: {criteria}, servo OK (worst-joint RMS_TQ & ENV_OUT%)."
                )
            else:
                lines.append(
                    f"  Pass criteria: {criteria} "
                    "(pass --servo <preset> to audit ENV_OUT% & thermal margin)."
                )
            if not matrix.imu_channels_present:
                lines.append(
                    f"  Note: obs_mode='{result.obs_mode}' has no IMU channels; "
                    "IMU noise rows are equivalent to nominal."
                )

    return "\n".join(lines)
