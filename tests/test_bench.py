"""Headless multi-seed benchmark, telemetry, and implicitfast stability audit tests."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from itwalks.bench import (
    MAX_EXPLICIT_KP_RATIO,
    MAX_EXPLICIT_KV_RATIO,
    SERVO_PRESETS,
    Sim2RealConditionSpec,
    audit_implicitfast_stability,
    benchmark_object,
    default_sim2real_conditions,
    evaluate_joint_feasibility,
    format_benchmark_report,
    resolve_servo_spec,
)
from itwalks.cli import app as cli_app
from itwalks.ppo import PPOConfig, train_ppo
from itwalks.registry import (
    ActuatorConfig,
    DomainRandomizationConfig,
    ObjectSpec,
    get_object_spec,
)
from itwalks.scene_builder import build_single_object_model
from itwalks.urdf_loader import scaffold_urdf_object


def test_bench_stability_audit_thresholds_and_armature_accounting() -> None:
    """Stability audit uses compiled dof_M0 without double-counting armature and flags kp/kv violations."""
    # All four joints attach identical 0.2 kg cubes (I_about_joint = m*(a^2/6 + d^2) ≈ 0.002 + ...),
    # with explicit armature=0.01 so effective inertia is I + 0.01 (~0.01013).
    # At dt = 0.004 s:
    # - kv_ratio = kv * 0.004 / eff_I <= 0.25  <=>  kv <= ~0.633
    # - kp_ratio = kp * 0.004^2 / eff_I <= 0.08  <=>  kp <= ~50.6
    mjcf = """<mujoco model="audit_rig">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <geom type="box" size="0.2 0.2 0.1" mass="5.0"/>
      <body name="l_ok" pos="0.2 0 0">
        <joint name="j_ok" type="hinge" axis="0 1 0" range="-1 1" armature="0.01"/>
        <geom type="box" pos="0 0 0" size="0.02 0.02 0.02" mass="0.2"/>
      </body>
      <body name="l_bad_kv" pos="-0.2 0 0">
        <joint name="j_bad_kv" type="hinge" axis="0 1 0" range="-1 1" armature="0.01"/>
        <geom type="box" pos="0 0 0" size="0.02 0.02 0.02" mass="0.2"/>
      </body>
      <body name="l_bad_kp" pos="0 0.2 0">
        <joint name="j_bad_kp" type="hinge" axis="1 0 0" range="-1 1" armature="0.01"/>
        <geom type="box" pos="0 0 0" size="0.02 0.02 0.02" mass="0.2"/>
      </body>
      <body name="l_motor" pos="0 -0.2 0">
        <joint name="j_motor" type="hinge" axis="1 0 0" range="-1 1" armature="0.01"/>
        <geom type="box" pos="0 0 0" size="0.02 0.02 0.02" mass="0.2"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
    spec = ObjectSpec(
        name="audit_rig",
        display_name="Audit Rig",
        caption="stability audit test",
        format="mjcf",
        model_xml=mjcf,
        spawn_z=0.11,
        episode_steps=10,
        actuators=[
            ActuatorConfig(joint="j_ok", type="position", kp=20.0, kv=0.4, forcerange=(-10.0, 10.0)),
            ActuatorConfig(joint="j_bad_kv", type="position", kp=20.0, kv=2.0, forcerange=(-10.0, 10.0)),
            ActuatorConfig(joint="j_bad_kp", type="position", kp=120.0, kv=0.4, forcerange=(-10.0, 10.0)),
            ActuatorConfig(joint="j_motor", type="motor", gear=1.0, forcerange=(-10.0, 10.0)),
        ],
    )
    model, obj_slice = build_single_object_model(spec)
    audits = {a.joint: a for a in audit_implicitfast_stability(model, obj_slice)}
    assert set(audits.keys()) == {"j_ok", "j_bad_kv", "j_bad_kp", "j_motor"}

    # Verify armature is NOT double-counted: effective_inertia == model.dof_M0[dof] == inertia + armature.
    for jname, audit in audits.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{obj_slice.prefix}{jname}")
        dof = int(model.jnt_dofadr[jid])
        assert audit.armature == pytest.approx(0.01, abs=1e-9)
        assert audit.effective_inertia == pytest.approx(float(model.dof_M0[dof]), abs=1e-9)
        assert audit.inertia + audit.armature == pytest.approx(audit.effective_inertia, abs=1e-9)
        assert audit.dt == pytest.approx(float(model.opt.timestep), abs=1e-9)

    assert audits["j_ok"].kv_ok and audits["j_ok"].kp_ok and audits["j_ok"].ok
    assert audits["j_ok"].kv_ratio <= MAX_EXPLICIT_KV_RATIO
    assert audits["j_ok"].kp_ratio <= MAX_EXPLICIT_KP_RATIO

    assert not audits["j_bad_kv"].kv_ok and audits["j_bad_kv"].kp_ok and not audits["j_bad_kv"].ok
    assert audits["j_bad_kv"].kv_ratio > MAX_EXPLICIT_KV_RATIO

    assert audits["j_bad_kp"].kv_ok and not audits["j_bad_kp"].kp_ok and not audits["j_bad_kp"].ok
    assert audits["j_bad_kp"].kp_ratio > MAX_EXPLICIT_KP_RATIO

    assert audits["j_motor"].kp == 0.0 and audits["j_motor"].kv == 0.0 and audits["j_motor"].ok

    # Running benchmark_object with steps=None uses spec.episode_steps (10) and formats warnings cleanly.
    res = benchmark_object(spec, seeds=2, steps=None, random_policy=True)
    assert res.max_steps == 10
    assert not res.stability_ok
    report = format_benchmark_report(res)
    assert "WARN (kv)" in report
    assert "WARN (kp)" in report
    assert "2/4 joints exceed bounds" in report


def test_bench_random_audit_and_custom_reward_extra_info(tmp_path: Path) -> None:
    """benchmark_object(--random) aggregates desk_lamp extra_info, stability audit, and partial survival."""
    res = benchmark_object("desk_lamp", seeds=3, steps=25, random_policy=True)
    assert res.object_name == "desk_lamp"
    assert res.policy_mode == "random"
    assert res.checkpoint is None
    assert res.num_seeds == 3
    assert res.max_steps == 25
    assert len(res.episodes) == 3
    assert res.stability_ok
    assert len(res.stability_audit) == 3

    # Telemetry invariants
    assert np.isfinite(res.telemetry.max_abs_joint_vel)
    assert res.telemetry.max_abs_joint_vel >= res.telemetry.mean_abs_joint_vel >= 0.0
    assert res.telemetry.max_abs_torque >= res.telemetry.rms_torque >= 0.0
    assert res.telemetry.max_abs_action_delta >= res.telemetry.mean_abs_action_delta > 0.0

    # Custom reward.py extra_info keys are aggregated; standard env keys are excluded.
    for key in ("upright", "non_base_contact", "base_in_air", "bulb_fwd_cos"):
        assert key in res.extra_info
        stats = res.extra_info[key]
        assert stats.min <= stats.mean <= stats.max
    for std_key in ("distance_x", "forward_vel", "y_offset", "unstable"):
        assert std_key not in res.extra_info

    # Verify partial survival, mean episode length, and extra_info filtering on a synthetic custom reward.
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="bench_custom", objects_dir=tmp_path)
    (dest / "reward.py").write_text(
        """from __future__ import annotations

def compute_reward(ctx):
    # Terminate early whenever initial root yaw perturbation pushed heading slightly negative in Y.
    terminate_early = (ctx.step_count >= 4) and (float(ctx.root_rot[1, 0]) < 0.0)
    return (
        2.0,
        terminate_early,
        {
            "custom_score": float(ctx.step_count),
            "flag_bool": ctx.step_count % 2 == 0,
            "ignored_text": "hello",
            "ignored_nan": float("nan"),
        },
    )
""",
        encoding="utf-8",
    )
    custom_spec = get_object_spec("bench_custom", objects_dir=tmp_path)
    custom_res = benchmark_object(custom_spec, seeds=6, steps=10, random_policy=True)
    assert custom_res.num_seeds == 6
    assert 0 <= custom_res.survived <= 6
    assert custom_res.survival_rate == pytest.approx(custom_res.survived / 6.0)
    expected_mean_len = float(np.mean([ep.steps for ep in custom_res.episodes]))
    assert custom_res.episode_length.mean == pytest.approx(expected_mean_len)
    # Every episode ran at least 4 steps and terminated episodes stopped at step 4.
    for ep in custom_res.episodes:
        assert ep.steps == (10 if ep.survived else 4)
        assert ep.episode_return == pytest.approx(2.0 * ep.steps)
    assert "custom_score" in custom_res.extra_info
    assert "flag_bool" in custom_res.extra_info
    assert "ignored_text" not in custom_res.extra_info
    assert "ignored_nan" not in custom_res.extra_info
    # Must serialize cleanly to strict JSON (no NaN / Infinity).
    serialized = json.dumps(custom_res.to_dict(), allow_nan=False)
    parsed = json.loads(serialized)
    assert parsed["object_name"] == "bench_custom"
    assert len(parsed["episodes"]) == 6


def test_bench_trained_checkpoint_and_cli(tmp_path: Path) -> None:
    """`itwalks bench` runs cleanly on trained checkpoints, supports --stochastic/--random/--json, and errors without a checkpoint."""
    missing_dir = tmp_path / "empty_ckpts"
    with pytest.raises(FileNotFoundError, match="--random"):
        benchmark_object("laptop", seeds=1, steps=5, checkpoint_dir=missing_dir)

    ckpt_dir = tmp_path / "ckpts"
    cfg = PPOConfig(
        total_timesteps=64,
        num_envs=1,
        num_steps=32,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=3,
        checkpoint_dir=str(ckpt_dir),
    )
    ckpt_path = train_ppo("laptop", config=cfg)

    runner = CliRunner()

    # 1. Human-readable report with --random on desk_lamp (includes extra_info table).
    res_table = runner.invoke(
        cli_app,
        ["bench", "desk_lamp", "--random", "--seeds", "2", "--steps", "20"],
    )
    assert res_table.exit_code == 0, res_table.output
    assert "Rollout Summary" in res_table.output
    assert "Servo & Hardware Telemetry" in res_table.output
    assert "implicitfast Stability Audit" in res_table.output
    assert "Reward Extra Info" in res_table.output
    assert "bulb_fwd_cos" in res_table.output

    # 2. Machine-readable --json with --random on desk_lamp.
    res_json_random = runner.invoke(
        cli_app,
        ["bench", "desk_lamp", "--random", "--seeds", "2", "--steps", "20", "--json"],
    )
    assert res_json_random.exit_code == 0, res_json_random.output
    payload_rand = json.loads(res_json_random.output)
    assert payload_rand["object_name"] == "desk_lamp"
    assert payload_rand["policy_mode"] == "random"
    assert payload_rand["num_seeds"] == 2
    assert payload_rand["max_steps"] == 20
    assert payload_rand["stability_ok"] is True
    assert "upright" in payload_rand["extra_info"]

    # 3. Trained checkpoint via --checkpoint-dir (deterministic).
    res_det = runner.invoke(
        cli_app,
        [
            "bench",
            "laptop",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--seeds",
            "2",
            "--steps",
            "15",
            "--json",
        ],
    )
    assert res_det.exit_code == 0, res_det.output
    payload_det = json.loads(res_det.output)
    assert payload_det["object_name"] == "laptop"
    assert payload_det["policy_mode"] == "deterministic"
    assert payload_det["checkpoint"] == str(ckpt_path)
    assert payload_det["survived"] == 2
    assert payload_det["survival_rate"] == pytest.approx(1.0)
    assert payload_det["episode_length"]["mean"] == pytest.approx(15.0)
    assert payload_det["extra_info"] == {}

    # 4. Explicit --checkpoint path + --stochastic mode.
    res_stoch = runner.invoke(
        cli_app,
        [
            "bench",
            "laptop",
            "--checkpoint",
            str(ckpt_path),
            "--stochastic",
            "--seeds",
            "2",
            "--steps",
            "15",
            "--json",
        ],
    )
    assert res_stoch.exit_code == 0, res_stoch.output
    payload_stoch = json.loads(res_stoch.output)
    assert payload_stoch["policy_mode"] == "stochastic"
    assert payload_stoch["checkpoint"] == str(ckpt_path)
    assert len(payload_stoch["episodes"]) == 2


def test_bench_per_joint_telemetry_and_gear_scaling() -> None:
    """Per-joint telemetry uses generalized torque (gear * actuator_force) and detects saturation."""
    mjcf = """<mujoco model="geared_rig">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <geom type="box" size="0.2 0.2 0.1" mass="5.0"/>
      <body name="arm_geared" pos="0.2 0 0">
        <joint name="j_geared" type="hinge" axis="0 1 0" range="-1.5 1.5" armature="0.02" damping="0.1"/>
        <geom type="box" pos="0.15 0 0" size="0.15 0.03 0.03" mass="1.0"/>
      </body>
      <body name="arm_direct" pos="-0.2 0 0">
        <joint name="j_direct" type="hinge" axis="0 1 0" range="-1.5 1.5" armature="0.02" damping="0.1"/>
        <geom type="box" pos="-0.15 0 0" size="0.15 0.03 0.03" mass="1.0"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""
    # j_geared is a motor with gear=5.0 and forcerange=(-0.5, 0.5):
    # raw actuator_force clips at +/-0.5, while generalized joint torque reaches +/-2.5 N·m!
    spec = ObjectSpec(
        name="geared_rig",
        display_name="Geared Rig",
        caption="gear scaling test",
        format="mjcf",
        model_xml=mjcf,
        spawn_z=0.11,
        episode_steps=20,
        actuators=[
            ActuatorConfig(
                joint="j_geared",
                type="motor",
                gear=5.0,
                ctrlrange=(-1.0, 1.0),
                forcerange=(-0.5, 0.5),
            ),
            ActuatorConfig(
                joint="j_direct",
                type="position",
                kp=10.0,
                kv=0.2,
                ctrlrange=(-1.0, 1.0),
                forcerange=(-10.0, 10.0),
            ),
        ],
    )
    res = benchmark_object(spec, seeds=2, steps=20, random_policy=True)
    by_joint = {jt.joint: jt for jt in res.joint_telemetry}
    assert set(by_joint.keys()) == {"j_geared", "j_direct"}

    geared = by_joint["j_geared"]
    assert geared.gear == pytest.approx(5.0)
    assert geared.forcerange_torque_limit == pytest.approx(2.5)
    # Generalized torque must reflect gear=5.0 (exceeding raw actuator_force limit 0.5 N).
    assert geared.peak_torque > 2.0
    assert geared.peak_torque <= 2.5 + 1e-6
    assert geared.saturation_pct > 0.0
    assert geared.peak_torque >= geared.p95_torque >= 0.0
    assert geared.peak_torque >= geared.rms_torque >= 0.0
    assert geared.peak_vel >= geared.p95_vel >= 0.0
    assert geared.peak_power >= geared.mean_power >= 0.0
    assert geared.feasibility is None

    # Backward-compatible aggregate telemetry reflects generalized torque too.
    assert res.telemetry.max_abs_torque >= geared.peak_torque - 1e-6

    report = format_benchmark_report(res)
    assert "Per-Joint Torque & Speed" in report
    assert "j_geared" in report
    assert "j_direct" in report

    payload = res.to_dict()
    assert "telemetry" in payload
    assert "joint_telemetry" in payload
    assert len(payload["joint_telemetry"]) == 2
    assert payload["servo"] is None
    assert payload["servo_feasibility_ok"] is None


def test_servo_presets_and_feasibility_classifications() -> None:
    """Built-in presets and custom limits accurately flag OK, THERMAL WARN, and OVERLOAD."""
    for preset_name in ("st3215-7v4", "st3215-12v", "st3215-hs", "xl430", "mg996r"):
        assert preset_name in SERVO_PRESETS
        spec = resolve_servo_spec(servo=preset_name.upper())
        assert spec is not None
        assert spec.stall_torque is not None and spec.stall_torque > 0.0
        assert spec.no_load_rpm is not None and spec.no_load_rpm > 0.0
        assert spec.no_load_rad_s == pytest.approx(spec.no_load_rpm * 2.0 * np.pi / 60.0)
        assert spec.continuous_torque == pytest.approx(spec.stall_torque * 0.30)

    overridden = resolve_servo_spec(servo="st3215-7v4", stall_torque=3.0, continuous_ratio=0.25)
    assert overridden is not None
    assert overridden.stall_torque == pytest.approx(3.0)
    assert overridden.no_load_rpm == pytest.approx(SERVO_PRESETS["st3215-7v4"].no_load_rpm)
    assert overridden.continuous_torque == pytest.approx(0.75)

    with pytest.raises(ValueError, match="Unknown servo preset"):
        resolve_servo_spec(servo="nonexistent-servo")

    servo = resolve_servo_spec(stall_torque=2.0, no_load_rpm=60.0, continuous_ratio=0.30)
    assert servo is not None
    assert servo.no_load_rad_s is not None
    omega_max = servo.no_load_rad_s

    # 1. OK: well inside stall, speed, linear envelope, and continuous thermal limits.
    f_ok = evaluate_joint_feasibility(
        np.array([0.2, 0.4, 0.3]),
        np.array([0.5, 1.0, 0.8]),
        peak_torque=0.4,
        rms_torque=float(np.sqrt(np.mean(np.square([0.2, 0.4, 0.3])))),
        peak_vel=1.0,
        servo=servo,
    )
    assert f_ok.status == "OK"
    assert f_ok.stall_ok and f_ok.speed_ok and f_ok.envelope_ok and f_ok.thermal_ok
    assert f_ok.envelope_violation_pct == pytest.approx(0.0)

    # 2. THERMAL WARN: steady 0.9 N·m at 0 rad/s (inside stall=2.0 and envelope=0.45, exceeds cont=0.60).
    f_therm = evaluate_joint_feasibility(
        np.array([0.9, 0.9, 0.9]),
        np.array([0.0, 0.0, 0.0]),
        peak_torque=0.9,
        rms_torque=0.9,
        peak_vel=0.0,
        servo=servo,
    )
    assert f_therm.status == "THERMAL WARN"
    assert f_therm.stall_ok and f_therm.speed_ok and f_therm.envelope_ok
    assert not f_therm.thermal_ok

    # 3. OVERLOAD from peak torque alone.
    f_tq = evaluate_joint_feasibility(
        np.array([2.2, 0.1]),
        np.array([0.0, 0.0]),
        peak_torque=2.2,
        rms_torque=float(np.sqrt(np.mean(np.square([2.2, 0.1])))),
        peak_vel=0.0,
        servo=servo,
    )
    assert f_tq.status == "OVERLOAD"
    assert not f_tq.stall_ok and not f_tq.envelope_ok

    # 4. OVERLOAD from peak speed alone.
    f_vel = evaluate_joint_feasibility(
        np.array([0.0, 0.0]),
        np.array([omega_max * 1.15, 0.1]),
        peak_torque=0.0,
        rms_torque=0.0,
        peak_vel=omega_max * 1.15,
        servo=servo,
    )
    assert f_vel.status == "OVERLOAD"
    assert f_vel.stall_ok and not f_vel.speed_ok and not f_vel.envelope_ok

    # 5. OVERLOAD from combined torque+speed linear envelope violation even though neither peak exceeds limit!
    f_combo = evaluate_joint_feasibility(
        np.array([1.3, 0.2]),  # 65% of stall (<= 100%)
        np.array([omega_max * 0.55, 0.1]),  # 55% of no-load speed (<= 100%)
        peak_torque=1.3,
        rms_torque=float(np.sqrt(np.mean(np.square([1.3, 0.2])))),
        peak_vel=omega_max * 0.55,
        servo=servo,
    )
    assert f_combo.stall_ok and f_combo.speed_ok
    assert not f_combo.envelope_ok
    assert f_combo.max_envelope_utilization == pytest.approx(1.20)
    assert f_combo.envelope_violation_pct == pytest.approx(50.0)
    assert f_combo.status == "OVERLOAD"

    # End-to-end rollout check: oversized servo passes, tiny servo overloads.
    res_ok = benchmark_object(
        "desk_lamp",
        seeds=1,
        steps=10,
        random_policy=True,
        stall_torque=100.0,
        no_load_rpm=500.0,
    )
    assert res_ok.servo_feasibility_ok is True
    assert all(jt.feasibility is not None and jt.feasibility.status == "OK" for jt in res_ok.joint_telemetry)

    res_over = benchmark_object(
        "desk_lamp",
        seeds=1,
        steps=10,
        random_policy=True,
        stall_torque=0.05,
        no_load_rpm=5.0,
    )
    assert res_over.servo_feasibility_ok is False
    assert any(
        jt.feasibility is not None and jt.feasibility.status == "OVERLOAD"
        for jt in res_over.joint_telemetry
    )


def test_bench_csv_and_plot_exports_and_cli(tmp_path: Path) -> None:
    """`itwalks bench` exports valid per-step CSV and PNG envelope plots with --servo and custom flags."""
    runner = CliRunner()
    csv_file = tmp_path / "out" / "telemetry.csv"
    plot_file = tmp_path / "out" / "envelope.png"

    res = runner.invoke(
        cli_app,
        [
            "bench",
            "desk_lamp",
            "--random",
            "--seeds",
            "2",
            "--steps",
            "12",
            "--servo",
            "st3215-7v4",
            "--csv",
            str(csv_file),
            "--plot",
            str(plot_file),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["servo"]["name"] == "st3215-7v4"
    assert len(payload["joint_telemetry"]) == 3
    for jt in payload["joint_telemetry"]:
        assert jt["feasibility"] is not None
        assert jt["feasibility"]["status"] in ("OK", "THERMAL WARN", "OVERLOAD")

    # Verify CSV structure & math invariants.
    assert csv_file.is_file()
    with csv_file.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == [
        "seed",
        "step",
        "time",
        "joint",
        "pos",
        "vel",
        "torque",
        "power",
        "saturated",
    ]
    expected_steps = sum(ep["steps"] for ep in payload["episodes"])
    assert expected_steps > 0
    assert len(rows) == expected_steps * 3
    seen_joints = {r["joint"] for r in rows}
    assert seen_joints == {"lower_arm_hinge", "upper_arm_hinge", "shade_hinge"}
    for r in rows[:10]:
        vel = float(r["vel"])
        tq = float(r["torque"])
        pwr = float(r["power"])
        assert np.isfinite(float(r["pos"])) and np.isfinite(vel) and np.isfinite(tq)
        assert pwr == pytest.approx(abs(tq * vel), abs=1e-4)
        assert r["saturated"] in ("0", "1")

    # Verify PNG output with Pillow.
    assert plot_file.is_file()
    with Image.open(plot_file) as img:
        assert img.format == "PNG"
        assert img.width >= 800
        assert img.height >= 600
        arr = np.asarray(img)
        assert arr.std() > 1.0

    # Also verify --plot works without --servo (forcerange reference) and terminal table formats servo status.
    plot_no_servo = tmp_path / "forcerange.png"
    res_table = runner.invoke(
        cli_app,
        [
            "bench",
            "desk_lamp",
            "--random",
            "--seeds",
            "1",
            "--steps",
            "8",
            "--stall-torque",
            "2.0",
            "--no-load-rpm",
            "50",
            "--continuous-ratio",
            "0.25",
            "--plot",
            str(plot_no_servo),
        ],
    )
    assert res_table.exit_code == 0, res_table.output
    assert "Per-Joint Torque & Speed" in res_table.output
    assert "ENV_MAX" in res_table.output
    assert "ENV_OUT%" in res_table.output
    assert plot_no_servo.is_file()

    # Forcerange-only plot (no servo spec).
    plot_fr_only = tmp_path / "fr_only.png"
    benchmark_object("desk_lamp", seeds=1, steps=6, random_policy=True, plot_path=plot_fr_only)
    with Image.open(plot_fr_only) as img2:
        assert img2.format == "PNG"
        assert img2.width >= 800


def test_desk_lamp_st3215_spec_stability_and_reward_audit() -> None:
    """desk_lamp_st3215 compiles cleanly, passes implicitfast stability audit, and reports st3215_env_max."""
    spec = get_object_spec("desk_lamp_st3215")
    assert spec.phase_clock_hz == (1.0, 2.0)
    assert spec.default_envs == 16
    assert len(spec.actuators) == 3

    res = benchmark_object(
        "desk_lamp_st3215",
        seeds=2,
        steps=15,
        random_policy=True,
        servo="st3215-hs",
    )
    assert res.stability_ok is True
    assert len(res.stability_audit) == 3
    assert len(res.joint_telemetry) == 3
    assert res.servo is not None and res.servo.name == "st3215-hs"
    assert "st3215_env_max" in res.extra_info
    assert "base_in_air" in res.extra_info


def test_bench_sim2real_default_matrix_and_servo_verdicts() -> None:
    """--sim2real runs the full 10-condition stress matrix and classifies PASS, WARN, and FAIL."""
    default_50hz = default_sim2real_conditions(control_dt=0.02)
    assert [c.name for c in default_50hz] == [
        "nominal",
        "mass_minus_15",
        "mass_plus_15",
        "friction_0.6x",
        "friction_1.4x",
        "latency_1step",
        "latency_2step",
        "imu_noise_0.02",
        "imu_noise_0.05",
        "combined",
    ]
    labels_by_name = {c.name: c.label for c in default_50hz}
    assert "20ms" in labels_by_name["latency_1step"]
    assert "40ms" in labels_by_name["latency_2step"]

    default_25hz = {c.name: c.label for c in default_sim2real_conditions(control_dt=0.04)}
    assert "40ms" in default_25hz["latency_1step"]
    assert "80ms" in default_25hz["latency_2step"]

    # 1. Oversized servo -> all 10 conditions pass on laptop (--random, deterministic 100% survival).
    res_pass = benchmark_object(
        "laptop",
        seeds=2,
        steps=10,
        random_policy=True,
        stall_torque=200.0,
        no_load_rpm=1000.0,
        sim2real=True,
    )
    assert res_pass.sim2real is not None
    matrix = res_pass.sim2real
    assert matrix.total_count == 10
    assert matrix.passed_count == 10
    assert matrix.warn_count == 0
    assert matrix.failed_count == 0
    assert matrix.all_passed is True
    assert matrix.imu_channels_present is True
    nom = matrix.conditions[0]
    assert nom.name == "nominal"
    assert nom.perturbation == {}
    assert nom.distance_mean == pytest.approx(res_pass.distance.mean)
    assert nom.max_env_out_pct == pytest.approx(0.0)
    assert nom.status == "PASS"
    assert nom.passed is True
    assert nom.reasons == []
    # Verify strict JSON serialization (no NaN/Inf).
    payload = json.loads(json.dumps(res_pass.to_dict(), allow_nan=False))
    assert payload["sim2real"]["total_count"] == 10
    assert len(payload["sim2real"]["conditions"]) == 10

    report_pass = format_benchmark_report(res_pass)
    assert "Sim-to-Real Deployment Stress Matrix (PASS — 10/10 conditions" in report_pass
    assert "ENV_OUT%" in report_pass
    assert "Mass -15% (0.85x)" in report_pass
    assert "Mass +15% (1.15x)" in report_pass
    assert "Friction 0.6x" in report_pass
    assert "Friction 1.4x" in report_pass
    assert "Latency 1 step (20ms)" in report_pass
    assert "Latency 2 steps (40ms)" in report_pass
    assert "IMU noise 0.02 std" in report_pass
    assert "IMU noise 0.05 std" in report_pass
    assert "Combined stress" in report_pass

    # 2. Tiny servo -> OVERLOAD FAIL with ENV_OUT% > 0.
    short_conditions = default_50hz[:3]
    res_fail = benchmark_object(
        "laptop",
        seeds=1,
        steps=10,
        random_policy=True,
        stall_torque=0.05,
        no_load_rpm=5.0,
        sim2real_conditions=short_conditions,
    )
    assert res_fail.sim2real is not None
    assert res_fail.sim2real.all_passed is False
    assert res_fail.sim2real.failed_count == 3
    for cond in res_fail.sim2real.conditions:
        assert cond.status == "FAIL"
        assert cond.passed is False
        assert "overload" in cond.reasons
        assert cond.max_env_out_pct is not None and cond.max_env_out_pct > 0.0
    report_fail = format_benchmark_report(res_fail)
    assert "Sim-to-Real Deployment Stress Matrix (FAIL" in report_fail
    assert "FAIL (overload)" in report_fail

    # 3. High stall/speed + tiny continuous_ratio -> THERMAL WARN (no overload, ENV_OUT% == 0).
    res_warn = benchmark_object(
        "laptop",
        seeds=1,
        steps=10,
        random_policy=True,
        stall_torque=200.0,
        no_load_rpm=1000.0,
        continuous_ratio=0.0001,
        sim2real_conditions=short_conditions[:2],
    )
    assert res_warn.sim2real is not None
    assert res_warn.sim2real.failed_count == 0
    assert res_warn.sim2real.warn_count == 2
    assert res_warn.sim2real.all_passed is False
    for cond in res_warn.sim2real.conditions:
        assert cond.status == "WARN"
        assert cond.passed is False
        assert cond.reasons == ["thermal"]
        assert cond.max_env_out_pct == pytest.approx(0.0)
    report_warn = format_benchmark_report(res_warn)
    assert "Sim-to-Real Deployment Stress Matrix (WARN" in report_warn
    assert "WARN (thermal)" in report_warn


def test_bench_sim2real_no_servo_servo_only_dr_isolation_and_validation(tmp_path: Path) -> None:
    """--sim2real handles no-servo mode, servo_only obs_mode, active DR isolation, and invalid args."""
    # 1. No servo spec: ENV_OUT% is None / '--' and hint is printed.
    short_conds = [
        Sim2RealConditionSpec(name="nominal", label="Nominal (1.0x)", category="baseline"),
        Sim2RealConditionSpec(
            name="friction_0.6x",
            label="Friction 0.6x",
            category="friction",
            dr_config=DomainRandomizationConfig(friction_scale=(0.6, 0.6)),
        ),
    ]
    res_no_servo = benchmark_object(
        "laptop",
        seeds=2,
        steps=8,
        random_policy=True,
        sim2real_conditions=short_conds,
    )
    assert res_no_servo.sim2real is not None
    for c in res_no_servo.sim2real.conditions:
        assert c.max_env_out_pct is None
        assert c.servo_status is None
    report_no_servo = format_benchmark_report(res_no_servo)
    assert "pass --servo <preset>" in report_no_servo

    # 2. servo_only obs_mode records imu_channels_present=False and prints the note.
    servo_only_spec = replace(get_object_spec("laptop"), obs_mode="servo_only")
    res_servo_only = benchmark_object(
        servo_only_spec,
        seeds=1,
        steps=6,
        random_policy=True,
        sim2real_conditions=short_conds,
    )
    assert res_servo_only.sim2real is not None
    assert res_servo_only.sim2real.imu_channels_present is False
    assert "obs_mode='servo_only' has no IMU channels" in format_benchmark_report(res_servo_only)

    # 3. Combining domain_randomization=True (with active spec DR) + sim2real still evaluates an
    #    unperturbed nominal baseline inside the matrix.
    dr_spec = replace(
        get_object_spec("laptop"),
        domain_randomization=DomainRandomizationConfig(
            friction_scale=(0.5, 0.5),
            mass_scale=(1.4, 1.4),
        ),
    )
    res_pure_nom = benchmark_object("laptop", seeds=2, steps=10, random_policy=True)
    res_dr_plus_s2r = benchmark_object(
        dr_spec,
        seeds=2,
        steps=10,
        random_policy=True,
        domain_randomization=True,
        sim2real_conditions=short_conds,
    )
    assert res_dr_plus_s2r.sim2real is not None
    matrix_nom = res_dr_plus_s2r.sim2real.conditions[0]
    assert matrix_nom.distance_mean == pytest.approx(res_pure_nom.distance.mean, abs=1e-9)
    assert matrix_nom.rms_torque == pytest.approx(res_pure_nom.telemetry.rms_torque, abs=1e-9)

    # 4. Survival failure verdict on synthetic terminating reward.
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="s2r_fail_surv", objects_dir=tmp_path)
    (dest / "reward.py").write_text(
        """from __future__ import annotations

def compute_reward(ctx):
    return 1.0, ctx.step_count >= 3, {}
""",
        encoding="utf-8",
    )
    surv_spec = get_object_spec("s2r_fail_surv", objects_dir=tmp_path)
    res_surv_fail = benchmark_object(
        surv_spec,
        seeds=2,
        steps=8,
        random_policy=True,
        sim2real_conditions=short_conds[:1],
    )
    assert res_surv_fail.sim2real is not None
    assert res_surv_fail.sim2real.conditions[0].status == "FAIL"
    assert "surv" in res_surv_fail.sim2real.conditions[0].reasons

    # 5. Argument validation.
    with pytest.raises(ValueError, match="sim2real_conditions"):
        benchmark_object("laptop", seeds=1, steps=5, random_policy=True, sim2real_conditions=[])
    with pytest.raises(ValueError, match="sim2real_min_survival"):
        benchmark_object("laptop", seeds=1, steps=5, random_policy=True, sim2real_min_survival=1.5)
    with pytest.raises(ValueError, match="sim2real_min_distance_ratio"):
        benchmark_object(
            "laptop", seeds=1, steps=5, random_policy=True, sim2real_min_distance_ratio=-0.1
        )


def test_bench_sim2real_cli_table_and_json() -> None:
    """`itwalks bench --sim2real` works via CLI in both table and --json modes alongside --servo."""
    runner = CliRunner()

    res_table = runner.invoke(
        cli_app,
        [
            "bench",
            "desk_lamp",
            "--random",
            "--seeds",
            "1",
            "--steps",
            "8",
            "--servo",
            "st3215-hs",
            "--sim2real",
        ],
    )
    assert res_table.exit_code == 0, res_table.output
    assert "Sim-to-Real Deployment Stress Matrix" in res_table.output
    assert "Feetech ST3215-HS (12V)" in res_table.output
    assert "Nominal (1.0x)" in res_table.output
    assert "Combined stress" in res_table.output

    res_json = runner.invoke(
        cli_app,
        [
            "bench",
            "laptop",
            "--random",
            "--seeds",
            "1",
            "--steps",
            "8",
            "--servo",
            "st3215-hs",
            "--sim2real",
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    s2r = payload["sim2real"]
    assert s2r is not None
    assert s2r["total_count"] == 10
    assert s2r["passed_count"] + s2r["warn_count"] + s2r["failed_count"] == 10
    assert s2r["all_passed"] == (s2r["passed_count"] == 10)
    assert [c["name"] for c in s2r["conditions"]] == [
        c.name for c in default_sim2real_conditions()
    ]

    # Without --sim2real, payload["sim2real"] is None.
    res_plain = runner.invoke(
        cli_app,
        ["bench", "laptop", "--random", "--seeds", "1", "--steps", "6", "--json"],
    )
    assert res_plain.exit_code == 0, res_plain.output
    assert json.loads(res_plain.output)["sim2real"] is None
