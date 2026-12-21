"""Headless multi-seed benchmark, telemetry, and implicitfast stability audit tests."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
from typer.testing import CliRunner

from itwalks.bench import (
    MAX_EXPLICIT_KP_RATIO,
    MAX_EXPLICIT_KV_RATIO,
    audit_implicitfast_stability,
    benchmark_object,
    format_benchmark_report,
)
from itwalks.cli import app as cli_app
from itwalks.ppo import PPOConfig, train_ppo
from itwalks.registry import ActuatorConfig, ObjectSpec, get_object_spec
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
