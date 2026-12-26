"""Tests for multi-action object support (`objects/<object>/actions/<action>/` & `--action`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from itwalks.bench import benchmark_object, format_benchmark_report
from itwalks.cli import app as cli_app
from itwalks.collision_audit import check_collision
from itwalks.env import ItWalksEnv
from itwalks.export import default_export_dir, export_policy
from itwalks.ppo import (
    PPOConfig,
    checkpoint_dir_for,
    default_checkpoint_path,
    load_policy,
    train_ppo,
)
from itwalks.registry import (
    get_object_spec,
    list_object_actions,
    validate_action_name,
)
from itwalks.render import render_object_video
from itwalks.urdf_loader import scaffold_urdf_object


def _make_multi_action_object(tmp_path: Path, name: str = "multi_laptop") -> Path:
    """Scaffold a URDF object with a base reward and two named actions (`hop` and `wave`)."""
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    obj_dir = scaffold_urdf_object(laptop_urdf, name=name, objects_dir=tmp_path)

    # Base default reward.py (returns constant 1.0)
    (obj_dir / "reward.py").write_text(
        """from __future__ import annotations

def compute_reward(ctx):
    return 1.0, False, {"reward_tag": 1.0}
""",
        encoding="utf-8",
    )

    # Action 1: `hop` with custom reward.py and action.yaml overrides
    hop_dir = obj_dir / "actions" / "hop"
    hop_dir.mkdir(parents=True)
    (hop_dir / "reward.py").write_text(
        """from __future__ import annotations

def compute_reward(ctx):
    return 10.0, False, {"reward_tag": 10.0}
""",
        encoding="utf-8",
    )
    (hop_dir / "action.yaml").write_text(
        yaml.safe_dump(
            {
                "caption": "hopping laptop action",
                "default_steps": 128,
                "default_envs": 1,
                "default_hidden_dim": 16,
                "episode_steps": 25,
                "phase_clock_hz": [1.0, 2.0],
                "domain_randomization": {
                    "friction_scale": [0.8, 1.2],
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # Action 2: `wave` with reward.py only (inherits base object.yaml)
    wave_dir = obj_dir / "actions" / "wave"
    wave_dir.mkdir(parents=True)
    (wave_dir / "reward.py").write_text(
        """from __future__ import annotations

def compute_reward(ctx):
    return 20.0, False, {"reward_tag": 20.0}
""",
        encoding="utf-8",
    )

    # Noise directories inside actions/ that must be ignored by discovery
    (obj_dir / "actions" / "empty_dir").mkdir(parents=True)
    (obj_dir / "actions" / ".hidden").mkdir(parents=True)
    (obj_dir / "actions" / ".hidden" / "reward.py").write_text("def compute_reward(ctx): return 0.0\n")

    return obj_dir


def test_validate_action_name() -> None:
    for valid in ("hop", "turn_left", "nod-2", "Action_01"):
        assert validate_action_name(valid) == valid

    for invalid in ("", " ", "../hop", "a/b", "a\\b", ".hidden", "has space", "-leading"):
        with pytest.raises(ValueError, match="Invalid action name"):
            validate_action_name(invalid)


def test_action_discovery_and_yaml_override_merging(tmp_path: Path) -> None:
    obj_dir = _make_multi_action_object(tmp_path)

    assert list_object_actions("multi_laptop", objects_dir=tmp_path) == ["hop", "wave"]
    assert list_object_actions(obj_dir) == ["hop", "wave"]
    assert list_object_actions("laptop") == []

    # Base object without action keeps backwards-compatible behavior.
    base_spec = get_object_spec("multi_laptop", objects_dir=tmp_path)
    assert base_spec.action is None
    assert base_spec.reward_path == (obj_dir / "reward.py").resolve()
    assert base_spec.phase_clock_hz == (1.0, 2.5)
    assert base_spec.domain_randomization is None

    # Action with action.yaml merges overrides while sharing parent name & model.
    hop_spec = get_object_spec("multi_laptop", objects_dir=tmp_path, action="hop")
    assert hop_spec.name == "multi_laptop"
    assert hop_spec.action == "hop"
    assert hop_spec.model_path == base_spec.model_path
    assert hop_spec.reward_path == (obj_dir / "actions" / "hop" / "reward.py").resolve()
    assert hop_spec.caption == "hopping laptop action"
    assert hop_spec.default_steps == 128
    assert hop_spec.default_envs == 1
    assert hop_spec.default_hidden_dim == 16
    assert hop_spec.episode_steps == 25
    assert hop_spec.phase_clock_hz == (1.0, 2.0)
    assert hop_spec.domain_randomization is not None
    assert hop_spec.domain_randomization.friction_scale == (0.8, 1.2)

    # Action with reward.py only inherits base object.yaml settings.
    wave_spec = get_object_spec("multi_laptop", objects_dir=tmp_path, action="wave")
    assert wave_spec.action == "wave"
    assert wave_spec.model_path == base_spec.model_path
    assert wave_spec.reward_path == (obj_dir / "actions" / "wave" / "reward.py").resolve()
    assert wave_spec.caption == base_spec.caption
    assert wave_spec.phase_clock_hz == base_spec.phase_clock_hz


def test_action_yaml_reward_fallback_null_and_disallowed_keys(tmp_path: Path) -> None:
    obj_dir = _make_multi_action_object(tmp_path)

    # action.yaml only (no reward.py) inherits parent object's reward.py.
    dr_only = obj_dir / "actions" / "dr_only"
    dr_only.mkdir(parents=True)
    (dr_only / "action.yaml").write_text("caption: dr variant\n", encoding="utf-8")
    dr_spec = get_object_spec("multi_laptop", objects_dir=tmp_path, action="dr_only")
    assert dr_spec.reward_path == (obj_dir / "reward.py").resolve()
    assert dr_spec.caption == "dr variant"

    # Explicit `reward: null` opts back into built-in default_reward.
    default_rew = obj_dir / "actions" / "use_default"
    default_rew.mkdir(parents=True)
    (default_rew / "action.yaml").write_text("reward: null\n", encoding="utf-8")
    def_spec = get_object_spec("multi_laptop", objects_dir=tmp_path, action="use_default")
    assert def_spec.reward_path is None

    # Disallowed keys (`name`, `model`) in action.yaml raise ValueError.
    bad_dir = obj_dir / "actions" / "bad_override"
    bad_dir.mkdir(parents=True)
    (bad_dir / "action.yaml").write_text("model: other.urdf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot override model"):
        get_object_spec("multi_laptop", objects_dir=tmp_path, action="bad_override")

    # Unknown action lists available actions.
    with pytest.raises(KeyError, match="Available actions:.*hop.*wave"):
        get_object_spec("multi_laptop", objects_dir=tmp_path, action="nonexistent")

    # Unsaved procedural blob rejects action cleanly.
    with pytest.raises(KeyError, match="procedural object"):
        get_object_spec("random_blob_4", objects_dir=tmp_path, action="hop")


def test_env_loads_distinct_rewards_per_action(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_multi_action_object(tmp_path)
    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(tmp_path))

    env_base = ItWalksEnv("multi_laptop")
    env_hop = ItWalksEnv("multi_laptop", action="hop")
    env_wave = ItWalksEnv("multi_laptop", action="wave")
    try:
        for env, expected in ((env_base, 1.0), (env_hop, 10.0), (env_wave, 20.0)):
            env.reset(seed=0)
            _, rew, _, _, info = env.step(np.zeros(env.act_dim, dtype=np.float32))
            assert rew == pytest.approx(expected)
            assert info["reward_tag"] == pytest.approx(expected)
    finally:
        env_base.close()
        env_hop.close()
        env_wave.close()

    hop_spec = get_object_spec("multi_laptop", action="hop")
    with pytest.raises(ValueError, match="Conflicting action"):
        ItWalksEnv(hop_spec, action="wave")


def test_checkpoint_and_export_path_helpers(tmp_path: Path) -> None:
    assert checkpoint_dir_for("real_desk_lamp", tmp_path) == tmp_path / "real_desk_lamp"
    assert checkpoint_dir_for("real_desk_lamp", tmp_path, action="hop") == (
        tmp_path / "real_desk_lamp" / "hop"
    )
    assert default_checkpoint_path("real_desk_lamp", tmp_path, action="hop") == (
        tmp_path / "real_desk_lamp" / "hop" / "latest.pt"
    )
    best = tmp_path / "real_desk_lamp" / "hop" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"")
    assert default_checkpoint_path("real_desk_lamp", tmp_path, action="hop") == best

    assert default_export_dir("real_desk_lamp") == Path("exports/real_desk_lamp")
    assert default_export_dir("real_desk_lamp", action="hop") == Path("exports/real_desk_lamp/hop")


def test_train_resume_bench_export_render_and_collision_per_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects_dir = tmp_path / "objects"
    ckpt_dir = tmp_path / "checkpoints"
    _make_multi_action_object(objects_dir)
    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))

    # Train two actions independently (use num_envs=2 for `hop` to verify AsyncVectorEnv workers).
    hop_cfg = PPOConfig(
        total_timesteps=128,
        num_envs=2,
        num_steps=32,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=3,
        checkpoint_dir=str(ckpt_dir),
        eval_interval=1,
        eval_seeds=1,
    )
    hop_ckpt = train_ppo("multi_laptop", config=hop_cfg, action="hop")
    assert hop_ckpt == ckpt_dir / "multi_laptop" / "hop" / "best.pt"
    assert hop_ckpt.is_file()
    _, _, hop_meta = load_policy(hop_ckpt)
    assert hop_meta["object_name"] == "multi_laptop"
    assert hop_meta["action"] == "hop"
    # Verify AsyncVectorEnv actually used hop's reward (10.0 * 25 steps = 250.0)
    assert hop_meta["mean_return"] == pytest.approx(250.0, rel=1e-4)

    wave_cfg = PPOConfig(
        total_timesteps=64,
        num_envs=1,
        num_steps=32,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=4,
        checkpoint_dir=str(ckpt_dir),
        eval_interval=1,
        eval_seeds=1,
        action="wave",
    )
    wave_ckpt = train_ppo("multi_laptop", config=wave_cfg)
    assert wave_ckpt == ckpt_dir / "multi_laptop" / "wave" / "best.pt"
    assert wave_ckpt.is_file()
    _, _, wave_meta = load_policy(wave_ckpt)
    assert wave_meta["action"] == "wave"

    # Resume `hop` without disturbing `wave`.
    hop_resume_cfg = PPOConfig(
        total_timesteps=64,
        num_envs=1,
        num_steps=32,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=5,
        checkpoint_dir=str(ckpt_dir),
        eval_interval=1,
        eval_seeds=1,
        resume=True,
    )
    resumed_hop = train_ppo("multi_laptop", config=hop_resume_cfg, action="hop")
    assert resumed_hop == hop_ckpt

    # Benchmark per action verifies action reward & action field.
    bench_hop = benchmark_object(
        "multi_laptop",
        action="hop",
        seeds=1,
        steps=5,
        checkpoint_dir=ckpt_dir,
    )
    assert bench_hop.action == "hop"
    assert bench_hop.checkpoint == str(hop_ckpt)
    assert bench_hop.extra_info["reward_tag"].mean == pytest.approx(10.0)
    assert "action=hop" in format_benchmark_report(bench_hop)

    bench_wave = benchmark_object(
        "multi_laptop",
        action="wave",
        seeds=1,
        steps=5,
        checkpoint_dir=ckpt_dir,
    )
    assert bench_wave.action == "wave"
    assert bench_wave.checkpoint == str(wave_ckpt)
    assert bench_wave.extra_info["reward_tag"].mean == pytest.approx(20.0)

    # Export per action defaults to exports/<object>/<action>/ when output_dir is omitted.
    monkeypatch.chdir(tmp_path)
    export_res = export_policy("multi_laptop", action="hop", checkpoint_dir=ckpt_dir)
    assert export_res.action == "hop"
    assert export_res.output_dir == Path("exports/multi_laptop/hop")
    payload = json.loads((export_res.output_dir / "policy.json").read_text(encoding="utf-8"))
    assert payload["action"] == "hop"
    assert "Action: hop" in (export_res.output_dir / "policy.h").read_text(encoding="utf-8")
    assert "**Action:** `hop`" in (export_res.output_dir / "README.md").read_text(encoding="utf-8")

    # Render per action uses the action checkpoint.
    render_out = tmp_path / "renders" / "multi_laptop_hop.mp4"
    rendered = render_object_video(
        "multi_laptop",
        action="hop",
        output_path=render_out,
        checkpoint_dir=ckpt_dir,
        steps=4,
        width=160,
        height=120,
    )
    assert rendered == render_out and render_out.is_file()

    # check_collision replays the action checkpoint cleanly.
    coll_res = check_collision(
        "multi_laptop",
        action="hop",
        checkpoint_dir=ckpt_dir,
        steps=4,
        seeds=1,
    )
    assert coll_res.checkpoint == str(hop_ckpt)


def test_cli_list_train_bench_export_with_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects_dir = tmp_path / "objects"
    ckpt_dir = tmp_path / "checkpoints"
    _make_multi_action_object(objects_dir)
    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()

    # Before training: list shows base object + both actions as untrained.
    res_list_before = runner.invoke(cli_app, ["list", "--checkpoint-dir", str(ckpt_dir)])
    assert res_list_before.exit_code == 0, res_list_before.output
    assert "multi_laptop" in res_list_before.output
    assert "└─ hop" in res_list_before.output
    assert "└─ wave" in res_list_before.output
    assert "hopping laptop action" in res_list_before.output

    # Train `hop` via CLI `--action hop` (picks up action.yaml defaults: steps=128, envs=1, hidden_dim=16).
    res_train = runner.invoke(
        cli_app,
        [
            "train",
            "multi_laptop",
            "--action",
            "hop",
            "--rollout-steps",
            "64",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--eval-interval",
            "1",
            "--eval-seeds",
            "1",
        ],
    )
    assert res_train.exit_code == 0, res_train.output
    assert (ckpt_dir / "multi_laptop" / "hop" / "best.pt").is_file()
    assert not (ckpt_dir / "multi_laptop" / "best.pt").exists()

    # After training `hop`: `list` shows `hop` trained while `wave` remains untrained.
    res_list_after = runner.invoke(cli_app, ["list", "--checkpoint-dir", str(ckpt_dir)])
    assert res_list_after.exit_code == 0, res_list_after.output
    lines = res_list_after.output.splitlines()
    hop_line = next(ln for ln in lines if "└─ hop" in ln)
    wave_line = next(ln for ln in lines if "└─ wave" in ln)
    assert "trained (" in hop_line
    assert "untrained" in wave_line

    # `bench --action hop --json` works end-to-end.
    res_bench = runner.invoke(
        cli_app,
        [
            "bench",
            "multi_laptop",
            "--action",
            "hop",
            "--seeds",
            "1",
            "--steps",
            "4",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--json",
        ],
    )
    assert res_bench.exit_code == 0, res_bench.output
    bench_data = json.loads(res_bench.output)
    assert bench_data["action"] == "hop"
    assert bench_data["extra_info"]["reward_tag"]["mean"] == pytest.approx(10.0)

    # `export --action hop` writes to exports/multi_laptop/hop/.
    res_export = runner.invoke(
        cli_app,
        [
            "export",
            "multi_laptop",
            "--action",
            "hop",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    assert res_export.exit_code == 0, res_export.output
    assert (tmp_path / "exports" / "multi_laptop" / "hop" / "policy.h").is_file()
