"""CleanRL PPO training, GAE, deterministic eval, and CLI override tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from typer.testing import CliRunner

from itwalks.cli import app as cli_app
from itwalks.env import ItWalksEnv
from itwalks.ppo import (
    DeterministicEvalResult,
    PPOConfig,
    _compute_gae,
    evaluate_policy_deterministic,
    load_policy,
    train_ppo,
)
from itwalks.urdf_loader import scaffold_urdf_object


def test_cleanrl_ppo_smoke_train_and_reload(tmp_path: Path) -> None:
    cfg = PPOConfig(
        total_timesteps=256,
        num_envs=1,
        num_steps=128,
        num_minibatches=4,
        update_epochs=2,
        hidden_dim=32,
        seed=7,
        checkpoint_dir=str(tmp_path),
    )
    ckpt_path = train_ppo("laptop", config=cfg)
    assert ckpt_path.is_file()

    # Verify --resume reloads weights & obs normalizer cleanly.
    resume_cfg = PPOConfig(
        total_timesteps=128,
        num_envs=1,
        num_steps=128,
        num_minibatches=4,
        update_epochs=1,
        seed=8,
        checkpoint_dir=str(tmp_path),
        resume=True,
    )
    resumed_path = train_ppo("laptop", config=resume_cfg)
    assert resumed_path.is_file()

    agent, obs_rms, meta = load_policy(resumed_path)
    assert meta["object_name"] == "laptop"

    env = ItWalksEnv("laptop")
    try:
        obs, _ = env.reset(seed=0)
        norm_obs = torch.tensor(obs_rms.normalize(obs), dtype=torch.float32).unsqueeze(0)
        action = agent.get_deterministic_action(norm_obs).squeeze(0).numpy()
        assert action.shape == (env.act_dim,)
        assert np.all(action >= -1.0) and np.all(action <= 1.0)
    finally:
        env.close()


def test_gae_bootstraps_timeout_truncation_without_leaking_across_episodes() -> None:
    """Timeout truncations bootstrap V(final_obs) while still resetting GAE recursion."""
    gamma = 0.99
    gae_lambda = 0.95
    # 3 steps, 2 envs:
    # - env 0: truncated at step 1 (done at step 2 = 1.0) with final_obs value = 10.0
    # - env 1: truly terminated at step 1 (done at step 2 = 1.0) with bootstrap = 0.0
    rewards = torch.tensor([[1.0, 1.0], [1.0, 1.0], [5.0, 5.0]], dtype=torch.float32)
    values = torch.tensor([[2.0, 2.0], [3.0, 3.0], [4.0, 4.0]], dtype=torch.float32)
    dones = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], dtype=torch.float32)
    bootstraps = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
    next_value = torch.tensor([6.0, 6.0], dtype=torch.float32)
    next_done = torch.tensor([0.0, 0.0], dtype=torch.float32)

    advantages, returns = _compute_gae(
        rewards=rewards,
        values=values,
        dones=dones,
        bootstraps=bootstraps,
        next_value=next_value,
        next_done=next_done,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    # Step 1 (episode boundary): env 0 bootstraps gamma * 10.0; env 1 gets 0 bootstrap.
    # Neither env leaks step 2's advantage backward across the episode boundary.
    expected_adv1_trunc = 1.0 + gamma * 10.0 - 3.0
    expected_adv1_term = 1.0 - 3.0
    assert float(advantages[1, 0]) == pytest.approx(expected_adv1_trunc, rel=1e-5)
    assert float(advantages[1, 1]) == pytest.approx(expected_adv1_term, rel=1e-5)
    assert float(returns[1, 0]) == pytest.approx(1.0 + gamma * 10.0, rel=1e-5)
    assert float(returns[1, 1]) == pytest.approx(1.0, rel=1e-5)

    # Step 0 propagates step 1's advantage with gamma * gae_lambda.
    expected_adv0_trunc = (1.0 + gamma * 3.0 - 2.0) + gamma * gae_lambda * expected_adv1_trunc
    expected_adv0_term = (1.0 + gamma * 3.0 - 2.0) + gamma * gae_lambda * expected_adv1_term
    assert float(advantages[0, 0]) == pytest.approx(expected_adv0_trunc, rel=1e-5)
    assert float(advantages[0, 1]) == pytest.approx(expected_adv0_term, rel=1e-5)


def test_ppo_checkpoint_metric_and_async_same_step_autoreset(tmp_path: Path) -> None:
    """PPO supports configurable checkpoint_metric and AsyncVectorEnv SAME_STEP autoreset."""
    for metric in ("return", "distance"):
        ckpt_dir = tmp_path / metric
        cfg = PPOConfig(
            total_timesteps=256,
            num_envs=2,
            num_steps=64,
            num_minibatches=4,
            update_epochs=1,
            hidden_dim=32,
            seed=11,
            checkpoint_dir=str(ckpt_dir),
            checkpoint_metric=metric,  # type: ignore[arg-type]
        )
        best_path = train_ppo("laptop", config=cfg)
        assert best_path.is_file()
        _, _, meta = load_policy(best_path)
        assert meta["config"]["checkpoint_metric"] == metric

    with pytest.raises(ValueError, match="Unsupported checkpoint_metric"):
        train_ppo(
            "laptop",
            config=PPOConfig(
                total_timesteps=16,
                num_envs=1,
                num_steps=16,
                checkpoint_dir=str(tmp_path / "bad"),
                checkpoint_metric="bogus",  # type: ignore[arg-type]
            ),
        )


def test_cli_train_honors_object_yaml_defaults_and_cli_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit CLI flags override object.yaml defaults; omitted flags inherit object.yaml then PPOConfig."""
    import itwalks.cli as cli_mod

    objects_dir = tmp_path / "objects"
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="tuned_bot", objects_dir=objects_dir)
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["default_steps"] = 320_000
    raw_cfg["default_envs"] = 16
    raw_cfg["default_hidden_dim"] = 128
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    # Also create an object without default_envs / default_hidden_dim to verify fallback to PPOConfig defaults.
    scaffold_urdf_object(laptop_urdf, name="plain_bot", objects_dir=objects_dir)
    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))

    captured: list[tuple[str, PPOConfig]] = []

    def fake_train_ppo(object_name: str, config: PPOConfig | None = None) -> Path:
        assert config is not None
        captured.append((object_name, config))
        return tmp_path / "best.pt"

    monkeypatch.setattr(cli_mod, "train_ppo", fake_train_ppo)
    runner = CliRunner()

    # 1. Omitted flags inherit object.yaml defaults + eval defaults.
    res = runner.invoke(cli_app, ["train", "tuned_bot"])
    assert res.exit_code == 0, res.output
    name, cfg = captured[-1]
    assert name == "tuned_bot"
    assert cfg.total_timesteps == 320_000
    assert cfg.num_envs == 16
    assert cfg.hidden_dim == 128
    assert cfg.eval_interval == 25
    assert cfg.eval_seeds == 3

    # 2. Explicit CLI flags always override object.yaml defaults.
    res = runner.invoke(
        cli_app,
        [
            "train",
            "tuned_bot",
            "--steps",
            "512",
            "--envs",
            "2",
            "--hidden-dim",
            "32",
            "--eval-interval",
            "0",
            "--eval-seeds",
            "5",
        ],
    )
    assert res.exit_code == 0, res.output
    _, cfg = captured[-1]
    assert cfg.total_timesteps == 512
    assert cfg.num_envs == 2
    assert cfg.hidden_dim == 32
    assert cfg.eval_interval == 0
    assert cfg.eval_seeds == 5

    # 3. Unset fields in object.yaml fall back to PPOConfig defaults (envs=8, hidden_dim=64).
    res = runner.invoke(cli_app, ["train", "plain_bot"])
    assert res.exit_code == 0, res.output
    _, cfg = captured[-1]
    assert cfg.num_envs == PPOConfig().num_envs
    assert cfg.hidden_dim == PPOConfig().hidden_dim


def test_deterministic_eval_selects_best_pt_and_supports_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Periodic deterministic evaluation drives best.pt selection and --eval-interval 0 disables it."""
    import itwalks.ppo as ppo_mod

    # 1. Real end-to-end deterministic eval matches reloaded best.pt exactly and preserves obs_rms.
    e2e_dir = tmp_path / "e2e"
    e2e_cfg = PPOConfig(
        total_timesteps=64,
        num_envs=1,
        num_steps=32,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=3,
        checkpoint_dir=str(e2e_dir),
        eval_interval=1,
        eval_seeds=2,
    )
    best_path = train_ppo("laptop", config=e2e_cfg)
    agent, obs_rms, meta = load_policy(best_path)
    assert meta["eval_deterministic"] is True
    assert meta["config"]["eval_interval"] == 1
    assert meta["config"]["eval_seeds"] == 2

    count_before = obs_rms.count
    mean_before = obs_rms.mean.copy()
    env = ItWalksEnv("laptop", obs_mode=meta["obs_mode"])
    try:
        agent.train()
        eval_res_1 = evaluate_policy_deterministic(agent, obs_rms, env, num_seeds=2)
        assert agent.training is True
        eval_res_2 = evaluate_policy_deterministic(agent, obs_rms, env, num_seeds=2)
        assert eval_res_1 == eval_res_2
        assert eval_res_1.mean_return == pytest.approx(meta["mean_return"], rel=1e-5, abs=1e-5)
        assert eval_res_1.mean_distance == pytest.approx(meta["mean_distance"], rel=1e-5, abs=1e-5)
        assert obs_rms.count == count_before
        assert np.allclose(obs_rms.mean, mean_before)
    finally:
        env.close()

    # 2. Synthetic eval scores verify best.pt keeps the highest deterministic eval iteration,
    #    ignores worse subsequent iterations, and runs on cadence + final iteration.
    for metric, scripted in (
        (
            "return",
            [
                DeterministicEvalResult(10.0, 0.2, (10.0,), (0.2,)),
                DeterministicEvalResult(25.0, 0.1, (25.0,), (0.1,)),
                DeterministicEvalResult(12.0, 0.9, (12.0,), (0.9,)),
            ],
        ),
        (
            "distance",
            [
                DeterministicEvalResult(50.0, 0.4, (50.0,), (0.4,)),
                DeterministicEvalResult(10.0, 1.5, (10.0,), (1.5,)),
                DeterministicEvalResult(99.0, 0.8, (99.0,), (0.8,)),
            ],
        ),
    ):
        call_count = 0

        def scripted_eval(
            _agent,
            _obs_rms,
            _env,
            num_seeds: int = 3,
            seed_offset: int = 0,
            device=None,
            results: list[DeterministicEvalResult] = scripted,
        ) -> DeterministicEvalResult:
            nonlocal call_count
            res = results[call_count]
            call_count += 1
            return res

        monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", scripted_eval)
        ckpt_dir = tmp_path / f"scripted_{metric}"
        best = train_ppo(
            "laptop",
            config=PPOConfig(
                total_timesteps=96,
                num_envs=1,
                num_steps=32,
                num_minibatches=2,
                update_epochs=1,
                hidden_dim=16,
                seed=4,
                checkpoint_dir=str(ckpt_dir),
                checkpoint_metric=metric,  # type: ignore[arg-type]
                eval_interval=1,
                eval_seeds=2,
            ),
        )
        assert call_count == 3
        _, _, best_meta = load_policy(best)
        _, _, latest_meta = load_policy(ckpt_dir / "laptop" / "latest.pt")
        # Iteration 2 (global_step=64) won in both cases; iteration 3 (global_step=96) must not overwrite it.
        assert best_meta["global_step"] == 64
        assert best_meta["eval_deterministic"] is True
        assert best_meta["mean_return"] == pytest.approx(scripted[1].mean_return)
        assert best_meta["mean_distance"] == pytest.approx(scripted[1].mean_distance)
        assert latest_meta["global_step"] == 96
        assert latest_meta["mean_return"] == pytest.approx(scripted[2].mean_return)
        assert latest_meta["mean_distance"] == pytest.approx(scripted[2].mean_distance)

    # 3. Cadence eval_interval=2 on 3 iterations evaluates at iter 2 and iter 3 (final), not iter 1.
    cadence_calls = 0

    def counting_eval(
        _agent, _obs_rms, _env, num_seeds: int = 3, seed_offset: int = 0, device=None
    ) -> DeterministicEvalResult:
        nonlocal cadence_calls
        cadence_calls += 1
        return DeterministicEvalResult(float(cadence_calls), 0.1 * cadence_calls, (1.0,), (0.1,))

    monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", counting_eval)
    train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=96,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=5,
            checkpoint_dir=str(tmp_path / "cadence"),
            eval_interval=2,
            eval_seeds=2,
        ),
    )
    assert cadence_calls == 2

    # 4. Resume from deterministic best.pt preserves best_metric and does not overwrite with worse eval.
    resume_calls = 0

    def worse_eval(
        _agent, _obs_rms, _env, num_seeds: int = 3, seed_offset: int = 0, device=None
    ) -> DeterministicEvalResult:
        nonlocal resume_calls
        resume_calls += 1
        return DeterministicEvalResult(0.5, 0.05, (0.5,), (0.05,))

    monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", worse_eval)
    train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=32,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=6,
            checkpoint_dir=str(tmp_path / "cadence"),
            eval_interval=1,
            eval_seeds=2,
            resume=True,
        ),
    )
    # Same eval_seeds=2 on a deterministic checkpoint reuses stored best_metric (no extra baseline eval).
    assert resume_calls == 1
    _, _, preserved_meta = load_policy(tmp_path / "cadence" / "laptop" / "best.pt")
    assert preserved_meta["mean_return"] == pytest.approx(2.0)

    # 5. eval_interval=0 disables deterministic evaluation completely.
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("evaluate_policy_deterministic must not run when eval_interval=0")

    monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", fail_if_called)
    disabled_dir = tmp_path / "disabled"
    disabled_best = train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=7,
            checkpoint_dir=str(disabled_dir),
            eval_interval=0,
        ),
    )
    _, _, disabled_meta = load_policy(disabled_best)
    assert disabled_meta["eval_deterministic"] is False

    # 6. Resuming a non-deterministic checkpoint with eval_interval > 0 runs a baseline eval first.
    legacy_resume_calls = 0

    def legacy_baseline_eval(
        _agent, _obs_rms, _env, num_seeds: int = 3, seed_offset: int = 0, device=None
    ) -> DeterministicEvalResult:
        nonlocal legacy_resume_calls
        legacy_resume_calls += 1
        # Baseline (call 1) gets 5.0; training iter 1 (call 2) gets 2.0 -> should not overwrite.
        score = 5.0 if legacy_resume_calls == 1 else 2.0
        return DeterministicEvalResult(score, score * 0.1, (score,), (score * 0.1,))

    monkeypatch.setattr(ppo_mod, "evaluate_policy_deterministic", legacy_baseline_eval)
    train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=32,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=8,
            checkpoint_dir=str(disabled_dir),
            eval_interval=1,
            eval_seeds=2,
            resume=True,
        ),
    )
    assert legacy_resume_calls == 2
    _, _, still_legacy_meta = load_policy(disabled_best)
    assert still_legacy_meta["eval_deterministic"] is False

    # 7. Validation rejects invalid eval_interval / eval_seeds.
    with pytest.raises(ValueError, match="eval_interval"):
        train_ppo("laptop", config=PPOConfig(total_timesteps=32, num_envs=1, num_steps=32, eval_interval=-1))
    with pytest.raises(ValueError, match="eval_seeds"):
        train_ppo("laptop", config=PPOConfig(total_timesteps=32, num_envs=1, num_steps=32, eval_seeds=0))


def test_domain_randomization_enabled_in_train_but_disabled_in_eval_render_bench(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DR runs during PPO training when configured, but defaults to off in deterministic eval/render/bench."""
    from itwalks.bench import benchmark_object
    from itwalks.render import render_object_video

    objects_dir = tmp_path / "objects"
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="dr_bot", objects_dir=objects_dir)
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["domain_randomization"] = {
        "friction_scale": [0.6, 1.4],
        "mass_scale": [0.85, 1.15],
        "action_delay_steps": 2,
        "imu_noise_std": 0.02,
        "push_interval_steps": 10,
        "push_vel_std": 0.15,
    }
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))

    # 1. PPO training with DR configured runs cleanly (both Sync and eval_env nominal).
    ckpt_dir = tmp_path / "ckpts"
    best_path = train_ppo(
        "dr_bot",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=12,
            checkpoint_dir=str(ckpt_dir),
            eval_interval=1,
            eval_seeds=2,
        ),
    )
    assert best_path.is_file()
    agent, obs_rms, meta = load_policy(best_path)
    assert meta["eval_deterministic"] is True
    assert meta["config"]["domain_randomization"] is True

    # Periodic eval in train_ppo must have used nominal physics (DR disabled).
    nom_env = ItWalksEnv("dr_bot", obs_mode=meta["obs_mode"], domain_randomization=False)
    try:
        nom_eval = evaluate_policy_deterministic(agent, obs_rms, nom_env, num_seeds=2)
        assert nom_eval.mean_return == pytest.approx(meta["mean_return"], rel=1e-5, abs=1e-5)
        assert nom_eval.mean_distance == pytest.approx(meta["mean_distance"], rel=1e-5, abs=1e-5)
    finally:
        nom_env.close()

    # 2. benchmark_object disables DR by default and enables it when explicitly requested.
    bench_default = benchmark_object(
        "dr_bot", seeds=2, steps=20, checkpoint_path=best_path
    )
    bench_nominal_explicit = benchmark_object(
        "dr_bot", seeds=2, steps=20, checkpoint_path=best_path, domain_randomization=False
    )
    bench_with_dr = benchmark_object(
        "dr_bot", seeds=2, steps=20, checkpoint_path=best_path, domain_randomization=True
    )
    assert bench_default.episodes == bench_nominal_explicit.episodes
    assert bench_default.episode_return.mean != pytest.approx(bench_with_dr.episode_return.mean)

    # 3. render_object_video passes domain_randomization=False by default and honors opt-in True.
    import itwalks.render as render_mod

    seen_dr_flags: list[object] = []
    real_env_cls = render_mod.ItWalksEnv

    def tracking_env(*args, **kwargs):
        seen_dr_flags.append(kwargs.get("domain_randomization"))
        return real_env_cls(*args, **kwargs)

    monkeypatch.setattr(render_mod, "ItWalksEnv", tracking_env)
    render_object_video(
        "dr_bot",
        output_path=tmp_path / "nom.mp4",
        checkpoint_path=best_path,
        steps=4,
        width=160,
        height=120,
        show_overlay=False,
    )
    render_object_video(
        "dr_bot",
        output_path=tmp_path / "dr.mp4",
        checkpoint_path=best_path,
        steps=4,
        width=160,
        height=120,
        show_overlay=False,
        domain_randomization=True,
    )
    assert seen_dr_flags == [False, True]

    # 4. CLI flags: train defaults to True and supports --no-domain-randomization;
    #    eval/bench/render default to False and support --domain-randomization.
    import itwalks.cli as cli_mod

    captured_train: list[PPOConfig] = []
    captured_eval: list[bool] = []
    captured_bench: list[bool] = []
    captured_render: list[bool] = []

    monkeypatch.setattr(
        cli_mod, "train_ppo", lambda _name, config=None: (captured_train.append(config), tmp_path / "b.pt")[1]
    )
    monkeypatch.setattr(
        cli_mod,
        "evaluate_interactive",
        lambda **kwargs: captured_eval.append(bool(kwargs["domain_randomization"])),
    )
    monkeypatch.setattr(
        cli_mod,
        "benchmark_object",
        lambda **kwargs: (
            captured_bench.append(bool(kwargs["domain_randomization"])),
            bench_default,
        )[1],
    )
    monkeypatch.setattr(
        cli_mod,
        "render_object_video",
        lambda **kwargs: (
            captured_render.append(bool(kwargs["domain_randomization"])),
            tmp_path / "out.mp4",
        )[1],
    )

    runner = CliRunner()
    assert runner.invoke(cli_app, ["train", "dr_bot"]).exit_code == 0
    assert runner.invoke(cli_app, ["train", "dr_bot", "--no-domain-randomization"]).exit_code == 0
    assert [c.domain_randomization for c in captured_train] == [True, False]

    assert runner.invoke(cli_app, ["eval", "dr_bot"]).exit_code == 0
    assert runner.invoke(cli_app, ["eval", "dr_bot", "--domain-randomization"]).exit_code == 0
    assert captured_eval == [False, True]

    assert runner.invoke(cli_app, ["bench", "dr_bot", "--random"]).exit_code == 0
    assert runner.invoke(cli_app, ["bench", "dr_bot", "--random", "--domain-randomization"]).exit_code == 0
    assert captured_bench == [False, True]

    assert runner.invoke(cli_app, ["render", "dr_bot", "--random"]).exit_code == 0
    assert runner.invoke(cli_app, ["render", "dr_bot", "--random", "--domain-randomization"]).exit_code == 0
    assert captured_render == [False, True]
