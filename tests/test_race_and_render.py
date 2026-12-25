"""Multi-object race arena and video overlay tests."""

from __future__ import annotations

import sys
import types
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import yaml
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from itwalks.bench import benchmark_object
from itwalks.cli import app as cli_app
from itwalks.env import ItWalksEnv
from itwalks.ppo import PPOConfig, train_ppo
from itwalks.race import run_race
from itwalks.registry import get_object_spec
from itwalks.render import (
    _layout_title_pill,
    _load_font,
    draw_video_overlay,
    evaluate_interactive,
    render_object_video,
)
from itwalks.scene_builder import build_race_model, compute_object_observation
from itwalks.servo import TorqueHudEntry
from itwalks.urdf_loader import scaffold_urdf_object


def test_race_model_matches_solo_observation_dimensions() -> None:
    racers = ["laptop", "3d_printer", "office_chair", "stapler", "random_blob_4"]
    specs = [get_object_spec(n) for n in racers]
    model, slices = build_race_model(specs, lane_spacing=1.8, chaotic=False)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    for obj_slice in slices:
        solo_env = ItWalksEnv(obj_slice.spec)
        try:
            solo_obs, _ = solo_env.reset(seed=0)
            race_obs = compute_object_observation(
                model, data, obj_slice, np.zeros(len(obj_slice.actuator_ids), dtype=np.float32)
            )
            assert race_obs.shape == solo_obs.shape
            assert len(obj_slice.actuator_ids) == solo_env.act_dim
        finally:
            solo_env.close()


def test_video_overlay_preserves_shape() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    out = draw_video_overlay(
        frame,
        title="Making non-walking objects walk (weirdly)",
        caption="Office chair\nrolls on its casters... then throws itself over",
        badge="Office chair  +1.25m",
        leaderboard=[("Office chair", 1.25), ("Stapler", -0.02)],
    )
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_race_respects_per_object_frame_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_race queries each racer's policy at its own spec.frame_skip cadence."""
    base_laptop = get_object_spec("laptop")
    fast_spec = replace(base_laptop, name="fast_laptop", frame_skip=2)
    slow_spec = replace(base_laptop, name="slow_laptop", frame_skip=5)
    spec_map = {"fast_laptop": fast_spec, "slow_laptop": slow_spec}

    monkeypatch.setattr("itwalks.race.get_object_spec", lambda name: spec_map[name])

    call_counts = [0, 0]
    sentinel_agents = [object(), object()]

    def fake_load_policy(ckpt_path: Path, device: str = "cpu"):
        idx = 0 if "fast_laptop" in str(ckpt_path) else 1
        return sentinel_agents[idx], object(), {}

    def fake_select_action(agent, rms, obs, stochastic: bool = False):
        idx = 0 if agent is sentinel_agents[0] else 1
        call_counts[idx] += 1
        return np.zeros(1, dtype=np.float32)

    monkeypatch.setattr("itwalks.race.load_policy", fake_load_policy)
    monkeypatch.setattr("itwalks.race.select_policy_action", fake_select_action)
    monkeypatch.setattr(Path, "is_file", lambda self: True)

    # 4 steps * tick_substeps(=5 at 50 fps, dt=0.004) = 20 total substeps (0..19):
    # - fast_laptop (frame_skip=2) acts on 0,2,4,...,18 -> 10 calls
    # - slow_laptop (frame_skip=5) acts on 0,5,10,15 -> 4 calls
    results = run_race(
        ["fast_laptop", "slow_laptop"],
        output_path=None,
        steps=4,
        fps=50,
    )
    assert len(results) == 2
    assert call_counts == [10, 4]


def test_eval_render_race_and_bench_honor_checkpoint_phase_clock_hz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eval, render, race, and bench load phase_clock_hz from checkpoints (defaulting legacy to (1.0, 2.5))."""
    import itwalks.bench as bench_mod
    import itwalks.race as race_mod
    import itwalks.render as render_mod

    objects_dir = tmp_path / "objects"
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="clock_laptop", objects_dir=objects_dir)
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["phase_clock_hz"] = [1.0, 2.0]
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))

    # Train a checkpoint with custom phase_clock_hz = (1.0, 2.0), and make a legacy copy without the key.
    ckpt_dir = tmp_path / "ckpts"
    custom_ckpt = train_ppo(
        "clock_laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=21,
            checkpoint_dir=str(ckpt_dir),
        ),
    )
    legacy_ckpt = tmp_path / "legacy_best.pt"
    legacy_state = torch.load(custom_ckpt, map_location="cpu", weights_only=False)
    legacy_state.pop("phase_clock_hz", None)
    torch.save(legacy_state, legacy_ckpt)

    # Change object.yaml to [0.5, 3.0] so any code reading object.yaml instead of checkpoint fails loudly.
    raw_cfg["phase_clock_hz"] = [0.5, 3.0]
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    # 1. render_object_video uses checkpoint's phase_clock_hz (and (1.0, 2.5) for legacy).
    render_clocks: list[tuple[float, float]] = []
    real_env_cls = ItWalksEnv

    def tracking_render_env(*args, **kwargs):
        env = real_env_cls(*args, **kwargs)
        render_clocks.append(env.phase_clock_hz)
        return env

    monkeypatch.setattr(render_mod, "ItWalksEnv", tracking_render_env)

    class _DummyWriter:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def append_data(self, _frame):
            pass

    monkeypatch.setattr(render_mod.imageio, "get_writer", lambda *_a, **_kw: _DummyWriter())
    render_object_video(
        "clock_laptop",
        output_path=tmp_path / "custom.mp4",
        checkpoint_path=custom_ckpt,
        steps=2,
        width=64,
        height=64,
        show_overlay=False,
    )
    render_object_video(
        "clock_laptop",
        output_path=tmp_path / "legacy.mp4",
        checkpoint_path=legacy_ckpt,
        steps=2,
        width=64,
        height=64,
        show_overlay=False,
    )
    assert render_clocks == [(1.0, 2.0), (1.0, 2.5)]

    # 2. evaluate_interactive (eval) uses checkpoint's phase_clock_hz (and (1.0, 2.5) for legacy).
    eval_clocks: list[tuple[float, float]] = []

    def tracking_eval_env(*args, **kwargs):
        env = real_env_cls(*args, **kwargs)
        eval_clocks.append(env.phase_clock_hz)
        return env

    monkeypatch.setattr(render_mod, "ItWalksEnv", tracking_eval_env)
    monkeypatch.setattr(render_mod, "_ensure_mjpython_on_macos", lambda: None)

    class _DummyViewer:
        def __init__(self) -> None:
            self.cam = types.SimpleNamespace(distance=0.0, azimuth=0.0, elevation=0.0, lookat=np.zeros(3))

        def is_running(self) -> bool:
            return False

        def sync(self) -> None:
            pass

    dummy_viewer_mod = types.ModuleType("mujoco.viewer")
    dummy_viewer_mod.launch_passive = lambda *_a, **_kw: nullcontext(_DummyViewer())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mujoco.viewer", dummy_viewer_mod)
    monkeypatch.setattr(mujoco, "viewer", dummy_viewer_mod, raising=False)

    evaluate_interactive("clock_laptop", checkpoint_path=custom_ckpt, steps=2)
    evaluate_interactive("clock_laptop", checkpoint_path=legacy_ckpt, steps=2)
    assert eval_clocks == [(1.0, 2.0), (1.0, 2.5)]

    # 3. benchmark_object (bench) uses checkpoint's phase_clock_hz (and (1.0, 2.5) for legacy).
    bench_clocks: list[tuple[float, float]] = []

    def tracking_bench_env(*args, **kwargs):
        env = real_env_cls(*args, **kwargs)
        bench_clocks.append(env.phase_clock_hz)
        return env

    monkeypatch.setattr(bench_mod, "ItWalksEnv", tracking_bench_env)
    benchmark_object("clock_laptop", seeds=1, steps=2, checkpoint_path=custom_ckpt)
    benchmark_object("clock_laptop", seeds=1, steps=2, checkpoint_path=legacy_ckpt)
    assert bench_clocks == [(1.0, 2.0), (1.0, 2.5)]

    # 4. run_race passes per-racer checkpoint phase_clock_hz (custom and legacy side-by-side).
    legacy_obj_dest = scaffold_urdf_object(laptop_urdf, name="legacy_laptop", objects_dir=objects_dir)
    legacy_obj_cfg = yaml.safe_load((legacy_obj_dest / "object.yaml").read_text(encoding="utf-8"))
    legacy_obj_cfg["phase_clock_hz"] = [0.5, 3.0]
    (legacy_obj_dest / "object.yaml").write_text(
        yaml.safe_dump(legacy_obj_cfg, sort_keys=False), encoding="utf-8"
    )
    legacy_racer_ckpt = ckpt_dir / "legacy_laptop" / "best.pt"
    legacy_racer_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(legacy_state, legacy_racer_ckpt)

    seen_race_clocks: dict[str, set[tuple[float, float]]] = {"clock_laptop": set(), "legacy_laptop": set()}
    real_compute_obs = race_mod.compute_object_observation

    def spy_compute_obs(model, data, obj_slice, prev_action, obs_mode="imu", phase_clock_hz=None):
        assert phase_clock_hz is not None
        seen_race_clocks[obj_slice.spec.name].add(phase_clock_hz)
        return real_compute_obs(
            model,
            data,
            obj_slice,
            prev_action,
            obs_mode=obs_mode,
            phase_clock_hz=phase_clock_hz,
        )

    monkeypatch.setattr(race_mod, "compute_object_observation", spy_compute_obs)
    race_res = run_race(
        ["clock_laptop", "legacy_laptop"],
        output_path=None,
        checkpoint_dir=ckpt_dir,
        steps=3,
    )
    assert len(race_res) == 2 and all(r.trained for r in race_res)
    assert seen_race_clocks["clock_laptop"] == {(1.0, 2.0)}
    assert seen_race_clocks["legacy_laptop"] == {(1.0, 2.5)}


def test_video_overlay_torque_hud_and_default_unchanged() -> None:
    """draw_video_overlay draws live per-joint torque bars when requested and leaves default output unchanged."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    base_a = draw_video_overlay(
        frame,
        title="Desk lamp",
        caption="hops upright",
        badge="+0.42m",
    )
    base_b = draw_video_overlay(
        frame,
        title="Desk lamp",
        caption="hops upright",
        badge="+0.42m",
        torque_hud=None,
    )
    assert np.array_equal(base_a, base_b)

    hud_entries = [
        TorqueHudEntry(joint="lower_arm_hinge", torque=0.3, limit=2.0, saturated=False),
        TorqueHudEntry(joint="upper_arm_hinge", torque=1.3, limit=2.0, saturated=False),
        TorqueHudEntry(joint="shade_hinge", torque=2.2, limit=2.0, saturated=True),
    ]
    with_hud = draw_video_overlay(
        frame,
        title="Desk lamp",
        caption="hops upright",
        badge="+0.42m",
        torque_hud=hud_entries,
        torque_hud_title="TORQUE (st3215-7v4 · 1.95 N·m)",
    )
    assert with_hud.shape == frame.shape
    assert with_hud.dtype == np.uint8
    # Top-right region must contain the rendered torque HUD bars while top-left badge stays identical.
    assert not np.array_equal(with_hud[:, 380:, :], base_a[:, 380:, :])
    assert np.array_equal(with_hud[:100, :140, :], base_a[:100, :140, :])

    # Tiny frames must still render safely without coordinate or font errors.
    tiny = np.zeros((64, 64, 3), dtype=np.uint8)
    tiny_out = draw_video_overlay(tiny, torque_hud=hud_entries)
    assert tiny_out.shape == tiny.shape


def test_render_object_video_torque_hud_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`itwalks render --torque-hud` renders live torque bars while keeping default rendering unchanged."""
    import itwalks.render as render_mod

    captured: list[np.ndarray] = []

    class _CaptureWriter:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def append_data(self, frame: np.ndarray) -> None:
            captured.append(frame.copy())

    monkeypatch.setattr(render_mod.imageio, "get_writer", lambda *_a, **_kw: _CaptureWriter())

    # 1. Default render (torque_hud=False)
    captured.clear()
    render_object_video(
        "desk_lamp",
        output_path=tmp_path / "default.mp4",
        steps=2,
        width=320,
        height=180,
        random_policy=True,
        seed=0,
    )
    default_frames = [f.copy() for f in captured]
    assert len(default_frames) == 2

    # 2. Opt-in torque HUD with forcerange reference
    captured.clear()
    render_object_video(
        "desk_lamp",
        output_path=tmp_path / "hud.mp4",
        steps=2,
        width=320,
        height=180,
        random_policy=True,
        seed=0,
        torque_hud=True,
    )
    hud_frames = [f.copy() for f in captured]
    assert len(hud_frames) == 2
    assert not np.array_equal(hud_frames[0], default_frames[0])

    # 3. Opt-in torque HUD via CLI with --servo preset and custom --stall-torque
    runner = CliRunner()
    captured.clear()
    cli_res = runner.invoke(
        cli_app,
        [
            "render",
            "desk_lamp",
            "--random",
            "--steps",
            "2",
            "--width",
            "320",
            "--height",
            "180",
            "--torque-hud",
            "--servo",
            "st3215-7v4",
            "--out",
            str(tmp_path / "cli_hud.mp4"),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert len(captured) == 2
    assert not np.array_equal(captured[0], default_frames[0])

    captured.clear()
    cli_res_custom = runner.invoke(
        cli_app,
        [
            "render",
            "desk_lamp",
            "--random",
            "--steps",
            "2",
            "--width",
            "320",
            "--height",
            "180",
            "--torque-hud",
            "--stall-torque",
            "2.0",
            "--out",
            str(tmp_path / "cli_custom.mp4"),
        ],
    )
    assert cli_res_custom.exit_code == 0, cli_res_custom.output
    assert len(captured) == 2


def test_video_overlay_long_title_avoids_badge_and_hud_overlap() -> None:
    """Long --title pills never collide with the top-left badge or top-right torque HUD."""
    hud_entries = [
        TorqueHudEntry(joint="lower_arm_hinge", torque=0.4, limit=2.0, saturated=False),
        TorqueHudEntry(joint="upper_arm_hinge", torque=1.2, limit=2.0, saturated=False),
        TorqueHudEntry(joint="shade_hinge", torque=1.9, limit=2.0, saturated=True),
    ]

    long_titles = [
        "Real Desk Lamp (23-part 8mm CF + bulb CAD) — 1.0 Hz Stride Policy Benchmark",
        (
            "Extremely Long Benchmark Title Testing Automatic Font Shrinking, Multi-Line Wrapping, "
            "And Ellipsis Truncation So It Never Collides With Top-Left Or Top-Right Overlays"
        ),
        "SuperLongSingleTokenTitleWithoutAnySpacesAtAll_" + "X" * 80,
    ]

    for w, h, badge in [
        (1280, 720, "+1.62m"),
        (640, 360, "+0.42m"),
        (640, 360, "Office chair  +1.25m"),
    ]:
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        badge_only = draw_video_overlay(frame, badge=badge)
        badge_mask = np.any(badge_only > 0, axis=-1)
        assert badge_mask.any()

        # Recompute exact badge & torque HUD geometry used by draw_video_overlay.
        probe_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        probe_draw = ImageDraw.Draw(probe_img)
        badge_font = _load_font(max(16, h // 32), bold=True)
        bb = probe_draw.textbbox((0, 0), badge, font=badge_font)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        badge_box = (22 - 12, 22 - 8, 22 + bw + 12, 22 + bh + 8)

        hud_margin = max(8, min(20, w // 40))
        hud_target_w = max(220, min(360, int(w * 0.28)))
        hud_box_w = min(hud_target_w, max(48, w - 2 * hud_margin))
        hud_x0 = max(hud_margin, (w - hud_margin) - hud_box_w)

        for title in long_titles:
            # 1. Long title + badge: zero pixels of the title may bleed onto the badge.
            with_title = draw_video_overlay(frame, title=title, badge=badge)
            assert with_title.shape == frame.shape
            assert np.array_equal(with_title[badge_mask], badge_only[badge_mask])
            assert np.any(with_title[~badge_mask] > 0)

            layout_no_hud = _layout_title_pill(probe_draw, title, w, h, badge_box=badge_box)
            px0, py0, px1, py1 = layout_no_hud.box
            assert px0 > badge_box[2] or py0 > badge_box[3]
            assert px1 <= w and py1 > py0

            # 2. Long title + badge + torque HUD: zero badge overlap and stays clear of HUD column.
            with_all = draw_video_overlay(
                frame,
                title=title,
                badge=badge,
                torque_hud=hud_entries,
                torque_hud_title="TORQUE (st3215-7v4 · 1.95 N·m)",
            )
            assert with_all.shape == frame.shape
            assert np.array_equal(with_all[badge_mask], badge_only[badge_mask])

            layout_hud = _layout_title_pill(
                probe_draw, title, w, h, badge_box=badge_box, right_hud_x0=hud_x0
            )
            hx0, hy0, hx1, hy1 = layout_hud.box
            assert hx0 > badge_box[2] or hy0 > badge_box[3]
            # When the span between badge and HUD is wide enough (1280x720 and compact "+0.42m" on 640x360),
            # the title pill stays strictly left of the torque HUD column too.
            if (hud_x0 - max(10, min(16, w // 80))) - (badge_box[2] + max(10, min(16, w // 80))) >= max(
                160, int(w * 0.35)
            ):
                assert hx1 < hud_x0
                # No title pixels may appear inside the torque HUD column at title row heights.
                assert not np.any(with_all[max(0, hy0) : hy1, hud_x0:] > 0)

    # Short titles stay centered across the full frame when clear of both badge and HUD.
    probe_img = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    probe_draw = ImageDraw.Draw(probe_img)
    short_layout = _layout_title_pill(
        probe_draw,
        "Desk lamp",
        1280,
        720,
        badge_box=(10, 14, 115, 52),
        right_hud_x0=902,
    )
    assert abs((short_layout.box[0] + short_layout.box[2]) - 1280) <= 1

    # Ultra-narrow/tiny frames with long titles, badges, and HUDs still render safely.
    for tiny_w, tiny_h in ((320, 180), (64, 64)):
        tiny = np.zeros((tiny_h, tiny_w, 3), dtype=np.uint8)
        out = draw_video_overlay(
            tiny,
            title=long_titles[1],
            badge="+1.25m",
            torque_hud=hud_entries,
        )
        assert out.shape == tiny.shape
        assert out.dtype == np.uint8
