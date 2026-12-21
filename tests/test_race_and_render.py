"""Multi-object race arena and video overlay tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from itwalks.env import ItWalksEnv
from itwalks.race import run_race
from itwalks.registry import get_object_spec
from itwalks.render import draw_video_overlay
from itwalks.scene_builder import build_race_model, compute_object_observation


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
