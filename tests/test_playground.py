"""Unit and HTTP integration tests for the interactive web-based MuJoCo playground (#70)."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from itwalks.cli import app
from itwalks.playground import (
    _PLAYGROUND_HTML,
    CAMERA_PRESETS,
    MAX_CAMERA_DISTANCE,
    MAX_CAMERA_ELEVATION,
    MIN_CAMERA_DISTANCE,
    MIN_CAMERA_ELEVATION,
    PlaygroundServer,
    PlaygroundSession,
    _FrameHub,
    clamp_ctrl,
    create_playground_app,
    ctrl_to_normalized,
    discover_object_checkpoints,
    normalized_to_ctrl,
    parse_policy_overrides,
)
from itwalks.ppo import (
    ActorCritic,
    PPOConfig,
    RunningMeanStd,
    save_checkpoint,
    select_policy_action,
)
from itwalks.registry import ObsMode, get_object_spec
from itwalks.scene_builder import (
    compute_object_observation,
    describe_observation_layout,
    extract_actuator_labels,
    extract_ctrlrange,
    map_normalized_action,
)


def test_slider_mapping_helpers_roundtrip_and_clamping() -> None:
    assert clamp_ctrl(0.5, -1.0, 1.0) == pytest.approx(0.5)
    assert clamp_ctrl(-5.0, 0.04, 1.85) == pytest.approx(0.04)
    assert clamp_ctrl(9.0, 0.04, 1.85) == pytest.approx(1.85)

    with pytest.raises(ValueError, match="finite"):
        clamp_ctrl(float("nan"), -1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        clamp_ctrl(float("inf"), -1.0, 1.0)

    # Asymmetric range like stapler [0.04, 1.85]
    assert ctrl_to_normalized(0.04, 0.04, 1.85) == pytest.approx(-1.0)
    assert ctrl_to_normalized(1.85, 0.04, 1.85) == pytest.approx(1.0)
    mid = 0.5 * (0.04 + 1.85)
    assert ctrl_to_normalized(mid, 0.04, 1.85) == pytest.approx(0.0)
    assert normalized_to_ctrl(0.0, 0.04, 1.85) == pytest.approx(mid)
    assert normalized_to_ctrl(-2.0, 0.04, 1.85) == pytest.approx(0.04)
    assert normalized_to_ctrl(2.0, 0.04, 1.85) == pytest.approx(1.85)

    # Degenerate zero-span range should map cleanly to 0.0.
    assert ctrl_to_normalized(0.5, 0.5, 0.5) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="finite"):
        normalized_to_ctrl(float("nan"), -1.0, 1.0)


@pytest.mark.parametrize(
    ("object_name", "expected_min_joints"),
    [
        ("stapler", 1),
        ("real_desk_lamp", 3),
        ("office_chair", 3),
        ("random_blob_4", 4),
    ],
)
def test_playground_dynamic_joint_discovery_across_objects(
    object_name: str,
    expected_min_joints: int,
) -> None:
    session = PlaygroundSession(object_name, width=160, height=120, seed=0)
    try:
        expected_labels = extract_actuator_labels(session.env.model, session.env.obj_slice)
        expected_bounds = extract_ctrlrange(session.env.obj_slice)
        state = session.get_state()

        assert len(session.joint_specs) == len(expected_labels)
        assert len(session.joint_specs) >= expected_min_joints
        assert len(state["joints"]) == len(expected_labels)

        for idx, (spec, joint_dict, exp_label, exp_bound) in enumerate(
            zip(session.joint_specs, state["joints"], expected_labels, expected_bounds, strict=True)
        ):
            assert spec.index == idx
            assert spec.label == exp_label
            assert joint_dict["label"] == exp_label
            assert spec.ctrl_low == pytest.approx(exp_bound[0])
            assert spec.ctrl_high == pytest.approx(exp_bound[1])
            assert spec.ctrl_low <= spec.neutral <= spec.ctrl_high
            assert spec.ctrl_low <= joint_dict["target"] <= spec.ctrl_high
            assert math.isfinite(joint_dict["position"])
            assert math.isfinite(joint_dict["torque"])
    finally:
        session.close()


def test_playground_joint_control_updates_and_physics_response() -> None:
    session = PlaygroundSession("real_desk_lamp", width=160, height=120, servo="st3215-hs", seed=0)
    try:
        assert session.servo_spec is not None
        assert len(session.joint_specs) == 3

        # Single-joint update clamps out-of-bounds input cleanly.
        spec0 = session.joint_specs[0]
        state = session.set_target(0, spec0.ctrl_high + 10.0)
        assert state["joints"][0]["target"] == pytest.approx(spec0.ctrl_high)
        assert state["joints"][0]["torque_limit"] == pytest.approx(session.servo_spec.stall_torque)

        # Command a noticeable target angle on joint 0 and step physics; joint should move toward it.
        cmd_angle = 0.65
        session.set_target(0, cmd_angle)
        for _ in range(30):
            assert session.step_once()

        after = session.get_state()
        assert after["step_count"] == 30
        assert after["sim_time"] > 0.0
        assert after["joints"][0]["position"] > 0.35
        assert math.isfinite(after["joints"][0]["torque"])
        assert after["joints"][0]["utilization"] is not None

        # Bulk normalized targets map cleanly into [ctrl_low, ctrl_high].
        norm_state = session.set_normalized_targets([-1.0, 0.0, 1.0])
        for idx, expected_norm in enumerate((-1.0, 0.0, 1.0)):
            assert norm_state["joints"][idx]["normalized_target"] == pytest.approx(
                expected_norm, abs=1e-6
            )

        # Zero/neutral resets all targets to clamped neutral values.
        zero_state = session.zero_joints()
        for spec, j in zip(session.joint_specs, zero_state["joints"], strict=True):
            assert j["target"] == pytest.approx(spec.neutral)

        # Invalid indices and lengths raise explicit errors.
        with pytest.raises(IndexError):
            session.set_target(99, 0.0)
        with pytest.raises(ValueError, match="Expected 3"):
            session.set_targets([0.0, 0.1])
    finally:
        session.close()


def test_playground_pause_step_reset_and_camera_controls() -> None:
    session = PlaygroundSession("stapler", width=160, height=120, seed=0)
    try:
        # Stapler ctrlrange is [0.04, 1.85], so neutral clamps to 0.04.
        assert session.joint_specs[0].neutral == pytest.approx(0.04)

        session.set_paused(True)
        assert session.paused is True
        assert session.step_once() is False
        assert session.get_state()["step_count"] == 0

        # Single-step works while paused via force=True.
        assert session.step_once(force=True) is True
        assert session.get_state()["step_count"] == 1

        session.toggle_pause()
        assert session.paused is False
        assert session.step_once() is True
        assert session.get_state()["step_count"] == 2

        # Reset restores step_count and sim_time to zero.
        reset_state = session.reset()
        assert reset_state["step_count"] == 0
        assert reset_state["sim_time"] == pytest.approx(0.0)

        # Camera presets, orbit, zoom, and follow toggle.
        for preset in CAMERA_PRESETS:
            cam = session.update_camera(preset=preset)["camera"]
            assert MIN_CAMERA_ELEVATION <= cam["elevation"] <= MAX_CAMERA_ELEVATION
            assert MIN_CAMERA_DISTANCE <= cam["distance"] <= MAX_CAMERA_DISTANCE

        cam_orbit = session.update_camera(
            delta_azimuth=30.0,
            delta_elevation=-100.0,
            zoom_factor=0.01,
            follow=False,
        )["camera"]
        assert cam_orbit["elevation"] == pytest.approx(MIN_CAMERA_ELEVATION)
        assert cam_orbit["distance"] == pytest.approx(MIN_CAMERA_DISTANCE)
        assert cam_orbit["follow"] is False

        with pytest.raises(ValueError, match="Unknown camera preset"):
            session.update_camera(preset="invalid_angle")
    finally:
        session.close()


def _http_json(url: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_playground_http_server_endpoints_and_mjpeg_stream() -> None:
    session = PlaygroundSession("office_chair", width=160, height=120, seed=0)
    try:
        with PlaygroundServer(session, host="127.0.0.1", port=0) as server:
            # Render & publish an initial frame on the owner thread.
            jpeg = server.publish_current_frame()
            assert jpeg[:2] == b"\xff\xd8"  # JPEG SOI marker

            # 1. Index HTML
            with urllib.request.urlopen(server.url, timeout=5) as resp:
                html = resp.read().decode("utf-8")
                assert resp.status == 200
                assert "ItWalks Playground" in html
                assert "/stream.mjpg" in html

            # 2. State JSON
            status, state = _http_json(f"{server.url}api/state")
            assert status == 200
            assert state["object_name"] == "office_chair"
            assert len(state["joints"]) == 3

            # 3. Single-joint POST + bulk POST
            status, updated = _http_json(
                f"{server.url}api/joints", {"index": 1, "value": 0.75}
            )
            assert status == 200
            assert updated["joints"][1]["target"] == pytest.approx(0.75)

            # 4. Control POST (pause -> step -> zero -> reset)
            _, paused = _http_json(f"{server.url}api/control", {"action": "pause"})
            assert paused["paused"] is True
            _, stepped = _http_json(f"{server.url}api/control", {"action": "step"})
            assert stepped["step_count"] == 1
            _, zeroed = _http_json(f"{server.url}api/control", {"action": "zero"})
            assert zeroed["joints"][1]["target"] == pytest.approx(0.0)
            _, reset = _http_json(f"{server.url}api/control", {"action": "reset"})
            assert reset["step_count"] == 0

            # 5. Camera POST
            _, cam_resp = _http_json(f"{server.url}api/camera", {"preset": "top", "follow": False})
            assert cam_resp["camera"]["elevation"] == pytest.approx(-85.0)
            assert cam_resp["camera"]["follow"] is False

            # 6. Single JPEG frame endpoint
            with urllib.request.urlopen(f"{server.url}frame.jpg", timeout=5) as resp:
                frame_bytes = resp.read()
                assert resp.status == 200
                assert frame_bytes[:2] == b"\xff\xd8"

            # 7. MJPEG multipart stream yields a complete framed JPEG matching the published frame
            with urllib.request.urlopen(f"{server.url}stream.mjpg", timeout=5) as resp:
                assert resp.status == 200
                assert "multipart/x-mixed-replace" in resp.headers.get("Content-Type", "")
                boundary_line = resp.readline()
                assert boundary_line == b"--frame\r\n"
                ctype_line = resp.readline()
                assert ctype_line == b"Content-Type: image/jpeg\r\n"
                clen_line = resp.readline()
                assert clen_line.startswith(b"Content-Length:")
                frame_len = int(clen_line.split(b":", 1)[1].strip())
                assert resp.readline() == b"\r\n"
                streamed_jpeg = resp.read(frame_len)
                assert streamed_jpeg == jpeg

            # 8. Invalid endpoint returns 404; invalid payload returns 400
            with pytest.raises(urllib.error.HTTPError) as exc_404:
                urllib.request.urlopen(f"{server.url}api/does_not_exist", timeout=5)
            assert exc_404.value.code == 404

            with pytest.raises(urllib.error.HTTPError) as exc_400:
                _http_json(f"{server.url}api/joints", {"index": 999, "value": 0.0})
            assert exc_400.value.code == 400
    finally:
        session.close()


def test_playground_fastapi_app_testclient_routes() -> None:
    session = PlaygroundSession("real_desk_lamp", width=160, height=120, servo="st3215-hs", seed=0)
    hub = _FrameHub()
    try:
        client = TestClient(create_playground_app(session, hub))

        # Before any frame is published, /frame.jpg returns 503.
        assert client.get("/frame.jpg").status_code == 503

        # Index HTML and state JSON.
        res_html = client.get("/")
        assert res_html.status_code == 200
        assert "ItWalks Playground" in res_html.text

        res_state = client.get("/api/state")
        assert res_state.status_code == 200
        assert res_state.json()["object_name"] == "real_desk_lamp"
        assert len(res_state.json()["joints"]) == 3

        # Joint update via bulk targets + validation errors.
        res_j = client.post("/api/joints", json={"targets": [-0.1, 0.4, -1.2]})
        assert res_j.status_code == 200
        assert res_j.json()["joints"][2]["target"] == pytest.approx(-1.2)
        assert client.post("/api/joints", json={}).status_code == 400
        assert client.post("/api/joints", json={"index": 99, "value": 0.0}).status_code == 400

        # Controls and camera.
        assert client.post("/api/control", json={"action": "pause"}).json()["paused"] is True
        assert client.post("/api/control", json={"action": "unknown"}).status_code == 400
        assert client.post("/api/camera", json={"preset": "side"}).json()["camera"]["azimuth"] == pytest.approx(90.0)
        assert client.post("/api/camera", json={"preset": "bad"}).status_code == 400

        # Published JPEG frame served cleanly.
        jpeg = session.render_jpeg()
        hub.publish(jpeg)
        res_jpg = client.get("/frame.jpg")
        assert res_jpg.status_code == 200
        assert res_jpg.content == jpeg
    finally:
        hub.close()
        session.close()


def test_playground_cli_wires_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def fake_run_playground(**kwargs: Any) -> None:
        captured.update(kwargs)

    ckpt_file = tmp_path / "custom.pt"
    ckpt_dir = tmp_path / "ckpts"
    wave_file = tmp_path / "wave.pt"
    spin_file = tmp_path / "spin.pt"

    monkeypatch.setattr("itwalks.cli.run_playground", fake_run_playground)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "playground",
            "real_desk_lamp",
            "--checkpoint",
            str(ckpt_file),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--policy",
            f"wave={wave_file}",
            "--policy",
            f"spin={spin_file}",
            "--stochastic",
            "--host",
            "0.0.0.0",
            "--port",
            "9123",
            "--width",
            "800",
            "--height",
            "500",
            "--fps",
            "24",
            "--servo",
            "st3215-hs",
            "--seed",
            "7",
            "--no-open",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured == {
        "object_name": "real_desk_lamp",
        "checkpoint_path": ckpt_file,
        "checkpoint_dir": ckpt_dir,
        "policies": [("wave", wave_file), ("spin", spin_file)],
        "stochastic": True,
        "host": "0.0.0.0",
        "port": 9123,
        "width": 800,
        "height": 500,
        "fps": 24,
        "servo": "st3215-hs",
        "seed": 7,
        "open_browser": False,
    }

    bad_policy_res = runner.invoke(app, ["playground", "real_desk_lamp", "--policy", "no_equals"])
    assert bad_policy_res.exit_code == 1


def test_playground_render_rgb_shape_and_non_empty() -> None:
    session = PlaygroundSession("real_desk_lamp", width=160, height=120, seed=0)
    try:
        rgb = session.render_rgb()
        assert rgb.shape == (120, 160, 3)
        assert rgb.dtype == np.uint8
        assert int(rgb.max()) > int(rgb.min())
    finally:
        session.close()


def _make_test_checkpoint(
    path: Path,
    object_name: str = "real_desk_lamp",
    *,
    obs_mode: ObsMode = "imu",
    phase_clock_hz: tuple[float, float] = (1.0, 2.0),
    hidden_dim: int = 32,
    ctrlrange: list[list[float]] | None = None,
    actor_bias: list[float] | None = None,
    logstd: float = -0.5,
    legacy_no_phase_clock: bool = False,
) -> Path:
    spec = get_object_spec(object_name)
    probe = PlaygroundSession(object_name, width=64, height=64, seed=0)
    try:
        num_joints = len(probe.env.obj_slice.joint_qpos_adrs)
        act_dim = len(probe.joint_specs)
        actual_ctrlrange = extract_ctrlrange(probe.env.obj_slice)
    finally:
        probe.close()

    layout = describe_observation_layout(obs_mode, num_joints, act_dim)
    obs_dim = sum(int(entry["size"]) for entry in layout)
    if legacy_no_phase_clock:
        obs_dim -= 4

    torch.manual_seed(1234)
    agent = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden_dim=hidden_dim)
    with torch.no_grad():
        agent.actor_logstd.fill_(logstd)
        if actor_bias is not None:
            # Force the final linear layer to emit a strong deterministic bias pre-Tanh.
            final_linear = agent.actor_mean[-2]
            assert isinstance(final_linear, torch.nn.Linear)
            final_linear.weight.zero_()
            final_linear.bias.copy_(torch.tensor(actor_bias, dtype=torch.float32))
    obs_rms = RunningMeanStd(shape=(obs_dim,))
    obs_rms.mean[:] = 0.05
    obs_rms.var[:] = 1.25
    obs_rms.count = 100.0

    if legacy_no_phase_clock:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "object_name": spec.name,
                "obs_mode": obs_mode,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "hidden_dim": hidden_dim,
                "model_state_dict": agent.state_dict(),
                "obs_rms": obs_rms.state_dict(),
                "mean_distance": 1.23,
            },
            path,
        )
        return path

    cfg = PPOConfig(hidden_dim=hidden_dim, obs_mode=obs_mode)
    save_checkpoint(
        path=path,
        agent=agent,
        obs_rms=obs_rms,
        spec=spec,
        config=cfg,
        global_step=10_000,
        mean_distance=1.5,
        mean_return=42.0,
        obs_mode=obs_mode,
        phase_clock_hz=phase_clock_hz,
        ctrlrange=actual_ctrlrange if ctrlrange is None else ctrlrange,
    )
    return path


@pytest.mark.parametrize("obs_mode", ["full", "imu", "servo_only"])
def test_playground_policy_loads_all_obs_modes_and_runs_closed_loop(
    tmp_path: Path, obs_mode: ObsMode
) -> None:
    ckpt = _make_test_checkpoint(
        tmp_path / f"lamp_{obs_mode}.pt",
        "real_desk_lamp",
        obs_mode=obs_mode,
        phase_clock_hz=(1.0, 2.5),
    )
    session = PlaygroundSession(
        "real_desk_lamp",
        width=160,
        height=120,
        seed=0,
        checkpoint_path=ckpt,
    )
    try:
        state = session.get_state()
        assert state["policy"]["loaded"] is True
        assert state["policy"]["active"] is False
        assert state["policy"]["obs_mode"] == obs_mode
        assert state["policy"]["phase_clock_hz"] == [1.0, 2.5]
        assert state["policy"]["warnings"] == []

        session.set_policy_active(True)
        for _ in range(5):
            assert session.step_once()
        after = session.get_state()
        assert after["policy"]["active"] is True
        assert after["policy"]["step_count"] == 5
        assert after["policy"]["phase_time"] == pytest.approx(5 * session.env.dt)
    finally:
        session.close()


def test_playground_policy_auto_load_legacy_and_validation(tmp_path: Path) -> None:
    # Missing auto-load directory starts cleanly with no policy loaded.
    empty_session = PlaygroundSession(
        "real_desk_lamp", width=160, height=120, seed=0, checkpoint_dir=tmp_path
    )
    try:
        assert empty_session.policy is None
        assert empty_session.get_state()["policy"]["loaded"] is False
        with pytest.raises(ValueError, match="No policy checkpoint"):
            empty_session.set_policy_active(True)
    finally:
        empty_session.close()

    # Auto-load checkpoints/<object>/best.pt when present.
    auto_best = tmp_path / "real_desk_lamp" / "best.pt"
    _make_test_checkpoint(auto_best, "real_desk_lamp", obs_mode="imu")
    auto_session = PlaygroundSession(
        "real_desk_lamp", width=160, height=120, seed=0, checkpoint_dir=tmp_path
    )
    try:
        assert auto_session.policy is not None
        assert Path(auto_session.policy.path) == auto_best
    finally:
        auto_session.close()

    # Legacy checkpoint without phase_clock_hz, ctrlrange, or trailing 4-dim phase clock loads & runs.
    legacy_ckpt = _make_test_checkpoint(
        tmp_path / "legacy.pt",
        "real_desk_lamp",
        obs_mode="imu",
        legacy_no_phase_clock=True,
    )
    legacy_session = PlaygroundSession(
        "real_desk_lamp", width=160, height=120, seed=0, checkpoint_path=legacy_ckpt
    )
    try:
        assert legacy_session.policy is not None
        assert legacy_session.policy.phase_clock_hz == (1.0, 2.5)
        legacy_session.set_policy_active(True)
        assert legacy_session.step_once()
    finally:
        legacy_session.close()

    # Missing explicit path raises FileNotFoundError.
    with pytest.raises(FileNotFoundError, match="not found"):
        PlaygroundSession(
            "real_desk_lamp",
            width=160,
            height=120,
            checkpoint_path=tmp_path / "does_not_exist.pt",
        )

    # Mismatched act_dim (1-joint stapler checkpoint loaded on 3-joint real_desk_lamp) raises ValueError.
    stapler_ckpt = _make_test_checkpoint(tmp_path / "stapler.pt", "stapler", obs_mode="imu")
    lamp_session = PlaygroundSession("real_desk_lamp", width=160, height=120, seed=0)
    try:
        with pytest.raises(ValueError, match="act_dim"):
            lamp_session.load_policy_checkpoint(stapler_ckpt)
    finally:
        lamp_session.close()


def test_playground_ctrlrange_drift_warning_emitted_and_surfaced(tmp_path: Path) -> None:
    drifted_ckpt = _make_test_checkpoint(
        tmp_path / "drifted.pt",
        "real_desk_lamp",
        obs_mode="imu",
        ctrlrange=[[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]],
    )
    session = PlaygroundSession("real_desk_lamp", width=160, height=120, seed=0)
    try:
        with pytest.warns(UserWarning, match="ctrlrange drift"):
            state = session.load_policy_checkpoint(drifted_ckpt)
        warnings_list = state["policy"]["warnings"]
        assert len(warnings_list) >= 1
        assert any("ctrlrange drift" in msg for msg in warnings_list)
    finally:
        session.close()


def test_playground_hold_to_run_transitions_phase_clock_prev_action_and_stochastic(
    tmp_path: Path,
) -> None:
    ckpt = _make_test_checkpoint(
        tmp_path / "lamp_policy.pt",
        "real_desk_lamp",
        obs_mode="imu",
        phase_clock_hz=(1.0, 2.0),
        logstd=0.2,
    )
    session = PlaygroundSession("real_desk_lamp", width=160, height=120, seed=0, checkpoint_path=ckpt)
    try:
        # Pose manually and advance sim_time so data.time > 0 before pressing hold.
        posed_targets = [-0.25, 0.35, -0.4]
        session.set_targets(posed_targets)
        for _ in range(12):
            assert session.step_once()
        assert session.get_state()["sim_time"] == pytest.approx(12 * session.env.dt)

        expected_prev_action = np.array(
            [
                ctrl_to_normalized(val, spec.ctrl_low, spec.ctrl_high)
                for val, spec in zip(posed_targets, session.joint_specs, strict=True)
            ],
            dtype=np.float32,
        )

        # Press hold: local phase clock starts at 0.0 and prev_action syncs from posed targets.
        pressed = session.set_policy_active(True)
        assert pressed["policy"]["active"] is True
        assert pressed["policy"]["step_count"] == 0
        assert pressed["policy"]["phase_time"] == pytest.approx(0.0)
        np.testing.assert_allclose(session._policy_prev_action, expected_prev_action, atol=1e-6)

        # Independently compute the exact first closed-loop policy target before stepping.
        assert session.policy is not None
        expected_obs = compute_object_observation(
            session.env.model,
            session.env.data,
            session.env.obj_slice,
            expected_prev_action,
            obs_mode="imu",
            phase_clock_hz=(1.0, 2.0),
            phase_time=0.0,
        )
        expected_action = select_policy_action(
            session.policy.agent, session.policy.obs_rms, expected_obs, stochastic=False
        )
        expected_ctrl = map_normalized_action(session.env.obj_slice, expected_action)

        assert session.step_once()
        np.testing.assert_allclose(session.targets, expected_ctrl, atol=1e-6)
        assert session.get_state()["policy"]["step_count"] == 1
        assert session.get_state()["policy"]["phase_time"] == pytest.approx(session.env.dt)

        # Repeated hold heartbeat while already active must NOT reset the local phase clock.
        heartbeat = session.set_policy_active(True, lease_seconds=5.0)
        assert heartbeat["policy"]["step_count"] == 1
        assert heartbeat["policy"]["phase_time"] == pytest.approx(session.env.dt)

        # Stochastic mode produces sampled actions differing from deterministic mean.
        session.set_stochastic(True)
        assert session.stochastic is True
        torch.manual_seed(999)
        obs_before = compute_object_observation(
            session.env.model,
            session.env.data,
            session.env.obj_slice,
            session._policy_prev_action,
            obs_mode="imu",
            phase_clock_hz=(1.0, 2.0),
            phase_time=float(session.env.dt),
        )
        det_ctrl = map_normalized_action(
            session.env.obj_slice,
            select_policy_action(
                session.policy.agent, session.policy.obs_rms, obs_before, stochastic=False
            ),
        )
        assert session.step_once()
        assert not np.allclose(session.targets, det_ctrl, atol=1e-4)

        # Lease timeout automatically releases policy on next step_once.
        session.set_policy_active(True, lease_seconds=0.005)
        time.sleep(0.02)
        assert session.step_once()
        assert session.policy_active is False
    finally:
        session.close()


def test_playground_release_handoff_syncs_sliders_to_current_joints_without_jump(
    tmp_path: Path,
) -> None:
    # Strong positive bias drives all joints toward their upper ctrl limits while held.
    ckpt = _make_test_checkpoint(
        tmp_path / "strong_bias.pt",
        "real_desk_lamp",
        obs_mode="imu",
        actor_bias=[4.0, 4.0, 4.0],
    )
    session = PlaygroundSession("real_desk_lamp", width=160, height=120, seed=0, checkpoint_path=ckpt)
    try:
        # Pose manually at negative angles (stale pre-hold slider pose).
        stale_pose = [-0.45, -0.35, -0.40]
        session.set_targets(stale_pose)
        for _ in range(15):
            assert session.step_once()

        # Hold policy briefly so commanded targets jump toward ctrl_high while physical joints are mid-flight.
        session.set_policy_active(True)
        for _ in range(4):
            assert session.step_once()

        state_while_held = session.get_state()
        steps_before_release = state_while_held["policy"]["step_count"]
        assert steps_before_release == 4
        qpos_at_release = [j["position"] for j in state_while_held["joints"]]
        cmd_at_release = [j["target"] for j in state_while_held["joints"]]

        # Verify commanded policy targets are well ahead of current physical angles and far from stale pose.
        assert any(abs(c - q) > 0.15 for c, q in zip(cmd_at_release, qpos_at_release, strict=True))
        assert any(abs(q - s) > 0.05 for q, s in zip(qpos_at_release, stale_pose, strict=True))

        # Release: policy stops immediately and slider targets sync to current joint angles.
        released = session.set_policy_active(False)
        assert released["policy"]["active"] is False
        for spec, j, q_rel in zip(
            session.joint_specs, released["joints"], qpos_at_release, strict=True
        ):
            expected_hold = clamp_ctrl(q_rel, spec.ctrl_low, spec.ctrl_high)
            assert j["target"] == pytest.approx(expected_hold, abs=1e-5)

        # Subsequent physics steps must not run policy inference or jump back to stale sliders.
        assert session.step_once()
        after_release = session.get_state()
        assert after_release["policy"]["step_count"] == steps_before_release
        for j, q_rel, s_stale in zip(
            after_release["joints"], qpos_at_release, stale_pose, strict=True
        ):
            # Target stays at the held angle rather than snapping back to stale_pose.
            assert abs(j["target"] - q_rel) < 1e-4
            if abs(q_rel - s_stale) > 0.05:
                assert abs(j["target"] - s_stale) > 0.05
    finally:
        session.close()


def test_playground_policy_http_and_websocket_endpoints(tmp_path: Path) -> None:
    ckpt = _make_test_checkpoint(tmp_path / "upload_me.pt", "real_desk_lamp", obs_mode="imu")
    session = PlaygroundSession("real_desk_lamp", width=160, height=120, seed=0)
    hub = _FrameHub()
    try:
        client = TestClient(create_playground_app(session, hub))

        # HTML includes Hold to Run Policy button and policy endpoints.
        html = client.get("/").text
        assert "Hold to Run Policy" in html
        assert "/api/policy/upload" in html
        assert "/ws/policy" in html

        # Holding without a loaded policy returns 400.
        assert client.post("/api/policy/hold", json={"active": True}).status_code == 400

        # Invalid upload returns 400.
        bad_up = client.post(
            "/api/policy/upload",
            files={"file": ("broken.pt", b"not-a-torch-checkpoint", "application/octet-stream")},
        )
        assert bad_up.status_code == 400

        # Valid .pt upload succeeds and populates policy metadata.
        up_res = client.post(
            "/api/policy/upload",
            files={"file": ("upload_me.pt", ckpt.read_bytes(), "application/octet-stream")},
        )
        assert up_res.status_code == 200
        up_state = up_res.json()
        assert up_state["policy"]["loaded"] is True
        assert up_state["policy"]["source"] == "upload"
        assert up_state["policy"]["label"] == "upload_me.pt"

        # Toggle stochastic mode.
        mode_res = client.post("/api/policy/mode", json={"stochastic": True})
        assert mode_res.status_code == 200
        assert mode_res.json()["policy"]["stochastic"] is True

        # Load by path (and 404 for missing path).
        assert client.post("/api/policy/load", json={"path": str(tmp_path / "missing.pt")}).status_code == 404
        load_res = client.post("/api/policy/load", json={"path": str(ckpt)})
        assert load_res.status_code == 200
        assert load_res.json()["policy"]["source"] == "path"

        # HTTP hold automatically resumes a paused session when resume_if_paused=True.
        client.post("/api/control", json={"action": "pause"})
        assert session.paused is True
        hold_res = client.post("/api/policy/hold", json={"active": True, "resume_if_paused": True})
        assert hold_res.status_code == 200
        assert hold_res.json()["paused"] is False
        assert hold_res.json()["policy"]["active"] is True
        assert session.step_once()

        rel_res = client.post("/api/policy/hold", json={"active": False})
        assert rel_res.status_code == 200
        assert rel_res.json()["policy"]["active"] is False

        # WebSocket hold automatically releases when client disconnects unexpectedly.
        with client.websocket_connect("/ws/policy") as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "state"
            ws.send_json({"type": "hold", "active": True})
            held_msg = ws.receive_json()
            assert held_msg["type"] == "state"
            assert held_msg["state"]["policy"]["active"] is True
            assert session.policy_active is True
            assert session.step_once()
        # Upon exiting context (disconnect), server releases the hold automatically.
        assert session.policy_active is False

        # Unload policy cleanly.
        unload_res = client.post("/api/policy/unload")
        assert unload_res.status_code == 200
        assert unload_res.json()["policy"]["loaded"] is False
    finally:
        hub.close()
        session.close()


def test_parse_policy_overrides_and_discover_object_checkpoints(tmp_path: Path) -> None:
    assert parse_policy_overrides(None) == []
    assert parse_policy_overrides(["hop=a/b.pt", " wave = c/d=1.pt "]) == [
        ("hop", Path("a/b.pt")),
        ("wave", Path("c/d=1.pt")),
    ]
    with pytest.raises(ValueError, match="NAME=PATH"):
        parse_policy_overrides(["missing_equals"])
    with pytest.raises(ValueError, match="non-empty"):
        parse_policy_overrides(["=foo.pt"])
    with pytest.raises(ValueError, match="non-empty"):
        parse_policy_overrides(["hop=   "])

    # Missing directory discovers nothing.
    assert discover_object_checkpoints("real_desk_lamp", tmp_path) == []

    # Populate default + multiple actions (preferring best.pt over latest.pt) + ignored dirs.
    obj_dir = tmp_path / "real_desk_lamp"
    (obj_dir / "best.pt").parent.mkdir(parents=True, exist_ok=True)
    (obj_dir / "best.pt").write_bytes(b"root-best")
    (obj_dir / "latest.pt").write_bytes(b"root-latest")
    (obj_dir / "wave").mkdir()
    (obj_dir / "wave" / "best.pt").write_bytes(b"wave-best")
    (obj_dir / "wave" / "latest.pt").write_bytes(b"wave-latest")
    (obj_dir / "hop_back").mkdir()
    (obj_dir / "hop_back" / "latest.pt").write_bytes(b"hop-latest")
    (obj_dir / "empty_action").mkdir()
    (obj_dir / ".hidden").mkdir()
    (obj_dir / ".hidden" / "best.pt").write_bytes(b"hidden")

    discovered = discover_object_checkpoints("real_desk_lamp", tmp_path)
    assert discovered == [
        ("default", obj_dir / "best.pt"),
        ("hop_back", obj_dir / "hop_back" / "latest.pt"),
        ("wave", obj_dir / "wave" / "best.pt"),
    ]


def test_playground_multi_action_discovery_overrides_and_skips_incompatible(
    tmp_path: Path,
) -> None:
    obj_dir = tmp_path / "real_desk_lamp"
    _make_test_checkpoint(
        obj_dir / "best.pt",
        "real_desk_lamp",
        obs_mode="imu",
        phase_clock_hz=(1.0, 2.0),
    )
    _make_test_checkpoint(
        obj_dir / "hop_back" / "best.pt",
        "real_desk_lamp",
        obs_mode="full",
        phase_clock_hz=(1.0, 2.5),
    )
    _make_test_checkpoint(
        obj_dir / "nod" / "best.pt",
        "real_desk_lamp",
        obs_mode="servo_only",
        phase_clock_hz=(0.5, 1.5),
    )
    # Place an incompatible 1-joint stapler checkpoint under an auto-discovered subfolder.
    _make_test_checkpoint(
        obj_dir / "broken_action" / "best.pt",
        "stapler",
        obs_mode="imu",
    )

    custom_nod = _make_test_checkpoint(
        tmp_path / "custom_nod.pt",
        "real_desk_lamp",
        obs_mode="imu",
        phase_clock_hz=(2.0, 4.0),
    )
    extra_spin = _make_test_checkpoint(
        tmp_path / "spin.pt",
        "real_desk_lamp",
        obs_mode="servo_only",
        phase_clock_hz=(1.5, 3.0),
    )

    with pytest.warns(UserWarning, match="Skipping incompatible auto-discovered checkpoint"):
        session = PlaygroundSession(
            "real_desk_lamp",
            width=160,
            height=120,
            seed=0,
            checkpoint_dir=tmp_path,
            policies=[("nod", custom_nod), ("spin", extra_spin)],
        )
    try:
        assert list(session.policies.keys()) == ["default", "hop_back", "nod", "spin"]
        # Override replaced 'nod' in place with custom_nod's settings.
        assert session.policies["nod"].obs_mode == "imu"
        assert session.policies["nod"].phase_clock_hz == (2.0, 4.0)
        assert Path(session.policies["nod"].path) == custom_nod

        state = session.get_state()
        assert [p["name"] for p in state["policies"]] == ["default", "hop_back", "nod", "spin"]
        assert [p["hotkey"] for p in state["policies"]] == ["1", "2", "3", "4"]
        assert [p["obs_mode"] for p in state["policies"]] == ["imu", "full", "imu", "servo_only"]
    finally:
        session.close()


def test_playground_live_multi_action_switching_preserves_state_and_recomputes_obs(
    tmp_path: Path,
) -> None:
    hop_ckpt = _make_test_checkpoint(
        tmp_path / "hop.pt",
        "real_desk_lamp",
        obs_mode="imu",
        phase_clock_hz=(1.0, 2.0),
        actor_bias=[3.0, 3.0, 3.0],
    )
    crouch_ckpt = _make_test_checkpoint(
        tmp_path / "crouch.pt",
        "real_desk_lamp",
        obs_mode="full",
        phase_clock_hz=(0.5, 1.5),
        actor_bias=[-3.0, -3.0, -3.0],
    )
    wave_ckpt = _make_test_checkpoint(
        tmp_path / "wave.pt",
        "real_desk_lamp",
        obs_mode="servo_only",
        phase_clock_hz=(2.0, 4.0),
        actor_bias=[3.0, -3.0, 3.0],
    )

    session = PlaygroundSession(
        "real_desk_lamp",
        width=160,
        height=120,
        seed=0,
        policies=[("hop", hop_ckpt), ("crouch", crouch_ckpt), ("wave", wave_ckpt)],
    )
    try:
        # 1. Hold 'hop' (imu, 1/2 Hz) for 8 control steps.
        s_hop = session.set_policy_active(True, name="hop")
        assert s_hop["policy"]["active_name"] == "hop"
        assert s_hop["policy"]["obs_mode"] == "imu"
        for _ in range(8):
            assert session.step_once()

        hop_targets_before_switch = session.targets.copy()
        qpos_before_switch = session.env.data.qpos.copy()
        qvel_before_switch = session.env.data.qvel.copy()
        sim_time_before_switch = float(session.env.data.time)
        assert sim_time_before_switch == pytest.approx(8 * session.env.dt)

        # 2. Switch directly to 'crouch' (full, 0.5/1.5 Hz) mid-simulation without resetting!
        s_crouch = session.set_policy_active(True, name="crouch")
        assert s_crouch["policy"]["active"] is True
        assert s_crouch["policy"]["active_name"] == "crouch"
        assert s_crouch["policy"]["obs_mode"] == "full"
        assert s_crouch["policy"]["phase_clock_hz"] == [0.5, 1.5]
        assert s_crouch["policy"]["step_count"] == 0
        assert s_crouch["policy"]["phase_time"] == pytest.approx(0.0)
        # Pose, velocity/momentum, and simulation time must be preserved untouched.
        np.testing.assert_allclose(session.env.data.qpos, qpos_before_switch, atol=0.0)
        np.testing.assert_allclose(session.env.data.qvel, qvel_before_switch, atol=0.0)
        assert float(session.env.data.time) == pytest.approx(sim_time_before_switch)

        # prev_action must sync cleanly from the pre-switch actuator targets.
        expected_prev = np.array(
            [
                ctrl_to_normalized(val, spec.ctrl_low, spec.ctrl_high)
                for val, spec in zip(hop_targets_before_switch, session.joint_specs, strict=True)
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(session._policy_prev_action, expected_prev, atol=1e-6)

        # Lifting stale key 'hop' while 'crouch' is active must NOT cancel 'crouch'.
        s_still_crouch = session.set_policy_active(False, name="hop")
        assert s_still_crouch["policy"]["active"] is True
        assert s_still_crouch["policy"]["active_name"] == "crouch"

        # First step of 'crouch' computes observation with obs_mode='full' and phase_time=0.0.
        crouch_pol = session.policies["crouch"]
        expected_obs = compute_object_observation(
            session.env.model,
            session.env.data,
            session.env.obj_slice,
            expected_prev,
            obs_mode="full",
            phase_clock_hz=(0.5, 1.5),
            phase_time=0.0,
        )
        expected_ctrl = map_normalized_action(
            session.env.obj_slice,
            select_policy_action(crouch_pol.agent, crouch_pol.obs_rms, expected_obs, stochastic=False),
        )
        assert session.step_once()
        np.testing.assert_allclose(session.targets, expected_ctrl, atol=1e-6)
        assert float(session.env.data.time) == pytest.approx(9 * session.env.dt)

        # Every target respects actuator ctrlrange.
        for spec, tgt in zip(session.joint_specs, session.targets, strict=True):
            assert spec.ctrl_low <= tgt <= spec.ctrl_high

        # 3. Release 'crouch' (syncs sliders to current joint angles), then trigger 'wave' (servo_only).
        qpos_rel = [float(session.env.data.qpos[s.binding.qpos_adr]) for s in session.joint_specs if s.binding]
        released = session.set_policy_active(False, name="crouch")
        assert released["policy"]["active"] is False
        for spec, j, q_r in zip(session.joint_specs, released["joints"], qpos_rel, strict=True):
            assert j["target"] == pytest.approx(clamp_ctrl(q_r, spec.ctrl_low, spec.ctrl_high), abs=1e-5)

        s_wave = session.set_policy_active(True, name="wave")
        assert s_wave["policy"]["active_name"] == "wave"
        assert s_wave["policy"]["obs_mode"] == "servo_only"
        assert s_wave["policy"]["phase_clock_hz"] == [2.0, 4.0]
        assert session.step_once()
        assert float(session.env.data.time) == pytest.approx(10 * session.env.dt)
        for spec, tgt in zip(session.joint_specs, session.targets, strict=True):
            assert spec.ctrl_low <= tgt <= spec.ctrl_high
    finally:
        session.close()


def test_playground_multi_action_http_and_websocket_switching(tmp_path: Path) -> None:
    obj_dir = tmp_path / "real_desk_lamp"
    _make_test_checkpoint(obj_dir / "best.pt", "real_desk_lamp", obs_mode="imu")
    _make_test_checkpoint(obj_dir / "hop_back" / "best.pt", "real_desk_lamp", obs_mode="full")
    _make_test_checkpoint(obj_dir / "nod" / "best.pt", "real_desk_lamp", obs_mode="servo_only")

    session = PlaygroundSession(
        "real_desk_lamp", width=160, height=120, seed=0, checkpoint_dir=tmp_path
    )
    hub = _FrameHub()
    try:
        client = TestClient(create_playground_app(session, hub))

        # State exposes all 3 discovered actions with hotkeys 1-3.
        st = client.get("/api/state").json()
        assert [p["name"] for p in st["policies"]] == ["default", "hop_back", "nod"]
        assert [p["hotkey"] for p in st["policies"]] == ["1", "2", "3"]

        # Unknown policy name returns 400.
        assert client.post("/api/policy/hold", json={"active": True, "name": "nope"}).status_code == 400

        # HTTP hold specific action + non-matching release guard + matching release.
        h_nod = client.post("/api/policy/hold", json={"active": True, "name": "nod"})
        assert h_nod.status_code == 200
        assert h_nod.json()["policy"]["active_name"] == "nod"
        assert session.step_once()

        r_wrong = client.post("/api/policy/hold", json={"active": False, "name": "hop_back"})
        assert r_wrong.status_code == 200
        assert r_wrong.json()["policy"]["active_name"] == "nod"

        r_nod = client.post("/api/policy/hold", json={"active": False, "name": "nod"})
        assert r_nod.status_code == 200
        assert r_nod.json()["policy"]["active"] is False

        # WebSocket live switch hop_back -> nod and auto-release on disconnect.
        with client.websocket_connect("/ws/policy") as ws:
            ws.receive_json()  # initial state
            ws.send_json({"type": "hold", "active": True, "name": "hop_back"})
            m1 = ws.receive_json()
            assert m1["state"]["policy"]["active_name"] == "hop_back"
            assert session.step_once()

            ws.send_json({"type": "hold", "active": True, "name": "nod"})
            m2 = ws.receive_json()
            assert m2["state"]["policy"]["active_name"] == "nod"
            assert session.step_once()
        assert session.policy_active is False

        # Unload a single policy by name, then unload remaining policies.
        u_one = client.post("/api/policy/unload", json={"name": "nod"})
        assert u_one.status_code == 200
        assert [p["name"] for p in u_one.json()["policies"]] == ["default", "hop_back"]

        u_all = client.post("/api/policy/unload")
        assert u_all.status_code == 200
        assert u_all.json()["policies"] == []
        assert u_all.json()["policy"]["loaded"] is False
    finally:
        hub.close()
        session.close()


def test_playground_embedded_javascript_has_valid_syntax() -> None:
    match = re.search(r"<script>(.*?)</script>", _PLAYGROUND_HTML, re.DOTALL)
    assert match is not None
    js = match.group(1)

    # Guard against non-raw Python string literals turning "\n" into a literal newline inside JS.
    assert 'join("\\n")' in js

    node = shutil.which("node")
    if node is not None:
        with tempfile.NamedTemporaryFile(suffix=".js", mode="w", encoding="utf-8") as tmp:
            tmp.write(js)
            tmp.flush()
            proc = subprocess.run(
                [node, "--check", tmp.name], check=False, capture_output=True, text=True
            )
            assert proc.returncode == 0, f"Invalid embedded JS:\n{proc.stderr}"


def test_playground_auto_idle_return_manual_override_and_upright_gate(tmp_path: Path) -> None:
    ckpt = _make_test_checkpoint(
        tmp_path / "bias_pose.pt",
        "real_desk_lamp",
        obs_mode="imu",
        actor_bias=[3.0, 2.0, -3.0],
    )
    session = PlaygroundSession(
        "real_desk_lamp",
        width=160,
        height=120,
        seed=0,
        checkpoint_path=ckpt,
        auto_idle=True,
        idle_return_delay_sec=0.10,
        idle_return_speed=2.5,
    )
    try:
        init_state = session.get_state()
        assert init_state["idle"]["auto_return"] is True
        assert init_state["idle"]["returning"] is False
        assert init_state["idle"]["pose"] == pytest.approx([-0.3, 0.55, -1.37])

        # Hold policy to move away from idle pose, then release.
        session.set_policy_active(True)
        for _ in range(15):
            assert session.step_once()
        released = session.set_policy_active(False)
        assert released["idle"]["pending"] is True
        assert released["idle"]["returning"] is False
        targets_at_release = session.targets.copy()
        assert np.max(np.abs(targets_at_release - session.idle_pose)) > 0.15

        # First step stays at held target during settle delay (no sudden jump).
        assert session.step_once()
        np.testing.assert_allclose(session.targets, targets_at_release, atol=1e-6)

        # After settle delay (~5 steps), targets smoothly slew toward idle pose and converge.
        saw_returning = False
        for _ in range(80):
            assert session.step_once()
            if session.idle_returning:
                saw_returning = True
        assert saw_returning is True
        assert session.idle_returning is False
        np.testing.assert_allclose(session.targets, session.idle_pose, atol=1e-5)

        # Manual slider target cancels any active idle return and is NOT overwritten.
        session.set_targets([-0.3, 0.4, -0.8])
        session.go_to_idle(immediate=False)
        assert session.idle_returning is True
        session.set_target(0, 0.25)
        assert session.idle_returning is False
        for _ in range(20):
            assert session.step_once()
        assert session.targets[0] == pytest.approx(0.25)

        # When fallen (upright < min_upright), auto-idle cancels instead of thrashing on floor.
        session.reset()
        pitch = math.radians(-100.0)
        session.env.data.qpos[2] = 0.20
        session.env.data.qpos[3:7] = [math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0]
        for _ in range(30):
            assert session.step_once()
        session.set_policy_active(True)
        for _ in range(5):
            assert session.step_once()
        session.set_policy_active(False)
        held_fallen = session.targets.copy()
        for _ in range(25):
            assert session.step_once()
        assert session.idle_returning is False
        np.testing.assert_allclose(session.targets, held_fallen, atol=1e-5)

        # Disabling auto_idle prevents automatic return after release.
        session.reset()
        session.set_auto_idle(False)
        assert session.auto_idle is False
        session.set_policy_active(True)
        for _ in range(12):
            assert session.step_once()
        session.set_policy_active(False)
        held_no_idle = session.targets.copy()
        for _ in range(40):
            assert session.step_once()
        np.testing.assert_allclose(session.targets, held_no_idle, atol=1e-5)
    finally:
        session.close()


def test_playground_idle_http_routes_and_custom_yaml_idle_pose(tmp_path: Path) -> None:
    # Verify custom idle_pose list & dict parsing in registry.
    from itwalks.registry import load_object_from_dir

    obj_dir = tmp_path / "custom_lamp"
    shutil.copytree(Path("objects/real_desk_lamp"), obj_dir)
    cfg_path = obj_dir / "object.yaml"
    base_yaml = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(
        re.sub(
            r"idle_pose:\n(?:- [^\n]+\n)+",
            "idle_pose:\n  lower_arm_hinge: -0.1\n  upper_arm_hinge: 0.2\n  shade_hinge: -0.5\n",
            base_yaml,
        ),
        encoding="utf-8",
    )
    spec_map = load_object_from_dir(obj_dir)
    assert spec_map.idle_pose == {
        "lower_arm_hinge": -0.1,
        "upper_arm_hinge": 0.2,
        "shade_hinge": -0.5,
    }

    # HTTP routes for /api/policy/idle and /api/control {"action": "idle"}.
    session = PlaygroundSession("real_desk_lamp", width=160, height=120, seed=0)
    hub = _FrameHub()
    try:
        client = TestClient(create_playground_app(session, hub))
        html = client.get("/").text
        assert "auto-idle-checkbox" in html
        assert "idle-pose-btn" in html
        assert "/api/policy/idle" in html

        res_off = client.post("/api/policy/idle", json={"auto_return": False})
        assert res_off.status_code == 200
        assert res_off.json()["idle"]["auto_return"] is False

        res_on = client.post("/api/policy/idle", json={"auto_return": True})
        assert res_on.status_code == 200
        assert res_on.json()["idle"]["auto_return"] is True

        session.set_targets([0.2, -0.3, 0.1])
        res_idle = client.post("/api/control", json={"action": "idle"})
        assert res_idle.status_code == 200
        assert res_idle.json()["idle"]["returning"] is True
        for _ in range(80):
            assert session.step_once()
        np.testing.assert_allclose(session.targets, [-0.3, 0.55, -1.37], atol=1e-5)
    finally:
        hub.close()
        session.close()


def test_real_desk_lamp_get_up_to_idle_then_hop_stays_upright() -> None:
    ckpt_root = Path("checkpoints/real_desk_lamp")
    if not ((ckpt_root / "best.pt").is_file() and (ckpt_root / "get_up" / "best.pt").is_file()):
        pytest.skip("Pretrained real_desk_lamp checkpoints not available.")

    session = PlaygroundSession(
        "real_desk_lamp",
        width=160,
        height=120,
        seed=0,
        checkpoint_dir="checkpoints",
    )
    try:
        # Tip lamp onto its back, recover with get_up, release and let auto-idle settle.
        pitch = math.radians(-95.0)
        session.env.data.qpos[2] = 0.20
        session.env.data.qpos[3:7] = [math.cos(pitch / 2.0), 0.0, math.sin(pitch / 2.0), 0.0]
        for _ in range(45):
            assert session.step_once()
        assert session.get_state()["upright"] < 0.2

        session.set_policy_active(True, name="get_up")
        for _ in range(150):
            assert session.step_once()
        assert session.get_state()["upright"] > 0.9
        session.set_policy_active(False)

        # Auto-idle smoothly returns the lamp to the forward-gazing idle pose without tipping.
        for _ in range(60):
            assert session.step_once()
        settled = session.get_state()
        assert settled["upright"] > 0.95
        assert settled["idle"]["returning"] is False
        np.testing.assert_allclose(session.targets, [-0.3, 0.55, -1.37], atol=1e-5)

        # Next forward hop from idle pose succeeds cleanly without falling!
        start_x = settled["distance_x"]
        session.set_policy_active(True, name="default")
        min_upright = 1.0
        for _ in range(100):
            assert session.step_once()
            min_upright = min(min_upright, session.get_state()["upright"])
        after_hop = session.get_state()
        session.set_policy_active(False)
        assert after_hop["upright"] > 0.85
        assert min_upright > 0.55
        assert after_hop["distance_x"] - start_x > 0.35

        # Auto-idle again, then hop_back also succeeds cleanly!
        for _ in range(80):
            assert session.step_once()
        np.testing.assert_allclose(session.targets, [-0.3, 0.55, -1.37], atol=1e-5)
        if "hop_back" in session.policies:
            x_before_back = session.get_state()["distance_x"]
            session.set_policy_active(True, name="hop_back")
            min_up_back = 1.0
            for _ in range(100):
                assert session.step_once()
                min_up_back = min(min_up_back, session.get_state()["upright"])
            after_back = session.get_state()
            session.set_policy_active(False)
            assert after_back["upright"] > 0.80
            assert min_up_back > 0.45
            assert after_back["distance_x"] - x_before_back < -0.10
    finally:
        session.close()
