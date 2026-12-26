"""Unit and HTTP integration tests for the interactive web-based MuJoCo playground (#70)."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from itwalks.cli import app
from itwalks.playground import (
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
    normalized_to_ctrl,
)
from itwalks.scene_builder import extract_actuator_labels, extract_ctrlrange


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


def test_playground_cli_wires_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_playground(**kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr("itwalks.cli.run_playground", fake_run_playground)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "playground",
            "real_desk_lamp",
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
        "host": "0.0.0.0",
        "port": 9123,
        "width": 800,
        "height": 500,
        "fps": 24,
        "servo": "st3215-hs",
        "seed": 7,
        "open_browser": False,
    }


def test_playground_render_rgb_shape_and_non_empty() -> None:
    session = PlaygroundSession("real_desk_lamp", width=160, height=120, seed=0)
    try:
        rgb = session.render_rgb()
        assert rgb.shape == (120, 160, 3)
        assert rgb.dtype == np.uint8
        assert int(rgb.max()) > int(rgb.min())
    finally:
        session.close()
