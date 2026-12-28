"""Unit and FastAPI integration tests for the ST3215-HS USB-TTL playground bridge."""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from itwalks.playground import PlaygroundSession, _FrameHub, create_playground_app
from itwalks.st3215_bridge import (
    DEFAULT_SERVO_ACC,
    DEFAULT_SERVO_SPEED,
    ST3215_CENTER_STEP,
    ESP32S3PacketHandler,
    ESP32S3PortHandler,
    ST3215Bridge,
    build_default_channels,
    extract_urdf_joint_offsets_deg,
    rad_to_st3215_steps,
    st3215_steps_to_deg,
    st3215_steps_to_rad,
)

COMM_SUCCESS = 0
COMM_RX_TIMEOUT = -6


class FakePortHandler:
    """In-memory stand-in for ``scservo_sdk.PortHandler``."""

    def __init__(self, port_name: str, baudrate: int, half_duplex_echo: bool = False) -> None:
        self.port_name = port_name
        self.baudrate = baudrate
        self.half_duplex_echo = half_duplex_echo
        self.is_open = True
        self.closed = False

    def closePort(self) -> None:
        self.is_open = False
        self.closed = True


class FakeGroupSyncWrite:
    """In-memory stand-in for ``scservo_sdk.GroupSyncWrite``."""

    def __init__(self, packet_handler: FakeSmsSts) -> None:
        self._ph = packet_handler
        self._staged: list[tuple[int, int, int, int]] = []

    def stage(self, scs_id: int, position: int, speed: int, acc: int) -> bool:
        self._staged.append((scs_id, position, speed, acc))
        return True

    def clearParam(self) -> None:
        self._staged.clear()

    def txPacket(self) -> int:
        if not self._staged:
            return -9
        batch = list(self._staged)
        self._ph.sync_writes.append(batch)
        for sid, pos, _speed, _acc in batch:
            if sid in self._ph.servos:
                self._ph.servos[sid]["pos"] = pos
                self._ph.servos[sid]["torque"] = 1
        return COMM_SUCCESS


class FakeSmsSts:
    """In-memory stand-in for ``scservo_sdk.sms_sts``."""

    def __init__(
        self,
        online_ids: tuple[int, ...] = (1, 2, 3),
        *,
        initial_pos: int = ST3215_CENTER_STEP,
    ) -> None:
        self.servos: dict[int, dict[str, int]] = {
            sid: {"model": 777, "pos": initial_pos, "torque": 1} for sid in online_ids
        }
        self.groupSyncWrite = FakeGroupSyncWrite(self)
        self.sync_writes: list[list[tuple[int, int, int, int]]] = []
        self.torque_writes: list[tuple[int, int]] = []
        self.ping_calls: list[int] = []

    def ping(self, scs_id: int) -> tuple[int, int, int]:
        self.ping_calls.append(scs_id)
        if scs_id in self.servos:
            return self.servos[scs_id]["model"], COMM_SUCCESS, 0
        return 0, COMM_RX_TIMEOUT, 0

    def ReadPos(self, scs_id: int) -> tuple[int, int, int]:
        if scs_id in self.servos:
            return self.servos[scs_id]["pos"], COMM_SUCCESS, 0
        return 0, COMM_RX_TIMEOUT, 0

    def SyncWritePosEx(self, scs_id: int, position: int, speed: int, acc: int) -> bool:
        return self.groupSyncWrite.stage(scs_id, position, speed, acc)

    def write1ByteTxRx(self, scs_id: int, address: int, value: int) -> tuple[int, int]:
        if scs_id not in self.servos:
            return COMM_RX_TIMEOUT, 0
        if address == 40:  # SMS_STS_TORQUE_ENABLE
            self.servos[scs_id]["torque"] = int(value)
            self.torque_writes.append((scs_id, int(value)))
        return COMM_SUCCESS, 0

    def getTxRxResult(self, result: int) -> str:
        return "OK" if result == COMM_SUCCESS else f"ERR({result})"

    def getRxPacketError(self, error: int) -> str:
        return "" if error == 0 else f"SERVO_ERR({error})"


def _make_fake_driver(
    online_ids: tuple[int, ...] = (1, 2, 3),
    *,
    initial_pos: int = ST3215_CENTER_STEP,
) -> tuple[Any, list[tuple[FakePortHandler, FakeSmsSts]]]:
    created: list[tuple[FakePortHandler, FakeSmsSts]] = []

    def factory(port: str, baudrate: int, half_duplex_echo: bool) -> tuple[Any, Any]:
        ph = FakePortHandler(port, baudrate, half_duplex_echo=half_duplex_echo)
        pkt = FakeSmsSts(online_ids=online_ids, initial_pos=initial_pos)
        created.append((ph, pkt))
        return ph, pkt

    return factory, created


def test_st3215_angle_step_conversions_and_validation() -> None:
    assert rad_to_st3215_steps(0.0) == 2048
    assert rad_to_st3215_steps(math.pi / 2.0) == 3072
    assert rad_to_st3215_steps(-math.pi / 2.0) == 1024
    assert rad_to_st3215_steps(math.pi / 2.0, invert=True) == 1024
    assert rad_to_st3215_steps(0.0, offset_deg=90.0) == 3072
    # Inverting mirrors both joint angle and URDF neutral offset around servo 0° (straight up).
    assert rad_to_st3215_steps(0.0, offset_deg=90.0, invert=True) == 1024
    assert rad_to_st3215_steps(-math.pi / 2.0, offset_deg=90.0, invert=True) == 2048
    assert rad_to_st3215_steps(10.0) == 4095
    assert rad_to_st3215_steps(-10.0) == 0

    assert st3215_steps_to_deg(2048) == pytest.approx(0.0)
    assert st3215_steps_to_deg(3072) == pytest.approx(90.0)
    assert st3215_steps_to_deg(1024) == pytest.approx(-90.0)

    for rad in (-1.5, -0.6, 0.0, 0.45, 1.1):
        for invert in (False, True):
            steps = rad_to_st3215_steps(rad, invert=invert, offset_deg=12.5)
            recovered = st3215_steps_to_rad(steps, invert=invert, offset_deg=12.5)
            assert recovered == pytest.approx(rad, abs=0.002)

    with pytest.raises(ValueError, match="finite"):
        rad_to_st3215_steps(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        rad_to_st3215_steps(0.0, offset_deg=float("inf"))


def test_extract_urdf_joint_offsets_deg_for_real_desk_lamp() -> None:
    offsets = extract_urdf_joint_offsets_deg(Path("objects/real_desk_lamp/model.urdf"))
    assert offsets["lower_arm_hinge"] == pytest.approx(-11.46, abs=0.05)
    assert offsets["upper_arm_hinge"] == pytest.approx(101.46, abs=0.05)
    assert offsets["shade_hinge"] == pytest.approx(64.22, abs=0.05)


def test_build_default_channels_assigns_id_1_2_3_bottom_middle_head() -> None:
    channels = build_default_channels(["lower_arm_hinge", "upper_arm_hinge", "shade_hinge"])
    assert len(channels) == 3
    assert [(c.joint_index, c.servo_id, c.role, c.enabled) for c in channels] == [
        (0, 1, "bottom", True),
        (1, 2, "middle", True),
        (2, 3, "head", True),
    ]

    extra = build_default_channels(["j0", "j1", "j2", "j3"])
    assert [c.enabled for c in extra] == [True, True, True, False]
    assert [c.servo_id for c in extra] == [1, 2, 3, 4]


def test_st3215_bridge_connect_validation_and_partial_online() -> None:
    factory_none, created_none = _make_fake_driver(online_ids=())
    bridge_none = ST3215Bridge(["lower", "upper", "shade"], driver_factory=factory_none)
    with pytest.raises(RuntimeError, match="no selected servos responded"):
        bridge_none.connect("/dev/cu.usbserial-test")
    assert bridge_none.connected is False
    assert created_none[0][0].closed is True

    factory_partial, created_partial = _make_fake_driver(online_ids=(1, 3))
    bridge = ST3215Bridge(["lower", "upper", "shade"], driver_factory=factory_partial, sync_hz=200.0)
    try:
        # Validation errors
        with pytest.raises(ValueError, match="Serial port"):
            bridge.connect("")
        with pytest.raises(ValueError, match="Unsupported baudrate"):
            bridge.connect("/dev/cu.usbserial-test", baudrate=12345)
        with pytest.raises(ValueError, match="Duplicate servo ID"):
            bridge.connect(
                "/dev/cu.usbserial-test",
                channels=[
                    {"joint_index": 0, "servo_id": 1, "enabled": True},
                    {"joint_index": 1, "servo_id": 1, "enabled": True},
                    {"joint_index": 2, "servo_id": 3, "enabled": True},
                ],
            )
        with pytest.raises(ValueError, match="Select at least one servo"):
            bridge.connect(
                "/dev/cu.usbserial-test",
                channels=[
                    {"joint_index": 0, "servo_id": 1, "enabled": False},
                    {"joint_index": 1, "servo_id": 2, "enabled": False},
                    {"joint_index": 2, "servo_id": 3, "enabled": False},
                ],
            )

        status = bridge.connect("/dev/cu.usbserial-test", half_duplex_echo=True)
        assert status["connected"] is True
        assert status["half_duplex_echo"] is True
        assert status["enabled_count"] == 3
        assert status["online_count"] == 2
        assert [c["online"] for c in status["channels"]] == [True, False, True]
        assert created_partial[0][0].half_duplex_echo is True
        # Connecting does not unexpectedly snap servos.
        assert created_partial[0][1].sync_writes == []
    finally:
        bridge.close()
    assert created_partial[0][0].closed is True


def test_playground_session_joint_moves_drive_selected_st3215_servos(tmp_path: Path) -> None:
    factory, created = _make_fake_driver(online_ids=(1, 2, 3), initial_pos=2048)
    session = PlaygroundSession(
        "real_desk_lamp",
        width=160,
        height=120,
        seed=0,
        hardware_driver_factory=factory,
    )
    try:
        # Connect all three default servos: ID 1 (bottom), ID 2 (middle), ID 3 (head).
        # real_desk_lamp auto-loads URDF neutral offsets so q=0 matches the lamp's standing pose.
        st = session.connect_hardware("/dev/cu.usbserial-510", baudrate=1_000_000)
        hw = st["hardware"]
        assert hw["connected"] is True
        assert hw["online_count"] == 3
        assert hw["speed"] == 0
        assert hw["acc"] == 0
        assert hw["sync_source"] == "target"
        assert [(c["servo_id"], c["role"], c["online"]) for c in hw["channels"]] == [
            (1, "bottom", True),
            (2, "middle", True),
            (3, "head", True),
        ]
        off0, off1, off2 = (c["offset_deg"] for c in hw["channels"])
        assert off0 == pytest.approx(-11.46, abs=0.05)
        assert off1 == pytest.approx(101.46, abs=0.05)
        assert off2 == pytest.approx(64.22, abs=0.05)

        ph, pkt = created[0]
        assert pkt.ping_calls == [1, 2, 3]

        # Moving joint 0 (bottom) ONLY moves servo ID 1 (including its URDF neutral offset).
        session.set_target(0, 0.5)
        session.hardware.flush_pending()
        assert len(pkt.sync_writes) == 1
        assert pkt.sync_writes[-1] == [
            (1, rad_to_st3215_steps(0.5, offset_deg=off0), DEFAULT_SERVO_SPEED, DEFAULT_SERVO_ACC)
        ]

        # Moving joint 1 (middle) ONLY moves servo ID 2.
        session.set_target(1, -0.4)
        session.hardware.flush_pending()
        assert pkt.sync_writes[-1] == [
            (2, rad_to_st3215_steps(-0.4, offset_deg=off1), DEFAULT_SERVO_SPEED, DEFAULT_SERVO_ACC)
        ]

        # Moving joint 2 (head) ONLY moves servo ID 3.
        session.set_target(2, 0.6)
        session.hardware.flush_pending()
        assert pkt.sync_writes[-1] == [
            (3, rad_to_st3215_steps(0.6, offset_deg=off2), DEFAULT_SERVO_SPEED, DEFAULT_SERVO_ACC)
        ]

        # Invert + offset on head servo + custom high speed cap (e.g. 7200 steps/s) changes command.
        session.configure_hardware(
            speed=7200,
            acc=0,
            channels=[{"joint_index": 2, "servo_id": 3, "enabled": True, "invert": True, "offset_deg": 10.0}],
        )
        session.set_target(2, 0.5)
        session.hardware.flush_pending()
        assert pkt.sync_writes[-1] == [
            (3, rad_to_st3215_steps(0.5, invert=True, offset_deg=10.0), 7200, 0)
        ]

        # Zeroing joints moves all 3 servos together in one sync write to their neutral pose offsets.
        session.zero_joints()
        session.hardware.flush_pending()
        sent_ids = {sid: pos for sid, pos, _spd, _acc in pkt.sync_writes[-1]}
        assert sent_ids[1] == rad_to_st3215_steps(0.0, offset_deg=off0)
        assert sent_ids[2] == rad_to_st3215_steps(0.0, offset_deg=off1)
        assert sent_ids[3] == rad_to_st3215_steps(0.0, invert=True, offset_deg=10.0)

        # Disabling torque sends torque=0 and pauses live sync so sliders don't re-energize servos.
        tx_before = len(pkt.sync_writes)
        tq_off = session.set_hardware_torque(False)
        assert tq_off["hardware"]["torque_enabled"] is False
        assert tq_off["hardware"]["live_sync"] is False
        assert pkt.torque_writes[-3:] == [(1, 0), (2, 0), (3, 0)]

        session.set_target(0, 0.8)
        session.hardware.flush_pending()
        assert len(pkt.sync_writes) == tx_before

        # Explicit Sync All transmits current targets immediately.
        session.sync_hardware_now()
        assert len(pkt.sync_writes) == tx_before + 1
        assert pkt.servos[1]["pos"] == rad_to_st3215_steps(0.8, offset_deg=off0)

        # Read back present positions reflects servo state.
        read_state = session.read_hardware_positions()
        assert read_state["hardware"]["channels"][0]["present_steps"] == rad_to_st3215_steps(
            0.8, offset_deg=off0
        )

        # Disconnect cleanly with torque disable.
        disc = session.disconnect_hardware(disable_torque=True)
        assert disc["hardware"]["connected"] is False
        assert ph.closed is True
    finally:
        session.close()


def test_playground_hardware_http_endpoints_and_ui() -> None:
    factory, created = _make_fake_driver(online_ids=(1, 2, 3), initial_pos=2048)
    session = PlaygroundSession(
        "real_desk_lamp",
        width=160,
        height=120,
        seed=0,
        hardware_driver_factory=factory,
    )
    hub = _FrameHub()
    try:
        client = TestClient(create_playground_app(session, hub))

        # HTML includes ST3215-HS controls (ESP32-S3 & USB-TTL) and API routes.
        html = client.get("/").text
        assert "ST3215-HS Servos" in html
        assert "ESP32-S3 (Single-Pin USB)" in html
        assert "/api/hardware/connect" in html
        assert "/api/hardware/ports" in html

        # List serial ports endpoint works cleanly.
        ports_res = client.get("/api/hardware/ports")
        assert ports_res.status_code == 200
        ports_data = ports_res.json()
        assert isinstance(ports_data["ports"], list)
        assert len(ports_data["hardware"]["channels"]) == 3

        # Operations requiring an active connection return 400 while disconnected.
        assert client.post("/api/hardware/sync").status_code == 400
        assert client.post("/api/hardware/torque", json={"enabled": False}).status_code == 400
        assert client.post("/api/hardware/read").status_code == 400
        assert client.post("/api/hardware/ping").status_code == 400

        # Connect only ID 1 (bottom) and ID 3 (head), leaving ID 2 unselected.
        conn_res = client.post(
            "/api/hardware/connect",
            json={
                "port": "/dev/cu.usbserial-510",
                "baudrate": 1000000,
                "half_duplex_echo": True,
                "speed": 1800,
                "acc": 60,
                "channels": [
                    {"joint_index": 0, "servo_id": 1, "enabled": True},
                    {"joint_index": 1, "servo_id": 2, "enabled": False},
                    {"joint_index": 2, "servo_id": 3, "enabled": True},
                ],
            },
        )
        assert conn_res.status_code == 200
        hw = conn_res.json()["hardware"]
        assert hw["connected"] is True
        assert hw["enabled_count"] == 2
        assert hw["online_count"] == 2

        _ph, pkt = created[0]
        assert pkt.ping_calls == [1, 3]
        off0 = hw["channels"][0]["offset_deg"]
        off1 = hw["channels"][1]["offset_deg"]
        off2 = hw["channels"][2]["offset_deg"]
        assert off0 == pytest.approx(-11.46, abs=0.05)
        assert off1 == pytest.approx(101.46, abs=0.05)
        assert off2 == pytest.approx(64.22, abs=0.05)

        # Moving joint 0 and joint 2 via /api/joints moves IDs 1 and 3; joint 1 (disabled) does not move ID 2.
        assert client.post("/api/joints", json={"index": 0, "value": 0.4}).status_code == 200
        assert client.post("/api/joints", json={"index": 1, "value": 0.4}).status_code == 200
        assert client.post("/api/joints", json={"index": 2, "value": -0.5}).status_code == 200
        session.hardware.flush_pending()

        assert pkt.servos[1]["pos"] == rad_to_st3215_steps(0.4, offset_deg=off0)
        assert pkt.servos[2]["pos"] == ST3215_CENTER_STEP  # untouched because disabled
        assert pkt.servos[3]["pos"] == rad_to_st3215_steps(-0.5, offset_deg=off2)

        # Enable ID 2 live via /api/hardware/config -> re-pings ID 2!
        cfg_res = client.post(
            "/api/hardware/config",
            json={
                "channels": [
                    {"joint_index": 0, "servo_id": 1, "enabled": True},
                    {"joint_index": 1, "servo_id": 2, "enabled": True},
                    {"joint_index": 2, "servo_id": 3, "enabled": True},
                ]
            },
        )
        assert cfg_res.status_code == 200
        assert cfg_res.json()["hardware"]["online_count"] == 3

        # Sync all, read, ping, calibrate, torque, disconnect.
        assert client.post("/api/hardware/sync").status_code == 200
        assert pkt.servos[2]["pos"] == rad_to_st3215_steps(0.4, offset_deg=off1)
        assert client.post("/api/hardware/read").status_code == 200
        assert client.post("/api/hardware/ping").status_code == 200

        # Simulate user physically moving servo 1 to step 2560 (+45°) at sim q=0, then clicking Match Pose.
        assert client.post("/api/control", json={"action": "zero"}).status_code == 200
        session.hardware.flush_pending()
        pkt.servos[1]["pos"] = 2560
        cal_res = client.post("/api/hardware/calibrate")
        assert cal_res.status_code == 200
        assert cal_res.json()["hardware"]["channels"][0]["offset_deg"] == pytest.approx(45.0, abs=0.1)

        assert client.post("/api/hardware/torque", json={"enabled": False}).status_code == 200
        disc_res = client.post("/api/hardware/disconnect", json={"disable_torque": False})
        assert disc_res.status_code == 200
        assert disc_res.json()["hardware"]["connected"] is False
    finally:
        hub.close()
        session.close()


def test_playground_policy_execution_streams_to_connected_st3215_servos(tmp_path: Path) -> None:
    import torch

    from itwalks.ppo import ActorCritic, PPOConfig, RunningMeanStd, save_checkpoint
    from itwalks.registry import get_object_spec
    from itwalks.scene_builder import describe_observation_layout, extract_ctrlrange

    spec = get_object_spec("real_desk_lamp")
    factory, created = _make_fake_driver(online_ids=(1, 2, 3), initial_pos=2048)
    session = PlaygroundSession(
        "real_desk_lamp",
        width=160,
        height=120,
        seed=0,
        hardware_driver_factory=factory,
    )
    try:
        layout = describe_observation_layout(
            "imu", len(session.env.obj_slice.joint_qpos_adrs), len(session.joint_specs)
        )
        obs_dim = sum(int(entry["size"]) for entry in layout)
        agent = ActorCritic(obs_dim=obs_dim, act_dim=3, hidden_dim=32)
        with torch.no_grad():
            final_linear = agent.actor_mean[-2]
            assert isinstance(final_linear, torch.nn.Linear)
            final_linear.weight.zero_()
            final_linear.bias.copy_(torch.tensor([2.5, -2.5, 2.5], dtype=torch.float32))
        obs_rms = RunningMeanStd(shape=(obs_dim,))
        ckpt_path = tmp_path / "policy.pt"
        save_checkpoint(
            path=ckpt_path,
            agent=agent,
            obs_rms=obs_rms,
            spec=spec,
            config=PPOConfig(hidden_dim=32, obs_mode="imu"),
            global_step=100,
            mean_distance=1.0,
            mean_return=10.0,
            obs_mode="imu",
            phase_clock_hz=(1.0, 2.0),
            ctrlrange=extract_ctrlrange(session.env.obj_slice),
        )
        session.load_policy_checkpoint(ckpt_path)
        session.connect_hardware("/dev/cu.usbserial-510")
        session.set_policy_active(True)
        assert session.step_once()
        session.hardware.flush_pending()

        _ph, pkt = created[0]
        assert len(pkt.sync_writes) >= 1
        targets = session.targets
        offsets = [c["offset_deg"] for c in session.hardware.get_status()["channels"]]
        for idx, sid in enumerate((1, 2, 3)):
            assert pkt.servos[sid]["pos"] == rad_to_st3215_steps(
                float(targets[idx]), offset_deg=offsets[idx]
            )
    finally:
        session.close()


def test_playground_sim_pos_sync_source_mirrors_mujoco_joint_trajectory() -> None:
    factory, created = _make_fake_driver(online_ids=(1, 2, 3), initial_pos=2048)
    session = PlaygroundSession(
        "real_desk_lamp",
        width=160,
        height=120,
        seed=0,
        hardware_driver_factory=factory,
    )
    try:
        st = session.connect_hardware("/dev/cu.usbserial-510", sync_source="sim_pos")
        assert st["hardware"]["sync_source"] == "sim_pos"
        off0 = st["hardware"]["channels"][0]["offset_deg"]
        _ph, pkt = created[0]

        # Setting a target alone does not jump servos in sim_pos mode until MuJoCo steps.
        session.set_target(0, 0.9)
        session.hardware.flush_pending()
        assert pkt.sync_writes == []

        # Stepping MuJoCo streams the actual simulated qpos (intermediate angle, not full 0.9 yet).
        assert session.step_once()
        session.hardware.flush_pending()
        sim_q0 = session.get_state()["joints"][0]["position"]
        assert 0.0 < sim_q0 < 0.5
        assert pkt.servos[1]["pos"] == rad_to_st3215_steps(sim_q0, offset_deg=off0)
    finally:
        session.close()


class FakeESP32Serial:
    """In-memory emulator of ``st3215_esp32s3.ino`` USB Serial responses (with per-ID sync)."""

    def __init__(self, online_ids: tuple[int, ...] = (1, 2, 3), initial_pos: int = 2048) -> None:
        self.servos: dict[int, dict[str, int]] = {
            sid: {"model": 777, "pos": initial_pos, "torque": 1} for sid in online_ids
        }
        self.commands: list[str] = []
        self._rx_lines: deque[bytes] = deque()
        self.is_open = True
        self.closed = False

    def reset_input_buffer(self) -> None:
        self._rx_lines.clear()

    def flush(self) -> None:
        return

    def close(self) -> None:
        self.is_open = False
        self.closed = True

    def write(self, data: bytes) -> int:
        cmd = data.decode("utf-8").strip()
        self.commands.append(cmd)
        parts = cmd.split()
        verb = parts[0].lower() if parts else ""

        if verb == "help":
            self._rx_lines.append(b"Commands:\n")
            self._rx_lines.append(b"OK\n")
        elif verb == "ping" and len(parts) >= 2:
            sid = int(parts[1])
            if sid in self.servos:
                model = self.servos[sid]["model"]
                self._rx_lines.append(f"ID={sid} MODEL={model} ERR=0x00\n".encode())
                self._rx_lines.append(b"OK\n")
            else:
                self._rx_lines.append(f"ERR no response from ID {sid}\n".encode())
        elif verb == "read" and len(parts) >= 2:
            any_fail = False
            for token in parts[1:]:
                for raw_id in token.split(","):
                    if not raw_id:
                        continue
                    sid = int(raw_id)
                    if sid in self.servos:
                        pos = self.servos[sid]["pos"]
                        self._rx_lines.append(
                            f"ID={sid} | Pos={pos} (+0.0 deg) | Spd=0 | Load=0 | V=12.1V | T=28C | I=0mA | Mov=0 | Err=0x00\n".encode()
                        )
                    else:
                        self._rx_lines.append(f"ID={sid} | READ_ERR\n".encode())
                        any_fail = True
            self._rx_lines.append(b"ERR one or more reads failed\n" if any_fail else b"OK\n")
        elif verb == "sync" and len(parts) >= 2 and ":" in parts[1]:
            idx = 1
            moved: list[str] = []
            while idx < len(parts) and ":" in parts[idx]:
                for pair in parts[idx].split(","):
                    if not pair:
                        continue
                    raw_id, raw_deg = pair.split(":", 1)
                    sid = int(raw_id)
                    deg = float(raw_deg)
                    step = max(0, min(4095, round(2048.0 + (deg / 360.0) * 4096.0)))
                    if sid in self.servos:
                        self.servos[sid]["pos"] = step
                        self.servos[sid]["torque"] = 1
                    moved.append(f"{sid}:{deg:+.1f}({step})")
                idx += 1
            self._rx_lines.append(f"Sync {len(moved)} servo(s): {' '.join(moved)}\n".encode())
            self._rx_lines.append(b"OK\n")
        elif verb == "pos" and len(parts) >= 3:
            sid = int(parts[1])
            step = int(parts[2])
            if sid in self.servos:
                self.servos[sid]["pos"] = step
                self.servos[sid]["torque"] = 1
                self._rx_lines.append(f"Moved ID={sid} -> step {step} (+0.0 deg) [err=0x00]\n".encode())
                self._rx_lines.append(b"OK\n")
            else:
                self._rx_lines.append(f"ERR no response from ID {sid}\n".encode())
        elif verb == "torque" and len(parts) >= 3:
            sid = int(parts[1])
            en = int(parts[2])
            if sid in self.servos:
                self.servos[sid]["torque"] = en
                self._rx_lines.append(f"ID={sid} torque={'ON' if en else 'OFF'}\n".encode())
                self._rx_lines.append(b"OK\n")
            else:
                self._rx_lines.append(f"ERR no response from ID {sid}\n".encode())
        elif verb == "zero" and len(parts) >= 2:
            sid = int(parts[1])
            if sid in self.servos:
                self.servos[sid]["pos"] = 2048
                self._rx_lines.append(f"ID={sid} calibrated current angle as 0.0 deg (step 2048)\n".encode())
                self._rx_lines.append(b"OK\n")
            else:
                self._rx_lines.append(f"ERR no response from ID {sid}\n".encode())
        else:
            self._rx_lines.append(f"ERR unknown command '{verb}'\n".encode())
        return len(data)

    def readline(self) -> bytes:
        return self._rx_lines.popleft() if self._rx_lines else b""


def test_esp32_s3_packet_handler_and_playground_integration() -> None:
    from stservo_python import ESP32ServoClient

    fake_ser = FakeESP32Serial(online_ids=(1, 2, 3), initial_pos=2048)
    seen_transports: list[str] = []

    def esp32_factory(
        port: str, baudrate: int, half_duplex_echo: bool, transport: str
    ) -> tuple[ESP32S3PortHandler, ESP32S3PacketHandler]:
        seen_transports.append(transport)
        client = ESP32ServoClient(port=port, baudrate=115200, timeout=0.1)
        client._ser = fake_ser  # inject in-memory serial stream into real ESP32ServoClient
        ph = ESP32S3PortHandler(port, client, servo_baudrate=baudrate)
        pkt = ESP32S3PacketHandler(ph)
        return ph, pkt

    session = PlaygroundSession(
        "real_desk_lamp",
        width=160,
        height=120,
        seed=0,
        hardware_driver_factory=esp32_factory,
    )
    hub = _FrameHub()
    try:
        client = TestClient(create_playground_app(session, hub))

        # Default transport is esp32_s3.
        st = client.post(
            "/api/hardware/connect",
            json={"port": "/dev/cu.usbmodem5101", "transport": "esp32_s3"},
        )
        assert st.status_code == 200
        hw = st.json()["hardware"]
        assert hw["connected"] is True
        assert hw["transport"] == "esp32_s3"
        assert hw["online_count"] == 3
        assert seen_transports == ["esp32_s3"]

        off0, off1, off2 = (c["offset_deg"] for c in hw["channels"])

        # Move bottom joint -> sends single-packet `sync 1:<deg> 0 0` over ESP32-S3 USB serial.
        assert client.post("/api/joints", json={"index": 0, "value": 0.35}).status_code == 200
        session.hardware.flush_pending()
        exp_step0 = rad_to_st3215_steps(0.35, offset_deg=off0)
        assert fake_ser.servos[1]["pos"] == exp_step0
        assert any(c.startswith("sync 1:") and c.endswith(" 0 0") for c in fake_ser.commands)

        # Zero all joints -> sends ONE single per-ID `sync 1:<deg> 2:<deg> 3:<deg> 0 0` command!
        sync_cmds_before = [c for c in fake_ser.commands if c.startswith("sync ")]
        assert client.post("/api/control", json={"action": "zero"}).status_code == 200
        session.hardware.flush_pending()
        sync_cmds_after = [c for c in fake_ser.commands if c.startswith("sync ")]
        assert len(sync_cmds_after) == len(sync_cmds_before) + 1
        last_sync = sync_cmds_after[-1]
        assert "1:" in last_sync and "2:" in last_sync and "3:" in last_sync
        assert fake_ser.servos[1]["pos"] == rad_to_st3215_steps(0.0, offset_deg=off0)
        assert fake_ser.servos[2]["pos"] == rad_to_st3215_steps(0.0, offset_deg=off1)
        assert fake_ser.servos[3]["pos"] == rad_to_st3215_steps(0.0, offset_deg=off2)

        # Torque OFF -> sends `torque <id> 0` for IDs 1, 2, 3.
        tq = client.post("/api/hardware/torque", json={"enabled": False})
        assert tq.status_code == 200
        assert fake_ser.servos[1]["torque"] == 0
        assert fake_ser.servos[2]["torque"] == 0
        assert fake_ser.servos[3]["torque"] == 0

        # Read positions -> uses batch `read 1,2,3` in a single command!
        fake_ser.servos[2]["pos"] = 3072
        rd = client.post("/api/hardware/read")
        assert rd.status_code == 200
        assert rd.json()["hardware"]["channels"][1]["present_steps"] == 3072
        assert "read 1,2,3" in fake_ser.commands

        # Disconnect closes serial cleanly.
        disc = client.post("/api/hardware/disconnect")
        assert disc.status_code == 200
        assert fake_ser.closed is True
    finally:
        hub.close()
        session.close()
