"""Real-time Feetech ST3215-HS servo bridge for the ItWalks Playground.

Supports both:
- **ESP32-S3 single-pin USB controller** (``examples/esp32_s3/st3215_esp32s3.ino`` from
  ``stservo-python`` over USB CDC at 115200 baud, GPIO 17 -> ST3215 bus) — default
- **Direct USB-TTL converter** via ``scservo_sdk`` (``PortHandler`` + ``sms_sts``)

Discovers serial ports, pings/connects selectable servos (defaulting to ID 1 bottom,
ID 2 middle, ID 3 head), auto-loads URDF neutral pose offsets, and streams synchronized
joint position commands in a dedicated non-blocking background thread.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)
_SERIAL_ERRORS = (OSError, RuntimeError, ValueError, AttributeError, TypeError)

ST3215_STEPS_PER_REV = 4096
ST3215_MIN_STEP = 0
ST3215_MAX_STEP = 4095
ST3215_CENTER_STEP = 2048
ST3215_MAX_SPEED = 32766

DEFAULT_BAUDRATE = 1_000_000
SUPPORTED_BAUDRATES: tuple[int, ...] = (
    1_000_000,
    500_000,
    250_000,
    128_000,
    115_200,
    57_600,
    38_400,
)
# Feetech STS/ST3215 protocol: speed=0 means unlimited/max motor speed (~106 RPM on ST3215-HS),
# acc=0 disables the internal trapezoidal ramp for instant response.
DEFAULT_SERVO_SPEED = 0
DEFAULT_SERVO_ACC = 0
DEFAULT_SYNC_HZ = 100.0
MIN_SERVO_ID = 0
MAX_SERVO_ID = 252

SyncSource = Literal["target", "sim_pos"]
SYNC_SOURCES: tuple[SyncSource, ...] = ("target", "sim_pos")

TransportMode = Literal["esp32_s3", "usb_ttl"]
TRANSPORT_MODES: tuple[TransportMode, ...] = ("esp32_s3", "usb_ttl")
DEFAULT_TRANSPORT: TransportMode = "esp32_s3"
ESP32_USB_BAUDRATE = 115_200

DEFAULT_SERVO_ROLES: tuple[str, ...] = ("bottom", "middle", "head")

# Feetech STS/SMS SRAM torque enable register address (matches scservo_sdk.SMS_STS_TORQUE_ENABLE).
_SMS_STS_TORQUE_ENABLE = 40
_COMM_SUCCESS = 0
_COMM_RX_TIMEOUT = -6
_COMM_NOT_AVAILABLE = -9

_RE_ESP32_ID = re.compile(r"\bID=(\d+)\b")
_RE_ESP32_MODEL = re.compile(r"\bMODEL=(\d+)\b")
_RE_ESP32_ERR = re.compile(r"\bErr=0x([0-9A-Fa-f]+)\b", re.IGNORECASE)
_RE_ESP32_POS = re.compile(r"\bPos=(-?\d+)\b")


def rad_to_st3215_steps(
    rad: float,
    *,
    center_step: int = ST3215_CENTER_STEP,
    invert: bool = False,
    offset_deg: float = 0.0,
) -> int:
    """Convert a joint angle in radians to a clamped ST3215 position step in ``[0, 4095]``.

    Default centered mapping matches ``STServo_Python`` (``0° = step 2048``,
    ``4096 steps = 360° = 2π rad``). ``offset_deg`` is the joint's neutral angle relative to
    the physical servo's zero (e.g. baked URDF ``<origin rpy>`` pose offset), so flipping
    ``invert`` mirrors both the joint motion and neutral offset symmetrically around ``0°``.
    """
    r = float(rad)
    off = float(offset_deg)
    if not math.isfinite(r):
        raise ValueError(f"Joint angle must be finite; got {rad!r}.")
    if not math.isfinite(off):
        raise ValueError(f"Servo offset_deg must be finite; got {offset_deg!r}.")
    sign = -1.0 if invert else 1.0
    deg = sign * (math.degrees(r) + off)
    steps = round(float(center_step) + (deg / 360.0) * float(ST3215_STEPS_PER_REV))
    return int(max(ST3215_MIN_STEP, min(ST3215_MAX_STEP, steps)))


def st3215_steps_to_deg(
    steps: int,
    *,
    center_step: int = ST3215_CENTER_STEP,
) -> float:
    """Convert a raw ST3215 step (``0..4095``) to centered degrees (``-180°..+180°``)."""
    return ((float(steps) - float(center_step)) / float(ST3215_STEPS_PER_REV)) * 360.0


def st3215_steps_to_rad(
    steps: int,
    *,
    center_step: int = ST3215_CENTER_STEP,
    invert: bool = False,
    offset_deg: float = 0.0,
) -> float:
    """Invert ``rad_to_st3215_steps`` back into joint radians."""
    deg = st3215_steps_to_deg(steps, center_step=center_step)
    sign = -1.0 if invert else 1.0
    return math.radians((deg / sign) - float(offset_deg))


def _wrap_deg_180(deg: float) -> float:
    wrapped = ((float(deg) + 180.0) % 360.0) - 180.0
    if wrapped == -180.0 and deg > 0.0:
        return 180.0
    return wrapped


def extract_urdf_joint_offsets_deg(urdf_path: str | Path) -> dict[str, float]:
    """Extract per-joint neutral pose offsets (degrees) baked into URDF ``<joint><origin rpy>``.

    When a CAD assembly (whose raw servo zero points straight up / collinear) is imported with
    a bent standing neutral pose baked into ``<origin rpy>`` along each revolute joint's axis,
    this recovers the exact angle offset between MuJoCo ``q = 0`` and servo ``0°`` (step 2048).
    """
    path = Path(urdf_path)
    if not path.is_file():
        return {}
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        logger.debug("Skipping URDF joint offset extraction for %s: %s", path, exc)
        return {}

    offsets: dict[str, float] = {}
    for joint in root.findall("joint"):
        jtype = (joint.attrib.get("type") or "").strip().lower()
        jname = (joint.attrib.get("name") or "").strip()
        if not jname or jtype not in ("revolute", "continuous"):
            continue

        origin_el = joint.find("origin")
        axis_el = joint.find("axis")
        raw_rpy = origin_el.attrib.get("rpy", "0 0 0") if origin_el is not None else "0 0 0"
        raw_axis = axis_el.attrib.get("xyz", "1 0 0") if axis_el is not None else "1 0 0"
        try:
            rpy = [float(v) for v in raw_rpy.split()]
            axis = [float(v) for v in raw_axis.split()]
        except ValueError:
            continue
        if len(rpy) != 3 or len(axis) != 3:
            continue
        norm = math.sqrt(axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2)
        if norm <= 1e-12:
            continue
        ax, ay, az = axis[0] / norm, axis[1] / norm, axis[2] / norm
        proj = rpy[0] * ax + rpy[1] * ay + rpy[2] * az
        # Only treat pure around-joint-axis rpy as a servo neutral offset (avoid frame rotations).
        res_x = rpy[0] - proj * ax
        res_y = rpy[1] - proj * ay
        res_z = rpy[2] - proj * az
        if math.sqrt(res_x * res_x + res_y * res_y + res_z * res_z) > 1e-3:
            continue
        deg = round(_wrap_deg_180(math.degrees(proj)), 2)
        if abs(deg) < 1e-6:
            deg = 0.0
        offsets[jname] = deg
    return offsets


def _is_usb_serial_port(port: Any) -> bool:
    device_lower = str(getattr(port, "device", "") or "").lower()
    vid = getattr(port, "vid", None)
    return vid is not None or "usb" in device_lower or "acm" in device_lower


def _is_esp32_serial_port(port: Any) -> bool:
    device_lower = str(getattr(port, "device", "") or "").lower()
    desc_lower = str(getattr(port, "description", "") or "").lower()
    vid = getattr(port, "vid", None)
    return (
        vid == 0x303A
        or "usbmodem" in device_lower
        or "esp32" in desc_lower
        or "jtag" in desc_lower
    )


def is_pyserial_available() -> bool:
    """Return True when ``pyserial`` can be imported (required for ESP32-S3 and USB-TTL)."""
    try:
        import serial  # noqa: F401
    except ImportError:
        return False
    return True


def is_stservo_sdk_available() -> bool:
    """Return True when ``scservo_sdk`` and ``pyserial`` can be imported."""
    try:
        import scservo_sdk  # noqa: F401
        import serial  # noqa: F401
    except ImportError:
        return False
    return True


def _close_port_quietly(port_handler: Any) -> None:
    if port_handler is None:
        return
    try:
        port_handler.closePort()
    except _SERIAL_ERRORS as exc:
        logger.debug("Ignoring error while closing serial port: %s", exc)


def get_env_serial_defaults() -> dict[str, Any]:
    """Read optional ``ESP32_PORT`` / ``STSERVO_*`` defaults from ``.env`` without exiting."""
    try:
        from stservo_python import load_dotenv

        load_dotenv()
    except (ImportError, OSError, ValueError) as exc:
        logger.debug("Skipping stservo_python .env load: %s", exc)

    esp32_port = (os.environ.get("ESP32_PORT") or "").strip() or None
    usb_ttl_port = (
        os.environ.get("STSERVO_PORT") or os.environ.get("DEVICENAME") or ""
    ).strip() or None
    port = esp32_port or usb_ttl_port

    raw_baud = (os.environ.get("STSERVO_BAUDRATE") or os.environ.get("BAUDRATE") or "").strip()
    try:
        baudrate = int(raw_baud) if raw_baud else DEFAULT_BAUDRATE
    except ValueError:
        baudrate = DEFAULT_BAUDRATE
    if baudrate not in SUPPORTED_BAUDRATES:
        baudrate = DEFAULT_BAUDRATE

    raw_echo = (os.environ.get("STSERVO_HALF_DUPLEX_ECHO") or "").strip().lower()
    half_duplex_echo = raw_echo in ("1", "true", "yes", "on")

    return {
        "transport": DEFAULT_TRANSPORT,
        "port": port,
        "esp32_port": esp32_port,
        "usb_ttl_port": usb_ttl_port,
        "baudrate": baudrate,
        "half_duplex_echo": half_duplex_echo,
    }


def list_serial_ports(*, usb_only: bool = False) -> list[dict[str, Any]]:
    """List available serial devices via ``pyserial`` (ESP32-S3 and USB devices sorted first)."""
    try:
        from serial.tools import list_ports as pyserial_list_ports
    except ImportError:
        return []

    raw_ports = sorted(pyserial_list_ports.comports(), key=lambda p: str(p.device))
    results: list[dict[str, Any]] = []
    for port in raw_ports:
        is_usb = _is_usb_serial_port(port)
        is_esp32 = _is_esp32_serial_port(port)
        if usb_only and not is_usb:
            continue
        vid = getattr(port, "vid", None)
        pid = getattr(port, "pid", None)
        results.append(
            {
                "device": str(port.device),
                "description": str(getattr(port, "description", "") or ""),
                "manufacturer": str(getattr(port, "manufacturer", "") or ""),
                "product": str(getattr(port, "product", "") or ""),
                "vid_pid": f"{vid:04X}:{pid:04X}" if (vid is not None and pid is not None) else None,
                "serial_number": str(getattr(port, "serial_number", "") or ""),
                "is_usb": is_usb,
                "is_esp32": is_esp32,
            }
        )

    # Prefer ESP32-S3 and USB-TTL devices at the top of the dropdown.
    results.sort(key=lambda item: (not item["is_esp32"], not item["is_usb"], item["device"]))
    return results


@dataclass
class ServoChannelConfig:
    """Mapping between one playground joint index and one physical ST3215 servo ID."""

    joint_index: int
    servo_id: int
    role: str
    joint_label: str
    enabled: bool = True
    invert: bool = False
    offset_deg: float = 0.0
    center_step: int = ST3215_CENTER_STEP

    def to_dict(self) -> dict[str, Any]:
        return {
            "joint_index": self.joint_index,
            "servo_id": self.servo_id,
            "role": self.role,
            "joint_label": self.joint_label,
            "enabled": self.enabled,
            "invert": self.invert,
            "offset_deg": self.offset_deg,
            "center_step": self.center_step,
        }


@dataclass
class ServoChannelRuntime:
    """Live runtime telemetry for a single mapped ST3215 servo."""

    online: bool = False
    model_number: int | None = None
    last_target_rad: float | None = None
    last_sent_steps: int | None = None
    present_steps: int | None = None
    present_deg: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "online": self.online,
            "model_number": self.model_number,
            "last_target_rad": self.last_target_rad,
            "last_sent_steps": self.last_sent_steps,
            "present_steps": self.present_steps,
            "present_deg": self.present_deg,
            "error": self.error,
        }


DriverFactory = Callable[..., tuple[Any, Any]]


class ESP32S3PortHandler:
    """Thin port wrapper around ``stservo_python.ESP32ServoClient``."""

    def __init__(
        self,
        port_name: str,
        client: Any,
        *,
        servo_baudrate: int = DEFAULT_BAUDRATE,
    ) -> None:
        self.port_name = port_name
        self.client = client
        self.baudrate = int(servo_baudrate)
        self.half_duplex_echo = False
        self.is_open = True

    def closePort(self) -> None:
        self.is_open = False
        if self.client is not None:
            try:
                self.client.close()
            finally:
                self.client = None


class ESP32S3GroupSyncWrite:
    """Single-packet per-ID sync writer using ``ESP32ServoClient.sync`` (``sync 1:deg 2:deg ...``).

    Sends ONE broadcast ``INST_SYNC_WRITE`` bus packet on the ESP32-S3 (no per-servo RX status
    wait, <2 ms USB turnaround) for 1..20 servos simultaneously.
    """

    def __init__(self, packet_handler: ESP32S3PacketHandler) -> None:
        self._ph = packet_handler
        self._staged: list[tuple[int, int, int, int]] = []

    def stage(self, scs_id: int, position: int, speed: int, acc: int) -> bool:
        self._staged.append((int(scs_id), int(position), int(speed), int(acc)))
        return True

    def clearParam(self) -> None:
        self._staged.clear()

    def txPacket(self) -> int:
        if not self._staged:
            return _COMM_NOT_AVAILABLE
        client = self._ph.port_handler.client
        if client is None:
            self._ph.last_comm_error = "ESP32-S3 connection is closed."
            return _COMM_RX_TIMEOUT

        batch = list(self._staged)
        # Group by (speed, acc) in case items differ; normally all items share one speed/acc.
        groups: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for sid, step, speed, acc in batch:
            deg = round(max(-180.0, min(180.0, st3215_steps_to_deg(step))), 2)
            groups.setdefault((speed, acc), []).append((sid, deg))

        try:
            for (speed, acc), targets in groups.items():
                client.sync(targets, speed=speed, acc=acc)
        except _SERIAL_ERRORS as exc:
            self._ph.last_comm_error = str(exc)
            return _COMM_RX_TIMEOUT

        self._ph.last_comm_error = ""
        return _COMM_SUCCESS


class ESP32S3PacketHandler:
    """``sms_sts``-compatible packet adapter backed by ``stservo_python.ESP32ServoClient``.

    Speaks the low-latency persistent USB Serial protocol implemented in
    ``STServo_Python/examples/esp32_s3/st3215_esp32s3/st3215_esp32s3.ino``
    (``ping``, ``read``, per-ID ``sync``, ``torque``, ``zero``, ``baud``).
    """

    def __init__(self, port_handler: ESP32S3PortHandler) -> None:
        self.port_handler = port_handler
        self.groupSyncWrite = ESP32S3GroupSyncWrite(self)
        self.last_comm_error: str = ""

    def ping(self, scs_id: int) -> tuple[int, int, int]:
        client = self.port_handler.client
        if client is None:
            self.last_comm_error = "ESP32-S3 connection is closed."
            return 0, _COMM_RX_TIMEOUT, 0
        try:
            lines = client.ping(int(scs_id))
        except _SERIAL_ERRORS as exc:
            self.last_comm_error = str(exc)
            return 0, _COMM_RX_TIMEOUT, 0
        joined = "\n".join(lines)
        model_m = _RE_ESP32_MODEL.search(joined)
        err_m = _RE_ESP32_ERR.search(joined)
        model_num = int(model_m.group(1)) if model_m else 0
        rx_err = int(err_m.group(1), 16) if err_m else 0
        self.last_comm_error = ""
        return model_num, _COMM_SUCCESS, rx_err

    def ReadPos(self, scs_id: int) -> tuple[int, int, int]:
        client = self.port_handler.client
        if client is None:
            self.last_comm_error = "ESP32-S3 connection is closed."
            return 0, _COMM_RX_TIMEOUT, 0
        try:
            lines = client.read(int(scs_id))
        except _SERIAL_ERRORS as exc:
            self.last_comm_error = str(exc)
            return 0, _COMM_RX_TIMEOUT, 0
        joined = "\n".join(lines)
        pos_m = _RE_ESP32_POS.search(joined)
        if not pos_m:
            self.last_comm_error = f"Unexpected read response for ID {scs_id}: {joined!r}"
            return 0, _COMM_RX_TIMEOUT, 0
        err_m = _RE_ESP32_ERR.search(joined)
        rx_err = int(err_m.group(1), 16) if err_m else 0
        self.last_comm_error = ""
        return int(pos_m.group(1)), _COMM_SUCCESS, rx_err

    def read_positions_batch(self, scs_ids: Sequence[int]) -> dict[int, tuple[int, int, int]] | None:
        """Batch-read multiple servo IDs via a single ``read id1,id2,...`` command."""
        client = self.port_handler.client
        if client is None or not scs_ids:
            return None
        try:
            lines = client.read(*(int(sid) for sid in scs_ids))
        except _SERIAL_ERRORS:
            return None
        parsed: dict[int, tuple[int, int, int]] = {}
        for line in lines:
            id_m = _RE_ESP32_ID.search(line)
            pos_m = _RE_ESP32_POS.search(line)
            if not id_m or not pos_m:
                continue
            err_m = _RE_ESP32_ERR.search(line)
            rx_err = int(err_m.group(1), 16) if err_m else 0
            parsed[int(id_m.group(1))] = (int(pos_m.group(1)), _COMM_SUCCESS, rx_err)
        return parsed if len(parsed) == len(scs_ids) else None

    def SyncWritePosEx(self, scs_id: int, position: int, speed: int, acc: int) -> bool:
        return self.groupSyncWrite.stage(scs_id, position, speed, acc)

    def write1ByteTxRx(self, scs_id: int, address: int, value: int) -> tuple[int, int]:
        client = self.port_handler.client
        if client is None:
            self.last_comm_error = "ESP32-S3 connection is closed."
            return _COMM_RX_TIMEOUT, 0
        if int(address) == _SMS_STS_TORQUE_ENABLE:
            try:
                if int(value) == 128:
                    client.zero(int(scs_id))
                else:
                    client.torque(int(scs_id), bool(int(value)))
            except _SERIAL_ERRORS as exc:
                self.last_comm_error = str(exc)
                return _COMM_RX_TIMEOUT, 0
            self.last_comm_error = ""
            return _COMM_SUCCESS, 0
        self.last_comm_error = f"Unsupported register write {address} on ESP32-S3 bridge"
        return _COMM_NOT_AVAILABLE, 0

    def getTxRxResult(self, result: int) -> str:
        if result == _COMM_SUCCESS:
            return "[ESP32-S3] OK"
        return self.last_comm_error or f"[ESP32-S3] Error ({result})"

    def getRxPacketError(self, error: int) -> str:
        return "" if error == 0 else f"[ServoStatus] Error 0x{int(error):02X}"


def _open_esp32_driver(port: str, servo_baudrate: int) -> tuple[ESP32S3PortHandler, ESP32S3PacketHandler]:
    """Open a persistent ``ESP32ServoClient`` connection to ``st3215_esp32s3.ino``."""
    try:
        from stservo_python import ESP32ServoClient, ESP32ServoError
    except ImportError as exc:
        raise RuntimeError(
            "stservo-python (with ESP32ServoClient) is not installed. "
            "Run `uv sync` to install the latest stservo-python package."
        ) from exc

    client = ESP32ServoClient(port=port, baudrate=ESP32_USB_BAUDRATE, timeout=0.1)
    try:
        client.open()
    except Exception as exc:
        raise RuntimeError(f"Failed to open ESP32-S3 port '{port}': {exc}") from exc

    port_handler = ESP32S3PortHandler(port, client, servo_baudrate=servo_baudrate)
    packet_handler = ESP32S3PacketHandler(port_handler)

    # Probe controller readiness (handles both instant native USB CDC and auto-resetting UART boards).
    try:
        client.send("help", timeout=0.5)
    except ESP32ServoError:
        time.sleep(0.5)
        try:
            client.send("help", timeout=1.0)
        except ESP32ServoError as exc:
            _close_port_quietly(port_handler)
            raise RuntimeError(
                f"No response from ESP32-S3 on '{port}' ({exc}). "
                "Verify the latest st3215_esp32s3.ino is flashed and USB CDC On Boot is Enabled."
            ) from exc

    if int(servo_baudrate) != DEFAULT_BAUDRATE:
        try:
            client.send(f"baud {int(servo_baudrate)}", timeout=0.6)
        except ESP32ServoError as exc:
            _close_port_quietly(port_handler)
            raise RuntimeError(
                f"Failed to set ESP32-S3 servo bus baudrate to {servo_baudrate}: {exc}"
            ) from exc

    return port_handler, packet_handler


def _open_usb_ttl_driver(port: str, baudrate: int, half_duplex_echo: bool) -> tuple[Any, Any]:
    """Open a real ``scservo_sdk`` ``PortHandler`` and ``sms_sts`` packet handler."""
    try:
        from scservo_sdk import PortHandler, sms_sts
    except ImportError as exc:
        raise RuntimeError(
            "stservo-python (scservo_sdk) is not installed. "
            "Install it with `uv sync` (Python >=3.12) or "
            "`pip install git+https://github.com/Leung-Kam-Ho/STServo_Python.git`."
        ) from exc

    port_handler = PortHandler(port, half_duplex_echo=half_duplex_echo)
    try:
        opened = port_handler.openPort()
    except Exception as exc:
        raise RuntimeError(f"Failed to open serial port '{port}': {exc}") from exc
    if not opened:
        raise RuntimeError(f"Failed to open serial port '{port}'.")

    try:
        baud_ok = port_handler.setBaudRate(baudrate)
    except Exception as exc:
        _close_port_quietly(port_handler)
        raise RuntimeError(f"Failed to set baudrate {baudrate} on '{port}': {exc}") from exc
    if not baud_ok:
        _close_port_quietly(port_handler)
        raise RuntimeError(f"Failed to set baudrate {baudrate} on '{port}'.")

    packet_handler = sms_sts(port_handler)
    return port_handler, packet_handler


def _default_driver_factory(
    port: str,
    baudrate: int,
    half_duplex_echo: bool,
    transport: TransportMode = DEFAULT_TRANSPORT,
) -> tuple[Any, Any]:
    if transport == "esp32_s3":
        return _open_esp32_driver(port, baudrate)
    if transport == "usb_ttl":
        return _open_usb_ttl_driver(port, baudrate, half_duplex_echo)
    raise ValueError(
        f"Unsupported transport {transport!r}. Choose from: {', '.join(TRANSPORT_MODES)}."
    )


def build_default_channels(
    joint_labels: Sequence[str],
    *,
    default_offsets_deg: Sequence[float] | None = None,
) -> list[ServoChannelConfig]:
    """Build default ST3215 servo channel mappings for a playground object's joints.

    Maps joints 0, 1, 2 to ID 1 (bottom), ID 2 (middle), and ID 3 (head) enabled by default.
    Additional joints beyond 3 are included disabled by default so any object works cleanly.
    """
    channels: list[ServoChannelConfig] = []
    for idx, label in enumerate(joint_labels):
        role = DEFAULT_SERVO_ROLES[idx] if idx < len(DEFAULT_SERVO_ROLES) else f"joint_{idx + 1}"
        offset_deg = (
            float(default_offsets_deg[idx])
            if (default_offsets_deg is not None and idx < len(default_offsets_deg))
            else 0.0
        )
        channels.append(
            ServoChannelConfig(
                joint_index=idx,
                servo_id=idx + 1,
                role=role,
                joint_label=str(label),
                enabled=(idx < len(DEFAULT_SERVO_ROLES)),
                invert=False,
                offset_deg=offset_deg,
                center_step=ST3215_CENTER_STEP,
            )
        )
    return channels


class ST3215Bridge:
    """Thread-safe hardware bridge from MuJoCo playground joints to ST3215-HS servos."""

    def __init__(
        self,
        joint_labels: Sequence[str],
        *,
        default_offsets_deg: Sequence[float] | None = None,
        sync_hz: float = DEFAULT_SYNC_HZ,
        driver_factory: DriverFactory | None = None,
    ) -> None:
        if not math.isfinite(sync_hz) or sync_hz <= 0.0:
            raise ValueError(f"sync_hz must be positive finite; got {sync_hz!r}.")

        self._joint_labels: tuple[str, ...] = tuple(str(lbl) for lbl in joint_labels)
        self._sync_hz = float(sync_hz)
        self._driver_factory: DriverFactory = driver_factory or _default_driver_factory

        env_defaults = get_env_serial_defaults()
        self._state_lock = threading.RLock()
        self._serial_lock = threading.RLock()

        self._channels: list[ServoChannelConfig] = build_default_channels(
            self._joint_labels, default_offsets_deg=default_offsets_deg
        )
        self._runtime: dict[int, ServoChannelRuntime] = {
            ch.joint_index: ServoChannelRuntime() for ch in self._channels
        }

        self._transport: TransportMode = DEFAULT_TRANSPORT
        self._port: str | None = env_defaults["port"]
        self._baudrate: int = int(env_defaults["baudrate"])
        self._half_duplex_echo: bool = bool(env_defaults["half_duplex_echo"])
        self._speed: int = DEFAULT_SERVO_SPEED
        self._acc: int = DEFAULT_SERVO_ACC
        self._sync_source: SyncSource = "target"
        self._live_sync: bool = True
        self._torque_enabled: bool = True

        self._connected: bool = False
        self._port_handler: Any = None
        self._packet_handler: Any = None
        self._last_error: str | None = None
        self._tx_count: int = 0
        self._last_tx_time: float | None = None

        # Non-blocking coalesced target queue: joint_index -> (target_rad, force_send)
        self._dirty_targets: dict[int, tuple[float, bool]] = {}
        self._transmitting: bool = False
        self._wakeup = threading.Event()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    @property
    def connected(self) -> bool:
        with self._state_lock:
            return self._connected

    @property
    def live_sync(self) -> bool:
        with self._state_lock:
            return self._live_sync

    @property
    def sync_source(self) -> SyncSource:
        with self._state_lock:
            return self._sync_source

    @property
    def transport(self) -> TransportMode:
        with self._state_lock:
            return self._transport

    def _invoke_driver_factory(
        self,
        port: str,
        baudrate: int,
        half_duplex_echo: bool,
        transport: TransportMode,
    ) -> tuple[Any, Any]:
        sig = inspect.signature(self._driver_factory)
        params = list(sig.parameters.values())
        accepts_transport = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL
            or p.kind == inspect.Parameter.VAR_KEYWORD
            or p.name == "transport"
            for p in params
        ) or len(params) >= 4
        if accepts_transport:
            return self._driver_factory(port, baudrate, half_duplex_echo, transport)
        return self._driver_factory(port, baudrate, half_duplex_echo)

    def _validate_motion_params(
        self,
        *,
        transport: str | None = None,
        baudrate: int | None = None,
        speed: int | None = None,
        acc: int | None = None,
        sync_source: str | None = None,
    ) -> None:
        if transport is not None and transport not in TRANSPORT_MODES:
            raise ValueError(
                f"Unsupported transport {transport!r}. Choose from: {', '.join(TRANSPORT_MODES)}."
            )
        if baudrate is not None and int(baudrate) not in SUPPORTED_BAUDRATES:
            supported = ", ".join(str(b) for b in SUPPORTED_BAUDRATES)
            raise ValueError(f"Unsupported baudrate {baudrate}. Choose from: {supported}.")
        if speed is not None and not (0 <= int(speed) <= ST3215_MAX_SPEED):
            raise ValueError(f"Servo speed must be in 0..{ST3215_MAX_SPEED}; got {speed!r}.")
        if acc is not None and not (0 <= int(acc) <= 254):
            raise ValueError(f"Servo acceleration must be in 0..254; got {acc!r}.")
        if sync_source is not None and sync_source not in SYNC_SOURCES:
            raise ValueError(
                f"Unsupported sync_source {sync_source!r}. Choose from: {', '.join(SYNC_SOURCES)}."
            )

    def _parse_channel_updates(
        self,
        raw_channels: Sequence[Mapping[str, Any] | ServoChannelConfig],
    ) -> list[ServoChannelConfig]:
        by_joint: dict[int, ServoChannelConfig] = {
            ch.joint_index: ServoChannelConfig(
                joint_index=ch.joint_index,
                servo_id=ch.servo_id,
                role=ch.role,
                joint_label=ch.joint_label,
                enabled=ch.enabled,
                invert=ch.invert,
                offset_deg=ch.offset_deg,
                center_step=ch.center_step,
            )
            for ch in self._channels
        }

        for item in raw_channels:
            if isinstance(item, ServoChannelConfig):
                j_idx = int(item.joint_index)
                sid = int(item.servo_id)
                enabled = bool(item.enabled)
                invert = bool(item.invert)
                offset_deg = float(item.offset_deg)
                center_step = int(item.center_step)
                role = str(item.role)
            else:
                if "joint_index" not in item:
                    raise ValueError("Each servo channel must include 'joint_index'.")
                j_idx = int(item["joint_index"])
                if j_idx not in by_joint:
                    raise ValueError(
                        f"Joint index {j_idx} out of range (0..{len(self._joint_labels) - 1})."
                    )
                existing = by_joint[j_idx]
                sid = int(item.get("servo_id", existing.servo_id))
                enabled = bool(item.get("enabled", existing.enabled))
                invert = bool(item.get("invert", existing.invert))
                offset_deg = float(item.get("offset_deg", existing.offset_deg))
                center_step = int(item.get("center_step", existing.center_step))
                role = str(item.get("role", existing.role))

            if j_idx not in by_joint:
                raise ValueError(
                    f"Joint index {j_idx} out of range (0..{len(self._joint_labels) - 1})."
                )
            if not (MIN_SERVO_ID <= sid <= MAX_SERVO_ID):
                raise ValueError(
                    f"Servo ID for joint {j_idx} must be in {MIN_SERVO_ID}..{MAX_SERVO_ID}; got {sid}."
                )
            if not math.isfinite(offset_deg) or not (-180.0 <= offset_deg <= 180.0):
                raise ValueError(
                    f"Servo offset_deg for joint {j_idx} must be in [-180, 180]; got {offset_deg!r}."
                )
            if not (ST3215_MIN_STEP <= center_step <= ST3215_MAX_STEP):
                raise ValueError(
                    f"center_step for joint {j_idx} must be in 0..4095; got {center_step}."
                )

            by_joint[j_idx] = ServoChannelConfig(
                joint_index=j_idx,
                servo_id=sid,
                role=role,
                joint_label=self._joint_labels[j_idx],
                enabled=enabled,
                invert=invert,
                offset_deg=offset_deg,
                center_step=center_step,
            )

        ordered = [by_joint[idx] for idx in range(len(self._joint_labels))]
        seen_ids: set[int] = set()
        for ch in ordered:
            if not ch.enabled:
                continue
            if ch.servo_id in seen_ids:
                raise ValueError(f"Duplicate servo ID {ch.servo_id} assigned to multiple enabled joints.")
            seen_ids.add(ch.servo_id)
        return ordered

    def _ping_and_read_locked(
        self,
        packet_handler: Any,
        channels: Sequence[ServoChannelConfig],
    ) -> dict[int, ServoChannelRuntime]:
        """Ping each enabled servo ID and read its present position. Caller holds _serial_lock."""
        results: dict[int, ServoChannelRuntime] = {}
        for ch in channels:
            rt = ServoChannelRuntime()
            if not ch.enabled:
                results[ch.joint_index] = rt
                continue
            try:
                model_num, comm_result, rx_err = packet_handler.ping(ch.servo_id)
                if comm_result == _COMM_SUCCESS:
                    rt.online = True
                    rt.model_number = int(model_num)
                    if rx_err:
                        rt.error = str(packet_handler.getRxPacketError(rx_err) or f"err={rx_err}")
                    pos_val, pos_comm, _ = packet_handler.ReadPos(ch.servo_id)
                    if pos_comm == _COMM_SUCCESS:
                        rt.present_steps = int(pos_val)
                        rt.present_deg = round(
                            st3215_steps_to_deg(int(pos_val), center_step=ch.center_step), 1
                        )
                else:
                    rt.online = False
                    rt.error = str(packet_handler.getTxRxResult(comm_result) or f"comm={comm_result}")
            except _SERIAL_ERRORS as exc:
                rt.online = False
                rt.error = str(exc)
            results[ch.joint_index] = rt
        return results

    def connect(
        self,
        port: str,
        *,
        transport: TransportMode | None = None,
        baudrate: int = DEFAULT_BAUDRATE,
        half_duplex_echo: bool | None = None,
        speed: int | None = None,
        acc: int | None = None,
        sync_source: SyncSource | None = None,
        channels: Sequence[Mapping[str, Any] | ServoChannelConfig] | None = None,
        live_sync: bool = True,
        require_any_online: bool = True,
    ) -> dict[str, Any]:
        """Open the ESP32-S3 or USB-TTL serial port, ping selected servos, and start live sync."""
        clean_port = str(port or "").strip()
        if not clean_port:
            raise ValueError("Serial port path is required (e.g. /dev/cu.usbmodem5101).")

        with self._state_lock:
            eff_transport: TransportMode = (
                self._transport if transport is None else transport
            )
            eff_baud = int(baudrate)
            eff_echo = self._half_duplex_echo if half_duplex_echo is None else bool(half_duplex_echo)
            eff_speed = self._speed if speed is None else int(speed)
            eff_acc = self._acc if acc is None else int(acc)
            eff_sync_source: SyncSource = (
                self._sync_source if sync_source is None else sync_source
            )
            self._validate_motion_params(
                transport=eff_transport,
                baudrate=eff_baud,
                speed=eff_speed,
                acc=eff_acc,
                sync_source=eff_sync_source,
            )
            eff_channels = (
                self._parse_channel_updates(channels) if channels is not None else list(self._channels)
            )
            enabled_channels = [ch for ch in eff_channels if ch.enabled]
            if not enabled_channels:
                raise ValueError("Select at least one servo (e.g. ID 1, 2, or 3) before connecting.")

        # Close any prior connection cleanly before opening the new port.
        self.disconnect()

        with self._serial_lock:
            port_handler, packet_handler = self._invoke_driver_factory(
                clean_port, eff_baud, eff_echo, eff_transport
            )
            try:
                ping_runtime = self._ping_and_read_locked(packet_handler, eff_channels)
            except Exception:
                _close_port_quietly(port_handler)
                raise

            online_count = sum(1 for rt in ping_runtime.values() if rt.online)
            if require_any_online and online_count == 0:
                _close_port_quietly(port_handler)
                tried = ", ".join(f"ID {ch.servo_id} ({ch.role})" for ch in enabled_channels)
                if eff_transport == "esp32_s3":
                    raise RuntimeError(
                        f"Connected to ESP32-S3 on '{clean_port}', but no selected servos responded "
                        f"({tried}). Check 12V servo power, GPIO 17 signal wire, common GND, "
                        f"and servo bus baudrate ({eff_baud})."
                    )
                raise RuntimeError(
                    f"Opened '{clean_port}' at {eff_baud} baud, but no selected servos responded "
                    f"({tried}). Check 12V servo power, TX/RX wiring, baudrate, and the "
                    f"Half-duplex echo option."
                )

        with self._state_lock:
            self._transport = eff_transport
            self._port = clean_port
            self._baudrate = eff_baud
            self._half_duplex_echo = eff_echo
            self._speed = eff_speed
            self._acc = eff_acc
            self._sync_source = eff_sync_source
            self._channels = eff_channels
            self._runtime = ping_runtime
            self._port_handler = port_handler
            self._packet_handler = packet_handler
            self._connected = True
            self._live_sync = bool(live_sync)
            self._torque_enabled = True
            self._last_error = None
            self._dirty_targets.clear()
            self._stop_event.clear()
            self._wakeup.clear()
            self._worker = threading.Thread(
                target=self._sync_worker_loop,
                name="itwalks-st3215-sync",
                daemon=True,
            )
            self._worker.start()

            return self.get_status()

    def disconnect(self, *, disable_torque: bool = False) -> dict[str, Any]:
        """Stop the background sync worker and close the serial port cleanly."""
        with self._state_lock:
            worker = self._worker
            self._worker = None
            self._connected = False
            self._dirty_targets.clear()
            self._stop_event.set()
            self._wakeup.set()

        if worker is not None and worker.is_alive():
            worker.join(timeout=1.5)

        with self._serial_lock:
            port_handler = self._port_handler
            packet_handler = self._packet_handler
            if disable_torque and packet_handler is not None:
                with self._state_lock:
                    online_ids = [
                        ch.servo_id
                        for ch in self._channels
                        if ch.enabled and self._runtime.get(ch.joint_index, ServoChannelRuntime()).online
                    ]
                for sid in online_ids:
                    try:
                        packet_handler.write1ByteTxRx(sid, _SMS_STS_TORQUE_ENABLE, 0)
                    except _SERIAL_ERRORS as exc:
                        logger.debug("Ignoring torque-disable error on ID %s: %s", sid, exc)
            self._port_handler = None
            self._packet_handler = None
            _close_port_quietly(port_handler)

        with self._state_lock:
            for j_idx in list(self._runtime.keys()):
                self._runtime[j_idx] = ServoChannelRuntime()
            self._last_error = None
            return self.get_status()

    def configure(
        self,
        *,
        speed: int | None = None,
        acc: int | None = None,
        sync_source: SyncSource | None = None,
        live_sync: bool | None = None,
        half_duplex_echo: bool | None = None,
        channels: Sequence[Mapping[str, Any] | ServoChannelConfig] | None = None,
    ) -> dict[str, Any]:
        """Update servo mapping, invert/offset, speed/acc, sync source, or live sync settings."""
        self._validate_motion_params(speed=speed, acc=acc, sync_source=sync_source)
        need_ping = False
        with self._state_lock:
            if speed is not None:
                self._speed = int(speed)
            if acc is not None:
                self._acc = int(acc)
            if sync_source is not None:
                self._sync_source = sync_source
                for rt in self._runtime.values():
                    rt.last_sent_steps = None
            if live_sync is not None:
                self._live_sync = bool(live_sync)
            if half_duplex_echo is not None:
                self._half_duplex_echo = bool(half_duplex_echo)
                if self._port_handler is not None:
                    self._port_handler.half_duplex_echo = self._half_duplex_echo
            if channels is not None:
                old_by_idx = {ch.joint_index: ch for ch in self._channels}
                new_channels = self._parse_channel_updates(channels)
                for ch in new_channels:
                    prev = old_by_idx[ch.joint_index]
                    if prev.servo_id != ch.servo_id or prev.enabled != ch.enabled:
                        need_ping = True
                self._channels = new_channels
                for ch in self._channels:
                    rt = self._runtime.setdefault(ch.joint_index, ServoChannelRuntime())
                    if not ch.enabled:
                        rt.online = False
                        rt.error = None
                    # Clear cached sent steps so offset/invert changes take effect on next move.
                    rt.last_sent_steps = None
            is_connected = self._connected

        if is_connected and need_ping:
            return self.ping_servos()
        return self.get_status()

    def ping_servos(self) -> dict[str, Any]:
        """Re-ping all enabled servos on the currently open serial port."""
        with self._state_lock:
            if not self._connected or self._packet_handler is None:
                raise RuntimeError("Not connected to a USB-TTL servo converter.")
            channels = list(self._channels)

        with self._serial_lock:
            if self._packet_handler is None:
                raise RuntimeError("Not connected to a USB-TTL servo converter.")
            results = self._ping_and_read_locked(self._packet_handler, channels)

        with self._state_lock:
            for j_idx, new_rt in results.items():
                prev = self._runtime.get(j_idx)
                if prev is not None and new_rt.online:
                    new_rt.last_sent_steps = prev.last_sent_steps
                    new_rt.last_target_rad = prev.last_target_rad
                self._runtime[j_idx] = new_rt
            return self.get_status()

    def read_positions(self) -> dict[str, Any]:
        """Read present step positions from all enabled & online servos."""
        with self._state_lock:
            if not self._connected or self._packet_handler is None:
                raise RuntimeError("Not connected to a USB-TTL servo converter.")
            active = [
                ch
                for ch in self._channels
                if ch.enabled and self._runtime.get(ch.joint_index, ServoChannelRuntime()).online
            ]

        readings: dict[int, tuple[int | None, float | None, str | None]] = {}
        with self._serial_lock:
            pkt = self._packet_handler
            if pkt is None:
                raise RuntimeError("Not connected to a USB-TTL servo converter.")
            batch_fn = getattr(pkt, "read_positions_batch", None)
            batch_results = (
                batch_fn([ch.servo_id for ch in active])
                if (callable(batch_fn) and len(active) > 1)
                else None
            )
            for ch in active:
                try:
                    if batch_results is not None and ch.servo_id in batch_results:
                        pos_val, comm_result, rx_err = batch_results[ch.servo_id]
                    else:
                        pos_val, comm_result, rx_err = pkt.ReadPos(ch.servo_id)
                    if comm_result == _COMM_SUCCESS:
                        deg = round(st3215_steps_to_deg(int(pos_val), center_step=ch.center_step), 1)
                        err_msg = str(pkt.getRxPacketError(rx_err)) if rx_err else None
                        readings[ch.joint_index] = (int(pos_val), deg, err_msg or None)
                    else:
                        readings[ch.joint_index] = (
                            None,
                            None,
                            str(pkt.getTxRxResult(comm_result) or f"comm={comm_result}"),
                        )
                except _SERIAL_ERRORS as exc:
                    readings[ch.joint_index] = (None, None, str(exc))

        with self._state_lock:
            for j_idx, (steps, deg, err) in readings.items():
                rt = self._runtime.setdefault(j_idx, ServoChannelRuntime())
                if steps is not None:
                    rt.present_steps = steps
                    rt.present_deg = deg
                rt.error = err
            return self.get_status()

    def calibrate_offsets_from_present(self, sim_angles_rad: Sequence[float]) -> dict[str, Any]:
        """Read present positions of online servos and set ``offset_deg`` to match ``sim_angles_rad``.

        Hold the physical robot in the same pose as MuJoCo (e.g. with Torque OFF), then call this
        method so the physical pose becomes aligned with the current MuJoCo joint angles.
        """
        self.read_positions()
        with self._state_lock:
            for idx, ch in enumerate(self._channels):
                if idx >= len(sim_angles_rad):
                    break
                rt = self._runtime.get(ch.joint_index)
                if not ch.enabled or rt is None or not rt.online or rt.present_steps is None:
                    continue
                servo_deg = st3215_steps_to_deg(rt.present_steps, center_step=ch.center_step)
                sign = -1.0 if ch.invert else 1.0
                sim_deg = math.degrees(float(sim_angles_rad[idx]))
                ch.offset_deg = round(_wrap_deg_180((servo_deg / sign) - sim_deg), 2)
                rt.last_sent_steps = rt.present_steps
                rt.last_target_rad = float(sim_angles_rad[idx])
            return self.get_status()

    def set_torque(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable holding torque on all enabled & online servos.

        Disabling torque also pauses ``live_sync`` so subsequent slider/policy events
        do not unexpectedly re-energize the servos.
        """
        enable_val = 1 if enabled else 0
        with self._state_lock:
            if not self._connected or self._packet_handler is None:
                raise RuntimeError("Not connected to a USB-TTL servo converter.")
            if not enabled:
                self._live_sync = False
                self._dirty_targets.clear()
            active = [
                ch
                for ch in self._channels
                if ch.enabled and self._runtime.get(ch.joint_index, ServoChannelRuntime()).online
            ]

        errors: list[str] = []
        with self._serial_lock:
            pkt = self._packet_handler
            if pkt is None:
                raise RuntimeError("Not connected to a USB-TTL servo converter.")
            for ch in active:
                try:
                    comm_result, rx_err = pkt.write1ByteTxRx(
                        ch.servo_id, _SMS_STS_TORQUE_ENABLE, enable_val
                    )
                    if comm_result != _COMM_SUCCESS:
                        errors.append(
                            f"ID {ch.servo_id}: {pkt.getTxRxResult(comm_result)}"
                        )
                    elif rx_err:
                        errors.append(f"ID {ch.servo_id}: {pkt.getRxPacketError(rx_err)}")
                except _SERIAL_ERRORS as exc:
                    errors.append(f"ID {ch.servo_id}: {exc}")

        with self._state_lock:
            self._torque_enabled = bool(enabled)
            self._last_error = "; ".join(errors) if errors else None
            return self.get_status()

    def enqueue_joint(self, joint_index: int, target_rad: float, *, force: bool = False) -> None:
        """Queue a non-blocking hardware position update for a single joint."""
        with self._state_lock:
            if not self._connected or (not self._live_sync and not force):
                return
            if joint_index < 0 or joint_index >= len(self._channels):
                return
            ch = self._channels[joint_index]
            rt = self._runtime.get(joint_index)
            if not ch.enabled or rt is None or not rt.online:
                return
            prev = self._dirty_targets.get(joint_index)
            prev_force = prev[1] if prev is not None else False
            self._dirty_targets[joint_index] = (float(target_rad), bool(force or prev_force))
            self._wakeup.set()

    def enqueue_all(self, targets: Sequence[float], *, force: bool = False) -> None:
        """Queue non-blocking hardware position updates for all mapped joints."""
        with self._state_lock:
            if not self._connected or (not self._live_sync and not force):
                return
            queued = False
            for idx, val in enumerate(targets):
                if idx >= len(self._channels):
                    break
                ch = self._channels[idx]
                rt = self._runtime.get(idx)
                if not ch.enabled or rt is None or not rt.online:
                    continue
                prev = self._dirty_targets.get(idx)
                prev_force = prev[1] if prev is not None else False
                self._dirty_targets[idx] = (float(val), bool(force or prev_force))
                queued = True
            if queued:
                self._wakeup.set()

    def sync_now(self, targets: Sequence[float]) -> dict[str, Any]:
        """Immediately synchronize all enabled & online servos to ``targets``."""
        with self._state_lock:
            if not self._connected or self._packet_handler is None:
                raise RuntimeError("Not connected to a USB-TTL servo converter.")
            batch: list[tuple[ServoChannelConfig, float, int]] = []
            for idx, val in enumerate(targets):
                if idx >= len(self._channels):
                    break
                ch = self._channels[idx]
                rt = self._runtime.get(idx)
                if not ch.enabled or rt is None or not rt.online:
                    continue
                steps = rad_to_st3215_steps(
                    float(val),
                    center_step=ch.center_step,
                    invert=ch.invert,
                    offset_deg=ch.offset_deg,
                )
                batch.append((ch, float(val), steps))
            speed = self._speed
            acc = self._acc

        if batch:
            self._transmit_batch(batch, speed=speed, acc=acc)
        return self.get_status()

    def flush_pending(self, timeout: float = 0.5) -> None:
        """Wait briefly for queued background commands to transmit (useful in tests/shutdown)."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < deadline:
            with self._state_lock:
                if (not self._dirty_targets and not self._transmitting) or not self._connected:
                    return
            time.sleep(0.005)

    def _transmit_batch(
        self,
        batch: Sequence[tuple[ServoChannelConfig, float, int]],
        *,
        speed: int,
        acc: int,
    ) -> None:
        err_msg: str | None = None
        sent_ok = False
        with self._serial_lock:
            pkt = self._packet_handler
            if pkt is None:
                return
            try:
                pkt.groupSyncWrite.clearParam()
                added = 0
                for ch, _rad, steps in batch:
                    if pkt.SyncWritePosEx(ch.servo_id, steps, speed, acc):
                        added += 1
                if added > 0:
                    comm_result = pkt.groupSyncWrite.txPacket()
                    pkt.groupSyncWrite.clearParam()
                    if comm_result == _COMM_SUCCESS:
                        sent_ok = True
                    else:
                        err_msg = str(pkt.getTxRxResult(comm_result) or f"comm={comm_result}")
            except _SERIAL_ERRORS as exc:
                try:
                    pkt.groupSyncWrite.clearParam()
                except _SERIAL_ERRORS as clear_exc:
                    logger.debug("Ignoring groupSyncWrite clearParam error: %s", clear_exc)
                err_msg = str(exc)

        with self._state_lock:
            if sent_ok:
                now = time.time()
                self._tx_count += 1
                self._last_tx_time = now
                self._torque_enabled = True
                self._last_error = None
                for ch, rad, steps in batch:
                    rt = self._runtime.setdefault(ch.joint_index, ServoChannelRuntime())
                    rt.last_target_rad = rad
                    rt.last_sent_steps = steps
                    rt.error = None
            elif err_msg is not None:
                self._last_error = err_msg

    def _sync_worker_loop(self) -> None:
        min_period = 1.0 / self._sync_hz
        last_send_mono = 0.0

        while not self._stop_event.is_set():
            self._wakeup.wait(timeout=0.1)
            if self._stop_event.is_set():
                break
            self._wakeup.clear()

            now_mono = time.monotonic()
            remaining = min_period - (now_mono - last_send_mono)
            if remaining > 0.001:
                self._stop_event.wait(timeout=remaining)
                if self._stop_event.is_set():
                    break

            batch: list[tuple[ServoChannelConfig, float, int]] = []
            with self._state_lock:
                if not self._connected or not self._dirty_targets:
                    continue
                pending = dict(self._dirty_targets)
                self._dirty_targets.clear()
                speed = self._speed
                acc = self._acc
                for j_idx, (rad, force) in pending.items():
                    if j_idx < 0 or j_idx >= len(self._channels):
                        continue
                    ch = self._channels[j_idx]
                    rt = self._runtime.get(j_idx)
                    if not ch.enabled or rt is None or not rt.online:
                        continue
                    steps = rad_to_st3215_steps(
                        rad,
                        center_step=ch.center_step,
                        invert=ch.invert,
                        offset_deg=ch.offset_deg,
                    )
                    if not force and rt.last_sent_steps == steps:
                        continue
                    batch.append((ch, rad, steps))
                if batch:
                    self._transmitting = True

            if batch:
                try:
                    self._transmit_batch(batch, speed=speed, acc=acc)
                    last_send_mono = time.monotonic()
                finally:
                    with self._state_lock:
                        self._transmitting = False

    def get_status(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of ST3215 connection and channel telemetry."""
        with self._state_lock:
            channels_payload: list[dict[str, Any]] = []
            online_count = 0
            enabled_count = 0
            for ch in self._channels:
                rt = self._runtime.get(ch.joint_index, ServoChannelRuntime())
                if ch.enabled:
                    enabled_count += 1
                    if rt.online:
                        online_count += 1
                entry = ch.to_dict()
                entry.update(rt.to_dict())
                channels_payload.append(entry)

            return {
                "sdk_available": is_pyserial_available(),
                "usb_ttl_available": is_stservo_sdk_available(),
                "transport": self._transport,
                "supported_transports": list(TRANSPORT_MODES),
                "connected": self._connected,
                "port": self._port,
                "baudrate": self._baudrate,
                "supported_baudrates": list(SUPPORTED_BAUDRATES),
                "half_duplex_echo": self._half_duplex_echo,
                "speed": self._speed,
                "acc": self._acc,
                "sync_source": self._sync_source,
                "live_sync": self._live_sync,
                "torque_enabled": self._torque_enabled,
                "enabled_count": enabled_count,
                "online_count": online_count,
                "tx_count": self._tx_count,
                "last_tx_time": self._last_tx_time,
                "last_error": self._last_error,
                "channels": channels_payload,
            }

    def close(self) -> None:
        self.disconnect(disable_torque=False)
