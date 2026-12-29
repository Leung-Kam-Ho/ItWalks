"""Physical servo presets, per-joint torque/speed feasibility checks, and envelope plotting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from itwalks.scene_builder import ObjectSlice

FeasibilityStatus = Literal["OK", "THERMAL WARN", "OVERLOAD"]
JointTypeName = Literal["hinge", "slide"]

DEFAULT_CONTINUOUS_RATIO = 0.30
SATURATION_THRESHOLD = 0.99
_FEASIBILITY_EPS = 1e-9

_INTERNAL_JOINT_TYPES = frozenset(
    {
        int(mujoco.mjtJoint.mjJNT_HINGE),
        int(mujoco.mjtJoint.mjJNT_SLIDE),
    }
)


@dataclass(frozen=True)
class ServoSpec:
    """Physical servo torque, speed, and continuous thermal duty specification."""

    name: str
    label: str
    stall_torque: float | None = None
    no_load_rpm: float | None = None
    continuous_ratio: float = DEFAULT_CONTINUOUS_RATIO
    no_load_rad_s: float | None = None
    continuous_torque: float | None = None

    def __post_init__(self) -> None:
        if self.stall_torque is not None and (
            not math.isfinite(self.stall_torque) or self.stall_torque <= 0.0
        ):
            raise ValueError(f"stall_torque must be a positive finite number, got {self.stall_torque}")
        if self.no_load_rpm is not None and (
            not math.isfinite(self.no_load_rpm) or self.no_load_rpm <= 0.0
        ):
            raise ValueError(f"no_load_rpm must be a positive finite number, got {self.no_load_rpm}")
        if not math.isfinite(self.continuous_ratio) or not (0.0 < self.continuous_ratio <= 1.0):
            raise ValueError(
                f"continuous_ratio must be in (0, 1], got {self.continuous_ratio}"
            )
        if self.no_load_rad_s is None and self.no_load_rpm is not None:
            object.__setattr__(self, "no_load_rad_s", float(self.no_load_rpm) * (2.0 * math.pi / 60.0))
        if self.continuous_torque is None and self.stall_torque is not None:
            object.__setattr__(
                self, "continuous_torque", float(self.stall_torque) * float(self.continuous_ratio)
            )


SERVO_PRESETS: dict[str, ServoSpec] = {
    "st3215-7v4": ServoSpec(
        name="st3215-7v4",
        label="Feetech ST3215 (7.4V)",
        stall_torque=1.95,
        no_load_rpm=45.0,
        continuous_ratio=DEFAULT_CONTINUOUS_RATIO,
    ),
    "st3215-12v": ServoSpec(
        name="st3215-12v",
        label="Feetech ST3215 (12V)",
        stall_torque=2.94,
        no_load_rpm=60.0,
        continuous_ratio=DEFAULT_CONTINUOUS_RATIO,
    ),
    "st3215-hs": ServoSpec(
        name="st3215-hs",
        label="Feetech ST3215-HS (12V)",
        stall_torque=1.96,
        no_load_rpm=106.0,
        continuous_ratio=DEFAULT_CONTINUOUS_RATIO,
    ),
    "xl430": ServoSpec(
        name="xl430",
        label="Dynamixel XL430-W250 (12V)",
        stall_torque=1.50,
        no_load_rpm=61.0,
        continuous_ratio=DEFAULT_CONTINUOUS_RATIO,
    ),
    "mg996r": ServoSpec(
        name="mg996r",
        label="TowerPro MG996R (6V)",
        stall_torque=1.08,
        no_load_rpm=71.0,
        continuous_ratio=DEFAULT_CONTINUOUS_RATIO,
    ),
    "xm430": ServoSpec(
        name="xm430",
        label="Dynamixel XM430-W350 (12V)",
        stall_torque=4.10,
        no_load_rpm=46.0,
        continuous_ratio=DEFAULT_CONTINUOUS_RATIO,
    ),
}


def resolve_servo_spec(
    *,
    servo: str | ServoSpec | None = None,
    stall_torque: float | None = None,
    no_load_rpm: float | None = None,
    continuous_ratio: float = DEFAULT_CONTINUOUS_RATIO,
) -> ServoSpec | None:
    """Resolve a built-in servo preset and/or custom torque/speed overrides.

    Returns ``None`` when neither ``servo``, ``stall_torque``, nor ``no_load_rpm`` is supplied.
    """
    if not math.isfinite(continuous_ratio) or not (0.0 < continuous_ratio <= 1.0):
        raise ValueError(f"continuous_ratio must be in (0, 1], got {continuous_ratio}")

    if isinstance(servo, ServoSpec):
        base: ServoSpec | None = servo
    elif servo is not None:
        key = servo.strip().lower()
        base = SERVO_PRESETS.get(key)
        if base is None:
            available = ", ".join(sorted(SERVO_PRESETS.keys()))
            raise ValueError(f"Unknown servo preset '{servo}'. Available presets: {available}")
    else:
        base = None

    if base is None and stall_torque is None and no_load_rpm is None:
        return None

    eff_stall = base.stall_torque if stall_torque is None and base is not None else stall_torque
    eff_rpm = base.no_load_rpm if no_load_rpm is None and base is not None else no_load_rpm
    eff_ratio = float(continuous_ratio)

    if base is not None:
        overridden = (
            (stall_torque is not None and stall_torque != base.stall_torque)
            or (no_load_rpm is not None and no_load_rpm != base.no_load_rpm)
            or (abs(eff_ratio - base.continuous_ratio) > 1e-12)
        )
        name = base.name
        label = f"{base.label} (custom)" if overridden else base.label
    else:
        name = "custom"
        label = "Custom Servo"

    return ServoSpec(
        name=name,
        label=label,
        stall_torque=eff_stall,
        no_load_rpm=eff_rpm,
        continuous_ratio=eff_ratio,
    )


@dataclass(frozen=True)
class JointActuatorBinding:
    """Compiled MuJoCo mapping between a joint actuator and its target internal DOF."""

    actuator_id: int
    joint_id: int
    qpos_adr: int
    dof_adr: int
    joint: str
    actuator: str
    joint_type: JointTypeName
    gear: float
    forcelimited: bool
    forcerange_low: float
    forcerange_high: float
    forcerange_torque_limit: float | None


@dataclass
class JointFeasibility:
    """Real-servo torque, speed, linear envelope, and thermal feasibility status for one joint."""

    status: FeasibilityStatus
    stall_utilization: float | None
    speed_utilization: float | None
    thermal_utilization: float | None
    max_envelope_utilization: float
    envelope_violation_pct: float
    stall_ok: bool
    speed_ok: bool
    envelope_ok: bool
    thermal_ok: bool


@dataclass
class JointTelemetry:
    """Per-joint generalized torque, velocity, power, saturation, and feasibility summary."""

    joint: str
    actuator: str
    joint_type: JointTypeName
    gear: float
    forcerange_torque_limit: float | None
    peak_torque: float
    p95_torque: float
    rms_torque: float
    saturation_pct: float
    peak_vel: float
    p95_vel: float
    peak_power: float
    mean_power: float
    feasibility: JointFeasibility | None = None


@dataclass(frozen=True)
class TorqueHudEntry:
    """Real-time per-joint torque sample for video HUD rendering."""

    joint: str
    torque: float
    limit: float | None
    saturated: bool = False
    joint_type: JointTypeName = "hinge"


def resolve_joint_actuators(
    model: mujoco.MjModel,
    obj_slice: ObjectSlice,
) -> list[JointActuatorBinding]:
    """Return ordered actuator->joint bindings for all actuated internal hinge/slide joints."""
    prefix = obj_slice.prefix
    bindings: list[JointActuatorBinding] = []

    for aid_raw in obj_slice.actuator_ids:
        aid = int(aid_raw)
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[aid, 0])
        if jid < 0:
            continue
        jtype_int = int(model.jnt_type[jid])
        if jtype_int not in _INTERNAL_JOINT_TYPES:
            continue

        aname = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or f"actuator_{aid}"
        ).removeprefix(prefix)
        jname = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        ).removeprefix(prefix)

        joint_type: JointTypeName = (
            "hinge" if jtype_int == int(mujoco.mjtJoint.mjJNT_HINGE) else "slide"
        )
        gear = float(model.actuator_gear[aid, 0])
        forcelimited = bool(model.actuator_forcelimited[aid])
        f_lo = float(model.actuator_forcerange[aid, 0]) if forcelimited else 0.0
        f_hi = float(model.actuator_forcerange[aid, 1]) if forcelimited else 0.0
        max_abs_f = max(abs(f_lo), abs(f_hi))
        torque_limit = (
            abs(gear) * max_abs_f if (forcelimited and max_abs_f > 0.0 and abs(gear) > 0.0) else None
        )

        bindings.append(
            JointActuatorBinding(
                actuator_id=aid,
                joint_id=jid,
                qpos_adr=int(model.jnt_qposadr[jid]),
                dof_adr=int(model.jnt_dofadr[jid]),
                joint=jname,
                actuator=aname,
                joint_type=joint_type,
                gear=gear,
                forcelimited=forcelimited,
                forcerange_low=f_lo,
                forcerange_high=f_hi,
                forcerange_torque_limit=torque_limit,
            )
        )

    return bindings


def is_actuator_saturated(
    actuator_force: float,
    binding: JointActuatorBinding,
    threshold: float = SATURATION_THRESHOLD,
) -> bool:
    """Return True if raw actuator_force is within ``threshold`` (default 99%) of forcerange."""
    if not binding.forcelimited or not math.isfinite(actuator_force):
        return False
    if binding.forcerange_high > 0.0 and actuator_force >= threshold * binding.forcerange_high:
        return True
    return bool(binding.forcerange_low < 0.0 and actuator_force <= threshold * binding.forcerange_low)


def sample_torque_hud(
    data: mujoco.MjData,
    bindings: list[JointActuatorBinding],
    servo: ServoSpec | None = None,
) -> list[TorqueHudEntry]:
    """Read current generalized joint torques and saturation flags for the live render HUD."""
    entries: list[TorqueHudEntry] = []
    servo_limit = servo.stall_torque if (servo is not None and servo.stall_torque is not None) else None
    for b in bindings:
        raw_torque = float(data.qfrc_actuator[b.dof_adr])
        torque = raw_torque if math.isfinite(raw_torque) else 0.0
        raw_force = float(data.actuator_force[b.actuator_id])
        saturated = is_actuator_saturated(raw_force, b)
        limit = servo_limit if servo_limit is not None else b.forcerange_torque_limit
        entries.append(
            TorqueHudEntry(
                joint=b.joint,
                torque=torque,
                limit=limit,
                saturated=saturated,
                joint_type=b.joint_type,
            )
        )
    return entries


def evaluate_joint_feasibility(
    abs_torques: np.ndarray,
    abs_vels: np.ndarray,
    *,
    peak_torque: float,
    rms_torque: float,
    peak_vel: float,
    servo: ServoSpec,
) -> JointFeasibility:
    """Evaluate per-joint stall torque, no-load speed, linear DC/BLDC envelope, and thermal duty."""
    tau_stall = servo.stall_torque
    omega_noload = servo.no_load_rad_s
    tau_cont = servo.continuous_torque

    stall_util = (peak_torque / tau_stall) if tau_stall is not None else None
    speed_util = (peak_vel / omega_noload) if omega_noload is not None else None
    thermal_util = (rms_torque / tau_cont) if tau_cont is not None else None

    if abs_torques.size > 0:
        env = np.zeros_like(abs_torques, dtype=np.float64)
        if tau_stall is not None:
            env = env + (abs_torques / tau_stall)
        if omega_noload is not None:
            env = env + (abs_vels / omega_noload)
        max_env = float(np.max(env))
        env_viol_pct = float(100.0 * np.mean(env > (1.0 + _FEASIBILITY_EPS)))
    else:
        max_env = 0.0
        env_viol_pct = 0.0

    stall_ok = True if tau_stall is None else (peak_torque <= tau_stall + _FEASIBILITY_EPS)
    speed_ok = True if omega_noload is None else (peak_vel <= omega_noload + _FEASIBILITY_EPS)
    envelope_ok = max_env <= 1.0 + _FEASIBILITY_EPS
    thermal_ok = True if tau_cont is None else (rms_torque <= tau_cont + _FEASIBILITY_EPS)

    if not (stall_ok and speed_ok and envelope_ok):
        status: FeasibilityStatus = "OVERLOAD"
    elif not thermal_ok:
        status = "THERMAL WARN"
    else:
        status = "OK"

    return JointFeasibility(
        status=status,
        stall_utilization=stall_util,
        speed_utilization=speed_util,
        thermal_utilization=thermal_util,
        max_envelope_utilization=max_env,
        envelope_violation_pct=env_viol_pct,
        stall_ok=stall_ok,
        speed_ok=speed_ok,
        envelope_ok=envelope_ok,
        thermal_ok=thermal_ok,
    )


def _load_plot_font(
    size: int,
    *,
    bold: bool = False,
    italic: bool = False,
    serif: bool = True,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if serif:
        if bold and italic:
            candidates = [
                "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf",
                "/System/Library/Fonts/Supplemental/Georgia Bold Italic.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf",
            ]
        elif bold:
            candidates = [
                "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
                "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            ]
        elif italic:
            candidates = [
                "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
                "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
                "/System/Library/Fonts/truetype/liberation/LiberationSerif-Italic.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
            ]
        else:
            candidates = [
                "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
                "/System/Library/Fonts/Supplemental/Georgia.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            ]
    else:
        candidates = (
            [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]
            if bold
            else [
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
        )
    # Universal sans fallbacks in case serif fonts are absent on minimal Linux containers.
    candidates.extend(
        [
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    fill: tuple[int, int, int, int],
    width: int = 2,
    dash: int = 10,
    gap: int = 6,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist <= 1e-6:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def _draw_dashdot_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    fill: tuple[int, int, int, int],
    width: int = 2,
    dash: int = 12,
    dot: int = 3,
    gap: int = 5,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist <= 1e-6:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap
        if pos >= dist:
            break
        end_dot = min(pos + dot, dist)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end_dot, y0 + uy * end_dot)],
            fill=fill,
            width=width,
        )
        pos += dot + gap


def _nice_upper_bound(value: float) -> float:
    """Round a positive axis upper bound to a clean engineering tick ceiling."""
    if not math.isfinite(value) or value <= 1e-6:
        return 1.0
    exp = math.floor(math.log10(value))
    base = 10.0**exp
    scaled = value / base
    for step in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if scaled <= step:
            return step * base
    return 10.0 * base


def _nice_ticks(upper: float, *, target_intervals: int = 4) -> tuple[float, list[float]]:
    """Choose a clean human-readable tick step and upper bound with 4-6 intervals."""
    if not math.isfinite(upper) or upper <= 1e-6:
        return 1.0, [0.0, 0.25, 0.5, 0.75, 1.0]
    raw_step = upper / max(2, target_intervals)
    exp = math.floor(math.log10(raw_step))
    base = 10.0**exp
    step = base
    for mult in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0):
        cand = mult * base
        if cand >= raw_step - 1e-12:
            step = cand
            break
    n_steps = max(2, math.ceil((upper - 1e-9) / step))
    if n_steps > 6:
        step *= 2.0
        n_steps = max(2, math.ceil((upper - 1e-9) / step))
    ceil_val = round(n_steps * step, 9)
    ticks = [round(i * step, 9) for i in range(n_steps + 1)]
    return ceil_val, ticks


def _format_tick(val: float, step: float, *, signed: bool = False) -> str:
    if abs(val) < 1e-9:
        val = 0.0
    if step >= 1.0 - 1e-9 and abs(step - round(step)) < 1e-6:
        return f"{val:+.0f}" if (signed and val != 0.0) else f"{val:.0f}"
    if step >= 0.1 - 1e-9 and abs(step * 10.0 - round(step * 10.0)) < 1e-5:
        return f"{val:+.1f}" if (signed and val != 0.0) else f"{val:.1f}"
    return f"{val:+.2f}" if (signed and val != 0.0) else f"{val:.2f}"


def _draw_rotated_label(
    canvas: Image.Image,
    text: str,
    *,
    center_x: int,
    center_y: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
) -> None:
    """Render an anti-aliased 90-degree CCW vertical Y-axis label onto ``canvas``."""
    dummy = ImageDraw.Draw(canvas)
    bbox = dummy.textbbox((0, 0), text, font=font)
    tw = max(1, int(bbox[2] - bbox[0]) + 8)
    th = max(1, int(bbox[3] - bbox[1]) + 8)
    txt_img = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    txt_draw = ImageDraw.Draw(txt_img)
    txt_draw.text((4 - bbox[0], 4 - bbox[1]), text, font=font, fill=fill)
    rot = txt_img.rotate(90, expand=True)
    px = round(center_x - rot.width / 2)
    py = round(center_y - rot.height / 2)
    canvas.paste(rot, (px, py), rot)


def _status_rgba(status: FeasibilityStatus | None) -> tuple[int, int, int, int]:
    if status == "OVERLOAD":
        return (185, 28, 28, 255)
    if status == "THERMAL WARN":
        return (180, 83, 9, 255)
    return (4, 120, 87, 255)


def _map_env_point(
    vx: float,
    ty: float,
    px0: float,
    py0: float,
    px1: float,
    py1: float,
    x_max: float,
    y_max: float,
) -> tuple[float, float]:
    sx = px0 + (min(max(vx, 0.0), x_max) / x_max) * (px1 - px0)
    sy = py1 - (min(max(ty, 0.0), y_max) / y_max) * (py1 - py0)
    return (sx, sy)


def _map_wf_point(
    time_s: float,
    signed_tq: float,
    wx0: float,
    wy0: float,
    wx1: float,
    wy1: float,
    t_max: float,
    wy_lim: float,
) -> tuple[float, float]:
    sx = wx0 + (min(max(time_s, 0.0), t_max) / t_max) * (wx1 - wx0)
    clamped = min(max(signed_tq, -wy_lim), wy_lim)
    sy = wy0 + (1.0 - (clamped + wy_lim) / (2.0 * wy_lim)) * (wy1 - wy0)
    return (sx, sy)


def render_torque_envelope_plot(
    plot_path: str | Path,
    *,
    object_name: str,
    display_name: str,
    policy_mode: str,
    num_seeds: int,
    max_steps: int,
    joint_telemetry: list[JointTelemetry],
    servo: ServoSpec | None,
    all_speeds: dict[str, np.ndarray],
    all_torques: dict[str, np.ndarray],
    all_saturated: dict[str, np.ndarray],
    waveform_times: np.ndarray,
    waveform_torques: dict[str, np.ndarray],
    waveform_saturated: dict[str, np.ndarray],
) -> Path:
    """Render a publication-style (IEEE/ICRA) PNG of per-joint torque-speed envelopes and waveforms."""
    out = Path(plot_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Academic paper palette (white canvas, Okabe-Ito colorblind-safe accents)
    bg_color = (255, 255, 255, 255)
    plot_bg = (255, 255, 255, 255)
    grid_color = (226, 232, 240, 255)
    zero_axis_color = (148, 163, 184, 255)
    spine_color = (30, 41, 59, 255)
    rule_color = (203, 213, 225, 255)
    text_primary = (15, 23, 42, 255)
    text_secondary = (71, 85, 105, 255)
    stat_box_bg = (255, 255, 255, 238)
    stat_box_border = (203, 213, 225, 255)

    # Colorblind-safe Okabe-Ito data colors
    blue_point = (0, 114, 178, 170)
    blue_line = (0, 114, 178, 65)
    blue_wf = (0, 114, 178, 240)
    red_point = (204, 51, 17, 245)
    green_line = (0, 158, 115, 245)
    green_fill = (0, 158, 115, 24)
    amber_line = (213, 94, 0, 230)
    amber_fill = (213, 94, 0, 18)
    purple_line = (109, 40, 217, 200)

    # Render at 2x supersampled resolution and downsample with LANCZOS for crisp anti-aliasing.
    aa = 2
    out_width = 1360
    width = out_width * aa
    margin_x = 40 * aa
    header_h = 112 * aa
    footer_h = 22 * aa
    row_gap = 26 * aa
    n_joints = len(joint_telemetry)
    row_h = (275 if n_joints <= 6 else 240) * aa

    title_font = _load_plot_font(20 * aa, bold=True, serif=True)
    sub_font = _load_plot_font(12 * aa, italic=False, serif=True)
    legend_font = _load_plot_font(11 * aa, serif=True)
    panel_title_font = _load_plot_font(13 * aa, bold=True, serif=True)
    axis_title_font = _load_plot_font(12 * aa, serif=True)
    tick_font = _load_plot_font(11 * aa, serif=True)
    stat_font = _load_plot_font(11 * aa, serif=True)
    stat_bold_font = _load_plot_font(11 * aa, bold=True, serif=True)

    if n_joints == 0:
        img = Image.new("RGB", (800, 180), bg_color[:3])
        draw = ImageDraw.Draw(img, "RGBA")
        draw.text(
            (28, 28),
            f"Servo Torque–Speed Audit: {display_name} ({object_name})",
            font=_load_plot_font(18, bold=True, serif=True),
            fill=text_primary,
        )
        draw.text(
            (28, 84),
            "No actuated internal hinge/slide joints available to plot.",
            font=_load_plot_font(13, serif=True),
            fill=text_secondary,
        )
        img.save(out, format="PNG", dpi=(300, 300))
        return out

    height = header_h + n_joints * row_h + max(0, n_joints - 1) * row_gap + footer_h
    img = Image.new("RGB", (width, height), bg_color[:3])
    draw = ImageDraw.Draw(img, "RGBA")

    # Academic figure header
    draw.text(
        (margin_x, 18 * aa),
        f"Servo Torque–Speed Feasibility Audit: {display_name} ({object_name})",
        font=title_font,
        fill=text_primary,
    )
    if servo is not None:
        spec_parts = [f"Actuator: {servo.label}"]
        if servo.stall_torque is not None:
            spec_parts.append(f"Stall {servo.stall_torque:.2f} N·m")
        if servo.no_load_rpm is not None and servo.no_load_rad_s is not None:
            spec_parts.append(f"No-load {servo.no_load_rpm:.0f} RPM ({servo.no_load_rad_s:.2f} rad/s)")
        if servo.continuous_torque is not None:
            spec_parts.append(
                f"Cont. ({100.0 * servo.continuous_ratio:.0f}%): {servo.continuous_torque:.2f} N·m"
            )
        ref_str = "  |  ".join(spec_parts)
    else:
        ref_str = "Reference: model actuator forcerange bounds"

    draw.text(
        (margin_x, 48 * aa),
        f"Policy: {policy_mode}  |  Seeds: {num_seeds}  |  Steps/seed: {max_steps}    —    {ref_str}",
        font=sub_font,
        fill=text_secondary,
    )

    # Shared figure legend row
    leg_y = 76 * aa
    leg_x = margin_x
    swatch_w = 24 * aa
    item_gap = 20 * aa

    def _draw_legend_item(kind: str, label: str) -> None:
        nonlocal leg_x
        mid_y = leg_y + 7 * aa
        if kind == "points":
            draw.line([(leg_x, mid_y), (leg_x + swatch_w, mid_y)], fill=blue_line, width=2 * aa)
            cx = leg_x + swatch_w // 2
            draw.ellipse([cx - 3 * aa, mid_y - 3 * aa, cx + 3 * aa, mid_y + 3 * aa], fill=blue_point)
        elif kind == "envelope":
            draw.polygon(
                [(leg_x, mid_y + 5 * aa), (leg_x + swatch_w, mid_y + 5 * aa), (leg_x, mid_y - 5 * aa)],
                fill=green_fill,
            )
            draw.line([(leg_x, mid_y - 5 * aa), (leg_x + swatch_w, mid_y + 5 * aa)], fill=green_line, width=2 * aa)
        elif kind == "cont":
            draw.rectangle([leg_x, mid_y - 3 * aa, leg_x + swatch_w, mid_y + 4 * aa], fill=amber_fill)
            _draw_dashed_line(
                draw, (leg_x, mid_y), (leg_x + swatch_w, mid_y), fill=amber_line, width=2 * aa, dash=6 * aa, gap=4 * aa
            )
        elif kind == "forcerange":
            _draw_dashdot_line(
                draw, (leg_x, mid_y), (leg_x + swatch_w, mid_y), fill=purple_line, width=2 * aa, dash=7 * aa, dot=2 * aa, gap=4 * aa
            )
        elif kind == "violation":
            cx = leg_x + swatch_w // 2
            draw.ellipse([cx - 3.5 * aa, mid_y - 3.5 * aa, cx + 3.5 * aa, mid_y + 3.5 * aa], fill=red_point)
        draw.text((leg_x + swatch_w + 7 * aa, leg_y), label, font=legend_font, fill=text_primary)
        lb = draw.textbbox((0, 0), label, font=legend_font)
        leg_x += swatch_w + 7 * aa + int(lb[2] - lb[0]) + item_gap

    _draw_legend_item("points", "Operating trajectory")
    if servo is not None:
        _draw_legend_item("envelope", "Linear motor envelope")
        if servo.continuous_torque is not None:
            _draw_legend_item("cont", "Continuous thermal limit")
    if any(jt.forcerange_torque_limit is not None for jt in joint_telemetry):
        _draw_legend_item("forcerange", "Actuator forcerange")
    _draw_legend_item("violation", "Envelope / saturation exceed")

    # Crisp horizontal rule separating header from figure panels
    draw.line([(margin_x, header_h - 10 * aa), (width - margin_x, header_h - 10 * aa)], fill=rule_color, width=1 * aa)

    col_gap = 44 * aa
    left_w = (width - 2 * margin_x - col_gap) // 2

    for idx, jt in enumerate(joint_telemetry):
        y_top = header_h + idx * (row_h + row_gap)
        y_bot = y_top + row_h
        torque_unit = "N·m" if jt.joint_type == "hinge" else "N"
        vel_unit = "rad/s" if jt.joint_type == "hinge" else "m/s"
        tag_left = chr(ord("a") + 2 * idx) if 2 * idx < 26 else str(2 * idx + 1)
        tag_right = chr(ord("a") + 2 * idx + 1) if 2 * idx + 1 < 26 else str(2 * idx + 2)

        # ==================== Left Panel: Torque-Speed Envelope ====================
        lx0, lx1 = margin_x, margin_x + left_w
        px0, py0 = lx0 + 70 * aa, y_top + 30 * aa
        px1, py1 = lx1 - 12 * aa, y_bot - 44 * aa

        draw.text(
            (px0, y_top + 4 * aa),
            f"({tag_left}) {jt.joint} — Torque–Speed Envelope",
            font=panel_title_font,
            fill=text_primary,
        )

        # Pure white plot region with subtle top/right frame
        draw.rectangle([px0, py0, px1, py1], fill=plot_bg)

        speeds = np.abs(all_speeds.get(jt.joint, np.empty(0, dtype=np.float64)))
        torques = np.abs(all_torques.get(jt.joint, np.empty(0, dtype=np.float64)))
        sats = all_saturated.get(jt.joint, np.empty(0, dtype=bool))

        x_candidates = [float(np.max(speeds)) if speeds.size > 0 else 0.0]
        if servo is not None and servo.no_load_rad_s is not None:
            x_candidates.append(servo.no_load_rad_s)
        x_max, x_ticks = _nice_ticks(max(x_candidates) * 1.08, target_intervals=4)
        x_step = x_ticks[1] - x_ticks[0] if len(x_ticks) > 1 else 1.0

        y_candidates = [float(np.max(torques)) if torques.size > 0 else 0.0]
        if servo is not None and servo.stall_torque is not None:
            y_candidates.append(servo.stall_torque)
        if jt.forcerange_torque_limit is not None:
            y_candidates.append(jt.forcerange_torque_limit)
        y_max, y_ticks = _nice_ticks(max(y_candidates) * 1.12, target_intervals=5)
        y_step = y_ticks[1] - y_ticks[0] if len(y_ticks) > 1 else 0.5

        env_bounds = (px0, py0, px1, py1, x_max, y_max)

        # Subtle academic gridlines + crisp outward ticks
        tick_len = 5 * aa
        for xv in x_ticks:
            gx = _map_env_point(xv, 0.0, *env_bounds)[0]
            if xv > 0.0:
                draw.line([(gx, py0), (gx, py1)], fill=grid_color, width=1 * aa)
            draw.line([(gx, py1), (gx, py1 + tick_len)], fill=spine_color, width=1 * aa)
            xt = _format_tick(xv, x_step)
            xb = draw.textbbox((0, 0), xt, font=tick_font)
            draw.text((gx - (xb[2] - xb[0]) / 2, py1 + tick_len + 4 * aa), xt, font=tick_font, fill=text_primary)

        for yv in y_ticks:
            gy = _map_env_point(0.0, yv, *env_bounds)[1]
            if yv > 0.0:
                draw.line([(px0, gy), (px1, gy)], fill=grid_color, width=1 * aa)
            draw.line([(px0 - tick_len, gy), (px0, gy)], fill=spine_color, width=1 * aa)
            yt = _format_tick(yv, y_step)
            yb = draw.textbbox((0, 0), yt, font=tick_font)
            draw.text(
                (px0 - tick_len - (yb[2] - yb[0]) - 6 * aa, gy - (yb[3] - yb[1]) / 2 - 1 * aa),
                yt,
                font=tick_font,
                fill=text_primary,
            )

        # Feasible motor envelope overlay
        if servo is not None:
            if servo.stall_torque is not None and servo.no_load_rad_s is not None:
                p_origin = _map_env_point(0.0, 0.0, *env_bounds)
                p_speed = _map_env_point(servo.no_load_rad_s, 0.0, *env_bounds)
                p_stall = _map_env_point(0.0, servo.stall_torque, *env_bounds)
                draw.polygon([p_origin, p_speed, p_stall], fill=green_fill)
                draw.line([p_stall, p_speed], fill=green_line, width=2 * aa)
            elif servo.stall_torque is not None:
                y_s = _map_env_point(0.0, servo.stall_torque, *env_bounds)[1]
                draw.rectangle([px0, y_s, px1, py1], fill=green_fill)
                draw.line([(px0, y_s), (px1, y_s)], fill=green_line, width=2 * aa)
            elif servo.no_load_rad_s is not None:
                x_s = _map_env_point(servo.no_load_rad_s, 0.0, *env_bounds)[0]
                draw.rectangle([px0, py0, x_s, py1], fill=green_fill)
                draw.line([(x_s, py0), (x_s, py1)], fill=green_line, width=2 * aa)

            if servo.continuous_torque is not None and servo.continuous_torque <= y_max:
                y_c = _map_env_point(0.0, servo.continuous_torque, *env_bounds)[1]
                _draw_dashed_line(
                    draw, (px0, y_c), (px1, y_c), fill=amber_line, width=2 * aa, dash=8 * aa, gap=5 * aa
                )

        if jt.forcerange_torque_limit is not None and jt.forcerange_torque_limit <= y_max:
            y_fr = _map_env_point(0.0, jt.forcerange_torque_limit, *env_bounds)[1]
            if servo is None:
                draw.rectangle([px0, y_fr, px1, py1], fill=green_fill)
            _draw_dashdot_line(
                draw, (px0, y_fr), (px1, y_fr), fill=purple_line, width=2 * aa, dash=10 * aa, dot=3 * aa, gap=5 * aa
            )

        # Operating trajectory + translucent scatter points
        if speeds.size > 0:
            n_traj = min(len(waveform_times), speeds.size)
            if n_traj >= 2:
                traj_pts = [
                    _map_env_point(float(speeds[i]), float(torques[i]), *env_bounds)
                    for i in range(n_traj)
                ]
                draw.line(traj_pts, fill=blue_line, width=1 * aa)

            step_stride = max(1, speeds.size // 4000)
            rad_ok = 2.0 * aa
            rad_bad = 2.6 * aa
            for i in range(0, speeds.size, step_stride):
                v_i = float(speeds[i])
                t_i = float(torques[i])
                is_bad = False
                if servo is not None:
                    env_i = 0.0
                    if servo.stall_torque is not None:
                        env_i += t_i / servo.stall_torque
                    if servo.no_load_rad_s is not None:
                        env_i += v_i / servo.no_load_rad_s
                    is_bad = env_i > (1.0 + _FEASIBILITY_EPS)
                elif i < sats.size:
                    is_bad = bool(sats[i])
                cx, cy = _map_env_point(v_i, t_i, *env_bounds)
                r = rad_bad if is_bad else rad_ok
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=red_point if is_bad else blue_point)

        # Classic IEEE/publication spines (crisp black left+bottom, hairline top+right)
        draw.line([(px0, py0), (px1, py0)], fill=rule_color, width=1 * aa)
        draw.line([(px1, py0), (px1, py1)], fill=rule_color, width=1 * aa)
        draw.line([(px0, py0), (px0, py1)], fill=spine_color, width=2 * aa)
        draw.line([(px0, py1), (px1, py1)], fill=spine_color, width=2 * aa)

        # Clean publication stat callout box (upper-right)
        if jt.feasibility is not None:
            stat_prefix = (
                f"Peak {jt.peak_torque:.2f} | RMS {jt.rms_torque:.2f} {torque_unit} "
                f"| Env {jt.feasibility.max_envelope_utilization:.2f} | "
            )
            status_lbl = jt.feasibility.status
            status_col = _status_rgba(status_lbl)
        else:
            stat_prefix = f"Peak {jt.peak_torque:.2f} | RMS {jt.rms_torque:.2f} {torque_unit} | Sat {jt.saturation_pct:.1f}%"
            status_lbl = ""
            status_col = text_primary

        b_pre = draw.textbbox((0, 0), stat_prefix, font=stat_font)
        b_st = draw.textbbox((0, 0), status_lbl, font=stat_bold_font) if status_lbl else (0, 0, 0, 0)
        box_w = int((b_pre[2] - b_pre[0]) + (b_st[2] - b_st[0])) + 16 * aa
        box_h = max(int(b_pre[3] - b_pre[1]), int(b_st[3] - b_st[1])) + 10 * aa
        bx1 = px1 - 8 * aa
        bx0 = bx1 - box_w
        by0 = py0 + 8 * aa
        draw.rectangle([bx0, by0, bx1, by0 + box_h], fill=stat_box_bg, outline=stat_box_border, width=1 * aa)
        draw.text((bx0 + 8 * aa, by0 + 4 * aa), stat_prefix, font=stat_font, fill=text_primary)
        if status_lbl:
            draw.text(
                (bx0 + 8 * aa + int(b_pre[2] - b_pre[0]), by0 + 4 * aa),
                status_lbl,
                font=stat_bold_font,
                fill=status_col,
            )

        # Axis titles (rotated Y label + centered X label)
        xlabel = f"|Speed| ({vel_unit})"
        xlb = draw.textbbox((0, 0), xlabel, font=axis_title_font)
        draw.text(
            ((px0 + px1) / 2 - (xlb[2] - xlb[0]) / 2, y_bot - 20 * aa),
            xlabel,
            font=axis_title_font,
            fill=text_primary,
        )
        _draw_rotated_label(
            img,
            f"|Torque| ({torque_unit})",
            center_x=int(lx0 + 16 * aa),
            center_y=int((py0 + py1) / 2),
            font=axis_title_font,
            fill=text_primary,
        )

        # ==================== Right Panel: Signed Torque vs. Time ====================
        rx0, rx1 = lx1 + col_gap, width - margin_x
        wx0, wy0 = rx0 + 70 * aa, y_top + 30 * aa
        wx1, wy1 = rx1 - 12 * aa, y_bot - 44 * aa

        draw.text(
            (wx0, y_top + 4 * aa),
            f"({tag_right}) {jt.joint} — Torque vs. Time (Seed 0)",
            font=panel_title_font,
            fill=text_primary,
        )
        pwr_str = f"Peak {jt.peak_power:.2f} W  |  Mean {jt.mean_power:.2f} W"
        pb = draw.textbbox((0, 0), pwr_str, font=stat_font)
        draw.text((wx1 - (pb[2] - pb[0]), y_top + 6 * aa), pwr_str, font=stat_font, fill=text_secondary)

        draw.rectangle([wx0, wy0, wx1, wy1], fill=plot_bg)

        wf_t = waveform_times
        wf_tq = waveform_torques.get(jt.joint, np.empty(0, dtype=np.float64))
        wf_sat = waveform_saturated.get(jt.joint, np.empty(0, dtype=bool))

        t_max = float(np.max(wf_t)) if wf_t.size > 0 else 1.0
        if t_max <= 1e-6:
            t_max = 1.0
        _t_ceil, t_ticks = _nice_ticks(t_max, target_intervals=5)
        t_step = t_ticks[1] - t_ticks[0] if len(t_ticks) > 1 else 1.0
        t_plot_max = t_max
        t_ticks = [tv for tv in t_ticks if tv <= t_plot_max + 1e-6]
        if not t_ticks or abs(t_ticks[-1] - t_plot_max) > 0.15 * t_step:
            t_ticks.append(t_plot_max)

        wy_candidates = [float(np.max(np.abs(wf_tq))) if wf_tq.size > 0 else 0.0]
        if servo is not None and servo.stall_torque is not None:
            wy_candidates.append(servo.stall_torque)
        if jt.forcerange_torque_limit is not None:
            wy_candidates.append(jt.forcerange_torque_limit)
        wy_lim, wy_pos_ticks = _nice_ticks(max(wy_candidates) * 1.12, target_intervals=3)
        wy_step = wy_pos_ticks[1] - wy_pos_ticks[0] if len(wy_pos_ticks) > 1 else 0.5
        if len(wy_pos_ticks) > 3:
            wy_pos_ticks = wy_pos_ticks[::2] if (len(wy_pos_ticks) - 1) % 2 == 0 else [0.0, wy_lim / 2.0, wy_lim]
            wy_step = wy_pos_ticks[1] - wy_pos_ticks[0] if len(wy_pos_ticks) > 1 else 0.5
        wy_ticks = sorted({-v for v in wy_pos_ticks} | set(wy_pos_ticks))

        wf_bounds = (wx0, wy0, wx1, wy1, t_plot_max, wy_lim)

        # Horizontal gridlines & Y ticks
        for val in wy_ticks:
            gy = _map_wf_point(0.0, val, *wf_bounds)[1]
            col = zero_axis_color if abs(val) < 1e-9 else grid_color
            draw.line([(wx0, gy), (wx1, gy)], fill=col, width=1 * aa)
            draw.line([(wx0 - tick_len, gy), (wx0, gy)], fill=spine_color, width=1 * aa)
            yt = _format_tick(val, wy_step, signed=True)
            yb = draw.textbbox((0, 0), yt, font=tick_font)
            draw.text(
                (wx0 - tick_len - (yb[2] - yb[0]) - 6 * aa, gy - (yb[3] - yb[1]) / 2 - 1 * aa),
                yt,
                font=tick_font,
                fill=text_primary,
            )

        # Vertical gridlines & time ticks
        for tv in t_ticks:
            gx = _map_wf_point(tv, 0.0, *wf_bounds)[0]
            if 0.0 < tv < t_plot_max:
                draw.line([(gx, wy0), (gx, wy1)], fill=grid_color, width=1 * aa)
            draw.line([(gx, wy1), (gx, wy1 + tick_len)], fill=spine_color, width=1 * aa)
            xt = _format_tick(tv, t_step)
            xb = draw.textbbox((0, 0), xt, font=tick_font)
            draw.text((gx - (xb[2] - xb[0]) / 2, wy1 + tick_len + 4 * aa), xt, font=tick_font, fill=text_primary)

        # Reference thermal band & stall bounds
        if servo is not None and servo.continuous_torque is not None and servo.continuous_torque <= wy_lim:
            y_cp = _map_wf_point(0.0, servo.continuous_torque, *wf_bounds)[1]
            y_cn = _map_wf_point(0.0, -servo.continuous_torque, *wf_bounds)[1]
            draw.rectangle([wx0, y_cp, wx1, y_cn], fill=amber_fill)
            _draw_dashed_line(
                draw, (wx0, y_cp), (wx1, y_cp), fill=amber_line, width=2 * aa, dash=8 * aa, gap=5 * aa
            )
            _draw_dashed_line(
                draw, (wx0, y_cn), (wx1, y_cn), fill=amber_line, width=2 * aa, dash=8 * aa, gap=5 * aa
            )

        if servo is not None and servo.stall_torque is not None and servo.stall_torque <= wy_lim:
            for sign in (1.0, -1.0):
                y_s = _map_wf_point(0.0, sign * servo.stall_torque, *wf_bounds)[1]
                _draw_dashed_line(
                    draw, (wx0, y_s), (wx1, y_s), fill=green_line, width=2 * aa, dash=10 * aa, gap=5 * aa
                )
        elif jt.forcerange_torque_limit is not None and jt.forcerange_torque_limit <= wy_lim:
            for sign in (1.0, -1.0):
                y_f = _map_wf_point(0.0, sign * jt.forcerange_torque_limit, *wf_bounds)[1]
                _draw_dashdot_line(
                    draw, (wx0, y_f), (wx1, y_f), fill=purple_line, width=2 * aa, dash=10 * aa, dot=3 * aa, gap=5 * aa
                )

        # Waveform polyline + overload/saturation highlights
        n_wf = min(wf_t.size, wf_tq.size)
        if n_wf >= 2:
            pts = [_map_wf_point(float(wf_t[i]), float(wf_tq[i]), *wf_bounds) for i in range(n_wf)]
            draw.line(pts, fill=blue_wf, width=2 * aa)
            for i in range(n_wf):
                t_val = abs(float(wf_tq[i]))
                over_stall = (
                    servo is not None
                    and servo.stall_torque is not None
                    and t_val > servo.stall_torque + _FEASIBILITY_EPS
                )
                sat_i = bool(wf_sat[i]) if i < wf_sat.size else False
                if over_stall or sat_i:
                    cx, cy = pts[i]
                    r = 3.0 * aa
                    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=red_point)
        elif n_wf == 1:
            cx, cy = _map_wf_point(float(wf_t[0]), float(wf_tq[0]), *wf_bounds)
            r = 3.0 * aa
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=blue_wf)

        # Spines on top so lines never bleed over axes
        draw.line([(wx0, wy0), (wx1, wy0)], fill=rule_color, width=1 * aa)
        draw.line([(wx1, wy0), (wx1, wy1)], fill=rule_color, width=1 * aa)
        draw.line([(wx0, wy0), (wx0, wy1)], fill=spine_color, width=2 * aa)
        draw.line([(wx0, wy1), (wx1, wy1)], fill=spine_color, width=2 * aa)

        # Axis titles
        txlabel = "Time (s)"
        txlb = draw.textbbox((0, 0), txlabel, font=axis_title_font)
        draw.text(
            ((wx0 + wx1) / 2 - (txlb[2] - txlb[0]) / 2, y_bot - 20 * aa),
            txlabel,
            font=axis_title_font,
            fill=text_primary,
        )
        _draw_rotated_label(
            img,
            f"Torque ({torque_unit})",
            center_x=int(rx0 + 16 * aa),
            center_y=int((wy0 + wy1) / 2),
            font=axis_title_font,
            fill=text_primary,
        )

    final_img = img.resize((out_width, height // aa), Image.Resampling.LANCZOS)
    final_img.save(out, format="PNG", dpi=(300, 300))
    return out
