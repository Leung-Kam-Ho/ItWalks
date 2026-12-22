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


def _load_plot_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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
    width: int = 1,
    dash: int = 6,
    gap: int = 4,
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


def _status_rgba(status: FeasibilityStatus | None) -> tuple[int, int, int, int]:
    if status == "OVERLOAD":
        return (239, 68, 68, 255)
    if status == "THERMAL WARN":
        return (245, 158, 11, 255)
    return (34, 197, 94, 255)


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
    """Render a self-contained Pillow PNG of per-joint torque-speed envelopes and waveforms."""
    out = Path(plot_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bg_color = (15, 23, 42, 255)
    card_color = (26, 36, 56, 255)
    plot_bg = (19, 28, 46, 255)
    grid_color = (51, 65, 85, 255)
    axis_color = (100, 116, 139, 255)
    text_primary = (241, 245, 249, 255)
    text_muted = (148, 163, 184, 255)
    blue_point = (56, 189, 248, 220)
    blue_line = (56, 189, 248, 110)
    red_point = (239, 68, 68, 245)
    green_line = (34, 197, 94, 235)
    green_fill = (34, 197, 94, 38)
    amber_line = (245, 158, 11, 220)
    amber_fill = (245, 158, 11, 24)
    purple_line = (167, 139, 250, 200)

    width = 1240
    header_h = 84
    footer_h = 20
    margin_x = 24
    row_gap = 18
    n_joints = len(joint_telemetry)
    row_h = 270 if n_joints <= 6 else 235

    title_font = _load_plot_font(22, bold=True)
    sub_font = _load_plot_font(13, bold=False)
    panel_title_font = _load_plot_font(14, bold=True)
    label_font = _load_plot_font(11, bold=False)
    badge_font = _load_plot_font(12, bold=True)

    if n_joints == 0:
        img = Image.new("RGBA", (800, 180), bg_color)
        draw = ImageDraw.Draw(img)
        draw.text(
            (24, 24),
            f"ItWalks Servo Audit — {display_name} ({object_name})",
            font=title_font,
            fill=text_primary,
        )
        draw.text(
            (24, 80),
            "No actuated internal hinge/slide joints available to plot.",
            font=sub_font,
            fill=text_muted,
        )
        img.convert("RGB").save(out, format="PNG")
        return out

    height = header_h + n_joints * row_h + max(0, n_joints - 1) * row_gap + footer_h
    # Draw onto an RGB canvas with mode="RGBA" so Pillow alpha-blends translucent fills
    # (envelope polygons, thermal bands, status badges) instead of overwriting alpha pixels.
    img = Image.new("RGB", (width, height), bg_color[:3])
    draw = ImageDraw.Draw(img, "RGBA")

    # Top banner
    draw.text(
        (margin_x, 18),
        f"ItWalks Servo Audit — {display_name} ({object_name})",
        font=title_font,
        fill=text_primary,
    )
    if servo is not None:
        spec_parts = [f"Servo: {servo.label}"]
        if servo.stall_torque is not None:
            spec_parts.append(f"Stall {servo.stall_torque:.2f} N·m")
        if servo.no_load_rpm is not None and servo.no_load_rad_s is not None:
            spec_parts.append(f"No-Load {servo.no_load_rpm:.0f} RPM ({servo.no_load_rad_s:.2f} rad/s)")
        if servo.continuous_torque is not None:
            spec_parts.append(
                f"Cont {100.0 * servo.continuous_ratio:.0f}% = {servo.continuous_torque:.2f} N·m"
            )
        ref_str = " | ".join(spec_parts)
    else:
        ref_str = "Reference: model actuator forcerange bounds (pass --servo or --stall-torque for servo envelope)"

    draw.text(
        (margin_x, 50),
        f"Policy: {policy_mode} | Seeds: {num_seeds} | Max steps: {max_steps}   •   {ref_str}",
        font=sub_font,
        fill=text_muted,
    )

    col_gap = 18
    left_w = (width - 2 * margin_x - col_gap) // 2

    for idx, jt in enumerate(joint_telemetry):
        y_top = header_h + idx * (row_h + row_gap)
        y_bot = y_top + row_h
        torque_unit = "N·m" if jt.joint_type == "hinge" else "N"
        vel_unit = "rad/s" if jt.joint_type == "hinge" else "m/s"

        # Left card: Torque-Speed Envelope
        lx0, lx1 = margin_x, margin_x + left_w
        draw.rounded_rectangle([lx0, y_top, lx1, y_bot], radius=10, fill=card_color)
        draw.text(
            (lx0 + 14, y_top + 10),
            f"{jt.joint}  —  Torque–Speed Envelope",
            font=panel_title_font,
            fill=text_primary,
        )

        # Status badge on left card header
        if jt.feasibility is not None:
            badge_text = jt.feasibility.status
            badge_col = _status_rgba(jt.feasibility.status)
            bb = draw.textbbox((0, 0), badge_text, font=badge_font)
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            bx1 = lx1 - 14
            bx0 = bx1 - bw - 16
            by0 = y_top + 8
            draw.rounded_rectangle(
                [bx0, by0, bx1, by0 + bh + 8],
                radius=6,
                fill=(badge_col[0], badge_col[1], badge_col[2], 45),
                outline=badge_col,
                width=1,
            )
            draw.text((bx0 + 8, by0 + 4), badge_text, font=badge_font, fill=badge_col)

        # Plot area inside left card
        px0, py0 = lx0 + 60, y_top + 46
        px1, py1 = lx1 - 18, y_bot - 36
        draw.rectangle([px0, py0, px1, py1], fill=plot_bg, outline=grid_color, width=1)

        speeds = np.abs(all_speeds.get(jt.joint, np.empty(0, dtype=np.float64)))
        torques = np.abs(all_torques.get(jt.joint, np.empty(0, dtype=np.float64)))
        sats = all_saturated.get(jt.joint, np.empty(0, dtype=bool))

        x_candidates = [float(np.max(speeds)) if speeds.size > 0 else 0.0]
        if servo is not None and servo.no_load_rad_s is not None:
            x_candidates.append(servo.no_load_rad_s)
        x_max = _nice_upper_bound(max(x_candidates) * 1.12)

        y_candidates = [float(np.max(torques)) if torques.size > 0 else 0.0]
        if servo is not None and servo.stall_torque is not None:
            y_candidates.append(servo.stall_torque)
        if jt.forcerange_torque_limit is not None:
            y_candidates.append(jt.forcerange_torque_limit)
        y_max = _nice_upper_bound(max(y_candidates) * 1.12)

        env_bounds = (px0, py0, px1, py1, x_max, y_max)

        # Grid lines + tick labels (4 ticks each)
        for frac in (0.25, 0.5, 0.75, 1.0):
            gx = px0 + frac * (px1 - px0)
            gy = py1 - frac * (py1 - py0)
            draw.line([(gx, py0), (gx, py1)], fill=grid_color, width=1)
            draw.line([(px0, gy), (px1, gy)], fill=grid_color, width=1)
            xt = f"{x_max * frac:.1f}"
            yt = f"{y_max * frac:.2f}" if y_max < 10.0 else f"{y_max * frac:.1f}"
            draw.text((gx - 12, py1 + 4), xt, font=label_font, fill=text_muted)
            yb = draw.textbbox((0, 0), yt, font=label_font)
            draw.text((px0 - (yb[2] - yb[0]) - 6, gy - 6), yt, font=label_font, fill=text_muted)
        draw.text((px0 - 12, py1 + 4), "0", font=label_font, fill=text_muted)

        # Envelope overlay
        if servo is not None:
            if servo.stall_torque is not None and servo.no_load_rad_s is not None:
                p_origin = _map_env_point(0.0, 0.0, *env_bounds)
                p_speed = _map_env_point(servo.no_load_rad_s, 0.0, *env_bounds)
                p_stall = _map_env_point(0.0, servo.stall_torque, *env_bounds)
                draw.polygon([p_origin, p_speed, p_stall], fill=green_fill)
                draw.line([p_stall, p_speed], fill=green_line, width=2)
            elif servo.stall_torque is not None:
                y_s = _map_env_point(0.0, servo.stall_torque, *env_bounds)[1]
                draw.rectangle([px0, y_s, px1, py1], fill=green_fill)
                draw.line([(px0, y_s), (px1, y_s)], fill=green_line, width=2)
            elif servo.no_load_rad_s is not None:
                x_s = _map_env_point(servo.no_load_rad_s, 0.0, *env_bounds)[0]
                draw.rectangle([px0, py0, x_s, py1], fill=green_fill)
                draw.line([(x_s, py0), (x_s, py1)], fill=green_line, width=2)

            if servo.continuous_torque is not None and servo.continuous_torque <= y_max:
                y_c = _map_env_point(0.0, servo.continuous_torque, *env_bounds)[1]
                _draw_dashed_line(draw, (px0, y_c), (px1, y_c), fill=amber_line, width=1)
                draw.text((px1 - 68, max(py0 + 2, y_c - 14)), "Cont limit", font=label_font, fill=amber_line)

        if jt.forcerange_torque_limit is not None and jt.forcerange_torque_limit <= y_max:
            y_fr = _map_env_point(0.0, jt.forcerange_torque_limit, *env_bounds)[1]
            if servo is None:
                draw.rectangle([px0, y_fr, px1, py1], fill=green_fill)
            _draw_dashed_line(draw, (px0, y_fr), (px1, y_fr), fill=purple_line, width=1)
            draw.text((px0 + 6, max(py0 + 2, y_fr - 14)), "forcerange", font=label_font, fill=purple_line)

        # Scatter + trajectory points
        if speeds.size > 0:
            # Draw subtle trajectory for first seed (up to waveform length)
            n_traj = min(len(waveform_times), speeds.size)
            if n_traj >= 2:
                traj_pts = [
                    _map_env_point(float(speeds[i]), float(torques[i]), *env_bounds)
                    for i in range(n_traj)
                ]
                draw.line(traj_pts, fill=blue_line, width=1)

            # Subsample scatter if huge so rendering stays snappy
            step_stride = max(1, speeds.size // 4000)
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
                col = red_point if is_bad else blue_point
                draw.ellipse([cx - 2.0, cy - 2.0, cx + 2.0, cy + 2.0], fill=col)

        # Axis titles and summary footer on left card
        draw.text(
            ((px0 + px1) // 2 - 48, y_bot - 18),
            f"|Speed| ({vel_unit})",
            font=label_font,
            fill=text_muted,
        )
        draw.text((lx0 + 10, py0 - 18), f"|Tq| ({torque_unit})", font=label_font, fill=text_muted)
        stat_str = f"Peak {jt.peak_torque:.2f} | RMS {jt.rms_torque:.2f} {torque_unit} | Sat {jt.saturation_pct:.1f}%"
        sb = draw.textbbox((0, 0), stat_str, font=label_font)
        draw.text((px1 - (sb[2] - sb[0]) - 6, py0 + 6), stat_str, font=label_font, fill=text_primary)

        # Right card: Signed Torque vs Time waveform (seed 0)
        rx0, rx1 = lx1 + col_gap, width - margin_x
        draw.rounded_rectangle([rx0, y_top, rx1, y_bot], radius=10, fill=card_color)
        draw.text(
            (rx0 + 14, y_top + 10),
            f"{jt.joint}  —  Torque vs. Time (Seed 0)",
            font=panel_title_font,
            fill=text_primary,
        )
        pwr_str = f"Peak {jt.peak_power:.2f} W | Mean {jt.mean_power:.2f} W"
        pb = draw.textbbox((0, 0), pwr_str, font=label_font)
        draw.text((rx1 - (pb[2] - pb[0]) - 14, y_top + 13), pwr_str, font=label_font, fill=text_muted)

        wx0, wy0 = rx0 + 60, y_top + 46
        wx1, wy1 = rx1 - 18, y_bot - 36
        draw.rectangle([wx0, wy0, wx1, wy1], fill=plot_bg, outline=grid_color, width=1)

        wf_t = waveform_times
        wf_tq = waveform_torques.get(jt.joint, np.empty(0, dtype=np.float64))
        wf_sat = waveform_saturated.get(jt.joint, np.empty(0, dtype=bool))

        t_max = float(np.max(wf_t)) if wf_t.size > 0 else 1.0
        if t_max <= 1e-6:
            t_max = 1.0

        wy_candidates = [float(np.max(np.abs(wf_tq))) if wf_tq.size > 0 else 0.0]
        if servo is not None and servo.stall_torque is not None:
            wy_candidates.append(servo.stall_torque)
        if jt.forcerange_torque_limit is not None:
            wy_candidates.append(jt.forcerange_torque_limit)
        wy_lim = _nice_upper_bound(max(wy_candidates) * 1.12)

        wf_bounds = (wx0, wy0, wx1, wy1, t_max, wy_lim)

        # Horizontal grid & Y labels
        for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
            val = frac * wy_lim
            gy = _map_wf_point(0.0, val, *wf_bounds)[1]
            col = axis_color if frac == 0.0 else grid_color
            draw.line([(wx0, gy), (wx1, gy)], fill=col, width=1)
            yt = f"{val:+.2f}" if wy_lim < 10.0 else f"{val:+.1f}"
            yb = draw.textbbox((0, 0), yt, font=label_font)
            draw.text((wx0 - (yb[2] - yb[0]) - 6, gy - 6), yt, font=label_font, fill=text_muted)

        # Vertical grid & time labels
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx = wx0 + frac * (wx1 - wx0)
            if 0.0 < frac < 1.0:
                draw.line([(gx, wy0), (gx, wy1)], fill=grid_color, width=1)
            xt = f"{t_max * frac:.1f}s"
            draw.text((gx - 12, wy1 + 4), xt, font=label_font, fill=text_muted)

        # Reference bands / lines on waveform
        if servo is not None and servo.continuous_torque is not None and servo.continuous_torque <= wy_lim:
            y_cp = _map_wf_point(0.0, servo.continuous_torque, *wf_bounds)[1]
            y_cn = _map_wf_point(0.0, -servo.continuous_torque, *wf_bounds)[1]
            draw.rectangle([wx0, y_cp, wx1, y_cn], fill=amber_fill)
            _draw_dashed_line(draw, (wx0, y_cp), (wx1, y_cp), fill=amber_line, width=1)
            _draw_dashed_line(draw, (wx0, y_cn), (wx1, y_cn), fill=amber_line, width=1)

        if servo is not None and servo.stall_torque is not None and servo.stall_torque <= wy_lim:
            for sign in (1.0, -1.0):
                y_s = _map_wf_point(0.0, sign * servo.stall_torque, *wf_bounds)[1]
                _draw_dashed_line(draw, (wx0, y_s), (wx1, y_s), fill=green_line, width=1)
        elif jt.forcerange_torque_limit is not None and jt.forcerange_torque_limit <= wy_lim:
            for sign in (1.0, -1.0):
                y_f = _map_wf_point(0.0, sign * jt.forcerange_torque_limit, *wf_bounds)[1]
                _draw_dashed_line(draw, (wx0, y_f), (wx1, y_f), fill=purple_line, width=1)

        # Waveform polyline + overload/saturation highlights
        n_wf = min(wf_t.size, wf_tq.size)
        if n_wf >= 2:
            pts = [_map_wf_point(float(wf_t[i]), float(wf_tq[i]), *wf_bounds) for i in range(n_wf)]
            draw.line(pts, fill=blue_point, width=2)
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
                    draw.ellipse([cx - 2.5, cy - 2.5, cx + 2.5, cy + 2.5], fill=red_point)
        elif n_wf == 1:
            cx, cy = _map_wf_point(float(wf_t[0]), float(wf_tq[0]), *wf_bounds)
            draw.ellipse([cx - 3.0, cy - 3.0, cx + 3.0, cy + 3.0], fill=blue_point)

        draw.text(((wx0 + wx1) // 2 - 28, y_bot - 18), "Time (s)", font=label_font, fill=text_muted)
        draw.text((rx0 + 10, wy0 - 18), f"Tq ({torque_unit})", font=label_font, fill=text_muted)

    img.save(out, format="PNG")
    return out
