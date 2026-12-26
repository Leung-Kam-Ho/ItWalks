"""Offscreen video renderer, caption overlays, and interactive viewer for ItWalks."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from itwalks.env import ItWalksEnv
from itwalks.ppo import (
    default_checkpoint_path,
    load_policy,
    resolve_checkpoint_phase_clock_hz,
    select_policy_action,
    warn_on_ctrlrange_drift,
)
from itwalks.registry import ObsMode, format_cli_target, get_object_spec, validate_obs_mode
from itwalks.scene_builder import extract_actuator_labels, extract_ctrlrange, parse_pov_axis
from itwalks.servo import (
    TorqueHudEntry,
    resolve_joint_actuators,
    resolve_servo_spec,
    sample_torque_hud,
)

DEFAULT_GIF_FPS = 20
DEFAULT_GIF_WIDTH = 640
DEFAULT_POV_AXIS = "+x"


def compute_pov_pip_size(width: int, height: int) -> tuple[int, int]:
    """Compute proportional picture-in-picture dimensions for a ``width x height`` frame."""
    w = max(1, int(width))
    h = max(1, int(height))
    margin = max(8, min(20, w // 40)) if w >= 160 else max(2, w // 20)
    frac = 0.27 if w >= 160 else 0.34
    max_w = max(12, w - 2 * margin - 8)
    pip_w = max(12, min(max_w, round(w * frac)))
    max_h = max(12, h - 2 * margin - 8)
    pip_h = max(12, min(max_h, round(pip_w * h / w)))
    return int(pip_w), int(pip_h)


def _resolve_gif_width(render_width: int, gif_width: int | None) -> int:
    if gif_width is None:
        return max(1, min(int(render_width), DEFAULT_GIF_WIDTH))
    if int(gif_width) < 1:
        raise ValueError(f"gif_width must be >= 1; got {gif_width!r}.")
    return int(gif_width)


def _resolve_ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except (ImportError, OSError, RuntimeError):
        return shutil.which("ffmpeg")
    return shutil.which("ffmpeg")


class _GifWriter:
    """Streaming optimized-palette GIF writer backed by ffmpeg (with Pillow fallback)."""

    def __init__(
        self,
        output_path: Path,
        *,
        gif_fps: int,
        target_width: int,
    ) -> None:
        self.output_path = Path(output_path)
        self.gif_fps = int(gif_fps)
        self.target_width = int(target_width)
        self._ffmpeg_exe: str | None = _resolve_ffmpeg_exe()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stack = ExitStack()
        self._stderr_file: Any = None
        self._pil_frames: list[Image.Image] = []
        self._frame_count = 0

    def __enter__(self) -> Self:
        return self

    def _start_ffmpeg(self, frame_w: int, frame_h: int) -> None:
        assert self._ffmpeg_exe is not None
        filters: list[str] = []
        if self.target_width != frame_w:
            filters.append(f"scale={self.target_width}:-1:flags=lanczos")
        prefix_filter = f"{','.join(filters)}," if filters else ""
        vf = (
            f"{prefix_filter}split[s0][s1];"
            "[s0]palettegen=stats_mode=diff[p];"
            "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
        )
        cmd = [
            self._ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{frame_w}x{frame_h}",
            "-r",
            str(self.gif_fps),
            "-i",
            "pipe:0",
            "-vf",
            vf,
            "-loop",
            "0",
            str(self.output_path),
        ]
        self._stderr_file = self._stack.enter_context(tempfile.TemporaryFile())  # noqa: SIM115
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )

    def append_data(self, frame: np.ndarray) -> None:
        rgb = np.ascontiguousarray(frame, dtype=np.uint8)
        frame_h, frame_w = int(rgb.shape[0]), int(rgb.shape[1])
        self._frame_count += 1
        if self._ffmpeg_exe is not None:
            if self._proc is None:
                self._start_ffmpeg(frame_w, frame_h)
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(rgb.tobytes())
        else:
            img = Image.fromarray(rgb, mode="RGB")
            if self.target_width != frame_w:
                scaled_h = max(1, round(frame_h * self.target_width / frame_w))
                img = img.resize((self.target_width, scaled_h), Image.Resampling.LANCZOS)
            self._pil_frames.append(img.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        if self._proc is not None:
            err_text = ""
            try:
                if self._proc.stdin is not None and not self._proc.stdin.closed:
                    self._proc.stdin.close()
                rc = self._proc.wait()
            finally:
                if self._stderr_file is not None:
                    self._stderr_file.seek(0)
                    err_text = self._stderr_file.read().decode("utf-8", errors="replace")
                    self._stderr_file = None
                self._stack.close()
                self._proc = None
            if exc_type is None and rc != 0:
                raise RuntimeError(
                    f"ffmpeg GIF export failed (exit {rc}) for {self.output_path}: {err_text.strip()}"
                )
        else:
            self._stack.close()
            if exc_type is None and self._pil_frames:
                duration_ms = max(1, round(1000.0 / self.gif_fps))
                first, *rest = self._pil_frames
                first.save(
                    self.output_path,
                    format="GIF",
                    save_all=True,
                    append_images=rest,
                    duration=duration_ms,
                    loop=0,
                    optimize=True,
                )
                self._pil_frames.clear()
        return False


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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


def _torque_bar_color(util: float, saturated: bool) -> tuple[int, int, int, int]:
    """Map torque utilization in [0, 1+] to a green -> yellow -> red RGBA color."""
    if saturated or util >= 0.90:
        return (239, 68, 68, 240)
    clamped = max(0.0, util)
    if clamped <= 0.50:
        t = clamped / 0.50
        r = round(34 + t * (250 - 34))
        g = round(197 + t * (204 - 197))
        b = round(94 + t * (21 - 94))
        return (r, g, b, 235)
    t = (clamped - 0.50) / 0.40
    r = round(250 + t * (239 - 250))
    g = round(204 + t * (68 - 204))
    b = round(21 + t * (68 - 21))
    return (r, g, b, 238)


@dataclass(frozen=True)
class _TitlePillLayout:
    """Resolved geometry and wrapped text for the top title pill."""

    lines: list[str]
    line_widths: list[int]
    line_heights: list[int]
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont
    box: tuple[int, int, int, int]
    pad_x: int
    pad_y: int
    line_gap: int
    text_y0: int


def _text_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[int, int]:
    bb = draw.textbbox((0, 0), text, font=font)
    return bb[2] - bb[0], bb[3] - bb[1]


def _truncate_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    """Truncate ``text`` with a trailing ellipsis so its rendered width fits ``max_width``."""
    if _text_size(draw, text, font)[0] <= max_width:
        return text
    ellipsis = "…"
    if _text_size(draw, ellipsis, font)[0] > max_width:
        return ""
    lo, hi = 0, len(text)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + ellipsis
        if _text_size(draw, candidate, font)[0] <= max_width:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _wrap_title_lines(
    draw: ImageDraw.ImageDraw,
    title: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 2,
) -> list[str]:
    """Wrap ``title`` onto at most ``max_lines`` lines, truncating overflow with ``…``."""
    words = title.split()
    if not words:
        return [""]
    if max_lines <= 1:
        return [_truncate_text_to_width(draw, " ".join(words), font, max_width)]

    lines: list[str] = []
    idx = 0
    while idx < len(words) and len(lines) < max_lines:
        is_last = len(lines) == max_lines - 1
        if is_last:
            rem = " ".join(words[idx:])
            lines.append(_truncate_text_to_width(draw, rem, font, max_width))
            break

        cur = words[idx]
        if _text_size(draw, cur, font)[0] > max_width:
            # Split an unbreakable overlong token cleanly across lines.
            lo, hi = 1, len(cur)
            fit = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if _text_size(draw, cur[:mid], font)[0] <= max_width:
                    fit = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            lines.append(cur[:fit])
            rest = cur[fit:]
            if rest:
                words[idx] = rest
            else:
                idx += 1
            continue

        idx += 1
        while idx < len(words):
            cand = f"{cur} {words[idx]}"
            if _text_size(draw, cand, font)[0] <= max_width:
                cur = cand
                idx += 1
            else:
                break
        lines.append(cur)

    return [ln for ln in lines if ln] or [""]


def _layout_title_pill(
    draw: ImageDraw.ImageDraw,
    title: str,
    w: int,
    h: int,
    *,
    badge_box: tuple[int, int, int, int] | None = None,
    right_hud_x0: int | None = None,
) -> _TitlePillLayout:
    """Compute a non-overlapping title pill layout constrained by badge and right-side HUD."""
    margin = max(8, min(20, w // 40))
    gap = max(10, min(16, w // 80))
    base_font_size = max(22, h // 21)
    min_font_size = max(12, min(base_font_size, h // 48))
    base_pad_x, base_pad_y = 22, 10
    ty = int(h * 0.035)

    safe_left = (badge_box[2] + gap) if badge_box is not None else margin
    full_safe_right = max(margin + 1, w - margin)
    min_hud_span = max(160, int(w * 0.35))

    safe_right = full_safe_right
    if right_hud_x0 is not None:
        hud_safe_right = right_hud_x0 - gap
        if hud_safe_right - safe_left >= min_hud_span:
            safe_right = min(safe_right, hud_safe_right)

    # On very narrow frames with a wide badge, drop the title below the badge to prevent overlap.
    if badge_box is not None and safe_right - safe_left < max(80, w // 4):
        ty = badge_box[3] + gap + base_pad_y
        safe_left = margin
        safe_right = full_safe_right
        if right_hud_x0 is not None:
            hud_safe_right = right_hud_x0 - gap
            if hud_safe_right - safe_left >= min_hud_span:
                safe_right = min(safe_right, hud_safe_right)

    avail_w = max(1, safe_right - safe_left)

    def _measure_single(size: int) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, int, int, int, int]:
        f = _load_font(size, bold=True)
        tw_, th_ = _text_size(draw, title, f)
        scale = size / base_font_size
        px = max(10, round(base_pad_x * scale))
        py = max(6, round(base_pad_y * scale))
        return f, tw_, th_, px, py

    font, tw, th, pad_x, pad_y = _measure_single(base_font_size)
    lines: list[str]
    line_widths: list[int]
    line_heights: list[int]
    line_gap = 0

    if tw + 2 * pad_x <= avail_w:
        lines = [title]
        line_widths = [tw]
        line_heights = [th]
    else:
        # Shrink font size (largest size that fits on a single line within avail_w).
        best_single: tuple[
            ImageFont.FreeTypeFont | ImageFont.ImageFont, int, int, int, int
        ] | None = None
        lo, hi = min_font_size, base_font_size - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = _measure_single(mid)
            if cand[1] + 2 * cand[3] <= avail_w:
                best_single = cand
                lo = mid + 1
            else:
                hi = mid - 1

        if best_single is not None:
            font, tw, th, pad_x, pad_y = best_single
            lines = [title]
            line_widths = [tw]
            line_heights = [th]
        else:
            font = _load_font(min_font_size, bold=True)
            scale = min_font_size / base_font_size
            pad_x = max(8, round(base_pad_x * scale))
            pad_y = max(6, round(base_pad_y * scale))
            if 2 * pad_x >= avail_w:
                pad_x = max(2, avail_w // 6)
            max_text_w = max(1, avail_w - 2 * pad_x)
            lines = _wrap_title_lines(draw, title, font, max_text_w, max_lines=2)
            sizes = [_text_size(draw, ln, font) for ln in lines]
            line_widths = [sz[0] for sz in sizes]
            line_heights = [sz[1] for sz in sizes]
            tw = max(line_widths)
            line_gap = max(4, min_font_size // 4) if len(lines) > 1 else 0
            th = sum(line_heights) + line_gap * (len(lines) - 1)

    if tw + 2 * pad_x > avail_w:
        pad_x = max(0, (avail_w - tw) // 2)
    pill_w = min(avail_w, tw + 2 * pad_x)
    centered_x0 = (w - pill_w) // 2
    max_x0 = max(safe_left, safe_right - pill_w)
    pill_x0 = max(safe_left, min(centered_x0, max_x0))
    pill_x1 = min(safe_right, pill_x0 + pill_w)
    pill_y0 = ty - pad_y
    pill_y1 = ty + th + pad_y

    return _TitlePillLayout(
        lines=lines,
        line_widths=line_widths,
        line_heights=line_heights,
        font=font,
        box=(pill_x0, pill_y0, pill_x1, pill_y1),
        pad_x=pad_x,
        pad_y=pad_y,
        line_gap=line_gap,
        text_y0=ty,
    )


def draw_video_overlay(
    frame: np.ndarray,
    title: str | None = None,
    caption: str | None = None,
    badge: str | None = None,
    leaderboard: list[tuple[str, float]] | None = None,
    torque_hud: list[TorqueHudEntry] | None = None,
    torque_hud_title: str | None = None,
    pov_frame: np.ndarray | None = None,
    pov_label: str | None = None,
) -> np.ndarray:
    """Draw clean Threads-video-inspired title, subtitle caption, torque HUD, and optional PoV PiP."""
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    # Precompute badge and right-side HUD horizontal bounds so the title pill never overlaps them.
    badge_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
    badge_pos: tuple[int, int] | None = None
    badge_box: tuple[int, int, int, int] | None = None
    if badge:
        badge_font = _load_font(max(16, h // 32), bold=True)
        bw, bh = _text_size(draw, badge, badge_font)
        bx, by = 22, 22
        badge_pos = (bx, by)
        badge_box = (bx - 12, by - 8, bx + bw + 12, by + bh + 8)

    lb_box_w = max(230, w // 5)
    lb_x1 = w - 20
    lb_x0 = lb_x1 - lb_box_w

    hud_margin = max(8, min(20, w // 40))
    hud_target_w = max(220, min(360, int(w * 0.28)))
    hud_box_w = min(hud_target_w, max(48, w - 2 * hud_margin))
    hud_x1 = w - hud_margin
    hud_x0 = max(hud_margin, hud_x1 - hud_box_w)

    right_hud_x0: int | None = None
    if leaderboard:
        right_hud_x0 = lb_x0
    if torque_hud:
        right_hud_x0 = hud_x0 if right_hud_x0 is None else min(right_hud_x0, hud_x0)

    title_bottom = 20
    if title:
        layout = _layout_title_pill(
            draw,
            title,
            w,
            h,
            badge_box=badge_box,
            right_hud_x0=right_hud_x0,
        )
        px0, py0, px1, py1 = layout.box
        draw.rounded_rectangle(
            [px0, py0, px1, py1],
            radius=14,
            fill=(10, 18, 34, 165),
        )
        if len(layout.lines) == 1:
            draw.text(
                (px0 + layout.pad_x, layout.text_y0),
                layout.lines[0],
                font=layout.font,
                fill=(248, 250, 255, 255),
            )
        else:
            pill_w = px1 - px0
            cur_y = layout.text_y0
            for line, lw, lh in zip(
                layout.lines, layout.line_widths, layout.line_heights, strict=True
            ):
                draw.text(
                    (px0 + (pill_w - lw) // 2, cur_y),
                    line,
                    font=layout.font,
                    fill=(248, 250, 255, 255),
                )
                cur_y += lh + layout.line_gap
        title_bottom = py1 + 14

    caption_box: tuple[int, int, int, int] | None = None
    if caption:
        lines = caption.split("\n")
        cap_font_main = _load_font(max(20, h // 24), bold=True)
        cap_font_sub = _load_font(max(17, h // 28), bold=False)

        rendered_lines: list[tuple[str, ImageFont.ImageFont, tuple[int, int, int, int]]] = []
        for idx, line in enumerate(lines):
            font = cap_font_main if idx == 0 else cap_font_sub
            color = (255, 224, 120, 255) if (idx == 0 and len(lines) > 1) else (245, 248, 255, 255)
            rendered_lines.append((line, font, color))

        widths = []
        heights = []
        for text, font, _ in rendered_lines:
            bb = draw.textbbox((0, 0), text, font=font)
            widths.append(bb[2] - bb[0])
            heights.append(bb[3] - bb[1])

        block_w = max(widths)
        line_gap = 8
        block_h = sum(heights) + line_gap * (len(rendered_lines) - 1)
        box_x0 = (w - block_w) // 2 - 24
        box_y1 = int(h * 0.945)
        box_y0 = box_y1 - block_h - 24
        box_x1 = (w + block_w) // 2 + 24
        caption_box = (box_x0, box_y0, box_x1, box_y1)

        draw.rounded_rectangle([box_x0, box_y0, box_x1, box_y1], radius=14, fill=(8, 14, 28, 175))
        cur_y = box_y0 + 12
        for (text, font, color), lw, lh in zip(rendered_lines, widths, heights):
            draw.text(((w - lw) // 2, cur_y), text, font=font, fill=color)
            cur_y += lh + line_gap

    if badge and badge_box is not None and badge_pos is not None and badge_font is not None:
        draw.rounded_rectangle(
            list(badge_box),
            radius=10,
            fill=(10, 18, 34, 170),
        )
        draw.text(badge_pos, badge, font=badge_font, fill=(255, 198, 92, 255))

    right_hud_top = max(20, title_bottom)
    if leaderboard:
        lb_font = _load_font(max(14, h // 38), bold=False)
        lb_bold = _load_font(max(15, h // 36), bold=True)
        rows = [("RACE STANDINGS", None)] + [(name, dist) for name, dist in leaderboard[:8]]
        row_h = max(20, h // 30)
        box_h = len(rows) * row_h + 20
        x1 = lb_x1
        x0 = lb_x0
        y0 = right_hud_top
        y1 = y0 + box_h
        draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(10, 18, 34, 175))
        for i, (name, dist) in enumerate(rows):
            ry = y0 + 10 + i * row_h
            if dist is None:
                draw.text((x0 + 14, ry), name, font=lb_bold, fill=(255, 198, 92, 255))
            else:
                draw.text((x0 + 14, ry), f"{i}. {name}", font=lb_font, fill=(238, 244, 255, 255))
                dist_str = f"{dist:+.2f}m"
                db = draw.textbbox((0, 0), dist_str, font=lb_font)
                draw.text(
                    (x1 - 14 - (db[2] - db[0]), ry),
                    dist_str,
                    font=lb_font,
                    fill=(140, 220, 255, 255),
                )
        right_hud_top = y1 + 12

    if torque_hud:
        hud_font = _load_font(max(11, min(14, h // 44)), bold=False)
        hud_bold = _load_font(max(12, min(15, h // 42)), bold=True)
        pad = max(8, min(14, w // 70))
        row_h = max(16, min(26, h // 26))
        header_h = max(18, min(26, h // 26))
        margin = hud_margin

        # Fit as many joints as comfortably fit inside the frame.
        avail_h = max(row_h + header_h + 2 * pad, h - right_hud_top - margin)
        max_rows = max(1, (avail_h - header_h - 2 * pad) // row_h)
        visible = torque_hud[:max_rows]

        box_w = hud_box_w
        box_h = min(h - 2 * margin, header_h + len(visible) * row_h + 2 * pad)
        x1 = hud_x1
        x0 = hud_x0
        y0 = min(right_hud_top, max(margin, h - box_h - margin))
        y1 = min(h - margin, y0 + box_h)

        draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=(10, 18, 34, 185))
        hdr = torque_hud_title or "JOINT TORQUE"
        draw.text((x0 + pad, y0 + pad - 1), hdr, font=hud_bold, fill=(255, 198, 92, 255))

        inner_w = max(20, (x1 - x0) - 2 * pad)
        label_w = int(inner_w * 0.36)
        val_w = int(inner_w * 0.26)
        bar_x0 = x0 + pad + label_w + 6
        bar_x1 = max(bar_x0 + 12, x1 - pad - val_w - 6)
        bar_h = max(6, int(row_h * 0.48))

        for i, entry in enumerate(visible):
            ry = y0 + pad + header_h + i * row_h
            if ry + row_h > y1:
                break

            j_label = entry.joint if len(entry.joint) <= 15 else (entry.joint[:14] + "…")
            draw.text((x0 + pad, ry + 1), j_label, font=hud_font, fill=(238, 244, 255, 255))

            abs_tq = abs(entry.torque)
            if entry.limit is not None and entry.limit > 0.0:
                util = abs_tq / entry.limit
            else:
                util = 0.0
            fill_frac = min(1.0, max(0.0, util))
            bar_color = _torque_bar_color(util, entry.saturated)

            by0 = ry + max(2, (row_h - bar_h) // 2)
            by1 = by0 + bar_h
            draw.rounded_rectangle(
                [bar_x0, by0, bar_x1, by1],
                radius=max(2, bar_h // 3),
                fill=(38, 52, 74, 210),
            )
            fill_w = round((bar_x1 - bar_x0) * fill_frac)
            if fill_w > 0:
                draw.rounded_rectangle(
                    [bar_x0, by0, min(bar_x1, bar_x0 + max(3, fill_w)), by1],
                    radius=max(2, bar_h // 3),
                    fill=bar_color,
                )
            if util > 1.0 or entry.saturated:
                draw.rounded_rectangle(
                    [bar_x0, by0, bar_x1, by1],
                    radius=max(2, bar_h // 3),
                    outline=(248, 113, 113, 255),
                    width=1,
                )

            unit = "N·m" if entry.joint_type == "hinge" else "N"
            if box_w >= 270:
                val_str = f"{abs_tq:.2f} {unit}"
            else:
                val_str = f"{abs_tq:.2f}"
            vb = draw.textbbox((0, 0), val_str, font=hud_font)
            val_col = (248, 113, 113, 255) if (util > 1.0 or entry.saturated) else (190, 224, 255, 255)
            draw.text((x1 - pad - (vb[2] - vb[0]), ry + 1), val_str, font=hud_font, fill=val_col)

    if pov_frame is not None:
        pip_w, pip_h = compute_pov_pip_size(w, h)
        pip_margin = max(8, min(20, w // 40)) if w >= 160 else max(2, w // 20)
        pip_gap = max(6, min(14, h // 60))
        pip_pad = max(3, min(6, w // 200))
        show_header = h >= 120 and pip_w >= 64

        hdr_h = 0
        hdr_text = ""
        hdr_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None
        dot_r = max(3, min(4, h // 180))
        if show_header:
            hdr_font = _load_font(max(11, min(14, h // 48)), bold=True)
            raw_hdr = f"POV · {pov_label}" if pov_label else "ONBOARD POV"
            max_hdr_w = max(8, pip_w - (dot_r * 2 + 10))
            hdr_text = _truncate_text_to_width(draw, raw_hdr, hdr_font, max_hdr_w)
            _, hdr_th = _text_size(draw, hdr_text or "P", hdr_font)
            hdr_h = hdr_th + max(4, pip_pad)

        max_inner_h = max(8, h - 2 * pip_margin - 2 * pip_pad - hdr_h)
        pip_h = min(pip_h, max_inner_h)
        max_inner_w = max(8, w - 2 * pip_margin - 2 * pip_pad)
        pip_w = min(pip_w, max_inner_w)

        card_w = pip_w + 2 * pip_pad
        card_h = pip_h + 2 * pip_pad + hdr_h
        card_x0 = pip_margin
        card_x1 = min(w - pip_margin, card_x0 + card_w)
        card_y1 = h - pip_margin
        card_y0 = max(pip_margin, card_y1 - card_h)

        if caption_box is not None:
            cx0, cy0, cx1, cy1 = caption_box
            horiz_overlap = card_x1 > (cx0 - pip_gap) and card_x0 < (cx1 + pip_gap)
            vert_overlap = card_y1 > (cy0 - pip_gap) and card_y0 < (cy1 + pip_gap)
            if horiz_overlap and vert_overlap:
                min_top = (badge_box[3] + pip_gap) if badge_box is not None else pip_margin
                lifted_y1 = cy0 - pip_gap
                lifted_y0 = lifted_y1 - card_h
                if lifted_y0 >= min_top:
                    card_y0, card_y1 = lifted_y0, lifted_y1
                elif lifted_y1 > min_top + 2 * pip_pad + hdr_h + 8:
                    card_y0 = min_top
                    card_y1 = lifted_y1
                    pip_h = max(8, card_y1 - card_y0 - 2 * pip_pad - hdr_h)

        border_w = max(1, min(2, w // 640))
        draw.rounded_rectangle(
            [card_x0, card_y0, card_x1, card_y1],
            radius=max(4, min(10, pip_pad * 2)),
            fill=(10, 18, 34, 210),
            outline=(148, 197, 255, 195),
            width=border_w,
        )

        if show_header and hdr_font is not None:
            dot_cx = card_x0 + pip_pad + dot_r + 1
            dot_cy = card_y0 + pip_pad + (hdr_h - max(4, pip_pad)) // 2 + 1
            draw.ellipse(
                [dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r],
                fill=(239, 68, 68, 255),
            )
            draw.text(
                (dot_cx + dot_r + 6, card_y0 + pip_pad - 1),
                hdr_text,
                font=hdr_font,
                fill=(240, 246, 255, 255),
            )

        inner_w = max(1, min(pip_w, card_x1 - card_x0 - 2 * pip_pad))
        inner_h = max(1, min(pip_h, card_y1 - card_y0 - 2 * pip_pad - hdr_h))
        pov_img = Image.fromarray(np.asarray(pov_frame, dtype=np.uint8)).convert("RGBA")
        if pov_img.size != (inner_w, inner_h):
            pov_img = pov_img.resize((inner_w, inner_h), Image.Resampling.LANCZOS)
        overlay.paste(pov_img, (card_x0 + pip_pad, card_y0 + pip_pad + hdr_h))

    composed = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(composed)


def render_object_video(
    object_name: str,
    output_path: str | Path,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path = "checkpoints",
    steps: int = 400,
    fps: int = 50,
    width: int = 1280,
    height: int = 720,
    title: str | None = None,
    caption: str | None = None,
    show_overlay: bool = True,
    random_policy: bool = False,
    stochastic: bool = False,
    seed: int = 0,
    domain_randomization: bool = False,
    torque_hud: bool = False,
    servo: str | None = None,
    stall_torque: float | None = None,
    gif_fps: int = DEFAULT_GIF_FPS,
    gif_width: int | None = None,
    pov_body: str | None = None,
    pov_axis: str = DEFAULT_POV_AXIS,
    action: str | None = None,
) -> Path:
    """Roll out a single object and save an MP4 or GIF with optional HUD and onboard PoV PiP."""
    if gif_fps < 1:
        raise ValueError(f"gif_fps must be >= 1; got {gif_fps!r}.")
    if pov_body is not None:
        parse_pov_axis(pov_axis)
    out = Path(output_path)
    is_gif = out.suffix.lower() == ".gif"
    resolved_gif_width = _resolve_gif_width(width, gif_width) if is_gif else None

    servo_spec = resolve_servo_spec(servo=servo, stall_torque=stall_torque)
    spec = get_object_spec(object_name, action=action)
    out.parent.mkdir(parents=True, exist_ok=True)

    agent = None
    obs_rms = None
    ckpt_meta: dict[str, Any] | None = None
    ckpt_path: Path | None = None
    obs_mode: ObsMode = spec.obs_mode
    phase_clock_hz = spec.phase_clock_hz
    if not random_policy:
        ckpt_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else default_checkpoint_path(spec.name, checkpoint_dir, action=spec.action)
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path}. "
                f"Train first with `itwalks train {format_cli_target(spec.name, spec.action)}` or pass `--random` to preview physics."
            )
        agent, obs_rms, ckpt_meta = load_policy(ckpt_path, device="cpu")
        obs_mode = validate_obs_mode(str(ckpt_meta.get("obs_mode", "full")))
        phase_clock_hz = resolve_checkpoint_phase_clock_hz(ckpt_meta)

    env_kwargs: dict[str, Any] = {
        "render_mode": "rgb_array",
        "render_width": width,
        "render_height": height,
        "obs_mode": obs_mode,
        "phase_clock_hz": phase_clock_hz,
        "domain_randomization": domain_randomization,
    }
    if pov_body is not None:
        env_kwargs["pov_body"] = pov_body
        env_kwargs["pov_axis"] = pov_axis

    env = ItWalksEnv(spec, **env_kwargs)
    if ckpt_meta is not None:
        warn_on_ctrlrange_drift(
            ckpt_meta,
            extract_ctrlrange(env.obj_slice),
            object_name=spec.name,
            checkpoint_path=ckpt_path,
            actuator_labels=extract_actuator_labels(env.model, env.obj_slice),
            stacklevel=2,
        )
    env.max_steps = max(env.max_steps, steps)
    obs, info = env.reset(seed=seed)

    joint_bindings = resolve_joint_actuators(env.model, env.obj_slice) if torque_hud else []
    hud_title: str | None = None
    if torque_hud:
        if servo_spec is not None and servo_spec.stall_torque is not None:
            hud_title = f"TORQUE ({servo_spec.name} · {servo_spec.stall_torque:.2f} N·m)"
        else:
            hud_title = "JOINT TORQUE (forcerange)"

    pip_size = compute_pov_pip_size(width, height) if pov_body is not None else None
    pov_label = (
        pov_body.strip().removeprefix(env.obj_slice.prefix) if pov_body is not None else None
    )

    writer_ctx: Any
    if is_gif:
        assert resolved_gif_width is not None
        writer_ctx = _GifWriter(out, gif_fps=gif_fps, target_width=resolved_gif_width)
    else:
        writer_ctx = imageio.get_writer(out, fps=fps, codec="libx264", quality=8)

    frames_written = 0
    final_dist = 0.0
    try:
        with writer_ctx as writer:
            for step in range(steps):
                if agent is not None and obs_rms is not None:
                    action = select_policy_action(agent, obs_rms, obs, stochastic=stochastic)
                else:
                    # Smooth sinusoidal test motion for untrained physics preview.
                    t = step * env.dt
                    phases = np.arange(env.act_dim, dtype=np.float32) * 1.1
                    action = np.sin(4.0 * t + phases).astype(np.float32)

                obs, _, terminated, truncated, info = env.step(action)
                final_dist = float(info.get("distance_x", 0.0))

                if is_gif:
                    emit_count = 0
                    while int((frames_written + emit_count) * fps / gif_fps) == step:
                        emit_count += 1
                    if emit_count == 0:
                        env.update_camera()
                        if terminated or truncated:
                            break
                        continue
                else:
                    emit_count = 1

                frame = env.render()
                if frame is not None:
                    pov_frame = (
                        env.render_pov(pip_size[0], pip_size[1])
                        if pip_size is not None
                        else None
                    )
                    if show_overlay or torque_hud or pov_frame is not None:
                        hud_entries = (
                            sample_torque_hud(env.data, joint_bindings, servo=servo_spec)
                            if torque_hud
                            else None
                        )
                        frame = draw_video_overlay(
                            frame,
                            title=title if show_overlay else None,
                            caption=caption if show_overlay else None,
                            badge=f"{final_dist:+.2f}m" if show_overlay else None,
                            torque_hud=hud_entries,
                            torque_hud_title=hud_title,
                            pov_frame=pov_frame,
                            pov_label=pov_label,
                        )
                    for _ in range(emit_count):
                        writer.append_data(frame)
                        frames_written += 1

                if terminated or truncated:
                    break
    finally:
        env.close()

    if is_gif:
        print(
            f"[ItWalks] Rendered {frames_written} GIF frames ({gif_fps} fps, width={resolved_gif_width}px) "
            f"-> {out} (distance: {final_dist:+.2f}m)"
        )
    else:
        print(
            f"[ItWalks] Rendered {frames_written} frames -> {out} "
            f"(distance: {final_dist:+.2f}m)"
        )
    return out


def _ensure_mjpython_on_macos() -> None:
    """On macOS, transparently re-exec under `mjpython` with Python's LIBDIR set.

    Fixes both MuJoCo's macOS Cocoa main-thread requirement and `uv` standalone Python's
    `@rpath/libpython*.dylib` loading inside `MuJoCo_(mjpython).app`.
    """
    if platform.system() != "Darwin":
        return
    import mujoco.viewer

    if getattr(mujoco.viewer, "_MJPYTHON", None) is not None:
        return
    if os.environ.get("ITWALKS_IN_MJPYTHON") == "1":
        return

    mjpython_bin = Path(sys.executable).parent / "mjpython"
    if not mjpython_bin.is_file():
        return

    env = os.environ.copy()
    env["ITWALKS_IN_MJPYTHON"] = "1"
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir:
        existing = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        env["DYLD_FALLBACK_LIBRARY_PATH"] = f"{libdir}:{existing}" if existing else libdir

    os.execve(str(mjpython_bin), [str(mjpython_bin), "-m", "itwalks.cli", *sys.argv[1:]], env)


def evaluate_interactive(
    object_name: str,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path = "checkpoints",
    steps: int = 1000,
    random_policy: bool = False,
    stochastic: bool = False,
    seed: int = 0,
    domain_randomization: bool = False,
    action: str | None = None,
) -> None:
    """Open the live interactive MuJoCo 3D viewer to watch a policy in real time."""
    _ensure_mjpython_on_macos()
    import mujoco.viewer

    spec = get_object_spec(object_name, action=action)
    agent = None
    obs_rms = None
    ckpt_meta: dict[str, Any] | None = None
    ckpt_path: Path | None = None
    obs_mode: ObsMode = spec.obs_mode
    phase_clock_hz = spec.phase_clock_hz
    if not random_policy:
        ckpt_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else default_checkpoint_path(spec.name, checkpoint_dir, action=spec.action)
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path}. "
                f"Train first with `itwalks train {format_cli_target(spec.name, spec.action)}` or pass `--random`."
            )
        agent, obs_rms, ckpt_meta = load_policy(ckpt_path, device="cpu")
        obs_mode = validate_obs_mode(str(ckpt_meta.get("obs_mode", "full")))
        phase_clock_hz = resolve_checkpoint_phase_clock_hz(ckpt_meta)

    env = ItWalksEnv(
        spec,
        obs_mode=obs_mode,
        phase_clock_hz=phase_clock_hz,
        domain_randomization=domain_randomization,
    )
    if ckpt_meta is not None:
        warn_on_ctrlrange_drift(
            ckpt_meta,
            extract_ctrlrange(env.obj_slice),
            object_name=spec.name,
            checkpoint_path=ckpt_path,
            actuator_labels=extract_actuator_labels(env.model, env.obj_slice),
            stacklevel=2,
        )
    obs, _ = env.reset(seed=seed)

    try:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.distance = spec.camera_distance
            viewer.cam.azimuth = 115.0
            viewer.cam.elevation = spec.camera_elevation

            for step in range(steps):
                if not viewer.is_running():
                    break
                t0 = time.time()
                if agent is not None and obs_rms is not None:
                    action = select_policy_action(agent, obs_rms, obs, stochastic=stochastic)
                else:
                    t = step * env.dt
                    phases = np.arange(env.act_dim, dtype=np.float32) * 1.1
                    action = np.sin(4.0 * t + phases).astype(np.float32)

                obs, _, terminated, truncated, _info = env.step(action)
                pos = env._root_pos()
                viewer.cam.lookat[:] = [pos[0], pos[1], max(0.2, pos[2] + 0.1)]
                viewer.sync()

                sleep_dt = env.dt - (time.time() - t0)
                if sleep_dt > 0:
                    time.sleep(sleep_dt)

                if terminated or truncated:
                    obs, _ = env.reset(seed=seed)
    except RuntimeError as exc:
        if platform.system() == "Darwin" and "mjpython" in str(exc).lower():
            raise RuntimeError(
                "On macOS, MuJoCo's interactive viewer must be launched with `mjpython`:\n"
                f"  uv run mjpython -m itwalks.cli eval {spec.name}\n"
                f"Or export an MP4 directly with: `uv run itwalks render {spec.name}`"
            ) from exc
        raise
    finally:
        env.close()
