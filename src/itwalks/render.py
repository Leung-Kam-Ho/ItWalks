"""Offscreen video renderer, caption overlays, and interactive viewer for ItWalks."""

from __future__ import annotations

import os
import platform
import sys
import sysconfig
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from itwalks.env import ItWalksEnv
from itwalks.ppo import (
    default_checkpoint_path,
    load_policy,
    resolve_checkpoint_phase_clock_hz,
    select_policy_action,
)
from itwalks.registry import ObsMode, get_object_spec, validate_obs_mode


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


def draw_video_overlay(
    frame: np.ndarray,
    title: str | None = None,
    caption: str | None = None,
    badge: str | None = None,
    leaderboard: list[tuple[str, float]] | None = None,
) -> np.ndarray:
    """Draw clean Threads-video-inspired title, subtitle caption, and optional HUD."""
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    title_bottom = 20
    if title:
        title_font = _load_font(max(22, h // 21), bold=True)
        bbox = draw.textbbox((0, 0), title, font=title_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (w - tw) // 2
        ty = int(h * 0.035)
        pad_x, pad_y = 22, 10
        draw.rounded_rectangle(
            [tx - pad_x, ty - pad_y, tx + tw + pad_x, ty + th + pad_y],
            radius=14,
            fill=(10, 18, 34, 165),
        )
        draw.text((tx, ty), title, font=title_font, fill=(248, 250, 255, 255))
        title_bottom = ty + th + pad_y + 14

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

        draw.rounded_rectangle([box_x0, box_y0, box_x1, box_y1], radius=14, fill=(8, 14, 28, 175))
        cur_y = box_y0 + 12
        for (text, font, color), lw, lh in zip(rendered_lines, widths, heights):
            draw.text(((w - lw) // 2, cur_y), text, font=font, fill=color)
            cur_y += lh + line_gap

    if badge:
        badge_font = _load_font(max(16, h // 32), bold=True)
        bb = draw.textbbox((0, 0), badge, font=badge_font)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        bx, by = 22, 22
        draw.rounded_rectangle(
            [bx - 12, by - 8, bx + bw + 12, by + bh + 8],
            radius=10,
            fill=(10, 18, 34, 170),
        )
        draw.text((bx, by), badge, font=badge_font, fill=(255, 198, 92, 255))

    if leaderboard:
        lb_font = _load_font(max(14, h // 38), bold=False)
        lb_bold = _load_font(max(15, h // 36), bold=True)
        rows = [("RACE STANDINGS", None)] + [(name, dist) for name, dist in leaderboard[:8]]
        row_h = max(20, h // 30)
        box_w = max(230, w // 5)
        box_h = len(rows) * row_h + 20
        x1 = w - 20
        x0 = x1 - box_w
        y0 = max(20, title_bottom)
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
) -> Path:
    """Roll out a single object and save an MP4 video with optional caption overlays."""
    spec = get_object_spec(object_name)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    agent = None
    obs_rms = None
    obs_mode: ObsMode = spec.obs_mode
    phase_clock_hz = spec.phase_clock_hz
    if not random_policy:
        ckpt_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else default_checkpoint_path(spec.name, checkpoint_dir)
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path}. "
                f"Train first with `itwalks train {spec.name}` or pass `--random` to preview physics."
            )
        agent, obs_rms, ckpt_meta = load_policy(ckpt_path, device="cpu")
        obs_mode = validate_obs_mode(str(ckpt_meta.get("obs_mode", "full")))
        phase_clock_hz = resolve_checkpoint_phase_clock_hz(ckpt_meta)

    env = ItWalksEnv(
        spec,
        render_mode="rgb_array",
        render_width=width,
        render_height=height,
        obs_mode=obs_mode,
        phase_clock_hz=phase_clock_hz,
        domain_randomization=domain_randomization,
    )
    env.max_steps = max(env.max_steps, steps)
    obs, info = env.reset(seed=seed)

    frames_written = 0
    final_dist = 0.0
    try:
        with imageio.get_writer(out, fps=fps, codec="libx264", quality=8) as writer:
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

                frame = env.render()
                if frame is not None:
                    if show_overlay:
                        frame = draw_video_overlay(
                            frame,
                            title=title,
                            caption=caption,
                            badge=f"{final_dist:+.2f}m",
                        )
                    writer.append_data(frame)
                    frames_written += 1

                if terminated or truncated:
                    break
    finally:
        env.close()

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
) -> None:
    """Open the live interactive MuJoCo 3D viewer to watch a policy in real time."""
    _ensure_mjpython_on_macos()
    import mujoco.viewer

    spec = get_object_spec(object_name)
    agent = None
    obs_rms = None
    obs_mode: ObsMode = spec.obs_mode
    phase_clock_hz = spec.phase_clock_hz
    if not random_policy:
        ckpt_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else default_checkpoint_path(spec.name, checkpoint_dir)
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path}. "
                f"Train first with `itwalks train {spec.name}` or pass `--random`."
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
