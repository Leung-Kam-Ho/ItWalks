"""Multi-object group race runner: pit trained weird-walking objects against each other!"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

from itwalks.ppo import ActorCritic, RunningMeanStd, default_checkpoint_path, load_policy
from itwalks.registry import get_object_spec
from itwalks.render import draw_video_overlay
from itwalks.scene_builder import (
    build_race_model,
    compute_object_observation,
    map_normalized_action,
)


@dataclass
class RaceResult:
    name: str
    display_name: str
    distance_x: float
    trained: bool


def run_race(
    object_names: list[str],
    output_path: str | Path | None = "renders/race.mp4",
    checkpoint_dir: str | Path = "checkpoints",
    steps: int = 500,
    fps: int = 50,
    lane_spacing: float = 1.6,
    chaotic: bool = False,
    width: int = 1280,
    height: int = 720,
    title: str | None = "Making non-walking objects walk (weirdly)",
    subtitle: str | None = (
        "Trained with reinforcement learning.\n"
        "Each object can only use its own hinges, drawers and motors."
    ),
    show_overlay: bool = True,
    allow_untrained: bool = False,
) -> list[RaceResult]:
    """Run multiple objects side-by-side in one MuJoCo race arena and optionally export MP4."""
    specs = [get_object_spec(name) for name in object_names]
    model, slices = build_race_model(specs, lane_spacing=lane_spacing, chaotic=chaotic)
    data = mujoco.MjData(model)

    # Load each racer's CleanRL PPO policy.
    policies: list[tuple[ActorCritic | None, RunningMeanStd | None]] = []
    for spec in specs:
        ckpt = default_checkpoint_path(spec.name, checkpoint_dir)
        if ckpt.is_file():
            agent, rms, _ = load_policy(ckpt, device="cpu")
            policies.append((agent, rms))
        elif allow_untrained:
            policies.append((None, None))
        else:
            raise FileNotFoundError(
                f"No trained checkpoint found for '{spec.name}' at {ckpt}. "
                f"Run `itwalks train {spec.name}` first, or pass `--allow-untrained` for a physics preview."
            )

    # Reset and let objects settle briefly on the starting line.
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    for _ in range(10):
        mujoco.mj_step(model, data)

    start_xs = [float(data.qpos[s.root_qpos_adr]) for s in slices]
    prev_actions = [np.zeros(len(s.actuator_ids), dtype=np.float32) for s in slices]

    # Use consistent control step across racers (5 substeps = 50 Hz at dt=0.004).
    frame_skip = 5
    dt_ctrl = float(model.opt.timestep) * frame_skip

    renderer: mujoco.Renderer | None = None
    writer = None
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.azimuth = 128.0
    camera.elevation = -24.0
    camera.distance = max(3.6, len(specs) * lane_spacing * 0.95)
    camera.lookat[:] = [0.4, 0.0, 0.3]

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=height, width=width)
        writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=8)

    try:
        for step in range(steps):
            for idx, (obj_slice, (agent, rms)) in enumerate(zip(slices, policies)):
                obs = compute_object_observation(model, data, obj_slice, prev_actions[idx])
                if agent is not None and rms is not None:
                    norm_obs = torch.tensor(rms.normalize(obs), dtype=torch.float32).unsqueeze(0)
                    action = agent.get_deterministic_action(norm_obs).squeeze(0).numpy()
                else:
                    t = step * dt_ctrl
                    phases = np.arange(len(obj_slice.actuator_ids), dtype=np.float32) * 1.2 + idx
                    action = np.sin(4.2 * t + phases).astype(np.float32)

                prev_actions[idx] = action.astype(np.float32)
                data.ctrl[obj_slice.actuator_ids] = map_normalized_action(obj_slice, action)

            for _ in range(frame_skip):
                mujoco.mj_step(model, data)

            if renderer is not None and writer is not None:
                xs = np.array(
                    [float(data.qpos[s.root_qpos_adr]) - start_xs[i] for i, s in enumerate(slices)]
                )
                ys = np.array([float(data.qpos[s.root_qpos_adr + 1]) for s in slices])

                # Smoothly track the race pack center & widen slightly if racers spread out.
                x_center = float(np.clip(np.mean(xs), -5.0, 60.0))
                y_center = float(np.mean(ys))
                x_spread = float(np.max(xs) - np.min(xs))
                y_spread = float(np.max(ys) - np.min(ys))
                desired_dist = max(3.4, 1.05 * max(y_spread + 1.8, x_spread + 2.0))

                camera.lookat[:] = 0.90 * camera.lookat + 0.10 * np.array([x_center, y_center, 0.28])
                camera.distance = 0.92 * camera.distance + 0.08 * min(14.0, desired_dist)

                renderer.update_scene(data, camera=camera)
                frame = renderer.render()

                if show_overlay:
                    standings = sorted(
                        [(s.spec.display_name, float(xs[i])) for i, s in enumerate(slices)],
                        key=lambda kv: kv[1],
                        reverse=True,
                    )
                    frame = draw_video_overlay(
                        frame,
                        title=title,
                        caption=subtitle,
                        leaderboard=standings,
                    )
                writer.append_data(frame)
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    results = [
        RaceResult(
            name=s.spec.name,
            display_name=s.spec.display_name,
            distance_x=float(data.qpos[s.root_qpos_adr]) - start_xs[i],
            trained=policies[i][0] is not None,
        )
        for i, s in enumerate(slices)
    ]
    results.sort(key=lambda r: r.distance_x, reverse=True)

    print("\n=== ItWalks Race Results ===")
    for rank, res in enumerate(results, start=1):
        tag = "trained" if res.trained else "untrained"
        print(f"  {rank}. {res.display_name:<18s} {res.distance_x:+6.2f}m  ({tag})")
    if output_path is not None:
        print(f"\nSaved race video -> {output_path}")

    return results
