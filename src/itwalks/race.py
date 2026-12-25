"""Multi-object group race runner: pit trained weird-walking objects against each other!"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from itwalks.env import RESET_SETTLE_SUBSTEPS
from itwalks.ppo import (
    ActorCritic,
    RunningMeanStd,
    default_checkpoint_path,
    load_policy,
    resolve_checkpoint_phase_clock_hz,
    select_policy_action,
    warn_on_ctrlrange_drift,
)
from itwalks.registry import ObsMode, get_object_spec, validate_obs_mode
from itwalks.render import draw_video_overlay
from itwalks.scene_builder import (
    build_race_model,
    compute_object_observation,
    extract_actuator_labels,
    extract_ctrlrange,
    map_normalized_action,
    set_neutral_actuator_ctrl,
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
    title: str | None = None,
    subtitle: str | None = None,
    show_overlay: bool = True,
    allow_untrained: bool = False,
    stochastic: bool = False,
) -> list[RaceResult]:
    """Run multiple objects side-by-side in one MuJoCo race arena and optionally export MP4."""
    specs = [get_object_spec(name) for name in object_names]
    model, slices = build_race_model(specs, lane_spacing=lane_spacing, chaotic=chaotic)
    data = mujoco.MjData(model)

    # Load each racer's CleanRL PPO policy (and its trained obs_mode & phase_clock_hz).
    policies: list[tuple[ActorCritic | None, RunningMeanStd | None]] = []
    policy_obs_modes: list[ObsMode] = []
    policy_phase_clocks: list[tuple[float, float]] = []
    for spec, obj_slice in zip(specs, slices, strict=True):
        ckpt = default_checkpoint_path(spec.name, checkpoint_dir)
        if ckpt.is_file():
            agent, rms, ckpt_meta = load_policy(ckpt, device="cpu")
            warn_on_ctrlrange_drift(
                ckpt_meta,
                extract_ctrlrange(obj_slice),
                object_name=spec.name,
                checkpoint_path=ckpt,
                actuator_labels=extract_actuator_labels(model, obj_slice),
                stacklevel=2,
            )
            policies.append((agent, rms))
            policy_obs_modes.append(
                validate_obs_mode(str(ckpt_meta.get("obs_mode", "full")))
            )
            policy_phase_clocks.append(resolve_checkpoint_phase_clock_hz(ckpt_meta))
        elif allow_untrained:
            policies.append((None, None))
            policy_obs_modes.append(spec.obs_mode)
            policy_phase_clocks.append(spec.phase_clock_hz)
        else:
            raise FileNotFoundError(
                f"No trained checkpoint found for '{spec.name}' at {ckpt}. "
                f"Run `itwalks train {spec.name}` first, or pass `--allow-untrained` for a physics preview."
            )

    # Reset and let objects settle cleanly on the starting line with neutral position targets.
    mujoco.mj_resetData(model, data)
    for obj_slice in slices:
        set_neutral_actuator_ctrl(model, data, obj_slice)
    mujoco.mj_forward(model, data)
    for _ in range(RESET_SETTLE_SUBSTEPS):
        mujoco.mj_step(model, data)
    data.time = 0.0
    mujoco.mj_forward(model, data)

    start_xs = [float(data.subtree_com[s.root_body_id][0]) for s in slices]
    prev_actions = [np.zeros(len(s.actuator_ids), dtype=np.float32) for s in slices]

    # Honor each object's configured spec.frame_skip while stepping the shared physics arena.
    racer_frame_skips = [max(1, int(s.spec.frame_skip)) for s in slices]
    unique_skips = set(racer_frame_skips)
    if len(unique_skips) == 1:
        tick_substeps = next(iter(unique_skips))
    else:
        tick_substeps = max(1, round(1.0 / (fps * float(model.opt.timestep))))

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
        substep_idx = 0
        for _step in range(steps):
            for _ in range(tick_substeps):
                for idx, (obj_slice, (agent, rms)) in enumerate(zip(slices, policies)):
                    if substep_idx % racer_frame_skips[idx] != 0:
                        continue
                    obs = compute_object_observation(
                        model,
                        data,
                        obj_slice,
                        prev_actions[idx],
                        obs_mode=policy_obs_modes[idx],
                        phase_clock_hz=policy_phase_clocks[idx],
                    )
                    if agent is not None and rms is not None:
                        action = select_policy_action(agent, rms, obs, stochastic=stochastic)
                    else:
                        t = float(data.time)
                        phases = np.arange(len(obj_slice.actuator_ids), dtype=np.float32) * 1.2 + idx
                        action = np.sin(4.2 * t + phases).astype(np.float32)

                    prev_actions[idx] = action.astype(np.float32)
                    data.ctrl[obj_slice.actuator_ids] = map_normalized_action(obj_slice, action)

                mujoco.mj_step(model, data)
                substep_idx += 1

            if renderer is not None and writer is not None:
                xs = np.array(
                    [
                        float(data.subtree_com[s.root_body_id][0]) - start_xs[i]
                        for i, s in enumerate(slices)
                    ]
                )
                ys = np.array([float(data.subtree_com[s.root_body_id][1]) for s in slices])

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
            distance_x=float(data.subtree_com[s.root_body_id][0]) - start_xs[i],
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
