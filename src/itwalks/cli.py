"""Command-line interface for ItWalks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import torch
import typer

from itwalks.bench import benchmark_object, format_benchmark_report
from itwalks.blob_generator import save_random_blob
from itwalks.collision_audit import (
    DEFAULT_SAMPLE_EVERY,
    DEFAULT_TOLERANCE_MM,
    DEFAULT_TOP_PAIRS,
    check_collision,
    format_collision_audit_report,
)
from itwalks.export import export_bundle, export_policy
from itwalks.playground import (
    DEFAULT_PLAYGROUND_FPS,
    DEFAULT_PLAYGROUND_HEIGHT,
    DEFAULT_PLAYGROUND_HOST,
    DEFAULT_PLAYGROUND_PORT,
    DEFAULT_PLAYGROUND_WIDTH,
    parse_policy_overrides,
    run_playground,
)
from itwalks.ppo import (
    PPOConfig,
    default_checkpoint_path,
    resolve_object_ppo_defaults,
    train_ppo,
)
from itwalks.race import run_race
from itwalks.registry import (
    ObsMode,
    get_object_spec,
    get_objects_dir,
    list_object_actions,
    list_objects,
    validate_action_name,
)
from itwalks.render import (
    DEFAULT_GIF_FPS,
    DEFAULT_POV_AXIS,
    evaluate_interactive,
    render_object_video,
)
from itwalks.step_export import (
    DEFAULT_SCALE_MM,
    GeometrySource,
    export_urdf_to_step,
    parse_joint_overrides,
)
from itwalks.urdf_inspect import (
    DEFAULT_FILAMENT_DENSITY_G_CM3,
    DEFAULT_INFILL,
    DEFAULT_NOZZLE_MM,
    DEFAULT_STEEL_DENSITY_THRESHOLD_G_CM3,
    format_urdf_inspect_report,
    inspect_urdf,
)
from itwalks.urdf_loader import parse_joint_offsets, scaffold_urdf_object

app = typer.Typer(
    name="itwalks",
    help="Make non-walking objects walk (weirdly) with MuJoCo, URDF/MJCF, and CleanRL PPO.",
    no_args_is_help=True,
)


@app.command("list")
def list_cmd(
    checkpoint_dir: Path = typer.Option(Path("checkpoints"), help="Checkpoint root directory."),
) -> None:
    """List all available objects and their training status."""
    specs = list_objects()
    if not specs:
        typer.echo("No objects found in objects/.")
        raise typer.Exit(code=1)

    typer.echo(f"{'OBJECT':<18} {'FMT':<6} {'STATUS':<18} {'CAPTION'}")
    typer.echo("-" * 78)
    for spec in specs:
        ckpt = default_checkpoint_path(spec.name, checkpoint_dir)
        if ckpt.is_file():
            meta = torch.load(ckpt, map_location="cpu", weights_only=False)
            dist = float(meta.get("mean_distance", 0.0))
            status = f"trained ({dist:+.2f}m)"
        else:
            status = "untrained"
        typer.echo(f"{spec.name:<18} {spec.format:<6} {status:<18} {spec.caption}")
        for action_name in list_object_actions(spec.name):
            action_spec = get_object_spec(spec.name, action=action_name)
            action_ckpt = default_checkpoint_path(spec.name, checkpoint_dir, action=action_name)
            if action_ckpt.is_file():
                action_meta = torch.load(action_ckpt, map_location="cpu", weights_only=False)
                action_dist = float(action_meta.get("mean_distance", 0.0))
                action_status = f"trained ({action_dist:+.2f}m)"
            else:
                action_status = "untrained"
            action_label = f"  └─ {action_name}"
            typer.echo(f"{action_label:<18} {'action':<6} {action_status:<18} {action_spec.caption}")
    typer.echo("\nTip: You can also train any procedural blob on the fly, e.g. `random_blob_4`.")


@app.command("train")
def train_cmd(
    object_name: str = typer.Argument(..., help="Object name (e.g. laptop, 3d_printer, random_blob_4)."),
    action: str | None = typer.Option(
        None,
        "--action",
        help="Optional named action under objects/<object>/actions/<action>/ (e.g. hop, wave).",
    ),
    steps: int | None = typer.Option(None, help="Total training timesteps (defaults to object's default_steps)."),
    envs: int | None = typer.Option(
        None,
        min=1,
        help="Number of parallel MuJoCo environments (defaults to object's default_envs or 8).",
    ),
    rollout_steps: int = typer.Option(128, min=16, help="Rollout steps per env per PPO iteration."),
    lr: float = typer.Option(3e-4, help="Initial Adam learning rate."),
    gamma: float = typer.Option(0.99, help="Discount factor for future rewards."),
    ent_coef: float = typer.Option(0.0, help="Entropy bonus coefficient for exploration."),
    hidden_dim: int | None = typer.Option(
        None,
        min=1,
        help="MLP hidden width for actor & critic (defaults to object's default_hidden_dim or 64).",
    ),
    seed: int = typer.Option(42, help="Random seed."),
    device: str = typer.Option("cpu", help="PyTorch device ('cpu', 'mps', or 'cuda')."),
    checkpoint_dir: str = typer.Option("checkpoints", help="Where to save .pt checkpoints."),
    checkpoint_metric: Literal["return", "distance"] = typer.Option(
        "return",
        "--checkpoint-metric",
        help="Metric used to select best.pt ('return' or 'distance').",
    ),
    obs_mode: ObsMode | None = typer.Option(
        None,
        "--obs-mode",
        help="Observation mode ('full', 'imu', or 'servo_only'; defaults to object.yaml).",
    ),
    eval_interval: int = typer.Option(
        25,
        "--eval-interval",
        min=0,
        help="Run deterministic evaluation every N iterations to select best.pt (0 disables).",
    ),
    eval_seeds: int = typer.Option(
        3,
        "--eval-seeds",
        min=1,
        help="Number of fixed seeds used per deterministic evaluation.",
    ),
    domain_randomization: bool = typer.Option(
        True,
        "--domain-randomization/--no-domain-randomization",
        help="Enable object.yaml domain_randomization during training (if configured).",
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Continue fine-tuning from existing best.pt/latest.pt checkpoint."
    ),
    reset_best: bool = typer.Option(
        False,
        "--reset-best",
        help="Reset best_metric to -inf when resuming (useful after editing reward.py).",
    ),
    init_from: Path | None = typer.Option(
        None,
        "--init-from",
        help="Warm-start policy weights & obs_rms from any compatible .pt checkpoint (resets best_metric).",
    ),
) -> None:
    """Train an object to walk using CleanRL-style PPO."""
    spec = get_object_spec(object_name, action=action)
    resolved_steps, resolved_envs, resolved_hidden_dim = resolve_object_ppo_defaults(
        spec,
        steps=steps,
        envs=envs,
        hidden_dim=hidden_dim,
    )
    cfg = PPOConfig(
        total_timesteps=resolved_steps,
        num_envs=resolved_envs,
        num_steps=rollout_steps,
        learning_rate=lr,
        gamma=gamma,
        ent_coef=ent_coef,
        hidden_dim=resolved_hidden_dim,
        seed=seed,
        device=device,
        checkpoint_dir=checkpoint_dir,
        checkpoint_metric=checkpoint_metric,
        action=spec.action,
        obs_mode=obs_mode,
        eval_interval=eval_interval,
        eval_seeds=eval_seeds,
        domain_randomization=domain_randomization,
        resume=resume,
        reset_best=reset_best,
        init_from=str(init_from) if init_from is not None else None,
    )
    train_ppo(object_name, config=cfg)


@app.command("eval")
def eval_cmd(
    object_name: str = typer.Argument(..., help="Object name to watch in the live MuJoCo viewer."),
    action: str | None = typer.Option(
        None,
        "--action",
        help="Optional named action under objects/<object>/actions/<action>/.",
    ),
    checkpoint: Path | None = typer.Option(None, help="Explicit path to a .pt checkpoint."),
    checkpoint_dir: Path = typer.Option(Path("checkpoints"), help="Checkpoint root directory."),
    steps: int = typer.Option(1000, help="Number of control steps to play."),
    random: bool = typer.Option(False, "--random", help="Preview with smooth sinusoidal test motions."),
    stochastic: bool = typer.Option(
        False, "--stochastic", help="Sample actions from policy std instead of deterministic mean."
    ),
    seed: int = typer.Option(0, help="Reset seed."),
    domain_randomization: bool = typer.Option(
        False,
        "--domain-randomization",
        help="Enable object.yaml domain_randomization during evaluation (disabled by default).",
    ),
) -> None:
    """Watch a trained object live in the interactive 3D MuJoCo viewer."""
    evaluate_interactive(
        object_name=object_name,
        action=action,
        checkpoint_path=checkpoint,
        checkpoint_dir=checkpoint_dir,
        steps=steps,
        random_policy=random,
        stochastic=stochastic,
        seed=seed,
        domain_randomization=domain_randomization,
    )


@app.command("bench")
def bench_cmd(
    object_name: str = typer.Argument(
        ..., help="Object name to benchmark (e.g. laptop, desk_lamp, random_blob_4)."
    ),
    action: str | None = typer.Option(
        None,
        "--action",
        help="Optional named action under objects/<object>/actions/<action>/.",
    ),
    seeds: int = typer.Option(10, "--seeds", min=1, help="Number of evaluation seeds (0..seeds-1)."),
    steps: int | None = typer.Option(
        None,
        "--steps",
        min=1,
        help="Max control steps per episode (defaults to object's episode_steps).",
    ),
    checkpoint: Path | None = typer.Option(None, "--checkpoint", help="Explicit path to a .pt checkpoint."),
    checkpoint_dir: Path = typer.Option(
        Path("checkpoints"), "--checkpoint-dir", help="Checkpoint root directory."
    ),
    random: bool = typer.Option(
        False, "--random", help="Benchmark with smooth sinusoidal test motions (no checkpoint required)."
    ),
    stochastic: bool = typer.Option(
        False, "--stochastic", help="Sample actions from policy std instead of deterministic mean."
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON instead of the formatted table."
    ),
    domain_randomization: bool = typer.Option(
        False,
        "--domain-randomization",
        help="Enable object.yaml domain_randomization during benchmarking (disabled by default).",
    ),
    servo: str | None = typer.Option(
        None,
        "--servo",
        help="Real-servo preset for per-joint feasibility audit (st3215-7v4, st3215-12v, st3215-hs, xl430, mg996r, xm430).",
    ),
    stall_torque: float | None = typer.Option(
        None,
        "--stall-torque",
        help="Custom servo stall torque in N·m (or override the --servo preset).",
    ),
    no_load_rpm: float | None = typer.Option(
        None,
        "--no-load-rpm",
        help="Custom servo no-load speed in RPM (or override the --servo preset).",
    ),
    continuous_ratio: float = typer.Option(
        0.30,
        "--continuous-ratio",
        help="Continuous thermal torque limit as a fraction of stall torque (default: 0.30).",
    ),
    csv_path: Path | None = typer.Option(
        None,
        "--csv",
        help="Export per-step joint telemetry (seed, step, time, joint, pos, vel, torque, power, saturated) to CSV.",
    ),
    plot_path: Path | None = typer.Option(
        None,
        "--plot",
        help="Save a multi-panel PNG of per-joint torque-speed envelopes and torque-vs-time waveforms.",
    ),
    sim2real: bool = typer.Option(
        False,
        "--sim2real",
        help=(
            "Run the sim-to-real deployment stress matrix (nominal vs. ±15% mass, "
            "0.6x/1.0x/1.4x friction, 1–2 step latency, 0.02–0.05 IMU noise, and combined stress)."
        ),
    ),
) -> None:
    """Run headless multi-seed benchmark, servo telemetry, and stability audit."""
    result = benchmark_object(
        object_name=object_name,
        action=action,
        seeds=seeds,
        steps=steps,
        checkpoint_path=checkpoint,
        checkpoint_dir=checkpoint_dir,
        random_policy=random,
        stochastic=stochastic,
        domain_randomization=domain_randomization,
        servo=servo,
        stall_torque=stall_torque,
        no_load_rpm=no_load_rpm,
        continuous_ratio=continuous_ratio,
        csv_path=csv_path,
        plot_path=plot_path,
        sim2real=sim2real,
    )
    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    else:
        typer.echo(format_benchmark_report(result))


@app.command("render")
def render_cmd(
    object_name: str = typer.Argument(..., help="Object name to render."),
    action: str | None = typer.Option(
        None,
        "--action",
        help="Optional named action under objects/<object>/actions/<action>/.",
    ),
    out: Path | None = typer.Option(
        None,
        help="Output video path (.mp4 or .gif; default: renders/<object>[_<action>].mp4).",
    ),
    checkpoint: Path | None = typer.Option(None, help="Explicit path to a .pt checkpoint."),
    checkpoint_dir: Path = typer.Option(Path("checkpoints"), help="Checkpoint root directory."),
    steps: int = typer.Option(400, help="Number of control steps (50 steps = 1 second)."),
    width: int = typer.Option(1280, help="Video width in pixels."),
    height: int = typer.Option(720, help="Video height in pixels."),
    title: str | None = typer.Option(None, help="Optional top title banner."),
    caption: str | None = typer.Option(None, help="Optional custom bottom caption."),
    no_overlay: bool = typer.Option(False, "--no-overlay", help="Disable all text overlays."),
    random: bool = typer.Option(False, "--random", help="Render physics preview without a trained checkpoint."),
    stochastic: bool = typer.Option(
        False, "--stochastic", help="Sample actions from policy std instead of deterministic mean."
    ),
    seed: int = typer.Option(0, help="Reset seed."),
    domain_randomization: bool = typer.Option(
        False,
        "--domain-randomization",
        help="Enable object.yaml domain_randomization during rendering (disabled by default).",
    ),
    torque_hud: bool = typer.Option(
        False,
        "--torque-hud",
        help="Draw live per-joint torque utilization bars on the rendered video.",
    ),
    servo: str | None = typer.Option(
        None,
        "--servo",
        help="Servo preset for the --torque-hud scale (st3215-7v4, st3215-12v, st3215-hs, xl430, mg996r, xm430).",
    ),
    stall_torque: float | None = typer.Option(
        None,
        "--stall-torque",
        help="Custom stall torque reference in N·m for the --torque-hud scale.",
    ),
    gif_fps: int = typer.Option(
        DEFAULT_GIF_FPS,
        "--gif-fps",
        min=1,
        help="Target frame rate when exporting a .gif (default: 20).",
    ),
    gif_width: int | None = typer.Option(
        None,
        "--gif-width",
        min=1,
        help="Target width in pixels when exporting a .gif (default: min(width, 640), preserving aspect ratio).",
    ),
    pov: str | None = typer.Option(
        None,
        "--pov",
        help="Attach a virtual onboard camera to this body/link and composite a picture-in-picture inset (e.g. cone_shade_1).",
    ),
    pov_axis: str = typer.Option(
        DEFAULT_POV_AXIS,
        "--pov-axis",
        help="Local viewing axis of the --pov body (+x, -x, +y, -y, +z, -z, or 'x,y,z' vector; default: +x).",
    ),
) -> None:
    """Render an MP4 or optimized palette GIF of a single object walking."""
    try:
        validated_action = validate_action_name(action) if action is not None else None
        default_stem = f"{object_name}_{validated_action}" if validated_action is not None else object_name
        output_path = out if out is not None else Path("renders") / f"{default_stem}.mp4"
        render_object_video(
            object_name=object_name,
            action=validated_action,
            output_path=output_path,
            checkpoint_path=checkpoint,
            checkpoint_dir=checkpoint_dir,
            steps=steps,
            width=width,
            height=height,
            title=title,
            caption=caption,
            show_overlay=not no_overlay,
            random_policy=random,
            stochastic=stochastic,
            seed=seed,
            domain_randomization=domain_randomization,
            torque_hud=torque_hud,
            servo=servo,
            stall_torque=stall_torque,
            gif_fps=gif_fps,
            gif_width=gif_width,
            pov_body=pov,
            pov_axis=pov_axis,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("race")
def race_cmd(
    objects: list[str] = typer.Argument(
        ..., help="Two or more object names to race side-by-side (e.g. laptop 3d_printer office_chair)."
    ),
    out: Path = typer.Option(Path("renders/race.mp4"), help="Output race MP4 path."),
    checkpoint_dir: Path = typer.Option(Path("checkpoints"), help="Checkpoint root directory."),
    steps: int = typer.Option(500, help="Race duration in control steps (50 steps = 1 second)."),
    lane_spacing: float = typer.Option(1.6, help="Spacing in meters between adjacent lanes."),
    chaotic: bool = typer.Option(False, "--chaotic", help="Allow racers to collide with each other!"),
    width: int = typer.Option(1280, help="Video width in pixels."),
    height: int = typer.Option(720, help="Video height in pixels."),
    title: str | None = typer.Option(None, help="Optional top banner title."),
    subtitle: str | None = typer.Option(None, help="Optional bottom caption text."),
    no_overlay: bool = typer.Option(False, "--no-overlay", help="Disable title, caption, and leaderboard HUD."),
    allow_untrained: bool = typer.Option(
        False, "--allow-untrained", help="Allow previewing objects that haven't been trained yet."
    ),
    stochastic: bool = typer.Option(
        False, "--stochastic", help="Sample actions from policy std instead of deterministic mean."
    ),
) -> None:
    """Pit multiple trained objects against each other in one MuJoCo race arena."""
    run_race(
        object_names=objects,
        output_path=out,
        checkpoint_dir=checkpoint_dir,
        steps=steps,
        lane_spacing=lane_spacing,
        chaotic=chaotic,
        width=width,
        height=height,
        title=title,
        subtitle=subtitle,
        show_overlay=not no_overlay,
        allow_untrained=allow_untrained,
        stochastic=stochastic,
    )


@app.command("generate-blob")
def generate_blob_cmd(
    seed: int = typer.Option(4, help="Deterministic random seed (creates random_blob_<seed>)."),
    save: bool = typer.Option(True, "--save/--no-save", help="Save the generated blob into objects/."),
) -> None:
    """Generate a procedural weird articulated blob (`random_blob_<seed>`)."""
    if save:
        dest = save_random_blob(seed=seed, objects_dir=get_objects_dir())
        typer.echo(f"Saved procedural blob -> {dest}")
    else:
        typer.echo(f"You can use `random_blob_{seed}` directly in `itwalks train` / `render` / `race`!")


@app.command("export")
def export_cmd(
    object_name: str = typer.Argument(..., help="Object name to export (e.g. laptop, desk_lamp_st3215)."),
    action: str | None = typer.Option(
        None,
        "--action",
        help="Optional named action under objects/<object>/actions/<action>/.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Output directory (default: exports/<object>, exports/<object>/<action>, or exports/<object>_bundle with --bundle).",
    ),
    checkpoint: Path | None = typer.Option(None, help="Explicit path to a .pt checkpoint."),
    checkpoint_dir: Path = typer.Option(Path("checkpoints"), help="Checkpoint root directory."),
    bundle: bool = typer.Option(
        False,
        "--bundle",
        help="Export a standalone real-robot deployment project with all trained actions, playground UI, and IMU/servo bridges.",
    ),
    policies_only: bool = typer.Option(
        False,
        "--policies-only",
        help="With --bundle: only refresh policies/, model/, and manifest.json (preserve custom edits in app.py and runtime/).",
    ),
    git_init: bool = typer.Option(
        False,
        "--git-init",
        help="With --bundle: initialize a fresh Git repository with an initial commit in the exported directory.",
    ),
) -> None:
    """Export a trained policy (or standalone multi-action deployment bundle) to C99, JSON, and Python."""
    if bundle:
        if checkpoint is not None:
            typer.echo("Error: --checkpoint cannot be combined with --bundle (uses --checkpoint-dir).", err=True)
            raise typer.Exit(code=1)
        selected_actions = [action] if action is not None else None
        b_res = export_bundle(
            object_name=object_name,
            output_dir=out,
            checkpoint_dir=checkpoint_dir,
            actions=selected_actions,
            policies_only=policies_only,
            git_init=git_init,
        )
        mode_note = " (policies-only)" if b_res.policies_only else ""
        git_note = " + git init" if b_res.git_initialized else ""
        typer.echo(
            f"Exported standalone bundle{mode_note}{git_note} for {b_res.object_name} "
            f"({', '.join(b_res.actions)}) -> {b_res.output_dir}"
        )
        return

    result = export_policy(
        object_name=object_name,
        action=action,
        output_dir=out,
        checkpoint_path=checkpoint,
        checkpoint_dir=checkpoint_dir,
    )
    action_label = f" action={result.action}" if result.action is not None else ""
    typer.echo(f"Exported {result.object_name}{action_label} ({result.obs_mode}) -> {result.output_dir}")
    for file_path in result.files:
        typer.echo(f"  - {file_path.name}")


@app.command("export-step")
def export_step_cmd(
    target: str = typer.Argument(
        ...,
        help="Registered URDF object name (e.g. desk_lamp_st3215, laptop) or path to a .urdf file.",
    ),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="Output directory (default: exports/<name>/step)."
    ),
    geometry: GeometrySource = typer.Option(
        "visual",
        "--geometry",
        help="URDF geometry set to export ('visual' or 'collision').",
    ),
    scale: float = typer.Option(
        DEFAULT_SCALE_MM,
        "--scale",
        help="Linear scale from URDF coordinates to STEP millimeters (default: 1000.0 for meters -> mm).",
    ),
    fuse: bool = typer.Option(
        False,
        "--fuse/--no-fuse",
        help="Boolean-union touching sub-solids within each link into one solid.",
    ),
    links: bool = typer.Option(
        True,
        "--links/--no-links",
        help="Export individual <link>.step files in each link's local frame.",
    ),
    assembly: bool = typer.Option(
        True,
        "--assembly/--no-assembly",
        help="Export assembled <robot>_assembly.step in the kinematic pose.",
    ),
    joint: list[str] | None = typer.Option(
        None,
        "--joint",
        help="Joint pose override for the assembly as NAME=VALUE (rad or m); repeatable.",
    ),
) -> None:
    """Export analytic-primitive URDF links and assembly to CAD STEP files."""
    try:
        joint_positions = parse_joint_overrides(joint)
        result = export_urdf_to_step(
            target=target,
            output_dir=out,
            geometry=geometry,
            scale=scale,
            fuse_links=fuse,
            export_links=links,
            export_assembly=assembly,
            joint_positions=joint_positions,
        )
    except (FileNotFoundError, ImportError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Exported STEP ({result.geometry_source}, scale={result.scale:g} mm/unit) for "
        f"{result.source_name} -> {result.output_dir}"
    )
    for file_path in result.files:
        typer.echo(f"  - {file_path.name}")


@app.command("import-urdf")
def import_urdf_cmd(
    urdf_path: Path = typer.Argument(..., help="Path to an existing .urdf file."),
    name: str = typer.Option(..., "--name", "-n", help="Name for the new object folder in objects/."),
    joint_offset: list[str] | None = typer.Option(
        None,
        "--joint-offset",
        help="Bake a neutral pose offset (rad) into <joint><origin rpy> as NAME=RAD; repeatable.",
    ),
) -> None:
    """Import any standard URDF file into objects/<name>/ with a ready-to-train object.yaml."""
    try:
        offsets = parse_joint_offsets(joint_offset)
        dest = scaffold_urdf_object(
            urdf_path=urdf_path,
            name=name,
            objects_dir=get_objects_dir(),
            joint_offsets=offsets or None,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Imported URDF -> {dest}")
    typer.echo(f"Next: inspect {dest / 'object.yaml'} and run `itwalks train {name}`!")


@app.command("inspect-urdf")
def inspect_urdf_cmd(
    target: str = typer.Argument(
        ...,
        help="Registered URDF object name (e.g. real_desk_lamp, desk_lamp_st3215) or path to a .urdf file.",
    ),
    infill: float = typer.Option(
        DEFAULT_INFILL,
        "--infill",
        min=0.0,
        max=1.0,
        help="3D-print infill fraction in [0.0, 1.0] for slicer mass estimates (default: 0.15).",
    ),
    filament_density: float = typer.Option(
        DEFAULT_FILAMENT_DENSITY_G_CM3,
        "--filament-density",
        help="Solid filament density in g/cm³ for slicer mass estimates (default: 1.24 for PLA).",
    ),
    nozzle: float = typer.Option(
        DEFAULT_NOZZLE_MM,
        "--nozzle",
        help="Nozzle extrusion width in mm for 2–3 perimeter shell calculation (default: 0.40).",
    ),
    steel_threshold: float = typer.Option(
        DEFAULT_STEEL_DENSITY_THRESHOLD_G_CM3,
        "--steel-threshold",
        help="Inferred density threshold (g/cm³) above which links are flagged as suspicious steel-default parts.",
    ),
    imu_body: str | None = typer.Option(
        None,
        "--imu-body",
        help="Optional link name to audit as the IMU frame (defaults to object.yaml imu_body, auto-detected *imu* link, or URDF root).",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON instead of the formatted audit report.",
    ),
) -> None:
    """Run a pre-flight CAD audit: mass, STL density, 3D-print infill, joints, CoM, and IMU frame."""
    try:
        result = inspect_urdf(
            target=target,
            infill=infill,
            filament_density_g_cm3=filament_density,
            nozzle_mm=nozzle,
            steel_threshold_g_cm3=steel_threshold,
            imu_body=imu_body,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    else:
        typer.echo(format_urdf_inspect_report(result))


@app.command("check-collision")
def check_collision_cmd(
    target: str = typer.Argument(
        ...,
        help="Registered URDF object name (e.g. real_desk_lamp, desk_lamp_st3215) or path to a .urdf file.",
    ),
    action: str | None = typer.Option(
        None,
        "--action",
        help="Optional named action under objects/<object>/actions/<action>/.",
    ),
    checkpoint: Path | None = typer.Option(
        None, "--checkpoint", help="Explicit path to a .pt checkpoint."
    ),
    checkpoint_dir: Path = typer.Option(
        Path("checkpoints"), "--checkpoint-dir", help="Checkpoint root directory."
    ),
    steps: int | None = typer.Option(
        None,
        "--steps",
        min=1,
        help="Control steps per rollout seed (defaults to object's episode_steps).",
    ),
    seeds: int = typer.Option(
        1, "--seeds", min=1, help="Number of rollout seeds (0..seeds-1) to replay."
    ),
    sample_every: int = typer.Option(
        DEFAULT_SAMPLE_EVERY,
        "--sample-every",
        min=1,
        help="Evaluate every Nth control step during rollout (default: 2).",
    ),
    random: bool = typer.Option(
        False,
        "--random",
        help="Replay smooth sinusoidal test motions without requiring a trained checkpoint.",
    ),
    stochastic: bool = typer.Option(
        False,
        "--stochastic",
        help="Sample actions from policy std instead of deterministic mean.",
    ),
    domain_randomization: bool = typer.Option(
        False,
        "--domain-randomization",
        help="Enable object.yaml domain_randomization during rollout (disabled by default).",
    ),
    check_limits: bool = typer.Option(
        False,
        "--check-limits",
        help="Also audit extreme joint-limit corners (min/max combinations of limited joints).",
    ),
    no_rollout: bool = typer.Option(
        False,
        "--no-rollout",
        help="Skip policy rollout and audit static q=0 (plus --check-limits corners if set).",
    ),
    geometry: GeometrySource = typer.Option(
        "visual",
        "--geometry",
        help="URDF geometry set to audit ('visual' or 'collision').",
    ),
    top: int = typer.Option(
        DEFAULT_TOP_PAIRS,
        "--top",
        min=1,
        help="Number of closest non-mating part pairs to report in the clearance table.",
    ),
    tolerance: float = typer.Option(
        DEFAULT_TOLERANCE_MM,
        "--tolerance",
        min=0.0,
        help="Transversal triangle-triangle intersection tolerance in mm (default: 0.001).",
    ),
    min_clearance: float | None = typer.Option(
        None,
        "--min-clearance",
        min=0.0,
        help="Optional minimum required non-mating clearance in mm; exits non-zero if violated.",
    ),
    ignore_mating: bool = typer.Option(
        False,
        "--ignore-mating",
        help="Skip intersection checks on direct actuated joint parent-child link pairs.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON instead of the formatted collision/clearance report.",
    ),
) -> None:
    """Audit exact non-convex STL self-collisions and minimum clearances across a rollout."""
    try:
        result = check_collision(
            target=target,
            action=action,
            checkpoint_path=checkpoint,
            checkpoint_dir=checkpoint_dir,
            steps=steps,
            seeds=seeds,
            sample_every=sample_every,
            random_policy=random,
            stochastic=stochastic,
            domain_randomization=domain_randomization,
            check_limits=check_limits,
            no_rollout=no_rollout,
            geometry=geometry,
            top_pairs=top,
            tolerance_mm=tolerance,
            min_clearance_mm=min_clearance,
            ignore_mating=ignore_mating,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    else:
        typer.echo(format_collision_audit_report(result))

    if not result.ok:
        raise typer.Exit(code=1)


@app.command("playground")
def playground_cmd(
    object_name: str = typer.Argument(
        ..., help="Object name to open in the interactive web playground (e.g. real_desk_lamp)."
    ),
    checkpoint: Path | None = typer.Option(
        None,
        "--checkpoint",
        help="Explicit path to a .pt policy checkpoint (auto-loads checkpoints/<object>/best.pt if present).",
    ),
    checkpoint_dir: Path = typer.Option(
        Path("checkpoints"),
        "--checkpoint-dir",
        help="Root directory used to auto-discover <object>/best.pt and <object>/<action>/best.pt.",
    ),
    policy: list[str] | None = typer.Option(
        None,
        "--policy",
        help="Extra named .pt policy as NAME=PATH (repeatable, e.g. --policy wave=checkpoints/wave.pt).",
    ),
    stochastic: bool = typer.Option(
        False,
        "--stochastic",
        help="Sample actions from policy std instead of deterministic mean while holding to run.",
    ),
    host: str = typer.Option(
        DEFAULT_PLAYGROUND_HOST,
        "--host",
        help="Local interface to bind the playground web server.",
    ),
    port: int = typer.Option(
        DEFAULT_PLAYGROUND_PORT,
        "--port",
        min=0,
        max=65535,
        help="TCP port for the local web UI (0 picks a free ephemeral port).",
    ),
    width: int = typer.Option(
        DEFAULT_PLAYGROUND_WIDTH,
        "--width",
        min=64,
        help="Rendered viewport width in pixels.",
    ),
    height: int = typer.Option(
        DEFAULT_PLAYGROUND_HEIGHT,
        "--height",
        min=64,
        help="Rendered viewport height in pixels.",
    ),
    fps: int = typer.Option(
        DEFAULT_PLAYGROUND_FPS,
        "--fps",
        min=1,
        max=120,
        help="Target MJPEG stream frame rate.",
    ),
    servo: str | None = typer.Option(
        None,
        "--servo",
        help="Optional servo preset (e.g. st3215-hs, xl430) for live torque bar limits.",
    ),
    seed: int = typer.Option(0, "--seed", help="Initial reset seed."),
    open_browser: bool = typer.Option(
        True,
        "--open/--no-open",
        help="Automatically open the playground URL in your default browser.",
    ),
) -> None:
    """Launch an interactive web-based MuJoCo playground with dynamic joint sliders and multi-action hold-to-run policies."""
    try:
        extra_policies = parse_policy_overrides(policy) if policy else None
        run_playground(
            object_name=object_name,
            checkpoint_path=checkpoint,
            checkpoint_dir=checkpoint_dir,
            policies=extra_policies,
            stochastic=stochastic,
            host=host,
            port=port,
            width=width,
            height=height,
            fps=fps,
            servo=servo,
            seed=seed,
            open_browser=open_browser,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
