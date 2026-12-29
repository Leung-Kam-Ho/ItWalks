"""Policy export parity tests across PyTorch, pure Python, and C99."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from typer.testing import CliRunner

from itwalks.cli import app as cli_app
from itwalks.env import ItWalksEnv
from itwalks.export import export_policy
from itwalks.ppo import PPOConfig, load_policy, select_policy_action, train_ppo
from itwalks.race import run_race
from itwalks.scene_builder import map_normalized_action
from itwalks.urdf_loader import scaffold_urdf_object


@pytest.mark.parametrize("obs_mode", ["full", "imu", "servo_only"])
def test_train_resume_and_export_parity_python_and_c99(tmp_path: Path, obs_mode: str) -> None:
    """Train with obs_mode, export standalone bundle, and verify PyTorch == Python == C99."""
    ckpt_dir = tmp_path / "ckpts"
    cfg = PPOConfig(
        total_timesteps=128,
        num_envs=1,
        num_steps=64,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=5,
        checkpoint_dir=str(ckpt_dir),
        obs_mode=obs_mode,  # type: ignore[arg-type]
    )
    ckpt_path = train_ppo("laptop", config=cfg)
    agent, obs_rms, meta = load_policy(ckpt_path)
    assert meta["obs_mode"] == obs_mode

    # Resuming with obs_mode=None inherits checkpoint obs_mode; conflicting mode raises ValueError.
    train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=6,
            checkpoint_dir=str(ckpt_dir),
            resume=True,
        ),
    )
    other_mode = "imu" if obs_mode != "imu" else "servo_only"
    with pytest.raises(ValueError, match="obs_mode"):
        train_ppo(
            "laptop",
            config=PPOConfig(
                total_timesteps=64,
                num_envs=1,
                num_steps=64,
                num_minibatches=2,
                update_epochs=1,
                hidden_dim=16,
                seed=7,
                checkpoint_dir=str(ckpt_dir),
                obs_mode=other_mode,  # type: ignore[arg-type]
                resume=True,
            ),
        )

    # Race runner loads checkpoint and honors its saved obs_mode.
    race_results = run_race(["laptop"], output_path=None, checkpoint_dir=ckpt_dir, steps=3)
    assert len(race_results) == 1 and race_results[0].trained

    # Export via CLI command and verify generated artifacts.
    out_dir = tmp_path / f"export_{obs_mode}"
    runner = CliRunner()
    cli_res = runner.invoke(
        cli_app,
        ["export", "laptop", "--out", str(out_dir), "--checkpoint-dir", str(ckpt_dir)],
    )
    assert cli_res.exit_code == 0, cli_res.output
    for fname in ("policy.json", "policy.h", "policy.py", "policy_torch.py", "policy.pt", "README.md"):
        assert (out_dir / fname).is_file()
    readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "policy.pt" in readme_text
    assert "policy_torch.py" in readme_text

    # Verify standalone policy_torch.py has no itwalks/mujoco imports and runs with only policy.pt.
    torch_runner_src = (out_dir / "policy_torch.py").read_text(encoding="utf-8")
    assert "import itwalks" not in torch_runner_src
    assert "from itwalks" not in torch_runner_src
    assert "import mujoco" not in torch_runner_src
    isolated_torch_dir = tmp_path / f"isolated_torch_{obs_mode}"
    isolated_torch_dir.mkdir()
    shutil.copy2(out_dir / "policy_torch.py", isolated_torch_dir / "policy_torch.py")
    shutil.copy2(out_dir / "policy.pt", isolated_torch_dir / "policy.pt")

    torch_mod_spec = importlib.util.spec_from_file_location(
        f"exported_policy_torch_{obs_mode}", isolated_torch_dir / "policy_torch.py"
    )
    assert torch_mod_spec is not None and torch_mod_spec.loader is not None
    exported_torch_mod = importlib.util.module_from_spec(torch_mod_spec)
    torch_mod_spec.loader.exec_module(exported_torch_mod)
    torch_policy = exported_torch_mod.ItWalksTorchPolicy()
    assert torch_policy.obs_mode == obs_mode
    assert torch_policy.obs_dim == meta["obs_dim"]
    assert torch_policy.act_dim == meta["act_dim"]

    # Smoke-test policy_torch.py as a standalone CLI script.
    torch_cli_res = subprocess.run(
        [sys.executable, str(isolated_torch_dir / "policy_torch.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "(PyTorch)" in torch_cli_res.stdout

    payload = json.loads((out_dir / "policy.json").read_text(encoding="utf-8"))
    assert payload["obs_mode"] == obs_mode
    assert payload["imu_body"] is None
    assert payload["obs_dim"] == meta["obs_dim"]
    assert payload["act_dim"] == meta["act_dim"]
    assert payload["hidden_dim"] == 16
    assert '#define ITWALKS_IMU_BODY "root_body"' in (out_dir / "policy.h").read_text(encoding="utf-8")
    assert "root_body" in (out_dir / "README.md").read_text(encoding="utf-8")

    # Reload freshly exported checkpoint weights for exact parity comparison.
    agent, obs_rms, _ = load_policy(ckpt_path)

    # Load standalone policy.py dynamically (no ItWalks/PyTorch imports).
    mod_spec = importlib.util.spec_from_file_location(f"exported_policy_{obs_mode}", out_dir / "policy.py")
    assert mod_spec is not None and mod_spec.loader is not None
    exported_mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(exported_mod)
    py_policy = exported_mod.ItWalksPolicy(out_dir / "policy.json")

    env = ItWalksEnv("laptop", obs_mode=obs_mode)  # type: ignore[arg-type]
    try:
        env.reset(seed=3)
        dt = env.dt
        z_val = 0.25
        grav = [0.1, -0.05, -0.99]
        lin_vel = [0.3, -0.1, 0.02]
        ang_vel = [0.05, -0.2, 0.15]
        j_pos = [0.8]
        j_vel = [-1.4]

        # Multi-step parity across standalone policy.py, policy_torch.py, and select_policy_action.
        py_policy.reset()
        torch_policy.reset()
        prev_act = np.zeros(env.act_dim, dtype=np.float32)
        py_ctrls: list[list[float]] = []
        torch_ctrls: list[np.ndarray] = []
        for step_idx in range(3):
            t_sec = step_idx * dt
            obs_py = py_policy.build_obs(
                j_pos,
                j_vel,
                gravity_local=grav,
                ang_vel_local=ang_vel,
                z=z_val,
                lin_vel_local=lin_vel,
                prev_action=prev_act.tolist(),
                time_sec=t_sec,
            )
            obs_np = np.asarray(obs_py, dtype=np.float32)
            torch_act = select_policy_action(agent, obs_rms, obs_np, stochastic=False)
            py_act = np.asarray(py_policy.forward(obs_py), dtype=np.float32)
            pt_act = np.asarray(torch_policy.forward(obs_py), dtype=np.float32)
            assert np.allclose(py_act, torch_act, atol=1e-5)
            assert np.allclose(pt_act, torch_act, atol=1e-5)

            py_ctrl = py_policy.step(
                j_pos,
                j_vel,
                gravity_local=grav,
                ang_vel_local=ang_vel,
                z=z_val,
                lin_vel_local=lin_vel,
                dt=dt,
            )
            pt_ctrl = torch_policy.step(
                j_pos,
                j_vel,
                gravity_local=grav,
                ang_vel_local=ang_vel,
                z=z_val,
                lin_vel_local=lin_vel,
                dt=dt,
            )
            torch_ctrl = map_normalized_action(env.obj_slice, torch_act)
            assert np.allclose(py_ctrl, torch_ctrl, atol=1e-5)
            assert np.allclose(pt_ctrl, torch_ctrl, atol=1e-5)
            py_ctrls.append(py_ctrl)
            torch_ctrls.append(torch_ctrl)
            prev_act = torch_act
    finally:
        env.close()

    # Compile and execute generated C99 policy.h if a C compiler is installed.
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is not None:
        if obs_mode == "servo_only":
            c_step = "itwalks_policy_step(&st, jpos, jvel, dt, ctrl);"
        elif obs_mode == "imu":
            c_step = "itwalks_policy_step(&st, grav, avel, jpos, jvel, dt, ctrl);"
        else:
            c_step = "itwalks_policy_step(&st, 0.25f, grav, lvel, avel, jpos, jvel, dt, ctrl);"

        c_src = tmp_path / f"test_{obs_mode}.c"
        c_bin = tmp_path / f"test_{obs_mode}"
        c_src.write_text(
            f"""#include <stdio.h>
#include "policy.h"

int main(void) {{
    itwalks_policy_state_t st;
    itwalks_policy_reset(&st);
    const float grav[3] = {{0.1f, -0.05f, -0.99f}};
    const float lvel[3] = {{0.3f, -0.1f, 0.02f}};
    const float avel[3] = {{0.05f, -0.2f, 0.15f}};
    const float jpos[1] = {{0.8f}};
    const float jvel[1] = {{-1.4f}};
    const float dt = ITWALKS_CONTROL_DT;
    float ctrl[ITWALKS_ACT_DIM];
    (void)grav; (void)lvel; (void)avel;
    for (int k = 0; k < 3; ++k) {{
        {c_step}
        printf("%.8f\\n", ctrl[0]);
    }}
    return 0;
}}
""",
            encoding="utf-8",
        )
        compile_res = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", f"-I{out_dir}", str(c_src), "-lm", "-o", str(c_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"C99 compile failed:\n{compile_res.stderr}"
        run_res = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
        c_vals = [float(line.strip()) for line in run_res.stdout.strip().splitlines()]
        assert len(c_vals) == 3
        for c_val, torch_ctrl in zip(c_vals, torch_ctrls):
            assert c_val == pytest.approx(float(torch_ctrl[0]), abs=1e-4)

    # Also exercise export_policy() directly with explicit checkpoint path.
    direct_res = export_policy("laptop", output_dir=tmp_path / f"direct_{obs_mode}", checkpoint_path=ckpt_path)
    assert direct_res.obs_mode == obs_mode
    assert direct_res.fp32_bytes > 0


def test_imu_body_checkpoint_resume_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checkpoints persist imu_body, --resume rejects mismatches, and export emits IMU metadata."""
    objects_dir = tmp_path / "objects"
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="screen_imu_laptop", objects_dir=objects_dir)
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["imu_body"] = "screen_link"
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))

    ckpt_dir = tmp_path / "ckpts"
    train_cfg = PPOConfig(
        total_timesteps=128,
        num_envs=1,
        num_steps=64,
        num_minibatches=2,
        update_epochs=1,
        hidden_dim=16,
        seed=9,
        checkpoint_dir=str(ckpt_dir),
    )
    ckpt_path = train_ppo("screen_imu_laptop", config=train_cfg)
    _, _, meta = load_policy(ckpt_path)
    assert meta["imu_body"] == "screen_link"

    # Resuming with matching imu_body succeeds.
    train_ppo(
        "screen_imu_laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=10,
            checkpoint_dir=str(ckpt_dir),
            resume=True,
        ),
    )

    # Resuming with a different imu_body (another link or None) raises ValueError.
    for mismatched in ("base_link", None):
        bad_cfg = dict(raw_cfg)
        if mismatched is None:
            bad_cfg.pop("imu_body", None)
        else:
            bad_cfg["imu_body"] = mismatched
        cfg_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
        with pytest.raises(ValueError, match="imu_body"):
            train_ppo(
                "screen_imu_laptop",
                config=PPOConfig(
                    total_timesteps=64,
                    num_envs=1,
                    num_steps=64,
                    num_minibatches=2,
                    update_epochs=1,
                    hidden_dim=16,
                    seed=11,
                    checkpoint_dir=str(ckpt_dir),
                    resume=True,
                ),
            )

    # Restore matching imu_body and verify legacy checkpoints lacking "imu_body" still export & resume.
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    legacy_ckpt_dir = tmp_path / "legacy_ckpts"
    legacy_ckpt_path = legacy_ckpt_dir / "screen_imu_laptop" / "best.pt"
    legacy_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    legacy_state.pop("imu_body", None)
    torch.save(legacy_state, legacy_ckpt_path)

    legacy_export_dir = tmp_path / "export_legacy"
    export_policy("screen_imu_laptop", output_dir=legacy_export_dir, checkpoint_path=legacy_ckpt_path)
    legacy_payload = json.loads((legacy_export_dir / "policy.json").read_text(encoding="utf-8"))
    assert legacy_payload["imu_body"] == "screen_link"

    train_ppo(
        "screen_imu_laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=12,
            checkpoint_dir=str(legacy_ckpt_dir),
            resume=True,
        ),
    )

    # Verify exported policy.json, policy.h, and README.md from the current checkpoint.
    out_dir = tmp_path / "export_screen_imu"
    export_res = export_policy("screen_imu_laptop", output_dir=out_dir, checkpoint_path=ckpt_path)
    assert export_res.object_name == "screen_imu_laptop"

    payload = json.loads((out_dir / "policy.json").read_text(encoding="utf-8"))
    assert payload["imu_body"] == "screen_link"

    header_text = (out_dir / "policy.h").read_text(encoding="utf-8")
    assert '#define ITWALKS_IMU_BODY "screen_link"' in header_text
    assert "IMU body: screen_link" in header_text

    readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "screen_link" in readme_text

    # Verify generated C99 header compiles cleanly with -Wall -Wextra -Werror.
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is not None:
        c_src = tmp_path / "test_imu_body.c"
        c_bin = tmp_path / "test_imu_body"
        c_src.write_text(
            """#include <stdio.h>
#include <string.h>
#include "policy.h"

int main(void) {
    if (strcmp(ITWALKS_IMU_BODY, "screen_link") != 0) {
        return 1;
    }
    itwalks_policy_state_t st;
    itwalks_policy_reset(&st);
    const float grav[3] = {0.0f, 0.0f, -1.0f};
    const float avel[3] = {0.0f, 0.0f, 0.0f};
    const float jpos[1] = {0.8f};
    const float jvel[1] = {0.0f};
    float ctrl[ITWALKS_ACT_DIM];
    itwalks_policy_step(&st, grav, avel, jpos, jvel, ITWALKS_CONTROL_DT, ctrl);
    printf("%s %.4f\\n", ITWALKS_IMU_BODY, ctrl[0]);
    return 0;
}
""",
            encoding="utf-8",
        )
        compile_res = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", f"-I{out_dir}", str(c_src), "-lm", "-o", str(c_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"C99 compile failed:\n{compile_res.stderr}"
        run_res = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
        assert run_res.stdout.startswith("screen_link ")


def test_phase_clock_hz_checkpoint_resume_legacy_and_export_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Custom phase_clock_hz persists in checkpoints, validates --resume, preserves legacy (1.0, 2.5), and has exact env/Python/PyTorch/C99 parity."""
    objects_dir = tmp_path / "objects"
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="harmonic_laptop", objects_dir=objects_dir)
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["phase_clock_hz"] = [1.0, 2.0]
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))

    ckpt_dir = tmp_path / "ckpts"
    ckpt_path = train_ppo(
        "harmonic_laptop",
        config=PPOConfig(
            total_timesteps=128,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=13,
            checkpoint_dir=str(ckpt_dir),
        ),
    )
    agent, obs_rms, meta = load_policy(ckpt_path)
    assert meta["phase_clock_hz"] == (1.0, 2.0)

    # Resuming with matching phase_clock_hz succeeds.
    train_ppo(
        "harmonic_laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=14,
            checkpoint_dir=str(ckpt_dir),
            resume=True,
        ),
    )

    # Resuming after changing phase_clock_hz in object.yaml (to another pair or default) fails.
    for mismatched in ([1.0, 2.5], [0.5, 1.5], None):
        bad_cfg = dict(raw_cfg)
        if mismatched is None:
            bad_cfg.pop("phase_clock_hz", None)
        else:
            bad_cfg["phase_clock_hz"] = mismatched
        cfg_path.write_text(yaml.safe_dump(bad_cfg, sort_keys=False), encoding="utf-8")
        with pytest.raises(ValueError, match="phase_clock_hz"):
            train_ppo(
                "harmonic_laptop",
                config=PPOConfig(
                    total_timesteps=64,
                    num_envs=1,
                    num_steps=64,
                    num_minibatches=2,
                    update_epochs=1,
                    hidden_dim=16,
                    seed=15,
                    checkpoint_dir=str(ckpt_dir),
                    resume=True,
                ),
            )

    # Legacy checkpoint without phase_clock_hz in metadata defaults to (1.0, 2.5):
    # - fails to resume when object.yaml has [1.0, 2.0]
    # - resumes cleanly when object.yaml has default (1.0, 2.5)
    # - exports using (1.0, 2.5) even if object.yaml currently specifies [1.0, 2.0]
    legacy_ckpt_dir = tmp_path / "legacy_ckpts"
    legacy_ckpt_path = legacy_ckpt_dir / "harmonic_laptop" / "best.pt"
    legacy_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    legacy_state.pop("phase_clock_hz", None)
    torch.save(legacy_state, legacy_ckpt_path)

    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="phase_clock_hz"):
        train_ppo(
            "harmonic_laptop",
            config=PPOConfig(
                total_timesteps=64,
                num_envs=1,
                num_steps=64,
                num_minibatches=2,
                update_epochs=1,
                hidden_dim=16,
                seed=16,
                checkpoint_dir=str(legacy_ckpt_dir),
                resume=True,
            ),
        )

    legacy_export_dir = tmp_path / "export_legacy_clock"
    legacy_export_res = export_policy(
        "harmonic_laptop", output_dir=legacy_export_dir, checkpoint_path=legacy_ckpt_path
    )
    assert legacy_export_res.phase_clock_hz == (1.0, 2.5)
    legacy_payload = json.loads((legacy_export_dir / "policy.json").read_text(encoding="utf-8"))
    assert legacy_payload["phase_clock_hz"] == [1.0, 2.5]
    legacy_pt_meta = torch.load(legacy_export_dir / "policy.pt", map_location="cpu", weights_only=False)
    assert legacy_pt_meta["phase_clock_hz"] == (1.0, 2.5)
    legacy_header = (legacy_export_dir / "policy.h").read_text(encoding="utf-8")
    assert "#define ITWALKS_PHASE_CLOCK_HZ_0 1.0f" in legacy_header
    assert "#define ITWALKS_PHASE_CLOCK_HZ_1 2.5f" in legacy_header

    default_cfg = dict(raw_cfg)
    default_cfg.pop("phase_clock_hz", None)
    cfg_path.write_text(yaml.safe_dump(default_cfg, sort_keys=False), encoding="utf-8")
    train_ppo(
        "harmonic_laptop",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=17,
            checkpoint_dir=str(legacy_ckpt_dir),
            resume=True,
        ),
    )
    _, _, resumed_legacy_meta = load_policy(legacy_ckpt_dir / "harmonic_laptop" / "latest.pt")
    assert resumed_legacy_meta["phase_clock_hz"] == (1.0, 2.5)

    # Export the custom (1.0, 2.0) checkpoint while object.yaml has default (1.0, 2.5)
    # to verify export honors checkpoint metadata over object.yaml.
    out_dir = tmp_path / "export_harmonic"
    export_res = export_policy("harmonic_laptop", output_dir=out_dir, checkpoint_path=ckpt_path)
    assert export_res.phase_clock_hz == (1.0, 2.0)

    payload = json.loads((out_dir / "policy.json").read_text(encoding="utf-8"))
    assert payload["phase_clock_hz"] == [1.0, 2.0]
    exported_pt = torch.load(out_dir / "policy.pt", map_location="cpu", weights_only=False)
    assert exported_pt["phase_clock_hz"] == (1.0, 2.0)

    header_text = (out_dir / "policy.h").read_text(encoding="utf-8")
    assert "#define ITWALKS_PHASE_CLOCK_HZ_0 1.0f" in header_text
    assert "#define ITWALKS_PHASE_CLOCK_HZ_1 2.0f" in header_text
    assert "Phase clock: 1 Hz, 2 Hz" in header_text
    assert "1 Hz`, `2 Hz" in (out_dir / "README.md").read_text(encoding="utf-8")

    # Restore [1.0, 2.0] in object.yaml and reload latest weights from ckpt_path.
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    agent, obs_rms, _ = load_policy(ckpt_path)

    # Load standalone policy.py and isolated policy_torch.py + policy.pt.
    py_spec = importlib.util.spec_from_file_location("exported_harmonic_py", out_dir / "policy.py")
    assert py_spec is not None and py_spec.loader is not None
    py_mod = importlib.util.module_from_spec(py_spec)
    py_spec.loader.exec_module(py_mod)
    py_policy = py_mod.ItWalksPolicy(out_dir / "policy.json")
    assert py_policy.phase_clock_hz == (1.0, 2.0)

    isolated_torch_dir = tmp_path / "isolated_harmonic_torch"
    isolated_torch_dir.mkdir()
    shutil.copy2(out_dir / "policy_torch.py", isolated_torch_dir / "policy_torch.py")
    shutil.copy2(out_dir / "policy.pt", isolated_torch_dir / "policy.pt")
    pt_spec = importlib.util.spec_from_file_location(
        "exported_harmonic_torch", isolated_torch_dir / "policy_torch.py"
    )
    assert pt_spec is not None and pt_spec.loader is not None
    pt_mod = importlib.util.module_from_spec(pt_spec)
    pt_spec.loader.exec_module(pt_mod)
    torch_policy = pt_mod.ItWalksTorchPolicy()
    assert torch_policy.phase_clock_hz == (1.0, 2.0)

    # Multi-step live parity across ItWalksEnv, policy.py, policy_torch.py, and compiled C99 policy.h.
    env = ItWalksEnv("harmonic_laptop", obs_mode="imu")
    sensor_trace: list[tuple[list[float], list[float], list[float], list[float]]] = []
    env_ctrls: list[float] = []
    try:
        obs, _ = env.reset(seed=2)
        py_policy.reset()
        torch_policy.reset()
        for step_idx in range(8):
            grav = obs[0:3].astype(float).tolist()
            avel = obs[3:6].astype(float).tolist()
            jpos = obs[6:7].astype(float).tolist()
            jvel = obs[7:8].astype(float).tolist()
            sensor_trace.append((grav, avel, jpos, jvel))

            # Verify exact phase_clock and full observation match against ItWalksEnv.
            py_obs = py_policy.build_obs(jpos, jvel, gravity_local=grav, ang_vel_local=avel)
            pt_obs = torch_policy.build_obs(jpos, jvel, gravity_local=grav, ang_vel_local=avel)
            assert np.allclose(py_obs, obs, atol=1e-5)
            assert np.allclose(pt_obs, obs, atol=1e-5)

            # Confirm step > 0 clock differs markedly from legacy (1.0, 2.5) so parity is non-trivial.
            if step_idx == 7:
                t = step_idx * env.dt
                legacy_s2 = float(np.sin(2.0 * np.pi * 2.5 * t))
                assert abs(float(obs[-2]) - legacy_s2) > 0.1

            env_act = select_policy_action(agent, obs_rms, obs, stochastic=False)
            env_ctrl = map_normalized_action(env.obj_slice, env_act)
            py_ctrl = py_policy.step(jpos, jvel, gravity_local=grav, ang_vel_local=avel, dt=env.dt)
            pt_ctrl = torch_policy.step(jpos, jvel, gravity_local=grav, ang_vel_local=avel, dt=env.dt)

            assert np.allclose(py_ctrl, env_ctrl, atol=1e-5)
            assert np.allclose(pt_ctrl, env_ctrl, atol=1e-5)
            env_ctrls.append(float(env_ctrl[0]))

            obs, _, terminated, truncated, _ = env.step(env_act)
            assert not terminated and not truncated
    finally:
        env.close()

    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is not None:
        trace_rows = []
        for grav, avel, jpos, jvel in sensor_trace:
            trace_rows.append(
                f"    {{{{{grav[0]:.8f}f, {grav[1]:.8f}f, {grav[2]:.8f}f}}, "
                f"{{{avel[0]:.8f}f, {avel[1]:.8f}f, {avel[2]:.8f}f}}, "
                f"{{{jpos[0]:.8f}f}}, {{{jvel[0]:.8f}f}}}}"
            )
        trace_rows_body = ",\n".join(trace_rows)
        c_src = tmp_path / "test_harmonic_c99.c"
        c_bin = tmp_path / "test_harmonic_c99"
        c_src.write_text(
            f"""#include <stdio.h>
#include "policy.h"

typedef struct {{
    float grav[3];
    float avel[3];
    float jpos[1];
    float jvel[1];
}} step_input_t;

int main(void) {{
    const step_input_t inputs[{len(sensor_trace)}] = {{
{trace_rows_body}
    }};
    itwalks_policy_state_t st;
    itwalks_policy_reset(&st);
    float ctrl[ITWALKS_ACT_DIM];
    for (int k = 0; k < {len(sensor_trace)}; ++k) {{
        itwalks_policy_step(
            &st, inputs[k].grav, inputs[k].avel, inputs[k].jpos, inputs[k].jvel,
            ITWALKS_CONTROL_DT, ctrl
        );
        printf("%.8f\\n", ctrl[0]);
    }}
    return 0;
}}
""",
            encoding="utf-8",
        )
        compile_res = subprocess.run(
            [cc, "-std=c99", "-Wall", "-Wextra", "-Werror", f"-I{out_dir}", str(c_src), "-lm", "-o", str(c_bin)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_res.returncode == 0, f"C99 compile failed:\n{compile_res.stderr}"
        run_res = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
        c_vals = [float(line.strip()) for line in run_res.stdout.strip().splitlines()]
        assert len(c_vals) == len(env_ctrls)
        for c_val, env_val in zip(c_vals, env_ctrls, strict=True):
            assert c_val == pytest.approx(env_val, abs=1e-4)


def test_export_bundle_standalone_app_policies_only_and_git_init(tmp_path: Path) -> None:
    """Export a standalone multi-action bundle with --git-init, verify runtime & --policies-only."""
    from fastapi.testclient import TestClient

    ckpt_dir = tmp_path / "ckpts"
    train_ppo(
        "laptop",
        config=PPOConfig(
            total_timesteps=128,
            num_envs=1,
            num_steps=64,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=11,
            checkpoint_dir=str(ckpt_dir),
            obs_mode="imu",
        ),
    )

    bundle_dir = tmp_path / "laptop_bundle"
    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["export", "--help"])
    assert help_res.exit_code == 0, help_res.output
    assert "--bundle" in help_res.output
    assert "--policies-only" in help_res.output
    assert "--git-init" in help_res.output

    res = runner.invoke(
        cli_app,
        [
            "export",
            "laptop",
            "--bundle",
            "--git-init",
            "--out",
            str(bundle_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    assert res.exit_code == 0, res.output

    # Verify standalone layout, manifest, and git repo.
    for rel in (
        "manifest.json",
        "app.py",
        "pyproject.toml",
        "README.md",
        ".gitignore",
        "model/model.urdf",
        "model/object.yaml",
        "policies/default/policy.json",
        "policies/default/policy.h",
        "policies/default/policy.py",
        "policies/default/policy.pt",
        "runtime/__init__.py",
        "runtime/hardware.py",
        "runtime/policy_engine.py",
        "runtime/sim_viewer.py",
        "runtime/st3215_bridge.py",
        "runtime/h30_imu_bridge.py",
        "runtime/ros2_imu_bridge.py",
    ):
        assert (bundle_dir / rel).is_file(), f"Missing {rel}"

    assert (bundle_dir / ".git").is_dir()
    git_log = subprocess.run(
        ["git", "log", "--oneline", "-n", "1"],
        cwd=bundle_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "laptop" in git_log.stdout

    # Zero itwalks/torch imports anywhere in standalone runtime & app (and zero mujoco in policy/hardware modules).
    for py_file in [bundle_dir / "app.py", *(bundle_dir / "runtime").glob("*.py")]:
        src = py_file.read_text(encoding="utf-8")
        assert "import itwalks" not in src
        assert "from itwalks" not in src
        assert "import torch" not in src
        if py_file.name != "sim_viewer.py":
            assert "import mujoco" not in src

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["object_name"] == "laptop"
    assert [a["name"] for a in manifest["actions"]] == ["default"]
    assert len(manifest["idle_pose"]) == len(manifest["actuators"])
    assert len(manifest["joint_inertia_diag"]) == len(manifest["actuators"])
    assert all(val > 0.0 for val in manifest["joint_inertia_diag"])

    # Import exported bundle in isolation and test FastAPI app + policy stepping + H30 parser.
    sys.path.insert(0, str(bundle_dir))
    saved_modules = {k: v for k, v in sys.modules.items() if k == "runtime" or k.startswith("runtime.") or k == "app"}
    for k in saved_modules:
        del sys.modules[k]
    try:
        app_spec = importlib.util.spec_from_file_location("bundle_app_test", bundle_dir / "app.py")
        assert app_spec is not None and app_spec.loader is not None
        app_mod = importlib.util.module_from_spec(app_spec)
        app_spec.loader.exec_module(app_mod)

        rt = app_mod.DeploymentRuntime(bundle_dir, width=160, height=120)
        api = app_mod.create_app(rt)
        try:
            rt.step_once()
            jpeg = rt.publish_frame()
            assert jpeg is not None and jpeg[:2] == b"\xff\xd8"

            with TestClient(api) as client:
                assert client.get("/").status_code == 200
                frame_res = client.get("/frame.jpg")
                assert frame_res.status_code == 200
                assert frame_res.headers["content-type"] == "image/jpeg"
                assert frame_res.content[:2] == b"\xff\xd8"

                ports_res = client.get("/api/ports")
                assert ports_res.status_code == 200
                assert isinstance(ports_res.json()["ports"], list)

                st0 = client.get("/api/state").json()
                assert st0["object_name"] == "laptop"
                assert st0["sim_available"] is True
                assert st0["mode"] == "sim"
                assert st0["servo"]["sync_source"] == "sim_pos"
                assert st0["actions"] == ["default"]
                assert st0["active_action"] is None

                assert client.post("/api/servo/sync-source", json={"sync_source": "target"}).json()["servo"]["sync_source"] == "target"
                assert client.post("/api/servo/sync-source", json={"sync_source": "sim_pos"}).json()["servo"]["sync_source"] == "sim_pos"

                assert client.post("/api/camera", json={"preset": "front"}).status_code == 200
                assert client.post("/api/mode", json={"mode": "hardware"}).json()["mode"] == "hardware"
                assert client.post("/api/mode", json={"mode": "sim"}).json()["mode"] == "sim"
                assert client.post("/api/reset", json={}).status_code == 200

                # Switch IMU source live via API (mock -> udp -> disconnect back to mock).
                st_udp = client.post("/api/imu/connect", json={"source": "udp", "udp_port": 0}).json()
                assert st_udp["imu"]["source"] == "udp"
                st_disc = client.post("/api/imu/disconnect", json={}).json()
                assert st_disc["imu"]["source"] == "mock"

                st1 = client.post("/api/action", json={"name": "default"}).json()
                assert st1["active_action"] == "default"
                rt.step_once()
                # Verify hardware (Real IMU Mirror) mode tracks smooth physical servo dynamics
                # without unphysical single-tick joint_vel spikes.
                assert client.post("/api/mode", json={"mode": "hardware"}).json()["mode"] == "hardware"
                for _ in range(10):
                    rt.step_once()
                    assert float(np.max(np.abs(rt._joint_vel))) <= 11.1 + 1e-6
                st2 = client.post("/api/action", json={"name": None}).json()
                assert st2["active_action"] is None
                assert st2["idle_returning"] is True
                assert client.post("/api/mode", json={"mode": "sim"}).json()["mode"] == "sim"

                st3 = client.post("/api/targets", json={"index": 0, "value": 0.25}).json()
                assert st3["targets"][0] == pytest.approx(0.25, abs=1e-3)

                st4 = client.post("/api/estop", json={}).json()
                assert st4["estopped"] is True
        finally:
            rt.stop()

        # Verify pyproject.toml exposes the `playground` console script entrypoint.
        pyproject_text = (bundle_dir / "pyproject.toml").read_text(encoding="utf-8")
        assert 'playground = "app:main"' in pyproject_text

        # Verify bundled H30 Yesense frame parser decodes an upright quaternion cleanly.
        import struct

        from runtime.h30_imu_bridge import (
            H30ImuBridge,
            YesenseFrameParser,
            _level_rotation_from_gravity,
            compute_yesense_checksum,
        )

        payload = struct.pack("<BBiiii", 0x41, 16, 1_000_000, 0, 0, 0)
        body = struct.pack("<HB", 7, len(payload)) + payload
        ck1, ck2 = compute_yesense_checksum(body)
        frame = b"\x59\x53" + body + bytes((ck1, ck2))
        parsed = YesenseFrameParser().feed(frame)
        assert len(parsed) == 1
        assert parsed[0]["tid"] == 7
        assert parsed[0]["quat"] == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-6)

        # Verify SO(3) level calibration removes a static 3 deg mount tilt while preserving 90 deg tip-over.
        g_tilted = np.array([0.04, 0.03, -0.99875], dtype=np.float64)
        g_tilted /= np.linalg.norm(g_tilted)
        r_lvl = _level_rotation_from_gravity(g_tilted)
        assert np.allclose(r_lvl.T @ r_lvl, np.eye(3), atol=1e-6)
        assert np.allclose(r_lvl @ g_tilted, np.array([0.0, 0.0, -1.0]), atol=1e-6)
        assert float((r_lvl @ np.array([-1.0, 0.0, 0.0]))[0]) < -0.99
        assert callable(getattr(H30ImuBridge, "calibrate_level_and_gyro", None))
    finally:
        sys.path.remove(str(bundle_dir))
        for k in list(sys.modules):
            if k == "runtime" or k.startswith("runtime.") or k == "bundle_app_test":
                del sys.modules[k]
        sys.modules.update(saved_modules)

    # Verify --policies-only preserves custom edits in app.py while refreshing policies/ & manifest.json.
    marker = "# CUSTOM_HARDWARE_EDIT_MARKER\n"
    app_py = bundle_dir / "app.py"
    app_py.write_text(marker + app_py.read_text(encoding="utf-8"), encoding="utf-8")

    res2 = runner.invoke(
        cli_app,
        [
            "export",
            "laptop",
            "--bundle",
            "--policies-only",
            "--out",
            str(bundle_dir),
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
    )
    assert res2.exit_code == 0, res2.output
    assert app_py.read_text(encoding="utf-8").startswith(marker)
    assert (bundle_dir / "manifest.json").is_file()
    assert (bundle_dir / "policies" / "default" / "policy.json").is_file()
