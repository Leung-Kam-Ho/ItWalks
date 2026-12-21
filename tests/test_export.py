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
