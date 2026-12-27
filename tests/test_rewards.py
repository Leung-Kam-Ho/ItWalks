"""Default and per-object custom reward function tests."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from itwalks.env import ItWalksEnv
from itwalks.registry import get_object_spec
from itwalks.rewards import RewardContext, default_reward
from itwalks.urdf_loader import scaffold_urdf_object


def test_per_object_custom_reward_py_is_discovered_and_used(tmp_path: Path) -> None:
    """An objects/<name>/reward.py overrides the default reward and termination logic."""
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="custom_rew_laptop", objects_dir=tmp_path)

    # Without reward.py, reward_path is None (falls back to default_reward).
    spec_default = get_object_spec("custom_rew_laptop", objects_dir=tmp_path)
    assert spec_default.reward_path is None

    # Adding reward.py auto-enables it on load.
    (dest / "reward.py").write_text(
        """from __future__ import annotations

def compute_reward(ctx):
    return 42.5 + float(ctx.step_count), ctx.step_count >= 2, {"custom_tag": 1.0}
""",
        encoding="utf-8",
    )
    spec_custom = get_object_spec("custom_rew_laptop", objects_dir=tmp_path)
    assert spec_custom.reward_path == (dest / "reward.py").resolve()

    env = ItWalksEnv(spec_custom)
    try:
        env.reset(seed=0)
        _, rew1, term1, _, info1 = env.step(np.zeros(env.act_dim, dtype=np.float32))
        assert rew1 == pytest.approx(43.5)
        assert not term1
        assert info1["custom_tag"] == 1.0

        _, rew2, term2, _, _ = env.step(np.zeros(env.act_dim, dtype=np.float32))
        assert rew2 == pytest.approx(44.5)
        assert term2
    finally:
        env.close()


def test_real_desk_lamp_reward_contacts_and_forward_bulb_axis() -> None:
    """real_desk_lamp treats welded base sub-links as valid foot contacts and tracks cone_shade_1 +Z."""
    env = ItWalksEnv("real_desk_lamp")
    try:
        env.reset(seed=0)
        # Resting flat on silicone_base_1 must not trigger non_base_contact or early fall.
        _, rew, term, _, info = env.step(np.zeros(env.act_dim, dtype=np.float32))
        assert np.isfinite(rew)
        assert not term
        assert info["non_base_contact"] == pytest.approx(0.0)
        assert info["bulb_fwd_cos"] > 0.3
    finally:
        env.close()


def test_default_reward_penalizes_action_rate_jitter(tmp_path: Path) -> None:
    """default_reward penalizes bang-bang action deltas via configurable action_rate_cost_weight."""
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="smooth_laptop", objects_dir=tmp_path)
    cfg = yaml.safe_load((dest / "object.yaml").read_text(encoding="utf-8"))
    cfg["action_rate_cost_weight"] = 0.1
    (dest / "object.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    spec = get_object_spec("smooth_laptop", objects_dir=tmp_path)
    assert spec.action_rate_cost_weight == pytest.approx(0.1)
    assert get_object_spec("laptop").action_rate_cost_weight == pytest.approx(0.08)

    env = ItWalksEnv(spec)
    try:
        env.reset(seed=0)
        base_kwargs = {
            "model": env.model,
            "data": env.data,
            "obj_slice": env.obj_slice,
            "spec": spec,
            "pos": np.array([0.0, 0.0, 0.05], dtype=np.float64),
            "prev_pos": np.array([0.0, 0.0, 0.05], dtype=np.float64),
            "start_x": 0.0,
            "dt": env.dt,
            "step_count": 1,
            "forward_vel": 0.5,
            "lateral_vel": 0.0,
            "root_rot": np.eye(3, dtype=np.float64),
            "upright": 1.0,
            "heading_cos": 1.0,
            "joint_pos": np.zeros(1, dtype=np.float64),
            "joint_vel": np.zeros(1, dtype=np.float64),
        }
        rew_smooth, term_s = default_reward(
            RewardContext(
                action=np.array([0.5], dtype=np.float32),
                prev_action=np.array([0.5], dtype=np.float32),
                **base_kwargs,
            )
        )
        rew_jitter, term_j = default_reward(
            RewardContext(
                action=np.array([0.5], dtype=np.float32),
                prev_action=np.array([-0.5], dtype=np.float32),
                **base_kwargs,
            )
        )
        assert not term_s and not term_j
        # Same action magnitude & velocity, but |delta|=1.0 incurs action_rate_cost_weight * 1.0^2 = 0.1.
        assert rew_smooth - rew_jitter == pytest.approx(0.1, abs=1e-6)

        # Default upright_reward_weight rewards staying upright (+1) over sideways (0) or inverted (-1).
        assert get_object_spec("laptop").upright_reward_weight == pytest.approx(0.10)
        rew_upright, _ = default_reward(
            RewardContext(
                action=np.array([0.0], dtype=np.float32),
                prev_action=np.array([0.0], dtype=np.float32),
                **{**base_kwargs, "upright": 1.0},
            )
        )
        rew_sideways, _ = default_reward(
            RewardContext(
                action=np.array([0.0], dtype=np.float32),
                prev_action=np.array([0.0], dtype=np.float32),
                **{**base_kwargs, "upright": 0.0},
            )
        )
        rew_inverted, _ = default_reward(
            RewardContext(
                action=np.array([0.0], dtype=np.float32),
                prev_action=np.array([0.0], dtype=np.float32),
                **{**base_kwargs, "upright": -1.0},
            )
        )
        assert rew_upright - rew_sideways == pytest.approx(spec.upright_reward_weight, abs=1e-6)
        assert rew_sideways - rew_inverted == pytest.approx(spec.upright_reward_weight, abs=1e-6)

        # Custom upright_reward_weight in object.yaml overrides the default (including 0.0 to disable).
        cfg["upright_reward_weight"] = 0.4
        (dest / "object.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        assert get_object_spec("smooth_laptop", objects_dir=tmp_path).upright_reward_weight == pytest.approx(0.4)
    finally:
        env.close()


def test_desk_lamp_custom_reward_separates_hop_pitch_from_roll_and_yaw() -> None:
    """desk_lamp/reward.py allows forward hop pitch while terminating sideways roll and yaw reversal."""
    from itwalks.rewards import evaluate_reward, load_reward_fn

    spec = get_object_spec("desk_lamp")
    assert spec.reward_path is not None and spec.reward_path.name == "reward.py"
    reward_fn = load_reward_fn(spec)

    env = ItWalksEnv(spec)
    try:
        env.reset(seed=0)
        base_kwargs = {
            "model": env.model,
            "data": env.data,
            "obj_slice": env.obj_slice,
            "spec": spec,
            "action": np.zeros(env.act_dim, dtype=np.float32),
            "prev_action": np.zeros(env.act_dim, dtype=np.float32),
            "pos": np.array([0.5, 0.0, 0.15], dtype=np.float64),
            "prev_pos": np.array([0.48, 0.0, 0.15], dtype=np.float64),
            "start_x": 0.0,
            "dt": env.dt,
            "step_count": 10,
            "forward_vel": 0.8,
            "lateral_vel": 0.0,
            "joint_pos": np.zeros(env.act_dim, dtype=np.float64),
            "joint_vel": np.zeros(env.act_dim, dtype=np.float64),
        }

        # 60 deg forward pitch (zero roll, zero yaw): upright=0.5, roll_sin=0, yaw_cos=1 -> NOT fallen.
        pitch = np.deg2rad(60.0)
        rot_pitch = np.array(
            [
                [np.cos(pitch), 0.0, np.sin(pitch)],
                [0.0, 1.0, 0.0],
                [-np.sin(pitch), 0.0, np.cos(pitch)],
            ],
            dtype=np.float64,
        )
        rew_pitch, term_pitch, extra_pitch = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_pitch,
                upright=float(rot_pitch[2, 2]),
                heading_cos=float(rot_pitch[0, 0]),
                **base_kwargs,
            ),
        )
        assert not term_pitch
        assert extra_pitch["yaw_cos"] == pytest.approx(1.0, abs=1e-6)
        assert extra_pitch["roll_sin"] == pytest.approx(0.0, abs=1e-6)

        # 55 deg sideways roll: |roll_sin| ~ 0.819 > 0.65 -> terminated as fallen.
        roll = np.deg2rad(55.0)
        rot_roll = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(roll), -np.sin(roll)],
                [0.0, np.sin(roll), np.cos(roll)],
            ],
            dtype=np.float64,
        )
        rew_roll, term_roll, extra_roll = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_roll,
                upright=float(rot_roll[2, 2]),
                heading_cos=float(rot_roll[0, 0]),
                **base_kwargs,
            ),
        )
        assert term_roll
        assert extra_roll["roll_sin"] == pytest.approx(np.sin(roll), abs=1e-6)
        assert rew_pitch > rew_roll

        # 120 deg yaw turn away from +X -> terminated as fallen.
        yaw = np.deg2rad(120.0)
        rot_yaw = np.array(
            [
                [np.cos(yaw), -np.sin(yaw), 0.0],
                [np.sin(yaw), np.cos(yaw), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        _, term_yaw, extra_yaw = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_yaw,
                upright=float(rot_yaw[2, 2]),
                heading_cos=float(rot_yaw[0, 0]),
                **base_kwargs,
            ),
        )
        assert term_yaw
        assert extra_yaw["yaw_cos"] == pytest.approx(np.cos(yaw), abs=1e-6)

        # During the settle window (phase in [0.68, 1.00)), calm flat posture beats frantic motion.
        env.data.time = 0.75
        rot_flat = np.eye(3, dtype=np.float64)
        rew_calm, term_calm, _ = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_flat,
                upright=1.0,
                heading_cos=1.0,
                **{**base_kwargs, "forward_vel": 0.0},
            ),
        )
        rew_frantic, term_frantic, _ = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_flat,
                upright=1.0,
                heading_cos=1.0,
                **{
                    **base_kwargs,
                    "forward_vel": 0.8,
                    "action": np.ones(env.act_dim, dtype=np.float32),
                    "prev_action": -np.ones(env.act_dim, dtype=np.float32),
                    "joint_vel": np.full(env.act_dim, 6.0, dtype=np.float64),
                },
            ),
        )
        assert not term_calm and not term_frantic
        assert rew_calm > rew_frantic

        # During the crouch window (phase in [0.00, 0.22)), staying grounded beats lifting early,
        # and coiling toward the Z-crouch beats staying hyper-extended.
        env.data.time = 0.18
        rew_grounded_crouch, term_gc, _ = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_flat,
                upright=1.0,
                heading_cos=1.0,
                **{
                    **base_kwargs,
                    "forward_vel": 0.0,
                    "joint_pos": np.array([-0.24, 0.60, -0.28], dtype=np.float64),
                },
            ),
        )
        rew_grounded_stiff, _, _ = evaluate_reward(
            reward_fn,
            RewardContext(
                root_rot=rot_flat,
                upright=1.0,
                heading_cos=1.0,
                **{
                    **base_kwargs,
                    "forward_vel": 0.0,
                    "joint_pos": np.array([0.20, -1.10, -0.34], dtype=np.float64),
                },
            ),
        )
        assert not term_gc
        assert rew_grounded_crouch > rew_grounded_stiff

        # During the settle window (phase in [0.68, 1.00)), aiming the bulb/camera forward (+X)
        # beats staring downward at the floor.
        saved_qpos_gaze = env.data.qpos.copy()
        try:
            env.data.time = 0.82
            env.data.qpos[env.obj_slice.root_qpos_adr + 2] = 0.0135
            env.data.qpos[env.obj_slice.joint_qpos_adrs] = np.array([0.0, 0.0, -1.05])
            mujoco.mj_forward(env.model, env.data)
            rew_gaze_fwd, term_gf, extra_gf = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{
                        **base_kwargs,
                        "forward_vel": 0.0,
                        "joint_pos": np.array([0.0, 0.0, -1.05], dtype=np.float64),
                    },
                ),
            )
            env.data.qpos[env.obj_slice.joint_qpos_adrs] = np.array([0.0, 0.0, 0.0])
            mujoco.mj_forward(env.model, env.data)
            rew_gaze_down, _, extra_gd = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{
                        **base_kwargs,
                        "forward_vel": 0.0,
                        "joint_pos": np.array([0.0, 0.0, 0.0], dtype=np.float64),
                    },
                ),
            )
            assert not term_gf
            assert extra_gf["bulb_fwd_cos"] > 0.95
            assert extra_gf["bulb_fwd_cos"] > extra_gd["bulb_fwd_cos"]
            assert rew_gaze_fwd > rew_gaze_down
        finally:
            env.data.qpos[:] = saved_qpos_gaze
            mujoco.mj_forward(env.model, env.data)

        # Verify balanced Z-stance URDF: CoM sits well inside the 0.12 m base footprint at q=0,
        # and upper_arm_hinge enforces its downward mechanical stop (<= 0.78 rad).
        assert abs(float(env.data.subtree_com[env.obj_slice.root_body_id, 0])) < 0.06
        upper_jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_upper_arm_hinge")
        assert float(env.model.jnt_range[upper_jid, 1]) <= 0.80 + 1e-6

        # Lift the lamp cleanly off the floor: at hop apex (phase=0.38) airborne forward flight
        # beats staying on the floor, whereas in landing (phase=0.60) bouncing airborne is penalized.
        saved_qpos = env.data.qpos.copy()
        saved_qvel = env.data.qvel.copy()
        try:
            # Place base_link firmly in floor contact first.
            env.data.qpos[env.obj_slice.root_qpos_adr + 2] = 0.0135
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            grounded_qpos = env.data.qpos.copy()

            env.data.time = 0.38
            rew_apex_ground, _, extra_ground = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{**base_kwargs, "forward_vel": 0.0},
                ),
            )
            assert extra_ground["base_in_air"] == 0.0

            env.data.qpos[env.obj_slice.root_qpos_adr + 2] = 0.147
            env.data.qvel[env.obj_slice.root_qvel_adr + 0] = 0.85
            mujoco.mj_forward(env.model, env.data)
            rew_apex_air, term_air, extra_air = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{**base_kwargs, "forward_vel": 0.85},
                ),
            )
            assert not term_air
            assert extra_air["base_in_air"] == 1.0
            assert rew_apex_air > rew_apex_ground

            # In the landing window (phase=0.60), being airborne loses to staying grounded.
            env.data.time = 0.60
            rew_land_air, _, _ = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{**base_kwargs, "forward_vel": 0.0},
                ),
            )
            env.data.qpos[:] = grounded_qpos
            env.data.qvel[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            rew_land_ground, _, _ = evaluate_reward(
                reward_fn,
                RewardContext(
                    root_rot=rot_flat,
                    upright=1.0,
                    heading_cos=1.0,
                    **{**base_kwargs, "forward_vel": 0.0},
                ),
            )
            assert rew_land_ground > rew_land_air
        finally:
            env.data.qpos[:] = saved_qpos
            env.data.qvel[:] = saved_qvel
            mujoco.mj_forward(env.model, env.data)
    finally:
        env.close()


def test_env_train_progress_defaults_to_one_and_clamps_for_curriculum(tmp_path: Path) -> None:
    """ItWalksEnv passes train_progress into RewardContext (default 1.0, clamped to [0, 1])."""
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="curr_laptop", objects_dir=tmp_path)
    (dest / "reward.py").write_text(
        """from __future__ import annotations

def compute_reward(ctx):
    return float(ctx.train_progress), False, {"prog": float(ctx.train_progress)}
""",
        encoding="utf-8",
    )
    spec = get_object_spec("curr_laptop", objects_dir=tmp_path)
    env = ItWalksEnv(spec)
    try:
        env.reset(seed=0)
        zero_act = np.zeros(env.act_dim, dtype=np.float32)

        _, rew_default, _, _, info_default = env.step(zero_act)
        assert rew_default == pytest.approx(1.0)
        assert info_default["prog"] == pytest.approx(1.0)

        env.set_train_progress(0.25)
        _, rew_mid, _, _, _ = env.step(zero_act)
        assert rew_mid == pytest.approx(0.25)

        env.set_train_progress(-0.5)
        _, rew_lo, _, _, _ = env.step(zero_act)
        assert rew_lo == pytest.approx(0.0)

        env.set_train_progress(2.5)
        _, rew_hi, _, _, _ = env.step(zero_act)
        assert rew_hi == pytest.approx(1.0)
    finally:
        env.close()


def test_custom_reward_reset_state_hook_and_get_up_action(tmp_path: Path) -> None:
    """reward.py may optionally define reset_state(model, data, obj_slice, np_random)."""
    laptop_urdf = Path("objects/laptop/model.urdf").resolve()
    dest = scaffold_urdf_object(laptop_urdf, name="reset_hook_laptop", objects_dir=tmp_path)
    (dest / "reward.py").write_text(
        """from __future__ import annotations

def reset_state(model, data, obj_slice, np_random):
    data.qpos[obj_slice.root_qpos_adr + 2] = 0.75

def compute_reward(ctx):
    return float(ctx.pos[2]), False
""",
        encoding="utf-8",
    )
    spec = get_object_spec("reset_hook_laptop", objects_dir=tmp_path)
    env = ItWalksEnv(spec)
    try:
        env.reset(seed=0)
        assert float(env.data.qpos[env.obj_slice.root_qpos_adr + 2]) == pytest.approx(0.75)
        assert float(env.data.time) == pytest.approx(0.0)
    finally:
        env.close()

    # Non-callable reset_state raises TypeError.
    (dest / "reward.py").write_text(
        "reset_state = 123\ndef compute_reward(ctx):\n    return 0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(TypeError, match="reset_state"):
        ItWalksEnv(spec)

    # real_desk_lamp get_up action spawns fallen states cleanly without early fall termination.
    get_up_env = ItWalksEnv("real_desk_lamp", action="get_up", domain_randomization=False)
    try:
        uprights = []
        for seed in range(5):
            get_up_env.reset(seed=seed)
            _, rew, term, _, info = get_up_env.step(np.zeros(get_up_env.act_dim, dtype=np.float32))
            assert np.isfinite(rew)
            assert not term
            uprights.append(float(info["upright"]))
        assert any(u < 0.5 for u in uprights)
    finally:
        get_up_env.close()


def test_real_desk_lamp_hop_back_reward_and_guards() -> None:
    """real_desk_lamp hop_back enforces frame-0 startup slew, q[1] STL guard, and -X hop shaping."""
    spec = get_object_spec("real_desk_lamp", action="hop_back")
    assert spec.phase_clock_hz == (1.2, 2.4)
    assert spec.default_steps == 2_000_000

    env = ItWalksEnv(spec, domain_randomization=False)
    try:
        env.set_train_progress(1.0)

        # Frame-0 startup guard: an aggressive step-0 command is penalized strictly more than a
        # neutral action aligned with q=[0, 0, 0] (ctrlrange midpoints differ from q=0).
        lo = np.array([-1.1, -1.25, -1.85], dtype=np.float32)
        hi = np.array([1.1, 0.78, 0.85], dtype=np.float32)
        q_zero_act = (2.0 * (0.0 - lo) / (hi - lo) - 1.0).astype(np.float32)
        aggressive_act = np.array([1.0, -1.0, -1.0], dtype=np.float32)

        env.reset(seed=0)
        _, rew_safe, term_safe, _, info_safe = env.step(q_zero_act)
        assert np.isfinite(rew_safe)
        assert not term_safe
        for key in (
            "back_dist",
            "st3215_env_max",
            "bulb_fwd_cos",
            "base_z",
            "base_in_air",
            "upright",
            "yaw_cos",
        ):
            assert key in info_safe
            assert np.isfinite(float(info_safe[key]))

        env.reset(seed=0)
        _, rew_spike, _, _, info_spike = env.step(aggressive_act)
        assert np.isfinite(rew_spike)
        assert info_spike["st3215_env_max"] > info_safe["st3215_env_max"]
        assert rew_safe > rew_spike

        # Exact-STL q[1] self-collision guard: pushing q[1] past 0.68 rad incurs a steep penalty
        # relative to a safe q[1] posture at the same sim time and zero joint velocity.
        import mujoco

        from itwalks.rewards import RewardContext

        reward_fn = env._reward_fn
        assert reward_fn is not None

        def _eval_state(qpos_joints: list[float], base_vx: float, base_z: float, sim_t: float) -> float:
            env.reset(seed=0)
            env.data.time = sim_t
            env.data.qpos[env.obj_slice.root_qpos_adr + 2] = base_z
            env.data.qpos[env.obj_slice.joint_qpos_adrs] = np.asarray(qpos_joints, dtype=np.float64)
            env.data.qvel[:] = 0.0
            env.data.qvel[env.obj_slice.root_qvel_adr + 0] = base_vx
            env.data.qfrc_actuator[:] = 0.0
            mujoco.mj_forward(env.model, env.data)
            pos = env.data.qpos[env.obj_slice.root_qpos_adr : env.obj_slice.root_qpos_adr + 3].copy()
            root_rot = env.data.xmat[env.obj_slice.root_body_id].reshape(3, 3).copy()
            ctx = RewardContext(
                model=env.model,
                data=env.data,
                obj_slice=env.obj_slice,
                spec=spec,
                action=q_zero_act,
                prev_action=q_zero_act,
                pos=pos,
                prev_pos=pos.copy(),
                start_x=0.0,
                dt=0.02,
                step_count=50,
                forward_vel=base_vx,
                lateral_vel=0.0,
                root_rot=root_rot,
                upright=float(root_rot[2, 2]),
                heading_cos=float(root_rot[0, 0]),
                joint_pos=np.asarray(qpos_joints, dtype=np.float64),
                joint_vel=np.zeros(3, dtype=np.float64),
                train_progress=1.0,
            )
            rew, _, _ = reward_fn(ctx)
            return float(rew)

        rew_q1_safe = _eval_state([0.0, 0.55, -1.45], base_vx=0.0, base_z=0.014, sim_t=0.80)
        rew_q1_coll = _eval_state([0.0, 0.78, -1.45], base_vx=0.0, base_z=0.014, sim_t=0.80)
        assert rew_q1_safe > rew_q1_coll + 5.0

        # During the hop window (phase ~0.40 at 1.2 Hz -> t ~0.33 s), airborne backward velocity
        # (-X) scores strictly higher than forward velocity (+X).
        rew_back = _eval_state([0.0, -0.40, -0.90], base_vx=-0.80, base_z=0.10, sim_t=0.33)
        rew_fwd = _eval_state([0.0, -0.40, -0.90], base_vx=+0.80, base_z=0.10, sim_t=0.33)
        assert rew_back > rew_fwd
    finally:
        env.close()
