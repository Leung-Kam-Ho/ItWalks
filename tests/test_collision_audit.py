"""Tests for `itwalks check-collision` exact non-convex STL self-collision and clearance audit."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from itwalks.cli import app as cli_app
from itwalks.collision_audit import (
    _build_mesh_accel,
    _intersect_meshes,
    _min_distance_meshes,
    _moller_strict_tri_tri,
    _tri_tri_dist_sq,
    check_collision,
    format_collision_audit_report,
)
from itwalks.ppo import PPOConfig, train_ppo
from itwalks.urdf_loader import scaffold_urdf_object


def _box_triangles(
    dx: float,
    dy: float,
    dz: float,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return 12 outward-wound triangles for a box spanning [ox, ox+dx] x [oy, oy+dy] x [oz, oz+dz]."""
    ox, oy, oz = offset
    x0, x1 = ox, ox + dx
    y0, y1 = oy, oy + dy
    z0, z1 = oz, oz + dz
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return v[faces]


def _write_binary_stl(path: Path, tris: np.ndarray) -> None:
    buf = bytearray(80)
    buf += struct.pack("<I", len(tris))
    for tri in tris:
        v0, v1, v2 = tri[0], tri[1], tri[2]
        buf += struct.pack(
            "<3f3f3f3fH",
            0.0,
            0.0,
            0.0,
            float(v0[0]),
            float(v0[1]),
            float(v0[2]),
            float(v1[0]),
            float(v1[1]),
            float(v1[2]),
            float(v2[0]),
            float(v2[1]),
            float(v2[2]),
            0,
        )
    path.write_bytes(bytes(buf))


def _write_ascii_stl(path: Path, tris: np.ndarray) -> None:
    lines = ["solid mesh"]
    for tri in tris:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        for v in tri:
            lines.append(f"      vertex {v[0]} {v[1]} {v[2]}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid mesh")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _u_bracket_triangles() -> np.ndarray:
    """Build a non-convex C/U-shaped bracket (in mm) with an open cavity in [10, 40] x [0, 30] x [10, 40]."""
    left_wall = _box_triangles(10.0, 30.0, 40.0, offset=(0.0, 0.0, 0.0))
    right_wall = _box_triangles(10.0, 30.0, 40.0, offset=(40.0, 0.0, 0.0))
    bottom_bar = _box_triangles(30.0, 30.0, 10.0, offset=(10.0, 0.0, 0.0))
    return np.concatenate([left_wall, right_wall, bottom_bar], axis=0)


def test_exact_geometry_kernels_intersection_flush_nonconvex_and_face_distance() -> None:
    # 1. Exact Möller triangle-triangle intersection: crossing vs disjoint.
    t_horiz = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float64)
    t_pierce = np.array(
        [[[0.2, 0.2, -0.5], [0.2, 0.2, 0.5], [0.5, 0.2, 0.0]]], dtype=np.float64
    )
    t_disjoint = t_pierce + np.array([[[2.0, 0.0, 0.0]]], dtype=np.float64)
    assert _moller_strict_tri_tri(t_horiz, t_pierce) == 1
    assert _moller_strict_tri_tri(t_horiz, t_disjoint) == 0

    # 2. Flush coplanar touching boxes (0.0 mm gap, zero penetration) must NOT flag intersection.
    box_a = _build_mesh_accel(_box_triangles(0.02, 0.02, 0.02, offset=(0.0, 0.0, 0.0)))
    box_b = _build_mesh_accel(_box_triangles(0.02, 0.02, 0.02, offset=(0.02, 0.0, 0.0)))
    eye = np.eye(3, dtype=np.float64)
    zero = np.zeros(3, dtype=np.float64)
    assert _intersect_meshes(box_a, box_b, eye, zero) == 0
    assert _min_distance_meshes(box_a, box_b, eye, zero) == pytest.approx(0.0, abs=1e-9)

    # Shifting box_b inward by 0.5 mm causes real penetration -> caught immediately.
    assert _intersect_meshes(box_a, box_b, eye, np.array([-0.0005, 0.0, 0.0])) > 0

    # 3. Non-convex U-bracket cavity: inner block sits inside the convex hull with 5.0 mm clearance.
    #    MuJoCo convex hulls would report a false-positive collision, while exact STL reports 0 hits
    #    and exact 5.0 mm clearance.
    u_bracket = _build_mesh_accel(_u_bracket_triangles() * 0.001)
    inner_block = _build_mesh_accel(_box_triangles(20.0, 20.0, 20.0, offset=(15.0, 5.0, 15.0)) * 0.001)
    assert _intersect_meshes(u_bracket, inner_block, eye, zero) == 0
    assert _min_distance_meshes(u_bracket, inner_block, eye, zero) * 1000.0 == pytest.approx(
        5.0, abs=1e-4
    )

    # 4. Exact face-to-vertex distance (NOT vertex-to-vertex): a tiny cube centered 3.0 mm above the
    #    middle of a large 100x100 mm flat plate (vertices 50 mm away in XY) must measure 3.0 mm!
    large_plate = _build_mesh_accel(_box_triangles(0.10, 0.10, 0.01, offset=(-0.05, -0.05, -0.01)))
    small_tip = _build_mesh_accel(_box_triangles(0.002, 0.002, 0.002, offset=(-0.001, -0.001, 0.003)))
    assert _min_distance_meshes(large_plate, small_tip, eye, zero) * 1000.0 == pytest.approx(
        3.0, abs=1e-4
    )

    # 5. Skew edge-to-edge minimum distance: two orthogonal triangles separated by 4.0 mm along Z.
    t1 = np.array([[[0.0, -0.05, 0.0], [0.0, 0.05, 0.0], [-0.05, 0.0, -0.02]]], dtype=np.float64)
    t2 = np.array(
        [[[-0.05, 0.0, 0.004], [0.05, 0.0, 0.004], [0.0, 0.05, 0.024]]], dtype=np.float64
    )
    assert math.sqrt(float(_tri_tri_dist_sq(t1, t2)[0])) * 1000.0 == pytest.approx(4.0, abs=1e-5)


@pytest.mark.parametrize("stl_format", ["binary", "ascii"])
def test_fixed_joint_grouping_and_prismatic_limit_collision(
    tmp_path: Path, stl_format: str
) -> None:
    meshes = tmp_path / "meshes"
    meshes.mkdir()

    # Base U-bracket (non-convex cavity [10, 40] mm in X, [10, 40] mm in Z) + welded overlapping
    # stiffener inside the same rigid group (must NEVER be flagged as self-collision).
    u_stl = meshes / "u_bracket.stl"
    weld_stl = meshes / "welded_stiffener.stl"
    slider_stl = meshes / "slider_block.stl"
    writer = _write_binary_stl if stl_format == "binary" else _write_ascii_stl
    writer(u_stl, _u_bracket_triangles())
    writer(weld_stl, _box_triangles(20.0, 20.0, 15.0, offset=(5.0, 5.0, 0.0)))
    # 10x20x20 mm slider centered in cavity at X=[20, 30] mm -> 10.0 mm clearance to both side walls.
    writer(slider_stl, _box_triangles(10.0, 20.0, 20.0, offset=(20.0, 5.0, 15.0)))

    urdf_path = tmp_path / "cavity_slider.urdf"
    urdf_path.write_text(
        """<robot name="cavity_slider">
  <link name="base_u">
    <inertial><mass value="0.2"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/u_bracket.stl" scale="0.001 0.001 0.001"/></geometry></visual>
  </link>
  <link name="welded_rib">
    <inertial><mass value="0.05"/><inertia ixx="1e-5" iyy="1e-5" izz="1e-5" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/welded_stiffener.stl" scale="0.001 0.001 0.001"/></geometry></visual>
  </link>
  <link name="slider_mount">
    <inertial><mass value="0.01"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="0.004 0.004 0.004"/></geometry><origin xyz="0.025 0.015 0.06"/></visual>
  </link>
  <link name="slider_block">
    <inertial><mass value="0.05"/><inertia ixx="1e-5" iyy="1e-5" izz="1e-5" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/slider_block.stl" scale="0.001 0.001 0.001"/></geometry></visual>
  </link>
  <joint name="weld_rib" type="fixed">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="base_u"/>
    <child link="welded_rib"/>
  </joint>
  <joint name="slide_x" type="prismatic">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="base_u"/>
    <child link="slider_mount"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.005" upper="0.014" effort="5.0" velocity="1.0"/>
  </joint>
  <joint name="weld_slider" type="fixed">
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <parent link="slider_mount"/>
    <child link="slider_block"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    # Static q=0: 2 rigid groups, 0 intersections despite base_u & welded_rib overlapping internally
    # AND slider_block sitting inside base_u's concave cavity!
    res_static = check_collision(urdf_path)
    assert res_static.ok is True
    assert res_static.policy_mode == "static"
    assert len(res_static.rigid_groups) == 2
    assert res_static.total_collisions == 0
    # Non-mating clearance: slider_block (in slider_mount group) vs welded_rib (X=[5,25], Z=[0,15])
    # and base_u (walls at X=10 & X=40, bottom at Z=10 -> Z gap = 5.0 mm, rib Z gap = 0.0..5.0 mm).
    by_pair = {(c.link_a, c.link_b): c for c in res_static.closest_clearances}
    assert ("base_u", "slider_block") in by_pair
    assert by_pair[("base_u", "slider_block")].clearance_mm == pytest.approx(5.0, abs=1e-3)

    # With --min-clearance 6.0 mm, static audit must fail cleanly.
    res_tight = check_collision(urdf_path, min_clearance_mm=6.0)
    assert res_tight.ok is False
    assert any("--min-clearance" in w for w in res_tight.warnings)

    # With --check-limits: at upper limit q=+0.014 m (+14 mm), slider_block moves to X=[34, 44] mm
    # and crashes 4 mm into base_u's right wall (X=[40, 50] mm)!
    res_lim = check_collision(urdf_path, check_limits=True)
    assert res_lim.ok is False
    assert res_lim.checked_limit_corners == 2
    assert len(res_lim.rollout_collisions) == 0
    assert len(res_lim.limit_collisions) >= 1
    hit_pairs = {(ev.link_a, ev.link_b) for ev in res_lim.limit_collisions}
    assert ("base_u", "slider_block") in hit_pairs


def test_real_desk_lamp_static_random_and_check_limits() -> None:
    # 1. Static q=0 on real 24-part CAD STL assembly: 0 self-collisions, 4 rigid groups, exact CAD clearances.
    res_q0 = check_collision("real_desk_lamp", no_rollout=True)
    assert res_q0.ok is True
    assert res_q0.num_links == 24
    assert len(res_q0.rigid_groups) == 4
    assert res_q0.num_triangles == 68_582
    assert res_q0.num_cross_group_pairs == 210
    assert res_q0.num_non_mating_pairs == 207
    assert res_q0.total_collisions == 0
    assert res_q0.min_non_mating_clearance_mm is not None
    assert res_q0.min_non_mating_clearance_mm > 3.0

    # 2. Random sinusoidal rollout preview (no checkpoint dependency in CI).
    res_rand = check_collision(
        "real_desk_lamp",
        random_policy=True,
        steps=20,
        sample_every=5,
        top_pairs=5,
    )
    assert res_rand.policy_mode == "random"
    assert 1 <= res_rand.checked_rollout_frames <= 4
    assert len(res_rand.closest_clearances) == 5

    # 3. Extreme joint-limit corners (--check-limits) catch real physical crashes on real_desk_lamp.
    res_lim = check_collision("real_desk_lamp", no_rollout=True, check_limits=True)
    assert res_lim.ok is False
    assert res_lim.checked_limit_corners == 8
    assert len(res_lim.rollout_collisions) == 0
    assert len(res_lim.limit_collisions) > 0
    hit_pairs = {(ev.link_a, ev.link_b) for ev in res_lim.limit_collisions}
    assert ("carbon_fibre_tube_168_1", "cone_shade_1") in hit_pairs
    assert ("base_link", "st3215_hs_1_1") in hit_pairs

    report = format_collision_audit_report(res_lim)
    assert "ItWalks Exact STL Collision & Clearance Audit: real_desk_lamp" in report
    assert "[FAIL" in report
    assert "Exact STL Self-Collisions (Extreme Joint Limits)" in report
    assert "Closest Non-Mating Part Clearances" in report


def test_trained_policy_rollout_and_cli_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a tiny registered STL object in tmp_path, train a quick checkpoint, and audit it via CLI.
    objects_dir = tmp_path / "objects"
    ckpt_dir = tmp_path / "checkpoints"
    src_dir = tmp_path / "src_urdf"
    (src_dir / "meshes").mkdir(parents=True)

    _write_binary_stl(src_dir / "meshes" / "base.stl", _box_triangles(100.0, 80.0, 20.0, (-50.0, -40.0, 0.0)))
    _write_binary_stl(src_dir / "meshes" / "arm.stl", _box_triangles(20.0, 20.0, 80.0, (-10.0, -10.0, 10.0)))
    _write_binary_stl(src_dir / "meshes" / "tip.stl", _box_triangles(20.0, 20.0, 20.0, (-10.0, -10.0, 0.0)))

    urdf_src = src_dir / "mini_arm.urdf"
    urdf_src.write_text(
        """<robot name="mini_arm">
  <link name="base_link">
    <inertial><origin xyz="0 0 0.01"/><mass value="0.5"/><inertia ixx="5e-4" iyy="5e-4" izz="8e-4" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/base.stl" scale="0.001 0.001 0.001"/></geometry></visual>
    <collision><geometry><mesh filename="meshes/base.stl" scale="0.001 0.001 0.001"/></geometry></collision>
  </link>
  <link name="arm_link">
    <inertial><origin xyz="0 0 0.05"/><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="5e-5" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/arm.stl" scale="0.001 0.001 0.001"/></geometry></visual>
    <collision><geometry><mesh filename="meshes/arm.stl" scale="0.001 0.001 0.001"/></geometry></collision>
  </link>
  <link name="tip_link">
    <inertial><origin xyz="0 0 0.01"/><mass value="0.05"/><inertia ixx="2e-5" iyy="2e-5" izz="2e-5" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/tip.stl" scale="0.001 0.001 0.001"/></geometry></visual>
    <collision><geometry><mesh filename="meshes/tip.stl" scale="0.001 0.001 0.001"/></geometry></collision>
  </link>
  <joint name="arm_hinge" type="revolute">
    <origin xyz="0 0 0.03" rpy="0 0 0"/>
    <parent link="base_link"/>
    <child link="arm_link"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.4" upper="0.4" effort="2.0" velocity="6.0"/>
  </joint>
  <joint name="tip_weld" type="fixed">
    <origin xyz="0 0 0.095" rpy="0 0 0"/>
    <parent link="arm_link"/>
    <child link="tip_link"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    dest = scaffold_urdf_object(urdf_src, name="mini_arm", objects_dir=objects_dir)
    # Tighten actuator ctrlrange to match clean non-colliding sweep.
    cfg_path = dest / "object.yaml"
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["episode_steps"] = 20
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    monkeypatch.setenv("ITWALKS_OBJECTS_DIR", str(objects_dir))
    ckpt = train_ppo(
        "mini_arm",
        config=PPOConfig(
            total_timesteps=64,
            num_envs=1,
            num_steps=32,
            num_minibatches=2,
            update_epochs=1,
            hidden_dim=16,
            seed=0,
            checkpoint_dir=str(ckpt_dir),
            eval_interval=0,
        ),
    )
    assert ckpt.is_file()

    runner = CliRunner()

    # Passing trained rollout + --check-limits -> exit code 0 & valid JSON payload.
    res_ok = runner.invoke(
        cli_app,
        [
            "check-collision",
            "mini_arm",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--steps",
            "12",
            "--sample-every",
            "2",
            "--check-limits",
            "--json",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    payload = json.loads(res_ok.output)
    assert payload["ok"] is True
    assert payload["policy_mode"] == "deterministic"
    assert payload["checked_rollout_frames"] == 6
    assert payload["checked_limit_corners"] == 2
    assert payload["total_collisions"] == 0
    assert payload["min_non_mating_clearance_mm"] > 50.0

    # Passing text report mode.
    res_text = runner.invoke(
        cli_app,
        [
            "check-collision",
            "mini_arm",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--steps",
            "8",
            "--sample-every",
            "2",
        ],
    )
    assert res_text.exit_code == 0, res_text.output
    assert "[PASS]" in res_text.output
    assert "tip_link" in res_text.output

    # Failing on real intersection exits with code 1 (both text and --json!).
    monkeypatch.delenv("ITWALKS_OBJECTS_DIR")
    res_fail_json = runner.invoke(
        cli_app,
        ["check-collision", "real_desk_lamp", "--no-rollout", "--check-limits", "--json"],
    )
    assert res_fail_json.exit_code == 1
    fail_payload = json.loads(res_fail_json.output)
    assert fail_payload["ok"] is False
    assert fail_payload["total_collisions"] > 0

    # MJCF objects and missing files exit cleanly with code 1.
    res_mjcf = runner.invoke(cli_app, ["check-collision", "3d_printer", "--no-rollout"])
    assert res_mjcf.exit_code == 1
    assert "supports URDF models only" in res_mjcf.output

    res_missing = runner.invoke(
        cli_app, ["check-collision", "/tmp/definitely_missing_model.urdf"]
    )
    assert res_missing.exit_code == 1
    assert "URDF file not found" in res_missing.output
