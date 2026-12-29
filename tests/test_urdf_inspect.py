"""Tests for `itwalks inspect-urdf` CAD mass, density, slicer infill, CoM, and IMU audit."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from itwalks.cli import app as cli_app
from itwalks.urdf_inspect import format_urdf_inspect_report, inspect_urdf


def _box_triangles(
    dx: float,
    dy: float,
    dz: float,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]:
    """Return 12 outward-wound triangles for an axis-aligned box of size (dx, dy, dz)."""
    ox, oy, oz = offset
    x0, x1 = ox, ox + dx
    y0, y1 = oy, oy + dy
    z0, z1 = oz, oz + dz
    v = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0, y0, z1),
        (x1, y0, z1),
        (x1, y1, z1),
        (x0, y1, z1),
    ]
    faces = [
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (2, 3, 7),
        (2, 7, 6),
        (0, 4, 7),
        (0, 7, 3),
        (1, 2, 6),
        (1, 6, 5),
    ]
    return [(v[a], v[b], v[c]) for a, b, c in faces]


def _write_binary_stl(
    path: Path,
    tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]],
) -> None:
    buf = bytearray(80)
    buf += struct.pack("<I", len(tris))
    for v0, v1, v2 in tris:
        buf += struct.pack("<3f3f3f3fH", 0.0, 0.0, 0.0, *v0, *v1, *v2, 0)
    path.write_bytes(bytes(buf))


def _write_ascii_stl(
    path: Path,
    tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]],
) -> None:
    lines = ["solid box"]
    for v0, v1, v2 in tris:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        lines.append(f"      vertex {v0[0]} {v0[1]} {v0[2]}")
        lines.append(f"      vertex {v1[0]} {v1[1]} {v1[2]}")
        lines.append(f"      vertex {v2[0]} {v2[1]} {v2[2]}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid box")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_inspect_real_desk_lamp_by_name_and_path() -> None:
    res_name = inspect_urdf("real_desk_lamp")
    res_path = inspect_urdf(Path("objects/real_desk_lamp/model.urdf"))

    assert res_name.ok is True
    assert res_name.source_name == "real_desk_lamp"
    assert res_path.source_name == "real_desk_lamp"
    assert res_name.total_mass_g == pytest.approx(792.60, abs=0.2)
    assert res_path.total_mass_g == pytest.approx(res_name.total_mass_g, abs=1e-6)
    assert len(res_name.links) == 23
    assert len(res_name.rigid_groups) == 4
    assert res_name.suspicious_steel_links == []

    groups = {g.name: g for g in res_name.rigid_groups}
    assert groups["base_link"].mass_g == pytest.approx(481.17, abs=0.2)
    assert len(groups["base_link"].links) == 6
    assert groups["tube_servo_mount_1_1"].parent_joint == "lower_arm_hinge"
    assert groups["tube_servo_mount_1_1"].mass_g == pytest.approx(117.05, abs=0.2)
    assert groups["tube_servo_mount_1"].parent_joint == "upper_arm_hinge"
    assert groups["tube_servo_mount_1"].mass_g == pytest.approx(113.90, abs=0.2)
    assert groups["servo_head_mount_1"].parent_joint == "shade_hinge"
    assert groups["servo_head_mount_1"].mass_g == pytest.approx(80.48, abs=0.2)

    # Standing CoM & floor height match CAD audit figures.
    assert res_name.standing_com_urdf_m[0] * 1000.0 == pytest.approx(0.28, abs=0.05)
    assert res_name.standing_com_urdf_m[1] * 1000.0 == pytest.approx(0.57, abs=0.05)
    assert res_name.min_z_m is not None
    assert res_name.min_z_m * 1000.0 == pytest.approx(-14.0, abs=0.05)
    assert res_name.standing_com_above_floor_m is not None
    assert res_name.standing_com_above_floor_m[2] * 1000.0 == pytest.approx(111.06, abs=0.1)

    # Actuated joints, world axes, floor height, and segment lengths.
    joints = {j.name: j for j in res_name.actuated_joints}
    assert list(joints) == ["lower_arm_hinge", "upper_arm_hinge", "shade_hinge"]
    assert joints["lower_arm_hinge"].z_above_floor_m is not None
    assert joints["lower_arm_hinge"].z_above_floor_m * 1000.0 == pytest.approx(48.25, abs=0.1)
    assert joints["lower_arm_hinge"].parent_actuated_joint is None
    assert joints["upper_arm_hinge"].parent_actuated_joint == "lower_arm_hinge"
    assert joints["upper_arm_hinge"].segment_length_from_parent_m == pytest.approx(0.25305, abs=5e-4)
    assert joints["shade_hinge"].parent_actuated_joint == "upper_arm_hinge"
    assert joints["shade_hinge"].segment_length_from_parent_m == pytest.approx(0.21616, abs=5e-4)
    assert joints["shade_hinge"].planar_segment_length_from_parent_m == pytest.approx(0.21305, abs=5e-4)
    for jnt in joints.values():
        np.testing.assert_allclose(jnt.world_axis, [0.0, 1.0, 0.0], atol=1e-4)

    # IMU orientation check uses object.yaml imu_body for both name & sibling path lookups.
    for res in (res_name, res_path):
        assert res.imu_audit.link_name == "h30_imu_1"
        assert res.imu_audit.source == "object_yaml"
        assert res.imu_audit.status == "OK"
        assert res.imu_audit.ok is True
        assert res.imu_audit.rot_z_dot == pytest.approx(1.0, abs=1e-6)
        np.testing.assert_allclose(res.imu_audit.gravity_local, [0.0, 0.0, -1.0], atol=1e-6)

    report = format_urdf_inspect_report(res_name)
    assert "ItWalks URDF Hardware Audit: real_desk_lamp" in report
    assert "[PASS]" in report
    assert "h30_imu_1" in report
    assert "253.1" in report


@pytest.mark.parametrize("stl_format", ["binary", "ascii"])
def test_stl_volume_slicer_infill_steel_flag_and_thin_wall(
    tmp_path: Path, stl_format: str
) -> None:
    meshes = tmp_path / "meshes"
    meshes.mkdir()

    # 20x20x20 mm cube (V = 8 cm³, A = 24 cm², h = 2V/A = 6.6667 mm), shifted far from origin.
    cube_tris = _box_triangles(20.0, 20.0, 20.0, offset=(500.0, -300.0, 250.0))
    # 20x20x1 mm thin plate (V = 0.4 cm³, A = 8.8 cm², h = 0.909 mm < 2*0.8 mm -> 100% solid).
    plate_tris = _box_triangles(20.0, 20.0, 1.0)

    cube_stl = meshes / "cube.stl"
    plate_stl = meshes / "plate.stl"
    if stl_format == "binary":
        _write_binary_stl(cube_stl, cube_tris)
        _write_binary_stl(plate_stl, plate_tris)
    else:
        _write_ascii_stl(cube_stl, cube_tris)
        _write_ascii_stl(plate_stl, plate_tris)

    # Steel cube: 8 cm³ * 7.85 g/cm³ = 62.8 g (0.0628 kg) -> must trigger > 5 g/cm³ steel warning.
    # PLA plate: 0.4 cm³ * 1.24 g/cm³ = 0.496 g (0.000496 kg) -> OK.
    urdf_path = tmp_path / "slicer_test.urdf"
    urdf_path.write_text(
        """<robot name="slicer_test">
  <link name="steel_cube">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.0628"/>
      <inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/cube.stl" scale="0.001 0.001 0.001"/></geometry>
    </visual>
  </link>
  <link name="thin_plate">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.000496"/>
      <inertia ixx="1e-7" iyy="1e-7" izz="1e-7" ixy="0" ixz="0" iyz="0"/>
    </inertial>
    <visual>
      <geometry><mesh filename="meshes/plate.stl" scale="0.001 0.001 0.001"/></geometry>
    </visual>
  </link>
  <joint name="weld" type="fixed">
    <origin xyz="0 0 0.02" rpy="0 0 0"/>
    <parent link="steel_cube"/>
    <child link="thin_plate"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    res = inspect_urdf(urdf_path, infill=0.15, filament_density_g_cm3=1.24, nozzle_mm=0.4)
    assert res.ok is False
    assert res.suspicious_steel_links == ["steel_cube"]
    assert len(res.rigid_groups) == 1
    assert res.rigid_groups[0].suspicious_links == ["steel_cube"]

    by_name = {item.name: item for item in res.links}
    cube = by_name["steel_cube"]
    plate = by_name["thin_plate"]

    assert cube.volume_cm3 == pytest.approx(8.0, rel=1e-5)
    assert cube.surface_area_cm2 == pytest.approx(24.0, rel=1e-5)
    assert cube.mean_wall_thickness_mm == pytest.approx(20.0 / 3.0, rel=1e-5)
    assert cube.inferred_density_g_cm3 == pytest.approx(7.85, rel=1e-4)
    assert cube.suspicious_steel is True

    # Exact slicer formula check on cube: h = 20/3 mm; 2p -> 2t = 1.6 mm -> f_shell = 0.24;
    # 3p -> 2t = 2.4 mm -> f_shell = 0.36.
    expected_2p = 8.0 * 1.24 * (0.24 + 0.76 * 0.15)
    expected_3p = 8.0 * 1.24 * (0.36 + 0.64 * 0.15)
    assert cube.print_mass_2p_g == pytest.approx(expected_2p, rel=1e-5)
    assert cube.print_mass_3p_g == pytest.approx(expected_3p, rel=1e-5)

    # Thin plate has h = 2*0.4 / 8.8 * 10 = 0.9091 mm < 1.6 mm -> prints 100% solid.
    assert plate.volume_cm3 == pytest.approx(0.4, rel=1e-5)
    assert plate.surface_area_cm2 == pytest.approx(8.8, rel=1e-5)
    assert plate.mean_wall_thickness_mm == pytest.approx(10.0 / 11.0, rel=1e-5)
    assert plate.suspicious_steel is False
    assert plate.print_mass_2p_g == pytest.approx(0.4 * 1.24, rel=1e-5)
    assert plate.print_mass_3p_g == pytest.approx(0.4 * 1.24, rel=1e-5)

    # Raising infill increases cube slicer mass monotonically; 100% infill equals solid PLA.
    res_hi = inspect_urdf(urdf_path, infill=0.35, filament_density_g_cm3=1.24, nozzle_mm=0.4)
    cube_hi = {item.name: item for item in res_hi.links}["steel_cube"]
    assert cube_hi.print_mass_2p_g is not None and cube.print_mass_2p_g is not None
    assert cube_hi.print_mass_2p_g > cube.print_mass_2p_g

    res_solid = inspect_urdf(urdf_path, infill=1.0, filament_density_g_cm3=1.24, nozzle_mm=0.4)
    cube_solid = {item.name: item for item in res_solid.links}["steel_cube"]
    assert cube_solid.print_mass_2p_g == pytest.approx(8.0 * 1.24, rel=1e-5)
    assert cube_solid.print_mass_3p_g == pytest.approx(8.0 * 1.24, rel=1e-5)

    # Raising steel threshold clears the flag.
    res_relaxed = inspect_urdf(urdf_path, steel_threshold_g_cm3=9.0)
    assert res_relaxed.suspicious_steel_links == []
    assert res_relaxed.ok is True

    report = format_urdf_inspect_report(res)
    assert "[STEEL?]" in report
    assert "WARN: >5.0 g/cm³ (steel?)" in report


def test_imu_orientation_detects_inverted_and_tilted_frames(tmp_path: Path) -> None:
    urdf_path = tmp_path / "imu_audit.urdf"
    urdf_path.write_text(
        f"""<robot name="imu_audit">
  <link name="base_link">
    <inertial><mass value="0.2"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="0.1 0.1 0.02"/></geometry></visual>
  </link>
  <link name="imu_board">
    <inertial><mass value="0.01"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="0.02 0.02 0.005"/></geometry></visual>
  </link>
  <link name="side_sensor">
    <inertial><mass value="0.01"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><box size="0.02 0.02 0.005"/></geometry></visual>
  </link>
  <joint name="j_imu" type="fixed">
    <origin xyz="0 0 0.01" rpy="{math.pi} 0 0"/>
    <parent link="base_link"/>
    <child link="imu_board"/>
  </joint>
  <joint name="j_side" type="fixed">
    <origin xyz="0.05 0 0" rpy="0 {math.pi / 2} 0"/>
    <parent link="base_link"/>
    <child link="side_sensor"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    # Standalone URDF auto-detects `imu_board` and catches the 180° flip.
    res_inv = inspect_urdf(urdf_path)
    assert res_inv.imu_audit.link_name == "imu_board"
    assert res_inv.imu_audit.source == "auto_detected"
    assert res_inv.imu_audit.status == "INVERTED"
    assert res_inv.imu_audit.ok is False
    assert res_inv.imu_audit.rot_z_dot == pytest.approx(-1.0, abs=1e-6)
    assert res_inv.imu_audit.tilt_deg == pytest.approx(180.0, abs=1e-4)
    np.testing.assert_allclose(res_inv.imu_audit.gravity_local, [0.0, 0.0, 1.0], atol=1e-6)
    assert res_inv.ok is False

    # Explicit --imu-body on the 90°-tilted link reports TILTED.
    res_tilt = inspect_urdf(urdf_path, imu_body="side_sensor")
    assert res_tilt.imu_audit.source == "cli"
    assert res_tilt.imu_audit.status == "TILTED"
    assert res_tilt.imu_audit.ok is False
    assert res_tilt.imu_audit.tilt_deg == pytest.approx(90.0, abs=1e-4)

    # Explicit --imu-body on upright base_link passes.
    res_ok = inspect_urdf(urdf_path, imu_body="base_link")
    assert res_ok.imu_audit.status == "OK"
    assert res_ok.imu_audit.ok is True
    assert res_ok.ok is True

    with pytest.raises(ValueError, match="Unknown --imu-body"):
        inspect_urdf(urdf_path, imu_body="nonexistent_link")


def test_inspect_primitive_urdfs_and_missing_mesh_warning(tmp_path: Path) -> None:
    # Analytic primitive URDF with serial chain (desk_lamp_st3215)
    lamp = inspect_urdf("desk_lamp_st3215")
    assert lamp.ok is True
    assert lamp.total_mass_g == pytest.approx(735.0, abs=0.1)
    lamp_joints = {j.name: j for j in lamp.actuated_joints}
    assert lamp_joints["upper_arm_hinge"].segment_length_from_parent_m == pytest.approx(0.250, abs=1e-4)
    assert lamp_joints["shade_hinge"].segment_length_from_parent_m == pytest.approx(0.210, abs=1e-4)

    # Analytic primitive URDF with branching prismatic joints (filing_cabinet)
    cab = inspect_urdf("filing_cabinet")
    assert cab.ok is True
    assert all(j.joint_type == "prismatic" for j in cab.actuated_joints)
    assert all(j.parent_actuated_joint is None for j in cab.actuated_joints)

    # Missing STL mesh records a warning instead of crashing.
    broken = tmp_path / "missing_mesh.urdf"
    broken.write_text(
        """<robot name="missing_mesh">
  <link name="base">
    <inertial><mass value="0.1"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/does_not_exist.stl"/></geometry></visual>
  </link>
</robot>
""",
        encoding="utf-8",
    )
    res_missing = inspect_urdf(broken)
    assert res_missing.links[0].volume_cm3 is None
    assert res_missing.links[0].geometry_kind == "missing"
    assert any("missing mesh file" in w for w in res_missing.warnings)


def test_cli_inspect_urdf_text_json_and_errors() -> None:
    runner = CliRunner()

    res_text = runner.invoke(cli_app, ["inspect-urdf", "real_desk_lamp"])
    assert res_text.exit_code == 0, res_text.output
    assert "ItWalks URDF Hardware Audit: real_desk_lamp" in res_text.output
    assert "Rigid Groups (Fixed-Joint Welds)" in res_text.output
    assert "Per-Link Mass, Density & 3D-Print Slicer Audit" in res_text.output
    assert "Standing CoM & IMU Orientation Check" in res_text.output

    res_json = runner.invoke(
        cli_app,
        [
            "inspect-urdf",
            "real_desk_lamp",
            "--infill",
            "0.25",
            "--nozzle",
            "0.4",
            "--filament-density",
            "1.24",
            "--json",
        ],
    )
    assert res_json.exit_code == 0, res_json.output
    payload = json.loads(res_json.output)
    assert payload["source_name"] == "real_desk_lamp"
    assert payload["infill"] == pytest.approx(0.25)
    assert payload["ok"] is True
    assert len(payload["links"]) == 23
    assert len(payload["rigid_groups"]) == 4
    assert payload["imu_audit"]["link_name"] == "h30_imu_1"

    # MJCF objects fail cleanly with exit code 1.
    res_mjcf = runner.invoke(cli_app, ["inspect-urdf", "3d_printer"])
    assert res_mjcf.exit_code == 1
    assert "supports URDF models only" in res_mjcf.output

    # Missing file path fails cleanly with exit code 1.
    res_missing = runner.invoke(cli_app, ["inspect-urdf", "/tmp/definitely_missing_model.urdf"])
    assert res_missing.exit_code == 1
    assert "URDF file not found" in res_missing.output
