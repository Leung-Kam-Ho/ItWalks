"""Tests for analytic-primitive URDF to STEP CAD export."""

from __future__ import annotations

import builtins
import math
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from itwalks.cli import app as cli_app
from itwalks.step_export import (
    _axis_angle_to_extrinsic_xyz_deg,
    export_urdf_to_step,
    parse_joint_overrides,
)

bd = pytest.importorskip("build123d")


def _euler_xyz_matrix(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


@pytest.mark.parametrize(
    ("axis", "angle"),
    [
        ((1.0, 0.0, 0.0), 0.75),
        ((0.0, 1.0, 0.0), -0.45),
        ((0.0, 1.0, 0.0), math.pi / 2),  # positive pitch gimbal lock
        ((0.0, 1.0, 0.0), -math.pi / 2),  # negative pitch gimbal lock
        ((0.0, 0.0, 1.0), 1.9),
        ((1.0, 2.0, -3.0), 1.23),
    ],
)
def test_axis_angle_to_extrinsic_xyz_matches_rodrigues(
    axis: tuple[float, float, float], angle: float
) -> None:
    roll_deg, pitch_deg, yaw_deg = _axis_angle_to_extrinsic_xyz_deg(axis, angle)
    reconstructed = _euler_xyz_matrix(roll_deg, pitch_deg, yaw_deg)

    u = np.asarray(axis, dtype=np.float64)
    u /= np.linalg.norm(u)
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    expected = np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
    np.testing.assert_allclose(reconstructed, expected, atol=1e-9)


def test_export_desk_lamp_st3215_links_and_assembly(tmp_path: Path) -> None:
    result = export_urdf_to_step("desk_lamp_st3215", output_dir=tmp_path)

    assert result.source_name == "desk_lamp_st3215"
    assert result.robot_name == "desk_lamp_st3215"
    assert result.scale == pytest.approx(1000.0)
    assert result.geometry_source == "visual"
    assert set(result.link_files) == {"base_link", "lower_arm", "upper_arm", "shade_head"}
    assert result.assembly_file == tmp_path / "desk_lamp_st3215_assembly.step"
    assert len(result.files) == 5

    expected_counts = {
        "base_link": 4,
        "lower_arm": 5,
        "upper_arm": 4,
        "shade_head": 7,
    }
    for link_name, expected_solids in expected_counts.items():
        path = result.link_files[link_name]
        assert path.is_file()
        shape = bd.import_step(str(path))
        solids = shape.solids()
        assert len(solids) == expected_solids
        assert all(s.is_valid for s in solids)

    # Check exact analytical bounds (in mm) on base_link and lower_arm.
    base_bb = bd.import_step(str(result.link_files["base_link"])).bounding_box()
    assert base_bb.min.X == pytest.approx(-95.0, abs=0.1)
    assert base_bb.max.X == pytest.approx(95.0, abs=0.1)
    assert base_bb.min.Z == pytest.approx(-11.0, abs=0.1)
    assert base_bb.max.Z == pytest.approx(26.0, abs=0.1)

    lower_bb = bd.import_step(str(result.link_files["lower_arm"])).bounding_box()
    assert lower_bb.min.Z == pytest.approx(-12.0, abs=0.1)
    assert lower_bb.max.Z == pytest.approx(250.0, abs=0.1)

    # Check assembly solid count, validity, and SI_UNIT(MILLI, METRE) + color metadata.
    asm_shape = bd.import_step(str(result.assembly_file))
    assert len(asm_shape.solids()) == sum(expected_counts.values())
    assert all(s.is_valid for s in asm_shape.solids())
    step_text = result.link_files["base_link"].read_text(encoding="utf-8")
    assert "SI_UNIT(.MILLI.,.METRE.)" in step_text
    assert "COLOUR_RGB" in step_text


def test_export_collision_geometry_fuse_and_custom_scale(tmp_path: Path) -> None:
    res_col = export_urdf_to_step(
        "desk_lamp_st3215",
        output_dir=tmp_path / "col_half",
        geometry="collision",
        scale=500.0,
        export_assembly=False,
    )
    assert res_col.assembly_file is None
    assert len(res_col.link_files) == 4
    # At half scale (500 mm/m), base_link collision cylinder (r=0.095 m) has radius 47.5 mm.
    base_shape = bd.import_step(str(res_col.link_files["base_link"]))
    assert len(base_shape.solids()) == 1
    assert base_shape.bounding_box().max.X == pytest.approx(47.5, abs=0.2)

    res_fused = export_urdf_to_step(
        "desk_lamp_st3215",
        output_dir=tmp_path / "fused",
        fuse_links=True,
        export_assembly=False,
    )
    # base_link's 4 touching cylinders/servo fuse into 1 solid.
    fused_base = bd.import_step(str(res_fused.link_files["base_link"]))
    assert len(fused_base.solids()) == 1
    assert fused_base.solids()[0].is_valid


def test_export_direct_urdf_path_with_prismatic_and_revolute_joint_overrides(
    tmp_path: Path,
) -> None:
    urdf_path = tmp_path / "mini_rig.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="mini_rig">
  <link name="world"/>
  <link name="base">
    <visual name="base_block">
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.10 0.10 0.02"/></geometry>
      <material name="red"><color rgba="0.9 0.1 0.1 1.0"/></material>
    </visual>
  </link>
  <joint name="world_to_base" type="fixed">
    <parent link="world"/>
    <child link="base"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>
  <link name="slider">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><sphere radius="0.02"/></geometry>
    </visual>
  </link>
  <joint name="slide_x" type="prismatic">
    <parent link="base"/>
    <child link="slider"/>
    <origin xyz="0 0 0.05" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
  </joint>
  <link name="arm">
    <visual>
      <origin xyz="0.05 0 0" rpy="0 1.5707963268 0"/>
      <geometry><cylinder radius="0.01" length="0.10"/></geometry>
    </visual>
  </link>
  <joint name="hinge_y" type="revolute">
    <parent link="slider"/>
    <child link="arm"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    # Slide +0.20 m along +X, then pitch arm -90 deg around Y (arm tip points +Z by +0.10 m).
    result = export_urdf_to_step(
        urdf_path,
        output_dir=tmp_path / "out",
        joint_positions={"slide_x": 0.20, "hinge_y": -math.pi / 2},
    )
    # Empty `world` link is skipped from link_files while preserving kinematic tree.
    assert set(result.link_files) == {"base", "slider", "arm"}
    assert "base_block" in result.link_files["base"].read_text(encoding="utf-8")

    asm_bb = bd.import_step(str(result.assembly_file)).bounding_box()
    # Slider sits at x = +200 mm (radius 20 -> max X = 220 mm); arm reaches z = 50 + 100 = 150 mm.
    assert asm_bb.max.X == pytest.approx(220.0, abs=0.2)
    assert asm_bb.max.Z == pytest.approx(150.0, abs=0.2)


def test_export_error_cases_and_missing_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MJCF object is rejected clearly.
    with pytest.raises(ValueError, match="URDF"):
        export_urdf_to_step("3d_printer", output_dir=tmp_path / "mjcf")

    # Mesh-based URDF (real_desk_lamp) is rejected with an actionable message.
    with pytest.raises(ValueError, match="<mesh"):
        export_urdf_to_step("real_desk_lamp", output_dir=tmp_path / "mesh")

    # Unknown joint name fails clearly.
    with pytest.raises(ValueError, match="Unknown joint"):
        export_urdf_to_step(
            "desk_lamp_st3215",
            output_dir=tmp_path / "bad_joint",
            joint_positions={"nonexistent_joint": 0.5},
        )

    # Disabling both links and assembly fails clearly.
    with pytest.raises(ValueError, match="At least one"):
        export_urdf_to_step(
            "desk_lamp_st3215",
            output_dir=tmp_path / "none",
            export_links=False,
            export_assembly=False,
        )

    # Joint override parser validation.
    assert parse_joint_overrides(["a=0.5", "b=-1.25"]) == {"a": 0.5, "b": -1.25}
    with pytest.raises(ValueError, match="NAME=VALUE"):
        parse_joint_overrides(["missing_equals"])
    with pytest.raises(ValueError, match="not a float"):
        parse_joint_overrides(["a=notanumber"])

    # Simulate missing optional build123d dependency.
    real_import = builtins.__import__

    def _block_build123d(name: str, *args, **kwargs):
        if name == "build123d" or name.startswith("build123d."):
            raise ImportError("simulated missing build123d")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_build123d)
    with pytest.raises(ImportError, match="uv sync --extra cad"):
        export_urdf_to_step("laptop", output_dir=tmp_path / "no_cad")


def test_cli_export_step_smoke_and_errors(tmp_path: Path) -> None:
    runner = CliRunner()
    out_dir = tmp_path / "cli_out"
    res = runner.invoke(
        cli_app,
        [
            "export-step",
            "desk_lamp_st3215",
            "--out",
            str(out_dir),
            "--joint",
            "lower_arm_hinge=0.2",
            "--no-links",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "desk_lamp_st3215_assembly.step").is_file()
    assert not (out_dir / "base_link.step").exists()

    bad = runner.invoke(cli_app, ["export-step", "3d_printer", "--out", str(tmp_path / "bad")])
    assert bad.exit_code == 1
    assert "URDF" in bad.output
