"""Export trained ItWalks policies to dependency-free C99, JSON, and Python artifacts."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from itwalks.bundle_templates import (
    BUNDLE_APP_SOURCE,
    BUNDLE_GITIGNORE,
    H30_IMU_BRIDGE_SOURCE,
    HARDWARE_SOURCE,
    POLICY_ENGINE_SOURCE,
    ROS2_IMU_BRIDGE_SOURCE,
    SIM_VIEWER_SOURCE,
    render_bundle_pyproject,
    render_bundle_readme,
)
from itwalks.ppo import (
    default_checkpoint_path,
    load_policy,
    resolve_checkpoint_phase_clock_hz,
    warn_on_ctrlrange_drift,
)
from itwalks.registry import (
    DEFAULT_PHASE_CLOCK_HZ,
    ObsMode,
    format_cli_target,
    get_object_spec,
    list_object_actions,
    validate_action_name,
    validate_obs_mode,
    validate_phase_clock_hz,
)
from itwalks.scene_builder import (
    build_single_object_model,
    describe_observation_layout,
    extract_actuator_labels,
    extract_ctrlrange,
)
from itwalks.st3215_bridge import extract_urdf_joint_offsets_deg

_OBS_CLIP = 10.0
_JOINT_VEL_CLIP = 20.0
_OBS_MODE_IDS: dict[ObsMode, int] = {"full": 0, "imu": 1, "servo_only": 2}


@dataclass(frozen=True)
class ExportResult:
    """Summary of exported policy artifacts."""

    output_dir: Path
    object_name: str
    obs_mode: ObsMode
    obs_dim: int
    act_dim: int
    hidden_dim: int
    fp32_bytes: int
    files: tuple[Path, ...]
    imu_body: str | None = None
    phase_clock_hz: tuple[float, float] = DEFAULT_PHASE_CLOCK_HZ
    action: str | None = None


def default_export_dir(object_name: str, action: str | None = None) -> Path:
    """Return the default export directory for an object (and optional named action)."""
    base = Path("exports") / object_name
    if action is not None:
        return base / validate_action_name(action)
    return base


def _c_float(value: float) -> str:
    val = float(np.float32(value))
    if val == 0.0:
        return "0.0f"
    text = f"{val:.9g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}f"


def _format_c_array(name: str, values: np.ndarray, per_line: int = 8) -> str:
    flat = np.asarray(values, dtype=np.float32).ravel()
    lines = [f"static const float {name}[{flat.size}] = {{"]
    for start in range(0, flat.size, per_line):
        chunk = ", ".join(_c_float(float(v)) for v in flat[start : start + per_line])
        suffix = "," if start + per_line < flat.size else ""
        lines.append(f"    {chunk}{suffix}")
    lines.append("};")
    return "\n".join(lines)


def _infer_actuator_type(model: mujoco.MjModel, aid: int) -> str:
    if int(model.actuator_biastype[aid]) == int(mujoco.mjtBias.mjBIAS_AFFINE):
        return "position" if float(model.actuator_biasprm[aid, 1]) != 0.0 else "velocity"
    return "motor"


def _render_c_header(payload: dict[str, Any]) -> str:
    obs_mode: ObsMode = payload["obs_mode"]
    imu_body = payload.get("imu_body")
    imu_body_label = str(imu_body) if imu_body is not None else "root_body"
    phase_clock_hz = validate_phase_clock_hz(
        payload.get("phase_clock_hz", DEFAULT_PHASE_CLOCK_HZ)
    )
    obs_dim = int(payload["obs_dim"])
    act_dim = int(payload["act_dim"])
    hidden_dim = int(payload["hidden_dim"])
    num_joints = int(payload["num_joints"])
    ctrl_low = np.asarray([a["ctrl_low"] for a in payload["actuators"]], dtype=np.float32)
    ctrl_high = np.asarray([a["ctrl_high"] for a in payload["actuators"]], dtype=np.float32)
    obs_mean = np.asarray(payload["normalization"]["mean"], dtype=np.float32)
    obs_inv_std = np.asarray(payload["normalization"]["inv_std"], dtype=np.float32)
    w0 = np.asarray(payload["layers"][0]["weight"], dtype=np.float32)
    b0 = np.asarray(payload["layers"][0]["bias"], dtype=np.float32)
    w1 = np.asarray(payload["layers"][1]["weight"], dtype=np.float32)
    b1 = np.asarray(payload["layers"][1]["bias"], dtype=np.float32)
    w2 = np.asarray(payload["layers"][2]["weight"], dtype=np.float32)
    b2 = np.asarray(payload["layers"][2]["bias"], dtype=np.float32)

    layout_defines = []
    for field in payload["obs_layout"]:
        key = str(field["name"]).upper()
        layout_defines.append(f"#define ITWALKS_OBS_OFFSET_{key} {int(field['start'])}")
        layout_defines.append(f"#define ITWALKS_OBS_SIZE_{key} {int(field['size'])}")

    if obs_mode == "servo_only":
        step_signature = """static inline void itwalks_policy_step(
    itwalks_policy_state_t *state,
    const float *joint_pos,
    const float *joint_vel,
    float dt,
    float *ctrl_out
)"""
        pack_body = """    for (int i = 0; i < ITWALKS_NUM_JOINTS; ++i) {
        obs[idx++] = joint_pos[i];
    }
    for (int i = 0; i < ITWALKS_NUM_JOINTS; ++i) {
        obs[idx++] = itwalks_clampf(joint_vel[i], -ITWALKS_JVEL_CLIP, ITWALKS_JVEL_CLIP);
    }"""
    elif obs_mode == "imu":
        step_signature = """static inline void itwalks_policy_step(
    itwalks_policy_state_t *state,
    const float gravity_local[3],
    const float ang_vel_local[3],
    const float *joint_pos,
    const float *joint_vel,
    float dt,
    float *ctrl_out
)"""
        pack_body = """    for (int i = 0; i < 3; ++i) {
        obs[idx++] = gravity_local[i];
    }
    for (int i = 0; i < 3; ++i) {
        obs[idx++] = ang_vel_local[i];
    }
    for (int i = 0; i < ITWALKS_NUM_JOINTS; ++i) {
        obs[idx++] = joint_pos[i];
    }
    for (int i = 0; i < ITWALKS_NUM_JOINTS; ++i) {
        obs[idx++] = itwalks_clampf(joint_vel[i], -ITWALKS_JVEL_CLIP, ITWALKS_JVEL_CLIP);
    }"""
    else:
        step_signature = """static inline void itwalks_policy_step(
    itwalks_policy_state_t *state,
    float z,
    const float gravity_local[3],
    const float lin_vel_local[3],
    const float ang_vel_local[3],
    const float *joint_pos,
    const float *joint_vel,
    float dt,
    float *ctrl_out
)"""
        pack_body = """    obs[idx++] = z;
    for (int i = 0; i < 3; ++i) {
        obs[idx++] = gravity_local[i];
    }
    for (int i = 0; i < 3; ++i) {
        obs[idx++] = lin_vel_local[i];
    }
    for (int i = 0; i < 3; ++i) {
        obs[idx++] = ang_vel_local[i];
    }
    for (int i = 0; i < ITWALKS_NUM_JOINTS; ++i) {
        obs[idx++] = joint_pos[i];
    }
    for (int i = 0; i < ITWALKS_NUM_JOINTS; ++i) {
        obs[idx++] = itwalks_clampf(joint_vel[i], -ITWALKS_JVEL_CLIP, ITWALKS_JVEL_CLIP);
    }"""

    joint_comment = ", ".join(payload["joints"])
    actuator_comment = ", ".join(
        f"{a['joint']} [{a['ctrl_low']:.4g}, {a['ctrl_high']:.4g}]" for a in payload["actuators"]
    )

    action_name = payload.get("action")
    cli_target = format_cli_target(payload["object_name"], action_name)
    action_comment_line = f" * Action: {action_name}" if action_name is not None else None
    sections = [
        "/*",
        f" * Auto-generated by ItWalks (`itwalks export {cli_target}`).",
        f" * Object: {payload['display_name']} ({payload['object_name']})",
        *([action_comment_line] if action_comment_line is not None else []),
        f" * Observation mode: {obs_mode} (obs_dim={obs_dim}, act_dim={act_dim}, hidden_dim={hidden_dim})",
        f" * IMU body: {imu_body_label}",
        f" * Phase clock: {phase_clock_hz[0]:g} Hz, {phase_clock_hz[1]:g} Hz",
        f" * Control rate: {payload['control_hz']:.2f} Hz (dt={payload['control_dt']:.4f} s)",
        f" * Joints ({num_joints}): {joint_comment}",
        f" * Actuators ({act_dim}): {actuator_comment}",
        " * Zero heap allocations; depends only on <math.h>.",
        " */",
        "#ifndef ITWALKS_POLICY_H",
        "#define ITWALKS_POLICY_H",
        "",
        "#include <math.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        f'#define ITWALKS_OBJECT_NAME "{payload["object_name"]}"',
        f'#define ITWALKS_OBS_MODE "{obs_mode}"',
        f"#define ITWALKS_IMU_BODY {json.dumps(imu_body_label)}",
        "#define ITWALKS_OBS_MODE_FULL 0",
        "#define ITWALKS_OBS_MODE_IMU 1",
        "#define ITWALKS_OBS_MODE_SERVO_ONLY 2",
        f"#define ITWALKS_OBS_MODE_ID {_OBS_MODE_IDS[obs_mode]}",
        "",
        f"#define ITWALKS_OBS_DIM {obs_dim}",
        f"#define ITWALKS_ACT_DIM {act_dim}",
        f"#define ITWALKS_HIDDEN_DIM {hidden_dim}",
        f"#define ITWALKS_NUM_JOINTS {num_joints}",
        f"#define ITWALKS_CONTROL_DT {_c_float(payload['control_dt'])}",
        f"#define ITWALKS_CONTROL_HZ {_c_float(payload['control_hz'])}",
        f"#define ITWALKS_OBS_CLIP {_c_float(_OBS_CLIP)}",
        f"#define ITWALKS_JVEL_CLIP {_c_float(_JOINT_VEL_CLIP)}",
        "#define ITWALKS_TWO_PI 6.28318530717958647692f",
        f"#define ITWALKS_PHASE_CLOCK_HZ_0 {_c_float(phase_clock_hz[0])}",
        f"#define ITWALKS_PHASE_CLOCK_HZ_1 {_c_float(phase_clock_hz[1])}",
        "",
        *layout_defines,
        "",
        _format_c_array("ITWALKS_OBS_MEAN", obs_mean),
        "",
        _format_c_array("ITWALKS_OBS_INV_STD", obs_inv_std),
        "",
        _format_c_array("ITWALKS_CTRL_LOW", ctrl_low),
        "",
        _format_c_array("ITWALKS_CTRL_HIGH", ctrl_high),
        "",
        _format_c_array("ITWALKS_W0", w0),
        "",
        _format_c_array("ITWALKS_B0", b0),
        "",
        _format_c_array("ITWALKS_W1", w1),
        "",
        _format_c_array("ITWALKS_B1", b1),
        "",
        _format_c_array("ITWALKS_W2", w2),
        "",
        _format_c_array("ITWALKS_B2", b2),
        "",
        "typedef struct {",
        "    float prev_action[ITWALKS_ACT_DIM];",
        "    float time_sec;",
        "} itwalks_policy_state_t;",
        "",
        "static inline float itwalks_clampf(float x, float lo, float hi) {",
        "    return fminf(fmaxf(x, lo), hi);",
        "}",
        "",
        "static inline void itwalks_policy_reset(itwalks_policy_state_t *state) {",
        "    for (int i = 0; i < ITWALKS_ACT_DIM; ++i) {",
        "        state->prev_action[i] = 0.0f;",
        "    }",
        "    state->time_sec = 0.0f;",
        "}",
        "",
        "static inline void itwalks_phase_clock(float time_sec, float clock_out[4]) {",
        "    const float a1 = ITWALKS_TWO_PI * ITWALKS_PHASE_CLOCK_HZ_0 * time_sec;",
        "    const float a2 = ITWALKS_TWO_PI * ITWALKS_PHASE_CLOCK_HZ_1 * time_sec;",
        "    clock_out[0] = sinf(a1);",
        "    clock_out[1] = cosf(a1);",
        "    clock_out[2] = sinf(a2);",
        "    clock_out[3] = cosf(a2);",
        "}",
        "",
        "static inline void itwalks_policy_forward(const float *obs, float *action_out) {",
        "    float x[ITWALKS_OBS_DIM];",
        "    float h0[ITWALKS_HIDDEN_DIM];",
        "    float h1[ITWALKS_HIDDEN_DIM];",
        "",
        "    for (int i = 0; i < ITWALKS_OBS_DIM; ++i) {",
        "        const float normed = (obs[i] - ITWALKS_OBS_MEAN[i]) * ITWALKS_OBS_INV_STD[i];",
        "        x[i] = itwalks_clampf(normed, -ITWALKS_OBS_CLIP, ITWALKS_OBS_CLIP);",
        "    }",
        "",
        "    for (int o = 0; o < ITWALKS_HIDDEN_DIM; ++o) {",
        "        float acc = ITWALKS_B0[o];",
        "        const float *row = &ITWALKS_W0[o * ITWALKS_OBS_DIM];",
        "        for (int i = 0; i < ITWALKS_OBS_DIM; ++i) {",
        "            acc += row[i] * x[i];",
        "        }",
        "        h0[o] = tanhf(acc);",
        "    }",
        "",
        "    for (int o = 0; o < ITWALKS_HIDDEN_DIM; ++o) {",
        "        float acc = ITWALKS_B1[o];",
        "        const float *row = &ITWALKS_W1[o * ITWALKS_HIDDEN_DIM];",
        "        for (int i = 0; i < ITWALKS_HIDDEN_DIM; ++i) {",
        "            acc += row[i] * h0[i];",
        "        }",
        "        h1[o] = tanhf(acc);",
        "    }",
        "",
        "    for (int o = 0; o < ITWALKS_ACT_DIM; ++o) {",
        "        float acc = ITWALKS_B2[o];",
        "        const float *row = &ITWALKS_W2[o * ITWALKS_HIDDEN_DIM];",
        "        for (int i = 0; i < ITWALKS_HIDDEN_DIM; ++i) {",
        "            acc += row[i] * h1[i];",
        "        }",
        "        action_out[o] = itwalks_clampf(tanhf(acc), -1.0f, 1.0f);",
        "    }",
        "}",
        "",
        "static inline void itwalks_map_action(const float *action, float *ctrl_out) {",
        "    for (int i = 0; i < ITWALKS_ACT_DIM; ++i) {",
        "        const float a = itwalks_clampf(action[i], -1.0f, 1.0f);",
        "        ctrl_out[i] = 0.5f * (a + 1.0f) * (ITWALKS_CTRL_HIGH[i] - ITWALKS_CTRL_LOW[i])",
        "                      + ITWALKS_CTRL_LOW[i];",
        "    }",
        "}",
        "",
        f"{step_signature} {{",
        "    float obs[ITWALKS_OBS_DIM];",
        "    float action[ITWALKS_ACT_DIM];",
        "    float clock_vals[4];",
        "    int idx = 0;",
        "",
        pack_body,
        "    for (int i = 0; i < ITWALKS_ACT_DIM; ++i) {",
        "        obs[idx++] = state->prev_action[i];",
        "    }",
        "    itwalks_phase_clock(state->time_sec, clock_vals);",
        "    for (int i = 0; i < 4; ++i) {",
        "        obs[idx++] = clock_vals[i];",
        "    }",
        "",
        "    itwalks_policy_forward(obs, action);",
        "    for (int i = 0; i < ITWALKS_ACT_DIM; ++i) {",
        "        state->prev_action[i] = action[i];",
        "    }",
        "    state->time_sec += dt;",
        "    itwalks_map_action(action, ctrl_out);",
        "}",
        "",
        "#ifdef __cplusplus",
        "}",
        "#endif",
        "",
        "#endif /* ITWALKS_POLICY_H */",
        "",
    ]
    return "\n".join(sections)


_PYTHON_RUNNER_SOURCE = '''"""Standalone zero-dependency runner for an exported ItWalks policy.

Requires only the Python standard library (json, math, pathlib) -- no PyTorch,
MuJoCo, NumPy, or ItWalks installation needed.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


class ItWalksPolicy:
    """Pure-Python inference wrapper around an exported ``policy.json``."""

    def __init__(self, policy_path: str | Path | None = None) -> None:
        path = Path(policy_path) if policy_path is not None else Path(__file__).with_name("policy.json")
        self.meta: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        self.object_name: str = str(self.meta["object_name"])
        self.obs_mode: str = str(self.meta["obs_mode"])
        self.imu_body: str | None = self.meta.get("imu_body")
        self.obs_dim: int = int(self.meta["obs_dim"])
        self.act_dim: int = int(self.meta["act_dim"])
        self.hidden_dim: int = int(self.meta["hidden_dim"])
        self.num_joints: int = int(self.meta["num_joints"])
        self.control_dt: float = float(self.meta["control_dt"])
        self.control_hz: float = float(self.meta["control_hz"])
        self.obs_clip: float = float(self.meta["normalization"]["clip"])
        self.joint_vel_clip: float = float(self.meta["joint_vel_clip"])
        raw_clock = self.meta.get("phase_clock_hz", (1.0, 2.5))
        if len(raw_clock) != 2:
            raise ValueError(f"Expected 2 phase_clock_hz entries, got {raw_clock!r}.")
        self.phase_clock_hz: tuple[float, float] = (float(raw_clock[0]), float(raw_clock[1]))

        self._obs_mean: list[float] = [float(x) for x in self.meta["normalization"]["mean"]]
        self._obs_inv_std: list[float] = [float(x) for x in self.meta["normalization"]["inv_std"]]
        self._ctrl_low: list[float] = [float(a["ctrl_low"]) for a in self.meta["actuators"]]
        self._ctrl_high: list[float] = [float(a["ctrl_high"]) for a in self.meta["actuators"]]
        self._layers: list[tuple[list[list[float]], list[float]]] = [
            (
                [[float(v) for v in row] for row in layer["weight"]],
                [float(v) for v in layer["bias"]],
            )
            for layer in self.meta["layers"]
        ]

        self.prev_action: list[float] = [0.0] * self.act_dim
        self.time_sec: float = 0.0

    def reset(self) -> None:
        self.prev_action = [0.0] * self.act_dim
        self.time_sec = 0.0

    def phase_clock(self, time_sec: float) -> list[float]:
        two_pi = 2.0 * math.pi
        f1, f2 = self.phase_clock_hz
        return [
            math.sin(two_pi * f1 * time_sec),
            math.cos(two_pi * f1 * time_sec),
            math.sin(two_pi * f2 * time_sec),
            math.cos(two_pi * f2 * time_sec),
        ]

    def build_obs(
        self,
        joint_pos: Sequence[float],
        joint_vel: Sequence[float],
        *,
        gravity_local: Sequence[float] | None = None,
        ang_vel_local: Sequence[float] | None = None,
        z: float | None = None,
        lin_vel_local: Sequence[float] | None = None,
        prev_action: Sequence[float] | None = None,
        time_sec: float | None = None,
    ) -> list[float]:
        if len(joint_pos) != self.num_joints or len(joint_vel) != self.num_joints:
            raise ValueError(
                f"Expected {self.num_joints} joint positions/velocities, "
                f"got {len(joint_pos)} and {len(joint_vel)}."
            )
        prev = list(self.prev_action if prev_action is None else prev_action)
        if len(prev) != self.act_dim:
            raise ValueError(f"Expected prev_action of length {self.act_dim}, got {len(prev)}.")
        t = self.time_sec if time_sec is None else float(time_sec)

        obs: list[float] = []
        if self.obs_mode == "full":
            if z is None or gravity_local is None or lin_vel_local is None or ang_vel_local is None:
                raise ValueError(
                    "obs_mode='full' requires z, gravity_local, lin_vel_local, and ang_vel_local."
                )
            obs.append(float(z))
            obs.extend(float(v) for v in gravity_local)
            obs.extend(float(v) for v in lin_vel_local)
            obs.extend(float(v) for v in ang_vel_local)
        elif self.obs_mode == "imu":
            if gravity_local is None or ang_vel_local is None:
                raise ValueError("obs_mode='imu' requires gravity_local and ang_vel_local.")
            obs.extend(float(v) for v in gravity_local)
            obs.extend(float(v) for v in ang_vel_local)

        obs.extend(float(v) for v in joint_pos)
        obs.extend(_clamp(float(v), -self.joint_vel_clip, self.joint_vel_clip) for v in joint_vel)
        obs.extend(float(v) for v in prev)
        obs.extend(self.phase_clock(t))
        return obs

    def forward(self, obs: Sequence[float]) -> list[float]:
        if len(obs) != self.obs_dim:
            raise ValueError(f"Expected obs of length {self.obs_dim}, got {len(obs)}.")
        x = [
            _clamp((float(obs[i]) - self._obs_mean[i]) * self._obs_inv_std[i], -self.obs_clip, self.obs_clip)
            for i in range(self.obs_dim)
        ]
        for weight, bias in self._layers:
            x = [
                math.tanh(bias[o] + sum(w_oi * x_i for w_oi, x_i in zip(weight[o], x)))
                for o in range(len(bias))
            ]
        return [_clamp(v, -1.0, 1.0) for v in x]

    def map_action(self, action: Sequence[float]) -> list[float]:
        if len(action) != self.act_dim:
            raise ValueError(f"Expected action of length {self.act_dim}, got {len(action)}.")
        return [
            0.5 * (_clamp(float(action[i]), -1.0, 1.0) + 1.0) * (self._ctrl_high[i] - self._ctrl_low[i])
            + self._ctrl_low[i]
            for i in range(self.act_dim)
        ]

    def step(
        self,
        joint_pos: Sequence[float],
        joint_vel: Sequence[float],
        *,
        gravity_local: Sequence[float] | None = None,
        ang_vel_local: Sequence[float] | None = None,
        z: float | None = None,
        lin_vel_local: Sequence[float] | None = None,
        dt: float | None = None,
    ) -> list[float]:
        obs = self.build_obs(
            joint_pos,
            joint_vel,
            gravity_local=gravity_local,
            ang_vel_local=ang_vel_local,
            z=z,
            lin_vel_local=lin_vel_local,
        )
        action = self.forward(obs)
        self.prev_action = action
        self.time_sec += self.control_dt if dt is None else float(dt)
        return self.map_action(action)


if __name__ == "__main__":
    policy = ItWalksPolicy()
    sample_action = policy.forward([0.0] * policy.obs_dim)
    sample_ctrl = policy.map_action(sample_action)
    print(
        f"Loaded {policy.object_name} | obs_mode={policy.obs_mode} | "
        f"obs_dim={policy.obs_dim} | act_dim={policy.act_dim} | "
        f"control_hz={policy.control_hz:.1f} Hz"
    )
    print("Zero-obs action:", [round(v, 4) for v in sample_action])
    print("Mapped ctrl:    ", [round(v, 4) for v in sample_ctrl])
'''


def _render_torch_runner(payload: dict[str, Any]) -> str:
    ctrl_low = [float(a["ctrl_low"]) for a in payload["actuators"]]
    ctrl_high = [float(a["ctrl_high"]) for a in payload["actuators"]]
    default_obs_mode = repr(str(payload["obs_mode"]))
    default_imu_body = repr(payload.get("imu_body"))
    default_phase_clock_hz = validate_phase_clock_hz(
        payload.get("phase_clock_hz", DEFAULT_PHASE_CLOCK_HZ)
    )
    default_object_name = repr(str(payload["object_name"]))
    num_joints = int(payload["num_joints"])
    control_dt = float(payload["control_dt"])
    control_hz = float(payload["control_hz"])

    return f'''"""Standalone PyTorch runner for an exported ItWalks ``policy.pt`` checkpoint.

Depends only on ``torch`` and the Python standard library -- no ``itwalks`` or
``mujoco`` installation needed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn

_DEFAULT_OBS_MODE: str = {default_obs_mode}
_DEFAULT_IMU_BODY: str | None = {default_imu_body}
_DEFAULT_PHASE_CLOCK_HZ: tuple[float, float] = {default_phase_clock_hz!r}
_NUM_JOINTS: int = {num_joints}
_CONTROL_DT: float = {control_dt!r}
_CONTROL_HZ: float = {control_hz!r}
_OBS_CLIP: float = {_OBS_CLIP!r}
_JOINT_VEL_CLIP: float = {_JOINT_VEL_CLIP!r}
_CTRL_LOW: list[float] = {ctrl_low!r}
_CTRL_HIGH: list[float] = {ctrl_high!r}


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


class _ActorMLP(nn.Module):
    """2-layer Tanh MLP matching ItWalks ``ActorCritic.actor_mean``."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.actor_mean(x), -1.0, 1.0)


class ItWalksTorchPolicy:
    """Standalone PyTorch inference wrapper around an exported ``policy.pt``."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
    ) -> None:
        path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else Path(__file__).with_name("policy.pt")
        )
        self.device = torch.device(device)
        ckpt: dict[str, Any] = torch.load(path, map_location=self.device, weights_only=False)
        self.ckpt = ckpt

        self.object_name: str = str(ckpt.get("object_name", {default_object_name}))
        self.obs_mode: str = str(ckpt.get("obs_mode", _DEFAULT_OBS_MODE))
        self.imu_body: str | None = ckpt.get("imu_body", _DEFAULT_IMU_BODY)
        self.obs_dim: int = int(ckpt["obs_dim"])
        self.act_dim: int = int(ckpt["act_dim"])
        self.hidden_dim: int = int(ckpt.get("hidden_dim", {int(payload["hidden_dim"])}))
        self.num_joints: int = _NUM_JOINTS
        self.control_dt: float = _CONTROL_DT
        self.control_hz: float = _CONTROL_HZ
        self.obs_clip: float = _OBS_CLIP
        self.joint_vel_clip: float = _JOINT_VEL_CLIP
        raw_clock = ckpt.get("phase_clock_hz", _DEFAULT_PHASE_CLOCK_HZ)
        if raw_clock is None:
            raw_clock = _DEFAULT_PHASE_CLOCK_HZ
        if len(raw_clock) != 2:
            raise ValueError(f"Expected 2 phase_clock_hz entries, got {{raw_clock!r}}.")
        self.phase_clock_hz: tuple[float, float] = (float(raw_clock[0]), float(raw_clock[1]))

        self._ctrl_low: list[float] = list(_CTRL_LOW)
        self._ctrl_high: list[float] = list(_CTRL_HIGH)

        obs_rms = ckpt["obs_rms"]
        self._obs_mean = torch.as_tensor(obs_rms["mean"], dtype=torch.float64, device=self.device)
        obs_var = torch.as_tensor(obs_rms["var"], dtype=torch.float64, device=self.device)
        self._obs_std = torch.sqrt(obs_var + 1e-8)

        self.actor = _ActorMLP(self.obs_dim, self.act_dim, self.hidden_dim).to(self.device)
        actor_state = {{
            k: v for k, v in ckpt["model_state_dict"].items() if k.startswith("actor_mean.")
        }}
        self.actor.load_state_dict(actor_state, strict=True)
        self.actor.eval()

        self.prev_action: list[float] = [0.0] * self.act_dim
        self.time_sec: float = 0.0

    def reset(self) -> None:
        self.prev_action = [0.0] * self.act_dim
        self.time_sec = 0.0

    def phase_clock(self, time_sec: float) -> list[float]:
        two_pi = 2.0 * math.pi
        f1, f2 = self.phase_clock_hz
        return [
            math.sin(two_pi * f1 * time_sec),
            math.cos(two_pi * f1 * time_sec),
            math.sin(two_pi * f2 * time_sec),
            math.cos(two_pi * f2 * time_sec),
        ]

    def build_obs(
        self,
        joint_pos: Sequence[float],
        joint_vel: Sequence[float],
        *,
        gravity_local: Sequence[float] | None = None,
        ang_vel_local: Sequence[float] | None = None,
        z: float | None = None,
        lin_vel_local: Sequence[float] | None = None,
        prev_action: Sequence[float] | None = None,
        time_sec: float | None = None,
    ) -> list[float]:
        if len(joint_pos) != self.num_joints or len(joint_vel) != self.num_joints:
            raise ValueError(
                f"Expected {{self.num_joints}} joint positions/velocities, "
                f"got {{len(joint_pos)}} and {{len(joint_vel)}}."
            )
        prev = list(self.prev_action if prev_action is None else prev_action)
        if len(prev) != self.act_dim:
            raise ValueError(f"Expected prev_action of length {{self.act_dim}}, got {{len(prev)}}.")
        t = self.time_sec if time_sec is None else float(time_sec)

        obs: list[float] = []
        if self.obs_mode == "full":
            if z is None or gravity_local is None or lin_vel_local is None or ang_vel_local is None:
                raise ValueError(
                    "obs_mode='full' requires z, gravity_local, lin_vel_local, and ang_vel_local."
                )
            obs.append(float(z))
            obs.extend(float(v) for v in gravity_local)
            obs.extend(float(v) for v in lin_vel_local)
            obs.extend(float(v) for v in ang_vel_local)
        elif self.obs_mode == "imu":
            if gravity_local is None or ang_vel_local is None:
                raise ValueError("obs_mode='imu' requires gravity_local and ang_vel_local.")
            obs.extend(float(v) for v in gravity_local)
            obs.extend(float(v) for v in ang_vel_local)

        obs.extend(float(v) for v in joint_pos)
        obs.extend(_clamp(float(v), -self.joint_vel_clip, self.joint_vel_clip) for v in joint_vel)
        obs.extend(float(v) for v in prev)
        obs.extend(self.phase_clock(t))
        return obs

    @torch.no_grad()
    def forward(self, obs: Sequence[float]) -> list[float]:
        if len(obs) != self.obs_dim:
            raise ValueError(f"Expected obs of length {{self.obs_dim}}, got {{len(obs)}}.")
        raw = torch.tensor([float(v) for v in obs], dtype=torch.float64, device=self.device)
        normed = torch.clamp((raw - self._obs_mean) / self._obs_std, -self.obs_clip, self.obs_clip)
        action = self.actor(normed.to(dtype=torch.float32).unsqueeze(0)).squeeze(0)
        return [float(v) for v in action.cpu().tolist()]

    def map_action(self, action: Sequence[float]) -> list[float]:
        if len(action) != self.act_dim:
            raise ValueError(f"Expected action of length {{self.act_dim}}, got {{len(action)}}.")
        return [
            0.5 * (_clamp(float(action[i]), -1.0, 1.0) + 1.0) * (self._ctrl_high[i] - self._ctrl_low[i])
            + self._ctrl_low[i]
            for i in range(self.act_dim)
        ]

    def step(
        self,
        joint_pos: Sequence[float],
        joint_vel: Sequence[float],
        *,
        gravity_local: Sequence[float] | None = None,
        ang_vel_local: Sequence[float] | None = None,
        z: float | None = None,
        lin_vel_local: Sequence[float] | None = None,
        dt: float | None = None,
    ) -> list[float]:
        obs = self.build_obs(
            joint_pos,
            joint_vel,
            gravity_local=gravity_local,
            ang_vel_local=ang_vel_local,
            z=z,
            lin_vel_local=lin_vel_local,
        )
        action = self.forward(obs)
        self.prev_action = action
        self.time_sec += self.control_dt if dt is None else float(dt)
        return self.map_action(action)


if __name__ == "__main__":
    policy = ItWalksTorchPolicy()
    sample_action = policy.forward([0.0] * policy.obs_dim)
    sample_ctrl = policy.map_action(sample_action)
    print(
        f"Loaded {{policy.object_name}} (PyTorch) | obs_mode={{policy.obs_mode}} | "
        f"obs_dim={{policy.obs_dim}} | act_dim={{policy.act_dim}} | "
        f"control_hz={{policy.control_hz:.1f}} Hz"
    )
    print("Zero-obs action:", [round(v, 4) for v in sample_action])
    print("Mapped ctrl:    ", [round(v, 4) for v in sample_ctrl])
'''


def _render_readme(payload: dict[str, Any]) -> str:
    obs_mode: ObsMode = payload["obs_mode"]
    imu_body = payload.get("imu_body")
    imu_body_display = f"`{imu_body}`" if imu_body is not None else "`root_body` (URDF root link)"
    phase_clock_hz = validate_phase_clock_hz(
        payload.get("phase_clock_hz", DEFAULT_PHASE_CLOCK_HZ)
    )
    fp32_kb = payload["fp32_bytes"] / 1024.0
    layout_rows = "\n".join(
        f"| `{f['start']}:{f['end']}` | `{f['name']}` | {f['size']} |"
        for f in payload["obs_layout"]
    )
    actuator_rows = "\n".join(
        f"| {idx} | `{a['joint']}` | `{a['type']}` | `{a['ctrl_low']:.4g}` | `{a['ctrl_high']:.4g}` |"
        for idx, a in enumerate(payload["actuators"])
    )

    if obs_mode == "servo_only":
        c_call = (
            "itwalks_policy_step(&state, joint_pos, joint_vel, ITWALKS_CONTROL_DT, ctrl_targets);"
        )
        py_call = "ctrl = policy.step(joint_pos, joint_vel)"
    elif obs_mode == "imu":
        c_call = (
            "itwalks_policy_step(&state, gravity_local, ang_vel_local, "
            "joint_pos, joint_vel, ITWALKS_CONTROL_DT, ctrl_targets);"
        )
        py_call = (
            "ctrl = policy.step(joint_pos, joint_vel, "
            "gravity_local=gravity_local, ang_vel_local=ang_vel_local)"
        )
    else:
        c_call = (
            "itwalks_policy_step(&state, z, gravity_local, lin_vel_local, ang_vel_local, "
            "joint_pos, joint_vel, ITWALKS_CONTROL_DT, ctrl_targets);"
        )
        py_call = (
            "ctrl = policy.step(joint_pos, joint_vel, z=z, gravity_local=gravity_local, "
            "lin_vel_local=lin_vel_local, ang_vel_local=ang_vel_local)"
        )

    action_name = payload.get("action")
    title_suffix = f" ({action_name})" if action_name is not None else ""
    action_summary_line = f"\n- **Action:** `{action_name}`" if action_name is not None else ""
    return f"""# Exported ItWalks Policy: `{payload['object_name']}`{title_suffix}

Self-contained deployment bundle with **zero** PyTorch, MuJoCo, or ItWalks dependencies.

## Model Summary

- **Object:** {payload['display_name']} (`{payload['object_name']}`){action_summary_line}
- **Observation mode:** `{obs_mode}`
- **IMU mount body:** {imu_body_display} — `gravity_local` and `ang_vel_local` are expressed in this link's local frame (mount the physical 6-axis IMU on this link).
- **Phase clock:** `{phase_clock_hz[0]:g} Hz`, `{phase_clock_hz[1]:g} Hz`
- **Dimensions:** `obs_dim={payload['obs_dim']}`, `hidden_dim={payload['hidden_dim']}`, `act_dim={payload['act_dim']}`
- **Control rate:** `{payload['control_hz']:.2f} Hz` (`dt = {payload['control_dt']:.4f} s`)
- **FP32 weight footprint:** `{payload['fp32_bytes']:,} bytes` (`{fp32_kb:.2f} KB`)

## Files

- `policy.h` — Single-header C99/C++ library for MCUs (ESP32, RP2040, STM32). Zero malloc; depends only on `<math.h>`.
- `policy.json` — Weights, `RunningMeanStd` normalization stats, observation layout, and actuator ranges.
- `policy.py` — Pure-Python stdlib runner for SBCs (Raspberry Pi, Jetson, Linux/macOS) with zero external packages.
- `policy_torch.py` — Standalone PyTorch runner loading `policy.pt` directly (requires only `torch`, no `itwalks` or `mujoco`).
- `policy.pt` — Copy of the trained PyTorch checkpoint used to generate this export.

## Observation Layout (`obs_mode = "{obs_mode}"`)

| Slice | Field | Size |
|---|---|---|
{layout_rows}

## Actuator Mapping

Normalized policy outputs in `[-1, 1]` are mapped linearly to `[ctrl_low, ctrl_high]`:

| Index | Joint | Type | `ctrl_low` | `ctrl_high` |
|---|---|---|---|---|
{actuator_rows}

## C99 / MCU Usage

```c
#include "policy.h"

itwalks_policy_state_t state;
itwalks_policy_reset(&state);

// Run at ITWALKS_CONTROL_HZ ({payload['control_hz']:.1f} Hz):
float ctrl_targets[ITWALKS_ACT_DIM];
{c_call}
```

## Pure-Python / SBC Usage

```python
from policy import ItWalksPolicy

policy = ItWalksPolicy()
policy.reset()
{py_call}
```

## PyTorch Usage (No `itwalks` / `mujoco` Required)

```python
from policy_torch import ItWalksTorchPolicy

policy = ItWalksTorchPolicy()  # loads ./policy.pt
policy.reset()
{py_call}
```
"""


def export_policy(
    object_name: str,
    output_dir: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path = "checkpoints",
    action: str | None = None,
) -> ExportResult:
    """Export a trained CleanRL PPO checkpoint into standalone C99, JSON, and Python files."""
    spec = get_object_spec(object_name, action=action)
    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else default_checkpoint_path(spec.name, checkpoint_dir, action=spec.action)
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"No checkpoint found at {ckpt_path}. "
            f"Train first with `itwalks train {format_cli_target(spec.name, spec.action)}` or pass `--checkpoint`."
        )

    agent, obs_rms, ckpt_meta = load_policy(ckpt_path, device="cpu")
    obs_mode = validate_obs_mode(str(ckpt_meta.get("obs_mode", "full")))
    raw_imu_body = ckpt_meta.get("imu_body", spec.imu_body)
    imu_body: str | None = str(raw_imu_body) if raw_imu_body is not None else None
    phase_clock_hz = resolve_checkpoint_phase_clock_hz(ckpt_meta)

    model, obj_slice = build_single_object_model(spec)
    warn_on_ctrlrange_drift(
        ckpt_meta,
        extract_ctrlrange(obj_slice),
        object_name=spec.name,
        checkpoint_path=ckpt_path,
        actuator_labels=extract_actuator_labels(model, obj_slice),
        stacklevel=2,
    )
    prefix = obj_slice.prefix

    qpos_adr_to_name = {
        int(model.jnt_qposadr[jid]): (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        ).removeprefix(prefix)
        for jid in range(model.njnt)
        if int(model.jnt_type[jid])
        in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    }
    joint_names = [
        qpos_adr_to_name.get(int(qadr), f"joint_{idx}")
        for idx, qadr in enumerate(obj_slice.joint_qpos_adrs)
    ]

    actuators_meta: list[dict[str, Any]] = []
    for idx, aid in enumerate(obj_slice.actuator_ids):
        aid_int = int(aid)
        aname = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid_int) or f"act_{idx}"
        ).removeprefix(prefix)
        jid = int(model.actuator_trnid[aid_int, 0])
        jname = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        ).removeprefix(prefix)
        actuators_meta.append(
            {
                "name": aname,
                "joint": jname,
                "type": _infer_actuator_type(model, aid_int),
                "ctrl_low": float(obj_slice.ctrl_low[idx]),
                "ctrl_high": float(obj_slice.ctrl_high[idx]),
            }
        )

    obs_dim = int(ckpt_meta["obs_dim"])
    act_dim = int(ckpt_meta["act_dim"])
    hidden_dim = int(ckpt_meta.get("hidden_dim", agent.actor_mean[0].out_features))
    obs_layout = describe_observation_layout(obs_mode, len(joint_names), len(actuators_meta))
    expected_obs_dim = int(obs_layout[-1]["end"]) if obs_layout else 0
    if obs_dim != expected_obs_dim:
        raise ValueError(
            f"Checkpoint obs_dim={obs_dim} does not match obs_mode='{obs_mode}' layout "
            f"(expected {expected_obs_dim}). Retrain or check obs_mode before exporting."
        )
    if act_dim != len(actuators_meta):
        raise ValueError(
            f"Checkpoint act_dim={act_dim} does not match object actuator count ({len(actuators_meta)})."
        )

    # Extract 2-layer Tanh MLP weights from ActorCritic.actor_mean.
    linear_layers = [module for module in agent.actor_mean if hasattr(module, "weight")]
    if len(linear_layers) != 3:
        raise ValueError(f"Expected 3 linear layers in actor_mean, found {len(linear_layers)}.")

    obs_mean = np.asarray(obs_rms.mean, dtype=np.float32)
    obs_inv_std = (1.0 / np.sqrt(np.asarray(obs_rms.var, dtype=np.float64) + 1e-8)).astype(
        np.float32
    )

    layers_meta: list[dict[str, Any]] = []
    fp32_params = obs_mean.size + obs_inv_std.size + 2 * act_dim
    for layer in linear_layers:
        weight = layer.weight.detach().cpu().numpy().astype(np.float32)
        bias = layer.bias.detach().cpu().numpy().astype(np.float32)
        fp32_params += weight.size + bias.size
        layers_meta.append(
            {
                "in_features": int(weight.shape[1]),
                "out_features": int(weight.shape[0]),
                "activation": "tanh",
                "weight": weight.tolist(),
                "bias": bias.tolist(),
            }
        )

    dt = float(model.opt.timestep) * spec.frame_skip
    fp32_bytes = int(fp32_params * 4)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "object_name": spec.name,
        "action": spec.action,
        "display_name": spec.display_name,
        "obs_mode": obs_mode,
        "imu_body": imu_body,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "hidden_dim": hidden_dim,
        "num_joints": len(joint_names),
        "control_dt": dt,
        "control_hz": 1.0 / dt,
        "joint_vel_clip": _JOINT_VEL_CLIP,
        "phase_clock_hz": list(phase_clock_hz),
        "obs_layout": obs_layout,
        "joints": joint_names,
        "actuators": actuators_meta,
        "normalization": {
            "mean": obs_mean.tolist(),
            "inv_std": obs_inv_std.tolist(),
            "clip": _OBS_CLIP,
        },
        "layers": layers_meta,
        "fp32_bytes": fp32_bytes,
        "checkpoint_metrics": {
            "global_step": int(ckpt_meta.get("global_step", 0)),
            "mean_distance": float(ckpt_meta.get("mean_distance", 0.0)),
            "mean_return": float(ckpt_meta.get("mean_return", 0.0)),
        },
    }

    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else default_export_dir(spec.name, action=spec.action)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "policy.json"
    header_path = out_dir / "policy.h"
    py_path = out_dir / "policy.py"
    torch_py_path = out_dir / "policy_torch.py"
    pt_path = out_dir / "policy.pt"
    readme_path = out_dir / "README.md"

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    header_path.write_text(_render_c_header(payload), encoding="utf-8")
    py_path.write_text(_PYTHON_RUNNER_SOURCE, encoding="utf-8")
    torch_py_path.write_text(_render_torch_runner(payload), encoding="utf-8")
    if "phase_clock_hz" in ckpt_meta:
        shutil.copy2(ckpt_path, pt_path)
    else:
        pt_meta = dict(ckpt_meta)
        pt_meta["phase_clock_hz"] = phase_clock_hz
        torch.save(pt_meta, pt_path)
    readme_path.write_text(_render_readme(payload), encoding="utf-8")

    action_note = f", action={spec.action}" if spec.action is not None else ""
    print(
        f"[ItWalks] Exported '{spec.name}' (obs_mode={obs_mode}{action_note}, "
        f"{fp32_bytes / 1024.0:.1f} KB FP32) -> {out_dir}/"
    )
    return ExportResult(
        output_dir=out_dir,
        object_name=spec.name,
        obs_mode=obs_mode,
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dim=hidden_dim,
        fp32_bytes=fp32_bytes,
        files=(json_path, header_path, py_path, torch_py_path, pt_path, readme_path),
        imu_body=imu_body,
        phase_clock_hz=phase_clock_hz,
        action=spec.action,
    )


@dataclass(frozen=True)
class BundleExportResult:
    """Summary of a standalone multi-action deployment bundle export."""

    output_dir: Path
    object_name: str
    actions: tuple[str, ...]
    manifest_path: Path
    policies_only: bool
    git_initialized: bool
    files: tuple[Path, ...]


def default_bundle_dir(object_name: str) -> Path:
    """Return the default standalone deployment bundle directory for an object."""
    return Path("exports") / f"{object_name}_bundle"


def _resolve_idle_pose_for_bundle(
    spec_idle_pose: tuple[float, ...] | dict[str, float] | None,
    actuators: list[dict[str, Any]],
) -> list[float]:
    if spec_idle_pose is None:
        return [
            float(np.clip(0.0, float(a["ctrl_low"]), float(a["ctrl_high"])))
            for a in actuators
        ]
    if isinstance(spec_idle_pose, dict):
        out: list[float] = []
        for a in actuators:
            raw = spec_idle_pose.get(str(a["joint"]), spec_idle_pose.get(str(a["name"]), 0.0))
            out.append(float(np.clip(float(raw), float(a["ctrl_low"]), float(a["ctrl_high"]))))
        return out
    return [
        float(np.clip(float(val), float(a["ctrl_low"]), float(a["ctrl_high"])))
        for val, a in zip(spec_idle_pose, actuators, strict=True)
    ]


def _compute_joint_inertia_diag(spec: Any, idle_pose: list[float]) -> list[float]:
    model, sl = build_single_object_model(spec)
    data = mujoco.MjData(model)
    for idx, qadr in enumerate(sl.joint_qpos_adrs):
        if idx < len(idle_pose):
            data.qpos[qadr] = float(idle_pose[idx])
    mujoco.mj_forward(model, data)
    full_m = np.zeros((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, data, full_m)
    return [round(max(float(full_m[d, d]), 1e-4), 6) for d in sl.joint_qvel_adrs]


def _copy_model_assets(spec: Any, model_dir: Path) -> list[Path]:
    copied: list[Path] = []
    if spec.model_path is None:
        return copied
    src_model = Path(spec.model_path)
    src_dir = src_model.parent
    model_dir.mkdir(parents=True, exist_ok=True)
    if src_model.is_file():
        dst_model = model_dir / src_model.name
        shutil.copy2(src_model, dst_model)
        copied.append(dst_model)
    obj_yaml = src_dir / "object.yaml"
    if obj_yaml.is_file():
        dst_yaml = model_dir / "object.yaml"
        shutil.copy2(obj_yaml, dst_yaml)
        copied.append(dst_yaml)
    meshes_dir = src_dir / "meshes"
    if meshes_dir.is_dir():
        dst_meshes = model_dir / "meshes"
        if dst_meshes.exists():
            shutil.rmtree(dst_meshes)
        shutil.copytree(meshes_dir, dst_meshes)
        copied.extend(sorted(p for p in dst_meshes.rglob("*") if p.is_file()))
    return copied


def export_bundle(
    object_name: str,
    output_dir: str | Path | None = None,
    *,
    checkpoint_dir: str | Path = "checkpoints",
    actions: list[str] | None = None,
    policies_only: bool = False,
    git_init: bool = False,
) -> BundleExportResult:
    """Export a standalone real-robot deployment project with all trained actions and playground UI.

    When ``policies_only=True``, only ``policies/``, ``model/``, and ``manifest.json`` are
    refreshed so custom edits in ``app.py`` or ``runtime/`` are preserved.
    When ``git_init=True``, initializes a Git repository with an initial commit if one does
    not already exist in ``output_dir``.
    """
    base_spec = get_object_spec(object_name)
    out_dir = Path(output_dir) if output_dir is not None else default_bundle_dir(base_spec.name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover all actions to export ("default" + named actions under objects/<obj>/actions/).
    requested_names: list[str | None]
    if actions is not None:
        requested_names = [None if a == "default" else validate_action_name(a) for a in actions]
    else:
        requested_names = []
        if default_checkpoint_path(base_spec.name, checkpoint_dir, action=None).is_file():
            requested_names.append(None)
        for act_name in list_object_actions(base_spec.name):
            if default_checkpoint_path(base_spec.name, checkpoint_dir, action=act_name).is_file():
                requested_names.append(act_name)

    if not requested_names:
        raise FileNotFoundError(
            f"No trained checkpoints found for '{base_spec.name}' under {checkpoint_dir}. "
            f"Train at least one action with `itwalks train {base_spec.name}` first."
        )

    policies_dir = out_dir / "policies"
    policies_dir.mkdir(parents=True, exist_ok=True)

    exported_files: list[Path] = []
    exported_actions_meta: list[dict[str, Any]] = []
    exported_action_names: list[str] = []
    first_policy_payload: dict[str, Any] | None = None

    for act in requested_names:
        label = "default" if act is None else act
        res = export_policy(
            object_name=base_spec.name,
            output_dir=policies_dir / label,
            checkpoint_dir=checkpoint_dir,
            action=act,
        )
        exported_files.extend(res.files)
        exported_action_names.append(label)
        pol_payload = json.loads((policies_dir / label / "policy.json").read_text(encoding="utf-8"))
        if first_policy_payload is None:
            first_policy_payload = pol_payload
        exported_actions_meta.append(
            {
                "name": label,
                "obs_mode": res.obs_mode,
                "obs_dim": res.obs_dim,
                "act_dim": res.act_dim,
                "hidden_dim": res.hidden_dim,
                "phase_clock_hz": list(res.phase_clock_hz),
                "fp32_bytes": res.fp32_bytes,
                "policy_json": f"policies/{label}/policy.json",
                "policy_h": f"policies/{label}/policy.h",
                "policy_pt": f"policies/{label}/policy.pt",
            }
        )

    assert first_policy_payload is not None
    actuators_meta = list(first_policy_payload["actuators"])
    act_cfg_by_joint = {a.joint: a for a in base_spec.actuators}
    for act_meta in actuators_meta:
        cfg = act_cfg_by_joint.get(str(act_meta["joint"]))
        if cfg is not None:
            act_meta["kp"] = float(cfg.kp)
            act_meta["kv"] = float(cfg.kv)
            act_meta["forcerange"] = [float(cfg.forcerange[0]), float(cfg.forcerange[1])]

    idle_pose = _resolve_idle_pose_for_bundle(base_spec.idle_pose, actuators_meta)
    joint_inertia_diag = _compute_joint_inertia_diag(base_spec, idle_pose)
    urdf_offsets_deg: dict[str, float] = {}
    if base_spec.format == "urdf" and base_spec.model_path is not None and base_spec.model_path.is_file():
        urdf_offsets_deg = extract_urdf_joint_offsets_deg(base_spec.model_path)

    model_filename = (
        Path(base_spec.model_path).name if base_spec.model_path is not None else "model.urdf"
    )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "object_name": base_spec.name,
        "display_name": base_spec.display_name,
        "caption": base_spec.caption,
        "format": base_spec.format,
        "model_file": f"model/{model_filename}",
        "imu_body": base_spec.imu_body,
        "spawn_z": float(base_spec.spawn_z),
        "spawn_yaw": float(base_spec.spawn_yaw),
        "frame_skip": int(base_spec.frame_skip),
        "friction": list(base_spec.friction) if base_spec.friction is not None else [0.95, 0.02, 0.002],
        "joint_armature": float(base_spec.joint_armature) if base_spec.joint_armature is not None else 0.0,
        "joint_damping": float(base_spec.joint_damping) if base_spec.joint_damping is not None else 0.0,
        "joint_inertia_diag": joint_inertia_diag,
        "self_collision": bool(base_spec.self_collision),
        "camera_distance": float(base_spec.camera_distance),
        "control_dt": float(first_policy_payload["control_dt"]),
        "control_hz": float(first_policy_payload["control_hz"]),
        "joints": list(first_policy_payload["joints"]),
        "actuators": actuators_meta,
        "idle_pose": idle_pose,
        "urdf_joint_offsets_deg": urdf_offsets_deg,
        "actions": exported_actions_meta,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    exported_files.append(manifest_path)

    exported_files.extend(_copy_model_assets(base_spec, out_dir / "model"))

    if not policies_only:
        runtime_dir = out_dir / "runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        st3215_src = Path(__file__).resolve().parent / "st3215_bridge.py"
        st3215_dst = runtime_dir / "st3215_bridge.py"
        shutil.copy2(st3215_src, st3215_dst)

        generated_texts: list[tuple[Path, str]] = [
            (runtime_dir / "__init__.py", '"""Standalone hardware & policy runtime."""\n'),
            (runtime_dir / "hardware.py", HARDWARE_SOURCE),
            (runtime_dir / "policy_engine.py", POLICY_ENGINE_SOURCE),
            (runtime_dir / "sim_viewer.py", SIM_VIEWER_SOURCE),
            (runtime_dir / "h30_imu_bridge.py", H30_IMU_BRIDGE_SOURCE),
            (runtime_dir / "ros2_imu_bridge.py", ROS2_IMU_BRIDGE_SOURCE),
            (out_dir / "app.py", BUNDLE_APP_SOURCE),
            (out_dir / "pyproject.toml", render_bundle_pyproject(manifest)),
            (out_dir / "README.md", render_bundle_readme(manifest)),
            (out_dir / ".gitignore", BUNDLE_GITIGNORE),
        ]
        exported_files.append(st3215_dst)
        for path, text in generated_texts:
            path.write_text(text, encoding="utf-8")
            exported_files.append(path)

    git_initialized = False
    if git_init and not (out_dir / ".git").exists():
        subprocess.run(["git", "init"], cwd=out_dir, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=out_dir, check=True, capture_output=True)
        commit_env = {
            "GIT_AUTHOR_NAME": "ItWalks Exporter",
            "GIT_AUTHOR_EMAIL": "itwalks@local",
            "GIT_COMMITTER_NAME": "ItWalks Exporter",
            "GIT_COMMITTER_EMAIL": "itwalks@local",
        }
        import os

        env = dict(os.environ)
        env.setdefault("GIT_AUTHOR_NAME", commit_env["GIT_AUTHOR_NAME"])
        env.setdefault("GIT_AUTHOR_EMAIL", commit_env["GIT_AUTHOR_EMAIL"])
        env.setdefault("GIT_COMMITTER_NAME", commit_env["GIT_COMMITTER_NAME"])
        env.setdefault("GIT_COMMITTER_EMAIL", commit_env["GIT_COMMITTER_EMAIL"])
        subprocess.run(
            ["git", "commit", "-m", f"Initial ItWalks deployment bundle for {base_spec.name}"],
            cwd=out_dir,
            check=True,
            capture_output=True,
            env=env,
        )
        git_initialized = True

    return BundleExportResult(
        output_dir=out_dir,
        object_name=base_spec.name,
        actions=tuple(exported_action_names),
        manifest_path=manifest_path,
        policies_only=policies_only,
        git_initialized=git_initialized,
        files=tuple(exported_files),
    )
