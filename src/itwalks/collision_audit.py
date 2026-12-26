"""Exact non-convex STL self-collision and minimum mechanical clearance audit."""

from __future__ import annotations

import itertools
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
import torch

from itwalks.bench import _random_sinusoidal_action
from itwalks.env import ItWalksEnv
from itwalks.ppo import (
    default_checkpoint_path,
    load_policy,
    resolve_checkpoint_phase_clock_hz,
    select_policy_action,
    warn_on_ctrlrange_drift,
)
from itwalks.registry import ObjectSpec, ObsMode, format_cli_target, validate_obs_mode
from itwalks.scene_builder import extract_actuator_labels, extract_ctrlrange
from itwalks.urdf_inspect import (
    _load_stl_triangles,
    _parse_compiler_mesh_settings,
    _parse_optional_float,
    _ParsedJoint,
    _resolve_inspect_target,
    _resolve_mesh_path,
    _transform_matrix,
)
from itwalks.urdf_loader import (
    _ACTUATABLE_URDF_JOINT_TYPES,
    _INTERNAL_JOINT_TYPES,
    _axis_angle_to_matrix,
    _parse_urdf_vec3,
)

__all__ = [
    "DEFAULT_SAMPLE_EVERY",
    "DEFAULT_TOLERANCE_MM",
    "DEFAULT_TOP_PAIRS",
    "CollisionAuditResult",
    "CollisionEvent",
    "GeometrySource",
    "PairClearance",
    "RigidGroupInfo",
    "check_collision",
    "format_collision_audit_report",
]

GeometrySource = Literal["visual", "collision"]
PoseSource = Literal["rollout", "limits", "static"]
PolicyMode = Literal["deterministic", "stochastic", "random", "static"]

DEFAULT_SAMPLE_EVERY = 2
DEFAULT_TOLERANCE_MM = 0.001
DEFAULT_TOP_PAIRS = 15
_MAX_EXHAUSTIVE_LIMIT_JOINTS = 8
_MAX_SAMPLED_LIMIT_CORNERS = 256
_LIPSCHITZ_EVAL_MARGIN_M = 0.05


@dataclass
class RigidGroupInfo:
    """Summary of a rigid sub-assembly welded together by URDF ``fixed`` joints."""

    name: str
    parent_joint: str | None
    links: list[str]
    triangle_count: int


@dataclass
class CollisionEvent:
    """Exact triangle-triangle intersection recorded between two cross-group links."""

    link_a: str
    link_b: str
    group_a: str
    group_b: str
    is_mating: bool
    source: PoseSource
    frame_count: int
    max_intersecting_tris: int
    first_pose_label: str
    first_joint_pos: dict[str, float]


@dataclass
class PairClearance:
    """Minimum exact Euclidean surface-to-surface clearance for a non-mating cross-group pair."""

    link_a: str
    link_b: str
    group_a: str
    group_b: str
    clearance_mm: float
    colliding: bool
    source: PoseSource
    pose_label: str
    joint_pos: dict[str, float]


@dataclass
class CollisionAuditResult:
    """Complete exact STL self-collision and minimum clearance audit report."""

    source_name: str
    robot_name: str
    urdf_path: str
    geometry_source: GeometrySource
    policy_mode: PolicyMode
    checkpoint: str | None
    tolerance_mm: float
    min_clearance_threshold_mm: float | None
    ignore_mating: bool
    checked_rollout_frames: int
    checked_limit_corners: int
    total_poses_checked: int
    num_links: int
    num_triangles: int
    rigid_groups: list[RigidGroupInfo]
    num_cross_group_pairs: int
    num_non_mating_pairs: int
    joint_names: list[str]
    joint_ranges_observed: dict[str, list[float]]
    rollout_collisions: list[CollisionEvent]
    limit_collisions: list[CollisionEvent]
    total_collisions: int
    closest_clearances: list[PairClearance]
    min_non_mating_clearance_mm: float | None
    warnings: list[str]
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize the collision audit result into JSON-safe Python primitives."""
        return asdict(self)


@dataclass
class _MeshAccel:
    """2-level vectorized spatial hierarchy over a link's local-frame triangle soup."""

    tris: np.ndarray  # (K_pad, leaf_sz, 3, 3) float64
    tmin: np.ndarray  # (K_pad, leaf_sz, 3) float32
    tmax: np.ndarray  # (K_pad, leaf_sz, 3) float32
    tvalid: np.ndarray  # (K_pad, leaf_sz) bool
    lcc: np.ndarray  # (n_sup, grp_sz, 3) float32
    lch: np.ndarray  # (n_sup, grp_sz, 3) float32
    lvalid: np.ndarray  # (n_sup, grp_sz) bool
    lrep: np.ndarray  # (n_sup, grp_sz, 3) float32
    scc: np.ndarray  # (n_sup, 3) float32
    sch: np.ndarray  # (n_sup, 3) float32
    srep: np.ndarray  # (n_sup, 3) float32
    rc: np.ndarray  # (3,) float32
    rh: np.ndarray  # (3,) float32
    rc64: np.ndarray  # (3,) float64
    rrad: float
    grp_sz: int
    leaf_sz: int
    num_tris: int


@dataclass(frozen=True)
class _CheckedPose:
    label: str
    source: PoseSource
    joint_pos: dict[str, float]
    world_tf: dict[str, np.ndarray]


# ---------------------------------------------------------------------------
# Analytic primitive tessellators (so primitive URDFs work identically to STLs)
# ---------------------------------------------------------------------------


def _tessellate_box(sx: float, sy: float, sz: float) -> np.ndarray:
    """Return 12 outward-wound triangles for a centered box of size (sx, sy, sz)."""
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    v = np.array(
        [
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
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


def _tessellate_cylinder(radius: float, length: float, segments: int = 24) -> np.ndarray:
    """Return outward-wound triangles for a centered cylinder along local Z."""
    hz = 0.5 * length
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    cos_a = np.cos(angles) * radius
    sin_a = np.sin(angles) * radius
    top_center = np.array([0.0, 0.0, +hz], dtype=np.float64)
    bot_center = np.array([0.0, 0.0, -hz], dtype=np.float64)
    top_ring = np.column_stack([cos_a, sin_a, np.full(segments, +hz, dtype=np.float64)])
    bot_ring = np.column_stack([cos_a, sin_a, np.full(segments, -hz, dtype=np.float64)])

    tris = np.empty((segments * 4, 3, 3), dtype=np.float64)
    nxt = (np.arange(segments) + 1) % segments
    # Side quads (2 triangles per segment)
    tris[0::4, 0] = bot_ring
    tris[0::4, 1] = bot_ring[nxt]
    tris[0::4, 2] = top_ring[nxt]
    tris[1::4, 0] = bot_ring
    tris[1::4, 1] = top_ring[nxt]
    tris[1::4, 2] = top_ring
    # Top cap
    tris[2::4, 0] = top_center
    tris[2::4, 1] = top_ring
    tris[2::4, 2] = top_ring[nxt]
    # Bottom cap
    tris[3::4, 0] = bot_center
    tris[3::4, 1] = bot_ring[nxt]
    tris[3::4, 2] = bot_ring
    return tris


def _tessellate_sphere(radius: float, rings: int = 10, sectors: int = 20) -> np.ndarray:
    """Return outward-wound triangles for a centered UV sphere."""
    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    north = np.array([0.0, 0.0, +radius], dtype=np.float64)
    south = np.array([0.0, 0.0, -radius], dtype=np.float64)
    phis = np.linspace(0.0, math.pi, rings + 1)[1:-1]
    thetas = np.linspace(0.0, 2.0 * math.pi, sectors, endpoint=False)

    ring_pts: list[np.ndarray] = []
    for phi in phis:
        sp, cp = math.sin(float(phi)), math.cos(float(phi))
        ring_pts.append(
            np.column_stack(
                [
                    radius * sp * np.cos(thetas),
                    radius * sp * np.sin(thetas),
                    np.full(sectors, radius * cp, dtype=np.float64),
                ]
            )
        )

    # Top cap
    first = ring_pts[0]
    for j in range(sectors):
        jn = (j + 1) % sectors
        tris.append((north, first[j], first[jn]))
    # Middle quads
    for r in range(len(ring_pts) - 1):
        upper, lower = ring_pts[r], ring_pts[r + 1]
        for j in range(sectors):
            jn = (j + 1) % sectors
            tris.append((upper[j], lower[j], lower[jn]))
            tris.append((upper[j], lower[jn], upper[jn]))
    # Bottom cap
    last = ring_pts[-1]
    for j in range(sectors):
        jn = (j + 1) % sectors
        tris.append((south, last[jn], last[j]))

    return np.asarray(tris, dtype=np.float64)


# ---------------------------------------------------------------------------
# Exact triangle-triangle intersection & Euclidean distance kernels (NumPy)
# ---------------------------------------------------------------------------


def _build_mesh_accel(
    tris: np.ndarray,
    *,
    leaf_sz: int = 8,
    grp_sz: int = 8,
) -> _MeshAccel:
    """Build a padded 2-level spatial AABB hierarchy over ``(F, 3, 3)`` float64 triangles."""
    n = len(tris)
    tmin = tris.min(axis=1)
    tmax = tris.max(axis=1)
    ctr = 0.5 * (tmin + tmax)
    order = np.arange(n, dtype=np.int32)
    spans: list[tuple[int, int]] = []

    def _split(start: int, end: int) -> None:
        if end - start <= leaf_sz:
            spans.append((start, end))
            return
        idx = order[start:end]
        c = ctr[idx]
        axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
        mid = (start + end) // 2
        part = np.argpartition(c[:, axis], mid - start)
        order[start:end] = idx[part]
        _split(start, mid)
        _split(mid, end)

    _split(0, n)

    reordered = np.ascontiguousarray(tris[order], dtype=np.float64)
    rmin = np.ascontiguousarray(tmin[order], dtype=np.float32)
    rmax = np.ascontiguousarray(tmax[order], dtype=np.float32)

    k = len(spans)
    n_sup = (k + grp_sz - 1) // grp_sz
    k_pad = n_sup * grp_sz

    leaf_tris = np.zeros((k_pad, leaf_sz, 3, 3), dtype=np.float64)
    leaf_min = np.zeros((k_pad, leaf_sz, 3), dtype=np.float32)
    leaf_max = np.zeros((k_pad, leaf_sz, 3), dtype=np.float32)
    leaf_valid = np.zeros((k_pad, leaf_sz), dtype=bool)
    l_cc = np.zeros((k_pad, 3), dtype=np.float32)
    l_ch = np.full((k_pad, 3), -1.0, dtype=np.float32)
    l_valid = np.zeros(k_pad, dtype=bool)
    l_rep = np.zeros((k_pad, 3), dtype=np.float32)

    pad_eps = np.float32(1e-6)
    for i, (s, e) in enumerate(spans):
        count = e - s
        leaf_tris[i, :count] = reordered[s:e]
        leaf_min[i, :count] = rmin[s:e]
        leaf_max[i, :count] = rmax[s:e]
        leaf_valid[i, :count] = True
        l_valid[i] = True
        lo = rmin[s:e].min(axis=0)
        hi = rmax[s:e].max(axis=0)
        l_cc[i] = 0.5 * (lo + hi)
        l_ch[i] = 0.5 * (hi - lo) + pad_eps
        l_rep[i] = reordered[s, 0].astype(np.float32)

    s_cc = np.empty((n_sup, 3), dtype=np.float32)
    s_ch = np.empty((n_sup, 3), dtype=np.float32)
    s_rep = np.empty((n_sup, 3), dtype=np.float32)
    for si in range(n_sup):
        sl = slice(si * grp_sz, min((si + 1) * grp_sz, k))
        lo = (l_cc[sl] - l_ch[sl]).min(axis=0)
        hi = (l_cc[sl] + l_ch[sl]).max(axis=0)
        s_cc[si] = 0.5 * (lo + hi)
        s_ch[si] = 0.5 * (hi - lo) + pad_eps
        s_rep[si] = l_rep[si * grp_sz]

    rlo = rmin.min(axis=0)
    rhi = rmax.max(axis=0)
    rctr = 0.5 * (rlo + rhi)
    rc64 = rctr.astype(np.float64)
    all_v = reordered.reshape(-1, 3)
    rrad = float(np.sqrt(np.max(np.sum((all_v - rc64) ** 2, axis=1))))

    return _MeshAccel(
        tris=leaf_tris,
        tmin=leaf_min,
        tmax=leaf_max,
        tvalid=leaf_valid,
        lcc=l_cc.reshape(n_sup, grp_sz, 3),
        lch=l_ch.reshape(n_sup, grp_sz, 3),
        lvalid=l_valid.reshape(n_sup, grp_sz),
        lrep=l_rep.reshape(n_sup, grp_sz, 3),
        scc=s_cc,
        sch=s_ch,
        srep=s_rep,
        rc=rctr,
        rh=0.5 * (rhi - rlo) + pad_eps,
        rc64=rc64,
        rrad=rrad,
        grp_sz=grp_sz,
        leaf_sz=leaf_sz,
        num_tris=n,
    )


def _coplanar_same_normal_overlap(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    n1: np.ndarray,
    *,
    eps: float,
) -> int:
    """Count coplanar same-normal triangle pairs with strictly overlapping 2D interiors (2D SAT)."""
    if len(tris_a) == 0:
        return 0
    # Drop the dominant normal axis to project onto a well-conditioned 2D coordinate plane.
    dom = np.argmax(np.abs(n1), axis=1)
    ax0 = np.where(dom == 0, 1, 0)
    ax1 = np.where(dom == 2, 1, 2)
    idx = np.arange(len(tris_a))
    a2d = np.stack([tris_a[idx, :, ax0], tris_a[idx, :, ax1]], axis=2)  # (N, 3, 2)
    b2d = np.stack([tris_b[idx, :, ax0], tris_b[idx, :, ax1]], axis=2)  # (N, 3, 2)

    overlapping = np.ones(len(tris_a), dtype=bool)
    for tri in (a2d, b2d):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge = tri[:, j] - tri[:, i]
            elen = np.hypot(edge[:, 0], edge[:, 1])
            valid_e = elen > 1e-12
            safe_len = np.where(valid_e, elen, 1.0)
            nx = -edge[:, 1] / safe_len
            ny = edge[:, 0] / safe_len
            pa = a2d[:, :, 0] * nx[:, None] + a2d[:, :, 1] * ny[:, None]
            pb = b2d[:, :, 0] * nx[:, None] + b2d[:, :, 1] * ny[:, None]
            separated = valid_e & (
                (pa.max(axis=1) <= pb.min(axis=1) + eps)
                | (pb.max(axis=1) <= pa.min(axis=1) + eps)
            )
            overlapping &= ~separated
            if not np.any(overlapping):
                return 0
    return int(np.sum(overlapping))


def _moller_strict_tri_tri(
    tris_a: np.ndarray,
    tris_b: np.ndarray,
    *,
    eps: float = 1e-6,
) -> int:
    """Count strict triangle-triangle intersections (Möller 1997 + same-normal coplanar overlap).

    Catches:
    1. Transversal intersections where each triangle strictly straddles the other's plane by
       more than ``eps`` meters and their plane-intersection line intervals overlap by ``> eps``.
    2. Same-normal coplanar overlaps (``n1 · n2 > 0.999`` with strictly overlapping 2D interiors),
       which occur when equal-width boxes/beams slide into each other along a shared face plane.

    Back-to-back flush mating faces (``n1 · n2 < 0``, 0.0 mm clearance, zero interpenetration)
    return 0 while any real surface penetration ``> eps`` is caught.
    """
    if len(tris_a) == 0:
        return 0

    n1 = np.cross(tris_a[:, 1] - tris_a[:, 0], tris_a[:, 2] - tris_a[:, 0])
    n1_len = np.linalg.norm(n1, axis=1)
    v1 = n1_len > 1e-12
    n1 = n1 / np.where(v1, n1_len, 1.0)[:, None]
    d1 = -np.einsum("ij,ij->i", n1, tris_a[:, 0])
    du = np.einsum("ijk,ik->ij", tris_b, n1) + d1[:, None]

    # Check coplanar same-normal overlaps (e.g. equal-width penetrating boxes / coincident faces).
    hits = 0
    coplanar_mask = v1 & (np.max(np.abs(du), axis=1) <= eps)
    if np.any(coplanar_mask):
        ca = tris_a[coplanar_mask]
        cb = tris_b[coplanar_mask]
        cn1 = n1[coplanar_mask]
        cn2 = np.cross(cb[:, 1] - cb[:, 0], cb[:, 2] - cb[:, 0])
        cn2_len = np.linalg.norm(cn2, axis=1)
        valid_c = cn2_len > 1e-12
        cn2_unit = cn2 / np.where(valid_c, cn2_len, 1.0)[:, None]
        same_normal = valid_c & (np.einsum("ij,ij->i", cn1, cn2_unit) > 0.999)
        if np.any(same_normal):
            hits += _coplanar_same_normal_overlap(
                ca[same_normal], cb[same_normal], cn1[same_normal], eps=eps
            )

    v1 &= (du.max(axis=1) > eps) & (du.min(axis=1) < -eps)
    if not np.any(v1):
        return hits

    a_sub = tris_a[v1]
    b_sub = tris_b[v1]
    n1_sub = n1[v1]
    du_sub = du[v1]

    n2 = np.cross(b_sub[:, 1] - b_sub[:, 0], b_sub[:, 2] - b_sub[:, 0])
    n2_len = np.linalg.norm(n2, axis=1)
    v2 = n2_len > 1e-12
    n2 = n2 / np.where(v2, n2_len, 1.0)[:, None]
    d2 = -np.einsum("ij,ij->i", n2, b_sub[:, 0])
    dv = np.einsum("ijk,ik->ij", a_sub, n2) + d2[:, None]
    v2 &= (dv.max(axis=1) > eps) & (dv.min(axis=1) < -eps)
    if not np.any(v2):
        return hits

    a_sub = a_sub[v2]
    b_sub = b_sub[v2]
    n1_sub = n1_sub[v2]
    n2_sub = n2[v2]
    du_sub = du_sub[v2]
    dv_sub = dv[v2]

    line_dir = np.cross(n1_sub, n2_sub)
    line_len = np.linalg.norm(line_dir, axis=1)
    v3 = line_len > 1e-12
    if not np.any(v3):
        return hits
    line_dir = line_dir[v3] / line_len[v3, None]
    a_sub = a_sub[v3]
    b_sub = b_sub[v3]
    du_sub = du_sub[v3]
    dv_sub = dv_sub[v3]

    def _line_interval(tris: np.ndarray, dists: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        proj = np.einsum("ijk,ik->ij", tris, line_dir)
        t_min = np.full(len(tris), np.inf, dtype=np.float64)
        t_max = np.full(len(tris), -np.inf, dtype=np.float64)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            di = dists[:, i]
            dj = dists[:, j]
            cross = (di * dj <= 0.0) & (np.abs(di - dj) > 1e-15)
            alpha = np.where(cross, di / np.where(cross, di - dj, 1.0), 0.0)
            t_val = proj[:, i] + alpha * (proj[:, j] - proj[:, i])
            t_min = np.where(cross, np.minimum(t_min, t_val), t_min)
            t_max = np.where(cross, np.maximum(t_max, t_val), t_max)
        return t_min, t_max

    a0, a1 = _line_interval(a_sub, dv_sub)
    b0, b1 = _line_interval(b_sub, du_sub)
    overlap = np.minimum(a1, b1) - np.maximum(a0, b0)
    return hits + int(np.sum(overlap > eps))


def _point_to_triangle_dist_sq(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Vectorized exact squared distance from points ``p`` to triangles ``(a, b, c)``."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Interior face region (default)
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    closest = a + ab * (vb / safe_denom)[:, None] + ac * (vc / safe_denom)[:, None]

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    d_bc = (d4 - d3) + (d5 - d6)
    w_bc = np.where(d_bc > 1e-18, (d4 - d3) / np.where(d_bc > 1e-18, d_bc, 1.0), 0.0)
    closest = np.where(m_bc[:, None], b + (c - b) * w_bc[:, None], closest)

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    d_ac = d2 - d6
    w_ac = np.where(d_ac > 1e-18, d2 / np.where(d_ac > 1e-18, d_ac, 1.0), 0.0)
    closest = np.where(m_ac[:, None], a + ac * w_ac[:, None], closest)

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    d_ab = d1 - d3
    v_ab = np.where(d_ab > 1e-18, d1 / np.where(d_ab > 1e-18, d_ab, 1.0), 0.0)
    closest = np.where(m_ab[:, None], a + ab * v_ab[:, None], closest)

    # Vertex regions (highest precedence)
    closest = np.where(((d6 >= 0.0) & (d5 <= d6))[:, None], c, closest)
    closest = np.where(((d3 >= 0.0) & (d4 <= d3))[:, None], b, closest)
    closest = np.where(((d1 <= 0.0) & (d2 <= 0.0))[:, None], a, closest)

    diff = p - closest
    return np.einsum("ij,ij->i", diff, diff)


def _segment_to_segment_dist_sq(
    p1: np.ndarray,
    q1: np.ndarray,
    p2: np.ndarray,
    q2: np.ndarray,
) -> np.ndarray:
    """Vectorized exact squared distance between 3D segments ``[p1, q1]`` and ``[p2, q2]``."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    denom = a * e - b * b

    eps = 1e-15
    s = np.where(
        denom > eps,
        np.clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0.0, 1.0),
        0.0,
    )
    t = np.where(e > eps, (b * s + f) / np.where(e > eps, e, 1.0), 0.0)

    t_low = t < 0.0
    t_high = t > 1.0
    t = np.clip(t, 0.0, 1.0)
    s_low = np.where(a > eps, np.clip(-c / np.where(a > eps, a, 1.0), 0.0, 1.0), 0.0)
    s_high = np.where(a > eps, np.clip((b - c) / np.where(a > eps, a, 1.0), 0.0, 1.0), 0.0)
    s = np.where(t_low, s_low, np.where(t_high, s_high, s))

    s = np.where(a <= eps, 0.0, s)
    t = np.where(
        (a <= eps) & (e > eps),
        np.clip(f / np.where(e > eps, e, 1.0), 0.0, 1.0),
        t,
    )
    t = np.where(e <= eps, 0.0, t)

    diff = (p1 + d1 * s[:, None]) - (p2 + d2 * t[:, None])
    return np.einsum("ij,ij->i", diff, diff)


def _tri_tri_dist_sq(tris_a: np.ndarray, tris_b: np.ndarray) -> np.ndarray:
    """Vectorized exact squared Euclidean distance between non-intersecting triangle pairs."""
    d2 = _point_to_triangle_dist_sq(tris_a[:, 0], tris_b[:, 0], tris_b[:, 1], tris_b[:, 2])
    d2 = np.minimum(
        d2, _point_to_triangle_dist_sq(tris_a[:, 1], tris_b[:, 0], tris_b[:, 1], tris_b[:, 2])
    )
    d2 = np.minimum(
        d2, _point_to_triangle_dist_sq(tris_a[:, 2], tris_b[:, 0], tris_b[:, 1], tris_b[:, 2])
    )
    d2 = np.minimum(
        d2, _point_to_triangle_dist_sq(tris_b[:, 0], tris_a[:, 0], tris_a[:, 1], tris_a[:, 2])
    )
    d2 = np.minimum(
        d2, _point_to_triangle_dist_sq(tris_b[:, 1], tris_a[:, 0], tris_a[:, 1], tris_a[:, 2])
    )
    d2 = np.minimum(
        d2, _point_to_triangle_dist_sq(tris_b[:, 2], tris_a[:, 0], tris_a[:, 1], tris_a[:, 2])
    )
    for i1, j1 in ((0, 1), (1, 2), (2, 0)):
        for i2, j2 in ((0, 1), (1, 2), (2, 0)):
            d2 = np.minimum(
                d2,
                _segment_to_segment_dist_sq(
                    tris_a[:, i1], tris_a[:, j1], tris_b[:, i2], tris_b[:, j2]
                ),
            )
    return d2


def _root_lower_bound(ma: _MeshAccel, mb: _MeshAccel, rot: np.ndarray, trans: np.ndarray) -> float:
    """Fast exact lower bound (meters) between two meshes at relative pose ``x_A = R x_B + t``."""
    r32 = rot.astype(np.float32)
    t32 = trans.astype(np.float32)
    cb0 = mb.rc @ r32.T + t32
    hb0 = mb.rh @ np.abs(r32).T
    gap = np.maximum(0.0, np.abs(ma.rc - cb0) - (ma.rh + hb0))
    aabb_lb = float(np.linalg.norm(gap))
    sphere_lb = max(0.0, float(np.linalg.norm(ma.rc - cb0)) - (ma.rrad + mb.rrad))
    return max(aabb_lb, sphere_lb)


def _intersect_meshes(
    ma: _MeshAccel,
    mb: _MeshAccel,
    rot: np.ndarray,
    trans: np.ndarray,
    *,
    eps: float = 1e-6,
) -> int:
    """Count exact strict triangle-triangle intersections between ``ma`` and ``mb``."""
    r32 = rot.astype(np.float32)
    t32 = trans.astype(np.float32)
    abs_r32 = np.abs(r32)

    cb0 = mb.rc @ r32.T + t32
    hb0 = mb.rh @ abs_r32.T
    if np.any(np.abs(ma.rc - cb0) > ma.rh + hb0):
        return 0

    # Level 1: super-clusters
    sb_cc = mb.scc @ r32.T + t32
    sb_ch = mb.sch @ abs_r32.T
    s_ov = (
        (np.abs(ma.scc[:, None, 0] - sb_cc[None, :, 0]) <= ma.sch[:, None, 0] + sb_ch[None, :, 0])
        & (np.abs(ma.scc[:, None, 1] - sb_cc[None, :, 1]) <= ma.sch[:, None, 1] + sb_ch[None, :, 1])
        & (np.abs(ma.scc[:, None, 2] - sb_cc[None, :, 2]) <= ma.sch[:, None, 2] + sb_ch[None, :, 2])
    )
    sa_i, sb_i = np.where(s_ov)
    if len(sa_i) == 0:
        return 0

    # Level 0: leaf clusters
    lb_cc = mb.lcc[sb_i] @ r32.T + t32
    lb_ch = mb.lch[sb_i] @ abs_r32.T
    la_cc = ma.lcc[sa_i]
    la_ch = ma.lch[sa_i]
    l_ov = (
        (np.abs(la_cc[:, :, None, 0] - lb_cc[:, None, :, 0]) <= la_ch[:, :, None, 0] + lb_ch[:, None, :, 0])
        & (np.abs(la_cc[:, :, None, 1] - lb_cc[:, None, :, 1]) <= la_ch[:, :, None, 1] + lb_ch[:, None, :, 1])
        & (np.abs(la_cc[:, :, None, 2] - lb_cc[:, None, :, 2]) <= la_ch[:, :, None, 2] + lb_ch[:, None, :, 2])
    )
    m_i, li_a, li_b = np.where(l_ov)
    if len(m_i) == 0:
        return 0

    gs = ma.grp_sz
    ga = sa_i[m_i] * gs + li_a
    gb = sb_i[m_i] * gs + li_b
    u_gb, inv_gb = np.unique(gb, return_inverse=True)
    tb_u = mb.tris[u_gb] @ rot.T + trans
    tb_min_u = tb_u.min(axis=2).astype(np.float32)
    tb_max_u = tb_u.max(axis=2).astype(np.float32)

    t_val = ma.tvalid[ga, :, None] & mb.tvalid[gb, None, :]
    ta_min = ma.tmin[ga]
    ta_max = ma.tmax[ga]
    tb_min = tb_min_u[inv_gb]
    tb_max = tb_max_u[inv_gb]
    t_ov = (
        t_val
        & (ta_max[:, :, None, 0] >= tb_min[:, None, :, 0])
        & (ta_min[:, :, None, 0] <= tb_max[:, None, :, 0])
        & (ta_max[:, :, None, 1] >= tb_min[:, None, :, 1])
        & (ta_min[:, :, None, 1] <= tb_max[:, None, :, 1])
        & (ta_max[:, :, None, 2] >= tb_min[:, None, :, 2])
        & (ta_min[:, :, None, 2] <= tb_max[:, None, :, 2])
    )
    p_i, ti_a, ti_b = np.where(t_ov)
    if len(p_i) == 0:
        return 0

    return _moller_strict_tri_tri(ma.tris[ga[p_i], ti_a], tb_u[inv_gb[p_i], ti_b], eps=eps)


def _min_distance_meshes(
    ma: _MeshAccel,
    mb: _MeshAccel,
    rot: np.ndarray,
    trans: np.ndarray,
    *,
    upper_bound: float = float("inf"),
) -> float:
    """Compute exact minimum surface-to-surface distance (meters) between non-intersecting meshes.

    Returns ``upper_bound`` early whenever the exact distance is provably ``>= upper_bound``.
    """
    r32 = rot.astype(np.float32)
    t32 = trans.astype(np.float32)
    abs_r32 = np.abs(r32)

    cb0 = mb.rc @ r32.T + t32
    hb0 = mb.rh @ abs_r32.T
    rgap = np.maximum(0.0, np.abs(ma.rc - cb0) - (ma.rh + hb0))
    lb_root = max(
        float(np.linalg.norm(rgap)),
        max(0.0, float(np.linalg.norm(ma.rc - cb0)) - (ma.rrad + mb.rrad)),
    )
    if lb_root >= upper_bound:
        return upper_bound

    best_sq = upper_bound * upper_bound
    sb_cc = mb.scc @ r32.T + t32
    sb_ch = mb.sch @ abs_r32.T

    if best_sq < 1e12:
        ga_r = np.maximum(0.0, np.abs(ma.scc - cb0) - (ma.sch + hb0))
        ka = np.where(np.sum(ga_r * ga_r, axis=1) < best_sq + 1e-9)[0]
        if len(ka) == 0:
            return upper_bound
        gb_r = np.maximum(0.0, np.abs(sb_cc - ma.rc) - (sb_ch + ma.rh))
        kb = np.where(np.sum(gb_r * gb_r, axis=1) < best_sq + 1e-9)[0]
        if len(kb) == 0:
            return upper_bound
    else:
        ka = np.arange(len(ma.scc))
        kb = np.arange(len(mb.scc))

    # Seed upper bound using super-cluster representative vertices (exact mesh vertices).
    sb_rep = mb.srep[kb] @ r32.T + t32
    s_rep_d2 = np.sum((ma.srep[ka, None, :] - sb_rep[None, :, :]) ** 2, axis=2)
    seed_sq = float(s_rep_d2.min())
    best_sq = min(best_sq, seed_sq)

    sgap = np.maximum(
        0.0,
        np.abs(ma.scc[ka, None, :] - sb_cc[None, kb, :]) - (ma.sch[ka, None, :] + sb_ch[None, kb, :]),
    )
    s_lb_sq = np.sum(sgap * sgap, axis=2)
    ii, jj = np.where(s_lb_sq < best_sq + 1e-9)
    if len(ii) == 0:
        return float(np.sqrt(best_sq))

    ord_s = np.argsort(s_lb_sq[ii, jj])
    sa_all = ka[ii[ord_s]]
    sb_all = kb[jj[ord_s]]
    slb_all = s_lb_sq[ii[ord_s], jj[ord_s]]
    gs = ma.grp_sz

    for bs in range(0, len(sa_all), 32):
        if float(slb_all[bs]) >= best_sq + 1e-9:
            break
        be = min(bs + 32, len(sa_all))
        sa_i = sa_all[bs:be]
        sb_i = sb_all[bs:be]

        lb_cc = mb.lcc[sb_i] @ r32.T + t32
        lb_ch = mb.lch[sb_i] @ abs_r32.T
        lb_rep = mb.lrep[sb_i] @ r32.T + t32
        la_cc = ma.lcc[sa_i]
        la_ch = ma.lch[sa_i]
        la_rep = ma.lrep[sa_i]
        l_val = ma.lvalid[sa_i, :, None] & mb.lvalid[sb_i, None, :]

        l_rep_d2 = np.where(
            l_val,
            np.sum((la_rep[:, :, None, :] - lb_rep[:, None, :, :]) ** 2, axis=3),
            np.inf,
        )
        l_seed = float(l_rep_d2.min())
        best_sq = min(best_sq, l_seed)

        lgap = np.maximum(
            0.0,
            np.abs(la_cc[:, :, None, :] - lb_cc[:, None, :, :])
            - (la_ch[:, :, None, :] + lb_ch[:, None, :, :]),
        )
        l_lb_sq = np.where(l_val, np.sum(lgap * lgap, axis=3), np.inf)
        m_i, li_a, li_b = np.where(l_lb_sq < best_sq + 1e-9)
        if len(m_i) == 0:
            continue

        ga = sa_i[m_i] * gs + li_a
        gb = sb_i[m_i] * gs + li_b
        u_gb, inv_gb = np.unique(gb, return_inverse=True)
        tb_u = mb.tris[u_gb] @ rot.T + trans
        tb_min_u = tb_u.min(axis=2).astype(np.float32)
        tb_max_u = tb_u.max(axis=2).astype(np.float32)
        t_val = ma.tvalid[ga, :, None] & mb.tvalid[gb, None, :]

        ta_v0 = ma.tris[ga, :, 0, :].astype(np.float32)
        tb_v0 = tb_u[inv_gb, :, 0, :].astype(np.float32)
        v0_d2 = np.where(
            t_val,
            np.sum((ta_v0[:, :, None, :] - tb_v0[:, None, :, :]) ** 2, axis=3),
            np.inf,
        )
        v0_seed = float(v0_d2.min())
        best_sq = min(best_sq, v0_seed)

        tgap = np.maximum(
            0.0,
            np.maximum(
                ma.tmin[ga, :, None, :] - tb_max_u[inv_gb, None, :, :],
                tb_min_u[inv_gb, None, :, :] - ma.tmax[ga, :, None, :],
            ),
        )
        t_lb_sq = np.where(t_val, np.sum(tgap * tgap, axis=3), np.inf)
        p_i, ti_a, ti_b = np.where(t_lb_sq < best_sq + 1e-9)
        if len(p_i) == 0:
            continue

        cand_lb = t_lb_sq[p_i, ti_a, ti_b]
        if len(p_i) > 256:
            ord_c = np.argsort(cand_lb)
            p_i = p_i[ord_c]
            ti_a = ti_a[ord_c]
            ti_b = ti_b[ord_c]
            cand_lb = cand_lb[ord_c]

        for s in range(0, len(p_i), 256):
            if float(cand_lb[s]) >= best_sq + 1e-9:
                break
            sl = slice(s, s + 256)
            td2 = _tri_tri_dist_sq(ma.tris[ga[p_i[sl]], ti_a[sl]], tb_u[inv_gb[p_i[sl]], ti_b[sl]])
            m_val = float(td2.min())
            if m_val < best_sq:
                best_sq = m_val
                if best_sq == 0.0:
                    return 0.0

    return float(np.sqrt(best_sq))


# ---------------------------------------------------------------------------
# URDF geometry extraction & kinematics
# ---------------------------------------------------------------------------


def _extract_link_triangles(
    link_el: ET.Element,
    *,
    geometry: GeometrySource,
    urdf_dir: Path,
    meshdir_rel: Path,
    strip_path: bool,
    stl_cache: dict[Path, np.ndarray | None],
) -> tuple[np.ndarray, list[str]]:
    """Load and transform all visual/collision triangles of a link into the link's local frame."""
    primary_tag = "visual" if geometry == "visual" else "collision"
    fallback_tag = "collision" if geometry == "visual" else "visual"
    geom_elems = link_el.findall(primary_tag)
    if not geom_elems:
        geom_elems = link_el.findall(fallback_tag)

    chunks: list[np.ndarray] = []
    warnings: list[str] = []

    for elem in geom_elems:
        geom_el = elem.find("geometry")
        if geom_el is None or len(geom_el) == 0:
            continue
        shape_el = geom_el[0]
        tag = shape_el.tag

        origin_el = elem.find("origin")
        g_xyz = _parse_urdf_vec3(origin_el.attrib.get("xyz") if origin_el is not None else None)
        g_rpy = _parse_urdf_vec3(origin_el.attrib.get("rpy") if origin_el is not None else None)
        local_tf = _transform_matrix(g_xyz, g_rpy)

        tris: np.ndarray | None = None
        if tag == "mesh":
            raw_fn = shape_el.attrib.get("filename", "")
            scale = _parse_urdf_vec3(shape_el.attrib.get("scale"), default=(1.0, 1.0, 1.0))
            mesh_path = _resolve_mesh_path(raw_fn, urdf_dir, meshdir_rel, strip_path)
            if mesh_path is None:
                warnings.append(f"unsupported mesh URI {raw_fn!r}")
                continue
            loaded = _load_stl_triangles(mesh_path, stl_cache)
            if loaded is None:
                if not mesh_path.is_file():
                    warnings.append(f"missing mesh file {raw_fn!r}")
                else:
                    warnings.append(f"unsupported or unreadable mesh {raw_fn!r}")
                continue
            if len(loaded) > 0:
                scale_arr = np.asarray(scale, dtype=np.float64)
                tris = loaded * scale_arr[None, None, :]
        elif tag == "box":
            sx, sy, sz = _parse_urdf_vec3(shape_el.attrib.get("size"))
            if sx > 0.0 and sy > 0.0 and sz > 0.0:
                tris = _tessellate_box(sx, sy, sz)
        elif tag == "cylinder":
            radius = float(shape_el.attrib.get("radius", "0"))
            length = float(shape_el.attrib.get("length", "0"))
            if radius > 0.0 and length > 0.0:
                tris = _tessellate_cylinder(radius, length)
        elif tag == "sphere":
            radius = float(shape_el.attrib.get("radius", "0"))
            if radius > 0.0:
                tris = _tessellate_sphere(radius)
        else:
            warnings.append(f"unsupported geometry <{tag}>")

        if tris is not None and len(tris) > 0:
            transformed = tris @ local_tf[:3, :3].T + local_tf[:3, 3]
            chunks.append(np.ascontiguousarray(transformed, dtype=np.float64))

    if not chunks:
        return np.zeros((0, 3, 3), dtype=np.float64), warnings
    return np.concatenate(chunks, axis=0), warnings


def _compute_fk(
    root_links: list[str],
    link_order: list[str],
    children_by_parent: dict[str, list[_ParsedJoint]],
    joint_pos: dict[str, float],
) -> dict[str, np.ndarray]:
    """Evaluate 4×4 world transforms of every URDF link for a joint configuration."""
    world_tf: dict[str, np.ndarray] = {}
    visited: set[str] = set()

    def _walk(lname: str, tf_world: np.ndarray) -> None:
        if lname in visited:
            return
        visited.add(lname)
        world_tf[lname] = tf_world
        for jnt in children_by_parent.get(lname, []):
            tf_j = _transform_matrix(jnt.xyz, jnt.rpy)
            q = float(joint_pos.get(jnt.name, 0.0))
            if q != 0.0:
                if jnt.joint_type in ("revolute", "continuous"):
                    rot_m = np.eye(4, dtype=np.float64)
                    rot_m[:3, :3] = _axis_angle_to_matrix(jnt.axis, q)
                    tf_j = tf_j @ rot_m
                elif jnt.joint_type == "prismatic":
                    ax = np.asarray(jnt.axis, dtype=np.float64)
                    norm = float(np.linalg.norm(ax))
                    if norm <= 1e-12:
                        raise ValueError(f"Joint {jnt.name!r} has zero-length axis {jnt.axis!r}.")
                    tr_m = np.eye(4, dtype=np.float64)
                    tr_m[:3, 3] = (ax / norm) * q
                    tf_j = tf_j @ tr_m
            _walk(jnt.child, tf_world @ tf_j)

    for rlink in root_links:
        _walk(rlink, np.eye(4, dtype=np.float64))
    for lname in link_order:
        world_tf.setdefault(lname, np.eye(4, dtype=np.float64))
    return world_tf


def _resolve_joint_limit_bounds(
    actuated_joints: list[_ParsedJoint],
    spec: ObjectSpec | None,
) -> tuple[dict[str, tuple[float, float]], list[str]]:
    """Determine ``(lower, upper)`` bounds for each actuated joint for ``--check-limits``."""
    act_by_joint = {act.joint: act for act in spec.actuators} if spec is not None else {}
    bounds: dict[str, tuple[float, float]] = {}
    warnings: list[str] = []

    for jnt in actuated_joints:
        act = act_by_joint.get(jnt.name)
        lo: float | None = None
        hi: float | None = None
        if act is not None and act.joint_range is not None:
            lo, hi = float(act.joint_range[0]), float(act.joint_range[1])
        elif jnt.lower is not None and jnt.upper is not None:
            lo, hi = float(jnt.lower), float(jnt.upper)
        elif act is not None and act.ctrlrange is not None:
            lo, hi = float(act.ctrlrange[0]), float(act.ctrlrange[1])

        if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi) and lo < hi:
            bounds[jnt.name] = (lo, hi)
        else:
            warnings.append(
                f"Joint '{jnt.name}' has no finite lower/upper limits; holding at 0.0 during --check-limits."
            )
    return bounds, warnings


def _generate_limit_corner_configs(
    actuated_joints: list[_ParsedJoint],
    bounds: dict[str, tuple[float, float]],
) -> tuple[list[tuple[str, dict[str, float]]], list[str]]:
    """Generate extreme joint-limit corner configurations for ``--check-limits``."""
    limited_names = [j.name for j in actuated_joints if j.name in bounds]
    if not limited_names:
        return [], ["No limited actuated joints found for --check-limits."]

    base_zero = {j.name: 0.0 for j in actuated_joints}
    warnings: list[str] = []
    configs: list[tuple[str, dict[str, float]]] = []

    if len(limited_names) <= _MAX_EXHAUSTIVE_LIMIT_JOINTS:
        axes = [bounds[name] for name in limited_names]
        for idx, combo in enumerate(itertools.product(*axes)):
            q_dict = dict(base_zero)
            for name, val in zip(limited_names, combo, strict=True):
                q_dict[name] = float(val)
            configs.append((f"corner #{idx}", q_dict))
        return configs, warnings

    # Deterministic capped sampling when 2^N would explode (> 256 corners).
    warnings.append(
        f"Model has {len(limited_names)} limited joints (2^{len(limited_names)} corners); "
        f"testing {_MAX_SAMPLED_LIMIT_CORNERS} deterministic extreme corners."
    )
    seen: set[tuple[int, ...]] = set()
    bits_list: list[tuple[int, ...]] = []
    n_lim = len(limited_names)
    for bits in (
        tuple(0 for _ in range(n_lim)),
        tuple(1 for _ in range(n_lim)),
    ):
        seen.add(bits)
        bits_list.append(bits)
    for j in range(n_lim):
        for bit_val in (0, 1):
            base_bit = 1 - bit_val
            bits = tuple(bit_val if k == j else base_bit for k in range(n_lim))
            if bits not in seen:
                seen.add(bits)
                bits_list.append(bits)
    rng = np.random.default_rng(0)
    while len(bits_list) < _MAX_SAMPLED_LIMIT_CORNERS:
        bits = tuple(int(v) for v in rng.integers(0, 2, size=n_lim))
        if bits not in seen:
            seen.add(bits)
            bits_list.append(bits)

    for idx, bits in enumerate(bits_list):
        q_dict = dict(base_zero)
        for name, bit in zip(limited_names, bits, strict=True):
            q_dict[name] = float(bounds[name][bit])
        configs.append((f"corner #{idx}", q_dict))
    return configs, warnings


def _collect_rollout_poses(
    spec: ObjectSpec,
    *,
    seeds: int,
    steps: int | None,
    sample_every: int,
    checkpoint_path: str | Path | None,
    checkpoint_dir: str | Path,
    random_policy: bool,
    stochastic: bool,
    domain_randomization: bool,
    actuated_joint_names: list[str],
) -> tuple[list[tuple[str, dict[str, float]]], PolicyMode, str | None]:
    """Run deterministic/stochastic/random MuJoCo rollouts and sample joint states."""
    eval_steps = spec.episode_steps if steps is None else int(steps)
    if eval_steps < 1:
        raise ValueError(f"steps must be >= 1, got {eval_steps}")

    agent = None
    obs_rms = None
    ckpt_meta: dict[str, Any] | None = None
    ckpt_path: Path | None = None
    obs_mode: ObsMode = spec.obs_mode
    phase_clock_hz = spec.phase_clock_hz
    resolved_ckpt: str | None = None
    policy_mode: PolicyMode

    if random_policy:
        policy_mode = "random"
    else:
        ckpt_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else default_checkpoint_path(spec.name, checkpoint_dir, action=spec.action)
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint found at {ckpt_path}. "
                f"Train first with `itwalks train {format_cli_target(spec.name, spec.action)}`, pass `--random`, "
                f"or pass `--no-rollout` (with optional `--check-limits`)."
            )
        agent, obs_rms, ckpt_meta = load_policy(ckpt_path, device="cpu")
        obs_mode = validate_obs_mode(str(ckpt_meta.get("obs_mode", "full")))
        phase_clock_hz = resolve_checkpoint_phase_clock_hz(ckpt_meta)
        resolved_ckpt = str(ckpt_path)
        policy_mode = "stochastic" if stochastic else "deterministic"

    env = ItWalksEnv(
        spec,
        obs_mode=obs_mode,
        phase_clock_hz=phase_clock_hz,
        domain_randomization=domain_randomization,
    )
    if ckpt_meta is not None:
        warn_on_ctrlrange_drift(
            ckpt_meta,
            extract_ctrlrange(env.obj_slice),
            object_name=spec.name,
            checkpoint_path=ckpt_path,
            actuator_labels=extract_actuator_labels(env.model, env.obj_slice),
            stacklevel=2,
        )
    env.max_steps = eval_steps

    # Map MuJoCo qpos addresses explicitly back to exact URDF joint names.
    prefix = env.obj_slice.prefix
    qadr_to_name: dict[int, str] = {}
    for jid in range(env.model.njnt):
        if int(env.model.jnt_type[jid]) not in _INTERNAL_JOINT_TYPES:
            continue
        raw_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if raw_name:
            qadr_to_name[int(env.model.jnt_qposadr[jid])] = raw_name.removeprefix(prefix)

    joint_bindings: list[tuple[str, int]] = []
    for qadr_raw in env.obj_slice.joint_qpos_adrs:
        qadr = int(qadr_raw)
        jname = qadr_to_name.get(qadr)
        if jname is not None:
            joint_bindings.append((jname, qadr))

    sampled: list[tuple[str, dict[str, float]]] = []
    try:
        control_dt = float(env.dt)
        for seed in range(seeds):
            obs, _ = env.reset(seed=seed)
            with torch.random.fork_rng(devices=[]):
                if stochastic and not random_policy:
                    torch.manual_seed(seed)

                for step in range(eval_steps):
                    if agent is not None and obs_rms is not None:
                        action = select_policy_action(agent, obs_rms, obs, stochastic=stochastic)
                    else:
                        action = _random_sinusoidal_action(step, control_dt, env.act_dim)

                    obs, _, terminated, truncated, _ = env.step(action)
                    if step % sample_every == 0:
                        q_dict = {name: 0.0 for name in actuated_joint_names}
                        for jname, qadr in joint_bindings:
                            q_dict[jname] = float(env.data.qpos[qadr])
                        sampled.append((f"seed={seed} step={step}", q_dict))

                    if terminated or truncated:
                        break
    finally:
        env.close()

    return sampled, policy_mode, resolved_ckpt


# ---------------------------------------------------------------------------
# Public audit entry point & report formatter
# ---------------------------------------------------------------------------


def _pair_relative_poses(
    poses: list[_CheckedPose],
    link_a: str,
    link_b: str,
    ma: _MeshAccel,
    mb: _MeshAccel,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute relative transforms ``(R, t)`` and root lower bounds for ``(link_a, link_b)``."""
    n = len(poses)
    rots = np.empty((n, 3, 3), dtype=np.float64)
    trans = np.empty((n, 3), dtype=np.float64)
    lbs = np.empty(n, dtype=np.float64)
    for fi, pose in enumerate(poses):
        ta = pose.world_tf[link_a]
        tb = pose.world_tf[link_b]
        ra = ta[:3, :3]
        rot = ra.T @ tb[:3, :3]
        tr = ra.T @ (tb[:3, 3] - ta[:3, 3])
        rots[fi] = rot
        trans[fi] = tr
        lbs[fi] = _root_lower_bound(ma, mb, rot, tr)
    return rots, trans, lbs


def _exact_min_clearance_over_poses(
    ma: _MeshAccel,
    mb: _MeshAccel,
    rots: np.ndarray,
    trans: np.ndarray,
    lbs: np.ndarray,
    *,
    cutoff: float,
) -> tuple[float, int]:
    """Find exact minimum surface distance (meters) and winning pose index via Lipschitz pruning."""
    frame_lb = lbs.copy()
    best = cutoff
    best_fi = -1
    rc_b = mb.rc64
    rad_b = mb.rrad
    c_pos = np.einsum("nij,j->ni", rots, rc_b) + trans

    while True:
        fi = int(np.argmin(frame_lb))
        if float(frame_lb[fi]) >= best:
            break
        # Evaluate up to best + margin so non-winning frames still yield strong Lipschitz pruning.
        eval_cap = best + _LIPSCHITZ_EVAL_MARGIN_M if math.isfinite(best) else float("inf")
        d = _min_distance_meshes(ma, mb, rots[fi], trans[fi], upper_bound=eval_cap)
        frame_lb[fi] = float("inf")
        if d < best:
            best = d
            best_fi = fi
            if best == 0.0:
                break

        # Exact SO(3) spectral-norm Lipschitz lower bound:
        # ||R_1 - R_2||_2 = 2 sin(theta/2) = sqrt(max(0, 3 - tr(R_1^T R_2))).
        tr_rel = np.einsum("nij,ij->n", rots, rots[fi])
        rot_norm = np.sqrt(np.maximum(0.0, 3.0 - tr_rel))
        dc = np.linalg.norm(c_pos - c_pos[fi], axis=1)
        delta_max = (dc + rot_norm * rad_b) * (1.0 + 1e-6) + 1e-9
        frame_lb = np.maximum(frame_lb, d - delta_max)

    return best, best_fi


def check_collision(
    target: str | Path,
    *,
    action: str | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_dir: str | Path = "checkpoints",
    steps: int | None = None,
    seeds: int = 1,
    sample_every: int = DEFAULT_SAMPLE_EVERY,
    random_policy: bool = False,
    stochastic: bool = False,
    domain_randomization: bool = False,
    check_limits: bool = False,
    no_rollout: bool = False,
    geometry: GeometrySource = "visual",
    top_pairs: int = DEFAULT_TOP_PAIRS,
    tolerance_mm: float = DEFAULT_TOLERANCE_MM,
    min_clearance_mm: float | None = None,
    ignore_mating: bool = False,
) -> CollisionAuditResult:
    """Audit exact non-convex STL/mesh self-collisions and minimum clearances on a URDF model.

    Args:
        target: Registered URDF object name (e.g. ``real_desk_lamp``) or path to a ``.urdf`` file.
        checkpoint_path: Optional explicit ``.pt`` checkpoint path for rollout replay.
        checkpoint_dir: Checkpoint root directory when locating ``<object>/best.pt``.
        steps: Control steps per rollout seed (defaults to object's ``episode_steps``).
        seeds: Number of rollout seeds ``0..seeds-1`` to replay (default ``1``).
        sample_every: Evaluate every Nth control step during rollout (default ``2``).
        random_policy: Replay smooth sinusoidal test motions without a checkpoint.
        stochastic: Sample stochastic actions instead of deterministic policy mean.
        domain_randomization: Enable ``object.yaml`` domain randomization during rollout.
        check_limits: Also audit extreme joint-limit corners (``2^N`` min/max combinations).
        no_rollout: Skip policy rollout and audit static ``q = 0`` (plus ``--check-limits``).
        geometry: URDF geometry set to audit (``"visual"`` or ``"collision"``).
        top_pairs: Number of closest non-mating cross-group pairs to report (default ``15``).
        tolerance_mm: Transversal triangle-triangle intersection tolerance in mm (default ``0.001``).
        min_clearance_mm: Optional minimum required non-mating clearance in mm; fails if violated.
        ignore_mating: Skip intersection checks on direct actuated joint parent-child link pairs.
    """
    if seeds < 1:
        raise ValueError(f"seeds must be >= 1, got {seeds}.")
    if sample_every < 1:
        raise ValueError(f"sample_every must be >= 1, got {sample_every}.")
    if top_pairs < 1:
        raise ValueError(f"top_pairs must be >= 1, got {top_pairs}.")
    if geometry not in ("visual", "collision"):
        raise ValueError(f"geometry must be 'visual' or 'collision', got {geometry!r}.")
    if not math.isfinite(tolerance_mm) or tolerance_mm < 0.0:
        raise ValueError(f"tolerance_mm must be finite and >= 0, got {tolerance_mm!r}.")
    if min_clearance_mm is not None and (
        not math.isfinite(min_clearance_mm) or min_clearance_mm < 0.0
    ):
        raise ValueError(
            f"min_clearance_mm must be finite and >= 0, got {min_clearance_mm!r}."
        )

    source_name, urdf_path, spec = _resolve_inspect_target(target, action=action)
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root tag in {urdf_path}, found <{root.tag}>.")

    robot_name = root.attrib.get("name") or urdf_path.stem
    meshdir_rel, strip_path = _parse_compiler_mesh_settings(root)

    link_elements: dict[str, ET.Element] = {}
    link_order: list[str] = []
    for link_el in root.findall("link"):
        lname = link_el.attrib["name"]
        link_elements[lname] = link_el
        link_order.append(lname)
    if not link_order:
        raise ValueError(f"URDF {urdf_path} defines no <link> elements.")

    joints: list[_ParsedJoint] = []
    children_by_parent: dict[str, list[_ParsedJoint]] = {}
    parent_joint_by_child: dict[str, _ParsedJoint] = {}

    for jnt_el in root.findall("joint"):
        parent_el = jnt_el.find("parent")
        child_el = jnt_el.find("child")
        if parent_el is None or child_el is None:
            continue
        origin_el = jnt_el.find("origin")
        axis_el = jnt_el.find("axis")
        limit_el = jnt_el.find("limit")
        parsed = _ParsedJoint(
            name=jnt_el.attrib["name"],
            joint_type=jnt_el.attrib.get("type", "fixed"),
            parent=parent_el.attrib["link"],
            child=child_el.attrib["link"],
            xyz=_parse_urdf_vec3(origin_el.attrib.get("xyz") if origin_el is not None else None),
            rpy=_parse_urdf_vec3(origin_el.attrib.get("rpy") if origin_el is not None else None),
            axis=_parse_urdf_vec3(
                axis_el.attrib.get("xyz") if axis_el is not None else None,
                default=(1.0, 0.0, 0.0),
            ),
            lower=_parse_optional_float(limit_el.attrib, "lower") if limit_el is not None else None,
            upper=_parse_optional_float(limit_el.attrib, "upper") if limit_el is not None else None,
            effort=(
                _parse_optional_float(limit_el.attrib, "effort") if limit_el is not None else None
            ),
            velocity=(
                _parse_optional_float(limit_el.attrib, "velocity") if limit_el is not None else None
            ),
        )
        joints.append(parsed)
        children_by_parent.setdefault(parsed.parent, []).append(parsed)
        parent_joint_by_child[parsed.child] = parsed

    root_links = [name for name in link_order if name not in parent_joint_by_child]
    if not root_links:
        root_links = [link_order[0]]

    # Group links welded by `fixed` joints into rigid sub-assemblies.
    rigid_group_specs: list[tuple[str, str | None, list[str]]] = []
    link_to_group: dict[str, str] = {}

    def _collect_fixed_group(group_root: str, incoming_joint: str | None) -> None:
        if group_root in link_to_group:
            return
        members: list[str] = []
        queue = [group_root]
        while queue:
            curr = queue.pop(0)
            if curr in link_to_group:
                continue
            link_to_group[curr] = group_root
            members.append(curr)
            for jnt in children_by_parent.get(curr, []):
                if jnt.joint_type == "fixed" and jnt.child in link_elements:
                    queue.append(jnt.child)
        rigid_group_specs.append((group_root, incoming_joint, members))

    for rlink in root_links:
        _collect_fixed_group(rlink, None)
    for jnt in joints:
        if jnt.joint_type != "fixed" and jnt.child in link_elements:
            _collect_fixed_group(jnt.child, jnt.name)
    for lname in link_order:
        if lname not in link_to_group:
            _collect_fixed_group(lname, None)

    mating_pairs: set[tuple[str, str]] = set()
    for jnt in joints:
        if jnt.joint_type != "fixed" and jnt.parent in link_elements and jnt.child in link_elements:
            pair_key = (jnt.parent, jnt.child) if jnt.parent <= jnt.child else (jnt.child, jnt.parent)
            mating_pairs.add(pair_key)

    # Load exact local-frame triangles and build 2-level spatial hierarchies per link.
    stl_cache: dict[Path, np.ndarray | None] = {}
    link_accels: dict[str, _MeshAccel] = {}
    global_warnings: list[str] = []
    total_tris = 0

    for lname in link_order:
        tris, lwarns = _extract_link_triangles(
            link_elements[lname],
            geometry=geometry,
            urdf_dir=urdf_path.parent,
            meshdir_rel=meshdir_rel,
            strip_path=strip_path,
            stl_cache=stl_cache,
        )
        for warn in lwarns:
            global_warnings.append(f"Link '{lname}': {warn}")
        if len(tris) > 0:
            link_accels[lname] = _build_mesh_accel(tris)
            total_tris += len(tris)

    rigid_groups: list[RigidGroupInfo] = [
        RigidGroupInfo(
            name=group_root,
            parent_joint=incoming_joint,
            links=members,
            triangle_count=sum(
                link_accels[m].num_tris for m in members if m in link_accels
            ),
        )
        for group_root, incoming_joint, members in rigid_group_specs
    ]

    actuated_joints = [j for j in joints if j.joint_type in _ACTUATABLE_URDF_JOINT_TYPES]
    actuated_joint_names = [j.name for j in actuated_joints]

    # Collect poses to check: rollout (if registered & enabled), static q=0 (fallback), and limit corners.
    raw_poses: list[tuple[PoseSource, str, dict[str, float]]] = []
    policy_mode: PolicyMode = "static"
    resolved_ckpt: str | None = None
    checked_rollout_frames = 0
    checked_limit_corners = 0

    run_rollout = not no_rollout and (spec is not None or checkpoint_path is not None)
    if run_rollout:
        if spec is None:
            raise ValueError(
                f"Cannot replay policy rollout on standalone URDF {urdf_path} without an object.yaml; "
                "pass --no-rollout (with optional --check-limits) or import the URDF first."
            )
        rollout_samples, policy_mode, resolved_ckpt = _collect_rollout_poses(
            spec,
            seeds=seeds,
            steps=steps,
            sample_every=sample_every,
            checkpoint_path=checkpoint_path,
            checkpoint_dir=checkpoint_dir,
            random_policy=random_policy,
            stochastic=stochastic,
            domain_randomization=domain_randomization,
            actuated_joint_names=actuated_joint_names,
        )
        checked_rollout_frames = len(rollout_samples)
        for label, q_dict in rollout_samples:
            raw_poses.append(("rollout", label, q_dict))
    else:
        zero_q = {name: 0.0 for name in actuated_joint_names}
        raw_poses.append(("static", "q=0", zero_q))

    if check_limits:
        bounds, lim_warns = _resolve_joint_limit_bounds(actuated_joints, spec)
        global_warnings.extend(lim_warns)
        corners, corner_warns = _generate_limit_corner_configs(actuated_joints, bounds)
        global_warnings.extend(corner_warns)
        checked_limit_corners = len(corners)
        for label, q_dict in corners:
            raw_poses.append(("limits", label, q_dict))

    checked_poses: list[_CheckedPose] = [
        _CheckedPose(
            label=label,
            source=src,
            joint_pos=q_dict,
            world_tf=_compute_fk(root_links, link_order, children_by_parent, q_dict),
        )
        for src, label, q_dict in raw_poses
    ]

    # Observed joint ranges (prefer rollout poses if present, otherwise all checked poses).
    range_source_poses = [p for p in checked_poses if p.source == "rollout"] or checked_poses
    joint_ranges_observed: dict[str, list[float]] = {}
    for jname in actuated_joint_names:
        vals = [p.joint_pos.get(jname, 0.0) for p in range_source_poses]
        joint_ranges_observed[jname] = [float(min(vals)), float(max(vals))]

    # Enumerate cross-group link pairs that both carry triangle geometry.
    geom_links = [lname for lname in link_order if lname in link_accels]
    cross_pairs: list[tuple[str, str, bool]] = []
    for i in range(len(geom_links)):
        la = geom_links[i]
        ga = link_to_group[la]
        for j in range(i + 1, len(geom_links)):
            lb = geom_links[j]
            if link_to_group[lb] == ga:
                continue
            pair_key = (la, lb) if la <= lb else (lb, la)
            cross_pairs.append((la, lb, pair_key in mating_pairs))

    non_mating_count = sum(1 for _, _, is_mat in cross_pairs if not is_mat)
    eps_m = float(tolerance_mm) * 1e-3

    # Pass 1: exact triangle-triangle intersection audit across all cross-group pairs & poses.
    rollout_collisions: list[CollisionEvent] = []
    limit_collisions: list[CollisionEvent] = []
    colliding_non_mating: dict[tuple[str, str], PairClearance] = {}
    clearance_candidates: list[
        tuple[float, str, str, _MeshAccel, _MeshAccel, np.ndarray, np.ndarray, np.ndarray]
    ] = []

    for link_a, link_b, is_mat in cross_pairs:
        ma = link_accels[link_a]
        mb = link_accels[link_b]
        # Place the smaller-radius mesh as the transformed frame B for tighter Lipschitz bounds.
        if mb.rrad <= ma.rrad:
            ref_a, ref_b, accel_a, accel_b = link_a, link_b, ma, mb
        else:
            ref_a, ref_b, accel_a, accel_b = link_b, link_a, mb, ma

        rots, trans, lbs = _pair_relative_poses(checked_poses, ref_a, ref_b, accel_a, accel_b)

        if not (ignore_mating and is_mat):
            # Only poses with root AABB lower bound == 0 can possibly intersect.
            overlap_indices = np.where(lbs == 0.0)[0]
            per_source_hits: dict[PoseSource, list[tuple[int, int]]] = {}
            for fi_raw in overlap_indices.tolist():
                hits = _intersect_meshes(accel_a, accel_b, rots[fi_raw], trans[fi_raw], eps=eps_m)
                if hits > 0:
                    src = checked_poses[fi_raw].source
                    per_source_hits.setdefault(src, []).append((fi_raw, hits))

            for src, hit_list in per_source_hits.items():
                first_fi, _ = hit_list[0]
                max_tris = max(h for _, h in hit_list)
                first_pose = checked_poses[first_fi]
                event = CollisionEvent(
                    link_a=link_a,
                    link_b=link_b,
                    group_a=link_to_group[link_a],
                    group_b=link_to_group[link_b],
                    is_mating=is_mat,
                    source=src,
                    frame_count=len(hit_list),
                    max_intersecting_tris=max_tris,
                    first_pose_label=first_pose.label,
                    first_joint_pos=dict(first_pose.joint_pos),
                )
                if src == "limits":
                    limit_collisions.append(event)
                else:
                    rollout_collisions.append(event)

                if not is_mat and (link_a, link_b) not in colliding_non_mating:
                    colliding_non_mating[(link_a, link_b)] = PairClearance(
                        link_a=link_a,
                        link_b=link_b,
                        group_a=link_to_group[link_a],
                        group_b=link_to_group[link_b],
                        clearance_mm=0.0,
                        colliding=True,
                        source=src,
                        pose_label=first_pose.label,
                        joint_pos=dict(first_pose.joint_pos),
                    )

        if not is_mat and (link_a, link_b) not in colliding_non_mating and len(checked_poses) > 0:
            clearance_candidates.append(
                (float(lbs.min()), link_a, link_b, accel_a, accel_b, rots, trans, lbs)
            )

    # Pass 2: exact minimum surface-to-surface clearance for closest non-mating pairs.
    closest_list: list[PairClearance] = list(colliding_non_mating.values())
    clearance_candidates.sort(key=lambda item: item[0])

    # Track cutoff (meters) once we have `top_pairs` exact non-mating clearances.
    closest_list.sort(key=lambda item: (item.clearance_mm, item.link_a, item.link_b))
    if len(closest_list) > top_pairs:
        closest_list = closest_list[:top_pairs]
    cutoff_m = (
        closest_list[-1].clearance_mm * 1e-3 if len(closest_list) >= top_pairs else float("inf")
    )

    for pair_lb, link_a, link_b, accel_a, accel_b, rots, trans, lbs in clearance_candidates:
        if len(closest_list) >= top_pairs and pair_lb >= cutoff_m:
            break
        dist_m, best_fi = _exact_min_clearance_over_poses(
            accel_a,
            accel_b,
            rots,
            trans,
            lbs,
            cutoff=cutoff_m,
        )
        if best_fi < 0:
            continue
        best_pose = checked_poses[best_fi]
        closest_list.append(
            PairClearance(
                link_a=link_a,
                link_b=link_b,
                group_a=link_to_group[link_a],
                group_b=link_to_group[link_b],
                clearance_mm=float(dist_m * 1000.0),
                colliding=False,
                source=best_pose.source,
                pose_label=best_pose.label,
                joint_pos=dict(best_pose.joint_pos),
            )
        )
        closest_list.sort(key=lambda item: (item.clearance_mm, item.link_a, item.link_b))
        if len(closest_list) > top_pairs:
            closest_list = closest_list[:top_pairs]
        if len(closest_list) >= top_pairs:
            cutoff_m = closest_list[-1].clearance_mm * 1e-3

    rollout_collisions.sort(key=lambda ev: (-ev.max_intersecting_tris, ev.link_a, ev.link_b))
    limit_collisions.sort(key=lambda ev: (-ev.max_intersecting_tris, ev.link_a, ev.link_b))

    min_clearance_obs = closest_list[0].clearance_mm if closest_list else None
    total_collisions = len(rollout_collisions) + len(limit_collisions)
    clearance_ok = (
        min_clearance_mm is None
        or min_clearance_obs is None
        or min_clearance_obs >= min_clearance_mm - 1e-9
    )
    if not clearance_ok and min_clearance_obs is not None and min_clearance_mm is not None:
        global_warnings.append(
            f"Minimum non-mating clearance {min_clearance_obs:.3f} mm is below "
            f"--min-clearance threshold {min_clearance_mm:.3f} mm."
        )

    ok = (total_collisions == 0) and clearance_ok

    return CollisionAuditResult(
        source_name=source_name,
        robot_name=robot_name,
        urdf_path=str(urdf_path),
        geometry_source=geometry,
        policy_mode=policy_mode,
        checkpoint=resolved_ckpt,
        tolerance_mm=float(tolerance_mm),
        min_clearance_threshold_mm=(
            float(min_clearance_mm) if min_clearance_mm is not None else None
        ),
        ignore_mating=ignore_mating,
        checked_rollout_frames=checked_rollout_frames,
        checked_limit_corners=checked_limit_corners,
        total_poses_checked=len(checked_poses),
        num_links=len(link_order),
        num_triangles=total_tris,
        rigid_groups=rigid_groups,
        num_cross_group_pairs=len(cross_pairs),
        num_non_mating_pairs=non_mating_count,
        joint_names=actuated_joint_names,
        joint_ranges_observed=joint_ranges_observed,
        rollout_collisions=rollout_collisions,
        limit_collisions=limit_collisions,
        total_collisions=total_collisions,
        closest_clearances=closest_list,
        min_non_mating_clearance_mm=min_clearance_obs,
        warnings=global_warnings,
        ok=ok,
    )


def _fmt_joint_pose(joint_pos: dict[str, float]) -> str:
    if not joint_pos:
        return "()"
    return "(" + ", ".join(f"{val:+.2f}" for val in joint_pos.values()) + ")"


def format_collision_audit_report(result: CollisionAuditResult) -> str:
    """Format a :class:`CollisionAuditResult` as a human-readable mechanical clearance report."""
    if result.ok:
        badge = "PASS"
    else:
        reasons: list[str] = []
        if result.total_collisions > 0:
            reasons.append(f"{result.total_collisions} colliding pair(s)")
        if (
            result.min_clearance_threshold_mm is not None
            and result.min_non_mating_clearance_mm is not None
            and result.min_non_mating_clearance_mm < result.min_clearance_threshold_mm - 1e-9
        ):
            reasons.append(
                f"min clearance {result.min_non_mating_clearance_mm:.2f} mm "
                f"< {result.min_clearance_threshold_mm:.2f} mm"
            )
        badge = f"FAIL ({', '.join(reasons)})" if reasons else "FAIL"

    pose_parts: list[str] = []
    if result.checked_rollout_frames > 0:
        pose_parts.append(f"{result.checked_rollout_frames} rollout frames ({result.policy_mode})")
    else:
        pose_parts.append("static q=0")
    if result.checked_limit_corners > 0:
        pose_parts.append(f"{result.checked_limit_corners} limit corners")

    min_clr_str = (
        f"{result.min_non_mating_clearance_mm:.2f} mm"
        if result.min_non_mating_clearance_mm is not None
        else "n/a"
    )

    lines: list[str] = [
        f"ItWalks Exact STL Collision & Clearance Audit: {result.source_name} ({result.robot_name}) [{badge}]",
        f"  URDF:       {result.urdf_path} ({result.geometry_source} geometry)",
        (
            f"  Meshes:     {result.num_links} links ({len(result.rigid_groups)} rigid groups) | "
            f"{result.num_triangles:,} triangles | "
            f"{result.num_cross_group_pairs} cross-group pairs ({result.num_non_mating_pairs} non-mating)"
        ),
        (
            f"  Poses:      {' + '.join(pose_parts)} | "
            f"tol={result.tolerance_mm:g} mm | "
            f"min non-mating clearance={min_clr_str}"
        ),
    ]
    if result.checkpoint is not None:
        lines.append(f"  Checkpoint: {result.checkpoint}")

    lines.extend(["", "Rigid Groups (Fixed-Joint Welds — Internal Pairs Excluded)"])
    grp_w = max(16, max(len(g.name) for g in result.rigid_groups))
    jnt_w = max(12, max(len(g.parent_joint or "(root)") for g in result.rigid_groups))
    grp_header = f"  {'GROUP':<{grp_w}}  {'PARENT_JOINT':<{jnt_w}}  {'LINKS':>5}  {'TRIS':>8}"
    lines.append(grp_header)
    lines.append("  " + "-" * (len(grp_header) - 2))
    for grp in result.rigid_groups:
        lines.append(
            f"  {grp.name:<{grp_w}}  {(grp.parent_joint or '(root)'):<{jnt_w}}  "
            f"{len(grp.links):5d}  {grp.triangle_count:8,d}"
        )

    if result.joint_ranges_observed:
        lines.extend(["", "Observed Joint Ranges"])
        jw = max(14, max(len(j) for j in result.joint_ranges_observed))
        for jname, (lo, hi) in result.joint_ranges_observed.items():
            lines.append(f"  {jname:<{jw}}  [{lo:+.3f}, {hi:+.3f}]")

    def _append_collision_section(title: str, events: list[CollisionEvent]) -> None:
        lines.extend(["", title])
        if not events:
            lines.append("  0 triangle-triangle intersections.")
            return
        pa_w = max(16, max(len(ev.link_a) for ev in events))
        pb_w = max(16, max(len(ev.link_b) for ev in events))
        hdr = (
            f"  {'LINK_A':<{pa_w}}  {'LINK_B':<{pb_w}}  {'FRAMES':>6}  "
            f"{'MAX_TRIS':>8}  {'FIRST_POSE':<16}  NOTE"
        )
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for ev in events:
            note = "[mating] " if ev.is_mating else ""
            note += f"q={_fmt_joint_pose(ev.first_joint_pos)}"
            lines.append(
                f"  {ev.link_a:<{pa_w}}  {ev.link_b:<{pb_w}}  {ev.frame_count:6d}  "
                f"{ev.max_intersecting_tris:8d}  {ev.first_pose_label:<16}  {note}"
            )

    rollout_title = (
        "Exact STL Self-Collisions (Rollout)"
        if result.checked_rollout_frames > 0
        else "Exact STL Self-Collisions (Static q=0)"
    )
    _append_collision_section(rollout_title, result.rollout_collisions)
    if result.checked_limit_corners > 0:
        _append_collision_section(
            "Exact STL Self-Collisions (Extreme Joint Limits)", result.limit_collisions
        )

    lines.extend(["", "Closest Non-Mating Part Clearances"])
    if not result.closest_clearances:
        lines.append("  (no non-mating cross-group part pairs)")
    else:
        ca_w = max(16, max(len(c.link_a) for c in result.closest_clearances))
        cb_w = max(16, max(len(c.link_b) for c in result.closest_clearances))
        chdr = (
            f"  {'LINK_A':<{ca_w}}  {'LINK_B':<{cb_w}}  {'CLEARANCE':>10}  "
            f"{'POSE':<16}  STATUS"
        )
        lines.append(chdr)
        lines.append("  " + "-" * (len(chdr) - 2))
        for item in result.closest_clearances:
            if item.colliding:
                status = "COLLISION"
            elif (
                result.min_clearance_threshold_mm is not None
                and item.clearance_mm < result.min_clearance_threshold_mm - 1e-9
            ):
                status = f"FAIL (<{result.min_clearance_threshold_mm:.2f} mm)"
            elif item.clearance_mm < 2.0:
                status = "TIGHT (<2 mm)"
            else:
                status = "OK"
            lines.append(
                f"  {item.link_a:<{ca_w}}  {item.link_b:<{cb_w}}  {item.clearance_mm:7.2f} mm  "
                f"{item.pose_label:<16}  {status}"
            )

    if result.warnings:
        lines.extend(["", "Warnings"])
        for warn in result.warnings:
            lines.append(f"  ! {warn}")

    return "\n".join(lines)
