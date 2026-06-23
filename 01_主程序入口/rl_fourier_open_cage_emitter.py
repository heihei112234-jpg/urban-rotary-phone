#!/usr/bin/env python3
"""Self-contained PPO refinement for the 3D Fourier open-cage tungsten emitter.

This is now the single useful Python entry in the 3D folder.  It contains:

1. Fourier open-cage geometry generation;
2. electro-thermal/radiation/lifetime proxy metrics;
3. Gymnasium + PPO automatic parameter iteration;
4. v1.8-inspired hard gates, final export gates, reward breakdown;
5. multi-resolution full-geometry reranking, radiosity-inspired sidewall
   visibility audits, conservative stress audits, and diverse candidate-pool
   export;
6. FirstOrder/RDSF/ANSYS handoff files, with an optional FirstOrder subprocess
   run for the best exported candidate.

Important truth boundary:
The default run is now intentionally more complete than a quick candidate
sketch, but the in-loop values are still proxy metrics for RL candidate
generation and ranking.  Final competition prediction-accuracy scoring still
needs a higher fidelity FirstOrder/RDSF/ANSYS validation pass.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parent
RL_OUTPUT_DIR = ROOT / "outputs_3d" / "fourier_open_cage" / "rl_open_cage"

# ---------------------------------------------------------------------------
# Proxy physics constants and FirstOrder baseline anchors
# ---------------------------------------------------------------------------

SIGMA_SB = 5.670374419e-8
T_ENV_K = 298.15
TUNGSTEN_RHO_E_TARGET_OHM_M = 1.10e-6
EVAP_A_KG_M2_S = 3.9e8 * 10.0  # g/(cm2 s) -> kg/(m2 s)
EVAP_B_K = 1.023e5

# Baseline cylinder anchors from earlier FirstOrder workflow.
BASELINE_CYLINDER_0_3UM_W = 447.9923230512
BASELINE_CYLINDER_SIDE_TEMP_C = 2933.898673
BASELINE_CYLINDER_JMAX_A_M2 = 3.9729281575e7

# Conservative ray-audit budgets.  The fast budget is used inside PPO so the
# policy sees self-shadowing early; the full budget is used for export/rerank.
FAST_RADIOSITY_RAY_DIRECTION_COUNT = 24
FAST_RADIOSITY_RAY_MAX_SAMPLE_SEGMENTS = 36
FULL_RADIOSITY_RAY_DIRECTION_COUNT = 64
FULL_RADIOSITY_RAY_MAX_SAMPLE_SEGMENTS = 192


# ---------------------------------------------------------------------------
# Fourier open-cage geometry configuration and containers
# ---------------------------------------------------------------------------


@dataclass
class FourierOpenCageConfig:
    height_mm: float = 15.0
    initial_radius_mm: float = 2.5
    electrode_radius_mm: float = 2.5
    electrode_pad_thickness_mm: float = 0.12
    fixed_voltage_v: float = 100.0
    max_temp_c: float = 3000.0
    practical_temp_c: float = 2800.0
    min_life_ratio_required: float = 0.30
    min_resolvable_feature_mm: float = 0.10
    max_outer_diameter_mm: float = 15.0

    open_cage_radius_mm: float = 6.90
    design_tube_radius_mm: float = 0.205
    solve_tube_radius_for_volume: bool = True
    layer_count: int = 7
    turns_per_layer: int = 38
    active_z_min_mm: float = 0.85
    active_z_max_mm: float = 14.15
    min_gap_mm: float = 0.07
    layer_radial_pitch_mm: float = 0.54
    layer_phase_offset_rad: float = 0.083
    fourier_order: int = 4
    radial_fourier_amp_mm: float = 0.00
    second_radial_fourier_amp_mm: float = 0.00
    transition_samples: int = 28
    samples_per_turn: int = 14
    tube_theta: int = 10
    vertical_serpentine_layout: bool = True
    outer_helix_layout: bool = False

    # Hybrid topology: continuous conductive spine + Fourier radius spectrum + passive exposed ribs.
    hybrid_topology_layout: bool = True
    variable_radius_profile: bool = True
    radius_hot_island_amp: float = 0.08
    radius_center_cool_reduction: float = 0.12
    radius_fourier_profile_amp: float = 0.06
    radius_profile_order: int = 20
    passive_fin_volume_fraction: float = 0.12
    passive_fin_effective_thickness_mm: float = 0.12
    passive_fin_area_multiplier: float = 1.75
    passive_fin_hot_zone_bias: float = 0.55
    passive_fin_visibility: float = 0.92
    fin_radial_height_mm: float = 0.12
    fin_mesh_stride: int = 12

    # Open-cage visibility proxy: this assumes staggered slots/windows, not a dense shell.
    outer_visibility: float = 0.99
    inner_visibility_decay: float = 1.00
    connector_visibility: float = 0.96
    pad_visibility: float = 0.20

    eps_short_0_3um: float = 0.35
    eps_long_rest: float = 0.15
    max_allowed_jmax_ratio: float = 8.0
    volume_relative_tolerance: float = 0.015


@dataclass
class OpenCageGeometry:
    cfg: FourierOpenCageConfig
    centerline_mm: np.ndarray
    segment_kind: List[str]
    segment_layer: List[int]
    segment_visibility: np.ndarray
    tube_radius_mm: float
    tube_radius_profile_mm: np.ndarray
    vertices_mm: np.ndarray
    faces: np.ndarray
    metrics: Dict[str, float]
    layer_radii_mm: List[float]
    segment_table: Dict[str, np.ndarray]


# ---------------------------------------------------------------------------
# Numerical helpers and proxy physics
# ---------------------------------------------------------------------------


def json_safe(value: Any) -> Any:
    """Recursively convert numpy/scalar objects to JSON-serializable values."""
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def tungsten_evaporation_flux_kg_m2_s(t_k: np.ndarray | float) -> np.ndarray | float:
    return EVAP_A_KG_M2_S * np.exp(-EVAP_B_K / np.maximum(t_k, 1.0))


@lru_cache(maxsize=2048)
def blackbody_fraction_0_3um_cached(t_k_rounded: int) -> float:
    """Blackbody spectral fraction below 3 microns, cached by rounded kelvin."""
    t_k = float(t_k_rounded)
    h = 6.62607015e-34
    c = 299792458.0
    k = 1.380649e-23
    lam = np.geomspace(1.0e-9, 200.0e-6, 1800)
    x = h * c / np.maximum(lam * k * t_k, 1.0e-300)
    x = np.clip(x, 1.0e-9, 700.0)
    spectral = (2.0 * math.pi * h * c * c) / (lam**5 * np.expm1(x))
    total = _trapz(spectral, lam)
    mask = lam <= 3.0e-6
    short = _trapz(spectral[mask], lam[mask])
    return float(np.clip(short / max(total, 1.0e-300), 0.0, 1.0))


def blackbody_fraction_0_3um(t_k: float) -> float:
    return blackbody_fraction_0_3um_cached(int(round(float(t_k))))


def blackbody_fraction_0_3um_array(t_k: np.ndarray) -> np.ndarray:
    arr = np.asarray(t_k, dtype=float)
    return np.array([blackbody_fraction_0_3um(float(v)) for v in arr.reshape(-1)], dtype=float).reshape(arr.shape)


def eps_total_for_temp(t_k: np.ndarray, cfg: FourierOpenCageConfig) -> np.ndarray:
    frac = blackbody_fraction_0_3um_array(t_k)
    return cfg.eps_short_0_3um * frac + cfg.eps_long_rest * (1.0 - frac)


def initial_cylinder_volume_mm3(cfg: FourierOpenCageConfig) -> float:
    return float(math.pi * cfg.initial_radius_mm**2 * cfg.height_mm)


def initial_cylinder_side_area_mm2(cfg: FourierOpenCageConfig) -> float:
    return float(2.0 * math.pi * cfg.initial_radius_mm * cfg.height_mm)


def normalize_rows(v: np.ndarray, fallback: Sequence[float] = (1.0, 0.0, 0.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.divide(arr, norm, out=np.zeros_like(arr), where=norm > 1.0e-12)
    bad = np.squeeze(norm <= 1.0e-12)
    if np.any(bad):
        out[bad] = np.asarray(fallback, dtype=float)
    return out


def triangle_area_volume(vertices: np.ndarray, faces: np.ndarray) -> Tuple[float, float]:
    verts = np.asarray(vertices, dtype=float)
    tri = np.asarray(faces, dtype=np.int64)
    if verts.size == 0 or tri.size == 0:
        return 0.0, 0.0
    a = verts[tri[:, 0]]
    b = verts[tri[:, 1]]
    c = verts[tri[:, 2]]
    cross = np.cross(b - a, c - a)
    area = float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))
    volume = float(abs(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0))
    return area, volume


# ---------------------------------------------------------------------------
# Mesh, STL, and preview export helpers
# ---------------------------------------------------------------------------


def triangle_normal(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = np.cross(b - a, c - a)
    norm = float(np.linalg.norm(n))
    if norm <= 1.0e-30:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return n / norm


def write_ascii_stl(path: Path, vertices: np.ndarray, faces: np.ndarray, solid_name: str = "fourier_open_cage") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    verts = np.asarray(vertices, dtype=float)
    tri = np.asarray(faces, dtype=np.int64)
    with path.open("w", encoding="ascii", newline="\n") as f:
        f.write(f"solid {solid_name}\n")
        for i0, i1, i2 in tri:
            a, b, c = verts[i0], verts[i1], verts[i2]
            n = triangle_normal(a, b, c)
            f.write(f"  facet normal {n[0]:.8e} {n[1]:.8e} {n[2]:.8e}\n")
            f.write("    outer loop\n")
            f.write(f"      vertex {a[0]:.8e} {a[1]:.8e} {a[2]:.8e}\n")
            f.write(f"      vertex {b[0]:.8e} {b[1]:.8e} {b[2]:.8e}\n")
            f.write(f"      vertex {c[0]:.8e} {c[1]:.8e} {c[2]:.8e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write(f"endsolid {solid_name}\n")


def append_tube_mesh(
    vertices: List[Tuple[float, float, float]],
    faces: List[Tuple[int, int, int]],
    centerline_mm: np.ndarray,
    radius_mm: np.ndarray,
    theta_count: int,
    cap_ends: bool = True,
) -> None:
    centerline = np.asarray(centerline_mm, dtype=float)
    if centerline.shape[0] < 2:
        return
    radii = np.asarray(radius_mm, dtype=float)
    if radii.ndim == 0:
        radii = np.full(centerline.shape[0], float(radii), dtype=float)
    if radii.size != centerline.shape[0]:
        radii = np.full(centerline.shape[0], float(np.max(radii)) if radii.size else 0.0, dtype=float)
    theta_count = max(int(theta_count), 8)
    tangent = np.gradient(centerline, axis=0)
    tangent = normalize_rows(tangent, fallback=(0.0, 0.0, 1.0))

    normals = []
    binormals = []
    for t in tangent:
        ref = np.array([0.0, 0.0, 1.0], dtype=float)
        if abs(float(np.dot(t, ref))) > 0.88:
            ref = np.array([1.0, 0.0, 0.0], dtype=float)
        n = np.cross(ref, t)
        n_norm = float(np.linalg.norm(n))
        if n_norm <= 1.0e-12:
            n = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            n = n / n_norm
        b = np.cross(t, n)
        b_norm = float(np.linalg.norm(b))
        if b_norm <= 1.0e-12:
            b = np.array([0.0, 1.0, 0.0], dtype=float)
        else:
            b = b / b_norm
        normals.append(n)
        binormals.append(b)
    normals_arr = np.asarray(normals, dtype=float)
    binormals_arr = np.asarray(binormals, dtype=float)

    start = len(vertices)
    theta = np.linspace(0.0, 2.0 * math.pi, theta_count, endpoint=False)
    for i, p in enumerate(centerline):
        for th in theta:
            d = math.cos(float(th)) * normals_arr[i] + math.sin(float(th)) * binormals_arr[i]
            q = p + float(radii[i]) * d
            vertices.append((float(q[0]), float(q[1]), float(q[2])))

    n_ring = centerline.shape[0]
    m = theta_count
    for i in range(n_ring - 1):
        for j in range(m):
            j2 = (j + 1) % m
            a = start + i * m + j
            b = start + i * m + j2
            c = start + (i + 1) * m + j2
            d = start + (i + 1) * m + j
            faces.append((a, b, c))
            faces.append((a, c, d))

    if cap_ends:
        c0 = len(vertices)
        vertices.append(tuple(float(x) for x in centerline[0]))
        c1 = len(vertices)
        vertices.append(tuple(float(x) for x in centerline[-1]))
        for j in range(m):
            j2 = (j + 1) % m
            faces.append((c0, start + j2, start + j))
            faces.append((c1, start + (n_ring - 1) * m + j, start + (n_ring - 1) * m + j2))


def append_passive_fin_mesh(
    vertices: List[Tuple[float, float, float]],
    faces: List[Tuple[int, int, int]],
    centerline_mm: np.ndarray,
    radius_mm: np.ndarray,
    cfg: FourierOpenCageConfig,
) -> None:
    if not cfg.hybrid_topology_layout or passive_fin_volume_mm3(cfg) <= 0.0 or cfg.fin_radial_height_mm <= 0.0:
        return
    centerline = np.asarray(centerline_mm, dtype=float)
    if centerline.shape[0] < 2:
        return
    radii = np.asarray(radius_mm, dtype=float)
    if radii.ndim == 0:
        radii = np.full(centerline.shape[0], float(radii), dtype=float)
    if radii.size != centerline.shape[0]:
        radii = np.full(centerline.shape[0], float(np.max(radii)) if radii.size else cfg.design_tube_radius_mm, dtype=float)

    seg_vec = centerline[1:] - centerline[:-1]
    ds = np.linalg.norm(seg_vec, axis=1)
    n = int(ds.size)
    if n <= 0:
        return
    mid = 0.5 * (centerline[:-1] + centerline[1:])
    z_u = np.clip(mid[:, 2] / max(cfg.height_mm, 1.0e-12), 0.0, 1.0)
    hot = np.exp(-((z_u - 0.17) / 0.17) ** 2) + np.exp(-((z_u - 0.83) / 0.17) ** 2)
    r_mid = np.hypot(mid[:, 0], mid[:, 1])
    outer = r_mid / max(float(np.max(r_mid)), 1.0e-12)
    weights = np.maximum(ds, 1.0e-12) * (0.35 + 0.65 * outer) * (1.0 + cfg.passive_fin_hot_zone_bias * hot)
    stride = max(int(cfg.fin_mesh_stride), 1)
    idx = np.arange(0, n, stride, dtype=int)
    if idx.size == 0:
        return
    threshold = float(np.quantile(weights[idx], 0.45)) if idx.size > 2 else -float("inf")
    half_t = 0.5 * max(float(cfg.passive_fin_effective_thickness_mm), 0.50 * cfg.min_resolvable_feature_mm)
    fin_h = max(float(cfg.fin_radial_height_mm), 0.0)

    for i in idx:
        if not np.isfinite(ds[i]) or ds[i] <= 1.0e-12 or weights[i] < threshold:
            continue
        p0 = centerline[i]
        p1 = centerline[i + 1]
        tangent = (p1 - p0) / max(float(ds[i]), 1.0e-12)
        radial = np.array([mid[i, 0], mid[i, 1], 0.0], dtype=float)
        radial_norm = float(np.linalg.norm(radial))
        if radial_norm <= 1.0e-12:
            radial = np.cross(np.array([0.0, 0.0, 1.0], dtype=float), tangent)
            radial_norm = float(np.linalg.norm(radial))
        if radial_norm <= 1.0e-12:
            radial = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            radial = radial / radial_norm
        width_dir = np.cross(tangent, radial)
        width_norm = float(np.linalg.norm(width_dir))
        if width_norm <= 1.0e-12:
            width_dir = np.array([-radial[1], radial[0], 0.0], dtype=float)
            width_norm = float(np.linalg.norm(width_dir))
        width_dir = width_dir / max(width_norm, 1.0e-12)

        r0 = max(float(radii[i]), cfg.min_resolvable_feature_mm)
        r1 = max(float(radii[i + 1]), cfg.min_resolvable_feature_mm)
        inner0 = p0 + radial * r0
        outer0 = p0 + radial * (r0 + fin_h)
        inner1 = p1 + radial * r1
        outer1 = p1 + radial * (r1 + fin_h)
        base = len(vertices)
        for q in (
            inner0 - half_t * width_dir,
            outer0 - half_t * width_dir,
            inner1 - half_t * width_dir,
            outer1 - half_t * width_dir,
            inner0 + half_t * width_dir,
            outer0 + half_t * width_dir,
            inner1 + half_t * width_dir,
            outer1 + half_t * width_dir,
        ):
            vertices.append((float(q[0]), float(q[1]), float(q[2])))
        faces.extend(
            [
                (base + 0, base + 2, base + 3),
                (base + 0, base + 3, base + 1),
                (base + 4, base + 5, base + 7),
                (base + 4, base + 7, base + 6),
                (base + 0, base + 4, base + 6),
                (base + 0, base + 6, base + 2),
                (base + 1, base + 3, base + 7),
                (base + 1, base + 7, base + 5),
                (base + 0, base + 1, base + 5),
                (base + 0, base + 5, base + 4),
                (base + 2, base + 6, base + 7),
                (base + 2, base + 7, base + 3),
            ]
        )


def append_cylinder_z(
    vertices: List[Tuple[float, float, float]],
    faces: List[Tuple[int, int, int]],
    radius_mm: float,
    z0_mm: float,
    z1_mm: float,
    theta_count: int,
) -> None:
    theta_count = max(int(theta_count), 16)
    theta = np.linspace(0.0, 2.0 * math.pi, theta_count, endpoint=False)
    start = len(vertices)
    for z in (z0_mm, z1_mm):
        for th in theta:
            vertices.append((radius_mm * math.cos(float(th)), radius_mm * math.sin(float(th)), float(z)))
    c0 = len(vertices)
    vertices.append((0.0, 0.0, float(z0_mm)))
    c1 = len(vertices)
    vertices.append((0.0, 0.0, float(z1_mm)))
    m = theta_count
    for j in range(m):
        j2 = (j + 1) % m
        faces.append((start + j, start + j2, start + m + j2))
        faces.append((start + j, start + m + j2, start + m + j))
        faces.append((c0, start + j, start + j2))
        faces.append((c1, start + m + j2, start + m + j))


# ---------------------------------------------------------------------------
# Fourier open-cage geometry generation
# ---------------------------------------------------------------------------


def _append_path(
    points: List[Tuple[float, float, float]],
    seg_kind: List[str],
    seg_layer: List[int],
    seg_visibility: List[float],
    pts: np.ndarray,
    kind: str,
    layer: int,
    visibility: float,
) -> None:
    for p in np.asarray(pts, dtype=float):
        q = (float(p[0]), float(p[1]), float(p[2]))
        if not points:
            points.append(q)
            continue
        if np.linalg.norm(np.asarray(q) - np.asarray(points[-1])) < 1.0e-9:
            continue
        points.append(q)
        seg_kind.append(kind)
        seg_layer.append(int(layer))
        seg_visibility.append(float(visibility))


def _polar_point(radius_mm: float, theta_rad: float, z_mm: float) -> np.ndarray:
    return np.array([radius_mm * math.cos(theta_rad), radius_mm * math.sin(theta_rad), z_mm], dtype=float)


def _transition_points(p0: np.ndarray, p1: np.ndarray, samples: int) -> np.ndarray:
    samples = max(int(samples), 4)
    r0 = float(math.hypot(p0[0], p0[1]))
    r1 = float(math.hypot(p1[0], p1[1]))
    a0 = float(math.atan2(p0[1], p0[0]))
    a1 = float(math.atan2(p1[1], p1[0]))
    da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
    u = np.linspace(0.0, 1.0, samples)
    smooth = u * u * (3.0 - 2.0 * u)
    r = r0 + (r1 - r0) * smooth
    a = a0 + da * smooth
    z = float(p0[2]) + (float(p1[2]) - float(p0[2])) * smooth
    return np.column_stack([r * np.cos(a), r * np.sin(a), z])


def _linear_points(p0: np.ndarray, p1: np.ndarray, samples: int) -> np.ndarray:
    samples = max(int(samples), 2)
    u = np.linspace(0.0, 1.0, samples)
    return np.asarray(p0, dtype=float)[None, :] * (1.0 - u[:, None]) + np.asarray(p1, dtype=float)[None, :] * u[:, None]


def _arc_points(radius_mm: float, theta0: float, theta1: float, z_mm: float, samples: int) -> np.ndarray:
    samples = max(int(samples), 4)
    da = (float(theta1) - float(theta0) + math.pi) % (2.0 * math.pi) - math.pi
    theta = float(theta0) + da * np.linspace(0.0, 1.0, samples)
    return np.column_stack([radius_mm * np.cos(theta), radius_mm * np.sin(theta), np.full(theta.shape, float(z_mm))])


def _layer_radius(theta: np.ndarray, base_radius_mm: float, layer: int, cfg: FourierOpenCageConfig) -> np.ndarray:
    phase = layer * 0.83
    return (
        base_radius_mm
        + cfg.radial_fourier_amp_mm * np.sin(float(cfg.fourier_order) * theta + phase)
        + cfg.second_radial_fourier_amp_mm * np.sin(float(cfg.fourier_order + 2) * theta - 0.6 * phase)
    )


def _layer_points(layer: int, base_radius_mm: float, cfg: FourierOpenCageConfig) -> np.ndarray:
    n = max(int(cfg.turns_per_layer * cfg.samples_per_turn) + 1, 32)
    u = np.linspace(0.0, 1.0, n)
    phase = layer * cfg.layer_phase_offset_rad
    theta = phase + 2.0 * math.pi * float(cfg.turns_per_layer) * u
    rho = _layer_radius(theta, base_radius_mm, layer, cfg)
    if layer % 2 == 0:
        z = cfg.active_z_min_mm + (cfg.active_z_max_mm - cfg.active_z_min_mm) * u
    else:
        z = cfg.active_z_max_mm - (cfg.active_z_max_mm - cfg.active_z_min_mm) * u
    return np.column_stack([rho * np.cos(theta), rho * np.sin(theta), z])


def layer_center_radii(cfg: FourierOpenCageConfig) -> List[float]:
    outer_center = cfg.open_cage_radius_mm - cfg.design_tube_radius_mm
    return [outer_center - i * cfg.layer_radial_pitch_mm for i in range(max(int(cfg.layer_count), 1))]


def build_centerline(cfg: FourierOpenCageConfig) -> Tuple[np.ndarray, List[str], List[int], np.ndarray, List[float]]:
    radii = layer_center_radii(cfg)
    if radii[-1] <= cfg.design_tube_radius_mm + cfg.min_gap_mm:
        raise ValueError("inner layer is too close to axis; reduce layer_count or pitch")

    if cfg.outer_helix_layout:
        outer_radii = layer_center_radii(replace(cfg, design_tube_radius_mm=0.10))
        return _build_outer_helix_centerline(cfg, outer_radii)
    if cfg.vertical_serpentine_layout:
        return _build_vertical_serpentine_centerline(cfg, radii)

    points: List[Tuple[float, float, float]] = []
    seg_kind: List[str] = []
    seg_layer: List[int] = []
    seg_visibility: List[float] = []

    first_layer = _layer_points(0, radii[0], cfg)
    inlet0 = _polar_point(cfg.electrode_radius_mm, 0.0, cfg.electrode_pad_thickness_mm)
    inlet = _transition_points(inlet0, first_layer[0], cfg.transition_samples)
    _append_path(points, seg_kind, seg_layer, seg_visibility, inlet, "electrode_lead", -1, cfg.connector_visibility)

    prev_end = first_layer[0]
    for layer, radius_mm in enumerate(radii):
        layer_pts = _layer_points(layer, radius_mm, cfg)
        if layer > 0:
            bridge = _transition_points(prev_end, layer_pts[0], cfg.transition_samples)
            vis = cfg.outer_visibility * (cfg.inner_visibility_decay ** max(layer - 1, 0))
            _append_path(points, seg_kind, seg_layer, seg_visibility, bridge, "turnback", layer - 1, vis)
        vis = cfg.outer_visibility * (cfg.inner_visibility_decay ** layer)
        _append_path(points, seg_kind, seg_layer, seg_visibility, layer_pts, "fourier_layer", layer, vis)
        prev_end = layer_pts[-1]

    outlet_z = cfg.height_mm - cfg.electrode_pad_thickness_mm
    outlet_theta = math.atan2(prev_end[1], prev_end[0])
    outside_radius = cfg.open_cage_radius_mm
    top_service_z = min(outlet_z, cfg.active_z_max_mm + 0.55)
    bottom_service_z = max(cfg.electrode_pad_thickness_mm + 0.35, cfg.active_z_min_mm - 0.38)
    final_near_top = abs(float(prev_end[2]) - cfg.active_z_max_mm) <= abs(float(prev_end[2]) - cfg.active_z_min_mm)
    if final_near_top:
        p_lift = _polar_point(float(math.hypot(prev_end[0], prev_end[1])), outlet_theta, top_service_z)
        p_out = _polar_point(outside_radius, outlet_theta, top_service_z)
        p_pad = _polar_point(cfg.electrode_radius_mm, outlet_theta, outlet_z)
        for waypoint in [p_lift, p_out, p_pad]:
            lead = _transition_points(np.asarray(points[-1], dtype=float), waypoint, cfg.transition_samples)
            _append_path(points, seg_kind, seg_layer, seg_visibility, lead, "electrode_lead", -1, cfg.connector_visibility)
    else:
        p_drop = _polar_point(float(math.hypot(prev_end[0], prev_end[1])), outlet_theta, bottom_service_z)
        p_out_bottom = _polar_point(outside_radius, outlet_theta, bottom_service_z)
        p_out_top = _polar_point(outside_radius, outlet_theta, top_service_z)
        p_pad = _polar_point(cfg.electrode_radius_mm, outlet_theta, outlet_z)
        for waypoint in [p_drop, p_out_bottom, p_out_top, p_pad]:
            lead = _transition_points(np.asarray(points[-1], dtype=float), waypoint, cfg.transition_samples)
            _append_path(points, seg_kind, seg_layer, seg_visibility, lead, "electrode_lead", -1, cfg.connector_visibility)

    return np.asarray(points, dtype=float), seg_kind, seg_layer, np.asarray(seg_visibility, dtype=float), radii


def _build_outer_helix_centerline(
    cfg: FourierOpenCageConfig,
    radii: List[float],
) -> Tuple[np.ndarray, List[str], List[int], np.ndarray, List[float]]:
    points: List[Tuple[float, float, float]] = []
    seg_kind: List[str] = []
    seg_layer: List[int] = []
    seg_visibility: List[float] = []
    n = max(int(cfg.turns_per_layer * cfg.samples_per_turn) + 1, 48)
    z_low = float(cfg.active_z_min_mm)
    z_high = float(cfg.active_z_max_mm)
    inlet0 = _polar_point(cfg.electrode_radius_mm, 0.0, cfg.electrode_pad_thickness_mm)
    first = _polar_point(float(radii[0]), 0.0, z_low)
    _append_path(points, seg_kind, seg_layer, seg_visibility, _transition_points(inlet0, first, cfg.transition_samples), "electrode_lead", -1, cfg.connector_visibility)

    theta_end = 0.0
    for layer, radius_mm_raw in enumerate(radii):
        radius_mm = float(radius_mm_raw)
        phase = float(layer) * float(cfg.layer_phase_offset_rad)
        start_z = z_low if layer % 2 == 0 else z_high
        end_z = z_high if layer % 2 == 0 else z_low
        start = _polar_point(radius_mm, phase, start_z)
        if np.linalg.norm(np.asarray(points[-1], dtype=float) - start) > 1.0e-9:
            _append_path(points, seg_kind, seg_layer, seg_visibility, _transition_points(np.asarray(points[-1], dtype=float), start, cfg.transition_samples), "turnback", max(layer - 1, 0), cfg.outer_visibility)

        u = np.linspace(0.0, 1.0, n)
        theta = phase + 2.0 * math.pi * float(cfg.turns_per_layer) * u
        rho = _layer_radius(theta, radius_mm, layer, cfg)
        z = start_z + (end_z - start_z) * u
        helix = np.column_stack([rho * np.cos(theta), rho * np.sin(theta), z])
        _append_path(points, seg_kind, seg_layer, seg_visibility, helix, "fourier_layer", layer, cfg.outer_visibility)
        theta_end = float(theta[-1])

    outlet_z = cfg.height_mm - cfg.electrode_pad_thickness_mm
    p_pad = _polar_point(cfg.electrode_radius_mm, theta_end, outlet_z)
    _append_path(points, seg_kind, seg_layer, seg_visibility, _transition_points(np.asarray(points[-1], dtype=float), p_pad, cfg.transition_samples), "electrode_lead", -1, cfg.connector_visibility)
    return np.asarray(points, dtype=float), seg_kind, seg_layer, np.asarray(seg_visibility, dtype=float), radii


def _build_vertical_serpentine_centerline(
    cfg: FourierOpenCageConfig,
    radii: List[float],
) -> Tuple[np.ndarray, List[str], List[int], np.ndarray, List[float]]:
    points: List[Tuple[float, float, float]] = []
    seg_kind: List[str] = []
    seg_layer: List[int] = []
    seg_visibility: List[float] = []
    z_low = float(cfg.active_z_min_mm)
    z_high = float(cfg.active_z_max_mm)
    current_z = z_low
    rail_count = max(4, int(cfg.turns_per_layer))
    arc_samples = max(4, int(cfg.transition_samples // 4))
    rail_samples = max(4, int(cfg.samples_per_turn))

    first_theta = 0.0
    inlet0 = _polar_point(cfg.electrode_radius_mm, first_theta, cfg.electrode_pad_thickness_mm)
    first = _polar_point(radii[0], first_theta, z_low)
    _append_path(points, seg_kind, seg_layer, seg_visibility, _transition_points(inlet0, first, cfg.transition_samples), "electrode_lead", -1, cfg.connector_visibility)

    for layer, radius_mm in enumerate(radii):
        phase = layer * cfg.layer_phase_offset_rad
        if layer > 0:
            layer_start = _polar_point(radius_mm, phase, current_z)
            _append_path(points, seg_kind, seg_layer, seg_visibility, _linear_points(np.asarray(points[-1], dtype=float), layer_start, cfg.transition_samples), "turnback", layer - 1, cfg.outer_visibility)
        for rail in range(rail_count):
            theta = phase + 2.0 * math.pi * float(rail) / float(rail_count)
            rail_start = _polar_point(radius_mm, theta, current_z)
            last = np.asarray(points[-1], dtype=float)
            last_r = float(math.hypot(last[0], last[1]))
            if np.linalg.norm(last - rail_start) > 1.0e-9:
                if abs(last_r - radius_mm) < 1.0e-6 and abs(float(last[2]) - current_z) < 1.0e-6:
                    last_theta = math.atan2(last[1], last[0])
                    connector = _arc_points(radius_mm, last_theta, theta, current_z, arc_samples)
                else:
                    connector = _linear_points(last, rail_start, cfg.transition_samples)
                _append_path(points, seg_kind, seg_layer, seg_visibility, connector, "turnback", layer, cfg.outer_visibility)
            next_z = z_high if current_z <= 0.5 * (z_low + z_high) else z_low
            rail_end = _polar_point(radius_mm, theta, next_z)
            vis = cfg.outer_visibility * (cfg.inner_visibility_decay ** layer)
            _append_path(points, seg_kind, seg_layer, seg_visibility, _linear_points(rail_start, rail_end, rail_samples), "fourier_layer", layer, vis)
            current_z = next_z

    outlet_z = cfg.height_mm - cfg.electrode_pad_thickness_mm
    outlet_theta = math.atan2(points[-1][1], points[-1][0])
    p_pad = _polar_point(cfg.electrode_radius_mm, outlet_theta, outlet_z)
    _append_path(points, seg_kind, seg_layer, seg_visibility, _transition_points(np.asarray(points[-1], dtype=float), p_pad, cfg.transition_samples), "electrode_lead", -1, cfg.connector_visibility)
    return np.asarray(points, dtype=float), seg_kind, seg_layer, np.asarray(seg_visibility, dtype=float), radii


def solve_tube_radius_mm(path_length_mm: float, cfg: FourierOpenCageConfig) -> float:
    target_volume = initial_cylinder_volume_mm3(cfg)
    pad_volume = 2.0 * math.pi * cfg.electrode_radius_mm**2 * cfg.electrode_pad_thickness_mm
    available = max(target_volume - pad_volume, 1.0e-12)
    radius = math.sqrt(available / max(math.pi * path_length_mm, 1.0e-12))
    return max(radius, cfg.min_resolvable_feature_mm)


def passive_fin_volume_mm3(cfg: FourierOpenCageConfig) -> float:
    target_volume = initial_cylinder_volume_mm3(cfg)
    pad_volume = 2.0 * math.pi * cfg.electrode_radius_mm**2 * cfg.electrode_pad_thickness_mm
    available = max(target_volume - pad_volume, 0.0)
    if not cfg.hybrid_topology_layout:
        return 0.0
    return float(np.clip(cfg.passive_fin_volume_fraction, 0.0, 0.45) * available)


def _radius_profile_shape(centerline_mm: np.ndarray, cfg: FourierOpenCageConfig) -> np.ndarray:
    pts = np.asarray(centerline_mm, dtype=float)
    if pts.shape[0] < 2:
        return np.ones(max(int(pts.shape[0]), 1), dtype=float)
    ds_node = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    u = ds_node / max(float(ds_node[-1]), 1.0e-12)
    z_u = np.clip(pts[:, 2] / max(cfg.height_mm, 1.0e-12), 0.0, 1.0)
    hot = np.exp(-((z_u - 0.17) / 0.145) ** 2) + np.exp(-((z_u - 0.83) / 0.145) ** 2)
    center_cold = np.exp(-((z_u - 0.50) / 0.24) ** 2)
    order = max(int(cfg.radius_profile_order), 3)
    inherited_fourier = (
        0.55 * np.cos(2.0 * math.pi * u)
        - 0.34 * np.cos(4.0 * math.pi * u)
        + 0.18 * np.sin(6.0 * math.pi * u)
        + 0.10 * np.sin(float(order) * 2.0 * math.pi * u)
    )
    shape = (
        1.0
        - float(cfg.radius_hot_island_amp) * hot
        + float(cfg.radius_center_cool_reduction) * center_cold
        + float(cfg.radius_fourier_profile_amp) * inherited_fourier
    )
    return np.clip(shape, 0.56, 1.75)


def solve_tube_radius_profile_mm(centerline_mm: np.ndarray, cfg: FourierOpenCageConfig) -> np.ndarray:
    pts = np.asarray(centerline_mm, dtype=float)
    n = int(pts.shape[0])
    if n < 2:
        return np.full(max(n, 1), cfg.min_resolvable_feature_mm, dtype=float)
    ds_mm = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if not (cfg.hybrid_topology_layout and cfg.variable_radius_profile):
        r = solve_tube_radius_mm(float(np.sum(ds_mm)), cfg)
        return np.full(n, r, dtype=float)
    shape_node = _radius_profile_shape(pts, cfg)
    shape_seg = 0.5 * (shape_node[:-1] + shape_node[1:])
    target_volume = initial_cylinder_volume_mm3(cfg)
    pad_volume = 2.0 * math.pi * cfg.electrode_radius_mm**2 * cfg.electrode_pad_thickness_mm
    conductive_available = max(target_volume - pad_volume - passive_fin_volume_mm3(cfg), 1.0e-12)

    def volume_for(scale: float) -> float:
        r_seg = np.maximum(float(scale) * shape_seg, cfg.min_resolvable_feature_mm)
        return float(math.pi * np.sum(r_seg * r_seg * ds_mm))

    lo, hi = 0.0, 2.5
    while volume_for(hi) < conductive_available and hi < 20.0:
        hi *= 1.8
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if volume_for(mid) < conductive_available:
            lo = mid
        else:
            hi = mid
    return np.maximum(0.5 * (lo + hi) * shape_node, cfg.min_resolvable_feature_mm)


def passive_fin_area_distribution_mm2(
    cfg: FourierOpenCageConfig,
    centerline_mm: np.ndarray,
    ds_mm: np.ndarray,
    seg_kind: Sequence[str],
) -> np.ndarray:
    if not cfg.hybrid_topology_layout:
        return np.zeros_like(ds_mm, dtype=float)
    if cfg.outer_helix_layout:
        return np.zeros_like(ds_mm, dtype=float)
    fin_volume = passive_fin_volume_mm3(cfg)
    if fin_volume <= 0.0 or ds_mm.size == 0:
        return np.zeros_like(ds_mm, dtype=float)
    total_area = fin_volume / max(cfg.passive_fin_effective_thickness_mm, 1.0e-6) * max(cfg.passive_fin_area_multiplier, 0.0)
    mid = 0.5 * (np.asarray(centerline_mm[:-1], dtype=float) + np.asarray(centerline_mm[1:], dtype=float))
    z_u = np.clip(mid[:, 2] / max(cfg.height_mm, 1.0e-12), 0.0, 1.0)
    hot = np.exp(-((z_u - 0.17) / 0.17) ** 2) + np.exp(-((z_u - 0.83) / 0.17) ** 2)
    r_mid = np.hypot(mid[:, 0], mid[:, 1])
    outer = r_mid / max(float(np.max(r_mid)), 1.0e-12)
    active = np.asarray([1.0 if k in ("fourier_layer", "turnback") else 0.18 for k in seg_kind], dtype=float)
    weights = np.maximum(ds_mm, 1.0e-12) * active * (0.35 + 0.65 * outer) * (1.0 + cfg.passive_fin_hot_zone_bias * hot)
    if float(np.sum(weights)) <= 1.0e-30:
        return np.zeros_like(ds_mm, dtype=float)
    return total_area * weights / float(np.sum(weights))


def _temp_from_power_area(power_w: np.ndarray, area_m2: np.ndarray, cfg: FourierOpenCageConfig) -> np.ndarray:
    q = np.asarray(power_w, dtype=float)
    area = np.maximum(np.asarray(area_m2, dtype=float), 1.0e-30)
    lo = np.full_like(q, T_ENV_K, dtype=float)
    hi = np.full_like(q, 6500.0, dtype=float)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        eps = eps_total_for_temp(mid, cfg)
        rad = eps * SIGMA_SB * np.maximum(mid**4 - T_ENV_K**4, 0.0) * area
        lo = np.where(rad < q, mid, lo)
        hi = np.where(rad >= q, mid, hi)
    return 0.5 * (lo + hi)


def estimate_metrics(
    cfg: FourierOpenCageConfig,
    centerline_mm: np.ndarray,
    seg_kind: List[str],
    seg_layer: List[int],
    seg_visibility: np.ndarray,
    tube_radius_mm: float,
    tube_radius_profile_mm: np.ndarray | None,
    vertices_mm: np.ndarray,
    faces: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    ds_mm = np.linalg.norm(np.diff(centerline_mm, axis=0), axis=1)
    path_length_mm = float(np.sum(ds_mm))
    target_volume_mm3 = initial_cylinder_volume_mm3(cfg)
    initial_side_mm2 = initial_cylinder_side_area_mm2(cfg)
    r_node = np.asarray(tube_radius_profile_mm if tube_radius_profile_mm is not None else [], dtype=float).reshape(-1)
    if r_node.size != centerline_mm.shape[0]:
        r_node = np.full(centerline_mm.shape[0], float(tube_radius_mm), dtype=float)
    r_node = np.maximum(r_node, cfg.min_resolvable_feature_mm)
    r_seg_mm = 0.5 * (r_node[:-1] + r_node[1:]) if r_node.size >= 2 else np.full(ds_mm.shape, float(tube_radius_mm), dtype=float)
    tube_radius_effective_mm = math.sqrt(float(np.sum(r_seg_mm * r_seg_mm * ds_mm)) / max(path_length_mm, 1.0e-12)) if ds_mm.size else float(tube_radius_mm)
    tube_radius_min_mm = float(np.min(r_node)) if r_node.size else float(tube_radius_mm)
    tube_radius_max_mm = float(np.max(r_node)) if r_node.size else float(tube_radius_mm)

    tube_volume_mm3 = float(math.pi * np.sum(r_seg_mm * r_seg_mm * ds_mm))
    fin_volume_mm3 = passive_fin_volume_mm3(cfg)
    pad_volume_mm3 = 2.0 * math.pi * cfg.electrode_radius_mm**2 * cfg.electrode_pad_thickness_mm
    analytic_volume_mm3 = tube_volume_mm3 + fin_volume_mm3 + pad_volume_mm3
    mesh_area_mm2, mesh_volume_mm3 = triangle_area_volume(vertices_mm, faces)

    tube_side_area_seg_mm2 = 2.0 * math.pi * r_seg_mm * ds_mm
    passive_fin_area_seg_mm2 = passive_fin_area_distribution_mm2(cfg, centerline_mm, ds_mm, seg_kind)
    radiating_area_seg_mm2 = tube_side_area_seg_mm2 + passive_fin_area_seg_mm2
    tube_visibility = np.clip(seg_visibility, 0.02, 1.0)
    fin_visibility = float(np.clip(cfg.passive_fin_visibility, 0.02, 1.0))
    visible_area_seg_m2 = (tube_side_area_seg_mm2 * tube_visibility + passive_fin_area_seg_mm2 * fin_visibility) * 1.0e-6
    side_area_mm2 = float(np.sum(radiating_area_seg_mm2))
    visible_area_mm2 = float(np.sum(visible_area_seg_m2) * 1.0e6)
    avg_visibility = visible_area_mm2 / max(side_area_mm2, 1.0e-30)
    effective_visibility_seg = np.divide(
        visible_area_seg_m2 * 1.0e6,
        np.maximum(radiating_area_seg_mm2, 1.0e-30),
        out=np.full_like(radiating_area_seg_mm2, 1.0),
        where=radiating_area_seg_mm2 > 1.0e-30,
    )

    electrical_area_seg_m2 = math.pi * (r_seg_mm * 1.0e-3) ** 2
    r_seg = TUNGSTEN_RHO_E_TARGET_OHM_M * (ds_mm * 1.0e-3) / np.maximum(electrical_area_seg_m2, 1.0e-30)
    resistance_ohm = float(np.sum(r_seg))
    current_a = cfg.fixed_voltage_v / max(resistance_ohm, 1.0e-30)
    q_seg_w = current_a * current_a * r_seg
    power_w = float(np.sum(q_seg_w))
    temp_k = _temp_from_power_area(q_seg_w, visible_area_seg_m2, cfg)
    temp_c = temp_k - 273.15
    eps = eps_total_for_temp(temp_k, cfg)
    total_rad_w = eps * SIGMA_SB * np.maximum(temp_k**4 - T_ENV_K**4, 0.0) * visible_area_seg_m2
    frac_short = blackbody_fraction_0_3um_array(temp_k)
    rad_0_3_w = cfg.eps_short_0_3um * frac_short * SIGMA_SB * np.maximum(temp_k**4 - T_ENV_K**4, 0.0) * visible_area_seg_m2

    baseline_gamma = float(tungsten_evaporation_flux_kg_m2_s(BASELINE_CYLINDER_SIDE_TEMP_C + 273.15))
    gamma_seg = tungsten_evaporation_flux_kg_m2_s(temp_k)
    life_ratio_seg = (r_seg_mm / max(cfg.initial_radius_mm, 1.0e-12)) * baseline_gamma / np.maximum(gamma_seg, 1.0e-300)

    layer_mask = np.asarray([k == "fourier_layer" for k in seg_kind], dtype=bool)
    j_ratio = current_a / max(float(np.min(electrical_area_seg_m2)) if electrical_area_seg_m2.size else 1.0e-30, 1.0e-30) / max(BASELINE_CYLINDER_JMAX_A_M2, 1.0e-30)
    fin_collision_allowance_mm = 0.5 * max(cfg.fin_radial_height_mm, 0.0) if cfg.hybrid_topology_layout and fin_volume_mm3 > 0.0 else 0.0
    collision_radius_mm = tube_radius_max_mm + fin_collision_allowance_mm
    radial_clearance_mm = cfg.layer_radial_pitch_mm - 2.0 * collision_radius_mm - 2.0 * (
        abs(cfg.radial_fourier_amp_mm) + abs(cfg.second_radial_fourier_amp_mm)
    )
    if cfg.outer_helix_layout:
        helix_pitch_mm = (cfg.active_z_max_mm - cfg.active_z_min_mm) / max(float(cfg.turns_per_layer), 1.0e-12)
        helix_radius_mm = max(float(np.max(np.hypot(centerline_mm[:, 0], centerline_mm[:, 1]))) if centerline_mm.size else cfg.open_cage_radius_mm, 1.0e-12)
        theta_step = 2.0 * math.pi / max(float(cfg.turns_per_layer) * max(float(cfg.samples_per_turn), 1.0), 1.0e-12)
        sampled_adjacent_center_spacing_mm = math.sqrt(helix_pitch_mm * helix_pitch_mm + (helix_radius_mm * theta_step) ** 2)
        axial_clearance_formula_mm = sampled_adjacent_center_spacing_mm - 2.0 * collision_radius_mm
        axial_clearance_mm = axial_clearance_formula_mm
    elif cfg.vertical_serpentine_layout:
        active_radii = layer_center_radii(cfg)
        circumferential_pitch_mm = min(2.0 * math.pi * max(radius, 1.0e-12) / max(float(cfg.turns_per_layer), 1.0) for radius in active_radii)
        axial_clearance_mm = circumferential_pitch_mm - 2.0 * collision_radius_mm
    else:
        axial_pitch_mm = (cfg.active_z_max_mm - cfg.active_z_min_mm) / max(float(cfg.turns_per_layer), 1.0e-12)
        axial_clearance_mm = axial_pitch_mm - 2.0 * collision_radius_mm
    clearance_min_mm = min(axial_clearance_mm, radial_clearance_mm)

    max_center_radius_mm = float(np.max(np.hypot(centerline_mm[:, 0], centerline_mm[:, 1]))) if centerline_mm.size else cfg.open_cage_radius_mm
    max_outer_diameter_mm = 2.0 * (max_center_radius_mm + tube_radius_max_mm + (max(cfg.fin_radial_height_mm, 0.0) if fin_volume_mm3 > 0.0 else 0.0))
    temp_limit_ok = float(np.max(temp_c)) < cfg.max_temp_c
    practical_temp_ok = float(np.max(temp_c)) <= cfg.practical_temp_c
    life_ok = float(np.min(life_ratio_seg)) >= cfg.min_life_ratio_required
    volume_ok = abs(analytic_volume_mm3 / max(target_volume_mm3, 1.0e-30) - 1.0) <= cfg.volume_relative_tolerance
    clearance_ok = clearance_min_mm >= 0.0
    outer_ok = max_outer_diameter_mm <= cfg.max_outer_diameter_mm
    visible_area_ratio = visible_area_mm2 / max(initial_side_mm2, 1.0e-30)
    hard_ok = bool(temp_limit_ok and life_ok and volume_ok and clearance_ok and outer_ok and j_ratio <= cfg.max_allowed_jmax_ratio)

    reward_proxy = (
        (float(np.sum(rad_0_3_w)) / max(BASELINE_CYLINDER_0_3UM_W, 1.0e-30))
        * min(1.0, 3000.0 / max(float(np.max(temp_c)), 1.0))
        * min(1.0, float(np.min(life_ratio_seg)) / max(cfg.min_life_ratio_required, 1.0e-12))
        * min(1.0, visible_area_ratio / 5.0)
        * max(0.0, min(1.0, 1.0 - abs(analytic_volume_mm3 / max(target_volume_mm3, 1.0e-30) - 1.0) / 0.05))
    )

    metrics: Dict[str, float] = {
        "fixed_voltage_v": cfg.fixed_voltage_v,
        "open_cage_outer_radius_mm": cfg.open_cage_radius_mm,
        "max_outer_diameter_mm": max_outer_diameter_mm,
        "max_outer_diameter_limit_mm": cfg.max_outer_diameter_mm,
        "height_mm": cfg.height_mm,
        "electrode_contact_diameter_mm": 2.0 * cfg.electrode_radius_mm,
        "tube_radius_mm_solved": tube_radius_effective_mm,
        "tube_radius_min_mm": tube_radius_min_mm,
        "tube_radius_max_mm": tube_radius_max_mm,
        "conductive_tube_volume_mm3": tube_volume_mm3,
        "passive_fin_volume_mm3": fin_volume_mm3,
        "passive_fin_area_mm2": float(np.sum(passive_fin_area_seg_mm2)),
        "hybrid_topology_enabled_proxy": float(cfg.hybrid_topology_layout),
        "variable_radius_profile_enabled_proxy": float(cfg.variable_radius_profile),
        "radius_profile_order": float(cfg.radius_profile_order),
        "layer_count": float(cfg.layer_count),
        "turns_per_layer": float(cfg.turns_per_layer),
        "path_length_total_mm": path_length_mm,
        "active_layer_path_length_mm": float(np.sum(ds_mm[layer_mask])),
        "analytic_volume_mm3": analytic_volume_mm3,
        "target_initial_volume_mm3": target_volume_mm3,
        "volume_ratio": analytic_volume_mm3 / max(target_volume_mm3, 1.0e-30),
        "volume_relative_error": analytic_volume_mm3 / max(target_volume_mm3, 1.0e-30) - 1.0,
        "mesh_area_mm2_raw_no_boolean": mesh_area_mm2,
        "mesh_volume_mm3_raw_no_boolean": mesh_volume_mm3,
        "side_area_ratio_vs_initial": side_area_mm2 / max(initial_side_mm2, 1.0e-30),
        "visible_area_ratio_vs_initial": visible_area_ratio,
        "average_visibility_proxy": avg_visibility,
        "self_shadow_loss_proxy": 1.0 - avg_visibility,
        "series_resistance_ohm": resistance_ohm,
        "joule_power_w_at_100v": power_w,
        "current_a_at_100v": current_a,
        "jmax_ratio_vs_cylinder_proxy": j_ratio,
        "temperature_max_c_proxy": float(np.max(temp_c)),
        "temperature_mean_area_weighted_c_proxy": float(np.average(temp_c, weights=np.maximum(visible_area_seg_m2, 1.0e-30))),
        "temperature_sigma_area_weighted_c_proxy": float(np.sqrt(np.average((temp_c - np.average(temp_c, weights=np.maximum(visible_area_seg_m2, 1.0e-30))) ** 2, weights=np.maximum(visible_area_seg_m2, 1.0e-30)))),
        "temperature_limit_ok_proxy": float(temp_limit_ok),
        "practical_2800c_ok_proxy": float(practical_temp_ok),
        "life_ratio_min_proxy": float(np.min(life_ratio_seg)),
        "life_30pct_ok_proxy": float(life_ok),
        "radiation_total_w_proxy": float(np.sum(total_rad_w)),
        "radiation_0_3um_w_proxy": float(np.sum(rad_0_3_w)),
        "radiation_0_3um_ratio_vs_baseline_proxy": float(np.sum(rad_0_3_w)) / max(BASELINE_CYLINDER_0_3UM_W, 1.0e-30),
        "outer_helix_axial_clearance_formula_mm_proxy": float(axial_clearance_formula_mm) if cfg.outer_helix_layout else float("nan"),
        "axial_clearance_mm_proxy": axial_clearance_mm,
        "radial_clearance_mm_proxy": radial_clearance_mm,
        "min_clearance_mm_proxy": clearance_min_mm,
        "clearance_ok_proxy": float(clearance_ok),
        "outer_diameter_ok_proxy": float(outer_ok),
        "electrode_contact_ok_proxy": 1.0,
        "hard_constraints_ok_proxy": float(hard_ok),
        "reward_proxy": float(reward_proxy),
    }
    segment_table: Dict[str, np.ndarray] = {
        "segment_index": np.arange(ds_mm.size, dtype=float),
        "x_mid_mm": 0.5 * (centerline_mm[:-1, 0] + centerline_mm[1:, 0]),
        "y_mid_mm": 0.5 * (centerline_mm[:-1, 1] + centerline_mm[1:, 1]),
        "z_mid_mm": 0.5 * (centerline_mm[:-1, 2] + centerline_mm[1:, 2]),
        "length_mm": ds_mm,
        "layer": np.asarray(seg_layer, dtype=float),
        "visibility": effective_visibility_seg,
        "tube_radius_mm": r_seg_mm,
        "tube_side_area_mm2": tube_side_area_seg_mm2,
        "passive_fin_area_mm2": passive_fin_area_seg_mm2,
        "side_area_mm2": radiating_area_seg_mm2,
        "visible_area_m2": visible_area_seg_m2,
        "electrical_area_m2": electrical_area_seg_m2,
        "resistance_ohm": r_seg,
        "power_w": q_seg_w,
        "temperature_c_proxy": temp_c,
        "life_ratio_proxy": life_ratio_seg,
    }
    return metrics, segment_table


def estimate_nonlocal_centerline_clearance_mm(
    centerline_mm: np.ndarray,
    segment_kind: Sequence[str],
    tube_radius_mm: float,
    skip_neighbors: int = 12,
    block_size: int = 384,
) -> float:
    """Approximate non-adjacent point-to-point tube clearance for full reranking.

    This audit focuses on open-cage active/turnback paths.  Electrode leads are
    allowed to merge into pads and route through service space near electrodes,
    so lead-lead and lead-layer contacts are not treated as independent cage
    short circuits here; they must still be checked in the later CAD/FirstOrder
    handoff.  This keeps the audit from falsely rejecting pad/lead fusion while
    still catching dense cage self-intersections.
    """
    pts = np.asarray(centerline_mm, dtype=float)
    n = int(pts.shape[0])
    if n <= max(3, skip_neighbors + 2):
        return float("inf")

    active_segment = np.asarray([kind != "electrode_lead" for kind in segment_kind], dtype=bool)
    active_point = np.zeros(n, dtype=bool)
    if active_segment.size:
        active_point[:-1] |= active_segment
        active_point[1:] |= active_segment
    if int(np.sum(active_point)) <= max(3, skip_neighbors + 2):
        return float("inf")

    all_idx = np.arange(n, dtype=np.int64)
    best_sq = float("inf")
    for start in range(0, n, max(1, block_size)):
        end = min(start + max(1, block_size), n)
        block = pts[start:end]
        diff = block[:, None, :] - pts[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        row_idx = np.arange(start, end, dtype=np.int64)[:, None]
        d2[np.abs(row_idx - all_idx[None, :]) <= int(skip_neighbors)] = np.inf
        d2[~active_point[start:end], :] = np.inf
        d2[:, ~active_point] = np.inf
        local = float(np.min(d2))
        if local < best_sq:
            best_sq = local
    if not math.isfinite(best_sq):
        return float("inf")
    return float(math.sqrt(max(best_sq, 0.0)) - 2.0 * tube_radius_mm)


def refresh_metric_gate_flags(metrics: Dict[str, float], cfg: FourierOpenCageConfig) -> Dict[str, float]:
    """Refresh gate-like scalar flags after a full-geometry audit updates metrics."""
    temp = float(metrics.get("temperature_max_c_proxy", float("inf")))
    life = float(metrics.get("life_ratio_min_proxy", -float("inf")))
    volume_ratio = float(metrics.get("volume_ratio", 0.0))
    clearance = float(metrics.get("min_clearance_mm_proxy", -float("inf")))
    outer_diameter = float(metrics.get("max_outer_diameter_mm", float("inf")))
    outer_limit = float(metrics.get("max_outer_diameter_limit_mm", cfg.max_outer_diameter_mm))
    j_ratio = float(metrics.get("jmax_ratio_vs_cylinder_proxy", float("inf")))
    temp_limit_ok = temp < cfg.max_temp_c
    practical_temp_ok = temp <= cfg.practical_temp_c
    life_ok = life >= cfg.min_life_ratio_required
    volume_ok = abs(volume_ratio - 1.0) <= cfg.volume_relative_tolerance
    clearance_ok = clearance >= 0.0
    outer_ok = outer_diameter <= outer_limit
    shadow = float(metrics.get("self_shadow_loss_proxy", 1.0))
    shadow_ok = shadow <= 0.08
    hard_ok = temp_limit_ok and life_ok and volume_ok and clearance_ok and outer_ok and shadow_ok and j_ratio <= cfg.max_allowed_jmax_ratio
    metrics["temperature_limit_ok_proxy"] = float(temp_limit_ok)
    metrics["practical_2800c_ok_proxy"] = float(practical_temp_ok)
    metrics["life_30pct_ok_proxy"] = float(life_ok)
    metrics["clearance_ok_proxy"] = float(clearance_ok)
    metrics["outer_diameter_ok_proxy"] = float(outer_ok)
    metrics["self_shadow_ok_proxy"] = float(shadow_ok)
    metrics["hard_constraints_ok_proxy"] = float(hard_ok)
    return metrics


def _fibonacci_sphere_directions(count: int) -> np.ndarray:
    count = max(int(count), 16)
    phi = (1.0 + 5.0 ** 0.5) / 2.0
    dirs = []
    for i in range(count):
        z = 1.0 - 2.0 * (i + 0.5) / count
        th = 2.0 * math.pi * i / phi
        r = math.sqrt(max(0.0, 1.0 - z * z))
        dirs.append((math.cos(th) * r, math.sin(th) * r, z))
    return np.asarray(dirs, dtype=float)


def estimate_centerline_ray_escape_proxy(
    centerline_mm: np.ndarray,
    segment_kind: Sequence[str],
    tube_radius_mm: float,
    neighbor_skip_segments: int = 8,
    direction_count: int = 128,
    max_sample_segments: int = 420,
) -> Dict[str, np.ndarray | float]:
    """Conservative centerline ray escape audit for dense open-cage tubes.

    This is still not MAPDL radiosity.  It deliberately answers a simpler
    question than the previous pair-loss proxy: from representative tube
    centerline segments, what fraction of directions reaches the enclosure
    without hitting another tube segment?  Dense multi-layer cages that look
    open in projected area but have many line-of-sight blockers are therefore
    penalized instead of being capped to an optimistic small pair loss.
    """
    pts = np.asarray(centerline_mm, dtype=float)
    n = max(0, pts.shape[0] - 1)
    if pts.ndim != 2 or pts.shape[1] < 3 or n <= 0:
        return {
            "escape": np.array([], dtype=float),
            "occlusion": np.array([], dtype=float),
            "sampled_indices": np.array([], dtype=int),
            "direction_count": 0.0,
            "sample_stride": 0.0,
            "area_weighted_escape": float("nan"),
            "area_weighted_blocked": float("nan"),
        }

    radius = max(float(tube_radius_mm), 1.0e-9)
    seg_vec = pts[1:] - pts[:-1]
    ds = np.linalg.norm(seg_vec, axis=1)
    mids = 0.5 * (pts[:-1] + pts[1:])
    kinds = list(segment_kind)
    if len(kinds) != n:
        kinds = ["fourier_layer"] * n
    active = np.asarray([kind != "electrode_lead" for kind in kinds], dtype=bool)
    radiating = np.isfinite(ds) & (ds > 0.0) & active
    all_active = np.where(radiating)[0]
    if all_active.size == 0:
        all_active = np.where(np.isfinite(ds) & (ds > 0.0))[0]
    if all_active.size == 0:
        return {
            "escape": np.ones(n, dtype=float),
            "occlusion": np.zeros(n, dtype=float),
            "sampled_indices": np.array([], dtype=int),
            "direction_count": 0.0,
            "sample_stride": 0.0,
            "area_weighted_escape": 1.0,
            "area_weighted_blocked": 0.0,
        }

    stride = max(1, int(math.ceil(all_active.size / max(1, int(max_sample_segments)))))
    sample_idx = all_active[::stride]
    dirs_all = _fibonacci_sphere_directions(direction_count)
    skip = max(3, int(neighbor_skip_segments))
    escape_sample = np.ones(sample_idx.size, dtype=float)
    block_sample = np.zeros(sample_idx.size, dtype=float)
    all_idx = np.arange(n, dtype=np.int64)
    finite_blocker = np.isfinite(ds) & (ds > 0.0)
    seg_a = pts[:-1]
    seg_ba = seg_vec
    seg_len2 = np.einsum("ij,ij->i", seg_ba, seg_ba)
    hit_radius_sq = (radius * 1.02) ** 2

    for out_i, ii in enumerate(sample_idx):
        p = mids[ii]
        radial = np.array([p[0], p[1], 0.0], dtype=float)
        radial_norm = float(np.linalg.norm(radial))
        if radial_norm > 1.0e-12:
            radial = radial / radial_norm
            dirs = dirs_all[(dirs_all @ radial) > -0.15]
            if dirs.size == 0:
                dirs = dirs_all
        else:
            dirs = dirs_all

        blocker_mask = finite_blocker & active
        blocker_mask[np.abs(all_idx - int(ii)) <= skip] = False
        blocker_idx = all_idx[blocker_mask]
        if blocker_idx.size == 0:
            continue

        a_block = seg_a[blocker_idx]
        ba_block = seg_ba[blocker_idx]
        ccoef = seg_len2[blocker_idx]
        origin = p + radial * radius * 1.01 if radial_norm > 1.0e-12 else p
        ap_block = origin[None, :] - a_block
        ecoef = -np.sum(ap_block * ba_block, axis=1)

        d = normalize_rows(dirs, fallback=(1.0, 0.0, 0.0))[:, None, :]
        ba = ba_block[None, :, :]
        ap = ap_block[None, :, :]
        bcoef = -np.sum(d * ba, axis=2)
        dcoef = np.sum(d * ap, axis=2)
        den = ccoef[None, :] - bcoef * bcoef
        ok = np.abs(den) > 1.0e-12
        safe_den = np.where(ok, den, 1.0)
        t = np.where(ok, (bcoef * ecoef[None, :] - ccoef[None, :] * dcoef) / safe_den, 0.0)
        u = np.where(ok, (bcoef * dcoef - ecoef[None, :]) / safe_den, 0.0)
        t = np.maximum(t, 0.0)
        u = np.clip(u, 0.0, 1.0)
        dist_vec = (origin[None, None, :] + t[:, :, None] * d) - (a_block[None, :, :] + u[:, :, None] * ba)
        dist_sq = np.einsum("mki,mki->mk", dist_vec, dist_vec)
        blocked = np.any((t > radius * 0.25) & (dist_sq < hit_radius_sq), axis=1)

        block_frac = float(np.mean(blocked)) if blocked.size else 0.0
        block_sample[out_i] = block_frac
        escape_sample[out_i] = float(np.clip(1.0 - block_frac, 0.03, 1.0))

    escape = np.ones(n, dtype=float)
    if sample_idx.size == 1:
        escape[radiating] = escape_sample[0]
    else:
        escape[radiating] = np.interp(np.where(radiating)[0].astype(float), sample_idx.astype(float), escape_sample)
    escape = np.clip(escape, 0.03, 1.0)
    occlusion = -np.log(np.maximum(escape, 1.0e-12))
    weights = np.maximum(ds[radiating], 1.0e-30)
    area_weighted_escape = float(np.average(escape[radiating], weights=weights)) if np.any(radiating) else float(np.mean(escape))
    return {
        "escape": escape,
        "occlusion": occlusion,
        "sampled_indices": sample_idx,
        "direction_count": float(direction_count),
        "sample_stride": float(stride),
        "area_weighted_escape": area_weighted_escape,
        "area_weighted_blocked": float(1.0 - area_weighted_escape),
    }


def apply_full_geometry_audit(geom: OpenCageGeometry, clearance_skip_neighbors: int = 12) -> OpenCageGeometry:
    metrics = dict(geom.metrics)
    formula_clearance = float(metrics.get("min_clearance_mm_proxy", 0.0))
    collision_radius_mm = float(metrics.get("tube_radius_max_mm", geom.tube_radius_mm))
    if geom.cfg.hybrid_topology_layout and float(metrics.get("passive_fin_volume_mm3", 0.0)) > 0.0:
        collision_radius_mm += 0.5 * max(float(geom.cfg.fin_radial_height_mm), 0.0)
    nonlocal_clearance = estimate_nonlocal_centerline_clearance_mm(
        geom.centerline_mm,
        geom.segment_kind,
        collision_radius_mm,
        skip_neighbors=clearance_skip_neighbors,
    )
    audited_clearance = min(formula_clearance, nonlocal_clearance)
    metrics["formula_min_clearance_mm_proxy"] = formula_clearance
    metrics["nonlocal_centerline_clearance_mm_proxy"] = nonlocal_clearance
    metrics["min_clearance_mm_proxy"] = audited_clearance
    metrics["full_geometry_audit_enabled_proxy"] = 1.0
    metrics["full_geometry_audit_skip_neighbors"] = float(clearance_skip_neighbors)
    geom.metrics = refresh_metric_gate_flags(metrics, geom.cfg)
    return geom


def apply_radiosity_style_audit(
    geom: OpenCageGeometry,
    neighbor_skip_segments: int = 8,
    ray_direction_count: int = FULL_RADIOSITY_RAY_DIRECTION_COUNT,
    ray_max_sample_segments: int = FULL_RADIOSITY_RAY_MAX_SAMPLE_SEGMENTS,
) -> OpenCageGeometry:
    """Re-rank radiation with a FirstOrder/RDSF-inspired sidewall escape audit.

    This is not MAPDL radiosity.  It mirrors the important FirstOrder boundary
    choices for RL reranking: tube sidewalls radiate, pad/cap faces are not
    added as extra radiating area, and a blackbody enclosure is approximated by
    an area-weighted escape factor after tube-to-tube occlusion checks.
    """
    seg = geom.segment_table
    ds_mm = np.asarray(seg["length_mm"], dtype=float)
    side_area_mm2 = np.asarray(seg["side_area_mm2"], dtype=float)
    power_w = np.asarray(seg["power_w"], dtype=float)
    n = int(ds_mm.size)
    if n == 0:
        return geom

    base_visibility = np.clip(np.asarray(seg.get("visibility", geom.segment_visibility), dtype=float), 0.02, 1.0)
    radiating = np.isfinite(side_area_mm2) & (side_area_mm2 > 0.0) & np.isfinite(power_w)
    r_seg_mm = np.asarray(seg.get("tube_radius_mm", np.full(n, geom.tube_radius_mm)), dtype=float)
    if r_seg_mm.size != n:
        r_seg_mm = np.full(n, geom.tube_radius_mm, dtype=float)
    ray_hit_radius_mm = max(float(geom.tube_radius_mm), float(np.max(r_seg_mm)) if r_seg_mm.size else float(geom.tube_radius_mm))
    skip = max(3, int(neighbor_skip_segments))
    ray_diag = estimate_centerline_ray_escape_proxy(
        geom.centerline_mm,
        geom.segment_kind,
        ray_hit_radius_mm,
        neighbor_skip_segments=skip,
        direction_count=ray_direction_count,
        max_sample_segments=ray_max_sample_segments,
    )
    ray_escape = np.asarray(ray_diag.get("escape", np.ones(n, dtype=float)), dtype=float)
    if ray_escape.size != n:
        ray_escape = np.ones(n, dtype=float)
    raw_escape = base_visibility * np.clip(ray_escape, 0.03, 1.0)
    escape = np.clip(raw_escape, 0.03, 1.0)
    occlusion = -np.log(np.maximum(escape, 1.0e-12))
    visible_area_m2 = side_area_mm2 * escape * 1.0e-6
    temp_k = _temp_from_power_area(power_w, visible_area_m2, geom.cfg)
    temp_c = temp_k - 273.15
    eps = eps_total_for_temp(temp_k, geom.cfg)
    total_rad_w = eps * SIGMA_SB * np.maximum(temp_k**4 - T_ENV_K**4, 0.0) * visible_area_m2
    frac_short = blackbody_fraction_0_3um_array(temp_k)
    rad_0_3_w = geom.cfg.eps_short_0_3um * frac_short * SIGMA_SB * np.maximum(temp_k**4 - T_ENV_K**4, 0.0) * visible_area_m2
    baseline_gamma = float(tungsten_evaporation_flux_kg_m2_s(BASELINE_CYLINDER_SIDE_TEMP_C + 273.15))
    gamma_seg = tungsten_evaporation_flux_kg_m2_s(temp_k)
    life_ratio_seg = (r_seg_mm / max(geom.cfg.initial_radius_mm, 1.0e-12)) * baseline_gamma / np.maximum(gamma_seg, 1.0e-300)

    weights_m2 = np.maximum(visible_area_m2, 1.0e-30)
    temp_mean = float(np.average(temp_c, weights=weights_m2))
    metrics = dict(geom.metrics)
    metrics.setdefault("temperature_max_c_pre_radiosity_proxy", float(metrics.get("temperature_max_c_proxy", float("nan"))))
    metrics.setdefault("life_ratio_min_pre_radiosity_proxy", float(metrics.get("life_ratio_min_proxy", float("nan"))))
    metrics.setdefault("radiation_total_w_pre_radiosity_proxy", float(metrics.get("radiation_total_w_proxy", float("nan"))))
    metrics.setdefault("radiation_0_3um_w_pre_radiosity_proxy", float(metrics.get("radiation_0_3um_w_proxy", float("nan"))))
    metrics.setdefault("radiation_0_3um_ratio_pre_radiosity_proxy", float(metrics.get("radiation_0_3um_ratio_vs_baseline_proxy", float("nan"))))
    metrics.setdefault("self_shadow_loss_pre_radiosity_proxy", float(metrics.get("self_shadow_loss_proxy", float("nan"))))

    visible_area_mm2 = float(np.sum(visible_area_m2) * 1.0e6)
    side_area_total_mm2 = float(np.sum(side_area_mm2[radiating]))
    area_weighted_escape = float(np.average(escape[radiating], weights=np.maximum(side_area_mm2[radiating], 1.0e-30))) if np.any(radiating) else 0.0
    zero_row_risk = radiating & ((raw_escape < 0.08) | (occlusion > 1.20))
    metrics["radiosity_style_audit_enabled_proxy"] = 1.0
    metrics["radiosity_reference_sidewall_only_proxy"] = 1.0
    metrics["radiosity_reference_include_caps_proxy"] = 0.0
    metrics["radiosity_reference_explicit_blackbody_enclosure_proxy"] = 1.0
    metrics["radiosity_neighbor_skip_segments_proxy"] = float(skip)
    metrics["radiosity_radiating_side_area_mm2_proxy"] = side_area_total_mm2
    metrics["radiosity_visible_side_area_mm2_proxy"] = visible_area_mm2
    metrics["radiosity_enclosure_escape_factor_area_weighted_proxy"] = area_weighted_escape
    metrics["radiosity_self_view_loss_proxy"] = 1.0 - area_weighted_escape
    metrics["radiosity_occlusion_mean_proxy"] = float(np.average(occlusion[radiating], weights=np.maximum(side_area_mm2[radiating], 1.0e-30))) if np.any(radiating) else 0.0
    metrics["radiosity_occlusion_max_proxy"] = float(np.max(occlusion[radiating])) if np.any(radiating) else 0.0
    metrics["radiosity_viewfactor_zero_row_risk_fraction_proxy"] = float(np.sum(zero_row_risk) / max(int(np.sum(radiating)), 1))
    metrics["radiosity_ray_escape_factor_area_weighted_proxy"] = float(ray_diag.get("area_weighted_escape", area_weighted_escape))
    metrics["radiosity_ray_blocked_fraction_area_weighted_proxy"] = float(ray_diag.get("area_weighted_blocked", 1.0 - area_weighted_escape))
    metrics["radiosity_ray_active_blocker_policy_proxy"] = 1.0
    metrics["radiosity_ray_direction_count_proxy"] = float(ray_diag.get("direction_count", 0.0))
    metrics["radiosity_ray_sample_stride_proxy"] = float(ray_diag.get("sample_stride", 0.0))
    metrics["radiosity_ray_sample_count_proxy"] = float(len(np.asarray(ray_diag.get("sampled_indices", []))))
    metrics["radiosity_energy_balance_power_w_proxy"] = float(np.sum(power_w))
    metrics["radiosity_energy_balance_residual_w_proxy"] = float(np.sum(power_w) - np.sum(total_rad_w))
    metrics["visible_area_ratio_vs_initial"] = visible_area_mm2 / max(initial_cylinder_side_area_mm2(geom.cfg), 1.0e-30)
    metrics["average_visibility_proxy"] = area_weighted_escape
    metrics["self_shadow_loss_proxy"] = 1.0 - area_weighted_escape
    metrics["temperature_max_c_proxy"] = float(np.max(temp_c))
    metrics["temperature_mean_area_weighted_c_proxy"] = temp_mean
    metrics["temperature_sigma_area_weighted_c_proxy"] = float(np.sqrt(np.average((temp_c - temp_mean) ** 2, weights=weights_m2)))
    metrics["life_ratio_min_proxy"] = float(np.min(life_ratio_seg))
    metrics["radiation_total_w_proxy"] = float(np.sum(total_rad_w))
    metrics["radiation_0_3um_w_proxy"] = float(np.sum(rad_0_3_w))
    metrics["radiation_0_3um_ratio_vs_baseline_proxy"] = float(np.sum(rad_0_3_w)) / max(BASELINE_CYLINDER_0_3UM_W, 1.0e-30)

    tube_side_area_mm2 = np.asarray(seg.get("tube_side_area_mm2", side_area_mm2), dtype=float)
    if tube_side_area_mm2.size != n:
        tube_side_area_mm2 = side_area_mm2
    screen_escape_haircut = float(GATE_THRESHOLDS["firstorder_screen_escape_haircut"])
    screen_escape = np.clip(escape * screen_escape_haircut, 0.03, 1.0)
    screen_visible_area_m2 = np.maximum(tube_side_area_mm2, 0.0) * screen_escape * 1.0e-6
    screen_temp_k = _temp_from_power_area(power_w, screen_visible_area_m2, geom.cfg)
    screen_temp_c = screen_temp_k - 273.15
    screen_eps = eps_total_for_temp(screen_temp_k, geom.cfg)
    screen_total_rad_w = screen_eps * SIGMA_SB * np.maximum(screen_temp_k**4 - T_ENV_K**4, 0.0) * screen_visible_area_m2
    screen_frac_short = blackbody_fraction_0_3um_array(screen_temp_k)
    screen_rad_0_3_w = geom.cfg.eps_short_0_3um * screen_frac_short * SIGMA_SB * np.maximum(screen_temp_k**4 - T_ENV_K**4, 0.0) * screen_visible_area_m2
    screen_gamma_seg = tungsten_evaporation_flux_kg_m2_s(screen_temp_k)
    screen_life_ratio_seg = (r_seg_mm / max(geom.cfg.initial_radius_mm, 1.0e-12)) * baseline_gamma / np.maximum(screen_gamma_seg, 1.0e-300)
    screen_weights_m2 = np.maximum(screen_visible_area_m2, 1.0e-30)
    screen_area_weighted_escape = float(np.average(screen_escape[radiating], weights=np.maximum(tube_side_area_mm2[radiating], 1.0e-30))) if np.any(radiating) else 0.0
    screen_zero_row_risk = radiating & ((screen_escape < 0.08) | ((-np.log(np.maximum(screen_escape, 1.0e-12))) > 1.20))
    screen_rad_ratio = float(np.sum(screen_rad_0_3_w)) / max(BASELINE_CYLINDER_0_3UM_W, 1.0e-30)
    screen_temp_max = float(np.max(screen_temp_c))
    screen_life_min = float(np.min(screen_life_ratio_seg))
    screen_zero_row_fraction = float(np.sum(screen_zero_row_risk) / max(int(np.sum(radiating)), 1))
    screen_ok = bool(
        screen_temp_max < float(GATE_THRESHOLDS["max_firstorder_screen_temp_c"])
        and screen_life_min >= float(GATE_THRESHOLDS["min_firstorder_screen_life_ratio"])
        and screen_rad_ratio >= float(GATE_THRESHOLDS["min_firstorder_screen_radiation_ratio"])
        and screen_area_weighted_escape >= float(GATE_THRESHOLDS["min_firstorder_screen_escape"])
        and screen_zero_row_fraction <= float(GATE_THRESHOLDS["max_firstorder_screen_zero_row_risk"])
    )
    metrics["firstorder_screen_enabled_proxy"] = 1.0
    metrics["firstorder_screen_tube_only_no_passive_fin_credit_proxy"] = 1.0
    metrics["firstorder_screen_escape_haircut_proxy"] = screen_escape_haircut
    metrics["firstorder_screen_visible_tube_area_mm2_proxy"] = float(np.sum(screen_visible_area_m2) * 1.0e6)
    metrics["firstorder_screen_visible_area_ratio_vs_initial_proxy"] = float(np.sum(screen_visible_area_m2) * 1.0e6) / max(initial_cylinder_side_area_mm2(geom.cfg), 1.0e-30)
    metrics["firstorder_screen_escape_factor_area_weighted_proxy"] = screen_area_weighted_escape
    metrics["firstorder_screen_zero_row_risk_fraction_proxy"] = screen_zero_row_fraction
    metrics["firstorder_screen_temperature_max_c_proxy"] = screen_temp_max
    metrics["firstorder_screen_temperature_mean_area_weighted_c_proxy"] = float(np.average(screen_temp_c, weights=screen_weights_m2))
    metrics["firstorder_screen_life_ratio_min_proxy"] = screen_life_min
    metrics["firstorder_screen_radiation_total_w_proxy"] = float(np.sum(screen_total_rad_w))
    metrics["firstorder_screen_radiation_0_3um_w_proxy"] = float(np.sum(screen_rad_0_3_w))
    metrics["firstorder_screen_radiation_0_3um_ratio_vs_baseline_proxy"] = screen_rad_ratio
    metrics["firstorder_screen_ok_proxy"] = float(screen_ok)
    metrics["reward_proxy"] = (
        metrics["radiation_0_3um_ratio_vs_baseline_proxy"]
        * min(1.0, 3000.0 / max(float(metrics["temperature_max_c_proxy"]), 1.0))
        * min(1.0, float(metrics["life_ratio_min_proxy"]) / max(geom.cfg.min_life_ratio_required, 1.0e-12))
        * min(1.0, float(metrics["visible_area_ratio_vs_initial"]) / 5.0)
        * max(0.0, min(1.0, 1.0 - abs(float(metrics["volume_ratio"]) - 1.0) / 0.05))
    )
    geom.metrics = refresh_metric_gate_flags(metrics, geom.cfg)
    seg["base_visibility"] = base_visibility
    seg["visibility"] = escape
    seg["radiosity_escape_factor"] = escape
    seg["radiosity_occlusion_proxy"] = occlusion
    seg["visible_area_m2"] = visible_area_m2
    seg["firstorder_screen_visible_area_m2"] = screen_visible_area_m2
    seg["temperature_c_proxy"] = temp_c
    seg["firstorder_screen_temperature_c_proxy"] = screen_temp_c
    seg["life_ratio_proxy"] = life_ratio_seg
    seg["firstorder_screen_life_ratio_proxy"] = screen_life_ratio_seg
    geom.segment_visibility = escape
    geom.segment_table = seg
    return geom


def build_open_cage_geometry(
    cfg: FourierOpenCageConfig,
    full_audit: bool = False,
    clearance_skip_neighbors: int = 12,
    ray_direction_count: int = FULL_RADIOSITY_RAY_DIRECTION_COUNT,
    ray_max_sample_segments: int = FULL_RADIOSITY_RAY_MAX_SAMPLE_SEGMENTS,
) -> OpenCageGeometry:
    centerline, seg_kind, seg_layer, seg_visibility, radii = build_centerline(cfg)
    if cfg.solve_tube_radius_for_volume:
        tube_radius_profile = solve_tube_radius_profile_mm(centerline, cfg)
    else:
        tube_radius_profile = np.full(centerline.shape[0], cfg.design_tube_radius_mm, dtype=float)
    tube_radius = float(np.max(tube_radius_profile)) if tube_radius_profile.size else float(cfg.design_tube_radius_mm)

    vertices: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []
    append_tube_mesh(vertices, faces, centerline, tube_radius_profile, cfg.tube_theta, cap_ends=True)
    append_passive_fin_mesh(vertices, faces, centerline, tube_radius_profile, cfg)
    append_cylinder_z(vertices, faces, cfg.electrode_radius_mm, 0.0, cfg.electrode_pad_thickness_mm, max(32, cfg.tube_theta * 4))
    append_cylinder_z(vertices, faces, cfg.electrode_radius_mm, cfg.height_mm - cfg.electrode_pad_thickness_mm, cfg.height_mm, max(32, cfg.tube_theta * 4))
    vertices_mm = np.asarray(vertices, dtype=float)
    faces_arr = np.asarray(faces, dtype=np.int64)
    metrics, segment_table = estimate_metrics(cfg, centerline, seg_kind, seg_layer, seg_visibility, tube_radius, tube_radius_profile, vertices_mm, faces_arr)
    geom = OpenCageGeometry(cfg, centerline, seg_kind, seg_layer, seg_visibility, tube_radius, tube_radius_profile, vertices_mm, faces_arr, metrics, radii, segment_table)
    if full_audit:
        geom = apply_full_geometry_audit(geom, clearance_skip_neighbors=clearance_skip_neighbors)
        geom = apply_radiosity_style_audit(
            geom,
            neighbor_skip_segments=max(3, clearance_skip_neighbors // 2),
            ray_direction_count=ray_direction_count,
            ray_max_sample_segments=ray_max_sample_segments,
        )
    else:
        geom = apply_radiosity_style_audit(
            geom,
            neighbor_skip_segments=6,
            ray_direction_count=FAST_RADIOSITY_RAY_DIRECTION_COUNT,
            ray_max_sample_segments=FAST_RADIOSITY_RAY_MAX_SAMPLE_SEGMENTS,
        )
        geom.metrics["fast_radiosity_shadow_audit_enabled_proxy"] = 1.0
    return geom


def write_centerline_csv(path: Path, geom: OpenCageGeometry) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "x_mm", "y_mm", "z_mm", "tube_radius_mm"])
        radii = np.asarray(getattr(geom, "tube_radius_profile_mm", []), dtype=float)
        if radii.size != geom.centerline_mm.shape[0]:
            radii = np.full(geom.centerline_mm.shape[0], geom.tube_radius_mm, dtype=float)
        for i, p in enumerate(geom.centerline_mm):
            writer.writerow([i, float(p[0]), float(p[1]), float(p[2]), float(radii[i])])


def write_segment_csv(path: Path, geom: OpenCageGeometry) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(geom.segment_table.keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([*keys, "kind"])
        rows = zip(*(geom.segment_table[k] for k in keys), geom.segment_kind)
        for row in rows:
            *nums, kind = row
            writer.writerow([*[float(x) for x in nums], kind])


def write_metrics_json(path: Path, geom: OpenCageGeometry) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "design_name": "fourier_open_cage_emitter",
        "rule_interpretation": {
            "height_mm_fixed": geom.cfg.height_mm,
            "electrode_contact_diameter_mm_fixed": 2.0 * geom.cfg.electrode_radius_mm,
            "outer_diameter_not_constrained_to_5mm": True,
            "outer_diameter_limited_to_three_times_initial_diameter_mm": geom.cfg.max_outer_diameter_mm,
            "material_volume_matched_to_initial_cylinder": True,
        },
        "config": asdict(geom.cfg),
        "layer_center_radii_mm": geom.layer_radii_mm,
        "metrics": geom.metrics,
        "baseline_reference": {
            "initial_side_area_mm2": initial_cylinder_side_area_mm2(geom.cfg),
            "initial_volume_mm3": initial_cylinder_volume_mm3(geom.cfg),
            "baseline_0_3um_w": BASELINE_CYLINDER_0_3UM_W,
            "baseline_side_temp_c": BASELINE_CYLINDER_SIDE_TEMP_C,
        },
        "notes": {
            "geometry": "Hybrid continuous Fourier open-cage spine: variable-radius conductive path, two hot-island zones, central cool bridge, proxy cavity/open-window visibility, and STL-visible passive ribs/fins under the <=15 mm user outer-diameter cap.",
            "stl_union": "The STL is exported as overlapping closed tube/pad/rib shells without boolean union; analytic volume is used for volume matching.",
            "visibility": "Full-resolution exports use a FirstOrder/RDSF-inspired sidewall/rib radiosity-style escape audit; final FirstOrder/RDSF must still verify true view factors.",
        },
    }
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _points_attr(points: Iterable[Tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def write_preview_svg(path: Path, geom: OpenCageGeometry) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    c = geom.centerline_mm
    rr = np.hypot(c[:, 0], c[:, 1])
    z = c[:, 2]
    r_node = np.asarray(getattr(geom, "tube_radius_profile_mm", []), dtype=float)
    if r_node.size != c.shape[0]:
        r_node = np.full(c.shape[0], geom.tube_radius_mm, dtype=float)
    fin_h = max(float(geom.cfg.fin_radial_height_mm), 0.0) if float(geom.metrics.get("passive_fin_volume_mm3", 0.0)) > 0.0 else 0.0
    envelope = rr + r_node + fin_h
    seg = geom.segment_table
    temp = seg["temperature_c_proxy"]
    zmid = seg["z_mid_mm"]
    width, height = 1420, 920
    panel_w, panel_h = 590, 300
    x0, y0 = 70.0, 115.0
    x1, y1 = 70.0, 520.0
    x2, y2 = 750.0, 115.0
    x3, y3 = 750.0, 520.0
    r_plot = max(float(np.max(envelope)), geom.cfg.electrode_radius_mm)

    def sx(zz: float, px0: float) -> float:
        return px0 + zz / geom.cfg.height_mm * panel_w

    side_top = [(sx(float(zz), x0), y0 + panel_h / 2.0 - float(rad) / r_plot * panel_h / 2.0) for zz, rad in zip(z, envelope)]
    side_bot = [(sx(float(zz), x0), y0 + panel_h / 2.0 + float(rad) / r_plot * panel_h / 2.0) for zz, rad in zip(reversed(z), reversed(envelope))]
    top_scale = panel_h / (2.0 * r_plot)
    step = max(len(c) // 1200, 1)
    top_line = [(x1 + panel_w / 2.0 + float(p[0]) * top_scale, y1 + panel_h / 2.0 - float(p[1]) * top_scale) for p in c[::step]]
    temp_min, temp_max = float(np.min(temp)), float(np.max(temp))

    def sy_temp(tv: float) -> float:
        return y3 + panel_h - (tv - temp_min) / max(temp_max - temp_min, 1.0e-12) * panel_h

    temp_line = [(sx(float(zz), x3), sy_temp(float(tv))) for zz, tv in zip(zmid, temp)]
    max_temp_y = sy_temp(geom.cfg.max_temp_c)
    init_r = geom.cfg.initial_radius_mm * top_scale
    electrode_r = geom.cfg.electrode_radius_mm * top_scale
    m = geom.metrics
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#f8fafc"/>
  <style>
    text {{ font-family: Arial, 'Microsoft YaHei', sans-serif; fill: #172554; }}
    .panel {{ fill: #ffffff; stroke: #cbd5e1; stroke-width: 1.2; }}
  </style>
  <text x="64" y="48" font-size="27" font-weight="700">15mm 外径受限 Fourier open-cage 钨发射体</text>
  <text x="64" y="76" font-size="15">15mm 高度、两端 5mm 电极接触保留；外径≤{geom.cfg.max_outer_diameter_mm:.1f}mm（≤原始直径3倍）；100V 代理筛选。</text>

  <rect x="{x0-22}" y="{y0-42}" width="{panel_w+44}" height="{panel_h+72}" rx="16" class="panel"/>
  <text x="{x0}" y="{y0-16}" font-size="18" font-weight="700">侧向展开包络</text>
  <polygon points="{_points_attr(side_top + side_bot)}" fill="#fed7aa" stroke="#ea580c" stroke-width="1.5" opacity="0.78"/>
  <line x1="{x0}" y1="{y0 + panel_h/2:.2f}" x2="{x0+panel_w}" y2="{y0 + panel_h/2:.2f}" stroke="#64748b" stroke-dasharray="6 5"/>

  <rect x="{x1-22}" y="{y1-42}" width="{panel_w+44}" height="{panel_h+72}" rx="16" class="panel"/>
  <text x="{x1}" y="{y1-16}" font-size="18" font-weight="700">俯视 Fourier open-cage 中心线</text>
  <circle cx="{x1 + panel_w/2:.2f}" cy="{y1 + panel_h/2:.2f}" r="{init_r:.2f}" fill="none" stroke="#94a3b8" stroke-dasharray="8 6"/>
  <circle cx="{x1 + panel_w/2:.2f}" cy="{y1 + panel_h/2:.2f}" r="{electrode_r:.2f}" fill="none" stroke="#0f766e" stroke-dasharray="4 4"/>
  <polyline points="{_points_attr(top_line)}" fill="none" stroke="#2563eb" stroke-width="1.15" opacity="0.86"/>

  <rect x="{x2-22}" y="{y2-42}" width="{panel_w+44}" height="{panel_h+72}" rx="16" class="panel"/>
  <text x="{x2}" y="{y2-16}" font-size="18" font-weight="700">关键指标</text>
  <text x="{x2}" y="{y2+26}" font-size="15">外径≈{m['max_outer_diameter_mm']:.2f} mm；路径≈{m['path_length_total_mm']:.0f} mm；R≈{m['series_resistance_ohm']:.2f} Ω</text>
  <text x="{x2}" y="{y2+58}" font-size="15">P@100V≈{m['joule_power_w_at_100v']:.1f} W；Tmax≈{m['temperature_max_c_proxy']:.0f} ℃；life_min≈{m['life_ratio_min_proxy']:.2g}</text>
  <text x="{x2}" y="{y2+90}" font-size="15">可见面积≈{m['visible_area_ratio_vs_initial']:.2f}x；自遮挡损失≈{m['self_shadow_loss_proxy']:.2f}；0-3μm≈{m['radiation_0_3um_ratio_vs_baseline_proxy']:.2f}x</text>
  <text x="{x2}" y="{y2+122}" font-size="15">体积比≈{m['volume_ratio']:.4f}；Jmax≈{m['jmax_ratio_vs_cylinder_proxy']:.2f}x；hard_ok={int(m['hard_constraints_ok_proxy'])}</text>

  <rect x="{x3-22}" y="{y3-42}" width="{panel_w+44}" height="{panel_h+72}" rx="16" class="panel"/>
  <text x="{x3}" y="{y3-16}" font-size="18" font-weight="700">沿路径温度代理</text>
  <polyline points="{_points_attr(temp_line)}" fill="none" stroke="#dc2626" stroke-width="1.6"/>
  <line x1="{x3}" y1="{max_temp_y:.2f}" x2="{x3+panel_w}" y2="{max_temp_y:.2f}" stroke="#991b1b" stroke-width="1.1" stroke-dasharray="7 5"/>
  <text x="{x3+8}" y="{max_temp_y-8:.2f}" font-size="13" fill="#991b1b">3000 ℃</text>
</svg>
'''
    path.write_text(svg, encoding="utf-8")


def export_open_cage_geometry(
    geom: OpenCageGeometry,
    out: Path,
    prefix: str = "fourier_open_cage",
    final_design_alias: bool = False,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    stl_path = out / f"{prefix}_concept.stl"
    write_ascii_stl(stl_path, geom.vertices_mm, geom.faces, solid_name=prefix)
    write_centerline_csv(out / f"{prefix}_centerline.csv", geom)
    write_segment_csv(out / f"{prefix}_segments.csv", geom)
    write_metrics_json(out / f"{prefix}_metrics.json", geom)
    write_preview_svg(out / f"{prefix}_preview.svg", geom)
    if final_design_alias:
        shutil.copy2(stl_path, out / "final_design.stl")


# ---------------------------------------------------------------------------
# RL action space, scoring gates, and rewards
# ---------------------------------------------------------------------------

ACTION_NAMES = [
    "open_cage_radius_mm",
    "layer_count_continuous_rounded",
    "turns_per_layer_continuous_rounded",
    "layer_radial_pitch_mm",
    "radial_fourier_amp_mm",
    "second_radial_fourier_amp_mm",
    "layer_phase_offset_rad",
    "radius_hot_island_amp",
    "radius_center_cool_reduction",
    "radius_fourier_profile_amp",
    "passive_fin_volume_fraction",
    "passive_fin_area_multiplier",
    "passive_fin_hot_zone_bias",
    "fin_radial_height_mm",
]

# 15 mm outer-diameter constrained search ranges.  Turns are interpreted as
# vertical serpentine rail count when vertical_serpentine_layout is enabled.
# The range is centered on heat/life-feasible 15 mm candidates; self-shadowing
# remains the main conservative audit limiter.
PARAM_RANGES: Dict[str, Tuple[float, float]] = {
    "open_cage_radius_mm": (6.45, 6.95),
    "layer_count_continuous_rounded": (5.0, 8.0),
    "turns_per_layer_continuous_rounded": (30.0, 56.0),
    "layer_radial_pitch_mm": (0.40, 0.64),
    "radial_fourier_amp_mm": (0.00, 0.035),
    "second_radial_fourier_amp_mm": (0.00, 0.018),
    "layer_phase_offset_rad": (0.04, 0.18),
    "radius_hot_island_amp": (0.02, 0.24),
    "radius_center_cool_reduction": (0.00, 0.28),
    "radius_fourier_profile_amp": (0.00, 0.12),
    "passive_fin_volume_fraction": (0.00, 0.20),
    "passive_fin_area_multiplier": (1.00, 2.70),
    "passive_fin_hot_zone_bias": (0.00, 1.20),
    "fin_radial_height_mm": (0.00, 0.24),
}

CONFIG_KEYS = [
    "max_outer_diameter_mm",
    "open_cage_radius_mm",
    "layer_count",
    "turns_per_layer",
    "layer_radial_pitch_mm",
    "radial_fourier_amp_mm",
    "second_radial_fourier_amp_mm",
    "layer_phase_offset_rad",
    "vertical_serpentine_layout",
    "outer_helix_layout",
    "hybrid_topology_layout",
    "variable_radius_profile",
    "radius_hot_island_amp",
    "radius_center_cool_reduction",
    "radius_fourier_profile_amp",
    "radius_profile_order",
    "passive_fin_volume_fraction",
    "passive_fin_area_multiplier",
    "passive_fin_hot_zone_bias",
    "passive_fin_visibility",
    "fin_radial_height_mm",
    "fin_mesh_stride",
]

METRIC_KEYS = [
    "fixed_voltage_v",
    "open_cage_outer_radius_mm",
    "max_outer_diameter_mm",
    "max_outer_diameter_limit_mm",
    "outer_diameter_ok_proxy",
    "height_mm",
    "electrode_contact_diameter_mm",
    "tube_radius_mm_solved",
    "tube_radius_min_mm",
    "tube_radius_max_mm",
    "conductive_tube_volume_mm3",
    "passive_fin_volume_mm3",
    "passive_fin_area_mm2",
    "hybrid_topology_enabled_proxy",
    "variable_radius_profile_enabled_proxy",
    "radius_profile_order",
    "layer_count",
    "turns_per_layer",
    "path_length_total_mm",
    "active_layer_path_length_mm",
    "analytic_volume_mm3",
    "target_initial_volume_mm3",
    "volume_ratio",
    "volume_relative_error",
    "visible_area_ratio_vs_initial",
    "average_visibility_proxy",
    "self_shadow_loss_proxy",
    "radiosity_style_audit_enabled_proxy",
    "radiosity_enclosure_escape_factor_area_weighted_proxy",
    "radiosity_self_view_loss_proxy",
    "radiosity_occlusion_mean_proxy",
    "radiosity_occlusion_max_proxy",
    "radiosity_viewfactor_zero_row_risk_fraction_proxy",
    "radiosity_radiating_side_area_mm2_proxy",
    "radiosity_visible_side_area_mm2_proxy",
    "firstorder_screen_enabled_proxy",
    "firstorder_screen_tube_only_no_passive_fin_credit_proxy",
    "firstorder_screen_escape_haircut_proxy",
    "firstorder_screen_visible_tube_area_mm2_proxy",
    "firstorder_screen_visible_area_ratio_vs_initial_proxy",
    "firstorder_screen_escape_factor_area_weighted_proxy",
    "firstorder_screen_zero_row_risk_fraction_proxy",
    "firstorder_screen_temperature_max_c_proxy",
    "firstorder_screen_temperature_mean_area_weighted_c_proxy",
    "firstorder_screen_life_ratio_min_proxy",
    "firstorder_screen_radiation_total_w_proxy",
    "firstorder_screen_radiation_0_3um_w_proxy",
    "firstorder_screen_radiation_0_3um_ratio_vs_baseline_proxy",
    "firstorder_screen_ok_proxy",
    "series_resistance_ohm",
    "joule_power_w_at_100v",
    "current_a_at_100v",
    "jmax_ratio_vs_cylinder_proxy",
    "temperature_max_c_proxy",
    "temperature_mean_area_weighted_c_proxy",
    "temperature_sigma_area_weighted_c_proxy",
    "life_ratio_min_proxy",
    "life_30pct_ok_proxy",
    "radiation_total_w_proxy",
    "radiation_0_3um_w_proxy",
    "radiation_0_3um_ratio_vs_baseline_proxy",
    "axial_clearance_mm_proxy",
    "radial_clearance_mm_proxy",
    "min_clearance_mm_proxy",
    "clearance_ok_proxy",
    "electrode_contact_ok_proxy",
    "hard_constraints_ok_proxy",
    "reward_proxy",
]

GATE_THRESHOLDS = {
    "max_temp_c": 3000.0,
    "practical_temp_c": 2800.0,
    "min_life_ratio_hard": 0.30,
    "min_life_ratio_full_score": 0.50,
    "min_radiation_ratio_full_score": 1.30,
    "max_self_shadow_loss": 0.08,
    "max_outer_diameter_mm": 15.0,
    "min_clearance_mm_hard": 0.0,
    "min_clearance_mm_export": 0.05,
    "max_j_ratio": 8.0,
    "max_volume_relative_error": 0.015,
    "firstorder_screen_escape_haircut": 0.90,
    "min_firstorder_screen_escape": 0.75,
    "max_firstorder_screen_temp_c": 3000.0,
    "min_firstorder_screen_life_ratio": 0.30,
    "min_firstorder_screen_radiation_ratio": 1.30,
    "max_firstorder_screen_zero_row_risk": 0.02,
}


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _map_action_value(raw: float, name: str) -> float:
    lo, hi = PARAM_RANGES[name]
    u = _clip01((float(raw) + 1.0) * 0.5)
    return lo + (hi - lo) * u


def action_to_config(action: np.ndarray, base: FourierOpenCageConfig) -> FourierOpenCageConfig:
    a = np.asarray(action, dtype=float).reshape(-1)
    if a.size != len(ACTION_NAMES):
        raise ValueError(f"expected action size {len(ACTION_NAMES)}, got {a.size}")
    mapped = {name: _map_action_value(a[i], name) for i, name in enumerate(ACTION_NAMES)}
    return replace(
        base,
        open_cage_radius_mm=float(mapped["open_cage_radius_mm"]),
        layer_count=int(np.clip(round(mapped["layer_count_continuous_rounded"]), 5, 8)),
        turns_per_layer=int(np.clip(round(mapped["turns_per_layer_continuous_rounded"]), 30, 56)),
        layer_radial_pitch_mm=float(mapped["layer_radial_pitch_mm"]),
        radial_fourier_amp_mm=float(mapped["radial_fourier_amp_mm"]),
        second_radial_fourier_amp_mm=float(mapped["second_radial_fourier_amp_mm"]),
        layer_phase_offset_rad=float(mapped["layer_phase_offset_rad"]),
        hybrid_topology_layout=True,
        variable_radius_profile=True,
        radius_hot_island_amp=float(mapped["radius_hot_island_amp"]),
        radius_center_cool_reduction=float(mapped["radius_center_cool_reduction"]),
        radius_fourier_profile_amp=float(mapped["radius_fourier_profile_amp"]),
        radius_profile_order=20,
        passive_fin_volume_fraction=float(mapped["passive_fin_volume_fraction"]),
        passive_fin_area_multiplier=float(mapped["passive_fin_area_multiplier"]),
        passive_fin_hot_zone_bias=float(mapped["passive_fin_hot_zone_bias"]),
        passive_fin_visibility=0.92,
        fin_radial_height_mm=float(mapped["fin_radial_height_mm"]),
        outer_visibility=0.99,
        inner_visibility_decay=1.00,
        connector_visibility=0.96,
    )


def config_to_action(cfg: FourierOpenCageConfig) -> np.ndarray:
    values = {
        "open_cage_radius_mm": float(cfg.open_cage_radius_mm),
        "layer_count_continuous_rounded": float(cfg.layer_count),
        "turns_per_layer_continuous_rounded": float(cfg.turns_per_layer),
        "layer_radial_pitch_mm": float(cfg.layer_radial_pitch_mm),
        "radial_fourier_amp_mm": float(cfg.radial_fourier_amp_mm),
        "second_radial_fourier_amp_mm": float(cfg.second_radial_fourier_amp_mm),
        "layer_phase_offset_rad": float(cfg.layer_phase_offset_rad),
        "radius_hot_island_amp": float(cfg.radius_hot_island_amp),
        "radius_center_cool_reduction": float(cfg.radius_center_cool_reduction),
        "radius_fourier_profile_amp": float(cfg.radius_fourier_profile_amp),
        "passive_fin_volume_fraction": float(cfg.passive_fin_volume_fraction),
        "passive_fin_area_multiplier": float(cfg.passive_fin_area_multiplier),
        "passive_fin_hot_zone_bias": float(cfg.passive_fin_hot_zone_bias),
        "fin_radial_height_mm": float(cfg.fin_radial_height_mm),
    }
    action: List[float] = []
    for name in ACTION_NAMES:
        lo, hi = PARAM_RANGES[name]
        u = (float(values[name]) - lo) / max(hi - lo, 1.0e-12)
        action.append(2.0 * _clip01(u) - 1.0)
    return np.asarray(action, dtype=float)


def compact_config(cfg: FourierOpenCageConfig) -> Dict[str, float]:
    return {
        "max_outer_diameter_mm": float(cfg.max_outer_diameter_mm),
        "open_cage_radius_mm": float(cfg.open_cage_radius_mm),
        "layer_count": float(cfg.layer_count),
        "turns_per_layer": float(cfg.turns_per_layer),
        "layer_radial_pitch_mm": float(cfg.layer_radial_pitch_mm),
        "radial_fourier_amp_mm": float(cfg.radial_fourier_amp_mm),
        "second_radial_fourier_amp_mm": float(cfg.second_radial_fourier_amp_mm),
        "layer_phase_offset_rad": float(cfg.layer_phase_offset_rad),
        "vertical_serpentine_layout": float(bool(cfg.vertical_serpentine_layout)),
        "outer_helix_layout": float(bool(cfg.outer_helix_layout)),
        "hybrid_topology_layout": float(bool(cfg.hybrid_topology_layout)),
        "variable_radius_profile": float(bool(cfg.variable_radius_profile)),
        "radius_hot_island_amp": float(cfg.radius_hot_island_amp),
        "radius_center_cool_reduction": float(cfg.radius_center_cool_reduction),
        "radius_fourier_profile_amp": float(cfg.radius_fourier_profile_amp),
        "radius_profile_order": float(cfg.radius_profile_order),
        "passive_fin_volume_fraction": float(cfg.passive_fin_volume_fraction),
        "passive_fin_area_multiplier": float(cfg.passive_fin_area_multiplier),
        "passive_fin_hot_zone_bias": float(cfg.passive_fin_hot_zone_bias),
        "passive_fin_visibility": float(cfg.passive_fin_visibility),
        "fin_radial_height_mm": float(cfg.fin_radial_height_mm),
        "fin_mesh_stride": float(cfg.fin_mesh_stride),
    }


def config_from_compact(data: Dict[str, Any], base: FourierOpenCageConfig) -> FourierOpenCageConfig:
    return replace(
        base,
        max_outer_diameter_mm=float(data.get("max_outer_diameter_mm", base.max_outer_diameter_mm)),
        open_cage_radius_mm=float(data["open_cage_radius_mm"]),
        layer_count=int(round(float(data["layer_count"]))),
        turns_per_layer=int(round(float(data["turns_per_layer"]))),
        layer_radial_pitch_mm=float(data["layer_radial_pitch_mm"]),
        radial_fourier_amp_mm=float(data["radial_fourier_amp_mm"]),
        second_radial_fourier_amp_mm=float(data["second_radial_fourier_amp_mm"]),
        layer_phase_offset_rad=float(data["layer_phase_offset_rad"]),
        vertical_serpentine_layout=bool(float(data.get("vertical_serpentine_layout", float(base.vertical_serpentine_layout)))),
        outer_helix_layout=bool(float(data.get("outer_helix_layout", float(base.outer_helix_layout)))),
        hybrid_topology_layout=bool(float(data.get("hybrid_topology_layout", float(base.hybrid_topology_layout)))),
        variable_radius_profile=bool(float(data.get("variable_radius_profile", float(base.variable_radius_profile)))),
        radius_hot_island_amp=float(data.get("radius_hot_island_amp", base.radius_hot_island_amp)),
        radius_center_cool_reduction=float(data.get("radius_center_cool_reduction", base.radius_center_cool_reduction)),
        radius_fourier_profile_amp=float(data.get("radius_fourier_profile_amp", base.radius_fourier_profile_amp)),
        radius_profile_order=int(round(float(data.get("radius_profile_order", base.radius_profile_order)))),
        passive_fin_volume_fraction=float(data.get("passive_fin_volume_fraction", base.passive_fin_volume_fraction)),
        passive_fin_area_multiplier=float(data.get("passive_fin_area_multiplier", base.passive_fin_area_multiplier)),
        passive_fin_hot_zone_bias=float(data.get("passive_fin_hot_zone_bias", base.passive_fin_hot_zone_bias)),
        passive_fin_visibility=float(data.get("passive_fin_visibility", base.passive_fin_visibility)),
        fin_radial_height_mm=float(data.get("fin_radial_height_mm", base.fin_radial_height_mm)),
        fin_mesh_stride=int(round(float(data.get("fin_mesh_stride", base.fin_mesh_stride)))),
        outer_visibility=0.99,
        inner_visibility_decay=1.00,
        connector_visibility=0.96,
    )


def fast_metrics(cfg: FourierOpenCageConfig) -> Dict[str, float]:
    centerline, seg_kind, seg_layer, seg_visibility, radii = build_centerline(cfg)
    if cfg.solve_tube_radius_for_volume:
        tube_radius_profile = solve_tube_radius_profile_mm(centerline, cfg)
    else:
        tube_radius_profile = np.full(centerline.shape[0], cfg.design_tube_radius_mm, dtype=float)
    tube_radius = float(np.max(tube_radius_profile)) if tube_radius_profile.size else float(cfg.design_tube_radius_mm)
    vertices = np.zeros((4, 3), dtype=float)
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    metrics, segment_table = estimate_metrics(cfg, centerline, seg_kind, seg_layer, seg_visibility, tube_radius, tube_radius_profile, vertices, faces)
    geom = OpenCageGeometry(cfg, centerline, seg_kind, seg_layer, seg_visibility, tube_radius, tube_radius_profile, vertices, faces, metrics, radii, segment_table)
    geom = apply_radiosity_style_audit(
        geom,
        neighbor_skip_segments=6,
        ray_direction_count=FAST_RADIOSITY_RAY_DIRECTION_COUNT,
        ray_max_sample_segments=FAST_RADIOSITY_RAY_MAX_SAMPLE_SEGMENTS,
    )
    geom.metrics["fast_radiosity_shadow_audit_enabled_proxy"] = 1.0
    return geom.metrics


def hard_gate_status(metrics: Dict[str, float], error: str = "") -> Dict[str, Any]:
    thresholds = dict(GATE_THRESHOLDS)
    if error or not metrics:
        checks = {
            "no_runtime_error": False,
            "temperature_lt_3000c": False,
            "life_ge_30pct": False,
            "volume_error_ok": False,
            "clearance_nonnegative": False,
            "outer_diameter_ok": False,
            "self_shadow_ok": False,
            "j_ratio_ok": False,
            "electrode_contact_ok": False,
        }
        return {"passed": False, "checks": checks, "thresholds": thresholds, "observed": {"error": error}}

    temp = float(metrics["temperature_max_c_proxy"])
    life = float(metrics["life_ratio_min_proxy"])
    volume_error = abs(float(metrics["volume_ratio"]) - 1.0)
    clearance = float(metrics["min_clearance_mm_proxy"])
    outer_diameter = float(metrics.get("max_outer_diameter_mm", float("inf")))
    j_ratio = float(metrics["jmax_ratio_vs_cylinder_proxy"])
    electrode_ok = float(metrics.get("electrode_contact_ok_proxy", 0.0)) >= 1.0
    shadow = float(metrics.get("self_shadow_loss_proxy", 1.0))
    checks = {
        "no_runtime_error": True,
        "temperature_lt_3000c": temp < thresholds["max_temp_c"],
        "life_ge_30pct": life >= thresholds["min_life_ratio_hard"],
        "volume_error_ok": volume_error <= thresholds["max_volume_relative_error"],
        "clearance_nonnegative": clearance >= thresholds["min_clearance_mm_hard"],
        "outer_diameter_ok": outer_diameter <= thresholds["max_outer_diameter_mm"],
        "self_shadow_ok": shadow <= thresholds["max_self_shadow_loss"],
        "j_ratio_ok": j_ratio <= thresholds["max_j_ratio"],
        "electrode_contact_ok": electrode_ok,
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "thresholds": thresholds,
        "observed": {
            "temperature_max_c_proxy": temp,
            "life_ratio_min_proxy": life,
            "volume_relative_error": volume_error,
            "min_clearance_mm_proxy": clearance,
            "max_outer_diameter_mm": outer_diameter,
            "self_shadow_loss_proxy": shadow,
            "jmax_ratio_vs_cylinder_proxy": j_ratio,
            "electrode_contact_ok_proxy": metrics.get("electrode_contact_ok_proxy"),
        },
    }


def final_export_gate_status(metrics: Dict[str, float], error: str = "") -> Dict[str, Any]:
    hard = hard_gate_status(metrics, error)
    thresholds = dict(GATE_THRESHOLDS)
    if error or not metrics:
        checks = {
            "hard_constraints": False,
            "life_full_score_bracket": False,
            "radiation_full_score_bracket": False,
            "practical_2800c_margin": False,
            "self_shadow_ok": False,
            "outer_diameter_ok": False,
            "clearance_export_margin": False,
            "firstorder_like_screen_ok": False,
        }
        return {"passed": False, "checks": checks, "hard_gate": hard, "thresholds": thresholds, "observed": {"error": error}}

    screen_available = float(metrics.get("firstorder_screen_enabled_proxy", 0.0)) > 0.5
    screen_ok = bool(float(metrics.get("firstorder_screen_ok_proxy", 0.0)) > 0.5) if screen_available else False
    checks = {
        "hard_constraints": bool(hard["passed"]),
        "life_full_score_bracket": float(metrics["life_ratio_min_proxy"]) >= thresholds["min_life_ratio_full_score"],
        "radiation_full_score_bracket": float(metrics["radiation_0_3um_ratio_vs_baseline_proxy"]) >= thresholds["min_radiation_ratio_full_score"],
        "practical_2800c_margin": float(metrics["temperature_max_c_proxy"]) <= thresholds["practical_temp_c"],
        "self_shadow_ok": float(metrics["self_shadow_loss_proxy"]) <= thresholds["max_self_shadow_loss"],
        "outer_diameter_ok": float(metrics.get("max_outer_diameter_mm", float("inf"))) <= thresholds["max_outer_diameter_mm"],
        "clearance_export_margin": float(metrics["min_clearance_mm_proxy"]) >= thresholds["min_clearance_mm_export"],
        "firstorder_like_screen_ok": screen_ok,
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "hard_gate": hard,
        "thresholds": thresholds,
        "observed": {
            "temperature_max_c_proxy": metrics.get("temperature_max_c_proxy"),
            "life_ratio_min_proxy": metrics.get("life_ratio_min_proxy"),
            "radiation_0_3um_ratio_vs_baseline_proxy": metrics.get("radiation_0_3um_ratio_vs_baseline_proxy"),
            "self_shadow_loss_proxy": metrics.get("self_shadow_loss_proxy"),
            "min_clearance_mm_proxy": metrics.get("min_clearance_mm_proxy"),
            "max_outer_diameter_mm": metrics.get("max_outer_diameter_mm"),
            "firstorder_screen_temperature_max_c_proxy": metrics.get("firstorder_screen_temperature_max_c_proxy"),
            "firstorder_screen_life_ratio_min_proxy": metrics.get("firstorder_screen_life_ratio_min_proxy"),
            "firstorder_screen_radiation_0_3um_ratio_vs_baseline_proxy": metrics.get("firstorder_screen_radiation_0_3um_ratio_vs_baseline_proxy"),
            "firstorder_screen_escape_factor_area_weighted_proxy": metrics.get("firstorder_screen_escape_factor_area_weighted_proxy"),
            "firstorder_screen_zero_row_risk_fraction_proxy": metrics.get("firstorder_screen_zero_row_risk_fraction_proxy"),
        },
    }


def reward_breakdown(metrics: Dict[str, float], error: str = "") -> Dict[str, Any]:
    if error or not metrics:
        return {
            "reward": -100.0,
            "components": {"runtime_error_penalty": -100.0},
            "score_brackets": {"runtime_error": error or "missing_metrics"},
        }

    temp = float(metrics["temperature_max_c_proxy"])
    life = float(metrics["life_ratio_min_proxy"])
    rad_ratio = float(metrics["radiation_0_3um_ratio_vs_baseline_proxy"])
    screen_temp = float(metrics.get("firstorder_screen_temperature_max_c_proxy", temp))
    screen_life = float(metrics.get("firstorder_screen_life_ratio_min_proxy", life))
    screen_rad_ratio = float(metrics.get("firstorder_screen_radiation_0_3um_ratio_vs_baseline_proxy", rad_ratio))
    screen_escape = float(metrics.get("firstorder_screen_escape_factor_area_weighted_proxy", metrics.get("radiosity_enclosure_escape_factor_area_weighted_proxy", 0.0)))
    screen_zero_row = float(metrics.get("firstorder_screen_zero_row_risk_fraction_proxy", 1.0))
    screen_ok = bool(float(metrics.get("firstorder_screen_ok_proxy", 0.0)) > 0.5)
    shadow = float(metrics["self_shadow_loss_proxy"])
    clearance = float(metrics["min_clearance_mm_proxy"])
    outer_diameter = float(metrics.get("max_outer_diameter_mm", float("inf")))
    j_ratio = float(metrics["jmax_ratio_vs_cylinder_proxy"])
    volume_error = abs(float(metrics["volume_ratio"]) - 1.0)

    components: Dict[str, float] = {}

    if temp >= GATE_THRESHOLDS["max_temp_c"]:
        components["temperature_hard_penalty"] = -70.0 - (temp - GATE_THRESHOLDS["max_temp_c"]) / 20.0
    else:
        components["temperature_target_reward"] = 8.0 * math.exp(-((temp - 2780.0) / 260.0) ** 2)

    if life >= GATE_THRESHOLDS["min_life_ratio_full_score"]:
        components["life_full_score_reward"] = 34.0 + 8.0 * min(life, 1.0)
        life_bracket = "10pt_ge_50pct"
    elif life >= 0.40:
        components["life_8pt_transition_reward"] = 22.0 + 80.0 * (life - 0.40)
        life_bracket = "8pt_40_to_50pct"
    elif life >= GATE_THRESHOLDS["min_life_ratio_hard"]:
        components["life_6pt_transition_reward"] = 10.0 + 90.0 * (life - GATE_THRESHOLDS["min_life_ratio_hard"])
        life_bracket = "6pt_30_to_40pct"
    else:
        components["life_hard_penalty"] = -35.0 - 90.0 * (GATE_THRESHOLDS["min_life_ratio_hard"] - life)
        life_bracket = "fail_below_30pct"

    if rad_ratio >= GATE_THRESHOLDS["min_radiation_ratio_full_score"]:
        components["radiation_full_score_reward"] = 24.0 + 4.0 * math.log(max(rad_ratio / GATE_THRESHOLDS["min_radiation_ratio_full_score"], 1.0))
        radiation_bracket = "10pt_ge_30pct_gain"
    elif rad_ratio >= 1.15:
        components["radiation_8pt_transition_reward"] = 14.0 + 60.0 * (rad_ratio - 1.15)
        radiation_bracket = "8pt_15_to_30pct_gain"
    else:
        components["radiation_low_gain_reward"] = 8.0 * max(rad_ratio, 0.0) / 1.15
        radiation_bracket = "5pt_lt_15pct_gain"

    if shadow <= GATE_THRESHOLDS["max_self_shadow_loss"]:
        components["self_shadow_reward"] = 5.0 * (1.0 - shadow / GATE_THRESHOLDS["max_self_shadow_loss"])
    else:
        components["self_shadow_penalty"] = -30.0 * (shadow - GATE_THRESHOLDS["max_self_shadow_loss"]) / GATE_THRESHOLDS["max_self_shadow_loss"]

    if clearance >= GATE_THRESHOLDS["min_clearance_mm_export"]:
        components["clearance_reward"] = 4.0 * min(clearance / 0.50, 1.0)
    elif clearance >= 0.0:
        components["clearance_margin_penalty"] = -8.0 * (GATE_THRESHOLDS["min_clearance_mm_export"] - clearance) / GATE_THRESHOLDS["min_clearance_mm_export"]
    else:
        components["clearance_hard_penalty"] = -50.0 - 50.0 * abs(clearance)

    if outer_diameter <= GATE_THRESHOLDS["max_outer_diameter_mm"]:
        components["outer_diameter_reward"] = 2.0 * (1.0 - min(outer_diameter / GATE_THRESHOLDS["max_outer_diameter_mm"], 1.0))
    else:
        components["outer_diameter_hard_penalty"] = -80.0 - 20.0 * (outer_diameter - GATE_THRESHOLDS["max_outer_diameter_mm"])

    if j_ratio <= GATE_THRESHOLDS["max_j_ratio"]:
        components["current_density_reward"] = 2.0 * (1.0 - min(j_ratio / GATE_THRESHOLDS["max_j_ratio"], 1.0))
    else:
        components["current_density_penalty"] = -8.0 * (j_ratio - GATE_THRESHOLDS["max_j_ratio"])

    components["volume_penalty"] = -200.0 * max(volume_error - GATE_THRESHOLDS["max_volume_relative_error"], 0.0)

    reward = float(sum(components.values()))
    return {
        "reward": reward,
        "components": components,
        "score_brackets": {
            "life": life_bracket,
            "radiation": radiation_bracket,
            "iteration_budget_default": "<=500_candidates_if_default_timesteps_used",
        },
    }


def competition_reward(metrics: Dict[str, float], error: str = "") -> float:
    return float(reward_breakdown(metrics, error)["reward"])


def selection_score(metrics: Dict[str, float], error: str = "") -> float:
    if error or not metrics:
        return -1.0e12

    temp = float(metrics["temperature_max_c_proxy"])
    life = float(metrics["life_ratio_min_proxy"])
    rad_ratio = float(metrics["radiation_0_3um_ratio_vs_baseline_proxy"])
    screen_temp = float(metrics.get("firstorder_screen_temperature_max_c_proxy", temp))
    screen_life = float(metrics.get("firstorder_screen_life_ratio_min_proxy", life))
    screen_rad_ratio = float(metrics.get("firstorder_screen_radiation_0_3um_ratio_vs_baseline_proxy", rad_ratio))
    screen_escape = float(metrics.get("firstorder_screen_escape_factor_area_weighted_proxy", metrics.get("radiosity_enclosure_escape_factor_area_weighted_proxy", 0.0)))
    screen_zero_row = float(metrics.get("firstorder_screen_zero_row_risk_fraction_proxy", 1.0))
    screen_ok = bool(float(metrics.get("firstorder_screen_ok_proxy", 0.0)) > 0.5)
    shadow = float(metrics["self_shadow_loss_proxy"])
    clearance = float(metrics["min_clearance_mm_proxy"])
    outer_diameter = float(metrics.get("max_outer_diameter_mm", float("inf")))
    j_ratio = float(metrics["jmax_ratio_vs_cylinder_proxy"])
    hard = bool(hard_gate_status(metrics)["passed"])
    final_gate = bool(final_export_gate_status(metrics)["passed"])

    score = 0.0
    if screen_ok:
        score += 2.0e6
    else:
        score -= 1.5e6
    if hard:
        score += 1.0e6
    if final_gate:
        score += 2.0e5
    if life >= GATE_THRESHOLDS["min_life_ratio_full_score"]:
        score += 2.0e5 + 1000.0 * min(life, 1.0)
    elif life >= 0.40:
        score += 1.0e5 + 1000.0 * life
    elif life >= GATE_THRESHOLDS["min_life_ratio_hard"]:
        score += 5.0e4 + 1000.0 * life
    else:
        score -= 1.0e5 * (GATE_THRESHOLDS["min_life_ratio_hard"] - life)
    score += 1.0e4 * min(rad_ratio / GATE_THRESHOLDS["min_radiation_ratio_full_score"], 1.0)
    score += 1200.0 * math.log(max(rad_ratio, 1.0))
    score += 5.0e4 * min(screen_rad_ratio / GATE_THRESHOLDS["min_firstorder_screen_radiation_ratio"], 1.0)
    score += 3000.0 * math.log(max(screen_rad_ratio, 1.0))
    score += 2.0e4 * min(screen_escape / GATE_THRESHOLDS["min_firstorder_screen_escape"], 1.0)
    score += 50.0 * min(clearance / 0.50, 1.0)
    score -= 2.0e5 * max(shadow - GATE_THRESHOLDS["max_self_shadow_loss"], 0.0) / max(GATE_THRESHOLDS["max_self_shadow_loss"], 1.0e-12)
    score -= max(temp - GATE_THRESHOLDS["max_temp_c"], 0.0) * 100.0
    score -= max(screen_temp - GATE_THRESHOLDS["max_firstorder_screen_temp_c"], 0.0) * 600.0
    score -= max(GATE_THRESHOLDS["min_firstorder_screen_life_ratio"] - screen_life, 0.0) * 4.0e5
    score -= max(GATE_THRESHOLDS["min_firstorder_screen_radiation_ratio"] - screen_rad_ratio, 0.0) * 8.0e5
    score -= max(GATE_THRESHOLDS["min_firstorder_screen_escape"] - screen_escape, 0.0) * 3.0e5
    score -= max(screen_zero_row - GATE_THRESHOLDS["max_firstorder_screen_zero_row_risk"], 0.0) * 5.0e5
    score -= max(outer_diameter - GATE_THRESHOLDS["max_outer_diameter_mm"], 0.0) * 5.0e4
    score -= max(j_ratio - GATE_THRESHOLDS["max_j_ratio"], 0.0) * 1000.0
    return float(score)


def observation_from(action: np.ndarray, metrics: Dict[str, float] | None, error: str = "") -> np.ndarray:
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    if metrics is None or error:
        metric_obs = np.asarray([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 0.0], dtype=np.float32)
    else:
        metric_obs = np.asarray(
            [
                (float(metrics["temperature_max_c_proxy"]) - 2780.0) / 400.0,
                (float(metrics["life_ratio_min_proxy"]) - 0.50) / 0.50,
                (float(metrics["radiation_0_3um_ratio_vs_baseline_proxy"]) - 1.30) / 5.0,
                float(metrics["self_shadow_loss_proxy"]) / 0.08,
                (float(metrics["min_clearance_mm_proxy"]) - 0.05) / 0.50,
                (float(metrics["jmax_ratio_vs_cylinder_proxy"]) - 2.5) / 5.5,
                float(metrics["hard_constraints_ok_proxy"]),
            ],
            dtype=np.float32,
        )
    return np.clip(np.concatenate([a, metric_obs]), -5.0, 5.0).astype(np.float32)


def candidate_diversity_signature(info: Dict[str, Any]) -> np.ndarray:
    cfg = info.get("config", {}) if isinstance(info.get("config"), dict) else {}
    metrics = info.get("metrics", {}) if isinstance(info.get("metrics"), dict) else {}

    def cval(key: str, default: float) -> float:
        try:
            value = float(cfg.get(key, default))
            return value if math.isfinite(value) else default
        except Exception:
            return default

    def mval(key: str, default: float) -> float:
        try:
            value = float(metrics.get(key, default))
            return value if math.isfinite(value) else default
        except Exception:
            return default

    return np.asarray(
        [
            cval("open_cage_radius_mm", 6.8) / 7.1,
            cval("layer_count", 2.0) / 3.0,
            cval("turns_per_layer", 42.0) / 56.0,
            cval("layer_radial_pitch_mm", 1.25) / 1.6,
            cval("radial_fourier_amp_mm", 0.0) / 0.08,
            cval("second_radial_fourier_amp_mm", 0.00) / 0.03,
            cval("layer_phase_offset_rad", 1.18) / math.pi,
            cval("radius_hot_island_amp", 0.24) / 0.34,
            cval("radius_center_cool_reduction", 0.16) / 0.28,
            cval("radius_fourier_profile_amp", 0.06) / 0.12,
            cval("passive_fin_volume_fraction", 0.12) / 0.24,
            cval("passive_fin_area_multiplier", 1.75) / 2.70,
            cval("fin_radial_height_mm", 0.24) / 0.36,
            mval("temperature_max_c_proxy", 2780.0) / 3000.0,
            min(mval("life_ratio_min_proxy", 0.5), 5.0) / 5.0,
            min(mval("radiation_0_3um_ratio_vs_baseline_proxy", 1.0), 10.0) / 10.0,
            min(mval("firstorder_screen_radiation_0_3um_ratio_vs_baseline_proxy", 1.0), 10.0) / 10.0,
            min(mval("self_shadow_loss_proxy", 0.01), 1.0) / 1.0,
            mval("firstorder_screen_escape_factor_area_weighted_proxy", 0.5),
            min(mval("firstorder_screen_zero_row_risk_fraction_proxy", 0.0), 1.0),
            mval("min_clearance_mm_proxy", 0.3) / 0.8,
            mval("tube_radius_max_mm", 0.25) / 0.50,
            min(mval("passive_fin_area_mm2", 0.0), 2000.0) / 2000.0,
        ],
        dtype=np.float64,
    )


def signature_distance(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    sig_a = np.asarray(a.get("diversity_signature", candidate_diversity_signature(a)), dtype=np.float64)
    sig_b = np.asarray(b.get("diversity_signature", candidate_diversity_signature(b)), dtype=np.float64)
    if sig_a.size == 0 or sig_b.size == 0 or sig_a.size != sig_b.size:
        return float("inf")
    return float(np.sqrt(np.mean((sig_a - sig_b) ** 2)))


def candidate_sort_score(item: Dict[str, Any]) -> float:
    return float(item.get("full_resolution_selection_score", item.get("selection_score", -1.0e30)))


def select_diverse_candidate_entries(candidates: List[Dict[str, Any]], max_count: int, min_signature_distance: float) -> List[Dict[str, Any]]:
    if not candidates or max_count <= 0:
        return []
    ordered = sorted(candidates, key=candidate_sort_score, reverse=True)
    selected: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for cand in ordered:
        is_diverse = True
        for kept in selected:
            if signature_distance(cand, kept) < min_signature_distance:
                is_diverse = False
                break
        if is_diverse:
            selected.append(cand)
        else:
            skipped.append(cand)
        if len(selected) >= max_count:
            break
    if len(selected) < max_count:
        selected_ids = {id(item) for item in selected}
        for cand in skipped + ordered:
            if id(cand) in selected_ids:
                continue
            selected.append(cand)
            selected_ids.add(id(cand))
            if len(selected) >= max_count:
                break
    return selected[:max_count]


def enrich_candidate_info(info: Dict[str, Any]) -> Dict[str, Any]:
    metrics = info.get("metrics", {}) if isinstance(info.get("metrics"), dict) else {}
    error = str(info.get("error", "") or "")
    reward_parts = reward_breakdown(metrics, error)
    enriched = dict(info)
    enriched["reward"] = float(reward_parts["reward"])
    enriched["selection_score"] = selection_score(metrics, error)
    enriched["reward_breakdown"] = reward_parts
    enriched["hard_gate"] = hard_gate_status(metrics, error)
    enriched["final_export_gate"] = final_export_gate_status(metrics, error)
    enriched["diversity_signature"] = candidate_diversity_signature(enriched).tolist()
    return enriched


def compact_metrics_for_report(metrics: Dict[str, float]) -> Dict[str, float]:
    keys = [
        "temperature_max_c_proxy",
        "temperature_max_c_pre_radiosity_proxy",
        "temperature_mean_area_weighted_c_proxy",
        "life_ratio_min_proxy",
        "life_ratio_min_pre_radiosity_proxy",
        "radiation_0_3um_ratio_vs_baseline_proxy",
        "radiation_0_3um_ratio_pre_radiosity_proxy",
        "radiation_0_3um_w_proxy",
        "self_shadow_loss_proxy",
        "self_shadow_loss_pre_radiosity_proxy",
        "radiosity_enclosure_escape_factor_area_weighted_proxy",
        "radiosity_self_view_loss_proxy",
        "radiosity_occlusion_mean_proxy",
        "radiosity_occlusion_max_proxy",
        "radiosity_viewfactor_zero_row_risk_fraction_proxy",
        "radiosity_radiating_side_area_mm2_proxy",
        "radiosity_visible_side_area_mm2_proxy",
        "firstorder_screen_ok_proxy",
        "firstorder_screen_temperature_max_c_proxy",
        "firstorder_screen_life_ratio_min_proxy",
        "firstorder_screen_radiation_0_3um_w_proxy",
        "firstorder_screen_radiation_0_3um_ratio_vs_baseline_proxy",
        "firstorder_screen_escape_factor_area_weighted_proxy",
        "firstorder_screen_zero_row_risk_fraction_proxy",
        "firstorder_screen_visible_tube_area_mm2_proxy",
        "firstorder_screen_visible_area_ratio_vs_initial_proxy",
        "min_clearance_mm_proxy",
        "nonlocal_centerline_clearance_mm_proxy",
        "jmax_ratio_vs_cylinder_proxy",
        "volume_ratio",
        "series_resistance_ohm",
        "path_length_total_mm",
        "tube_radius_mm_solved",
        "tube_radius_min_mm",
        "tube_radius_max_mm",
        "conductive_tube_volume_mm3",
        "passive_fin_volume_mm3",
        "passive_fin_area_mm2",
        "max_outer_diameter_mm",
    ]
    return {key: float(metrics[key]) for key in keys if key in metrics}


def conservative_stress_configs(cfg: FourierOpenCageConfig, max_cases: int) -> List[Tuple[str, FourierOpenCageConfig]]:
    if max_cases <= 0:
        return []
    cases = [
        (
            "visibility_minus_5pct",
            replace(
                cfg,
                outer_visibility=max(0.02, cfg.outer_visibility * 0.95),
                inner_visibility_decay=max(0.02, cfg.inner_visibility_decay * 0.95),
                connector_visibility=max(0.02, cfg.connector_visibility * 0.94),
            ),
        ),
        (
            "emissivity_minus_10pct",
            replace(cfg, eps_short_0_3um=cfg.eps_short_0_3um * 0.90, eps_long_rest=cfg.eps_long_rest * 0.90),
        ),
        (
            "visibility_minus_10pct",
            replace(
                cfg,
                outer_visibility=max(0.02, cfg.outer_visibility * 0.90),
                inner_visibility_decay=max(0.02, cfg.inner_visibility_decay * 0.90),
                connector_visibility=max(0.02, cfg.connector_visibility * 0.88),
            ),
        ),
        (
            "combined_visibility_emissivity_conservative",
            replace(
                cfg,
                outer_visibility=max(0.02, cfg.outer_visibility * 0.90),
                inner_visibility_decay=max(0.02, cfg.inner_visibility_decay * 0.88),
                connector_visibility=max(0.02, cfg.connector_visibility * 0.85),
                eps_short_0_3um=cfg.eps_short_0_3um * 0.90,
                eps_long_rest=cfg.eps_long_rest * 0.90,
            ),
        ),
        (
            "strong_shadow_conservative",
            replace(
                cfg,
                outer_visibility=max(0.02, cfg.outer_visibility * 0.86),
                inner_visibility_decay=max(0.02, cfg.inner_visibility_decay * 0.82),
                connector_visibility=max(0.02, cfg.connector_visibility * 0.80),
                eps_short_0_3um=cfg.eps_short_0_3um * 0.88,
                eps_long_rest=cfg.eps_long_rest * 0.88,
            ),
        ),
    ]
    return cases[:max_cases]


def robust_stress_audit(
    cfg: FourierOpenCageConfig,
    max_cases: int,
    full_audit: bool,
    clearance_skip_neighbors: int,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for name, stress_cfg in conservative_stress_configs(cfg, max_cases):
        try:
            geom = build_open_cage_geometry(stress_cfg, full_audit=full_audit, clearance_skip_neighbors=clearance_skip_neighbors)
            metrics = geom.metrics
            error = ""
        except Exception as exc:  # noqa: BLE001 - stress failures should be reported, not hidden.
            metrics = {}
            error = str(exc)
        rows.append(
            {
                "case": name,
                "error": error,
                "metrics": compact_metrics_for_report(metrics) if metrics else {},
                "hard_gate": hard_gate_status(metrics, error),
                "final_export_gate": final_export_gate_status(metrics, error),
            }
        )

    valid = [row for row in rows if row["metrics"]]
    if valid:
        escape_values = [float(row["metrics"].get("radiosity_enclosure_escape_factor_area_weighted_proxy", 1.0)) for row in valid]
        zero_row_values = [float(row["metrics"].get("radiosity_viewfactor_zero_row_risk_fraction_proxy", 0.0)) for row in valid]
        worst = {
            "max_temperature_max_c_proxy": max(float(row["metrics"]["temperature_max_c_proxy"]) for row in valid),
            "min_life_ratio_min_proxy": min(float(row["metrics"]["life_ratio_min_proxy"]) for row in valid),
            "min_radiation_0_3um_ratio_vs_baseline_proxy": min(float(row["metrics"]["radiation_0_3um_ratio_vs_baseline_proxy"]) for row in valid),
            "max_self_shadow_loss_proxy": max(float(row["metrics"]["self_shadow_loss_proxy"]) for row in valid),
            "min_radiosity_escape_factor_proxy": min(escape_values),
            "max_radiosity_zero_row_risk_fraction_proxy": max(zero_row_values),
            "min_clearance_mm_proxy": min(float(row["metrics"]["min_clearance_mm_proxy"]) for row in valid),
        }
    else:
        worst = {}

    hard_pass = sum(1 for row in rows if row["hard_gate"].get("passed"))
    final_pass = sum(1 for row in rows if row["final_export_gate"].get("passed"))
    count = max(len(rows), 1)
    return {
        "enabled": max_cases > 0,
        "case_count": len(rows),
        "hard_gate_pass_count": hard_pass,
        "final_export_gate_pass_count": final_pass,
        "hard_gate_pass_rate": hard_pass / count,
        "final_export_gate_pass_rate": final_pass / count,
        "worst_observed": worst,
        "cases": rows,
    }


def robust_adjusted_selection_score(metrics: Dict[str, float], error: str, robust: Dict[str, Any]) -> float:
    score = selection_score(metrics, error)
    if error or not metrics:
        return score
    score += 45000.0 * float(robust.get("hard_gate_pass_rate", 0.0))
    score += 65000.0 * float(robust.get("final_export_gate_pass_rate", 0.0))
    worst = robust.get("worst_observed", {}) if isinstance(robust.get("worst_observed"), dict) else {}
    if worst:
        score -= 1500.0 * max(float(worst.get("max_temperature_max_c_proxy", 0.0)) - GATE_THRESHOLDS["practical_temp_c"], 0.0)
        score -= 2.5e5 * max(GATE_THRESHOLDS["min_life_ratio_full_score"] - float(worst.get("min_life_ratio_min_proxy", 0.0)), 0.0)
        score -= 8.0e4 * max(GATE_THRESHOLDS["min_radiation_ratio_full_score"] - float(worst.get("min_radiation_0_3um_ratio_vs_baseline_proxy", 0.0)), 0.0)
        score -= 2.0e5 * max(float(worst.get("max_self_shadow_loss_proxy", 0.0)) - GATE_THRESHOLDS["max_self_shadow_loss"], 0.0) / max(GATE_THRESHOLDS["max_self_shadow_loss"], 1.0e-12)
        score -= 1.5e4 * max(0.75 - float(worst.get("min_radiosity_escape_factor_proxy", 1.0)), 0.0)
        score -= 2.0e4 * max(float(worst.get("max_radiosity_zero_row_risk_fraction_proxy", 0.0)) - 0.02, 0.0)
        score -= 5.0e4 * max(GATE_THRESHOLDS["min_clearance_mm_export"] - float(worst.get("min_clearance_mm_proxy", 0.0)), 0.0)
    return float(score)


def evaluate_full_resolution_candidate(
    info: Dict[str, Any],
    export_base_cfg: FourierOpenCageConfig,
    robust_cases: int,
    full_audit: bool,
    clearance_skip_neighbors: int,
) -> Dict[str, Any]:
    cfg = config_from_compact(info["config"], export_base_cfg)
    geom = build_open_cage_geometry(cfg, full_audit=full_audit, clearance_skip_neighbors=clearance_skip_neighbors)
    enriched = enrich_candidate_info(
        {
            "open_cage_rl": True,
            "source_kind": info.get("source_kind", "unknown"),
            "iteration": info.get("iteration", ""),
            "episode_step": info.get("episode_step", ""),
            "action": info.get("action", []),
            "config": compact_config(cfg),
            "metrics": geom.metrics,
            "error": "",
            "full_resolution_recheck": True,
        }
    )
    robust = robust_stress_audit(cfg, robust_cases, full_audit=full_audit, clearance_skip_neighbors=clearance_skip_neighbors)
    enriched["robust_stress_audit"] = robust
    enriched["full_resolution_selection_score"] = robust_adjusted_selection_score(geom.metrics, "", robust)
    enriched["full_resolution_eval"] = {
        "samples_per_turn": cfg.samples_per_turn,
        "tube_theta": cfg.tube_theta,
        "full_geometry_audit": bool(full_audit),
        "radiosity_style_audit": True,
        "radiosity_boundary_reference": "FirstOrder/RDSF sidewall-only surfaces with explicit blackbody enclosure; no pad/cap radiation area added in the RL audit.",
        "clearance_skip_neighbors": int(clearance_skip_neighbors),
        "robust_stress_cases": int(robust_cases),
    }
    return enriched


def brief_rerank_entry(info: Dict[str, Any], rank: int) -> Dict[str, Any]:
    return {
        "rank": int(rank),
        "source_kind": info.get("source_kind"),
        "iteration": info.get("iteration"),
        "selection_score": info.get("selection_score"),
        "full_resolution_selection_score": info.get("full_resolution_selection_score"),
        "config": info.get("config", {}),
        "hard_gate_passed": bool(info.get("hard_gate", {}).get("passed")),
        "final_export_gate_passed": bool(info.get("final_export_gate", {}).get("passed")),
        "robust_hard_gate_pass_rate": info.get("robust_stress_audit", {}).get("hard_gate_pass_rate"),
        "robust_final_export_gate_pass_rate": info.get("robust_stress_audit", {}).get("final_export_gate_pass_rate"),
        "metrics": compact_metrics_for_report(info.get("metrics", {})) if isinstance(info.get("metrics"), dict) else {},
    }


# ---------------------------------------------------------------------------
# Gymnasium environment and callback
# ---------------------------------------------------------------------------


class FourierOpenCageEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, base_cfg: FourierOpenCageConfig | None = None, max_episode_steps: int = 32):
        super().__init__()
        self.base_cfg = base_cfg if base_cfg is not None else FourierOpenCageConfig(tube_theta=8, samples_per_turn=14)
        self.max_episode_steps = int(max_episode_steps)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(len(ACTION_NAMES),), dtype=np.float32)
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(len(ACTION_NAMES) + 7,), dtype=np.float32)
        self.episode_step = 0
        self.total_iterations = 0
        self.last_action = np.zeros(len(ACTION_NAMES), dtype=np.float32)
        self.last_obs = observation_from(self.last_action, None, error="reset")

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.episode_step = 0
        self.last_action = np.zeros(len(ACTION_NAMES), dtype=np.float32)
        cfg = action_to_config(self.last_action, self.base_cfg)
        try:
            metrics = fast_metrics(cfg)
            error = ""
        except Exception as exc:  # noqa: BLE001 - invalid candidates should be learnable failures.
            metrics = None
            error = str(exc)
        self.last_obs = observation_from(self.last_action, metrics, error)
        return self.last_obs, {"reset_reference_error": error}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.episode_step += 1
        self.total_iterations += 1
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        cfg = action_to_config(action, self.base_cfg)
        try:
            metrics = fast_metrics(cfg)
            error = ""
        except Exception as exc:  # noqa: BLE001 - invalid geometry candidates remain part of the search log.
            metrics = {}
            error = str(exc)
        info = enrich_candidate_info(
            {
                "open_cage_rl": True,
                "source_kind": "ppo_step",
                "iteration": self.total_iterations,
                "episode_step": self.episode_step,
                "action": action.astype(float).tolist(),
                "config": compact_config(cfg),
                "metrics": metrics,
                "error": error,
            }
        )
        obs = observation_from(action, metrics if metrics else None, error)
        self.last_action = action
        self.last_obs = obs
        terminated = False
        truncated = self.episode_step >= self.max_episode_steps
        return obs, float(info["reward"]), terminated, truncated, info


class OpenCageTrainingCallback(BaseCallback):
    def __init__(self, csv_path: Path, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.csv_path = csv_path
        self.rows: List[Dict[str, Any]] = []
        self.candidate_infos: List[Dict[str, Any]] = []
        self.best_info: Dict[str, Any] | None = None
        self.best_score = -1.0e30

    def _on_step(self) -> bool:
        infos: Iterable[Dict[str, Any]] = self.locals.get("infos", [])
        for info in infos:
            if not info.get("open_cage_rl"):
                continue
            enriched = enrich_candidate_info(info)
            self.rows.append(flatten_info(enriched))
            self.candidate_infos.append(enriched)
            score = float(enriched.get("selection_score", -1.0e30))
            if score > self.best_score:
                self.best_score = score
                self.best_info = enriched
        return True

    def write_csv(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.rows:
            self.csv_path.write_text("", encoding="utf-8")
            return
        keys: List[str] = []
        for row in self.rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.rows)


def flatten_info(info: Dict[str, Any]) -> Dict[str, Any]:
    cfg = info.get("config", {}) if isinstance(info.get("config"), dict) else {}
    metrics = info.get("metrics", {}) if isinstance(info.get("metrics"), dict) else {}
    action = list(info.get("action", []))
    reward_parts = info.get("reward_breakdown", {}) if isinstance(info.get("reward_breakdown"), dict) else {}
    components = reward_parts.get("components", {}) if isinstance(reward_parts.get("components"), dict) else {}
    brackets = reward_parts.get("score_brackets", {}) if isinstance(reward_parts.get("score_brackets"), dict) else {}
    hard_gate = info.get("hard_gate", {}) if isinstance(info.get("hard_gate"), dict) else {}
    final_gate = info.get("final_export_gate", {}) if isinstance(info.get("final_export_gate"), dict) else {}

    row: Dict[str, Any] = {
        "source_kind": info.get("source_kind", ""),
        "seed_label": info.get("seed_label", ""),
        "iteration": info.get("iteration", ""),
        "episode_step": info.get("episode_step", ""),
        "reward": info.get("reward", ""),
        "selection_score": info.get("selection_score", ""),
        "hard_gate_passed": hard_gate.get("passed", ""),
        "final_export_gate_passed": final_gate.get("passed", ""),
        "life_score_bracket": brackets.get("life", ""),
        "radiation_score_bracket": brackets.get("radiation", ""),
        "error": info.get("error", ""),
    }
    for i, name in enumerate(ACTION_NAMES):
        row[f"action_{i}_{name}"] = action[i] if i < len(action) else ""
    for key in CONFIG_KEYS:
        row[key] = cfg.get(key, "")
    for key in METRIC_KEYS:
        row[key] = metrics.get(key, "")
    for key, value in components.items():
        row[f"reward_component_{key}"] = value
    return json_safe(row)


# ---------------------------------------------------------------------------
# Candidate-pool export and FirstOrder batch template
# ---------------------------------------------------------------------------
def evaluate_reference_default(base_cfg: FourierOpenCageConfig) -> Dict[str, Any]:
    action = np.zeros(len(ACTION_NAMES), dtype=float)
    metrics = fast_metrics(base_cfg)
    return enrich_candidate_info(
        {
            "open_cage_rl": True,
            "source_kind": "reference_default",
            "iteration": 0,
            "episode_step": 0,
            "action": action.tolist(),
            "config": compact_config(base_cfg),
            "metrics": metrics,
            "error": "",
        }
    )


def trusted_seed_candidate_configs(base_cfg: FourierOpenCageConfig) -> List[Tuple[str, FourierOpenCageConfig]]:
    common = {
        "vertical_serpentine_layout": True,
        "outer_helix_layout": False,
        "hybrid_topology_layout": True,
        "variable_radius_profile": True,
        "outer_visibility": 0.99,
        "inner_visibility_decay": 1.00,
        "connector_visibility": 0.96,
        "passive_fin_visibility": 0.92,
        "fin_mesh_stride": max(8, int(base_cfg.fin_mesh_stride)),
    }
    variants = [
        ("screen_low_shadow_min_layers_no_fin", dict(layer_count=5, turns_per_layer=30, layer_radial_pitch_mm=0.64, radial_fourier_amp_mm=0.0, second_radial_fourier_amp_mm=0.0, layer_phase_offset_rad=0.04, radius_hot_island_amp=0.02, radius_center_cool_reduction=0.04, radius_fourier_profile_amp=0.0, passive_fin_volume_fraction=0.0, passive_fin_area_multiplier=1.0, passive_fin_hot_zone_bias=0.0, fin_radial_height_mm=0.0)),
        ("screen_low_shadow_balanced_no_fin", dict(layer_count=5, turns_per_layer=34, layer_radial_pitch_mm=0.60, radial_fourier_amp_mm=0.0, second_radial_fourier_amp_mm=0.0, layer_phase_offset_rad=0.06, radius_hot_island_amp=0.04, radius_center_cool_reduction=0.08, radius_fourier_profile_amp=0.02, passive_fin_volume_fraction=0.0, passive_fin_area_multiplier=1.0, passive_fin_hot_zone_bias=0.0, fin_radial_height_mm=0.0)),
        ("screen_resistance_balanced_no_fin", dict(layer_count=5, turns_per_layer=38, layer_radial_pitch_mm=0.56, radial_fourier_amp_mm=0.005, second_radial_fourier_amp_mm=0.0, layer_phase_offset_rad=0.08, radius_hot_island_amp=0.06, radius_center_cool_reduction=0.12, radius_fourier_profile_amp=0.03, passive_fin_volume_fraction=0.0, passive_fin_area_multiplier=1.0, passive_fin_hot_zone_bias=0.0, fin_radial_height_mm=0.0)),
        ("screen_cool_profile_no_fin", dict(layer_count=6, turns_per_layer=30, layer_radial_pitch_mm=0.64, radial_fourier_amp_mm=0.0, second_radial_fourier_amp_mm=0.0, layer_phase_offset_rad=0.05, radius_hot_island_amp=0.03, radius_center_cool_reduction=0.18, radius_fourier_profile_amp=0.04, passive_fin_volume_fraction=0.0, passive_fin_area_multiplier=1.0, passive_fin_hot_zone_bias=0.0, fin_radial_height_mm=0.0)),
        ("screen_export_fin_geometry_small", dict(layer_count=5, turns_per_layer=34, layer_radial_pitch_mm=0.64, radial_fourier_amp_mm=0.0, second_radial_fourier_amp_mm=0.0, layer_phase_offset_rad=0.06, radius_hot_island_amp=0.04, radius_center_cool_reduction=0.10, radius_fourier_profile_amp=0.02, passive_fin_volume_fraction=0.04, passive_fin_area_multiplier=1.20, passive_fin_hot_zone_bias=0.20, fin_radial_height_mm=0.08)),
        ("screen_export_fin_geometry_moderate", dict(layer_count=5, turns_per_layer=38, layer_radial_pitch_mm=0.64, radial_fourier_amp_mm=0.0, second_radial_fourier_amp_mm=0.0, layer_phase_offset_rad=0.08, radius_hot_island_amp=0.06, radius_center_cool_reduction=0.14, radius_fourier_profile_amp=0.04, passive_fin_volume_fraction=0.08, passive_fin_area_multiplier=1.35, passive_fin_hot_zone_bias=0.35, fin_radial_height_mm=0.10)),
        ("outer_helix_final_23_high_power", dict(open_cage_radius_mm=7.280, active_z_min_mm=0.06, active_z_max_mm=14.94, outer_helix_layout=True, vertical_serpentine_layout=False, hybrid_topology_layout=False, variable_radius_profile=False, layer_count=1, turns_per_layer=23, layer_radial_pitch_mm=1.20, radial_fourier_amp_mm=0.0, second_radial_fourier_amp_mm=-0.02, layer_phase_offset_rad=0.04, radius_hot_island_amp=0.0, radius_center_cool_reduction=0.0, radius_fourier_profile_amp=0.0, passive_fin_volume_fraction=0.0, passive_fin_area_multiplier=1.0, passive_fin_hot_zone_bias=0.0, fin_radial_height_mm=0.0, outer_visibility=1.0)),
        ("outer_helix_final_23_margin", dict(open_cage_radius_mm=7.260, active_z_min_mm=0.04, active_z_max_mm=14.96, outer_helix_layout=True, vertical_serpentine_layout=False, hybrid_topology_layout=False, variable_radius_profile=False, layer_count=1, turns_per_layer=23, layer_radial_pitch_mm=1.20, radial_fourier_amp_mm=0.0, second_radial_fourier_amp_mm=-0.02, layer_phase_offset_rad=0.04, radius_hot_island_amp=0.0, radius_center_cool_reduction=0.0, radius_fourier_profile_amp=0.0, passive_fin_volume_fraction=0.0, passive_fin_area_multiplier=1.0, passive_fin_hot_zone_bias=0.0, fin_radial_height_mm=0.0, outer_visibility=1.0)),
        ("outer_helix_final_22_clearance", dict(open_cage_radius_mm=7.295, active_z_min_mm=0.12, active_z_max_mm=14.88, outer_helix_layout=True, vertical_serpentine_layout=False, hybrid_topology_layout=False, variable_radius_profile=False, layer_count=1, turns_per_layer=22, layer_radial_pitch_mm=1.20, radial_fourier_amp_mm=0.0, second_radial_fourier_amp_mm=0.0, layer_phase_offset_rad=0.04, radius_hot_island_amp=0.0, radius_center_cool_reduction=0.0, radius_fourier_profile_amp=0.0, passive_fin_volume_fraction=0.0, passive_fin_area_multiplier=1.0, passive_fin_hot_zone_bias=0.0, fin_radial_height_mm=0.0, outer_visibility=1.0)),
    ]
    seeds: List[Tuple[str, FourierOpenCageConfig]] = []
    for label, params in variants:
        merged = dict(common)
        merged.update(params)
        seeds.append((label, replace(base_cfg, **merged)))
    return seeds


def evaluate_trusted_seed_candidates(base_cfg: FourierOpenCageConfig) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for idx, (label, cfg) in enumerate(trusted_seed_candidate_configs(base_cfg)):
        try:
            metrics = fast_metrics(cfg)
            error = ""
        except Exception as exc:  # noqa: BLE001 - seed failures stay visible; they are not silently trusted.
            metrics = {}
            error = str(exc)
        candidates.append(
            enrich_candidate_info(
                {
                    "open_cage_rl": True,
                    "source_kind": "trusted_seed_main",
                    "seed_label": label,
                    "iteration": -1000 - idx,
                    "episode_step": 0,
                    "action": config_to_action(cfg).tolist(),
                    "config": compact_config(cfg),
                    "metrics": metrics,
                    "error": error,
                }
            )
        )
    return candidates




def public_candidate_entry(info: Dict[str, Any], rank: int, candidate_dir: Path) -> Dict[str, Any]:
    return {
        "rank": int(rank),
        "source_kind": info.get("source_kind"),
        "seed_label": info.get("seed_label"),
        "iteration": info.get("iteration"),
        "episode_step": info.get("episode_step"),
        "reward": info.get("reward"),
        "selection_score": info.get("selection_score"),
        "full_resolution_selection_score": info.get("full_resolution_selection_score"),
        "config": info.get("config", {}),
        "hard_gate": info.get("hard_gate", {}),
        "final_export_gate": info.get("final_export_gate", {}),
        "reward_breakdown": info.get("reward_breakdown", {}),
        "full_resolution_eval": info.get("full_resolution_eval", {}),
        "robust_stress_audit": info.get("robust_stress_audit", {}),
        "diversity_signature": info.get("diversity_signature", []),
        "proxy_metrics": info.get("metrics", {}),
        "files": {
            "directory": str(candidate_dir.as_posix()),
            "stl": str((candidate_dir / "fourier_open_cage_candidate_concept.stl").as_posix()),
            "final_design_stl": str((candidate_dir / "final_design.stl").as_posix()),
            "centerline_csv": str((candidate_dir / "fourier_open_cage_candidate_centerline.csv").as_posix()),
            "segments_csv": str((candidate_dir / "fourier_open_cage_candidate_segments.csv").as_posix()),
            "preview_svg": str((candidate_dir / "fourier_open_cage_candidate_preview.svg").as_posix()),
            "metrics_json": str((candidate_dir / "fourier_open_cage_candidate_metrics.json").as_posix()),
            "proxy_metrics_json": str((candidate_dir / "proxy_metrics.json").as_posix()),
            "firstorder_script": str((candidate_dir / "FirstOrderLifeProxy.py").as_posix()),
        },
    }


def firstorder_script_source() -> Path | None:
    for candidate in [ROOT / "FirstOrderLifeProxy.py", ROOT.parent / "FirstOrderLifeProxy.py"]:
        if candidate.exists():
            return candidate
    return None


def save_candidate_pool(
    out: Path,
    raw_candidates: Sequence[Dict[str, Any]],
    export_base_cfg: FourierOpenCageConfig,
    export_size: int,
    min_signature_distance: float,
    copy_firstorder_script: bool,
    full_audit: bool,
    clearance_skip_neighbors: int,
) -> Dict[str, Any]:
    pool_dir = out / "candidate_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)

    normalized: List[Dict[str, Any]] = []
    for idx, cand in enumerate(raw_candidates):
        metrics = cand.get("metrics", {}) if isinstance(cand.get("metrics"), dict) else {}
        error = str(cand.get("error", "") or "")
        if error or not metrics:
            continue
        entry = enrich_candidate_info(dict(cand))
        entry["candidate_id"] = idx
        normalized.append(entry)

    screen_pass_normalized = [item for item in normalized if float(item.get("metrics", {}).get("firstorder_screen_ok_proxy", 0.0)) > 0.5]
    preferred_pool = screen_pass_normalized if screen_pass_normalized else normalized
    selected = select_diverse_candidate_entries(preferred_pool, export_size, min_signature_distance)
    exported: List[Dict[str, Any]] = []
    firstorder_src = firstorder_script_source()
    for rank, cand in enumerate(selected):
        candidate_dir = pool_dir / f"candidate_{rank:03d}"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        cfg = config_from_compact(cand["config"], export_base_cfg)
        geom = build_open_cage_geometry(cfg, full_audit=full_audit, clearance_skip_neighbors=clearance_skip_neighbors)
        export_open_cage_geometry(geom, candidate_dir, prefix="fourier_open_cage_candidate", final_design_alias=True)
        cand_full = dict(cand)
        cand_full["metrics"] = geom.metrics
        cand_full = enrich_candidate_info(cand_full)
        if "robust_stress_audit" in cand:
            cand_full["robust_stress_audit"] = cand["robust_stress_audit"]
        if "full_resolution_eval" in cand:
            cand_full["full_resolution_eval"] = cand["full_resolution_eval"]
        if "full_resolution_selection_score" in cand:
            cand_full["full_resolution_selection_score"] = cand["full_resolution_selection_score"]
        public = public_candidate_entry(cand_full, rank, candidate_dir)
        (candidate_dir / "proxy_metrics.json").write_text(json.dumps(json_safe(public), ensure_ascii=False, indent=2), encoding="utf-8")
        if copy_firstorder_script and firstorder_src is not None:
            shutil.copy2(firstorder_src, candidate_dir / firstorder_src.name)
        exported.append(public)

    template = {
        "note": "After running FirstOrder/RDSF/ANSYS on each candidate directory, copy this file to firstorder_batch_results.json and fill firstorder_metrics for reranking/calibration.",
        "truth_boundary": "RL/proxy metrics are for candidate generation and ranking only; final scoring needs high-fidelity validation.",
        "rerank_priority": [
            "hard constraints: fixed 100V, Tmax<3000C, equal volume, electrode contact, no clearance failure",
            "life_ratio>=0.50 for the full lifetime bracket",
            "0-3um radiation/efficiency improvement >=30%",
            "low self-shadowing and acceptable current-density proxy",
        ],
        "firstorder_script_source": str(firstorder_src.as_posix()) if firstorder_src else None,
        "candidate_results": [
            {
                "rank": item["rank"],
                "candidate_dir": item["files"]["directory"],
                "proxy_metrics_json": item["files"]["proxy_metrics_json"],
                "firstorder_metrics": {
                    "temperature_max_c": None,
                    "radiation_0_3um_w": None,
                    "life_ratio": None,
                    "self_shadow_or_viewfactor_notes": None,
                    "notes": None,
                },
            }
            for item in exported
        ],
    }
    template_path = pool_dir / "firstorder_batch_results_template.json"
    template_path.write_text(json.dumps(json_safe(template), ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "source": "PPO candidate pool plus main-code trusted seeds with diverse top-k export after full-resolution reranking",
        "counts": {
            "raw_candidate_count": len(raw_candidates),
            "valid_candidate_count": len(normalized),
            "trusted_seed_candidate_count": sum(1 for item in normalized if item.get("source_kind") == "trusted_seed_main"),
            "firstorder_screen_pass_count": len(screen_pass_normalized),
            "screen_preferred_export_pool_used": bool(screen_pass_normalized),
            "exported_candidate_count": len(exported),
            "final_export_gate_pass_count": sum(1 for item in normalized if item.get("final_export_gate", {}).get("passed")),
            "hard_gate_pass_count": sum(1 for item in normalized if item.get("hard_gate", {}).get("passed")),
            "robust_final_export_all_cases_pass_count": sum(
                1
                for item in normalized
                if float(item.get("robust_stress_audit", {}).get("final_export_gate_pass_rate", 0.0)) >= 1.0
            ),
        },
        "full_geometry_export_audit": {
            "enabled": bool(full_audit),
            "clearance_skip_neighbors": int(clearance_skip_neighbors),
            "radiosity_style_audit_enabled": bool(full_audit),
            "radiosity_boundary_reference": "FirstOrder/RDSF sidewall-only radiating surfaces, no cap/pad radiation area, explicit blackbody enclosure approximated by escape factor diagnostics.",
        },
        "selection": {
            "export_size": export_size,
            "min_signature_distance": min_signature_distance,
            "diversity_signature_fields": [
                "radius",
                "layers",
                "turns",
                "pitch",
                "fourier_amp_1",
                "fourier_amp_2",
                "phase",
                "temperature",
                "life",
                "radiation",
                "firstorder_screen_radiation",
                "shadow",
                "firstorder_screen_escape",
                "firstorder_screen_zero_row_risk",
                "clearance",
            ],
        },
        "exported_candidates": exported,
        "files": {
            "candidate_pool_dir": str(pool_dir.as_posix()),
            "firstorder_batch_template": str(template_path.as_posix()),
            "manifest_json": str((pool_dir / "candidate_pool_manifest.json").as_posix()),
        },
    }
    (pool_dir / "candidate_pool_manifest.json").write_text(json.dumps(json_safe(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def run_firstorder_best_if_requested(best_dir: Path, enabled: bool, timeout_sec: int) -> Dict[str, Any]:
    if not enabled:
        return {"enabled": False, "status": "skipped"}
    script = best_dir / "FirstOrderLifeProxy.py"
    if not script.exists():
        return {"enabled": True, "status": "missing_script", "script": str(script.as_posix())}
    cmd = [sys.executable, str(script.name)]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(best_dir),
            check=False,
            capture_output=True,
            text=True,
            timeout=int(timeout_sec) if timeout_sec > 0 else None,
        )
        return {
            "enabled": True,
            "status": "completed",
            "returncode": int(completed.returncode),
            "elapsed_sec": time.perf_counter() - started,
            "cwd": str(best_dir.as_posix()),
            "command": cmd,
            "stdout_tail": completed.stdout[-4000:],
            "stderr_tail": completed.stderr[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "enabled": True,
            "status": "timeout",
            "timeout_sec": int(timeout_sec),
            "elapsed_sec": time.perf_counter() - started,
            "cwd": str(best_dir.as_posix()),
            "command": cmd,
            "stdout_tail": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
            "stderr_tail": (exc.stderr or "")[-4000:] if isinstance(exc.stderr, str) else "",
        }


# ---------------------------------------------------------------------------
# Training driver
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> Dict[str, Any]:
    total_started = time.perf_counter()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    base_cfg = FourierOpenCageConfig(
        tube_theta=args.train_tube_theta,
        samples_per_turn=args.train_samples_per_turn,
        outer_visibility=0.99,
        inner_visibility_decay=1.00,
        connector_visibility=0.96,
    )
    env = FourierOpenCageEnv(base_cfg=base_cfg, max_episode_steps=args.episode_steps)
    callback = OpenCageTrainingCallback(out / "rl_fourier_open_cage_training_log.csv")
    model = PPO(
        "MlpPolicy",
        env,
        seed=args.seed,
        verbose=args.verbose,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        gamma=args.gamma,
        learning_rate=args.learning_rate,
        ent_coef=args.ent_coef,
        policy_kwargs={"net_arch": args.policy_net_arch},
    )
    train_started = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, callback=callback, progress_bar=False)
    train_elapsed = time.perf_counter() - train_started
    callback.write_csv()
    model.save(out / "ppo_fourier_open_cage_model")

    reference = evaluate_reference_default(base_cfg)
    trusted_seed_candidates = evaluate_trusted_seed_candidates(base_cfg)
    all_candidates = list(callback.candidate_infos) + trusted_seed_candidates + [reference]
    pre_rerank_best_info = max(all_candidates, key=lambda item: float(item.get("selection_score", -1.0e30)))

    export_base_cfg = replace(base_cfg, tube_theta=args.export_tube_theta, samples_per_turn=args.export_samples_per_turn)
    rerank_pool = select_diverse_candidate_entries(
        [enrich_candidate_info(dict(item)) for item in all_candidates if not item.get("error") and item.get("metrics")],
        max(args.full_rerank_top_n, args.candidate_pool_export_size, 1),
        args.candidate_pool_min_signature_distance,
    )
    rerank_started = time.perf_counter()
    full_reranked_candidates: List[Dict[str, Any]] = []
    for cand in rerank_pool:
        try:
            full_reranked_candidates.append(
                evaluate_full_resolution_candidate(
                    cand,
                    export_base_cfg=export_base_cfg,
                    robust_cases=args.robust_stress_cases,
                    full_audit=not args.no_full_geometry_audit,
                    clearance_skip_neighbors=args.clearance_skip_neighbors,
                )
            )
        except Exception as exc:  # noqa: BLE001 - failed rerank candidate remains visible in summary.
            failed = dict(cand)
            failed["error"] = f"full_resolution_rerank_failed: {exc}"
            failed["full_resolution_selection_score"] = -1.0e30
            full_reranked_candidates.append(enrich_candidate_info(failed))
    rerank_elapsed = time.perf_counter() - rerank_started

    reranked_or_proxy = full_reranked_candidates or [pre_rerank_best_info]
    final_pass_candidates = [item for item in reranked_or_proxy if bool(item.get("final_export_gate", {}).get("passed"))]
    hard_pass_candidates = [item for item in reranked_or_proxy if bool(item.get("hard_gate", {}).get("passed"))]
    if final_pass_candidates:
        best_selection_status = "final_export_gate_pass"
        best_selection_pool = final_pass_candidates
    elif hard_pass_candidates:
        best_selection_status = "hard_gate_pass_only"
        best_selection_pool = hard_pass_candidates
    else:
        best_selection_status = "no_hard_gate_pass_least_bad_proxy"
        best_selection_pool = reranked_or_proxy
    best_full_info = max(best_selection_pool, key=candidate_sort_score)
    full_cfg = config_from_compact(best_full_info["config"], export_base_cfg)
    best_source = str(best_full_info.get("source_kind", "unknown"))
    best_geom = build_open_cage_geometry(
        full_cfg,
        full_audit=not args.no_full_geometry_audit,
        clearance_skip_neighbors=args.clearance_skip_neighbors,
    )
    best_full_info = enrich_candidate_info({**best_full_info, "config": compact_config(full_cfg), "metrics": best_geom.metrics, "error": ""})
    if "robust_stress_audit" not in best_full_info:
        robust = robust_stress_audit(
            full_cfg,
            args.robust_stress_cases,
            full_audit=not args.no_full_geometry_audit,
            clearance_skip_neighbors=args.clearance_skip_neighbors,
        )
        best_full_info["robust_stress_audit"] = robust
        best_full_info["full_resolution_selection_score"] = robust_adjusted_selection_score(best_geom.metrics, "", robust)
    best_full_info["full_resolution_eval"] = {
        "samples_per_turn": full_cfg.samples_per_turn,
        "tube_theta": full_cfg.tube_theta,
        "full_geometry_audit": not args.no_full_geometry_audit,
        "radiosity_style_audit": not args.no_full_geometry_audit,
        "radiosity_boundary_reference": "FirstOrder/RDSF sidewall-only surfaces with explicit blackbody enclosure; no pad/cap radiation area added in the RL audit.",
        "clearance_skip_neighbors": int(args.clearance_skip_neighbors),
        "robust_stress_cases": int(args.robust_stress_cases),
    }
    best_dir = out / "best_rl"
    export_open_cage_geometry(best_geom, best_dir, prefix="fourier_open_cage_rl_best", final_design_alias=True)
    firstorder_src = firstorder_script_source()
    if not args.no_copy_firstorder_script and firstorder_src is not None:
        shutil.copy2(firstorder_src, best_dir / firstorder_src.name)
    firstorder_result = run_firstorder_best_if_requested(best_dir, args.run_firstorder_best, args.firstorder_timeout_sec)

    candidate_manifest = save_candidate_pool(
        out=out,
        raw_candidates=(full_reranked_candidates + trusted_seed_candidates) if full_reranked_candidates else all_candidates,
        export_base_cfg=export_base_cfg,
        export_size=args.candidate_pool_export_size,
        min_signature_distance=args.candidate_pool_min_signature_distance,
        copy_firstorder_script=not args.no_copy_firstorder_script,
        full_audit=not args.no_full_geometry_audit,
        clearance_skip_neighbors=args.clearance_skip_neighbors,
    )

    total_elapsed = time.perf_counter() - total_started
    summary: Dict[str, Any] = {
        "truth_in_labeling": {
            "previous_current_default_source": "deterministic parameter scan plus manual objective re-ordering, not PPO/RL training",
            "this_file_source": "PPO local refinement over Fourier open-cage parameters, followed by full-resolution geometry reranking, radiosity-style sidewall visibility audit, and conservative stress audits",
            "rl_scope": "parametric RL within the Fourier open-cage family; not free-form voxel topology RL",
            "high_fidelity_boundary": "The default run is more complete than a fast sketch, but temperature/radiation/life are still proxy metrics until FirstOrder/RDSF/ANSYS validation is run and calibrated.",
        },
        "self_contained_status": {
            "open_cage_geometry_included_here": True,
            "proxy_physics_included_here": True,
            "stl_csv_json_svg_export_included_here": True,
            "no_dependency_on_old_3d_helper_scripts": True,
        },
        "v1_8_features_absorbed": [
            "named hard_constraint_metrics-style gate",
            "final_export_gate_status-style competition export gate",
            "reward component breakdown rather than one opaque scalar",
            "candidate_pool with diversity signature and greedy top-k export",
            "FirstOrder batch-results template for later reranking/calibration",
            "best selection from full candidate pool plus reference default, not only PPO terminal state",
            "full-resolution reranking before final export",
            "blocked nonlocal centerline clearance audit",
            "FirstOrder/RDSF-inspired sidewall-only radiosity-style escape audit",
            "main-code trusted seed candidates; no temporary screener dependency for formal export selection",
            "conservative visibility/emissivity stress cases for robustness",
            "optional FirstOrder subprocess handoff for the best candidate",
        ],
        "runtime_profile": {
            "total_elapsed_sec": total_elapsed,
            "ppo_train_elapsed_sec": train_elapsed,
            "full_resolution_rerank_elapsed_sec": rerank_elapsed,
            "note": "This script still trains with proxy physics; the added time is from more PPO steps, full-geometry reranking, nonlocal clearance, radiosity-style sidewall visibility audits, and stress audits, not from in-loop ANSYS.",
        },
        "iteration_budget": {
            "requested_timesteps": int(args.timesteps),
            "logged_candidate_iterations": len(callback.rows),
            "competition_iteration_bracket_note": "Default is now more complete and may exceed the <=500 bracket; use --timesteps 480 if the run log itself must stay in that bracket.",
        },
        "action_parameters": ACTION_NAMES,
        "parameter_ranges": PARAM_RANGES,
        "gate_thresholds": GATE_THRESHOLDS,
        "reward_priority": [
            "hard reject/penalize Tmax >= 3000C",
            "life_ratio_min >= 0.50 for full lifetime bracket",
            "radiation_0_3um_ratio_vs_baseline >= 1.30 for full efficiency bracket",
            "low self-shadowing and positive clearance",
            "bounded current-density proxy",
            "final outer diameter is capped by the user rule at <=15 mm while preserving 5 mm electrode contacts and equal material volume",
        ],
        "reference_default_train_resolution": reference,
        "best_source": best_source,
        "best_selection_status": best_selection_status,
        "valid_hard_gate_candidate_found": bool(hard_pass_candidates),
        "valid_final_export_candidate_found": bool(final_pass_candidates),
        "trusted_seed_candidates": [
            {
                "seed_label": item.get("seed_label"),
                "selection_score": item.get("selection_score"),
                "hard_gate_passed": bool(item.get("hard_gate", {}).get("passed")),
                "final_export_gate_passed": bool(item.get("final_export_gate", {}).get("passed")),
                "metrics": compact_metrics_for_report(item.get("metrics", {})) if isinstance(item.get("metrics"), dict) else {},
                "error": item.get("error", ""),
            }
            for item in trusted_seed_candidates
        ],
        "best_training_resolution_before_rerank": {
            "config": pre_rerank_best_info.get("config", {}),
            "metrics": pre_rerank_best_info.get("metrics", {}),
            "reward": pre_rerank_best_info.get("reward"),
            "selection_score": pre_rerank_best_info.get("selection_score"),
            "reward_breakdown": pre_rerank_best_info.get("reward_breakdown", {}),
            "hard_gate": pre_rerank_best_info.get("hard_gate", {}),
            "final_export_gate": pre_rerank_best_info.get("final_export_gate", {}),
        },
        "full_resolution_rerank": {
            "requested_top_n": int(args.full_rerank_top_n),
            "evaluated_count": len(full_reranked_candidates),
            "ranking": [brief_rerank_entry(item, rank) for rank, item in enumerate(sorted(full_reranked_candidates, key=candidate_sort_score, reverse=True))],
        },
        "best_full_resolution_export": {
            "config": asdict(full_cfg),
            "metrics": best_geom.metrics,
            "reward_breakdown": best_full_info.get("reward_breakdown", {}),
            "hard_gate": best_full_info.get("hard_gate", {}),
            "final_export_gate": best_full_info.get("final_export_gate", {}),
            "full_resolution_selection_score": best_full_info.get("full_resolution_selection_score"),
            "full_resolution_eval": best_full_info.get("full_resolution_eval", {}),
            "robust_stress_audit": best_full_info.get("robust_stress_audit", {}),
            "firstorder_best_run": firstorder_result,
        },
        "candidate_pool": candidate_manifest,
        "outputs": {
            "training_log_csv": str((out / "rl_fourier_open_cage_training_log.csv").as_posix()),
            "model_zip": str((out / "ppo_fourier_open_cage_model.zip").as_posix()),
            "best_geometry_dir": str((out / "best_rl").as_posix()),
            "best_final_design_stl": str((out / "best_rl" / "final_design.stl").as_posix()),
            "candidate_pool_dir": str((out / "candidate_pool").as_posix()),
            "summary_json": str((out / "rl_fourier_open_cage_summary.json").as_posix()),
        },
    }
    (out / "rl_fourier_open_cage_summary.json").write_text(json.dumps(json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-contained PPO refinement for the Fourier open-cage emitter.")
    parser.add_argument("--timesteps", type=int, default=4096, help="PPO candidate-evaluation budget. Use 480 only when the log must stay in the <=500 bracket.")
    parser.add_argument("--episode-steps", type=int, default=64)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--ent-coef", type=float, default=0.03)
    parser.add_argument("--gamma", type=float, default=0.20, help="Small nonzero gamma keeps PPO credit assignment meaningful across short episodes.")
    parser.add_argument("--policy-net-arch", type=int, nargs="+", default=[128, 128, 64])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-samples-per-turn", type=int, default=22)
    parser.add_argument("--train-tube-theta", type=int, default=12)
    parser.add_argument("--export-samples-per-turn", type=int, default=36)
    parser.add_argument("--export-tube-theta", type=int, default=24)
    parser.add_argument("--full-rerank-top-n", type=int, default=12)
    parser.add_argument("--robust-stress-cases", type=int, default=1)
    parser.add_argument("--clearance-skip-neighbors", type=int, default=16)
    parser.add_argument("--no-full-geometry-audit", action="store_true")
    parser.add_argument("--run-firstorder-best", action="store_true", help="Run copied FirstOrderLifeProxy.py in best_rl after export. This can take much longer and may require MAPDL setup.")
    parser.add_argument("--firstorder-timeout-sec", type=int, default=7200)
    parser.add_argument("--candidate-pool-export-size", type=int, default=8)
    parser.add_argument("--candidate-pool-min-signature-distance", type=float, default=0.035)
    parser.add_argument("--no-copy-firstorder-script", action="store_true")
    parser.add_argument("--output-dir", default=str(RL_OUTPUT_DIR))
    parser.add_argument("--verbose", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    summary = train(parse_args())
    best = summary["best_full_resolution_export"]["metrics"]
    robust = summary["best_full_resolution_export"].get("robust_stress_audit", {})
    print(json.dumps({
        "best_source": summary["best_source"],
        "best_selection_status": summary.get("best_selection_status"),
        "logged_candidate_iterations": summary["iteration_budget"]["logged_candidate_iterations"],
        "full_resolution_rerank_evaluated": summary["full_resolution_rerank"]["evaluated_count"],
        "candidate_pool_exported": summary["candidate_pool"]["counts"]["exported_candidate_count"],
        "runtime_total_sec": summary["runtime_profile"]["total_elapsed_sec"],
        "runtime_ppo_train_sec": summary["runtime_profile"]["ppo_train_elapsed_sec"],
        "runtime_full_rerank_sec": summary["runtime_profile"]["full_resolution_rerank_elapsed_sec"],
        "temperature_max_c_proxy": best["temperature_max_c_proxy"],
        "life_ratio_min_proxy": best["life_ratio_min_proxy"],
        "radiation_0_3um_ratio_vs_baseline_proxy": best["radiation_0_3um_ratio_vs_baseline_proxy"],
        "self_shadow_loss_proxy": best["self_shadow_loss_proxy"],
        "radiosity_escape_factor_proxy": best.get("radiosity_enclosure_escape_factor_area_weighted_proxy"),
        "radiosity_zero_row_risk_fraction_proxy": best.get("radiosity_viewfactor_zero_row_risk_fraction_proxy"),
        "min_clearance_mm_proxy": best["min_clearance_mm_proxy"],
        "nonlocal_centerline_clearance_mm_proxy": best.get("nonlocal_centerline_clearance_mm_proxy"),
        "robust_stress_final_gate_pass_rate": robust.get("final_export_gate_pass_rate"),
        "hard_gate_passed": summary["best_full_resolution_export"]["hard_gate"]["passed"],
        "final_export_gate_passed": summary["best_full_resolution_export"]["final_export_gate"]["passed"],
        "firstorder_best_run_status": summary["best_full_resolution_export"].get("firstorder_best_run", {}).get("status"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
