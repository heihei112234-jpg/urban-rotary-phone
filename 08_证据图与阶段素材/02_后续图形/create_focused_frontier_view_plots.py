#!/usr/bin/env python
"""Create three viewable PNGs for the focused Fourier frontier result."""

from __future__ import annotations

import ast
import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path("view_png_outputs")
SRC_DIR = Path("codex coding") / "outputs_v1_8"
SUMMARY_JSON = SRC_DIR / "fourier_radius_frontier_focused_anchor_summary.json"
SUMMARY_TABLE = SRC_DIR / "fourier_radius_frontier_focused_anchor_summary_table.csv"
RADII_CSV = SRC_DIR / "fourier_radius_frontier_focused_anchor_global_best_radii.csv"
PROFILE_SRC = SRC_DIR / "fourier_radius_frontier_focused_anchor_global_best_profile.png"

PROFILE_VIEW = OUT_DIR / "fourier_radius_frontier_focused_anchor_global_best_profile.png"
SILHOUETTE_VIEW = OUT_DIR / "fourier_radius_frontier_focused_anchor_global_best_silhouette.png"
FRONTIER_VIEW = OUT_DIR / "fourier_radius_frontier_focused_anchor_frontier_by_order.png"


def f(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def load_radii() -> Tuple[np.ndarray, np.ndarray]:
    z: List[float] = []
    r: List[float] = []
    with RADII_CSV.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            z.append(float(row["z_mm"]))
            r.append(float(row["radius_mm"]))
    return np.asarray(z, dtype=float), np.asarray(r, dtype=float)


def load_table() -> List[Dict[str, Any]]:
    with SUMMARY_TABLE.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_silhouette() -> None:
    z, r = load_radii()
    with SUMMARY_JSON.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    best = summary["global_best_anchor_by_actual_min_radius"]

    fig, ax = plt.subplots(figsize=(11.5, 3.6), dpi=180)
    ax.fill_between(z, -r, r, color="#4C78A8", alpha=0.28, linewidth=0.0)
    ax.plot(z, r, color="#1f4e79", linewidth=2.0, label="r(z)")
    ax.plot(z, -r, color="#1f4e79", linewidth=2.0)
    ax.axhline(0.0, color="#444444", linewidth=0.8, alpha=0.7)
    min_idx = int(np.argmin(r))
    ax.scatter([z[min_idx], z[min_idx]], [r[min_idx], -r[min_idx]], color="#D62728", s=28, zorder=4, label="min radius")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("z (mm)")
    ax.set_ylabel("radius mirrored (mm)")
    ax.set_title(
        "Focused Fourier global best silhouette\n"
        f"order={best['order']}, min_r={best['min_radius_mm']:.9f} mm, V={best['applied_voltage_v']:.3f} V, T={best['max_temp_c']:.2f} C"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(SILHOUETTE_VIEW)
    plt.close(fig)


def make_frontier_plot() -> None:
    rows = load_table()
    by_order: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for row in rows:
        order = int(float(row["order"]))
        floor = f(row["radius_floor_mm"])
        anchor_min = f(row["anchor_min_radius_mm"])
        anchor_v = f(row["anchor_applied_voltage_v"])
        max_raw = f(row["max_raw_estimated_voltage_v"])
        if not math.isfinite(anchor_min):
            continue
        by_order.setdefault(order, []).append((floor, anchor_min, anchor_v, max_raw))

    fig, ax = plt.subplots(figsize=(10.8, 5.4), dpi=180)
    colors = {10: "#4C78A8", 12: "#F58518", 14: "#54A24B", 16: "#B279A2"}
    global_best = (-1.0, None, None)
    for order in sorted(by_order):
        data = sorted(by_order[order], key=lambda item: item[0])
        floors = [item[0] for item in data]
        mins = [item[1] for item in data]
        ax.plot(floors, mins, marker="o", markersize=3.5, linewidth=1.8, color=colors.get(order), label=f"order {order}")
        for floor, min_r, _, _ in data:
            if min_r > global_best[0]:
                global_best = (min_r, order, floor)
    if global_best[1] is not None:
        ax.scatter([global_best[2]], [global_best[0]], color="#D62728", s=55, zorder=5, label=f"best {global_best[0]:.9f} mm")
        ax.annotate(
            f"best\norder={global_best[1]}\nfloor={global_best[2]:.6f}\nmin={global_best[0]:.9f}",
            xy=(global_best[2], global_best[0]),
            xytext=(global_best[2] + 0.000015, global_best[0] - 0.000055),
            arrowprops={"arrowstyle": "->", "lw": 0.8},
            fontsize=8,
        )
    ax.axhline(0.0030299172805081024, color="#888888", linestyle="--", linewidth=1.1, label="previous best 0.003029917")
    ax.set_xlabel("radius floor used in search (mm)")
    ax.set_ylabel("best feasible actual min radius (mm)")
    ax.set_title("Focused Fourier frontier: feasible anchor actual min radius by order/floor")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FRONTIER_VIEW)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if PROFILE_SRC.exists():
        shutil.copyfile(PROFILE_SRC, PROFILE_VIEW)
    else:
        z, r = load_radii()
        fig, ax = plt.subplots(figsize=(10, 4), dpi=180)
        ax.plot(z, r)
        ax.set_xlabel("z (mm)")
        ax.set_ylabel("radius (mm)")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(PROFILE_VIEW)
        plt.close(fig)
    make_silhouette()
    make_frontier_plot()
    for path in (PROFILE_VIEW, SILHOUETTE_VIEW, FRONTIER_VIEW):
        print(path.as_posix())


if __name__ == "__main__":
    main()
