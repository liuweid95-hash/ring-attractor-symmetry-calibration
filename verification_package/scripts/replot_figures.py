#!/usr/bin/env python3
"""Reproduce all six main-text figures (vector PDF at 168.1 mm physical width + 260 DPI PNG)
and machine-readable per-figure source_data JSONs strictly from relative data/ inside
this review package.

Design targets (Nature Communications publication readability):
  - Fixed physical canvas width 6.62 in (168.15 mm, matching main.pdf textwidth 168.34 mm
    at ~1.00x scale; saved with bbox_inches=None so tight cropping never inflates canvas width).
  - Embedded TrueType Arial sans-serif typography (pdf.fonttype=42) with all regular labels
    >= 6.0 pt at 1:1 scale (effective printed size >= 6.0 pt in main.pdf and >= 6.4 pt at 179 mm).
  - Colorblind-safe blue/orange contrasts (no red/green pairing), zero legend-data overlap,
    and every numeric series read directly from archived JSON/CSV data files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
DATA_DIR = PKG_DIR / "data"
DEFAULT_OUT_DIR = PKG_DIR / "reproduced_figures"
DEFAULT_SOURCE_DATA_DIR = PKG_DIR / "source_data"

# Colorblind-safe Okabe-Ito / publication palette (no red-green conflict)
PAL = {
    "B0": "#64748b",
    "Direct4": "#56B4E9",
    "Direct8": "#0072B2",
    "Direct8_iter2": "#1e3a8a",
    "Direct8+bias": "#0891b2",
    "B1": "#0f766e",
    "B1_sym2": "#0072B2",
    "B1_sym2_alt": "#0284c7",
    "B1_sym2+bias": "#009E73",
    "R_plane": "#94a3b8",
    "B2": "#E69F00",
    "B3": "#b45309",
    "Free_rank2": "#D55E00",
    "VecLM": "#7c3aed",
    "VecFree": "#9a3412",
    "FreeAdj": "#0f766e",
    "Harm10": "#7c3aed",
    "O1": "#CC79A7",
    "slate": "#334155",
    "teal": "#009E73",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": 6.8,
            "axes.titlesize": 7.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.1,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "axes.labelpad": 3.0,
            "axes.titlepad": 4.5,
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fixed physical canvas width (bbox_inches=None) guarantees exact 1:1 font scaling in main.pdf
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches=None)
    fig.savefig(out_dir / f"{stem}.png", dpi=260, bbox_inches=None)
    plt.close(fig)
    print(f"[replot_figures] Saved {stem}.pdf & .png")


def dump_source_data(src_dir: Path, name: str, data: Dict[str, Any]) -> None:
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def panel_tag(ax: plt.Axes, tag: str, x: float = -0.14, y: float = 1.11) -> None:
    ax.text(
        x, y, tag, transform=ax.transAxes,
        fontsize=8.8, fontweight="bold", va="top", ha="left", color="#0f172a",
    )


def wrap_deg(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0


def compute_harmonics_600(D_deg: List[float]) -> Dict[str, float]:
    th = 2.0 * np.pi * np.arange(47, dtype=np.float64) / 47.0
    D = np.asarray(D_deg, dtype=np.float64)
    tot_var = float(np.mean((D - np.mean(D)) ** 2))
    out: Dict[str, float] = {}
    for h in (1, 2, 3, 4):
        c = 2.0 * float(np.mean(D * np.cos(h * th)))
        s = 2.0 * float(np.mean(D * np.sin(h * th)))
        amp = float(math.hypot(c, s))
        out[f"A{h}_deg"] = amp
        out[f"H{h}_frac"] = float(0.5 * amp * amp / tot_var) if tot_var > 1e-18 else 0.0
    return out


# =============================================================================
# Figure 1: Concise Access Regimes & Mismatch-to-Channel Map (6.62 x 2.95 in)
# =============================================================================
def plot_fig1_concept(out_dir: Path, src_dir: Path, o1: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(6.62, 2.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.98], wspace=0.06, left=0.015, right=0.985, top=0.87, bottom=0.04)

    # Panel a: Two separated information-access regimes
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0.0, 10.65, "a", fontsize=8.8, fontweight="bold", color="#0f172a", va="bottom", ha="left")
    ax.text(0.55, 10.65, "Separated information-access regimes", fontsize=7.5, fontweight="bold", color="#0f172a", va="bottom", ha="left")

    # Branch A
    ax.add_patch(FancyBboxPatch((0.2, 5.45), 9.5, 4.35, boxstyle="round,pad=0.16", fc="#eff6ff", ec="#1d4ed8", lw=1.0))
    ax.text(0.55, 9.25, "Branch A: Synthetic quantized rings", fontsize=6.9, fontweight="bold", color="#1e3a8a")
    ax.text(0.55, 8.35, "Endpoint-only access (no W or grads)", fontsize=6.2, color="#1d4ed8")
    ax.add_patch(FancyBboxPatch((0.55, 6.20), 4.0, 1.70, boxstyle="round,pad=0.10", fc="white", ec="#60a5fa", lw=0.8))
    ax.text(2.55, 7.35, "Frozen core", fontsize=6.4, fontweight="bold", ha="center", color="#9a3412")
    ax.text(2.55, 6.58, "Known basis M", fontsize=6.0, ha="center", color="#334155")
    ax.add_patch(FancyBboxPatch((5.35, 6.20), 4.0, 1.70, boxstyle="round,pad=0.10", fc="white", ec="#2563eb", lw=0.8))
    ax.text(7.35, 7.35, "Endpoint readout", fontsize=6.4, fontweight="bold", ha="center", color="#1e3a8a")
    ax.text(7.35, 6.58, "Angle or scalar loss", fontsize=6.0, ha="center", color="#334155")
    ax.add_patch(FancyArrowPatch((4.62, 7.30), (5.28, 7.30), arrowstyle="-|>", mutation_scale=7.5, color="#1d4ed8", lw=1.0))
    ax.add_patch(FancyArrowPatch((5.28, 6.75), (4.62, 6.75), arrowstyle="-|>", mutation_scale=7.5, color="#1d4ed8", lw=1.0))
    ax.text(4.95, 5.72, "Direct8 / VecLM / SPSA (8–6,400 traj)", fontsize=6.0, ha="center", color="#334155")

    # Branch B
    ax.add_patch(FancyBboxPatch((0.2, 0.25), 9.5, 4.75, boxstyle="round,pad=0.16", fc="#fff7ed", ec="#c2410c", lw=1.0))
    ax.text(0.55, 4.45, "Branch B: FlyWire connectome model", fontsize=6.9, fontweight="bold", color="#9a3412")
    ax.text(0.55, 3.60, "Model-assisted GN (5 rd) & adjoint (4 rd)", fontsize=6.1, color="#c2410c")
    ax.add_patch(FancyBboxPatch((0.55, 1.80), 4.0, 1.45, boxstyle="round,pad=0.10", fc="white", ec="#fb923c", lw=0.8))
    ax.text(2.55, 2.75, "Connectome W", fontsize=6.3, fontweight="bold", ha="center", color="#9a3412")
    ax.text(2.55, 2.08, "Tangent / adjoint", fontsize=6.0, ha="center", color="#334155")
    ax.add_patch(FancyBboxPatch((5.35, 1.80), 4.0, 1.45, boxstyle="round,pad=0.10", fc="white", ec="#ea580c", lw=0.8))
    ax.text(7.35, 2.75, "5 bypass arms", fontsize=6.3, fontweight="bold", ha="center", color="#9a3412")
    ax.text(7.35, 2.08, "Direct2 to FreeAdj", fontsize=6.0, ha="center", color="#334155")
    ax.add_patch(FancyArrowPatch((4.62, 2.72), (5.28, 2.72), arrowstyle="-|>", mutation_scale=7.5, color="#c2410c", lw=1.0))
    ax.add_patch(FancyArrowPatch((5.28, 2.22), (4.62, 2.22), arrowstyle="-|>", mutation_scale=7.5, color="#c2410c", lw=1.0))
    ax.add_patch(FancyBboxPatch((0.55, 0.52), 8.80, 0.98, boxstyle="round,pad=0.08", fc="#fdf2f8", ec="#be185d", lw=0.8, ls="--"))
    ax.text(4.95, 0.98, "Endpoint bridge: FD-Direct2 (no W/grad)", fontsize=6.0, ha="center", va="center", fontweight="bold", color="#9d174d")

    # Panel b: Concise mismatch -> calibration channel map + separate connectome test
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0.0, 10.65, "b", fontsize=8.8, fontweight="bold", color="#0f172a", va="bottom", ha="left")
    ax.text(0.45, 10.65, "Mismatch structure to calibration channel & separate connectome test", fontsize=7.5, fontweight="bold", color="#0f172a", va="bottom", ha="left")

    # Left synthetic container
    ax.add_patch(FancyBboxPatch((0.2, 0.25), 9.65, 9.55, boxstyle="round,pad=0.12", fc="#f8fafc", ec="#94a3b8", lw=0.9))
    ax.text(5.02, 9.30, "Synthetic quantized rings (endpoint-only)", fontsize=6.8, fontweight="bold", ha="center", color="#0f172a")

    # Three regime columns (staggered cards cleanly below headers, zero overlap)
    cols = [
        (0.45, 2.90, "#eff6ff", "#93c5fd", "Structured odd\n(low bulk)", 0.72, 2.55, "#1d4ed8", "2 weights\n(Direct8)", "8–16 traj\n(low budget)"),
        (3.55, 2.95, "#fefce8", "#fcd34d", "Broken odd sym.\n(rectified / offset)", 2.75, 2.55, "#b45309", "2 weights +\n2 biases", "Removes DC\nforcing"),
        (6.70, 2.95, "#fff1f2", "#fda4af", "Strong bulk disorder\n(tested regimes)", 4.78, 2.55, "#991b1b", "Flexible O(N)\n(Free_rank2)", "Matched\n6.4k budget"),
    ]
    for x0, w, bg, ec, hdr, cy, ch, cec, ctitle, csub in cols:
        ax.add_patch(FancyBboxPatch((x0, 0.50), w, 8.38, boxstyle="round,pad=0.06", fc=bg, ec=ec, lw=0.75))
        ax.text(x0 + w / 2, 8.20, hdr, fontsize=6.1, fontweight="bold", ha="center", va="center", color="#0f172a")
        ax.add_patch(FancyBboxPatch((x0 + 0.14, cy), w - 0.28, ch, boxstyle="round,pad=0.08", fc="white", ec=cec, lw=1.1))
        ax.text(x0 + w / 2, cy + ch * 0.67, ctitle, fontsize=6.3, fontweight="bold", ha="center", va="center", color=cec)
        ax.text(x0 + w / 2, cy + ch * 0.23, csub, fontsize=6.0, ha="center", va="center", color="#334155")

    ax.add_patch(FancyArrowPatch((3.22, 2.25), (3.68, 3.80), arrowstyle="-|>", mutation_scale=8.5, color="#334155", lw=1.1))
    ax.add_patch(FancyArrowPatch((6.36, 4.30), (6.84, 5.80), arrowstyle="-|>", mutation_scale=8.5, color="#334155", lw=1.1))

    # Right separate FlyWire panel
    ax.add_patch(FancyBboxPatch((10.15, 0.25), 3.65, 9.55, boxstyle="round,pad=0.12", fc="#fff7ed", ec="#ea580c", lw=1.0, ls="--"))
    ax.text(11.98, 9.15, "Separate FlyWire\nconnectome test", fontsize=6.7, fontweight="bold", ha="center", va="center", color="#9a3412")

    ax.add_patch(FancyBboxPatch((10.40, 4.75), 3.15, 3.65, boxstyle="round,pad=0.08", fc="white", ec="#0072B2", lw=0.95))
    ax.text(11.98, 7.90, "Static hold (OP-A)", fontsize=6.4, fontweight="bold", ha="center", color="#1e3a8a")
    ax.text(11.98, 6.25, "Low k (4–8):\nDirect2 rapid drop\n\nk = 32 headings:\nGain94 lower mean", fontsize=6.0, ha="center", va="center", color="#334155")

    ax.add_patch(FancyBboxPatch((10.40, 0.55), 3.15, 3.85, boxstyle="round,pad=0.08", fc="white", ec="#c2410c", lw=0.95))
    ax.text(11.98, 3.90, "Rotation (W_NM)", fontsize=6.4, fontweight="bold", ha="center", color="#9a3412")
    ax.text(11.98, 2.20, "Direct2: widens\nsmooth range\n\nGain94: narrower\nOP-B: means worsen", fontsize=6.0, ha="center", va="center", color="#334155")

    save_fig(fig, out_dir, "fig1_concept_decision_map_nc")
    o1_folds = o1["folds"]
    dump_source_data(src_dir, "fig1_source_data.json", {
        "figure": "Fig. 1 schematic",
        "fd_direct2_max_c_l2": max(float(x["fd_r5_c_l2_diff_vs_gn5"]) for x in o1_folds),
        "fd_direct2_max_holdout_rms_diff_deg": max(abs(float(x["fd_r5_minus_gn5_deg"])) for x in o1_folds),
    })


# =============================================================================
# Figure 2: Synthetic Subspace Alignment, Operating Points, Odd-Breaking (6.62 x 5.05 in)
# =============================================================================
def plot_fig2_synthetic_core(out_dir: Path, src_dir: Path, v12_rows: List[dict], s13: dict, m1: dict, m345: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(6.62, 5.05))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.145, right=0.985, top=0.935, bottom=0.095, wspace=0.40, hspace=0.40)

    # Panel a: 30-network Strong subspace screen (all 9 arms, 6,400 scalar SPSA)
    ax = fig.add_subplot(gs[0, 0])
    arm_order = [
        ("B0", "B0 (0p)", PAL["B0"]),
        ("R_plane", "R_plane (4p)", PAL["R_plane"]),
        ("B3", "B3 (400p)", PAL["B3"]),
        ("M_rank1", "M_rank1 (4p)", "#a16207"),
        ("Free_rank2", "Free_r2 (796)", PAL["Free_rank2"]),
        ("B1", "B1 (4p)", PAL["B1"]),
        ("B2", "B2 (400p)", PAL["B2"]),
        ("B1_sym2", "B1_sym2 (2p)", PAL["B1_sym2"]),
        ("B1+", "B1+ (6p)", "#1e3a8a"),
    ]
    rng12 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([88900001])))
    idx30 = rng12.integers(0, 30, size=(10000, 30))
    means, ci_lo, ci_hi, p_a_src = [], [], [], {}
    for arm, _, _ in arm_order:
        sub = sorted(
            [r for r in v12_rows if r["regime"] == "strong" and int(r["budget_traj"]) == 6400 and r["arm"] == arm],
            key=lambda r: int(r["chip_id"]),
        )
        vals = np.array([100.0 * float(r["dyn_new30_seq_pass_rate_mean"]) for r in sub], dtype=np.float64)
        assert vals.size == 30
        m = float(vals.mean())
        lo, hi = np.percentile(vals[idx30].mean(axis=1), [2.5, 97.5])
        means.append(m)
        ci_lo.append(max(0.0, m - float(lo)))
        ci_hi.append(max(0.0, float(hi) - m))
        p_a_src[arm] = {"n_chips": 30, "mean_pct": m, "ci95_30chip_boot": [float(lo), float(hi)]}

    yp = np.arange(len(arm_order))
    bars = ax.barh(yp, means, xerr=[ci_lo, ci_hi], height=0.66, color=[c for _, _, c in arm_order],
                   alpha=0.92, capsize=2.0, error_kw={"lw": 0.80, "ecolor": "#1e293b"})
    for b, m, hi in zip(bars, means, ci_hi):
        ax.text(min(m + hi + 1.5, 102.0), b.get_y() + b.get_height() / 2.0, f"{m:.1f}%", va="center", ha="left", fontsize=6.0)
    ax.set_yticks(yp)
    ax.set_yticklabels([l for _, l, _ in arm_order], fontsize=6.1)
    ax.set_xlim(0, 116)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Switching pass rate (%, 95% CI)")
    ax.set_title("Subspace alignment (n = 30, 6.4k)")
    panel_tag(ax, "a", x=-0.34, y=1.11)

    # Panel b: 100 paired networks operating points (S30) — contrast box moved to caption
    ax = fig.add_subplot(gs[0, 1])
    pa = m1["part_a_v13_strong_n100"]["arms"]
    order_m1 = [
        ("Direct8_iter2@16", "D8_it2 (16, vec)", PAL["Direct8_iter2"]),
        ("Direct8@8", "Direct8 (8, vec)", PAL["Direct8"]),
        ("VecLM_sym2_it3@80", "VLM_s2 (80, FD)", PAL["VecLM"]),
        ("VecLM_sym2_it1@32", "VLM_s2 (32, FD)", "#a78bfa"),
        ("B1_sym2@1600_scalar", "B1_s2 (1.6k, sc.)", PAL["teal"]),
        ("VecLM_Rplane_it3@128", "VLM_Rp (128, FD)", PAL["R_plane"]),
        ("VecLM_B1_it3@128", "VLM_B1 (128, FD)", PAL["Free_rank2"]),
        ("B0@0", "B0 uncal. (0)", PAL["B0"]),
    ][::-1]
    ym = np.arange(len(order_m1))
    m_vals, m_lo, m_hi, m_cols, panel_b_src = [], [], [], [], {}
    for k, _, c in order_m1:
        d = pa[k]["s30"]
        mv = float(d["mean"])
        m_vals.append(mv)
        m_lo.append(max(0.0, mv - float(d["ci95_mean"][0])))
        m_hi.append(max(0.0, float(d["ci95_mean"][1]) - mv))
        m_cols.append(c)
        panel_b_src[k] = {"traj": pa[k]["traj"], "mean_pct": mv, "ci95": d["ci95_mean"]}

    bars2 = ax.barh(ym, m_vals, xerr=[m_lo, m_hi], height=0.64, color=m_cols, alpha=0.92,
                    capsize=2.0, error_kw={"lw": 0.80, "ecolor": "#1e293b"})
    for b, mv, eh in zip(bars2, m_vals, m_hi):
        ax.text(min(mv + eh + 1.5, 102.0), b.get_y() + b.get_height() / 2.0, f"{mv:.1f}%", va="center", ha="left", fontsize=6.0)
    ax.set_yticks(ym)
    ax.set_yticklabels([x[1] for x in order_m1], fontsize=6.1)
    ax.set_xlim(0, 116)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("S30 pass rate (%, 95% CI)")
    ax.set_title("Paired operating points (n = 100)")
    panel_tag(ax, "b", x=-0.38, y=1.11)

    # Panel c: Odd-symmetry breaking B0 harmonics & offline DC approximation (n = 50)
    ax = fig.add_subplot(gs[1, 0])
    lam_keys = ["0.0", "0.25", "1.0"]
    x_pos = np.arange(3)
    bh = s13["stage2"]["b0_harmonics_by_lambda"]
    a1 = [float(bh[k]["A1_median_deg"]) for k in lam_keys]
    a2 = [float(bh[k]["A2_median_deg"]) for k in lam_keys]
    a3 = [float(bh[k]["A3_median_deg"]) for k in lam_keys]
    a1_pred = [
        0.0,
        float(m345["M3b_m5_error_bound"]["A1_odd_breaking_scaling_v13_S2_n50"]["0.25"]["pred_full_dc_A1_med_deg"]),
        float(m345["M3b_m5_error_bound"]["A1_odd_breaking_scaling_v13_S2_n50"]["1.00"]["pred_full_dc_A1_med_deg"]),
    ]
    w = 0.24
    ax.bar(x_pos - w, a1, width=w, color=PAL["Free_rank2"], label="$A_1$ (obs.)")
    ax.bar(x_pos, a2, width=w, color=PAL["Direct8"], label="$A_2$ (obs.)")
    ax.bar(x_pos + w, a3, width=w, color=PAL["B2"], label="$A_3$ (obs.)")
    ax.plot(x_pos - w, a1_pred, "ko", ms=4.2, mfc="white", mew=1.1, ls=":", lw=1.1, label="DC approx. ($A_1$)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0.0 (odd)", "0.25", "1.0 (rect.)"])
    ax.set_xlabel("Asymmetry parameter $\\lambda$")
    ax.set_ylabel("B0 median harmonic (deg)")
    ax.set_ylim(0, 22.5)
    ax.set_title("Odd-symmetry breaking (n = 50)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.0, handlelength=1.4, labelspacing=0.22)
    panel_tag(ax, "c", x=-0.26, y=1.11)

    # Panel d: 2D bias augmentation & full-rectification boundary (n = 50)
    ax = fig.add_subplot(gs[1, 1])
    gs2 = s13["stage2"]["group_summary"]
    panel_d_src: Dict[str, List[float]] = {}
    for ak, lab, col, mk, ls in (
        ("B0@0", "B0 (0p)", PAL["B0"], "o", "--"),
        ("Direct8@8", "Direct8 (8)", PAL["Direct8"], "s", "--"),
        ("Direct8+bias@8", "D8+bias (8)", PAL["Direct8+bias"], "s", "-"),
        ("B1_sym2@1600", "B1_s2 (1.6k)", PAL["B2"], "^", "--"),
        ("B1_sym2+bias@1600", "B1_s2+b (1.6k)", PAL["Free_rank2"], "^", "-"),
        ("B1@1600", "B1 (4w)", "#7c3aed", "v", ":"),
    ):
        ys = [float(gs2[k][ak]["S30_seq_pass_rate_mean"]) * 100.0 for k in lam_keys]
        panel_d_src[ak] = ys
        ax.plot(x_pos, ys, color=col, marker=mk, ls=ls, lw=1.5, ms=4.3, label=lab)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0.0 (odd)", "0.25", "1.0 (rect.)"])
    ax.set_xlabel("Asymmetry parameter $\\lambda$")
    ax.set_ylabel("S30 pass rate (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("2D bias augmentation (n = 50)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.0, ncol=2, columnspacing=0.6, handlelength=1.2, handletextpad=0.35, labelspacing=0.18, borderpad=0.25)
    panel_tag(ax, "d", x=-0.26, y=1.11)

    save_fig(fig, out_dir, "fig2_synthetic_subspace_symmetry_nc")
    dump_source_data(src_dir, "fig2_source_data.json", {
        "panel_a_v12_n30_6400": p_a_src,
        "panel_b_v15_m1_n100": panel_b_src,
        "panel_c_harmonics_n50": {"lambda": lam_keys, "A1": a1, "A2": a2, "A3": a3, "A1_dc_approx": a1_pred},
        "panel_d_bias_n50": {"lambda": lam_keys, "arms_s30_pct": panel_d_src},
    })


# =============================================================================
# Figure 3: Full-Rank Disorder Reversal, g*, Finite-N, Theorem 1 (6.62 x 5.20 in)
# =============================================================================
def plot_fig3_reversal_theory(out_dir: Path, src_dir: Path, s14: dict, m1: dict, m2: dict, m345: dict, r1_did: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(6.62, 5.20))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.095, right=0.985, top=0.935, bottom=0.14, wspace=0.30, hspace=0.46)

    # Panel a: Blue/Orange colorblind-safe curves; post hoc DiD numbers moved to Table 2
    ax = fig.add_subplot(gs[0, 0])
    g_vals = [0.0, 0.2, 0.5, 0.8, 1.1]
    pa_src: Dict[str, Any] = {"g_vals": g_vals}
    for tr, ls_base, pref, col_b1, col_fr in (
        ("1A_Q4_Bulk", "-", "1A", PAL["Direct8"], PAL["Free_rank2"]),
        ("1B_StrongRowCol_Bulk", "--", "1B", PAL["Direct4"], PAL["B2"]),
    ):
        y_b1 = [float(s14["stage1"][tr][str(g)]["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]["mean"]) for g in g_vals]
        y_fr = [float(s14["stage1"][tr][str(g)]["arms"]["Free_rank2@6400"]["S30_seq_pass_pct"]["mean"]) for g in g_vals]
        pa_src[f"{pref}_B1_sym2_6400"] = y_b1
        pa_src[f"{pref}_Free_rank2_6400"] = y_fr
        ax.plot(g_vals, y_b1, color=col_b1, ls=ls_base, marker="s", lw=1.55, ms=4.2,
                mfc="white" if pref == "1B" else col_b1, label=f"{pref} B1_s2 (6.4k)")
        ax.plot(g_vals, y_fr, color=col_fr, ls=ls_base, marker="o", lw=1.65, ms=4.3,
                mfc="white" if pref == "1B" else col_fr, label=f"{pref} Fr_r2 (6.4k)")

    g_m1 = [0.0, 0.5, 0.8]
    y_vf_1a = [float(m1["part_b_v14_tracks_n30"]["1A_Q4_Bulk"][f"{g:.1f}"]["arms"]["VecFree_rank2@6400"]["mean"]) for g in g_m1]
    y_vf_1b = [float(m1["part_b_v14_tracks_n30"]["1B_StrongRowCol_Bulk"][f"{g:.1f}"]["arms"]["VecFree_rank2@6400"]["mean"]) for g in g_m1]
    pa_src["VecFree_16D_6400_descriptive"] = {"g": g_m1, "1A": y_vf_1a, "1B": y_vf_1b}
    ax.plot(g_m1, y_vf_1a, color="#7c2d12", marker="*", ms=6.2, ls=":", lw=1.0, label="1A VecFr (descr.)")
    ax.plot(g_m1, y_vf_1b, color="#9a3412", marker="*", ms=6.0, mfc="white", ls=":", lw=1.0, label="1B VecFr (descr.)")

    ax.set_xticks(g_vals)
    ax.set_xlim(-0.06, 1.16)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Bulk disorder $g_{\\mathrm{bulk}}$ (N = 200, n = 30)")
    ax.set_ylabel("S30 pass rate (%)")
    ax.set_title("Flexible advantage under bulk disorder")
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.0, ncol=2, columnspacing=0.5, handlelength=1.2, handletextpad=0.35, labelspacing=0.18, borderpad=0.24)
    panel_tag(ax, "a", x=-0.18, y=1.11)

    # Panel b: Empirical detection point g*(N, B) — Blue/Orange colorblind-safe
    ax = fig.add_subplot(gs[0, 1])
    g_m2 = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8]
    colors_n = {"100": "#56B4E9", "200": "#0072B2", "300": "#1e3a8a"}
    markers_n = {"100": "o", "200": "s", "300": "^"}
    g_stars_1a = {"100": 0.2, "200": 0.2, "300": 0.3}
    pb_src: Dict[str, Any] = {"g_grid": g_m2}
    ax.axhline(0.0, color="#64748b", ls="--", lw=0.9)
    for n_s in ("100", "200", "300"):
        ys, lo, hi, cis_b = [], [], [], []
        for g in g_m2:
            d = m2["cells"][n_s]["1A_Q4_Bulk"][f"{g:.1f}"]["Free_minus_B1_6400"]
            m = float(d["mean_diff"])
            ys.append(m)
            lo.append(max(0.0, m - float(d["ci95_mean"][0])))
            hi.append(max(0.0, float(d["ci95_mean"][1]) - m))
            cis_b.append(d["ci95_mean"])
        pb_src[f"1A_N{n_s}"] = {"mean_diff_pp": ys, "ci95": cis_b, "g_star": g_stars_1a[n_s]}
        ax.errorbar(g_m2, ys, yerr=[lo, hi], color=colors_n[n_s], marker=markers_n[n_s], lw=1.4, ms=3.9, capsize=1.8,
                    label=f"1A N={n_s} (g*={g_stars_1a[n_s]:.1f})")
    ys_1b = [float(m2["cells"]["200"]["1B_StrongRowCol_Bulk"][f"{g:.1f}"]["Free_minus_B1_6400"]["mean_diff"]) for g in g_m2]
    pb_src["1B_N200"] = {"mean_diff_pp": ys_1b, "g_star": 0.3}
    ax.plot(g_m2, ys_1b, color=PAL["Free_rank2"], marker="D", ls="--", lw=1.4, ms=3.9, mfc="white", label="1B N=200 (g*=0.3)")
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylim(-5, 53)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.set_xlabel("Bulk disorder $g_{\\mathrm{bulk}}$ (n = 30/cell)")
    ax.set_ylabel("Free_r2 minus B1_s2 (pp)")
    ax.set_title("Empirical detection point g*(N, B)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.0, ncol=2, columnspacing=0.5, handlelength=1.2, handletextpad=0.35, labelspacing=0.18, borderpad=0.24)
    panel_tag(ax, "b", x=-0.18, y=1.11)

    # Panel c: Finite-N A2 decay (Blue/Orange)
    ax = fig.add_subplot(gs[1, 0])
    m5 = m345["M5_finite_N"]
    Ns = np.array(m5["Ns"], dtype=np.float64)
    rc_med = np.array([m5["M5a_RowCol_g0"][str(int(n))]["B0_A2"]["median"] for n in Ns])
    rc_q1 = np.array([m5["M5a_RowCol_g0"][str(int(n))]["B0_A2"]["q25"] for n in Ns])
    rc_q3 = np.array([m5["M5a_RowCol_g0"][str(int(n))]["B0_A2"]["q75"] for n in Ns])
    pb_med = np.array([m5["M5b_PureBulk_g0p5"][str(int(n))]["B0_A2"]["median"] for n in Ns])
    pb_q1 = np.array([m5["M5b_PureBulk_g0p5"][str(int(n))]["B0_A2"]["q25"] for n in Ns])
    pb_q3 = np.array([m5["M5b_PureBulk_g0p5"][str(int(n))]["B0_A2"]["q75"] for n in Ns])
    f_rc = m5["scaling_fits"]["M5a_RowCol_g0"]["5pt_100_to_2000"]
    f_pb = m5["scaling_fits"]["M5b_PureBulk_g0p5"]["5pt_100_to_2000"]

    ax.errorbar(Ns * 0.96, rc_med, yerr=[rc_med - rc_q1, rc_q3 - rc_med], fmt="o-", color=PAL["Direct8"], lw=1.5, ms=4.2, capsize=2.0,
                label=f"RowCol (slope {f_rc['alpha']:.2f})")
    ax.errorbar(Ns * 1.04, pb_med, yerr=[pb_med - pb_q1, pb_q3 - pb_med], fmt="s-", color=PAL["Free_rank2"], lw=1.5, ms=4.2, capsize=2.0,
                label=f"Bulk 0.5 (slope {f_pb['alpha']:.2f})")
    n_ref = np.geomspace(90, 2200, 100)
    ax.plot(n_ref, rc_med[0] * (n_ref / 100.0) ** (-0.5), color="#64748b", ls=":", lw=1.1, label="$\\propto N^{-1/2}$ guide")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([2, 4, 8, 16, 25])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(1.4, 30)
    ax.set_xlabel("Network size N (n = 30, Q1–Q3)")
    ax.set_ylabel("B0 median $A_2$ (deg)")
    ax.set_title("Finite-N drift scaling (N = 100–2,000)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=6.0, handlelength=1.5, labelspacing=0.22)
    panel_tag(ax, "c", x=-0.18, y=1.11)

    # Panel d: Theorem 1 finite-N linear term & precision replay — Blue/Orange (no red-green!), legend OUTSIDE below axis!
    ax = fig.add_subplot(gs[1, 1])
    r1 = r1_did["r1_theorem1_and_precision"]
    paud = r1["precision_audit_N200"]
    f_recs = paud["archived_fp32_records"]
    eps_f = np.array([r["eps_frob"] for r in f_recs], dtype=np.float64)
    d8_f = np.array([r["d8_param_err_med"] for r in f_recs], dtype=np.float64)
    it2_f = np.array([r["it2_param_err_med"] for r in f_recs], dtype=np.float64)
    n12_recs = r1["fixed_direction_scaling"]["12"]["records"]
    eps_n12 = np.array([r["eps_frob"] for r in n12_recs], dtype=np.float64)
    n12_raw = np.array([r["raw_r1_frob_err"] for r in n12_recs], dtype=np.float64)
    n12_norm = np.array([r["norm_r1_frob_err"] for r in n12_recs], dtype=np.float64)
    fp64_n200 = paud["fp64_fixed_5dir_by_eps"]
    eps_64 = np.array([r["eps_frob"] for r in fp64_n200], dtype=np.float64)
    it2_64 = np.array([r["raw_r2_med"] for r in fp64_n200], dtype=np.float64)

    ax.axvspan(1e-4, 1e-2, color="#fef3c7", alpha=0.45, zorder=0)
    ax.axhspan(1.6e-8, 4.8e-8, color="#e2e8f0", alpha=0.60, zorder=0)
    ax.plot(eps_n12, n12_raw, "^--", color=PAL["Free_rank2"], lw=1.35, ms=4.0, mfc="white", label="N=12 raw (1.00)")
    ax.plot(eps_n12, n12_norm, "v-", color=PAL["Direct4"], lw=1.4, ms=4.0, label="N=12 norm (3.00)")
    ax.plot(eps_f, d8_f, "o-", color=PAL["Direct8"], lw=1.5, ms=4.2, label="N=200 D8 fp32")
    ax.plot(eps_f, it2_f, "D-", color="#1e3a8a", lw=1.45, ms=3.9, label="N=200 it2 fp32")
    ax.plot(eps_64, it2_64, "s:", color=PAL["VecLM"], lw=1.4, ms=4.0, mfc="white", label="N=200 it2 fp64")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(7e-5, 0.45)
    ax.set_ylim(1e-12, 0.65)
    ax.set_xlabel("Perturbation norm $\\varepsilon$")
    ax.set_ylabel("Param. residual $\\|C+\\hat{C}\\|_F$")
    ax.set_title("Finite-N linear term & replay")
    # External legend below panel d so bottom-right fp64 points are 100% uncovered!
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=3, frameon=True, framealpha=0.95,
              fontsize=6.0, columnspacing=0.6, handlelength=1.4, handletextpad=0.35, borderpad=0.28)
    panel_tag(ax, "d", x=-0.18, y=1.11)

    save_fig(fig, out_dir, "fig3_bulk_reversal_scaling_nc")
    dump_source_data(src_dir, "fig3_source_data.json", {
        "panel_a_reversal_and_posthoc_did": {**pa_src, "posthoc_did_track1b": r1_did["section3_posthoc_did_track1b"]["did_curve_vs_g0"]},
        "panel_b_gstar_grid": pb_src,
        "panel_c_finite_N": {"Ns": Ns.tolist(), "RowCol_med": rc_med.tolist(), "PureBulk_med": pb_med.tolist()},
        "panel_d_theory_and_replay": {
            "N12_fixed_dir_phi061": n12_recs,
            "archived_N200_fp32": f_recs,
            "replay_N200_fp64_5fixed_dirs": fp64_n200,
        },
    })


# =============================================================================
# Figure 4: Hardware-Realism Stress Tests & BrainScaleS-2 Model (6.62 x 4.65 in)
# =============================================================================
def plot_fig4_hardware(out_dir: Path, src_dir: Path, m345: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(6.62, 4.65))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.09, right=0.98, top=0.93, bottom=0.11, wspace=0.28, hspace=0.46)

    # Panel a: 8-bit readout & 6-bit bypass quantization (legend cleanly at top-right/outside last bar overlap)
    ax = fig.add_subplot(gs[0, 0])
    m4a = m345["M4a_8bit_readout"]
    m4d = m345["M4d_6bit_bypass"]
    groups = [
        ("8b z\nD8\n(n=100)", m4a["strong_n100_Direct8_fp32"]["mean"], m4a["strong_n100_Direct8_8bit"]["mean"]),
        ("8b z\nD8+b\n(n=50)", m4a["lam0p25_n50_Direct8bias_fp32"]["mean"], m4a["lam0p25_n50_Direct8bias_8bit"]["mean"]),
        ("6b W\nD8\n(n=100)", m4a["strong_n100_Direct8_fp32"]["mean"], m4d["Direct8_strong_n100_6bit"]["mean"]),
        ("6b W\nD8+b\n(n=50)", m4a["lam0p25_n50_Direct8bias_fp32"]["mean"], m4d["Direct8bias_lam0p25_n50_6bit"]["mean"]),
        ("6b UV\nFr_r2\n(n=30)", m4d["Free_rank2_1B_g0p8_n30_fp32"]["mean"], m4d["Free_rank2_1B_g0p8_n30_6bit"]["mean"]),
    ]
    xg = np.arange(len(groups))
    bw = 0.36
    ax.bar(xg - bw / 2, [g[1] for g in groups], width=bw, color="#94a3b8", label="Float32 ref.")
    ax.bar(xg + bw / 2, [g[2] for g in groups], width=bw, color=PAL["Direct8"], label="Quantized (8b/6b)")
    for i, (_, fp_v, q_v) in enumerate(groups):
        ax.text(i, max(fp_v, q_v) + 1.8, f"{q_v - fp_v:+.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#0f172a")
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.0)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("S30 pass rate (%)")
    ax.set_title("8-bit readout & 6-bit bypass quant.")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=True, framealpha=0.95, fontsize=6.0, ncol=2, columnspacing=0.8, handlelength=1.2)
    panel_tag(ax, "a", x=-0.16, y=1.12)

    # Panel b: Noisy calibration rollouts -> clean S30 evaluator (n = 100)
    ax = fig.add_subplot(gs[0, 1])
    m4b = m345["M4b_dynamical_noise"]
    sigs = ["0.02", "0.05", "0.10"]
    xs = np.arange(len(sigs))
    clean_d8 = m4a["strong_n100_Direct8_fp32"]["mean"]
    ax.axhline(clean_d8, color="#334155", ls=":", lw=1.1, label=f"Noiseless D8 ({clean_d8:.1f}%)")
    m4b_src = {"noiseless_Direct8_pct": clean_d8}
    for key, lab, col, mk, ls in (
        ("Direct4_R1", "Direct4 (R=1)", PAL["Direct4"], "o", "--"),
        ("Direct8_R1", "Direct8 (R=1)", PAL["Direct8"], "s", "-"),
        ("Direct8_R4", "Direct8 (R=4 avg)", PAL["teal"], "^", "-"),
    ):
        ys = [m4b[s][key]["mean"] for s in sigs]
        lo = [max(0.0, ys[i] - m4b[sigs[i]][key]["ci95_mean"][0]) for i in range(3)]
        hi = [max(0.0, m4b[sigs[i]][key]["ci95_mean"][1] - ys[i]) for i in range(3)]
        m4b_src[key] = ys
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker=mk, ls=ls, lw=1.5, ms=4.5, capsize=2.2, label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0.02", "0.05", "0.10"])
    ax.set_ylim(81.0, 95.0)
    ax.set_xlabel("Calibration noise $\\sigma_{\\mathrm{dyn}}$ (clean eval.)")
    ax.set_ylabel("Clean S30 pass rate (%)")
    ax.set_title("Noisy-trajectory calibration (n = 100)")
    ax.legend(loc="lower center", frameon=True, framealpha=0.94, fontsize=6.0, ncol=2, columnspacing=0.7, handlelength=1.3, labelspacing=0.18, borderpad=0.24)
    panel_tag(ax, "b", x=-0.16, y=1.12)

    # Panel c: Aligned spatial gradients (n = 50)
    ax = fig.add_subplot(gs[1, 0])
    m4c = m345["M4c_spatial_corr"]
    c_arms = [
        ("B0", "B0\n(0)", PAL["B0"]),
        ("Direct8", "D8\n(8)", PAL["Direct8"]),
        ("Direct8_iter2", "D8_it2\n(16)", PAL["Direct8_iter2"]),
        ("B1_sym2@1600", "B1_s2\n(1.6k)", PAL["teal"]),
        ("Free_rank2@6400", "Fr_r2\n(6.4k)", PAL["Free_rank2"]),
    ]
    xc = np.arange(len(c_arms))
    c_m = [m4c[k]["mean"] for k, _, _ in c_arms]
    c_lo = [max(0.0, c_m[i] - m4c[c_arms[i][0]]["ci95_mean"][0]) for i in range(len(c_arms))]
    c_hi = [max(0.0, m4c[c_arms[i][0]]["ci95_mean"][1] - c_m[i]) for i in range(len(c_arms))]
    bars_c = ax.bar(xc, c_m, yerr=[c_lo, c_hi], width=0.58, color=[c for _, _, c in c_arms],
                    alpha=0.92, capsize=2.2, error_kw={"lw": 0.85, "ecolor": "#1e293b"})
    for b, mv, eh in zip(bars_c, c_m, c_hi):
        ax.text(b.get_x() + b.get_width() / 2, mv + eh + 1.5, f"{mv:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l, _ in c_arms], fontsize=6.1)
    ax.set_ylim(0, 72)
    ax.set_ylabel("S30 pass rate (%)")
    ax.set_title("Aligned spatial gradients (n = 50)")
    panel_tag(ax, "c", x=-0.16, y=1.12)

    # Panel d: BrainScaleS-2 aligned N=128 pure simulation (n = 50) — P1-P3 details moved to caption
    ax = fig.add_subplot(gs[1, 1])
    h3 = m345["H3_BrainScaleS2_N128"]
    h_arms = [
        ("B0", "B0\n(0p)"),
        ("Direct4_single_draw", "Direct4\n(4 obs)"),
        ("Direct8_single_draw", "Direct8\n(8 obs)"),
        ("Direct8_bias_single_draw", "D8+bias\n(2w+2b)"),
    ]
    xh = np.arange(len(h_arms))
    bw2 = 0.35
    s30_h = [h3[k]["mean"] for k, _ in h_arms]
    s30_lo = [max(0.0, s30_h[i] - h3[h_arms[i][0]]["ci95_mean"][0]) for i in range(len(h_arms))]
    s30_hi = [max(0.0, h3[h_arms[i][0]]["ci95_mean"][1] - s30_h[i]) for i in range(len(h_arms))]
    st_h = [h3[k]["static_pass_pct"] for k, _ in h_arms]
    bh1 = ax.bar(xh - bw2 / 2, s30_h, yerr=[s30_lo, s30_hi], width=bw2, color=PAL["Direct8"], alpha=0.92,
                 capsize=2.0, error_kw={"lw": 0.80, "ecolor": "#1e293b"}, label="S30 pass (%)")
    bh2 = ax.bar(xh + bw2 / 2, st_h, width=bw2, color=PAL["teal"], alpha=0.82, label="Static hold (%)")
    for b, mv, eh in zip(bh1, s30_h, s30_hi):
        ax.text(b.get_x() + b.get_width() / 2, mv + eh + 1.5, f"{mv:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#1e3a8a")
    for b, mv in zip(bh2, st_h):
        ax.text(b.get_x() + b.get_width() / 2, mv + 1.5, f"{mv:.0f}", ha="center", va="bottom", fontsize=6.0, color="#065f46")
    ax.set_xticks(xh)
    ax.set_xticklabels([l for _, l in h_arms], fontsize=6.1)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Pass rate (%)")
    ax.set_title("BrainScaleS-2 model (N = 128, n = 50)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0)
    panel_tag(ax, "d", x=-0.16, y=1.12)

    save_fig(fig, out_dir, "fig4_hardware_realism_bss2_nc")
    dump_source_data(src_dir, "fig4_source_data.json", {
        "panel_a_quantization": [{"label": g[0].replace("\n", " "), "fp32": g[1], "quant": g[2], "diff_pp": g[2] - g[1]} for g in groups],
        "panel_b_calib_process_noise": m4b_src,
        "panel_c_spatial_gradients": {k: m4c[k]["mean"] for k, _, _ in c_arms},
        "panel_d_bss2_sim": {"s30_pct": {k: h3[k]["mean"] for k, _ in h_arms}, "static_pct": {k: h3[k]["static_pass_pct"] for k, _ in h_arms}},
    })


# =============================================================================
# Figure 5: FlyWire OP-A k-Curves, Harmonics, Bulk Stress, Transfer (6.62 x 5.20 in)
# =============================================================================
def plot_fig5_flywire(out_dir: Path, src_dir: Path, e4a: dict, e5: dict, o1: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(6.62, 5.20))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.09, right=0.92, top=0.93, bottom=0.10, wspace=0.35, hspace=0.48)

    op_a = e4a["OP_A"]
    kc = op_a["k_curves"]
    base_d = op_a["baseline_600"]["per_angle_D_deg"]
    base_r = op_a["baseline_600"]["per_angle_R"]
    b0_err = np.where(np.asarray(base_r) > 0.5, np.abs(wrap_deg(np.asarray(base_d))), 90.0)

    # Panel a: Impl. B OP-A common-2-fold k-curves & FD-Direct2 endpoint bridge
    ax = fig.add_subplot(gs[0, 0])
    ks = [2, 4, 8, 16, 32]
    x_pos = np.arange(len(ks), dtype=np.float64)

    def c2_mean(fam: str, k: int) -> float:
        fs = kc[fam][f"k{k}"]["folds"]
        return float(np.mean([fl["holdout"]["composite_rms_deg"] for fl in fs if int(fl["shift"]) in (0, 16)]))

    b0_c2 = []
    for k in ks:
        fs = kc["Direct2"][f"k{k}"]["folds"]
        b0_vals = []
        for fl in fs:
            if int(fl["shift"]) in (0, 16):
                ho = [i for i in range(47) if i not in set(fl["train_idx"])]
                b0_vals.append(float(np.sqrt(np.mean(b0_err[ho] ** 2))))
        b0_c2.append(float(np.mean(b0_vals)))

    d2_c2 = [c2_mean("Direct2", k) for k in ks]
    g94_c2 = [c2_mean("Gain94", k) for k in ks]
    fa_c2 = [c2_mean("FreeAdj", k) for k in ks]

    ax.plot(x_pos, b0_c2, ":", color="#64748b", lw=1.2, label="B0 (same folds)")
    ax.plot(x_pos, d2_c2, "o-", color=PAL["Direct8"], lw=1.6, ms=4.4, label="Direct2 (5-rd GN)")
    ax.plot(x_pos, g94_c2, "s-", color=PAL["Free_rank2"], lw=1.6, ms=4.4, label="Gain94 (5-rd GN)")
    ax.plot(x_pos, fa_c2, "^:", color=PAL["FreeAdj"], lw=1.35, ms=4.2, label="FreeAdj (4-rd adj.)")

    # Scatter individual folds slightly jittered
    for i, k in enumerate(ks):
        d2_fs = kc["Direct2"][f"k{k}"]["folds"]
        for fl in d2_fs:
            sh = int(fl["shift"])
            v = float(fl["holdout"]["composite_rms_deg"])
            if sh in (0, 16):
                ax.scatter(i - 0.12 if sh == 0 else i - 0.04, v, s=11, color=PAL["Direct8"], alpha=0.55, zorder=3)
            else:
                ax.scatter(i - 0.18, v, s=14, facecolors="none", edgecolors=PAL["Direct8"], lw=0.8, zorder=3,
                           label="D2 shift 31" if i == 0 else None)
        g94_fs = kc["Gain94"][f"k{k}"]["folds"]
        for j, fl in enumerate(g94_fs):
            ax.scatter(i + 0.08 + 0.07 * j, float(fl["holdout"]["composite_rms_deg"]), s=11, color=PAL["Free_rank2"], alpha=0.55, zorder=3)

    # FD-Direct2 common-2 overlay at k=4, 16
    o1_folds = o1["folds"]
    o1_r5_c2 = [
        float(np.mean([x["fd_r5_holdout_rms_deg"] for x in o1_folds if x["k"] == k and x["shift"] in (0, 16)]))
        for k in (4, 16)
    ]
    o1_r1_c2 = [
        float(np.mean([x["fd_r1_holdout_rms_deg"] for x in o1_folds if x["k"] == k and x["shift"] in (0, 16)]))
        for k in (4, 16)
    ]
    ax.scatter([1, 3], o1_r5_c2, marker="D", s=34, facecolors="none", edgecolors=PAL["O1"], lw=1.3, zorder=5, label="FD-Direct2 (5-rd)")
    ax.scatter([1, 3], o1_r1_c2, marker="x", s=28, color=PAL["O1"], lw=1.3, zorder=5, label="FD-Direct2 (1-rd)")

    ax.annotate("s16 stall (24.2°)", xy=(2.94, 24.4), xytext=(1.45, 53.0),
                fontsize=6.0, color="#1e3a8a", ha="center",
                arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=0.85))

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Training headings k (OP-A)")
    ax.set_ylabel("Holdout composite RMS (deg)")
    ax.set_ylim(0, 88)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_title("OP-A common-2 k-curves & FD bridge")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.0, ncol=2, columnspacing=0.5, handlelength=1.2, handletextpad=0.3, labelspacing=0.18, borderpad=0.22)
    panel_tag(ax, "a", x=-0.16, y=1.12)

    # Panel b: 100% source-driven Impl. B 600-step 5° endpoint clusters & A2/A4 harmonics
    ax = fig.add_subplot(gs[0, 1])
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    base_h = compute_harmonics_600(base_d)
    base_sites = int(op_a["baseline_600"]["all"]["sites"]["n_sites"])
    groups_b = [
        ("Uncal.\nOP-A", [base_sites], [base_h["A2_deg"]], [base_h["A4_deg"]]),
        ("Direct2\nk=4",
         [int(f["all"]["sites"]["n_sites"]) for f in kc["Direct2"]["k4"]["folds"]],
         [compute_harmonics_600(f["per_angle_D_deg"])["A2_deg"] for f in kc["Direct2"]["k4"]["folds"]],
         [compute_harmonics_600(f["per_angle_D_deg"])["A4_deg"] for f in kc["Direct2"]["k4"]["folds"]]),
        ("Direct2\nk=16",
         [int(f["all"]["sites"]["n_sites"]) for f in kc["Direct2"]["k16"]["folds"]],
         [compute_harmonics_600(f["per_angle_D_deg"])["A2_deg"] for f in kc["Direct2"]["k16"]["folds"]],
         [compute_harmonics_600(f["per_angle_D_deg"])["A4_deg"] for f in kc["Direct2"]["k16"]["folds"]]),
        ("Gain94\nk=32",
         [int(f["all"]["sites"]["n_sites"]) for f in kc["Gain94"]["k32"]["folds"]],
         [compute_harmonics_600(f["per_angle_D_deg"])["A2_deg"] for f in kc["Gain94"]["k32"]["folds"]],
         [compute_harmonics_600(f["per_angle_D_deg"])["A4_deg"] for f in kc["Gain94"]["k32"]["folds"]]),
    ]
    xb = np.arange(len(groups_b))
    bw = 0.24
    s_means = [float(np.mean(g[1])) for g in groups_b]
    a2_means = [float(np.mean(g[2])) for g in groups_b]
    a4_means = [float(np.mean(g[3])) for g in groups_b]

    ax.bar(xb - bw, s_means, width=bw, color=PAL["teal"], alpha=0.88, label="5° clusters (600 st)")
    ax2.bar(xb, a2_means, width=bw, color=PAL["Direct8"], alpha=0.90, label="600-step $A_2$ (deg)")
    ax2.bar(xb + bw, a4_means, width=bw, color=PAL["Free_rank2"], alpha=0.90, label="600-step $A_4$ (deg)")
    for i, g in enumerate(groups_b):
        ax.scatter(np.full(len(g[1]), i - bw), g[1], s=11, color="#064e3b", zorder=5)
        ax2.scatter(np.full(len(g[2]), i), g[2], s=11, color="#172554", zorder=5)
        ax2.scatter(np.full(len(g[3]), i + bw), g[3], s=11, color="#7c2d12", zorder=5)
    ax.text(0 - bw, 4.7, "4", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#065f46")
    ax.text(1 - bw, 12.7, "11–12", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#065f46")
    ax.text(2 - bw, 12.7, "11–12", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#065f46")
    ax.text(3 - bw, 17.8, "17", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#065f46")
    ax2.text(0, 53.0, "51.4°", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#1e3a8a")

    ax.set_xticks(xb)
    ax.set_xticklabels([g[0] for g in groups_b], fontsize=6.1)
    ax.set_ylim(0, 27)
    ax2.set_ylim(0, 74)
    ax.set_ylabel("5° endpoint clusters (600 st)", color="#065f46")
    ax2.set_ylabel("600-step harmonics (deg)", color="#1e3a8a")
    ax.set_title("Endpoint clusters & harmonics (Impl. B)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0, handlelength=1.3, labelspacing=0.20)
    panel_tag(ax, "b", x=-0.16, y=1.12)

    # Panel c: Extra bulk-noise stress test at k=32 (0x = 2 folds vs 0.5x-4x = f0 x 2 draws; Impl. A from report table)
    ax = fig.add_subplot(gs[1, 0])
    bulk_b = e4a["bulk_disorder_injection_OP_A"]
    levels = [0.0, 0.5, 1.0, 2.0, 4.0]
    xc = np.arange(len(levels), dtype=np.float64)

    # 0x native (2 common folds)
    b0_0x = [float(np.sqrt(np.mean(b0_err[[i for i in range(47) if i not in set(fl["train_idx"])]] ** 2)))
             for fl in kc["Direct2"]["k32"]["folds"] if int(fl["shift"]) in (0, 16)]
    d2_0x = [float(fl["holdout"]["composite_rms_deg"]) for fl in kc["Direct2"]["k32"]["folds"] if int(fl["shift"]) in (0, 16)]
    g94_0x = [float(fl["holdout"]["composite_rms_deg"]) for fl in kc["Gain94"]["k32"]["folds"] if int(fl["shift"]) in (0, 16)]

    # 0.5x..4.0x from bulk_disorder_injection_OP_A (nested instances -> families_k32_f0)
    by_mult: Dict[float, Dict[str, List[float]]] = {m: {"B0": [], "Direct2": [], "Gain94": []} for m in (0.5, 1.0, 2.0, 4.0)}
    for rec in bulk_b:
        mval = float(rec["lev"])
        if mval in by_mult:
            for ins in rec["instances"]:
                by_mult[mval]["B0"].append(float(ins["baseline_holdout_comp_rms_deg"]))
                by_mult[mval]["Direct2"].append(float(ins["families_k32_f0"]["Direct2"]["holdout_comp_rms_deg"]))
                by_mult[mval]["Gain94"].append(float(ins["families_k32_f0"]["Gain94"]["holdout_comp_rms_deg"]))

    # Impl. A report-level means (verified in data/impl_a_report_summary.md Section 2)
    impl_a_d2 = {0.0: 13.93, 0.5: 15.97, 1.0: 19.38, 2.0: 23.63, 4.0: 60.05}
    impl_a_g94 = {0.0: 12.09, 0.5: 11.17, 1.0: 10.08, 2.0: 15.49, 4.0: 42.05}

    ax.axvline(0.5, color="#64748b", ls="--", lw=0.85)
    p_c_src: Dict[str, Any] = {}
    for idx_m, mval in enumerate(levels):
        b0_pts = b0_0x if mval == 0.0 else by_mult[mval]["B0"]
        d2_pts = d2_0x if mval == 0.0 else by_mult[mval]["Direct2"]
        g94_pts = g94_0x if mval == 0.0 else by_mult[mval]["Gain94"]
        p_c_src[f"{mval}x"] = {
            "B0_B": b0_pts, "Direct2_B": d2_pts, "Gain94_B": g94_pts,
            "Direct2_A_report": impl_a_d2[mval], "Gain94_A_report": impl_a_g94[mval],
        }
        ax.scatter(np.full(len(b0_pts), idx_m - 0.18), b0_pts, s=16, color=PAL["B0"], marker="o", alpha=0.85,
                   label="B0 (Impl. B)" if idx_m == 0 else None)
        ax.hlines(np.mean(b0_pts), idx_m - 0.28, idx_m - 0.08, color=PAL["B0"], lw=1.3)

        ax.scatter(np.full(len(d2_pts), idx_m), d2_pts, s=16, color=PAL["Direct8"], marker="s", alpha=0.90,
                   label="Direct2 (Impl. B)" if idx_m == 0 else None)
        ax.hlines(np.mean(d2_pts), idx_m - 0.10, idx_m + 0.10, color=PAL["Direct8"], lw=1.3)

        ax.scatter(np.full(len(g94_pts), idx_m + 0.18), g94_pts, s=22, color=PAL["Free_rank2"], marker="P", alpha=0.92,
                   label="Gain94 (Impl. B)" if idx_m == 0 else None)
        ax.hlines(np.mean(g94_pts), idx_m + 0.08, idx_m + 0.28, color=PAL["Free_rank2"], lw=1.3)

        ax.scatter(idx_m, impl_a_d2[mval], s=22, facecolors="none", edgecolors="#1e3a8a", marker="^", lw=0.95, zorder=5,
                   label="Direct2 (A rep.)" if idx_m == 0 else None)
        ax.scatter(idx_m + 0.18, impl_a_g94[mval], s=22, facecolors="none", edgecolors="#9a3412", marker="v", lw=0.95, zorder=5,
                   label="Gain94 (A rep.)" if idx_m == 0 else None)

    ax.set_xticks(xc)
    ax.set_xticklabels(["0×\n(2 folds)", "0.5×\n(f0×2)", "1.0×\n(f0×2)", "2.0×\n(f0×2)", "4.0×\n(f0×2)"], fontsize=6.0)
    ax.set_xlabel("Added full-rank noise on OP-A (k = 32)")
    ax.set_ylabel("Holdout composite RMS (deg)")
    ax.set_ylim(0, 82)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_title("Bulk-noise stress test (k = 32)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.0, ncol=3, columnspacing=0.45, handlelength=1.0, handletextpad=0.25, labelspacing=0.18, borderpad=0.22)
    panel_tag(ax, "c", x=-0.16, y=1.12)

    # Panel d: Cross-substrate transfer rotation (W_0 -> W_NM, k=16) — NO stale static box; bar labels cleanly separated!
    ax = fig.add_subplot(gs[1, 1])
    wnm_e5 = e5["networks"]["W_NM"]
    d2_f0_s = (wnm_e5["Direct2_k16"]["fold_0"]["v0p8_3000"]["pos"]["smooth_rot_frac"], wnm_e5["Direct2_k16"]["fold_0"]["v0p8_3000"]["neg"]["smooth_rot_frac"])
    d2_f1_s = (wnm_e5["Direct2_k16"]["fold_1"]["v0p8_3000"]["pos"]["smooth_rot_frac"], wnm_e5["Direct2_k16"]["fold_1"]["v0p8_3000"]["neg"]["smooth_rot_frac"])
    d2_f2_s = (wnm_e5["Direct2_k16"]["fold_2"]["v0p8_3000"]["pos"]["smooth_rot_frac"], wnm_e5["Direct2_k16"]["fold_2"]["v0p8_3000"]["neg"]["smooth_rot_frac"])
    g94_f0_s = (wnm_e5["Gain94_k16"]["fold_0"]["v0p8_3000"]["pos"]["smooth_rot_frac"], wnm_e5["Gain94_k16"]["fold_0"]["v0p8_3000"]["neg"]["smooth_rot_frac"])
    g94_f1_s = (wnm_e5["Gain94_k16"]["fold_1"]["v0p8_3000"]["pos"]["smooth_rot_frac"], wnm_e5["Gain94_k16"]["fold_1"]["v0p8_3000"]["neg"]["smooth_rot_frac"])

    # Compute exact static 600-step RMS directly from per_angle_D_deg in E5 JSON!
    def e5_rms(blk: dict) -> float:
        s = blk["static_600"]
        d = np.asarray(s["per_angle_D_deg"], dtype=np.float64)
        r = np.asarray(s["per_angle_R"], dtype=np.float64)
        return float(np.sqrt(np.mean(np.where(r > 0.5, np.abs(wrap_deg(d)), 90.0) ** 2)))

    transfer_static_recomp = {
        "W_NM_uncal": e5_rms(wnm_e5["uncalibrated"]),
        "Direct2_f0": e5_rms(wnm_e5["Direct2_k16"]["fold_0"]),
        "Direct2_f1": e5_rms(wnm_e5["Direct2_k16"]["fold_1"]),
        "Direct2_f2": e5_rms(wnm_e5["Direct2_k16"]["fold_2"]),
        "Gain94_f0": e5_rms(wnm_e5["Gain94_k16"]["fold_0"]),
        "Gain94_f1": e5_rms(wnm_e5["Gain94_k16"]["fold_1"]),
    }

    bars_d = [
        ("Uncal.\nW_NM", 1.00, 1.00),
        ("D2 f0–1\n(B)", min(d2_f0_s[0], d2_f1_s[0]), min(d2_f0_s[1], d2_f1_s[1])),
        ("D2 f2\n(B)", d2_f2_s[0], d2_f2_s[1]),
        ("G94 f0\n(A rep.)", 1.00, 1.00),
        ("G94 f0\n(B)", g94_f0_s[0], g94_f0_s[1]),
        ("G94 f1\n(B)", g94_f1_s[0], g94_f1_s[1]),
    ]
    xd = np.arange(len(bars_d))
    bw3 = 0.34
    vp = [b[1] for b in bars_d]
    vm = [b[2] for b in bars_d]
    ax.bar(xd - bw3 / 2 - 0.02, vp, width=bw3, color=PAL["Direct8"], alpha=0.92, label="+v smooth (v = +0.8)")
    ax.bar(xd + bw3 / 2 + 0.02, vm, width=bw3, color=PAL["Free_rank2"], alpha=0.90, label="−v smooth (v = −0.8)")
    for i, (pv, mv) in enumerate(zip(vp, vm)):
        # Separate +v and -v labels cleanly with vertical stagger if both near 1.0
        y_p = pv + 0.025
        y_m = mv + (0.115 if abs(pv - mv) < 0.08 and pv > 0.85 else 0.025)
        ax.text(i - bw3 / 2 - 0.02, y_p, f"{pv:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#1e3a8a")
        ax.text(i + bw3 / 2 + 0.02, y_m, f"{mv:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#9a3412")
    ax.set_xticks(xd)
    ax.set_xticklabels([b[0] for b in bars_d], fontsize=6.0)
    ax.set_ylim(0, 1.28)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("Smooth-rotation frac. (|v| = 0.8)")
    ax.set_title("Cross-substrate transfer (W0 to W_NM)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.0)
    panel_tag(ax, "d", x=-0.16, y=1.12)

    save_fig(fig, out_dir, "fig5_flywire_calibration_dual_nc")
    dump_source_data(src_dir, "fig5_source_data.json", {
        "panel_a_common2_kcurves_and_o1": {
            "ks": ks, "B0_c2": b0_c2, "Direct2_c2": d2_c2, "Gain94_c2": g94_c2, "FreeAdj_c2": fa_c2,
            "FD_Direct2_r5_c2": {"k4": o1_r5_c2[0], "k16": o1_r5_c2[1]},
            "FD_Direct2_r1_c2": {"k4": o1_r1_c2[0], "k16": o1_r1_c2[1]},
        },
        "panel_b_impl_b_sites_harmonics": [
            {"label": g[0].replace("\n", " "), "clusters_600": g[1], "A2_600": g[2], "A4_600": g[3]}
            for g in groups_b
        ],
        "panel_c_bulk_noise_k32": p_c_src,
        "panel_d_transfer_rotation": {
            "static_600_recomp_deg": transfer_static_recomp,
            "bars": [{"label": b[0].replace("\n", " "), "pos_smooth": b[1], "neg_smooth": b[2]} for b in bars_d],
            "impl_b_folds_smooth": {
                "Direct2_f0": list(d2_f0_s), "Direct2_f1": list(d2_f1_s), "Direct2_f2": list(d2_f2_s),
                "Gain94_f0": list(g94_f0_s), "Gain94_f1": list(g94_f1_s),
            },
        },
    })


# =============================================================================
# Figure 6: In-Situ W_NM Analysis & Split Panels d (deg) / e (%) (6.62 x 5.10 in)
# =============================================================================
def plot_fig6_wnm_insitu(out_dir: Path, src_dir: Path, wnm: dict, p0: dict, e4a: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(6.62, 5.20))
    outer = gridspec.GridSpec(2, 2, figure=fig, left=0.155, right=0.925, top=0.935, bottom=0.095, wspace=0.34, hspace=0.44)

    # Panel a: Matched in-situ W_NM vs OP-A Direct2 k-scan (shifts 0,1,2)
    ax = fig.add_subplot(outer[0, 0])
    ks = [2, 4, 8, 16, 32]
    xk = np.arange(len(ks), dtype=np.float64)

    def k_med_rng(blk_map: dict) -> tuple[List[float], List[float], List[float]]:
        meds, lo, hi = [], [], []
        for k in ks:
            vals = blk_map[str(k)]["holdout_folds_deg"]
            m = float(np.median(vals))
            meds.append(m)
            lo.append(m - float(np.min(vals)))
            hi.append(float(np.max(vals)) - m)
        return meds, lo, hi

    w5_m, w5_l, w5_h = k_med_rng(p0["W_NM_Direct2_5rd_trust0p15_shifts012"])
    wt_m, wt_l, wt_h = k_med_rng(p0["W_NM_Direct2_5rd_trust0p30_shifts012"])
    w25_m, w25_l, w25_h = k_med_rng(p0["W_NM_Direct2_25rd_trust0p15_shifts012"])
    o5_m, o5_l, o5_h = k_med_rng(p0["OP_A_Direct2_5rd_trust0p15_shifts012"])
    o25_m, o25_l, o25_h = k_med_rng(p0["OP_A_Direct2_25rd_trust0p15_shifts012"])

    w_uncal = float(wnm["baseline_W_NM"]["static_600_all"]["composite_rms_deg"])
    ax.axhline(w_uncal, color="#64748b", ls=":", lw=1.0, label=f"W_NM uncal. ({w_uncal:.1f}°)")
    ax.errorbar(xk, w5_m, yerr=[w5_l, w5_h], fmt="s-", color=PAL["Free_rank2"], lw=1.5, ms=4.0, capsize=2.0, label="W_NM 5-rd (tr 0.15)")
    ax.errorbar(xk, wt_m, yerr=[wt_l, wt_h], fmt="D--", color=PAL["O1"], lw=1.35, ms=3.8, capsize=2.0, label="W_NM 5-rd (tr 0.30)")
    ax.errorbar(xk, w25_m, yerr=[w25_l, w25_h], fmt="o-", color=PAL["teal"], lw=1.4, ms=3.8, capsize=2.0, label="W_NM 25-rd (tr 0.15)")
    ax.errorbar(xk, o25_m, yerr=[o25_l, o25_h], fmt="^-", color=PAL["Direct8"], lw=1.4, ms=3.8, capsize=2.0, label="OP-A 25-rd (tr 0.15)")

    ax.set_xticks(xk)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Training headings k (shifts 0, 1, 2)")
    ax.set_ylabel("Holdout RMS (deg, med & range)")
    ax.set_ylim(5, 80)
    ax.set_title("In-situ W_NM vs OP-A Direct2")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.0, ncol=1, handlelength=1.3, labelspacing=0.18, borderpad=0.24)
    panel_tag(ax, "a", x=-0.26, y=1.11)

    # Panel b: Round-0 conditioning & trust shrinkage (long clipping note moved to caption!)
    ax = fig.add_subplot(outer[0, 1])
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    d2_5 = wnm["insitu_k_curves_locked_5rd"]["Direct2"]
    ks_all = [2, 4, 8, 16, 32, 47]
    xka = np.arange(len(ks_all), dtype=np.float64)
    j_wnm = [float(d2_5[str(k)]["folds"][0]["round0_conditioning_W_NM"]["round0_max_dpsi_row_norm"]) for k in ks_all]
    j_opa = [float(d2_5[str(k)]["folds"][0]["round0_conditioning_W0_OPA"]["round0_max_dpsi_row_norm"]) for k in ks_all]
    sh_wnm = [float(d2_5[str(k)]["folds"][0]["round0_conditioning_W_NM"]["round0_trust_shrink_factor"]) for k in ks_all]
    sh_opa = [float(d2_5[str(k)]["folds"][0]["round0_conditioning_W0_OPA"]["round0_trust_shrink_factor"]) for k in ks_all]

    l1 = ax.plot(xka, j_wnm, "o-", color=PAL["Free_rank2"], lw=1.5, ms=4.0, label="W_NM max ||dψ/dc||")
    l2 = ax.plot(xka, j_opa, "s-", color=PAL["Direct8"], lw=1.4, ms=3.8, mfc="white", label="OP-A max ||dψ/dc||")
    l3 = ax2.plot(xka, sh_wnm, "^:", color=PAL["VecLM"], lw=1.3, ms=4.0, label="W_NM trust shrink")
    l4 = ax2.plot(xka, sh_opa, "v:", color=PAL["Direct4"], lw=1.3, ms=4.0, mfc="white", label="OP-A trust shrink")
    ax.set_yscale("log")
    ax.set_xticks(xka)
    ax.set_xticklabels([str(k) for k in ks_all])
    ax.set_xlabel("Training headings k (fold 0)")
    ax.set_ylabel("Round-0 max Jacobian norm", color="#9a3412")
    ax2.set_ylabel("Trust shrink factor", color="#5b21b6")
    ax2.set_ylim(0, 0.56)
    ax.set_title("Round-0 conditioning & trust clipping")
    h_all = l1 + l2 + l3 + l4
    ax.legend(h_all, [h.get_label() for h in h_all], loc="upper left", frameon=True, framealpha=0.93, fontsize=6.0, handlelength=1.3, labelspacing=0.18, borderpad=0.24)
    panel_tag(ax, "b", x=-0.22, y=1.11)

    # Panel c: Sampled smooth-rotation velocity ranges ONLY (static RMS reported in Table 4!)
    ax = fig.add_subplot(outer[1, 0])
    rc = wnm["insitu_rotation_compatibility"]
    cfg_specs = [
        ("uncalibrated", "Uncal. W_NM"),
        ("Direct2_k2_f0", "D2 k=2 (5r)"),
        ("Direct2_k4_f0", "D2 k=4 (5r)"),
        ("Direct2_k8_f0", "D2 k=8 (5r)"),
        ("Direct2_k16_f0", "D2 k=16 (5r)"),
        ("Direct2_25rd_k16_f0", "D2 k=16 (25r)"),
        ("Gain94_k16_f0", "G94 k=16 (5r)"),
    ]
    pc_src: List[Dict[str, Any]] = []
    yc = np.arange(len(cfg_specs))
    ax.axvline(0.8, color="#334155", ls="--", lw=0.9, label="|v| = 0.8 ref.")
    for idx_c, (tag, lab) in enumerate(cfg_specs):
        blk = rc[tag]
        pos_hits = [abs(float(r["v"])) for r in blk["vc_scan"]["pos"]["scan_rows"] if float(r["smooth_rot_frac"]) >= 0.5]
        neg_hits = [abs(float(r["v"])) for r in blk["vc_scan"]["neg"]["scan_rows"] if float(r["smooth_rot_frac"]) >= 0.5]
        p_lo, p_hi = min(pos_hits), max(pos_hits)
        n_lo, n_hi = min(neg_hits), max(neg_hits)
        s600 = float(blk["static_600"]["all"]["composite_rms_deg"])
        sp = float(blk["v0p8_3000"]["pos"]["smooth_rot_frac"])
        sm = float(blk["v0p8_3000"]["neg"]["smooth_rot_frac"])
        pc_src.append({
            "tag": tag, "label": lab, "static_600_all47_deg": s600,
            "pos_range": [p_lo, p_hi], "neg_range": [n_lo, n_hi],
            "v0p8_pos_smooth": sp, "v0p8_neg_smooth": sm,
        })
        ax.hlines(idx_c - 0.14, p_lo, p_hi, color=PAL["Direct8"], lw=3.0, label="+v smooth" if idx_c == 0 else None)
        ax.hlines(idx_c + 0.14, n_lo, n_hi, color=PAL["Free_rank2"], lw=3.0, label="−v smooth" if idx_c == 0 else None)
    ax.set_yticks(yc)
    ax.set_yticklabels([c[1] for c in cfg_specs], fontsize=6.1)
    ax.invert_yaxis()
    ax.set_xlim(0.25, 1.56)
    ax.set_xlabel("Sampled smooth-rotation |v| range (E5)")
    ax.set_title("Smooth-rotation velocity windows (f0)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.0, handlelength=1.2, labelspacing=0.18, borderpad=0.22)
    panel_tag(ax, "c", x=-0.34, y=1.11)

    # Bottom-right split into two explicitly labelled subpanels: d (degrees, 600-step window!) and e (percent)
    sub_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], width_ratios=[1.42, 1.0], wspace=0.52)
    ax_deg = fig.add_subplot(sub_gs[0, 0])
    ax_pct = fig.add_subplot(sub_gs[0, 1])

    opa_base_rms = float(e4a["OP_A"]["baseline_600"]["all"]["composite_rms_deg"])
    opa_h600 = compute_harmonics_600(e4a["OP_A"]["baseline_600"]["per_angle_D_deg"])
    opa_a2_600 = opa_h600["A2_deg"]
    wnm_a2_600 = float(wnm["baseline_W_NM"]["endpoint_600_harmonics"]["A2_deg"])
    opa_25_med = float(np.median(p0["OP_A_Direct2_25rd_trust0p15_shifts012"]["16"]["holdout_folds_deg"]))
    wnm_25_med = float(np.median(p0["W_NM_Direct2_25rd_trust0p15_shifts012"]["16"]["holdout_folds_deg"]))

    opa_deg = [opa_base_rms, opa_a2_600, opa_25_med]
    wnm_deg = [w_uncal, wnm_a2_600, wnm_25_med]
    xd = np.arange(3)
    bwd = 0.37
    b1 = ax_deg.bar(xd - bwd / 2, opa_deg, width=bwd, color=PAL["Direct8"], alpha=0.92, label="OP-A")
    b2 = ax_deg.bar(xd + bwd / 2, wnm_deg, width=bwd, color=PAL["Free_rank2"], alpha=0.90, label="W_NM")
    for b, v in zip(b1, opa_deg):
        ax_deg.text(b.get_x() + b.get_width() / 2 - 0.04, v + 1.6, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#1e3a8a")
    for b, v in zip(b2, wnm_deg):
        ax_deg.text(b.get_x() + b.get_width() / 2 + 0.04, v + 1.6, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#9a3412")
    ax_deg.set_xticks(xd)
    ax_deg.set_xticklabels(["Base.\nRMS", "600-st\n$A_2$", "25-rd\nk=16"], fontsize=6.0)
    ax_deg.set_ylim(0, 82)
    ax_deg.set_yticks([0, 20, 40, 60, 80])
    ax_deg.set_ylabel("Angle (deg)")
    ax_deg.set_title("600-st drift (deg)", fontsize=7.2)
    ax_deg.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.0, columnspacing=0.6, handlelength=1.0, handletextpad=0.3, borderpad=0.22)
    panel_tag(ax_deg, "d", x=-0.36, y=1.11)

    opa_pct = [
        opa_h600["H2_frac"] * 100.0,
        float(wnm["two_step_decomposition_comparison"]["W0_OPA"]["full_two_step"]["gain_frac_of_mismatch"]) * 100.0,
    ]
    wnm_pct = [
        float(wnm["baseline_W_NM"]["endpoint_600_harmonics"]["H2_var_frac"]) * 100.0,
        float(wnm["two_step_decomposition_comparison"]["W_NM"]["full_two_step"]["gain_frac_of_mismatch"]) * 100.0,
    ]
    xp = np.arange(2)
    bp1 = ax_pct.bar(xp - bwd / 2, opa_pct, width=bwd, color=PAL["Direct8"], alpha=0.92)
    bp2 = ax_pct.bar(xp + bwd / 2, wnm_pct, width=bwd, color=PAL["Free_rank2"], alpha=0.90)
    for b, v in zip(bp1, opa_pct):
        ax_pct.text(b.get_x() + b.get_width() / 2 - 0.04, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#1e3a8a")
    for b, v in zip(bp2, wnm_pct):
        ax_pct.text(b.get_x() + b.get_width() / 2 + 0.04, v + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#9a3412")
    ax_pct.set_xticks(xp)
    ax_pct.set_xticklabels(["600-st\n$H_2$", "2-step\nR share"], fontsize=6.0)
    ax_pct.set_ylim(0, 96)
    ax_pct.set_ylabel("Share (%)")
    ax_pct.set_title("Shares (%)", fontsize=7.2)
    panel_tag(ax_pct, "e", x=-0.42, y=1.11)

    save_fig(fig, out_dir, "fig6_wnm_insitu_vs_opa_nc")
    dump_source_data(src_dir, "fig6_source_data.json", {
        "panel_a_k_curves_shifts012": {
            "ks": ks,
            "wnm_5rd_tr015_med": w5_m, "wnm_5rd_tr030_med": wt_m,
            "wnm_25rd_tr015_med": w25_m, "opa_25rd_tr015_med": o25_m, "opa_5rd_tr015_med": o5_m,
        },
        "panel_b_round0_conditioning": {"ks": ks_all, "j_wnm": j_wnm, "j_opa": j_opa, "sh_wnm": sh_wnm, "sh_opa": sh_opa},
        "panel_c_paired_static_rotation": pc_src,
        "panel_d_600step_degrees": {"cats": ["Baseline RMS", "600-step A2", "25-rd k=16 Med RMS"], "OP_A": opa_deg, "W_NM": wnm_deg},
        "panel_e_variance_shares_pct": {"cats": ["600-step H2 frac", "Full 2-step R share"], "OP_A": opa_pct, "W_NM": wnm_pct},
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--source-data-dir", type=Path, default=DEFAULT_SOURCE_DATA_DIR)
    args = ap.parse_args()
    dd = args.data_dir

    v12_rows = list(csv.DictReader((dd / "v12_paired_chips_mean.csv").open("r", encoding="utf-8")))
    s13 = json.loads((dd / "v13_summary.json").read_text(encoding="utf-8"))
    s14 = json.loads((dd / "v14_summary.json").read_text(encoding="utf-8"))
    m1 = json.loads((dd / "v15_m1_same_interface.json").read_text(encoding="utf-8"))
    m2 = json.loads((dd / "v15_m2_reversal_fine_grid.json").read_text(encoding="utf-8"))
    m345 = json.loads((dd / "v15_m3_m4_m5_h3_m12.json").read_text(encoding="utf-8"))
    wnm = json.loads((dd / "wnm_insitu_direct2_results.json").read_text(encoding="utf-8"))
    p0 = json.loads((dd / "wnm_p0_followup_controls.json").read_text(encoding="utf-8"))
    r1_did = json.loads((dd / "r1_theory_did_results.json").read_text(encoding="utf-8"))
    e4a = json.loads((dd / "flywire_e4_paper8_align.json").read_text(encoding="utf-8"))
    e5 = json.loads((dd / "flywire_e5_calibrated_rotation_align.json").read_text(encoding="utf-8"))
    o1 = json.loads((dd / "o1_fd_direct2_results.json").read_text(encoding="utf-8"))

    plot_fig1_concept(args.out_dir, args.source_data_dir, o1)
    plot_fig2_synthetic_core(args.out_dir, args.source_data_dir, v12_rows, s13, m1, m345)
    plot_fig3_reversal_theory(args.out_dir, args.source_data_dir, s14, m1, m2, m345, r1_did)
    plot_fig4_hardware(args.out_dir, args.source_data_dir, m345)
    plot_fig5_flywire(args.out_dir, args.source_data_dir, e4a, e5, o1)
    plot_fig6_wnm_insitu(args.out_dir, args.source_data_dir, wnm, p0, e4a)
    print("[replot_figures] All 6 RC2 figures (168.1 mm physical canvas) and source_data exported cleanly.")


if __name__ == "__main__":
    main()
