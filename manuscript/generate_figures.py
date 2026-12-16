#!/usr/bin/env python3
"""Generate all 6 publication-quality vector figures (PDF + 300 DPI PNG) for Paper 8 V3.

Strictly read-only on v1_2/, v1_3/, v1_4/, v1_5/ and strictly MLX-free so every figure
can be rebuilt offline on any standard CPU Python environment.

Figures:
  - Fig 1: Conceptual design-space decision map (M6(d))
  - Fig 2: Exp 1 — Subspace prior, same-interface decomposition (M1), readout noise, negative risk
  - Fig 3: Exp 2 — Odd-symmetry breaking (split dual-axis per m10, Prop 2 A1 scaling), bias gains
  - Fig 4: Exp 3 — Full-rank reversal + same-interface overlay (M1), clean 4-arm A4 lines (m11),
                   and fine-grid g*(N, B) prediction test (M2)
  - Fig 5: Exp 4 — Toward hardware realism (M4a 8-bit readout, M4b process noise & repeat averaging,
                   M4c spatial gradients, M4d 6-bit bypass) & BrainScaleS-2 N=128 baseline (H3)
  - Fig 6: Exp 5 — Finite-N scaling (n_chip=30, N=100..2000, RowCol & Pure Bulk 1A, M5),
                   Theorem 1 error-bound scaling (M3b/m5), and B2@N=1000 chip-6 diagnosis (m12)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

MS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MS_DIR.parent

PALETTE = {
    "B0": "#64748b",
    "Direct4": "#0ea5e9",
    "Direct8": "#0072B2",
    "Direct8_iter2": "#1e3a8a",
    "Direct8+bias": "#0891b2",
    "B1": "#0f766e",
    "B1_sym2": "#009E73",
    "B1_sym2+bias": "#15803d",
    "B1+": "#065f46",
    "R_plane": "#94a3b8",
    "M_rank1": "#a16207",
    "B2": "#E69F00",
    "B3": "#c2410c",
    "Free_rank2": "#D55E00",
    "VecLM": "#7c3aed",
    "VecFree": "#991b1b",
    "slate": "#334155",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "stixsans",
            "font.size": 8.8,
            "axes.titlesize": 9.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=260)
    plt.close(fig)
    print(f"[FigGen V3] Saved {stem}.pdf & .png")


def panel_tag(ax: plt.Axes, tag: str, x: float = -0.14, y: float = 1.09) -> None:
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top", ha="left", color="#0f172a")


# =============================================================================
# Figure 1: Conceptual Calibration Design-Space Map (M6(d))
# =============================================================================
def plot_fig1_concept(out_dir: Path) -> None:
    setup_style()
    fig = plt.figure(figsize=(8.4, 3.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.08], wspace=0.29, left=0.02, right=0.985, top=0.88, bottom=0.09)

    fig.text(0.02, 0.945, "(a) Black-box calibration interface", fontsize=9.5, fontweight="bold", color="#0f172a")
    fig.text(0.37, 0.945, "(b) Calibration decision map: mismatch regime vs. bypass", fontsize=9.5, fontweight="bold", color="#0f172a")

    # Panel (a)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-1.72, 1.72)
    ax.set_ylim(-2.00, 1.56)
    ax.set_aspect("equal")
    ax.axis("off")

    th_fine = np.linspace(0, 2 * np.pi, 300)
    R = 0.94
    ax.plot(R * np.cos(th_fine), R * np.sin(th_fine), color="#7F8C8D", lw=1.25, ls="--", zorder=1)
    R_dist = R * (1.0 + 0.08 * np.cos(2 * th_fine - 0.5))
    ax.plot(R_dist * np.cos(th_fine), R_dist * np.sin(th_fine), color="#C0392B", lw=1.05, alpha=0.45, zorder=1)

    for th in np.arange(8) * (np.pi / 4.0):
        x0, y0 = R * np.cos(th), R * np.sin(th)
        dpsi = 0.24 * np.sin(2.0 * th - 0.5)
        x1, y1 = R * np.cos(th + dpsi), R * np.sin(th + dpsi)
        ax.scatter([x0], [y0], s=26, color="#0072B2", edgecolor="white", lw=0.6, zorder=4)
        if abs(dpsi) > 0.05:
            ax.add_patch(FancyArrowPatch(
                (x0, y0), (x1, y1),
                arrowstyle="-|>,head_length=3.5,head_width=2.0",
                color="#C0392B", lw=1.2, zorder=5,
                connectionstyle=f"arc3,rad={0.12 if dpsi > 0 else -0.12}",
            ))

    ax.text(0.0, 0.21, "Latent plane", ha="center", va="center", fontsize=7.5, color="#334155", fontweight="bold")
    ax.text(0.0, -0.05, r"$z_t = (1/N)\,M^\top x_t$", ha="center", va="center", fontsize=7.5, color="#1e293b")
    ax.text(0.0, -0.32, r"$8$ probes $\theta_k = k\pi/4$", ha="center", va="center", fontsize=6.9, color="#0072B2")
    ax.annotate(
        r"Drift $D(\theta_k)$",
        xy=(R * np.cos(np.pi / 4 + 0.12), R * np.sin(np.pi / 4 + 0.12)),
        xytext=(0.82, 1.30), fontsize=7.2, color="#C0392B", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.85), ha="center",
    )
    ax.text(
        -1.66, 1.44, "Known basis $M$\nNo $W_{\\mathrm{hw}}$ read\nNo backprop",
        fontsize=6.6, color="#1e293b", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1", lw=0.75),
    )

    ax.add_patch(FancyBboxPatch((-1.66, -1.88), 1.50, 0.56, boxstyle="round,pad=0.05", fc="#fef2f2", ec="#b91c1c", lw=0.9))
    ax.add_patch(FancyBboxPatch((0.16, -1.88), 1.50, 0.56, boxstyle="round,pad=0.05", fc="#eff6ff", ec="#0072B2", lw=0.9))
    ax.text(-0.91, -1.60, "Frozen analog core\n$W_{\\mathrm{hw}}$ (mismatched)", ha="center", va="center", fontsize=6.6, color="#7f1d1d", fontweight="bold")
    ax.text(0.91, -1.60, "Digital bypass\n$\\Delta W,\\; b$ (calibrated)", ha="center", va="center", fontsize=6.6, color="#1e3a8a", fontweight="bold")
    ax.text(0.0, -1.60, "+", ha="center", va="center", fontsize=11, fontweight="bold", color="#334155")

    # Panel (b)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0.0, 3.16)
    ax2.set_ylim(0.0, 3.60)

    col_specs = [
        (0.04, 0.98, "#eff6ff", "#93c5fd", "1. Structured Row/Col\n($\\phi_0=\\tanh$, $g_{\\mathrm{bulk}}=0$)", "Exact parity ($A_1=A_3=0$)\n$A_2$ dominates ($E_2\\approx 87$–$90\\%$)"),
        (1.09, 0.98, "#fefce8", "#fde047", "2. Odd-Sym. Breaking\n($\\lambda>0$ / CADC offset)", "$\\bar{\\phi}>0 \\Rightarrow A_1$ bias drift\n4-angle shortcut breaks"),
        (2.14, 0.98, "#fef2f2", "#fca5a5", "3. Full-Rank Disorder\n($g_{\\mathrm{bulk}} \\geq g^*(N,B)$)", "$\\mathrm{span}(M)^\\perp \\!\\to\\! \\mathrm{span}(M)$\n$A_4$ rises; $M$-plane stalls"),
    ]
    for x0, w, fc, ec, title, desc in col_specs:
        ax2.add_patch(FancyBboxPatch((x0, 0.08), w, 3.44, boxstyle="round,pad=0.03", fc=fc, ec=ec, lw=0.9, alpha=0.58, zorder=1))
        ax2.text(x0 + w / 2, 3.45, title, ha="center", va="top", fontsize=7.2, fontweight="bold", color="#0f172a", zorder=3)
        ax2.text(x0 + w / 2, 0.14, desc, ha="center", va="bottom", fontsize=6.2, color="#334155", zorder=3)

    cards = [
        (0, 0.62, "2p Ring-Plane (Direct8)", r"$\Delta W = (1/N)\,MCM^\top$", "8 obs: 89.5% vs 1.6k SPSA 90.4%\nDirect8_iter2 (16 obs): 91.0%", "#0072B2"),
        (1, 1.44, "4p + Bias (Direct8+bias)", r"$\Delta W = (1/N)\,MCM^\top,\; b=Md$", "Cancels $A_1$: +15–17 pp ($\\lambda=0.25$)\nBSS-2 $N=128$: +39.6 pp vs D8", "#a16207"),
        (2, 2.26, "Free-Basis Rank-2", r"$\Delta W = (1/N)\,UV^\top$ ($4N\!-\!4$ dof)", "Regime reversal (+21–36 pp\nat $g_{\\mathrm{bulk}}=0.5$–$0.8$, 6.4k traj)", "#991b1b"),
    ]
    boxes = []
    for c_idx, yb, title, formula, detail, ec in cards:
        x0 = col_specs[c_idx][0] + 0.05
        w = col_specs[c_idx][1] - 0.10
        h = 0.72
        ax2.add_patch(FancyBboxPatch((x0, yb), w, h, boxstyle="round,pad=0.03", fc="#ffffff", ec=ec, lw=1.35, zorder=4))
        ax2.text(x0 + w / 2, yb + h - 0.06, title, ha="center", va="top", fontsize=6.7, fontweight="bold", color=ec, zorder=5)
        ax2.text(x0 + w / 2, yb + 0.39, formula, ha="center", va="center", fontsize=6.1, color="#0f172a", zorder=5)
        ax2.text(x0 + w / 2, yb + 0.06, detail, ha="center", va="bottom", fontsize=5.75, color="#334155", zorder=5)
        boxes.append((x0, yb, w, h))

    for i in range(2):
        x0, y0, w0, h0 = boxes[i]
        x1, y1, w1, h1 = boxes[i + 1]
        ax2.add_patch(FancyArrowPatch(
            (x0 + w0 + 0.025, y0 + h0 * 0.72),
            (x1 - 0.025, y1 + h1 * 0.28),
            arrowstyle="-|>,head_length=4.5,head_width=3.0",
            color="#1e293b", lw=1.3, connectionstyle="arc3,rad=-0.08", zorder=6,
        ))

    ax2.text(col_specs[0][0] + 0.49, 2.62, "High-dim SPSA\nno gain at $g_{\\mathrm{bulk}}=0$\n(budget overhead)", ha="center", va="center", fontsize=6.2, color="#64748b", style="italic", zorder=3)
    ax2.text(col_specs[2][0] + 0.49, 0.98, "2p fixed-basis stalls\n($\\leq 43\\%$ at $g_{\\mathrm{bulk}}\\geq 0.5$)\n(subspace bottleneck)", ha="center", va="center", fontsize=6.2, color="#991b1b", style="italic", zorder=3)

    ax2.set_xticks([])
    ax2.set_yticks([0.98, 1.80, 2.62])
    ax2.set_yticklabels(["2 params\n(8–16 obs)", "4 params\n(8 obs)", "$4N\\!-\\!4$ dof\n(6,400 traj)"], fontsize=7.0, fontweight="bold", color="#1e293b")
    ax2.tick_params(axis="y", length=0, pad=3)
    ax2.set_xlabel("Dominant Mismatch & Symmetry Regime (Simulated Quantized Ring)", fontsize=7.8, fontweight="bold", labelpad=4, color="#1e293b")
    for sp in ("top", "right", "bottom", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.grid(False)

    save_fig(fig, out_dir, "fig1_concept_decision_map_v3")


# =============================================================================
# Figure 2: Exp 1 — Subspace Prior, Same-Interface Decomposition (M1), Noise, Risk
# =============================================================================
def plot_fig2_exp1(out_dir: Path, v12_rows: List[dict], s13: dict, risk_rows: List[dict], m1: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(12.2, 7.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.40, hspace=0.38)

    # Panel (a): v1.2 Subspace Prior (n_chip=30)
    ax = fig.add_subplot(gs[0, 0])
    arms_v12 = ["B0", "R_plane", "B3", "M_rank1", "Free_rank2", "B1", "B2", "B1_sym2", "B1+"]
    labels_v12 = ["B0 (0p)", "R_plane (4p)", "B3 (400p)", "M_rank1 (4p)", "Free_r2 (796 dof)", "B1 (4p)", "B2 (400p)", "B1_sym2 (2p)", "B1+ (6p)"]
    rng12 = np.random.Generator(np.random.PCG64(np.random.SeedSequence([88900001])))
    idx30 = rng12.integers(0, 30, size=(10000, 30))
    means, lo_e, hi_e = [], [], []
    for a in arms_v12:
        sub = sorted([r for r in v12_rows if r["regime"] == "strong" and int(r["budget_traj"]) == 6400 and r["arm"] == a], key=lambda r: int(r["chip_id"]))
        v = np.array([float(r["dyn_new30_seq_pass_rate_mean"]) * 100.0 for r in sub])
        m = float(np.mean(v))
        ci = np.percentile(np.mean(v[idx30], axis=1), [2.5, 97.5])
        means.append(m)
        lo_e.append(max(0.0, m - float(ci[0])))
        hi_e.append(max(0.0, float(ci[1]) - m))
    cols = [PALETTE["B0"], PALETTE["R_plane"], PALETTE["B3"], PALETTE["M_rank1"], PALETTE["Free_rank2"], PALETTE["B1"], PALETTE["B2"], PALETTE["B1_sym2"], PALETTE["B1+"]]
    yp = np.arange(len(arms_v12))
    bars = ax.barh(yp, means, xerr=[lo_e, hi_e], height=0.64, color=cols, alpha=0.90, capsize=2.3, error_kw={"lw": 0.9, "ecolor": "#1e293b"})
    ax.set_yticks(yp)
    ax.set_yticklabels(labels_v12, fontsize=7.6)
    ax.set_xlim(0, 126)
    ax.set_xlabel("new30 Seq. Pass Rate (%, mean & 95% CI)")
    ax.set_title("Subspace Prior vs. High-Dim SPSA ($n_{\\mathrm{chip}}=30$)")
    for b, m, eh in zip(bars, means, hi_e):
        ax.text(m + eh + 1.5, b.get_y() + b.get_height() / 2.0, f"{m:.1f}%", va="center", ha="left", fontsize=7.2)
    ax.annotate(
        "B1 − R_plane: +40.40 pp\n[+31.02, +49.96] (30/0/0)",
        xy=(61.0, 1.0), xytext=(66.0, -0.35), fontsize=6.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#94a3b8", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.85),
    )
    panel_tag(ax, "(a)", x=-0.28, y=1.08)

    # Panel (b): M1 Same-Interface Decomposition (v1.3 Strong n_chip=100)
    ax = fig.add_subplot(gs[0, 1])
    pa = m1["part_a_v13_strong_n100"]["arms"]
    order_m1 = [
        ("Direct8_iter2@16", "Direct8_iter2 (16, vec)", PALETTE["Direct8_iter2"]),
        ("Direct8@8", "Direct8 (8, vec)", PALETTE["Direct8"]),
        ("VecLM_sym2_it3@80", "VecLM_sym2 it3 (80, vec)", PALETTE["VecLM"]),
        ("VecLM_sym2_it1@32", "VecLM_sym2 it1 (32, vec)", "#a78bfa"),
        ("B1_sym2@1600_scalar", "B1_sym2 (1,600, scalar)", PALETTE["B1_sym2"]),
        ("VecLM_Rplane_it3@128", "VecLM_Rplane (128, vec)", PALETTE["R_plane"]),
        ("VecLM_B1_it3@128", "VecLM_B1 4p (128, vec)", "#dc2626"),
        ("B0@0", "B0 uncalibrated (0)", PALETTE["B0"]),
    ][::-1]
    ym = np.arange(len(order_m1))
    m_vals, m_lo, m_hi, m_cols = [], [], [], []
    for k, _, c in order_m1:
        d = pa[k]["s30"]
        mv = d["mean"]
        m_vals.append(mv)
        m_lo.append(max(0.0, mv - d["ci95_mean"][0]))
        m_hi.append(max(0.0, d["ci95_mean"][1] - mv))
        m_cols.append(c)
    bars2 = ax.barh(ym, m_vals, xerr=[m_lo, m_hi], height=0.62, color=m_cols, alpha=0.92, capsize=2.3, error_kw={"lw": 0.9, "ecolor": "#1e293b"})
    ax.set_yticks(ym)
    ax.set_yticklabels([x[1] for x in order_m1], fontsize=7.5)
    ax.set_xlim(0, 128)
    ax.set_xlabel("S30 Seq. Pass Rate (%, mean & 95% CI)")
    ax.set_title("M1 Same-Interface Decomposition ($n_{\\mathrm{chip}}=100$)")
    for b, mv, eh in zip(bars2, m_vals, m_hi):
        ax.text(mv + eh + 1.4, b.get_y() + b.get_height() / 2.0, f"{mv:.1f}%", va="center", ha="left", fontsize=7.2)
    ax.text(
        0.51, 0.04,
        "Vector feedback: 20× fewer traj\n  (1,600 → 80, Δ=−0.77 pp)\nSymmetry prior (same interface):\n  5–10× fewer (80 → 8/16)\n  D8_it2−VecLM: +1.40 pp [+0.37,+2.73]\nUnconstrained 4p VecLM fails (25.7%)",
        transform=ax.transAxes, fontsize=6.4, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.24", fc="#f8fafc", ec="#cbd5e1", lw=0.75),
    )
    panel_tag(ax, "(b)", x=-0.34, y=1.08)

    # Panel (c): Readout Noise (Direct4 vs Direct8)
    ax = fig.add_subplot(gs[1, 0])
    nd = s13["stage1"]["noise_diagnostic"]
    gs_s1 = s13["stage1"]["group_summary"]
    x_idx = np.arange(3)
    for reg, mk, col8, col4, pref in (
        ("moderate", "o", PALETTE["B1_sym2"], "#6ee7b7", "Moderate"),
        ("strong", "s", PALETTE["Direct8"], PALETTE["Direct4"], "Strong"),
    ):
        y8 = [gs_s1[reg]["Direct8@8"]["S30_seq_pass_rate_mean"] * 100.0, nd[reg]["1.0"]["D8_mean_pct"], nd[reg]["3.0"]["D8_mean_pct"]]
        y4 = [gs_s1[reg]["Direct4@4"]["S30_seq_pass_rate_mean"] * 100.0, nd[reg]["1.0"]["D4_mean_pct"], nd[reg]["3.0"]["D4_mean_pct"]]
        ax.plot(x_idx, y8, color=col8, marker=mk, ls="-", lw=1.8, ms=5.5, label=f"{pref}: Direct8")
        ax.plot(x_idx, y4, color=col4, marker=mk, ls="--", lw=1.5, ms=5.0, markerfacecolor="white", label=f"{pref}: Direct4")
    ax.annotate(
        "Clean: Direct4 ≡ Direct8 (0.00 pp)\nStrong σ=3°: D4−D8 = −1.81 pp\n95% CI [−2.41, −1.20]",
        xy=(2.0, nd["strong"]["3.0"]["D4_mean_pct"] + 0.15), xytext=(0.35, 92.2), fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.24", fc="#fff7ed", ec="#fdba74", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=0.95),
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["0° (clean)", "1°", "3°"])
    ax.set_ylim(82.0, 101.6)
    ax.set_xlabel("Synthetic angular readout noise $\\sigma_{\\mathrm{obs}}$")
    ax.set_ylabel("S30 Seq. Pass Rate (%)")
    ax.set_title("Angular Readout Noise: Direct4 vs. Direct8")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)
    panel_tag(ax, "(c)", x=-0.16, y=1.08)

    # Panel (d): Negative result — risk screening
    ax = fig.add_subplot(gs[1, 1])
    st_risk = [r for r in risk_rows if r["regime"] == "strong"]
    tot_f = sum(int(r["direct8_S30_fail_count"]) for r in st_risk)
    ks = np.arange(1, len(st_risk) + 1)
    cum_r = np.cumsum([int(r["direct8_S30_fail_count"]) for r in sorted(st_risk, key=lambda r: int(r["rank_by_risk"]))]) / tot_f * 100.0
    cum_w = np.cumsum([int(r["direct8_S30_fail_count"]) for r in sorted(st_risk, key=lambda r: int(r["rank_by_raw_rms"]))]) / tot_f * 100.0
    cum_o = np.cumsum([int(r["direct8_S30_fail_count"]) for r in sorted(st_risk, key=lambda r: (-int(r["direct8_S30_fail_count"]), int(r["chip_id"])))]) / tot_f * 100.0
    ax.plot(ks, cum_o, color="#94a3b8", ls=":", lw=1.3, label="Oracle ranking")
    ax.plot(ks, cum_r, color=PALETTE["Direct8"], lw=1.9, label="Residual risk (ρ=0.210)")
    ax.plot(ks, cum_w, color=PALETTE["B2"], ls="--", lw=1.7, label="Baseline raw_rms (ρ=0.083)")
    ax.plot([0, 100], [0, 100], color="#cbd5e1", ls="-.", lw=0.95, label="Random")
    ax.axvline(20, color="#64748b", ls=":", lw=0.95)
    ax.scatter([20, 20], [cum_r[19], cum_w[19]], color=[PALETTE["Direct8"], PALETTE["B2"]], s=28, zorder=5)
    rp = s13["stage1"]["risk_prediction"]["strong"]
    ax.text(
        0.38, 0.08,
        f"Top-20 misses 75.8% of fails:\n  risk: {rp['top20_risk_captured_failures']}/{tot_f} (24.2%)\n"
        f"  raw_rms: {rp['top20_raw_captured_failures']}/{tot_f} (15.6%)\n"
        f"Δρ = +{rp['rho_diff_risk_minus_raw']:.3f} [{rp['rho_diff_bootstrap_95ci'][0]:+.3f}, {rp['rho_diff_bootstrap_95ci'][1]:+.3f}]\n(crosses 0 → dropped)",
        transform=ax.transAxes, fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5", lw=0.75),
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 104)
    ax.set_xlabel("Top-$k$ Ranked Simulated Instances (out of 100)")
    ax.set_ylabel("Cumulative Direct8 Failures Captured (%)")
    ax.set_title("Negative Result: Pre-Calibration Risk Screening")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.0)
    panel_tag(ax, "(d)", x=-0.16, y=1.08)

    save_fig(fig, out_dir, "fig2_exp1_subspace_interface_v3")


# =============================================================================
# Figure 3: Exp 2 — Symmetry Breaking (Split Dual-Axis per m10 + Prop 2 A1 Scaling)
# =============================================================================
def plot_fig3_exp2(out_dir: Path, s13: dict, m345: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(12.6, 3.95))
    gs = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[1.15, 0.72, 1.15, 1.15], wspace=0.38)
    lam_keys = ["0.0", "0.25", "1.0"]
    x_pos = np.arange(3)
    bh = s13["stage2"]["b0_harmonics_by_lambda"]

    # Panel (a1): B0 harmonics A1, A2, A3 + Prop 2 first-order A1 prediction
    ax = fig.add_subplot(gs[0, 0])
    a1 = [bh[k]["A1_median_deg"] for k in lam_keys]
    a2 = [bh[k]["A2_median_deg"] for k in lam_keys]
    a3 = [bh[k]["A3_median_deg"] for k in lam_keys]
    a1_pred = [0.0, m345["M3b_m5_error_bound"]["A1_odd_breaking_scaling_v13_S2_n50"]["0.25"]["pred_full_dc_A1_med_deg"],
               m345["M3b_m5_error_bound"]["A1_odd_breaking_scaling_v13_S2_n50"]["1.00"]["pred_full_dc_A1_med_deg"]]
    w = 0.24
    ax.bar(x_pos - w, a1, width=w, color=PALETTE["Free_rank2"], label="$A_1$ (obs.)")
    ax.bar(x_pos, a2, width=w, color=PALETTE["Direct8"], label="$A_2$ (obs.)")
    ax.bar(x_pos + w, a3, width=w, color=PALETTE["B2"], label="$A_3$ (obs.)")
    ax.plot(x_pos - w, a1_pred, "ko", ms=4.5, mfc="white", mew=1.2, ls=":", lw=1.1, label="$A_1^{(1)}$ Prop. 2\n($r=0.84$–$0.87$)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0", "0.25", "1.0"])
    ax.set_xlim(-0.38, 2.38)
    ax.set_xlabel("Odd-breaking $\\lambda$")
    ax.set_ylabel("Uncalibrated B0 Median (deg)")
    ax.set_ylim(0, 21.0)
    ax.set_title("B0 Harmonics & Prop. 2")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)
    panel_tag(ax, "(a)", x=-0.22, y=1.09)

    # Panel (a2): Dedicated off-plane RMS ratio panel (m10 split from dual axis!)
    ax = fig.add_subplot(gs[0, 1])
    opr = [bh[k]["off_plane_median"] for k in lam_keys]
    ax.plot(x_pos, opr, color="#1e293b", marker="D", ls="-", lw=1.8, ms=5.5)
    for xi, yi in zip(x_pos, opr):
        ax.text(xi, yi + 0.008, f"{yi:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1e293b")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0", "0.25", "1.0"])
    ax.set_xlim(-0.38, 2.38)
    ax.set_xlabel("Odd-breaking $\\lambda$")
    ax.set_ylabel("Off-Plane RMS Ratio")
    ax.set_ylim(0.25, 0.39)
    ax.set_title("Off-Plane State")
    panel_tag(ax, "(b)", x=-0.34, y=1.09)

    # Panel (c): S30 pass rate vs lambda
    ax = fig.add_subplot(gs[0, 2])
    gs2 = s13["stage2"]["group_summary"]
    for ak, lab, col, mk, ls in (
        ("B0@0", "B0 (0p)", PALETTE["B0"], "o", "--"),
        ("Direct8@8", "Direct8 (2p)", PALETTE["Direct8"], "s", "--"),
        ("Direct8+bias@8", "Direct8+bias (4p)", PALETTE["Direct8+bias"], "s", "-"),
        ("B1_sym2@1600", "B1_sym2 (2p, 1.6k)", PALETTE["B1_sym2"], "^", "--"),
        ("B1_sym2+bias@1600", "B1_sym2+bias (4p)", PALETTE["B1_sym2+bias"], "^", "-"),
        ("B1@1600", "B1 (4p, no bias)", PALETTE["B2"], "v", ":"),
    ):
        ys = [gs2[k][ak]["S30_seq_pass_rate_mean"] * 100.0 for k in lam_keys]
        ax.plot(x_pos, ys, color=col, marker=mk, ls=ls, lw=1.7, ms=5.0, label=lab)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0", "0.25", "1.0"])
    ax.set_xlim(-0.38, 2.38)
    ax.set_xlabel("Odd-breaking $\\lambda$")
    ax.set_ylabel("S30 Seq. Pass Rate (%)")
    ax.set_ylim(0, 102)
    ax.set_title("2D Bias Compensation")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.5)
    panel_tag(ax, "(c)", x=-0.22, y=1.09)

    # Panel (d): Interaction & equal-parameter contrasts
    ax = fig.add_subplot(gs[0, 3])
    prim2 = s13["stage2"]["primary_contrast_G0p25_minus_G0_1600"]
    dg = s13["stage2"]["diff_G_contrasts"]
    aux = s13["stage2"]["auxiliary_contrasts"]
    items = [
        ("$G_{0.25}-G_0$\n(B1_sym2)", prim2, PALETTE["B1_sym2+bias"]),
        ("$G_{0.25}-G_0$\n(Direct8)", dg["Direct8_G0p25_minus_G0"], PALETTE["Direct8+bias"]),
        ("$\\lambda=0.25$:\n4p+b vs 4p", aux["0.25"]["B1_sym2+bias - B1@1600"], PALETTE["Direct8"]),
        ("$G_{1.0}-G_0$\n(B1_sym2)", dg["G1p0_minus_G0_1600"], PALETTE["B1+"]),
        ("$\\lambda=1.0$:\n4p+b vs 4p", aux["1.0"]["B1_sym2+bias - B1@1600"], PALETTE["Free_rank2"]),
    ]
    yp = np.arange(len(items))[::-1]
    ax.axvline(0.0, color="#334155", ls="--", lw=0.95)
    for y, (lab, d, col) in zip(yp, items):
        m = d["mean_diff"]
        lo, hi = d["bootstrap_95ci_mean"]
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=5.4, capsize=2.8, elinewidth=1.4)
        ax.text(hi + 0.7, y, f"+{m:.1f}", va="center", ha="left", fontsize=7.2, color="#0f172a")
    ax.set_yticks(yp)
    ax.set_yticklabels([it[0] for it in items], fontsize=7.1)
    ax.set_xlim(-2.0, 38.5)
    ax.set_xlabel("Paired Δ S30 (pp, 95% CI)")
    ax.set_title("Interaction & 4p vs. 4p")
    panel_tag(ax, "(d)", x=-0.30, y=1.09)

    save_fig(fig, out_dir, "fig3_exp2_symmetry_breaking_v3")


# =============================================================================
# Figure 4: Exp 3 — Bulk Reversal + Same-Interface Overlay + Clean 4-Arm A4 (m11) + M2 Fine Grid
# =============================================================================
def plot_fig4_exp3(out_dir: Path, s14: dict, m1: dict, m2: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(12.2, 7.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.27, hspace=0.40)

    g_vals = [0.0, 0.2, 0.5, 0.8, 1.1]
    arms_top = [
        ("B0", "B0 (0p)", PALETTE["B0"], "o", "--"),
        ("Direct8", "Direct8 (2p, 8 obs)", PALETTE["Direct8"], "s", "-"),
        ("B1_sym2@6400", "B1_sym2 (2p, 6.4k)", PALETTE["B1_sym2"], "^", "-"),
        ("B2@6400", "B2 (400p, 6.4k)", PALETTE["B2"], "v", "-."),
        ("Free_rank2@6400", "Free_rank2 (796 dof, 6.4k)", PALETTE["Free_rank2"], "P", "-"),
    ]
    offs = np.linspace(-0.016, 0.016, len(arms_top))

    # Panels (a, b): Track 1A and Track 1B with M1 VecFree same-interface overlay
    for ci, (tr, ttl, pt) in enumerate([
        ("1A_Q4_Bulk", "Track 1A: Q4 + Bulk ($N=200, n_{\\mathrm{chip}}=30$)", "(a)"),
        ("1B_StrongRowCol_Bulk", "Track 1B: Strong RowCol + Bulk ($N=200, n_{\\mathrm{chip}}=30$)", "(b)"),
    ]):
        ax = fig.add_subplot(gs[0, ci])
        for off, (ak, lab, col, mk, ls) in zip(offs, arms_top):
            ys, lo, hi = [], [], []
            for g in g_vals:
                d = s14["stage1"][tr][str(g)]["arms"][ak]["S30_seq_pass_pct"]
                m = d["mean"]
                ys.append(m)
                lo.append(max(0.0, m - d["bootstrap_95ci_mean"][0]))
                hi.append(max(0.0, d["bootstrap_95ci_mean"][1] - m))
            ax.errorbar([g + off for g in g_vals], ys, yerr=[lo, hi], color=col, marker=mk, ls=ls, lw=1.65, ms=5.0, capsize=2.2, elinewidth=0.95, label=lab)
        # Overlay M1 same-interface VecFree_rank2 (g in 0.0, 0.5, 0.8)
        g_m1 = [0.0, 0.5, 0.8]
        y_vf = [m1["part_b_v14_tracks_n30"][tr][f"{g:.1f}"]["arms"]["VecFree_rank2@6400"]["mean"] for g in g_m1]
        ax.plot(g_m1, y_vf, color=PALETTE["VecFree"], marker="*", ms=8.5, ls=":", lw=1.4, label="VecFree_rank2 (M1 vec, 6.4k)")
        ax.set_xticks(g_vals)
        ax.set_xlim(-0.08, 1.18)
        ax.set_ylim(-3, 106)
        ax.set_xlabel("Full-rank disorder amplitude $g_{\\mathrm{bulk}}$")
        if ci == 0:
            ax.set_ylabel("S30 Seq. Pass Rate (%, 95% CI)")
        ax.set_title(ttl)
        if ci == 0:
            ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=6.7)
        else:
            ax.annotate(
                "Same vector interface (M1):\nVecFree − VecLM = +23.9 pp ($g=0.5$)\n+28.6 pp ($g=0.8$)",
                xy=(0.5, y_vf[1]), xytext=(0.45, 79.0), fontsize=6.8, color="#7f1d1d", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fef2f2", ec="#fca5a5", lw=0.75),
                arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.9),
            )
        panel_tag(ax, pt, x=-0.12, y=1.09)

    # Panel (c): Clean 4-arm line plot of median A4 (fixes m11 dense 6-bar clutter!)
    ax = fig.add_subplot(gs[1, 0])
    arms_a4 = [
        ("B0", "B0 (uncalibrated)", PALETTE["B0"], "o", "--"),
        ("Direct8", "Direct8 (2p, 8 obs)", PALETTE["Direct8"], "s", "-"),
        ("B1_sym2@6400", "B1_sym2 (2p, 6.4k)", PALETTE["B1_sym2"], "^", "-."),
        ("Free_rank2@6400", "Free_rank2 (796 dof, 6.4k)", PALETTE["Free_rank2"], "P", "-"),
    ]
    g_sub = [0.2, 0.5, 0.8, 1.1]
    for ak, lab, col, mk, ls in arms_a4:
        y1a = [s14["stage1"]["1A_Q4_Bulk"][str(g)]["arms"][ak]["harmonics"]["A4_deg"]["median"] for g in g_sub]
        y1b = [s14["stage1"]["1B_StrongRowCol_Bulk"][str(g)]["arms"][ak]["harmonics"]["A4_deg"]["median"] for g in g_sub]
        ax.plot(g_sub, y1a, color=col, marker=mk, ls=ls, lw=1.8, ms=5.5, label=f"{lab} (1A)")
        ax.plot(g_sub, y1b, color=col, marker=mk, ls=ls, lw=1.1, ms=4.5, mfc="white", alpha=0.65)
    ax.set_xticks(g_sub)
    ax.set_ylim(0, 10.8)
    ax.set_xlabel("Full-rank disorder amplitude $g_{\\mathrm{bulk}}$")
    ax.set_ylabel("Median 4th-Harmonic $A_4$ (deg)")
    ax.set_title("4th-Harmonic $A_4$ (Filled: 1A, Hollow: 1B)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)
    ax.annotate(
        "1A $g=0.8$: Free_r2 3.69°\nvs. Direct8 7.12°",
        xy=(0.8, 3.69), xytext=(0.64, 1.2), fontsize=7.0, fontweight="bold", color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff7ed", ec="#fdba74", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=0.9),
    )
    panel_tag(ax, "(c)", x=-0.12, y=1.09)

    # Panel (d): M2 Fine-Grid Reversal Point g*(N, B=6400) across N in {100, 200, 300}
    ax = fig.add_subplot(gs[1, 1])
    g_fine = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8]
    ax.axhline(0.0, color="#334155", ls="--", lw=1.0)
    styles_n = [
        ("100", "#dc2626", "o", "N=100 (1A: $g^*=0.2$, 1B: $0.2$)"),
        ("200", "#0072B2", "s", "N=200 (1A: $g^*=0.2$, 1B: $0.3$)"),
        ("300", "#009E73", "^", "N=300 (1A: $g^*=0.3$, 1B: $0.3$)"),
    ]
    for n_s, col, mk, lab in styles_n:
        # Solid = Track 1A, Dashed = Track 1B at B=6400
        y1a, lo1a, hi1a = [], [], []
        y1b = []
        for g in g_fine:
            d1a = m2["cells"][n_s]["1A_Q4_Bulk"][f"{g:.1f}"]["Free_minus_B1_6400"]
            d1b = m2["cells"][n_s]["1B_StrongRowCol_Bulk"][f"{g:.1f}"]["Free_minus_B1_6400"]
            m = d1a["mean_diff"]
            y1a.append(m)
            lo1a.append(max(0.0, m - d1a["ci95_mean"][0]))
            hi1a.append(max(0.0, d1a["ci95_mean"][1] - m))
            y1b.append(d1b["mean_diff"])
        ax.errorbar(g_fine, y1a, yerr=[lo1a, hi1a], color=col, marker=mk, ls="-", lw=1.7, ms=5.0, capsize=2.2, elinewidth=0.9, label=lab)
        ax.plot(g_fine, y1b, color=col, marker=mk, ls="--", lw=1.1, ms=4.2, mfc="white", alpha=0.72)
    ax.set_xticks(g_fine)
    ax.set_ylim(-6, 44)
    ax.set_xlabel("Fine-grid disorder $g_{\\mathrm{bulk}}$ (Solid: 1A, Dashed: 1B)")
    ax.set_ylabel("Free_rank2 − B1_sym2 @6.4k (pp)")
    ax.set_title("M2 Predictable Reversal $g^*(N)$ (All 3 Preds. Supported)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.7)
    ax.text(
        0.54, 0.05,
        "At $g=0.2$ (1A):\nN=100: +15.6 pp [>0]\nN=200: +6.6 pp [>0]\nN=300: +2.9 pp [−0.3,+7.3]",
        transform=ax.transAxes, fontsize=6.6, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.75),
    )
    panel_tag(ax, "(d)", x=-0.12, y=1.09)

    save_fig(fig, out_dir, "fig4_exp3_bulk_reversal_v3")


# =============================================================================
# Figure 5: Exp 4 — Toward Hardware Realism (M4a-d) & BrainScaleS-2 Baseline (H3)
# =============================================================================
def plot_fig5_exp4_hw(out_dir: Path, m345: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(12.2, 7.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.40)

    # Panel (a): M4(a) 8-bit readout + M4(d) 6-bit bypass quantization
    ax = fig.add_subplot(gs[0, 0])
    m4a = m345["M4a_8bit_readout"]
    m4d = m345["M4d_6bit_bypass"]
    cats = ["D8\n(Strong)", "D8+bias\n($\\lambda=0.25$)", "B1_s2\n(8-bit)", "Free_r2\n(1B $g=0.8$)"]
    fp_vals = [
        m4a["strong_n100_Direct8_fp32"]["mean"],
        m4a["lam0p25_n50_Direct8bias_fp32"]["mean"],
        90.41,  # v1.3 Strong fp32 reference
        m4d["Free_rank2_1B_g0p8_n30_fp32"]["mean"],
    ]
    q8_vals = [
        m4a["strong_n100_Direct8_8bit"]["mean"],
        m4a["lam0p25_n50_Direct8bias_8bit"]["mean"],
        m4a["strong_n100_B1_sym2_1600_8bit"]["mean"],
        np.nan,
    ]
    q6_vals = [
        m4d["Direct8_strong_n100_6bit"]["mean"],
        m4d["Direct8bias_lam0p25_n50_6bit"]["mean"],
        np.nan,
        m4d["Free_rank2_1B_g0p8_n30_6bit"]["mean"],
    ]
    x = np.arange(len(cats))
    bw = 0.25
    b1 = ax.bar(x - bw, fp_vals, width=bw, color="#475569", label="fp32 baseline")
    b2 = ax.bar(x, [0 if np.isnan(v) else v for v in q8_vals], width=bw, color=PALETTE["Direct8"], label="8-bit readout (M4a)")
    b3 = ax.bar(x + bw, [0 if np.isnan(v) else v for v in q6_vals], width=bw, color=PALETTE["B1_sym2"], label="6-bit signed bypass (M4d)")
    # Hide zero placeholders cleanly
    b2[3].set_visible(False)
    b3[2].set_visible(False)
    for bars_g, arr in ((b1, fp_vals), (b2, q8_vals), (b3, q6_vals)):
        for bar, val in zip(bars_g, arr):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1.1, f"{val:.1f}", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 108)
    ax.set_ylabel("S30 Seq. Pass Rate (%)")
    ax.set_title("8-bit Readout & 6-bit Bypass Quantization (≤0.5 pp Drop)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)
    panel_tag(ax, "(a)", x=-0.12, y=1.09)

    # Panel (b): M4(b) & Q4 Dynamical process noise + Repeat averaging
    ax = fig.add_subplot(gs[0, 1])
    m4b = m345["M4b_dynamical_noise"]
    sigs = ["0.02", "0.05", "0.10"]
    xs = np.arange(len(sigs))
    for key, lab, col, mk, ls in (
        ("Direct4_R1", "Direct4 ($R=1$, 4 traj)", PALETTE["Direct4"], "o", "--"),
        ("Direct8_R1", "Direct8 ($R=1$, 8 traj)", PALETTE["Direct8"], "s", "-"),
        ("Direct8_R4", "Direct8 ($R=4$, 32 traj)", PALETTE["B1_sym2"], "^", "-"),
        ("Direct8_R8", "Direct8 ($R=8$, 64 traj)", PALETTE["Direct8_iter2"], "D", "-"),
    ):
        ys = [m4b[s][key]["mean"] for s in sigs]
        ax.plot(xs, ys, color=col, marker=mk, ls=ls, lw=1.7, ms=5.4, label=lab)
    ax.axhline(89.53, color="#94a3b8", ls=":", lw=1.1, label="Noiseless Direct8 (89.53%)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"$\\sigma_{{\\mathrm{{dyn}}}}={s}$" for s in sigs])
    ax.set_ylim(86.5, 91.2)
    ax.set_ylabel("S30 Seq. Pass Rate (%)")
    ax.set_title("M4(b) Step-Wise Process Noise & Repeat Averaging")
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=6.8)
    ax.text(
        0.46, 0.77,
        "$1/\\sqrt{N}$ projection averages\nindependent neuron noise;\n$R=4$ restores within 0.2 pp",
        transform=ax.transAxes, fontsize=6.7, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.75),
    )
    panel_tag(ax, "(b)", x=-0.12, y=1.09)

    # Panel (c): M4(c) Spatially Correlated Mismatch (70% k=1,2 gradient + 30% iid)
    ax = fig.add_subplot(gs[1, 0])
    m4c = m345["M4c_spatial_corr"]
    arms_sc = [
        ("B0", "B0\n(0p)", PALETTE["B0"]),
        ("Direct8", "Direct8\n(8 obs)", PALETTE["Direct8"]),
        ("Direct8_iter2", "Direct8_iter2\n(16 obs)", PALETTE["Direct8_iter2"]),
        ("B1_sym2@1600", "B1_sym2\n(1.6k)", PALETTE["B1_sym2"]),
        ("Free_rank2@6400", "Free_r2\n(6.4k)", PALETTE["Free_rank2"]),
    ]
    x_sc = np.arange(len(arms_sc))
    ys_sc = [m4c[k]["mean"] for k, _, _ in arms_sc]
    lo_sc = [max(0.0, m4c[k]["mean"] - m4c[k]["ci95_mean"][0]) for k, _, _ in arms_sc]
    hi_sc = [max(0.0, m4c[k]["ci95_mean"][1] - m4c[k]["mean"]) for k, _, _ in arms_sc]
    bars_sc = ax.bar(x_sc, ys_sc, yerr=[lo_sc, hi_sc], width=0.58, color=[c for _, _, c in arms_sc], alpha=0.90, capsize=2.8, error_kw={"lw": 1.0, "ecolor": "#1e293b"})
    for b, mv, eh in zip(bars_sc, ys_sc, hi_sc):
        ax.text(b.get_x() + b.get_width() / 2, mv + eh + 1.5, f"{mv:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x_sc)
    ax.set_xticklabels([l for _, l, _ in arms_sc], fontsize=7.6)
    ax.set_ylim(0, 82)
    ax.set_ylabel("S30 Seq. Pass Rate (%, 95% CI)")
    ax.set_title("M4(c) Spatially Correlated Mismatch ($n_{\\mathrm{chip}}=50$)")
    ax.text(
        0.025, 0.77,
        f"70% low-freq ($k=1,2$) + 30% i.i.d.\nB0 $A_2={m4c['B0_harmonics']['A2_med_deg']:.1f}^\\circ$, $A_4={m4c['B0_harmonics']['A4_med_deg']:.1f}^\\circ$\nLarge drift breaks 1-shot lin.;\nDirect8_iter2 gains +18.4 pp",
        transform=ax.transAxes, fontsize=6.4, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.20", fc="#fef2f2", ec="#fca5a5", lw=0.75),
    )
    panel_tag(ax, "(c)", x=-0.12, y=1.09)

    # Panel (d): H3 BrainScaleS-2 Aligned Simulation Baseline (N=128, n_chip=50)
    ax = fig.add_subplot(gs[1, 1])
    h3 = m345["H3_BrainScaleS2_N128"]
    h_arms = [
        ("B0", "B0\n(0p)"),
        ("Direct4_single_draw", "Direct4\n(4 obs)"),
        ("Direct8_single_draw", "Direct8\n(8 obs)"),
        ("Direct8_bias_single_draw", "Direct8+bias\n(8 obs, 4p)"),
    ]
    xh = np.arange(len(h_arms))
    bw2 = 0.34
    s30_h = [h3[k]["mean"] for k, _ in h_arms]
    s30_lo = [max(0.0, h3[k]["mean"] - h3[k]["ci95_mean"][0]) for k, _ in h_arms]
    s30_hi = [max(0.0, h3[k]["ci95_mean"][1] - h3[k]["mean"]) for k, _ in h_arms]
    st_h = [h3[k]["static_pass_pct"] for k, _ in h_arms]
    bh1 = ax.bar(xh - bw2 / 2, s30_h, yerr=[s30_lo, s30_hi], width=bw2, color=PALETTE["Direct8"], alpha=0.92, capsize=2.5, error_kw={"lw": 0.95, "ecolor": "#1e293b"}, label="S30 Seq. Pass (%)")
    bh2 = ax.bar(xh + bw2 / 2, st_h, width=bw2, color=PALETTE["B1_sym2"], alpha=0.80, label="Static Hold Pass (%)")
    for b, mv, eh in zip(bh1, s30_h, s30_hi):
        ax.text(b.get_x() + b.get_width() / 2, mv + eh + 1.2, f"{mv:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1e3a8a")
    for b, mv in zip(bh2, st_h):
        ax.text(b.get_x() + b.get_width() / 2, mv + 1.2, f"{mv:.0f}", ha="center", va="bottom", fontsize=6.9, color="#065f46")
    ax.set_xticks(xh)
    ax.set_xticklabels([l for _, l in h_arms], fontsize=7.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Pass Rate (%)")
    ax.set_title("H3 BrainScaleS-2 Aligned Baseline ($N=128$, Sim. Only)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)
    p1 = h3["P1_Direct8bias_minus_Direct8"]
    ax.annotate(
        f"P1: +{p1['mean_diff']:.1f} pp\n[+{p1['ci95_mean'][0]:.1f}, +{p1['ci95_mean'][1]:.1f}]",
        xy=(3 - bw2 / 2, s30_h[3] + 6), xytext=(1.55, 86), fontsize=7.0, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec="#6ee7b7", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=0.95),
    )
    panel_tag(ax, "(d)", x=-0.12, y=1.09)

    save_fig(fig, out_dir, "fig5_exp4_hardware_realism_bss2_v3")


# =============================================================================
# Figure 6: Exp 5 — Expanded Finite-N (n=30, N=100..2000), Theorem 1 Bound, m12 Diagnosis
# =============================================================================
def plot_fig6_exp5_scale_m12(out_dir: Path, m345: dict, s14: dict) -> None:
    setup_style()
    fig = plt.figure(figsize=(12.2, 7.3))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.40)

    m5 = m345["M5_finite_N"]
    Ns = np.array(m5["Ns"], dtype=np.float64)

    # Panel (a): Expanded n_chip=30 log-log A2 scaling (RowCol g=0 & Pure Bulk 1A g=0.5, N=100..2000)
    ax = fig.add_subplot(gs[0, 0])
    rc_med = np.array([m5["M5a_RowCol_g0"][str(int(n))]["B0_A2"]["median"] for n in Ns])
    rc_q1 = np.array([m5["M5a_RowCol_g0"][str(int(n))]["B0_A2"]["q25"] for n in Ns])
    rc_q3 = np.array([m5["M5a_RowCol_g0"][str(int(n))]["B0_A2"]["q75"] for n in Ns])
    pb_med = np.array([m5["M5b_PureBulk_g0p5"][str(int(n))]["B0_A2"]["median"] for n in Ns])
    pb_q1 = np.array([m5["M5b_PureBulk_g0p5"][str(int(n))]["B0_A2"]["q25"] for n in Ns])
    pb_q3 = np.array([m5["M5b_PureBulk_g0p5"][str(int(n))]["B0_A2"]["q75"] for n in Ns])

    f_rc = m5["scaling_fits"]["M5a_RowCol_g0"]["5pt_100_to_2000"]
    f_pb = m5["scaling_fits"]["M5b_PureBulk_g0p5"]["5pt_100_to_2000"]

    ax.errorbar(Ns * 0.96, rc_med, yerr=[rc_med - rc_q1, rc_q3 - rc_med], fmt="o-", color=PALETTE["Direct8"], lw=1.8, ms=5.5, capsize=2.8,
                label=f"RowCol $g=0$ ($\\alpha={f_rc['alpha']:.3f}$, [{f_rc['ci95'][0]:.2f},{f_rc['ci95'][1]:.2f}])")
    ax.errorbar(Ns * 1.04, pb_med, yerr=[pb_med - pb_q1, pb_q3 - pb_med], fmt="s-", color=PALETTE["Free_rank2"], lw=1.8, ms=5.3, capsize=2.8,
                label=f"Pure Bulk 1A $g=0.5$ ($\\alpha={f_pb['alpha']:.3f}$, [{f_pb['ci95'][0]:.2f},{f_pb['ci95'][1]:.2f}])")
    n_ref = np.geomspace(90, 2200, 100)
    ax.plot(n_ref, rc_med[0] * (n_ref / 100.0) ** (-0.5), color="#64748b", ls=":", lw=1.3, label="$\\propto N^{-0.5}$ reference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Ns)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([2, 4, 8, 16, 25])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(1.4, 30)
    ax.set_xlabel("Network size $N$ ($n_{\\mathrm{chip}}=30$/scale; bars = Q1–Q3)")
    ax.set_ylabel("Uncalibrated B0 Median $A_2$ (deg)")
    ax.set_title("M5 Expanded Finite-$N$ Scaling ($N=100$–$2000$)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=6.7)
    panel_tag(ax, "(a)", x=-0.12, y=1.09)

    # Panel (b): S30 recovery across N=100..2000 (RowCol & Pure Bulk 1A)
    ax = fig.add_subplot(gs[0, 1])
    for key, col, pref in (("M5a_RowCol_g0", PALETTE["Direct8"], "RowCol $g=0$"), ("M5b_PureBulk_g0p5", PALETTE["Free_rank2"], "Pure Bulk $g=0.5$")):
        y_b0 = [m5[key][str(int(n))]["B0_S30"]["mean"] for n in Ns]
        y_d8 = [m5[key][str(int(n))]["Direct8_S30"]["mean"] for n in Ns]
        ax.plot(Ns, y_b0, color=col, marker="o", ls="--", lw=1.5, ms=4.8, mfc="white", label=f"{pref}: B0")
        ax.plot(Ns, y_d8, color=col, marker="s", ls="-", lw=1.9, ms=5.3, label=f"{pref}: Direct8 (8 obs)")
    ax.set_xscale("log")
    ax.set_xticks(Ns)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(15, 105)
    ax.set_xlabel("Network size $N$ ($n_{\\mathrm{chip}}=30$/scale)")
    ax.set_ylabel("S30 Seq. Pass Rate (%)")
    ax.set_title("Calibration Recovery Across Network Size")
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.9)
    panel_tag(ax, "(b)", x=-0.12, y=1.09)

    # Panel (c): M3(b) & m5 Theorem 1 Error Bound Across 25 Random C_true
    ax = fig.add_subplot(gs[1, 0])
    recs = m345["M3b_m5_error_bound"]["records"]
    eps = np.array([r["eps_frob"] for r in recs])
    e_d8 = np.array([r["d8_param_err_med"] for r in recs])
    e_it2 = np.array([r["it2_param_err_med"] for r in recs])
    s_d8 = m345["M3b_m5_error_bound"]["loglog_slope_d8_param_err"]
    s_it2 = m345["M3b_m5_error_bound"]["loglog_slope_it2_param_err"]
    ax.plot(eps, e_d8, "o-", color=PALETTE["Direct8"], lw=1.9, ms=5.8, label=f"Direct8 (emp. slope {s_d8:.2f})")
    ax.plot(eps, e_it2, "D-", color=PALETTE["Direct8_iter2"], lw=1.9, ms=5.5, label=f"Direct8_iter2 (emp. slope {s_it2:.2f})")
    e_ref = np.geomspace(0.018, 0.33, 50)
    ax.plot(e_ref, e_d8[0] * (e_ref / eps[0]) ** 2, color="#94a3b8", ls=":", lw=1.2, label="$O(\\|C\\|_F^2)$ Thm. 1 bound")
    ax.plot(e_ref, e_d8[0] * (e_ref / eps[0]) ** 3, color="#64748b", ls="--", lw=1.1, label="$O(\\|C\\|_F^3)$ parity cancellation")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(eps)
    ax.set_xticklabels([f"{v:.2f}" for v in eps])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Perturbation norm $\\varepsilon = \\|C_{\\mathrm{true}}\\|_F$ (25 random $C$)")
    ax.set_ylabel("Median Param. Error $\\|\\hat{C}+C_{\\mathrm{true}}\\|_F$")
    ax.set_title("Theorem 1 Small-Perturbation Error Scaling (M3b/m5)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.7)
    panel_tag(ax, "(c)", x=-0.12, y=1.09)

    # Panel (d): m12 B2@N=1000 Chip-6 Train vs Holdout Loss Diagnosis
    ax = fig.add_subplot(gs[1, 1])
    cv = m345["m12_B2_N1000_diagnosis"]["curve"]
    trajs = [c["traj"] for c in cv]
    c6_tr = [c["chip6_train_loss"] for c in cv]
    c6_ho = [c["chip6_holdout_loss"] for c in cv]
    c6_s30 = [c["chip6_s30_pct"] for c in cv]
    c5_tr = [c["chip5_train_loss"] for c in cv]
    c5_ho = [c["chip5_holdout_loss"] for c in cv]

    ax.plot(trajs, c6_tr, "o-", color="#dc2626", lw=2.0, ms=5.5, label="Chip 6 Train Loss $\\mathcal{L}_{\\mathrm{tr}}$")
    ax.plot(trajs, c6_ho, "s--", color="#f97316", lw=1.6, ms=5.0, mfc="white", label="Chip 6 Held-Out $\\mathcal{L}_{\\mathrm{ho}}$")
    ax.plot(trajs, c5_tr, "^-", color="#009E73", lw=1.5, ms=4.5, label="Chip 5 Train/Holdout (stable)")
    ax.plot(trajs, c5_ho, "^--", color="#009E73", lw=1.0, ms=4.0, alpha=0.65)
    ax.set_xlabel("SPSA Static Calibration Trajectories ($N=1000$, B2)")
    ax.set_ylabel("Static Hold Loss $\\mathcal{L}$ (Train & Held-Out)")
    ax.set_ylim(-0.04, 1.04)
    ax.set_title("m12 Diagnosis: Optimization Divergence, Not Overfitting")
    ax2 = ax.twinx()
    ax2.plot(trajs, c6_s30, "D:", color="#1e3a8a", lw=1.5, ms=4.8, label="Chip 6 S30 (%)")
    ax2.set_ylabel("Chip 6 S30 Pass Rate (%)", color="#1e3a8a")
    ax2.set_ylim(0, 105)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", bbox_to_anchor=(0.99, 0.44), frameon=True, framealpha=0.94, fontsize=6.2)
    ax.text(
        0.37, 0.59,
        "Chip 6: $\\mathcal{L}_{\\mathrm{tr}} \\approx \\mathcal{L}_{\\mathrm{ho}}$ surge\n0.070 → 0.902 (S30 85%→20%)\n⇒ SPSA step-size divergence",
        transform=ax.transAxes, fontsize=6.4, color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.20", fc="#fef2f2", ec="#fca5a5", lw=0.75),
    )
    panel_tag(ax, "(d)", x=-0.12, y=1.09)

    save_fig(fig, out_dir, "fig6_exp5_scaling_m12_v3")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=MS_DIR / "figures")
    args = ap.parse_args()

    v12_rows = list(csv.DictReader((PROJECT_ROOT / "v1_2" / "results" / "paired_chips_mean.csv").open("r", encoding="utf-8")))
    s13 = json.loads((PROJECT_ROOT / "v1_3" / "results" / "summary.json").read_text(encoding="utf-8"))
    risk_rows = list(csv.DictReader((PROJECT_ROOT / "v1_3" / "results" / "risk.csv").open("r", encoding="utf-8")))
    s14 = json.loads((PROJECT_ROOT / "v1_4" / "results" / "summary.json").read_text(encoding="utf-8"))
    m1 = json.loads((PROJECT_ROOT / "v1_5" / "results" / "m1_same_interface.json").read_text(encoding="utf-8"))
    m2 = json.loads((PROJECT_ROOT / "v1_5" / "results" / "m2_reversal_fine_grid.json").read_text(encoding="utf-8"))
    m345 = json.loads((PROJECT_ROOT / "v1_5" / "results" / "m3_m4_m5_h3_m12.json").read_text(encoding="utf-8"))

    plot_fig1_concept(args.out_dir)
    plot_fig2_exp1(args.out_dir, v12_rows, s13, risk_rows, m1)
    plot_fig3_exp2(args.out_dir, s13, m345)
    plot_fig4_exp3(args.out_dir, s14, m1, m2)
    plot_fig5_exp4_hw(args.out_dir, m345)
    plot_fig6_exp5_scale_m12(args.out_dir, m345, s14)
    print("[FigGen V3] All 6 figures generated cleanly without MLX.")


if __name__ == "__main__":
    main()
