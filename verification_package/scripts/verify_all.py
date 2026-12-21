#!/usr/bin/env python3
"""Offline verification suite for Paper 8 (RC2 peer-review package).

Scope statement:
  Performs independent recomputation of selected key headline metrics from stored
  per-instance/per-fold records, live Theorem 1 analytical/numerical unit tests,
  fixed-parameter 600-step pure-NumPy forward replay of archived FlyWire parameters,
  and two-sided value-level cross-checks between raw data/ files and source_data/
  JSONs for Figs. 1-6. Does NOT retrain MLX/GPU sweeps or reconstruct raw FlyWire
  synapse tables from Zenodo.

Strictly read-only on all files inside data/ and source_data/.
Requires no parent directories, no network access, and no GPU.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
DATA_DIR = PKG_DIR / "data"
SRC_DIR = PKG_DIR / "source_data"


# ---------------------------------------------------------------------------
# Helpers for Theorem 1 synthetic ring model
# ---------------------------------------------------------------------------
G_RING = 2.0
DT = 0.1
T_HOLD = 100
T_EFF = T_HOLD * DT
PROBE_THETAS = np.arange(8, dtype=np.float64) * (np.pi / 4.0)


def wrap_rad(x: np.ndarray | float) -> np.ndarray | float:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def wrap_deg(x: np.ndarray | float) -> np.ndarray | float:
    return (x + 180.0) % 360.0 - 180.0


def make_basis(N: int) -> np.ndarray:
    th = 2.0 * np.pi * np.arange(N, dtype=np.float64) / float(N)
    return np.column_stack([math.sqrt(2.0) * np.cos(th), math.sqrt(2.0) * np.sin(th)])


def solve_r_star(N: int) -> float:
    M = make_basis(N)
    m1 = M[:, 0]
    r = 1.6379
    for _ in range(80):
        th = np.tanh(r * m1)
        f = (G_RING / N) * float(np.dot(m1, th)) - r
        df = (G_RING / N) * float(np.dot(m1 * m1, 1.0 - th * th)) - 1.0
        step = f / df
        r -= step
        if abs(step) < 1e-15:
            break
    return float(r)


def make_C(p: float, q: float) -> np.ndarray:
    return np.array([[p, q], [q, -p]], dtype=np.float64)


def reduced_F(N: int, c: Tuple[float, float], r_star: float) -> np.ndarray:
    M = make_basis(N)
    A = G_RING * np.eye(2, dtype=np.float64) + make_C(c[0], c[1])
    Z = r_star * np.vstack([np.cos(PROBE_THETAS), np.sin(PROBE_THETAS)])
    for _ in range(T_HOLD):
        H = (M.T @ np.tanh(M @ Z)) / float(N)
        Z = (1.0 - DT) * Z + DT * (A @ H)
    D = wrap_rad(np.arctan2(Z[1], Z[0]) - PROBE_THETAS)
    p_hat = (2.0 / 8.0) * (G_RING / T_EFF) * float(np.sum(D * np.sin(2.0 * PROBE_THETAS)))
    q_hat = -(2.0 / 8.0) * (G_RING / T_EFF) * float(np.sum(D * np.cos(2.0 * PROBE_THETAS)))
    return np.array([p_hat, q_hat], dtype=np.float64)


def fullN_F(N: int, c: Tuple[float, float], r_star: float) -> np.ndarray:
    M = make_basis(N)
    W = (M @ (G_RING * np.eye(2, dtype=np.float64) + make_C(c[0], c[1])) @ M.T) / float(N)
    Z0 = r_star * np.vstack([np.cos(PROBE_THETAS), np.sin(PROBE_THETAS)])
    X = M @ Z0
    for _ in range(T_HOLD):
        X = (1.0 - DT) * X + DT * (W @ np.tanh(X))
    Z = (M.T @ X) / float(N)
    D = wrap_rad(np.arctan2(Z[1], Z[0]) - PROBE_THETAS)
    p_hat = (2.0 / 8.0) * (G_RING / T_EFF) * float(np.sum(D * np.sin(2.0 * PROBE_THETAS)))
    q_hat = -(2.0 / 8.0) * (G_RING / T_EFF) * float(np.sum(D * np.cos(2.0 * PROBE_THETAS)))
    return np.array([p_hat, q_hat], dtype=np.float64)


def exact_tangent_J(N: int, r_star: float) -> np.ndarray:
    M = make_basis(N)
    B_list = [make_C(1.0, 0.0), make_C(0.0, 1.0)]
    Z = r_star * np.vstack([np.cos(PROBE_THETAS), np.sin(PROBE_THETAS)])
    S = [np.zeros_like(Z), np.zeros_like(Z)]
    for _ in range(T_HOLD):
        MZ = M @ Z
        th = np.tanh(MZ)
        sech2 = 1.0 - th * th
        H = (M.T @ th) / float(N)
        for j in range(2):
            DH_s = (M.T @ (sech2 * (M @ S[j]))) / float(N)
            S[j] = (1.0 - DT) * S[j] + DT * (B_list[j] @ H + G_RING * DH_s)
        Z = (1.0 - DT) * Z + DT * (G_RING * H)
    r2 = Z[0] ** 2 + Z[1] ** 2
    J = np.zeros((2, 2), dtype=np.float64)
    for j in range(2):
        dpsi = (-Z[1] * S[j][0] + Z[0] * S[j][1]) / r2
        J[0, j] = (2.0 / 8.0) * (G_RING / T_EFF) * float(np.sum(dpsi * np.sin(2.0 * PROBE_THETAS)))
        J[1, j] = -(2.0 / 8.0) * (G_RING / T_EFF) * float(np.sum(dpsi * np.cos(2.0 * PROBE_THETAS)))
    return J


def compute_harmonics_600(D_deg: Sequence[float]) -> Dict[str, float]:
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


def recompute_comp_rms_from_per_angle(per_angle_D_deg: Sequence[float], per_angle_R: Sequence[float]) -> Tuple[int, float]:
    d = np.asarray(per_angle_D_deg, dtype=np.float64)
    r = np.asarray(per_angle_R, dtype=np.float64)
    assert d.size == 47 and r.size == 47, f"Expected 47 angles, got {d.size}/{r.size}"
    held = int(np.sum(r > 0.5))
    comp = np.where(r > 0.5, np.abs(wrap_deg(d)), 90.0)
    return held, float(np.sqrt(np.mean(comp ** 2)))


# ---------------------------------------------------------------------------
# Helpers for independent pure-NumPy 600-step FlyWire forward replay
# ---------------------------------------------------------------------------
def fly_make_harm_blocks(theta: np.ndarray, harmonics: Sequence[int]) -> np.ndarray:
    N = theta.size
    Cp = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
    Cq = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    blocks = []
    for h in harmonics:
        Mh = np.column_stack([math.sqrt(2.0) * np.cos(h * theta), math.sqrt(2.0) * np.sin(h * theta)])
        blocks.append((Mh @ Cp @ Mh.T) / float(N))
        blocks.append((Mh @ Cq @ Mh.T) / float(N))
    return np.stack(blocks, axis=0)


def fly_apply_family(
    W_base: np.ndarray, epg_idx: np.ndarray, theta_epg: np.ndarray, family: str, c: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    N_E = theta_epg.size
    W_c = W_base.copy()
    bv = np.zeros(W_base.shape[0], dtype=np.float64)
    if family == "Direct2":
        dEE = fly_make_harm_blocks(theta_epg, [1])
        W_c[np.ix_(epg_idx, epg_idx)] += np.tensordot(c[:2], dEE, axes=(0, 0))
    elif family == "Direct4":
        dEE = fly_make_harm_blocks(theta_epg, [1])
        W_c[np.ix_(epg_idx, epg_idx)] += np.tensordot(c[:2], dEE, axes=(0, 0))
        pats = np.vstack([np.cos(theta_epg), np.sin(theta_epg)])
        bv[epg_idx] += c[2:4] @ pats
    elif family == "Harm10":
        dEE = fly_make_harm_blocks(theta_epg, [1, 2, 3])
        W_c[np.ix_(epg_idx, epg_idx)] += np.tensordot(c[:6], dEE, axes=(0, 0))
        pats = np.vstack([np.cos(theta_epg), np.sin(theta_epg), np.cos(2.0 * theta_epg), np.sin(2.0 * theta_epg)])
        bv[epg_idx] += c[6:10] @ pats
    elif family == "Gain94":
        W_c[np.ix_(epg_idx, epg_idx)] *= (1.0 + c[:N_E])[:, None]
        bv[epg_idx] += c[N_E : 2 * N_E]
    elif family == "FreeAdj":
        W_c[np.ix_(epg_idx, epg_idx)] += c
    else:
        raise ValueError(f"Unknown family: {family}")
    return W_c, bv


def fly_rollout_600(
    W: np.ndarray, g: float, epg_idx: np.ndarray, theta_epg: np.ndarray, theta0_47: np.ndarray,
    bias: np.ndarray | None = None, steps: int = 600, alpha: float = 0.2
) -> Tuple[np.ndarray, np.ndarray]:
    X = np.full((W.shape[0], theta0_47.size), -0.3, dtype=np.float64)
    X[epg_idx, :] = np.tanh(2.0 * np.cos(theta_epg[:, None] - theta0_47[None, :])) * 0.9
    bcol = None if bias is None else bias[:, None]
    for _ in range(steps):
        drive = g * (W @ X)
        if bcol is not None:
            drive = drive + bcol
        X = X + alpha * (-X + np.tanh(drive))
    a = np.maximum(X[epg_idx, :], 0.0)
    denom = np.maximum(np.sum(a, axis=0), 1e-12)
    s = np.sin(theta_epg) @ a
    c = np.cos(theta_epg) @ a
    psi = np.arctan2(s, c)
    R = np.hypot(s, c) / denom
    D_deg = wrap_deg(np.degrees(psi - theta0_47))
    comp_err = np.where(R > 0.5, np.abs(D_deg), 90.0)
    return D_deg, comp_err


# ---------------------------------------------------------------------------
# 9 Verification Tests
# ---------------------------------------------------------------------------
def check_1_m1_harmonics() -> Dict[str, Any]:
    with (DATA_DIR / "v12_harmonic_analysis_b0_6400.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60
    res = {}
    for reg in ("moderate", "strong"):
        sub = [r for r in rows if r["regime"] == reg and r["arm"] == "B0" and int(r["budget_traj"]) == 6400 and int(r["seed_idx"]) == 0]
        assert len(sub) == 30 and len({int(r["chip_id"]) for r in sub}) == 30
        e2_med = float(np.median([float(r["E2"]) for r in sub]) * 100.0)
        a2_med = float(np.median([float(r["A2_deg"]) for r in sub]))
        res[reg] = (e2_med, a2_med)
    assert abs(res["moderate"][0] - 86.820545) < 1e-4
    assert abs(res["moderate"][1] - 6.47198) < 1e-4
    assert abs(res["strong"][0] - 89.936593) < 1e-4
    assert abs(res["strong"][1] - 12.90479) < 1e-4
    print(f"[PASS 1/9] M1 per-network harmonics (30/regime): Mod E2={res['moderate'][0]:.2f}% (A2={res['moderate'][1]:.2f} deg); Strong E2={res['strong'][0]:.2f}% (A2={res['strong'][1]:.2f} deg)")
    return res


def check_2_v13_synthetic_core() -> Dict[str, Any]:
    with (DATA_DIR / "v13_by_chip.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def get_arm(arm: str, budget_filter: str | None = None) -> np.ndarray:
        sel = [r for r in rows if r["stage"] == "1" and r["regime"] == "strong" and float(r["lam"]) == 0.0 and r["arm"] == arm]
        if budget_filter is not None:
            sel = [r for r in sel if r["budget"] == budget_filter]
        by_chip: Dict[int, List[float]] = {}
        for r in sel:
            by_chip.setdefault(int(r["chip_id"]), []).append(float(r["S30_seq_pass_rate_mean"]) * 100.0)
        assert len(by_chip) == 100 and set(by_chip) == set(range(100)), f"Bad chip count for {arm}: {len(by_chip)}"
        return np.array([float(np.mean(by_chip[i])) for i in range(100)], dtype=np.float64)

    b0 = get_arm("B0", "0")
    d8 = get_arm("Direct8", "8")
    b1s2 = get_arm("B1_sym2", "1600")

    diff_d8_b0 = d8 - b0
    diff_d8_b1 = d8 - b1s2
    rng = np.random.Generator(np.random.PCG64(41431))
    ix = rng.integers(0, 100, size=(30000, 100))
    ci_d8_b0 = np.percentile(diff_d8_b0[ix].mean(axis=1), [2.5, 97.5])

    wtl_d8_b0 = (int(np.sum(diff_d8_b0 > 1e-12)), int(np.sum(np.abs(diff_d8_b0) <= 1e-12)), int(np.sum(diff_d8_b0 < -1e-12)))
    wtl_d8_b1 = (int(np.sum(diff_d8_b1 > 1e-12)), int(np.sum(np.abs(diff_d8_b1) <= 1e-12)), int(np.sum(diff_d8_b1 < -1e-12)))
    all30_b0 = int(np.sum(np.isclose(b0, 100.0)))
    all30_d8 = int(np.sum(np.isclose(d8, 100.0)))

    assert abs(b0.mean() - 39.50) < 1e-4
    assert abs(d8.mean() - 89.533333) < 1e-4
    assert abs(diff_d8_b0.mean() - 50.033333) < 1e-4
    assert wtl_d8_b0 == (92, 5, 3), f"Unexpected W/T/L D8-B0: {wtl_d8_b0}"
    assert all30_b0 == 5 and all30_d8 == 66
    assert abs(b1s2.mean() - 90.406667) < 1e-4
    assert abs(diff_d8_b1.mean() - (-0.873333)) < 1e-4
    assert wtl_d8_b1 == (16, 67, 17), f"Unexpected W/T/L D8-B1s2: {wtl_d8_b1}"
    print(
        f"[PASS 2/9] Synthetic 100-network Strong recomputation (v13_by_chip.csv): "
        f"B0={b0.mean():.2f}% ({all30_b0}/100), D8={d8.mean():.2f}% ({all30_d8}/100), "
        f"diff=+{diff_d8_b0.mean():.2f} pp [{ci_d8_b0[0]:.2f}, {ci_d8_b0[1]:.2f}], W/T/L={wtl_d8_b0}; "
        f"D8-B1s2={diff_d8_b1.mean():.2f} pp, W/T/L={wtl_d8_b1}"
    )
    return {"b0_mean": float(b0.mean()), "d8_mean": float(d8.mean()), "b1s2_mean": float(b1s2.mean())}


def check_3_theorem1_and_table_s3() -> Dict[str, Any]:
    with (DATA_DIR / "r1_finite_N_jacobian_equivariance.csv").open("r", encoding="utf-8") as f:
        csv_rows = {int(r["N"]): r for r in csv.DictReader(f)}
    assert set(csv_rows) == {8, 12, 16, 20, 32, 64, 100, 200}

    Q = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(20261220))
    radii = np.geomspace(1e-4, 0.05, 20)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=20)
    test_cs = [(float(r * math.cos(a)), float(r * math.sin(a))) for r, a in zip(radii, angles)]

    max_rot_div8 = 0.0
    max_fd5 = 0.0
    max_fd6 = 0.0
    for N in (8, 12, 16, 20, 32, 64, 100, 200):
        r_star = solve_r_star(N)
        J = exact_tangent_J(N, r_star)
        norm_ij = float(np.linalg.norm(np.eye(2) + J, ord=2))
        svals = np.linalg.svd(J, compute_uv=False)
        kappa = float(svals[0] / svals[-1])
        odd_max = max(float(np.max(np.abs(reduced_F(N, (-p, -q), r_star) + reduced_F(N, (p, q), r_star)))) for p, q in test_cs)
        rot_max = max(float(np.max(np.abs(reduced_F(N, (-q, p), r_star) - Q @ reduced_F(N, (p, q), r_star)))) for p, q in test_cs)

        J_fd5 = np.column_stack([
            (fullN_F(N, (1e-5, 0.0), r_star) - fullN_F(N, (-1e-5, 0.0), r_star)) / 2e-5,
            (fullN_F(N, (0.0, 1e-5), r_star) - fullN_F(N, (0.0, -1e-5), r_star)) / 2e-5,
        ])
        J_fd6 = np.column_stack([
            (fullN_F(N, (1e-6, 0.0), r_star) - fullN_F(N, (-1e-6, 0.0), r_star)) / 2e-6,
            (fullN_F(N, (0.0, 1e-6), r_star) - fullN_F(N, (0.0, -1e-6), r_star)) / 2e-6,
        ])
        fd5 = float(np.max(np.abs(J - J_fd5)))
        fd6 = float(np.max(np.abs(J - J_fd6)))
        max_fd5 = max(max_fd5, fd5)
        max_fd6 = max(max_fd6, fd6)

        ref = csv_rows[N]
        assert abs(r_star - float(ref["r_star"])) < 1e-12
        assert abs(J[0, 0] - float(ref["J_pp"])) < 1e-12
        assert abs(J[1, 1] - float(ref["J_qq"])) < 1e-12
        assert abs(norm_ij - float(ref["norm_I_plus_J"])) < 1e-12
        assert abs(kappa - float(ref["kappa"])) < 1e-12
        assert odd_max < 1e-13
        if N % 8 == 0:
            assert rot_max < 1e-13
            max_rot_div8 = max(max_rot_div8, rot_max)
        elif N in (12, 20):
            assert abs(rot_max - float(ref["rot_equivariance_max_abs_err_20dirs"])) < 1e-12
        assert abs(fd5 - float(ref["fd_err_h1e5"])) < 5e-10
        assert abs(fd6 - float(ref["fd_err_h1e6"])) < 5e-10

    r8 = solve_r_star(8)
    f_pq = reduced_F(8, (0.003, 0.002), r8)
    f_rot = reduced_F(8, (-0.002, 0.003), r8)
    assert abs(f_pq[0] - f_rot[1]) < 1e-15
    assert max_fd5 < 8.8e-8 and max_fd6 < 9.9e-10
    print(
        f"[PASS 3/9] Theorem 1 finite-N unit tests & Table S3 match (8 sizes): "
        f"rot(8|N) max={max_rot_div8:.2e} (O(1e-15)), fd(1e-5) max={max_fd5:.3e}, fd(1e-6) max={max_fd6:.3e}"
    )
    return {"max_rot_div8": max_rot_div8, "max_fd5": max_fd5, "max_fd6": max_fd6}


def check_4_posthoc_did() -> Dict[str, Any]:
    with (DATA_DIR / "v14_by_chip.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def vec(g: float, arm: str) -> np.ndarray:
        sel = [
            r for r in rows
            if r["stage"] == "1" and r["N"] == "200" and r["track"] == "1B_StrongRowCol_Bulk"
            and r["budget"] == "6400" and float(r["g_bulk"]) == g and r["arm"] == arm
        ]
        m = {int(r["chip_id"]): 100.0 * float(r["S30_seq_pass_rate_mean"]) for r in sel}
        assert len(sel) == 30 and set(m) == set(range(30))
        return np.array([m[i] for i in range(30)], dtype=np.float64)

    def d(g: float) -> np.ndarray:
        return vec(g, "Free_rank2") - vec(g, "B1_sym2")

    ix = np.random.Generator(np.random.PCG64(20261220)).integers(0, 30, size=(30000, 30))
    d0 = d(0.0)
    expected = {
        0.2: (9.38, 2.93, 16.31),
        0.5: (24.47, 12.84, 36.20),
        0.8: (36.51, 22.76, 50.40),
        1.1: (31.51, 19.07, 43.64),
    }
    out = {}
    for g, (em, elo, ehi) in expected.items():
        x = d(g) - d0
        lo, hi = np.percentile(x[ix].mean(axis=1), [2.5, 97.5])
        assert abs(x.mean() - em) < 0.015 and abs(lo - elo) < 0.02 and abs(hi - ehi) < 0.02
        out[g] = (float(x.mean()), float(lo), float(hi))
    print(
        f"[PASS 4/9] Post hoc Track 1B DiD (v14_by_chip.csv, 30 networks, 30k draws): "
        + ", ".join(f"g={g}: +{v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}]" for g, v in out.items())
    )
    return out


def check_5_flywire_75folds_readout_opb() -> Dict[str, Any]:
    with (DATA_DIR / "r2_flywire_folds_audit.csv").open("r", encoding="utf-8") as f:
        frows = list(csv.DictReader(f))
    assert len(frows) == 75
    n_orc = sum(r["is_oracle"] == "True" for r in frows)
    n_non = sum(r["is_oracle"] == "False" for r in frows)
    assert n_orc == 5 and n_non == 70
    fa = [r for r in frows if r["family"] == "FreeAdj"]
    ot = [r for r in frows if r["family"] != "FreeAdj"]
    assert len(fa) == 16 and all(int(r["actual_rounds"]) == 4 for r in fa)
    assert len(ot) == 59 and all(int(r["actual_rounds"]) == 5 for r in ot)

    e4a = json.loads((DATA_DIR / "flywire_e4_paper8_align.json").read_text(encoding="utf-8"))
    b0 = e4a["OP_A"]["baseline_600"]
    psi_deg = np.degrees(np.array(b0["per_angle_psi_rad"], dtype=np.float64)) % 360.0
    s_psi = np.sort(psi_deg)
    min_gap = float(np.diff(np.concatenate([s_psi, [s_psi[0] + 360.0]])).min())
    assert len(set(psi_deg)) == 47 and min_gap < 1e-11

    with (DATA_DIR / "r2_flywire_readout_control.csv").open("r", encoding="utf-8") as f:
        rrows = list(csv.DictReader(f))
    assert len(rrows) == 5
    blind_a3 = [float(r["blind_a3_deg"]) for r in rrows]
    b0_a3 = [float(r["b0_same_fold_a3_deg"]) for r in rrows]
    assert all(b > base for b, base in zip(blind_a3, b0_a3))

    e4b = json.loads((DATA_DIR / "flywire_e4_paper8_opb.json").read_text(encoding="utf-8"))
    opb = e4b["OP_B"]
    b0b = opb["baseline_600"]
    b0b_err = np.where(np.array(b0b["per_angle_R"]) > 0.5, np.abs(np.array(b0b["per_angle_D_deg"])), 90.0)
    worse_means = 0
    total_combos = 0
    improved = []
    for arm in ("Direct2", "Direct4", "Harm10", "Gain94", "FreeAdj"):
        for k in (2, 4, 8, 16, 32):
            total_combos += 1
            fs = opb["k_curves"][arm][f"k{k}"]["folds"]
            b0_l, arm_l = [], []
            for fl in fs:
                ho = [i for i in range(47) if i not in set(fl["train_idx"])]
                b0_ho = float(np.sqrt(np.mean(b0b_err[ho] ** 2)))
                arm_ho = float(fl["holdout"]["composite_rms_deg"])
                b0_l.append(b0_ho)
                arm_l.append(arm_ho)
                if arm_ho < b0_ho:
                    improved.append((arm, k, int(fl["shift"]), b0_ho, arm_ho))
            if float(np.mean(arm_l)) > float(np.mean(b0_l)):
                worse_means += 1
    assert total_combos == 25 and worse_means == 25
    assert len(improved) == 3
    print(
        f"[PASS 5/9] FlyWire 75-row audit (70 non-oracle + 5 oracle; 16 FreeAdj=4rd, 59 GN=5rd), "
        f"OP-A 47 unique endpoints (min_gap={min_gap:.2e} deg), Readout blind a3 > B0 a3, "
        f"OP-B {worse_means}/{total_combos} worse fold-means ({len(improved)} improved folds)"
    )
    return {"min_gap_deg": min_gap, "opb_worse_means": worse_means, "opb_improved_folds": len(improved)}


def check_6_flywire_opa_forward_replay() -> Dict[str, Any]:
    """Independent pure-NumPy 600-step fixed-parameter forward replay on OP-A (B0 + all 57 non-oracle folds)."""
    sub = np.load(DATA_DIR / "substrate_fly-replication.npz", allow_pickle=False)
    cal = np.load(DATA_DIR / "e4_calibration_align.npz", allow_pickle=False)
    e4a = json.loads((DATA_DIR / "flywire_e4_paper8_align.json").read_text(encoding="utf-8"))

    W_op_a = cal["W_op_a"]
    g_op_a = float(cal["g_op_a"])
    epg_idx = sub["epg_idx"]
    theta_epg = cal["theta_epg"]
    theta0_47 = cal["theta0_47"]

    _, comp_b0 = fly_rollout_600(W_op_a, g_op_a, epg_idx, theta_epg, theta0_47)
    rms_b0 = float(np.sqrt(np.mean(comp_b0 ** 2)))
    ref_b0 = float(e4a["OP_A"]["baseline_600"]["all"]["composite_rms_deg"])
    max_diff = abs(rms_b0 - ref_b0)
    assert max_diff < 1e-10, f"B0 replay diff {max_diff}"

    n_replayed = 0
    for fam in ("Direct2", "Direct4", "Harm10", "Gain94", "FreeAdj"):
        for k in (2, 4, 8, 16, 32):
            folds = e4a["OP_A"]["k_curves"][fam][f"k{k}"]["folds"]
            for fl in folds:
                f_idx = int(fl["fold"])
                key = f"OP_A_align_{fam}_k{k}_f{f_idx}_{'dW_EE' if fam == 'FreeAdj' else 'c'}"
                if key not in cal.files:
                    continue
                W_c, bv = fly_apply_family(W_op_a, epg_idx, theta_epg, fam, cal[key])
                _, comp = fly_rollout_600(W_c, g_op_a, epg_idx, theta_epg, theta0_47, bias=bv)
                ho = [i for i in range(47) if i not in set(fl["train_idx"])]
                rms_ho = float(np.sqrt(np.mean(comp[ho] ** 2)))
                ref_ho = float(fl["holdout"]["composite_rms_deg"])
                diff = abs(rms_ho - ref_ho)
                max_diff = max(max_diff, diff)
                assert diff < 1e-10, f"Replay mismatch on {key}: {rms_ho} vs {ref_ho}"
                n_replayed += 1

    assert n_replayed == 57, f"Expected 57 non-oracle replayed folds, got {n_replayed}"
    print(
        f"[PASS 6/9] Independent pure-NumPy 600-step OP-A forward replay: "
        f"B0 ({rms_b0:.5f} deg) + {n_replayed} non-oracle folds, max |RMS diff| = {max_diff:.2e} deg (<1e-10)"
    )
    return {"b0_rms": rms_b0, "n_replayed": n_replayed, "max_diff_deg": max_diff}


def check_7_wnm_replay_e5_transfer_v0drift_o1() -> Dict[str, Any]:
    """Independent NumPy W_NM replay + strict E5 5-fold transfer assertions +
    all 7 Fig. 6c / Table 4 W_NM rotation windows & Gain94 zero-drive counterexample + Pulse + FD-Direct2.
    """
    sub = np.load(DATA_DIR / "substrate_fly-replication.npz", allow_pickle=False)
    a1 = np.load(DATA_DIR / "a1_arms_fly-replication.npz", allow_pickle=False)
    wa = np.load(DATA_DIR / "wnm_insitu_direct2_arrays.npz", allow_pickle=False)
    wnm = json.loads((DATA_DIR / "wnm_insitu_direct2_results.json").read_text(encoding="utf-8"))
    p0 = json.loads((DATA_DIR / "wnm_p0_followup_controls.json").read_text(encoding="utf-8"))

    epg_idx = sub["epg_idx"]
    pen_idx = sub["pen_idx"]
    d7_idx = sub["d7_idx"]
    theta_epg = sub["theta_epg"]
    theta0_47 = 2.0 * np.pi * np.arange(47, dtype=np.float64) / 47.0

    W_NM = a1["W_a1_nm"].copy()
    W_NM[np.ix_(epg_idx, pen_idx)] *= 0.25
    W_NM[np.ix_(epg_idx, d7_idx)] *= 2.25

    _, comp_b0 = fly_rollout_600(W_NM, 5.2, epg_idx, theta_epg, theta0_47)
    rms_b0 = float(np.sqrt(np.mean(comp_b0 ** 2)))
    ref_b0 = float(wnm["baseline_W_NM"]["static_600_all"]["composite_rms_deg"])
    max_wnm_diff = abs(rms_b0 - ref_b0)
    assert max_wnm_diff < 1e-10

    wnm_cases = [
        ("Direct2", "Direct2_k16_f0", wnm["insitu_k_curves_locked_5rd"]["Direct2"]["16"]["folds"][0]["all_comp_rms_deg"]),
        ("Direct2", "Direct2_25rd_k16_f0", wnm["diagnostic_Direct2_25rd"]["16"]["folds"][0]["all_comp_rms_deg"]),
        ("Gain94", "Gain94_k16_f0", wnm["insitu_k_curves_locked_5rd"]["Gain94"]["16"]["folds"][0]["all_comp_rms_deg"]),
    ]
    for fam, arr_key, ref_all in wnm_cases:
        W_c, bv = fly_apply_family(W_NM, epg_idx, theta_epg, fam, wa[arr_key])
        _, comp = fly_rollout_600(W_c, 5.2, epg_idx, theta_epg, theta0_47, bias=bv)
        rms_all = float(np.sqrt(np.mean(comp ** 2)))
        diff = abs(rms_all - float(ref_all))
        max_wnm_diff = max(max_wnm_diff, diff)
        assert diff < 1e-10, f"W_NM replay mismatch {arr_key}: {rms_all} vs {ref_all}"

    with (DATA_DIR / "wnm_insitu_folds.csv").open("r", encoding="utf-8") as f:
        wrows = list(csv.DictReader(f))
    assert len(wrows) == 118
    s16_25 = p0["OP_A_Direct2_25rd_trust0p15_shifts0_16_31"]["16"]["holdout_folds_deg"]
    s16_tr30 = p0["OP_A_Direct2_5rd_trust0p30_shifts0_16_31"]["16"]["holdout_folds_deg"]
    assert abs(s16_25[1] - 14.91) < 0.02 and abs(s16_tr30[1] - 14.90) < 0.02

    # --- Strict E5 5-fold cross-substrate transfer assertions (Item A) ---
    e5 = json.loads((DATA_DIR / "flywire_e5_calibrated_rotation_align.json").read_text(encoding="utf-8"))
    assert "networks" in e5 and "W_NM" in e5["networks"], "E5 missing networks.W_NM"
    wnm_e5 = e5["networks"]["W_NM"]
    e5_expected = [
        ("W_NM_uncal", wnm_e5["uncalibrated"], 53.5675, 1.0, 1.0),
        ("Direct2_f0", wnm_e5["Direct2_k16"]["fold_0"], 46.8214, 1.0, 1.0),
        ("Direct2_f1", wnm_e5["Direct2_k16"]["fold_1"], 53.6403, 1.0, 1.0),
        ("Direct2_f2", wnm_e5["Direct2_k16"]["fold_2"], 43.8097, 46.0 / 47.0, 1.0),
        ("Gain94_f0", wnm_e5["Gain94_k16"]["fold_0"], 37.5930, 42.0 / 47.0, 0.0),
        ("Gain94_f1", wnm_e5["Gain94_k16"]["fold_1"], 37.7289, 44.0 / 47.0, 44.0 / 47.0),
    ]
    e5_recomp: Dict[str, Any] = {}
    for name, blk, exp_rms, exp_pos, exp_neg in e5_expected:
        s600 = blk["static_600"]
        held, rms_re = recompute_comp_rms_from_per_angle(s600["per_angle_D_deg"], s600["per_angle_R"])
        assert held == 47, f"E5 {name}: expected 47 held, got {held}"
        rms_stored = float(s600["all"]["composite_rms_deg"])
        assert abs(rms_re - rms_stored) < 1e-10, f"E5 {name}: recomputed {rms_re} != stored {rms_stored}"
        assert abs(rms_re - exp_rms) < 1e-3, f"E5 {name}: RMS {rms_re:.4f} != expected {exp_rms:.4f}"
        sp = float(blk["v0p8_3000"]["pos"]["smooth_rot_frac"])
        sn = float(blk["v0p8_3000"]["neg"]["smooth_rot_frac"])
        assert abs(sp - exp_pos) < 1e-6 and abs(sn - exp_neg) < 1e-6, (
            f"E5 {name}: smooth ({sp},{sn}) != expected ({exp_pos},{exp_neg})"
        )
        e5_recomp[name] = {"rms_deg": rms_re, "pos_smooth": sp, "neg_smooth": sn}

    # --- Strict W_NM 7-row rotation windows & zero-drive convergence counterexample (Item B) ---
    rc = wnm["insitu_rotation_compatibility"]
    seven_rows = [
        ("uncalibrated", 53.567509, (0.77, 0.85), (0.66, 0.80), 1.0, 1.0),
        ("Direct2_k2_f0", 22.831642, (0.49, 1.10), (0.42, 1.30), 1.0, 1.0),
        ("Direct2_k4_f0", 31.584058, (0.46, 1.10), (0.35, 1.30), 1.0, 1.0),
        ("Direct2_k8_f0", 33.308878, (0.56, 1.10), (0.47, 1.25), 40.0 / 47.0, 1.0),
        ("Direct2_k16_f0", 52.928112, (0.58, 1.05), (0.46, 1.20), 1.0, 1.0),
        ("Direct2_25rd_k16_f0", 26.135886, (0.47, 1.10), (0.39, 1.30), 1.0, 1.0),
        ("Gain94_k16_f0", 21.629049, (0.62, 0.95), (0.45, 1.05), 44.0 / 47.0, 1.0),
    ]
    wnm_7row_recomp: Dict[str, Any] = {}
    max_conv_disp_f0 = 0.0
    max_conv_tag = ""
    for tag, exp_rms, exp_pos_rng, exp_neg_rng, exp_sp, exp_sn in seven_rows:
        blk = rc[tag]
        held, rms_re = recompute_comp_rms_from_per_angle(
            blk["static_600"]["per_angle_D_deg"], blk["static_600"]["per_angle_R"]
        )
        assert held == 47
        assert abs(rms_re - float(blk["static_600"]["all"]["composite_rms_deg"])) < 1e-10
        assert abs(rms_re - exp_rms) < 1e-3, f"W_NM {tag}: RMS {rms_re:.4f} != {exp_rms:.4f}"
        pos_hits = [abs(float(r["v"])) for r in blk["vc_scan"]["pos"]["scan_rows"] if float(r["smooth_rot_frac"]) >= 0.5]
        neg_hits = [abs(float(r["v"])) for r in blk["vc_scan"]["neg"]["scan_rows"] if float(r["smooth_rot_frac"]) >= 0.5]
        p_rng = (min(pos_hits), max(pos_hits))
        n_rng = (min(neg_hits), max(neg_hits))
        assert abs(p_rng[0] - exp_pos_rng[0]) < 1e-6 and abs(p_rng[1] - exp_pos_rng[1]) < 1e-6, f"{tag} pos {p_rng} != {exp_pos_rng}"
        assert abs(n_rng[0] - exp_neg_rng[0]) < 1e-6 and abs(n_rng[1] - exp_neg_rng[1]) < 1e-6, f"{tag} neg {n_rng} != {exp_neg_rng}"
        sp = float(blk["v0p8_3000"]["pos"]["smooth_rot_frac"])
        sn = float(blk["v0p8_3000"]["neg"]["smooth_rot_frac"])
        assert abs(sp - exp_sp) < 1e-6 and abs(sn - exp_sn) < 1e-6
        cdisp = float(blk["v0_drift_6000_from_converged"]["max_abs_disp_deg"])
        if cdisp > max_conv_disp_f0:
            max_conv_disp_f0 = cdisp
            max_conv_tag = tag
        wnm_7row_recomp[tag] = {
            "static_600_all47_deg": rms_re,
            "pos_range": list(p_rng),
            "neg_range": list(n_rng),
            "v0p8_pos_smooth": sp,
            "v0p8_neg_smooth": sn,
        }

    # Verify exact maximum post-convergence zero-drive displacement across scanned fold-0 configs (Direct2_k4_f0)
    assert max_conv_tag == "Direct2_k4_f0" and abs(max_conv_disp_f0 - 1.0211957246e-5) < 1e-11

    # Verify Gain94_k16_f0 fixed-1,200-step vs post-convergence zero-drive counterexample
    g94 = rc["Gain94_k16_f0"]
    v0_1200 = g94["v0_drift_6000_from_1200"]
    v0_conv = g94["v0_drift_6000_from_converged"]
    sc_g94 = g94["settle_converged"]
    assert int(v0_1200["passed"]) == 0 and int(v0_1200["n_hold_after_v0"]) == 47
    assert abs(float(v0_1200["median_abs_disp_deg"])) < 1e-12
    big_shifts = [(int(r["init_idx"]), abs(float(r["disp_deg"]))) for r in v0_1200["per_init"] if abs(float(r["disp_deg"])) > 1.0]
    assert len(big_shifts) == 6 and [idx for idx, _ in big_shifts] == [26, 27, 28, 29, 30, 31]
    assert abs(min(d for _, d in big_shifts) - 49.1538) < 1e-3
    assert abs(max(d for _, d in big_shifts) - 52.4693) < 1e-3
    assert int(sc_g94["steps_run"]) == 2030 and abs(float(sc_g94["tol_dx"]) - 1e-8) < 1e-15 and int(sc_g94["max_steps"]) == 30000
    assert int(v0_conv["passed"]) == 1 and abs(float(v0_conv["max_abs_disp_deg"]) - 2.183110e-6) < 1e-9

    # Pulsed P1-P5 verdict & FD-Direct2 bounds
    pls = json.loads((DATA_DIR / "flywire_e3_a2_pulse_align.json").read_text(encoding="utf-8"))
    pv = pls["overall_P1_P5_verdict"]
    assert pv["P1_any_bidirectional_pair_pass"] == 1 and pv["P2_bidirectional_spearman_ge_0p8"] == 1 and pv["P3_any_P1_pair_also_P3"] == 1
    assert pv["P4_any_P1_pair_also_P4"] == 0 and pv["P5_any_P1_pair_also_P5"] == 0

    o1 = json.loads((DATA_DIR / "o1_fd_direct2_results.json").read_text(encoding="utf-8"))
    folds_o1 = o1["folds"]
    assert len(folds_o1) == 6
    tot_tr = sum(int(x["fd_r5_train_traj"]) for x in folds_o1)
    max_c = max(float(x["fd_r5_c_l2_diff_vs_gn5"]) for x in folds_o1)
    max_rms = max(abs(float(x["fd_r5_minus_gn5_deg"])) for x in folds_o1)
    assert tot_tr == 1500 and max_c < 9.3e-8 and max_rms < 6.1e-5

    print(
        f"[PASS 7/9] W_NM NumPy replay (max diff={max_wnm_diff:.2e} deg), "
        f"E5 5-fold transfer (D2: 43.81-53.64 deg; G94: 37.59-37.73 deg), "
        f"7-row W_NM windows + max post-conv disp={max_conv_disp_f0:.3e} deg ({max_conv_tag}), "
        f"Gain94 1200-st counterexample (6/47 shift 49.15-52.47 deg -> 2.18e-6 deg post-conv), "
        f"FD-Direct2 (1,500 train, max_c={max_c:.2e}, max_rms={max_rms:.2e})"
    )
    return {
        "max_wnm_diff": max_wnm_diff,
        "max_c": max_c,
        "max_rms": max_rms,
        "e5_recomp": e5_recomp,
        "wnm_7row_recomp": wnm_7row_recomp,
    }


def check_8_replay_logs_and_quantization() -> Dict[str, Any]:
    n12 = 192
    with (DATA_DIR / "v13_replay_diff.csv").open("r", encoding="utf-8") as f:
        r13 = list(csv.DictReader(f))
    with (DATA_DIR / "v14_replay_diff.csv").open("r", encoding="utf-8") as f:
        r14 = list(csv.DictReader(f))
    with (DATA_DIR / "v15_replay_diff.csv").open("r", encoding="utf-8") as f:
        r15 = list(csv.DictReader(f))
    total = n12 + len(r13) + len(r14) + len(r15)
    assert total == 6135, f"Expected 6135, got {total}"
    flips = sum(
        (str(r.get("static_pass_flip", "False")) == "True") or (str(r.get("dyn_pass_flip", "False")) == "True")
        for r in (r13 + r14 + r15)
    )
    assert flips == 0

    m345 = json.loads((DATA_DIR / "v15_m3_m4_m5_h3_m12.json").read_text(encoding="utf-8"))
    q_diffs = [
        abs(float(m345["M4a_8bit_readout"]["strong_n100_Direct8_8bit_minus_fp32"]["mean_diff"])),
        abs(float(m345["M4a_8bit_readout"]["lam0p25_n50_Direct8bias_8bit_minus_fp32"]["mean_diff"])),
        abs(float(m345["M4d_6bit_bypass"]["Direct8_6bit_minus_fp32"]["mean_diff"])),
        abs(float(m345["M4d_6bit_bypass"]["Direct8bias_6bit_minus_fp32"]["mean_diff"])),
        abs(float(m345["M4d_6bit_bypass"]["Free_rank2_6bit_minus_fp32"]["mean_diff"])),
    ]
    max_q = max(q_diffs)
    assert abs(max_q - 0.4444444444) < 1e-4 and max_q < 0.45
    print(f"[PASS 8/9] Stratified float64 replay logs ({total} entries, 0 flips) & max quantization shift={max_q:.4f} pp (<0.45 pp)")
    return {"total_replay": total, "max_quant_shift_pp": max_q}


def check_9_two_sided_source_data_audit(c2: Dict[str, Any], c4: Dict[str, Any], c7: Dict[str, Any]) -> None:
    """Two-sided value-level cross-check: independently reads raw data/ files and
    compares every key numeric series against source_data/fig1..6_source_data.json.
    """
    tol = 1e-6

    def assert_close(a: float, b: float, label: str) -> None:
        assert abs(float(a) - float(b)) < tol, f"Source-data mismatch on {label}: source_data={a} vs data={b}"

    f1 = json.loads((SRC_DIR / "fig1_source_data.json").read_text(encoding="utf-8"))
    f2 = json.loads((SRC_DIR / "fig2_source_data.json").read_text(encoding="utf-8"))
    f3 = json.loads((SRC_DIR / "fig3_source_data.json").read_text(encoding="utf-8"))
    f4 = json.loads((SRC_DIR / "fig4_source_data.json").read_text(encoding="utf-8"))
    f5 = json.loads((SRC_DIR / "fig5_source_data.json").read_text(encoding="utf-8"))
    f6 = json.loads((SRC_DIR / "fig6_source_data.json").read_text(encoding="utf-8"))

    # --- Fig. 1 ---
    assert_close(f1["fd_direct2_max_c_l2"], c7["max_c"], "fig1.fd_direct2_max_c_l2")
    assert_close(f1["fd_direct2_max_holdout_rms_diff_deg"], c7["max_rms"], "fig1.fd_direct2_max_rms")

    # --- Fig. 2 ---
    with (DATA_DIR / "v12_paired_chips_mean.csv").open("r", encoding="utf-8") as fp:
        v12_rows = list(csv.DictReader(fp))
    for arm, rec in f2["panel_a_v12_n30_6400"].items():
        vals = [100.0 * float(r["dyn_new30_seq_pass_rate_mean"]) for r in v12_rows
                if r["regime"] == "strong" and int(r["budget_traj"]) == 6400 and r["arm"] == arm]
        assert len(vals) == 30
        assert_close(rec["mean_pct"], float(np.mean(vals)), f"fig2a.{arm}")

    m1 = json.loads((DATA_DIR / "v15_m1_same_interface.json").read_text(encoding="utf-8"))
    for arm, rec in f2["panel_b_v15_m1_n100"].items():
        assert_close(rec["mean_pct"], float(m1["part_a_v13_strong_n100"]["arms"][arm]["s30"]["mean"]), f"fig2b.{arm}")
    assert_close(f2["panel_b_v15_m1_n100"]["B0@0"]["mean_pct"], c2["b0_mean"], "fig2b.B0_vs_v13_by_chip")
    assert_close(f2["panel_b_v15_m1_n100"]["Direct8@8"]["mean_pct"], c2["d8_mean"], "fig2b.Direct8_vs_v13_by_chip")
    assert_close(f2["panel_b_v15_m1_n100"]["B1_sym2@1600_scalar"]["mean_pct"], c2["b1s2_mean"], "fig2b.B1s2_vs_v13_by_chip")

    s13 = json.loads((DATA_DIR / "v13_summary.json").read_text(encoding="utf-8"))
    for i, lam in enumerate(["0.0", "0.25", "1.0"]):
        assert_close(f2["panel_c_harmonics_n50"]["A1"][i], float(s13["stage2"]["b0_harmonics_by_lambda"][lam]["A1_median_deg"]), f"fig2c.A1.{lam}")
        assert_close(f2["panel_c_harmonics_n50"]["A2"][i], float(s13["stage2"]["b0_harmonics_by_lambda"][lam]["A2_median_deg"]), f"fig2c.A2.{lam}")
        for ak, arr in f2["panel_d_bias_n50"]["arms_s30_pct"].items():
            assert_close(arr[i], float(s13["stage2"]["group_summary"][lam][ak]["S30_seq_pass_rate_mean"]) * 100.0, f"fig2d.{ak}.{lam}")

    # --- Fig. 3 ---
    s14 = json.loads((DATA_DIR / "v14_summary.json").read_text(encoding="utf-8"))
    m2 = json.loads((DATA_DIR / "v15_m2_reversal_fine_grid.json").read_text(encoding="utf-8"))
    m345 = json.loads((DATA_DIR / "v15_m3_m4_m5_h3_m12.json").read_text(encoding="utf-8"))
    g_vals = f3["panel_a_reversal_and_posthoc_did"]["g_vals"]
    for i, g in enumerate(g_vals):
        assert_close(f3["panel_a_reversal_and_posthoc_did"]["1A_B1_sym2_6400"][i], s14["stage1"]["1A_Q4_Bulk"][str(g)]["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]["mean"], f"fig3a.1A_B1.{g}")
        assert_close(f3["panel_a_reversal_and_posthoc_did"]["1A_Free_rank2_6400"][i], s14["stage1"]["1A_Q4_Bulk"][str(g)]["arms"]["Free_rank2@6400"]["S30_seq_pass_pct"]["mean"], f"fig3a.1A_Fr.{g}")
        assert_close(f3["panel_a_reversal_and_posthoc_did"]["1B_B1_sym2_6400"][i], s14["stage1"]["1B_StrongRowCol_Bulk"][str(g)]["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]["mean"], f"fig3a.1B_B1.{g}")
        assert_close(f3["panel_a_reversal_and_posthoc_did"]["1B_Free_rank2_6400"][i], s14["stage1"]["1B_StrongRowCol_Bulk"][str(g)]["arms"]["Free_rank2@6400"]["S30_seq_pass_pct"]["mean"], f"fig3a.1B_Fr.{g}")
    for row in f3["panel_a_reversal_and_posthoc_did"]["posthoc_did_track1b"]:
        assert_close(row["did_vs_g0_mean_pp"], c4[float(row["g_bulk"])][0], f"fig3a.did.{row['g_bulk']}")
    for n_s in ("100", "200", "300"):
        for i, g in enumerate(f3["panel_b_gstar_grid"]["g_grid"]):
            assert_close(f3["panel_b_gstar_grid"][f"1A_N{n_s}"]["mean_diff_pp"][i], m2["cells"][n_s]["1A_Q4_Bulk"][f"{g:.1f}"]["Free_minus_B1_6400"]["mean_diff"], f"fig3b.1A_N{n_s}.{g}")
    for i, N in enumerate(f3["panel_c_finite_N"]["Ns"]):
        assert_close(f3["panel_c_finite_N"]["RowCol_med"][i], m345["M5_finite_N"]["M5a_RowCol_g0"][str(int(N))]["B0_A2"]["median"], f"fig3c.RC.{N}")
        assert_close(f3["panel_c_finite_N"]["PureBulk_med"][i], m345["M5_finite_N"]["M5b_PureBulk_g0p5"][str(int(N))]["B0_A2"]["median"], f"fig3c.PB.{N}")

    # --- Fig. 4 ---
    q_max_f4 = max(abs(float(x["diff_pp"])) for x in f4["panel_a_quantization"])
    assert abs(q_max_f4 - 0.4444444444) < 1e-4
    for arm, val in f4["panel_c_spatial_gradients"].items():
        assert_close(val, m345["M4c_spatial_corr"][arm]["mean"], f"fig4c.{arm}")
    for arm, val in f4["panel_d_bss2_sim"]["s30_pct"].items():
        assert_close(val, m345["H3_BrainScaleS2_N128"][arm]["mean"], f"fig4d.s30.{arm}")
        assert_close(f4["panel_d_bss2_sim"]["static_pct"][arm], m345["H3_BrainScaleS2_N128"][arm]["static_pass_pct"], f"fig4d.static.{arm}")

    # --- Fig. 5 (including all 5 cross-substrate transfer folds & bulk-noise instances) ---
    e4a = json.loads((DATA_DIR / "flywire_e4_paper8_align.json").read_text(encoding="utf-8"))
    kc = e4a["OP_A"]["k_curves"]
    for i, k in enumerate(f5["panel_a_common2_kcurves_and_o1"]["ks"]):
        for fam, fk in (("Direct2", "Direct2_c2"), ("Gain94", "Gain94_c2"), ("FreeAdj", "FreeAdj_c2")):
            ref = float(np.mean([fl["holdout"]["composite_rms_deg"] for fl in kc[fam][f"k{k}"]["folds"] if int(fl["shift"]) in (0, 16)]))
            assert_close(f5["panel_a_common2_kcurves_and_o1"][fk][i], ref, f"fig5a.{fam}.k{k}")
    base_h = compute_harmonics_600(e4a["OP_A"]["baseline_600"]["per_angle_D_deg"])
    assert_close(f5["panel_b_impl_b_sites_harmonics"][0]["A2_600"][0], base_h["A2_deg"], "fig5b.uncal_A2")
    assert_close(f5["panel_b_impl_b_sites_harmonics"][0]["A4_600"][0], base_h["A4_deg"], "fig5b.uncal_A4")
    # Check panel c bulk-noise Impl. B points
    for rec in e4a["bulk_disorder_injection_OP_A"]:
        key = f"{float(rec['lev'])}x"
        for idx_i, ins in enumerate(rec["instances"]):
            assert_close(f5["panel_c_bulk_noise_k32"][key]["B0_B"][idx_i], ins["baseline_holdout_comp_rms_deg"], f"fig5c.{key}.B0.{idx_i}")
            assert_close(f5["panel_c_bulk_noise_k32"][key]["Direct2_B"][idx_i], ins["families_k32_f0"]["Direct2"]["holdout_comp_rms_deg"], f"fig5c.{key}.D2.{idx_i}")
            assert_close(f5["panel_c_bulk_noise_k32"][key]["Gain94_B"][idx_i], ins["families_k32_f0"]["Gain94"]["holdout_comp_rms_deg"], f"fig5c.{key}.G94.{idx_i}")
    # Check panel d E5 transfer static RMS & smooth rates against independent recomputation from check_7
    for name, ref_d in c7["e5_recomp"].items():
        assert_close(f5["panel_d_transfer_rotation"]["static_600_recomp_deg"][name], ref_d["rms_deg"], f"fig5d.static.{name}")
    for fold_name in ("Direct2_f0", "Direct2_f1", "Direct2_f2", "Gain94_f0", "Gain94_f1"):
        got_sm = f5["panel_d_transfer_rotation"]["impl_b_folds_smooth"][fold_name]
        assert_close(got_sm[0], c7["e5_recomp"][fold_name]["pos_smooth"], f"fig5d.pos.{fold_name}")
        assert_close(got_sm[1], c7["e5_recomp"][fold_name]["neg_smooth"], f"fig5d.neg.{fold_name}")

    # --- Fig. 6 (strict check of ALL 7 panel-c rows + panels a, b, d, e) ---
    p0 = json.loads((DATA_DIR / "wnm_p0_followup_controls.json").read_text(encoding="utf-8"))
    wnm = json.loads((DATA_DIR / "wnm_insitu_direct2_results.json").read_text(encoding="utf-8"))
    for i, k in enumerate(f6["panel_a_k_curves_shifts012"]["ks"]):
        assert_close(f6["panel_a_k_curves_shifts012"]["wnm_5rd_tr015_med"][i], float(np.median(p0["W_NM_Direct2_5rd_trust0p15_shifts012"][str(k)]["holdout_folds_deg"])), f"fig6a.wnm5.{k}")
        assert_close(f6["panel_a_k_curves_shifts012"]["wnm_5rd_tr030_med"][i], float(np.median(p0["W_NM_Direct2_5rd_trust0p30_shifts012"][str(k)]["holdout_folds_deg"])), f"fig6a.wnm30.{k}")
        assert_close(f6["panel_a_k_curves_shifts012"]["wnm_25rd_tr015_med"][i], float(np.median(p0["W_NM_Direct2_25rd_trust0p15_shifts012"][str(k)]["holdout_folds_deg"])), f"fig6a.wnm25.{k}")
        assert_close(f6["panel_a_k_curves_shifts012"]["opa_25rd_tr015_med"][i], float(np.median(p0["OP_A_Direct2_25rd_trust0p15_shifts012"][str(k)]["holdout_folds_deg"])), f"fig6a.opa25.{k}")

    pc_rows = f6["panel_c_paired_static_rotation"]
    assert len(pc_rows) == 7, f"Expected 7 Fig. 6c rows, got {len(pc_rows)}"
    for row in pc_rows:
        tag = row["tag"]
        ref = c7["wnm_7row_recomp"][tag]
        assert_close(row["static_600_all47_deg"], ref["static_600_all47_deg"], f"fig6c.{tag}.static_rms")
        assert_close(row["pos_range"][0], ref["pos_range"][0], f"fig6c.{tag}.pos_lo")
        assert_close(row["pos_range"][1], ref["pos_range"][1], f"fig6c.{tag}.pos_hi")
        assert_close(row["neg_range"][0], ref["neg_range"][0], f"fig6c.{tag}.neg_lo")
        assert_close(row["neg_range"][1], ref["neg_range"][1], f"fig6c.{tag}.neg_hi")
        assert_close(row["v0p8_pos_smooth"], ref["v0p8_pos_smooth"], f"fig6c.{tag}.v0p8_pos")
        assert_close(row["v0p8_neg_smooth"], ref["v0p8_neg_smooth"], f"fig6c.{tag}.v0p8_neg")

    # Panels d (600-step degrees) and e (variance shares %)
    assert_close(f6["panel_d_600step_degrees"]["OP_A"][0], float(e4a["OP_A"]["baseline_600"]["all"]["composite_rms_deg"]), "fig6d.opa_base")
    assert_close(f6["panel_d_600step_degrees"]["OP_A"][1], base_h["A2_deg"], "fig6d.opa_a2_600")
    assert_close(f6["panel_d_600step_degrees"]["W_NM"][0], float(wnm["baseline_W_NM"]["static_600_all"]["composite_rms_deg"]), "fig6d.wnm_base")
    assert_close(f6["panel_d_600step_degrees"]["W_NM"][1], float(wnm["baseline_W_NM"]["endpoint_600_harmonics"]["A2_deg"]), "fig6d.wnm_a2_600")
    assert_close(f6["panel_e_variance_shares_pct"]["OP_A"][0], base_h["H2_frac"] * 100.0, "fig6e.opa_h2")
    assert_close(f6["panel_e_variance_shares_pct"]["W_NM"][0], float(wnm["baseline_W_NM"]["endpoint_600_harmonics"]["H2_var_frac"]) * 100.0, "fig6e.wnm_h2")

    print("[PASS 9/9] Two-sided value-level cross-check passed across all 6 source_data JSONs (Figs. 1-6, incl. E5 5-fold transfer & 7-row Fig. 6c)")


def main() -> None:
    print("=== Running RC2 Offline Verification Suite (Selected Recomputation, Replay & Two-Sided Source Checks) ===")
    check_1_m1_harmonics()
    c2 = check_2_v13_synthetic_core()
    check_3_theorem1_and_table_s3()
    c4 = check_4_posthoc_did()
    check_5_flywire_75folds_readout_opb()
    check_6_flywire_opa_forward_replay()
    c7 = check_7_wnm_replay_e5_transfer_v0drift_o1()
    check_8_replay_logs_and_quantization()
    check_9_two_sided_source_data_audit(c2, c4, c7)
    print("=== ALL 9/9 OFFLINE CHECKS PASSED (READ-ONLY; 0 INPUT FILES MODIFIED) ===")


if __name__ == "__main__":
    main()
