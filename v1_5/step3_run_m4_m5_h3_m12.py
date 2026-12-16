#!/usr/bin/env python3
"""Step 3 (Paper 8 v1.5): M3(b)/m5 Error Bound, M4(a-d) Hardware Realism, M5(a-b) Finite-N
Expansion (n=30, N=100..2000 incl. Pure Bulk 1A), H3 BrainScaleS-2 Baseline (N=128),
m12 B2@N=1000 Train-vs-Holdout Overfitting Diagnosis, and Q5 Pulse-Width Sensitivity.

All results are written to `v1_5/results/m3_m4_m5_h3_m12.json`.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import numpy as np

from core_v15 import (
    A_P_LOCKED,
    DT,
    DYN_ERR_THRESH_DEG,
    DYN_MIN_R_ABS,
    DYN_START_DEG,
    G_RING,
    PROJECT_ROOT,
    STATIC_DRIFT_THRESH_DEG,
    STATIC_MIN_R_RATIO_THRESH,
    T_HOLD,
    T_PULSE,
    T_SETTLE,
    TEST_ANGLES_DEG,
    TRAIN_ANGLES_DEG,
    V15_ROOT,
    build_ideal_ring,
    direct_from_z_safe,
    evaluate_static_and_s30_mlx,
    extract_64angle_harmonics_mlx,
    generate_spatial_corr_chips_fp64,
    generate_v15_bulk_Z_fp64,
    generate_v15_rowcol_fp64,
    get_arm_dim,
    get_compiled_scalar_loss,
    init_spsa_theta,
    load_frozen_s30,
    make_initial_states,
    make_rng_v14,
    make_rng_v15,
    quantize_sym_mx,
    quantize_sym_np,
    reconstruct_v13_stage1_strong_chips,
    reconstruct_v13_stage2_chips,
    reconstruct_v14_stage1_chips,
    rollout_hold_z_mlx,
    run_scalar_spsa_mlx,
    summarize_array_boot,
    summarize_paired_pp,
)

RES_DIR = V15_ROOT / "results"


# =============================================================================
# Helper: Step-wise Process Noise Hold Rollout (M4b)
# =============================================================================
def rollout_hold_z_noisy_mlx(
    W_hw_np: np.ndarray,
    angles_deg: np.ndarray,
    ring: Dict[str, object],
    sigma_dyn: float,
    rng: np.random.Generator,
    n_repeats: int = 1,
    batch_size: int = 100,
) -> np.ndarray:
    """Run T_hold steps with per-step Gaussian process noise sigma_dyn * sqrt(dt) * eta_t.
    Returns z_all [M, n_repeats, K, 2].
    """
    M_all, N_val, _ = W_hw_np.shape
    K = len(angles_deg)
    X0_k, _, _ = make_initial_states(angles_deg, ring["M_np"], float(ring["r_star"]))
    inv_N = 1.0 / float(N_val)
    noise_scale = float(sigma_dyn) * math.sqrt(DT)
    z_out = np.empty((M_all, n_repeats, K, 2), dtype=np.float64)

    for rep in range(n_repeats):
        for s0 in range(0, M_all, batch_size):
            s1 = min(s0 + batch_size, M_all)
            bs = s1 - s0
            W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
            X = mx.broadcast_to(X0_k[None, :, :], (bs, K, N_val))
            # Pre-generate noise [T_HOLD, bs, K, N]
            eps_np = rng.standard_normal((T_HOLD, bs, K, N_val)).astype(np.float32) * noise_scale
            eps_mx = mx.array(eps_np)
            for t in range(T_HOLD):
                h = mx.tanh(X)
                X = (1.0 - DT) * X + DT * mx.matmul(h, W_T) + eps_mx[t]
            z = mx.matmul(X, ring["M_mx"]) * inv_N
            mx.eval(z)
            z_out[s0:s1, rep] = np.array(z, dtype=np.float64)
    return z_out


def direct_from_repeated_z(z_rep: np.ndarray, r_star: float, K_use: int) -> Tuple[np.ndarray, np.ndarray]:
    """Average circular endpoint angles across R repeats for first K_use angles, then apply DirectK."""
    # z_rep: [M, R, K_total, 2]
    z_sub = z_rep[:, :, :K_use, :]
    psi = np.arctan2(z_sub[:, :, :, 1], z_sub[:, :, :, 0])
    # Circular mean across repeats -> unit vector z_mean = (mean cos, mean sin)
    z_mean = np.stack([np.mean(np.cos(psi), axis=1), np.mean(np.sin(psi), axis=1)], axis=-1)
    fit = direct_from_z_safe(z_mean, r_star, bias=False)
    params = np.stack([fit["C"][:, 0, 0], fit["C"][:, 0, 1]], axis=1).astype(np.float32)
    return params, fit["cal_failed"]


# =============================================================================
# Helper: BrainScaleS-2 Aligned N=128 Simulator (H3)
# =============================================================================
def quantize_u5_split_mx(h: mx.array) -> Tuple[mx.array, mx.array]:
    """5-bit unsigned split-row encoding: h+ = max(h, 0), h- = max(-h, 0), quantized to {0..31}/31."""
    hp = mx.maximum(h, 0.0)
    hm = mx.maximum(-h, 0.0)
    hp_q = mx.clip(mx.round(hp * 31.0), 0.0, 31.0) / 31.0
    hm_q = mx.clip(mx.round(hm * 31.0), 0.0, 31.0) / 31.0
    return hp_q, hm_q


def run_bss2_hold_and_s30(
    W_pos_T_mx: mx.array,
    W_neg_T_mx: mx.array,
    cadc_off_mx: mx.array,
    arm: str,
    param_np: np.ndarray | None,
    ring128: Dict[str, object],
    seqs_deg: np.ndarray,
    sigma_read: float = 0.02,
    rng: np.random.Generator | None = None,
) -> Dict[str, np.ndarray]:
    """Simulate BrainScaleS-2 hagen-mode N=128:
      - 6-bit signed weights with independent fixed-pattern mismatch on positive/negative split rows
      - 5-bit unsigned split-row input encoding (h+, h- in [0, 31]/31)
      - 8-bit CADC readout on z with per-chip CADC bias offset (breaks odd symmetry!) + readout noise
      - Digital PPU 2-4 scalar ring-plane bypass (C, d) applied cleanly in 32-bit PPU arithmetic.
    """
    M_all = W_pos_T_mx.shape[0]
    N_val = 128
    r_star = float(ring128["r_star"])
    inv_N = 1.0 / float(N_val)
    M_mx, M_T_mx = ring128["M_mx"], ring128["M_T_mx"]
    p_mx = mx.zeros((M_all, 4), dtype=mx.float32) if param_np is None else mx.array(param_np.astype(np.float32))

    def step_bss2(X: mx.array, I_ext: mx.array | None = None) -> mx.array:
        h = mx.tanh(X)
        hp, hm = quantize_u5_split_mx(h)
        # Split-row analog VMM on positive & negative rows (each carries its own row mismatch)
        rec = mx.matmul(hp, W_pos_T_mx) - mx.matmul(hm, W_neg_T_mx) + cadc_off_mx[:, None, :]
        if arm in ("Direct4", "Direct8", "B1_sym2"):
            p = p_mx[:, 0:1]
            q = p_mx[:, 1:2]
            hm_lat = mx.matmul(h, M_mx) * inv_N
            hc = mx.stack([hm_lat[:, :, 0] * p + hm_lat[:, :, 1] * q, hm_lat[:, :, 0] * q - hm_lat[:, :, 1] * p], axis=-1)
            rec = rec + mx.matmul(hc, M_T_mx)
        elif arm in ("Direct8+bias", "B1_sym2+bias"):
            p = p_mx[:, 0:1]
            q = p_mx[:, 1:2]
            d = p_mx[:, 2:4]
            hm_lat = mx.matmul(h, M_mx) * inv_N
            hc = mx.stack([hm_lat[:, :, 0] * p + hm_lat[:, :, 1] * q, hm_lat[:, :, 0] * q - hm_lat[:, :, 1] * p], axis=-1)
            rec = rec + mx.matmul(hc, M_T_mx) + mx.matmul(d[:, None, :], M_T_mx)
        if I_ext is not None:
            rec = rec + I_ext
        return (1.0 - DT) * X + DT * rec

    @mx.compile
    def run_hold(X0):
        X = X0
        for _ in range(T_HOLD):
            X = step_bss2(X)
        z = mx.matmul(X, M_mx) * inv_N
        return quantize_sym_mx(z, 8, 2.5)

    # Calibration / static readout
    X0_tr, _, _ = make_initial_states(TRAIN_ANGLES_DEG, ring128["M_np"], r_star)
    z_tr = run_hold(mx.broadcast_to(X0_tr[None, :, :], (M_all, 8, N_val)))
    X0_te, _, _ = make_initial_states(TEST_ANGLES_DEG, ring128["M_np"], r_star)
    z_te = run_hold(mx.broadcast_to(X0_te[None, :, :], (M_all, 8, N_val)))
    mx.eval(z_tr, z_te)
    z_tr_clean = np.array(z_tr, dtype=np.float64)
    z_tr_np = z_tr_clean.copy()
    z_te_np = np.array(z_te, dtype=np.float64)
    if rng is not None and sigma_read > 0.0:
        z_tr_np = quantize_sym_np(z_tr_np + rng.normal(0.0, sigma_read, size=z_tr_np.shape), bits=8, vmax=2.5)

    th_te = np.deg2rad(TEST_ANGLES_DEG)[None, :]
    r_te = np.hypot(z_te_np[:, :, 0], z_te_np[:, :, 1])
    psi_te = np.arctan2(z_te_np[:, :, 1], z_te_np[:, :, 0])
    drift_te = np.abs(np.rad2deg(np.arctan2(np.sin(psi_te - th_te), np.cos(psi_te - th_te))))
    st_max = np.max(drift_te, axis=1)
    st_pass = np.all(np.isfinite(z_te_np), axis=(1, 2)) & (st_max < STATIC_DRIFT_THRESH_DEG) & (np.min(r_te, axis=1) / r_star > STATIC_MIN_R_RATIO_THRESH)

    # S30 dynamic switching
    n_seq, n_hops = seqs_deg.shape
    target_rad = np.deg2rad(DYN_START_DEG + np.cumsum(seqs_deg, axis=1))
    M_np = ring128["M_np"]
    X0_start, _, _ = make_initial_states(np.array([DYN_START_DEG]), M_np, r_star)
    X = mx.broadcast_to(X0_start[None, :, :], (M_all, n_seq, N_val))

    @mx.compile
    def pulse_settle(X_in, I_h):
        Xc = X_in
        for _ in range(T_PULSE):
            Xc = step_bss2(Xc, I_ext=I_h)
        for _ in range(T_SETTLE):
            Xc = step_bss2(Xc)
        return Xc

    z_hops = []
    for h_idx in range(n_hops):
        u_h = np.stack([np.cos(target_rad[:, h_idx]), np.sin(target_rad[:, h_idx])], axis=0)
        I_h = mx.broadcast_to(mx.array((A_P_LOCKED * (M_np @ u_h).T).astype(np.float32))[None, :, :], (M_all, n_seq, N_val))
        X = pulse_settle(X, I_h)
        z_h = quantize_sym_mx(mx.matmul(X, M_mx) * inv_N, 8, 2.5)
        z_hops.append(z_h)
    z_all = mx.stack(z_hops, axis=2)
    mx.eval(z_all)
    z_np = np.array(z_all, dtype=np.float64)
    r_np = np.hypot(z_np[:, :, :, 0], z_np[:, :, :, 1])
    psi_np = np.arctan2(z_np[:, :, :, 1], z_np[:, :, :, 0])
    err_deg = np.abs(np.rad2deg(np.arctan2(np.sin(psi_np - target_rad[None, :, :]), np.cos(psi_np - target_rad[None, :, :]))))
    hop_ok = np.isfinite(r_np) & np.isfinite(err_deg) & (r_np >= DYN_MIN_R_ABS) & (err_deg < DYN_ERR_THRESH_DEG)
    seq_ok = np.all(hop_ok, axis=2)

    return {
        "z_tr_clean": z_tr_clean,
        "z_tr_noisy": z_tr_np,
        "static_pass": st_pass,
        "static_max_drift_deg": st_max,
        "s30_seq_pass_pct": np.mean(seq_ok, axis=1) * 100.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    s30 = load_frozen_s30()
    ring200 = build_ideal_ring(200, w_bits=4)
    out: Dict[str, object] = {}

    # =========================================================================
    # 1. M3(b) & m5: Small-Perturbation Error Bound Scaling (25 random C_true)
    # =========================================================================
    print("\n=== [1/7] M3(b) & m5: Theorem 1 Error Bound Across 25 Random C_true ===")
    eps_levels = [0.02, 0.05, 0.10, 0.20, 0.30]
    M200 = ring200["M_np"]
    W_ideal = ring200["W_ideal_np"]
    err_records = []
    rng_m3 = make_rng_v15(3, 1, 1, chip_id=0)
    for eps in eps_levels:
        d8_param_errs, d8_drifts, it2_param_errs, it2_drifts, b0_drifts = [], [], [], [], []
        for k in range(5):
            phi_dir = rng_m3.uniform(0.0, 2.0 * np.pi)
            # Traceless symmetric C with ||C||_F = sqrt(2*(p^2+q^2)) = eps
            amp = eps / math.sqrt(2.0)
            p_t, q_t = amp * math.cos(phi_dir), amp * math.sin(phi_dir)
            C_t = np.array([[p_t, q_t], [q_t, -p_t]], dtype=np.float64)
            W_syn = (W_ideal + (1.0 / 200.0) * (M200 @ C_t @ M200.T)).astype(np.float32)[None, :, :]
            ev0 = evaluate_static_and_s30_mlx(W_syn, "B0", None, s30, ring200)
            z8 = rollout_hold_z_mlx(W_syn, "B0", None, TRAIN_ANGLES_DEG, ring200)
            f1 = direct_from_z_safe(z8, float(ring200["r_star"]), bias=False)
            p1 = np.array([[f1["C"][0, 0, 0], f1["C"][0, 0, 1]]], dtype=np.float32)
            ev1 = evaluate_static_and_s30_mlx(W_syn, "Direct8", p1, s30, ring200)
            z8_2 = rollout_hold_z_mlx(W_syn, "Direct8", p1, TRAIN_ANGLES_DEG, ring200)
            f2 = direct_from_z_safe(z8_2, float(ring200["r_star"]), bias=False)
            p2 = p1 + np.array([[f2["C"][0, 0, 0], f2["C"][0, 0, 1]]], dtype=np.float32)
            ev2 = evaluate_static_and_s30_mlx(W_syn, "Direct8_iter2", p2, s30, ring200)

            C1 = np.array([[p1[0, 0], p1[0, 1]], [p1[0, 1], -p1[0, 0]]], dtype=np.float64)
            C2 = np.array([[p2[0, 0], p2[0, 1]], [p2[0, 1], -p2[0, 0]]], dtype=np.float64)
            d8_param_errs.append(float(np.linalg.norm(C1 + C_t, "fro")))
            it2_param_errs.append(float(np.linalg.norm(C2 + C_t, "fro")))
            b0_drifts.append(float(ev0["static_max_drift_deg"][0]))
            d8_drifts.append(float(ev1["static_max_drift_deg"][0]))
            it2_drifts.append(float(ev2["static_max_drift_deg"][0]))
        err_records.append({
            "eps_frob": eps,
            "n_instances": 5,
            "b0_drift_med_deg": float(np.median(b0_drifts)),
            "d8_param_err_med": float(np.median(d8_param_errs)),
            "d8_drift_med_deg": float(np.median(d8_drifts)),
            "it2_param_err_med": float(np.median(it2_param_errs)),
            "it2_drift_med_deg": float(np.median(it2_drifts)),
        })
        print(f"  eps={eps:.2f}: B0 drift={np.median(b0_drifts):5.2f} deg | D8 param_err={np.median(d8_param_errs):.5f} (drift={np.median(d8_drifts):5.2f} deg) | it2 param_err={np.median(it2_param_errs):.6f} (drift={np.median(it2_drifts):5.3f} deg)")

    # Log-log slope of Direct8 param error vs eps (Theorem 1 predicts order >= 2, actually O(eps^3) due to odd tangential symmetry!)
    log_e = np.log([r["eps_frob"] for r in err_records])
    slope_d8 = float(np.polyfit(log_e, np.log([r["d8_param_err_med"] for r in err_records]), 1)[0])
    slope_it2 = float(np.polyfit(log_e, np.log([max(r["it2_param_err_med"], 1e-8) for r in err_records]), 1)[0])

    # Also test M3(b) Proposition: A1(lam) ~ sigma_off * phi_bar(lam) * ||(1/N) M^T a||_2 on exact v1.3 Stage 2 50 chips
    from core_v15 import make_rng_v13
    W13_s2_m3, _ = reconstruct_v13_stage2_chips(ring200, 50)
    a_proj_norm = np.empty(50, dtype=np.float64)
    for cid in range(50):
        rng_s2 = make_rng_v13(2, 2, 2, chip_id=cid)
        _ = rng_s2.standard_normal(200)  # xi_r
        _ = rng_s2.standard_normal(200)  # xi_c
        a_vec = rng_s2.standard_normal(200)
        _ = rng_s2.standard_normal(200)  # b
        a_proj_norm[cid] = float(np.linalg.norm((M200.T @ a_vec) / 200.0))
    # Nominal steady-state mean firing phi_bar(lam) on ideal ring at r*
    th_grid = 2.0 * np.pi * np.arange(200, dtype=np.float64) / 200.0
    x_nom = float(ring200["r_star"]) * np.sqrt(2.0) * np.cos(th_grid)
    m3_a1_scaling = {}
    for lam_v in (0.25, 0.50, 1.00):
        h_nom = np.tanh(x_nom) + lam_v * np.abs(np.tanh(x_nom))
        phi_bar = float(np.mean(h_nom))
        pred_drive = 0.50 * phi_bar * a_proj_norm
        full_dc_norm = np.array([float(np.linalg.norm((M200.T @ (W13_s2_m3[c] @ (phi_bar * np.ones(200)))) / 200.0)) for c in range(50)])
        h_lam = extract_64angle_harmonics_mlx(W13_s2_m3, "B0", None, ring200, lam=lam_v, batch_size=50)
        obs_a1 = h_lam["A1_deg"]
        r_a = float(np.corrcoef(pred_drive, obs_a1)[0, 1])
        r_full = float(np.corrcoef(full_dc_norm, obs_a1)[0, 1])
        pred_a1_deg = (10.0 / float(ring200["r_star"])) * pred_drive * (180.0 / np.pi)
        full_a1_deg = (10.0 / float(ring200["r_star"])) * full_dc_norm * (180.0 / np.pi)
        m3_a1_scaling[f"{lam_v:.2f}"] = {
            "phi_bar": phi_bar,
            "obs_A1_med_deg": float(np.median(obs_a1)),
            "pred_off_only_A1_med_deg": float(np.median(pred_a1_deg)),
            "pred_full_dc_A1_med_deg": float(np.median(full_a1_deg)),
            "pearson_r_off_only": r_a,
            "pearson_r_full_dc": r_full,
        }
        print(f"  M3(b) A1 scaling lam={lam_v:.2f}: phi_bar={phi_bar:.4f}, full_dc={np.median(full_a1_deg):.2f} deg (r={r_full:.4f}), obs={np.median(obs_a1):.2f} deg")

    out["M3b_m5_error_bound"] = {
        "n_total_random_C": 25,
        "records": err_records,
        "loglog_slope_d8_param_err": slope_d8,
        "loglog_slope_it2_param_err": slope_it2,
        "A1_odd_breaking_scaling_v13_S2_n50": m3_a1_scaling,
    }
    print(f"  Empirical log-log scaling order: Direct8 slope={slope_d8:.2f}, Direct8_iter2 slope={slope_it2:.2f}")

    # =========================================================================
    # 2. M4(a): 8-bit Readout Quantization on z_T ([-2.5, 2.5], step=5/255)
    # =========================================================================
    print("\n=== [2/7] M4(a): 8-bit Readout Quantization (Strong n=100 & lam=0.25 n=50) ===")
    W13, _ = reconstruct_v13_stage1_strong_chips(ring200, 100)
    z8_fp = rollout_hold_z_mlx(W13, "B0", None, TRAIN_ANGLES_DEG, ring200, batch_size=100)
    z8_q8 = rollout_hold_z_mlx(W13, "B0", None, TRAIN_ANGLES_DEG, ring200, batch_size=100, readout_bits=8, readout_vmax=2.5)
    f_fp = direct_from_z_safe(z8_fp, float(ring200["r_star"]), bias=False)
    f_q8 = direct_from_z_safe(z8_q8, float(ring200["r_star"]), bias=False)
    p_fp = np.stack([f_fp["C"][:, 0, 0], f_fp["C"][:, 0, 1]], axis=1).astype(np.float32)
    p_q8 = np.stack([f_q8["C"][:, 0, 0], f_q8["C"][:, 0, 1]], axis=1).astype(np.float32)
    ev_d8_fp = evaluate_static_and_s30_mlx(W13, "Direct8", p_fp, s30, ring200, batch_size=100)
    ev_d8_q8 = evaluate_static_and_s30_mlx(W13, "Direct8", p_q8, s30, ring200, batch_size=100)

    # Also B1_sym2@1600 trained under 8-bit readout quantization (3 seeds/chip = 300 runs)
    W13_r3 = np.repeat(W13, 3, axis=0)
    alphabet = np.array([-1.0, 1.0], dtype=np.float32)
    rad_q8 = np.empty((50, 300, 2, 2), dtype=np.float32)
    for idx in range(300):
        rad_q8[:, idx, :, :] = make_rng_v15(4, 1, 3, idx // 3, 1, idx % 3).choice(alphabet, size=(50, 2, 2))
    sn_spsa_q8 = run_scalar_spsa_mlx(W13_r3, "B1_sym2", np.zeros((300, 2), dtype=np.float32), ring200, a0=0.1, c0=0.005, rademacher_all=rad_q8, total_steps=50, snapshot_steps=(50,), batch_size=100, readout_bits=8)
    ev_spsa_q8 = evaluate_static_and_s30_mlx(W13_r3, "B1_sym2", sn_spsa_q8[50], s30, ring200, batch_size=100)
    spsa_q8_chip = ev_spsa_q8["s30_seq_pass_pct"].reshape(100, 3).mean(axis=1)

    # lam=0.25 (v1.3 S2 exact 50 chips): Direct8+bias under 8-bit readout quantization
    W13_s2, _ = reconstruct_v13_stage2_chips(ring200, 50)
    z8_s2_fp = rollout_hold_z_mlx(W13_s2, "B0", None, TRAIN_ANGLES_DEG, ring200, lam=0.25, batch_size=50)
    z8_s2_q8 = rollout_hold_z_mlx(W13_s2, "B0", None, TRAIN_ANGLES_DEG, ring200, lam=0.25, batch_size=50, readout_bits=8, readout_vmax=2.5)
    f_s2_fp = direct_from_z_safe(z8_s2_fp, float(ring200["r_star"]), bias=True)
    f_s2_q8 = direct_from_z_safe(z8_s2_q8, float(ring200["r_star"]), bias=True)
    p_s2_fp = np.concatenate([np.stack([f_s2_fp["C"][:, 0, 0], f_s2_fp["C"][:, 0, 1]], axis=1), f_s2_fp["d"]], axis=1).astype(np.float32)
    p_s2_q8 = np.concatenate([np.stack([f_s2_q8["C"][:, 0, 0], f_s2_q8["C"][:, 0, 1]], axis=1), f_s2_q8["d"]], axis=1).astype(np.float32)
    ev_s2_fp = evaluate_static_and_s30_mlx(W13_s2, "Direct8+bias", p_s2_fp, s30, ring200, lam=0.25, batch_size=50)
    ev_s2_q8 = evaluate_static_and_s30_mlx(W13_s2, "Direct8+bias", p_s2_q8, s30, ring200, lam=0.25, batch_size=50)

    out["M4a_8bit_readout"] = {
        "strong_n100_Direct8_fp32": summarize_array_boot(ev_d8_fp["s30_seq_pass_pct"]),
        "strong_n100_Direct8_8bit": summarize_array_boot(ev_d8_q8["s30_seq_pass_pct"]),
        "strong_n100_Direct8_8bit_minus_fp32": summarize_paired_pp(ev_d8_q8["s30_seq_pass_pct"], ev_d8_fp["s30_seq_pass_pct"]),
        "strong_n100_B1_sym2_1600_8bit": summarize_array_boot(spsa_q8_chip),
        "lam0p25_n50_Direct8bias_fp32": summarize_array_boot(ev_s2_fp["s30_seq_pass_pct"]),
        "lam0p25_n50_Direct8bias_8bit": summarize_array_boot(ev_s2_q8["s30_seq_pass_pct"]),
        "lam0p25_n50_Direct8bias_8bit_minus_fp32": summarize_paired_pp(ev_s2_q8["s30_seq_pass_pct"], ev_s2_fp["s30_seq_pass_pct"]),
    }
    print(
        f"  Strong Direct8: fp32={np.mean(ev_d8_fp['s30_seq_pass_pct']):.2f}% -> 8-bit={np.mean(ev_d8_q8['s30_seq_pass_pct']):.2f}% "
        f"(diff={out['M4a_8bit_readout']['strong_n100_Direct8_8bit_minus_fp32']['mean_diff']:+.2f} pp) | "
        f"B1_sym2@1600 8-bit={np.mean(spsa_q8_chip):.2f}% | "
        f"lam=0.25 Direct8+bias: fp32={np.mean(ev_s2_fp['s30_seq_pass_pct']):.2f}% -> 8-bit={np.mean(ev_s2_q8['s30_seq_pass_pct']):.2f}%"
    )

    # =========================================================================
    # 3. M4(b) & Q4: Step-Wise Dynamical Process Noise + Multi-Repeat Averaging
    # =========================================================================
    print("\n=== [3/7] M4(b) & Q4: Dynamical Process Noise (Direct4 vs Direct8 & Repeat R=1,4,8) ===")
    m4b_res = {}
    for s_idx, sig in enumerate((0.02, 0.05, 0.10)):
        rng_n = make_rng_v15(4, 20 + s_idx, 5, chip_id=0)
        z_rep = rollout_hold_z_noisy_mlx(W13, TRAIN_ANGLES_DEG, ring200, sigma_dyn=sig, rng=rng_n, n_repeats=8, batch_size=100)
        p_d4_r1, _ = direct_from_repeated_z(z_rep[:, :1], float(ring200["r_star"]), 4)
        p_d8_r1, _ = direct_from_repeated_z(z_rep[:, :1], float(ring200["r_star"]), 8)
        p_d8_r4, _ = direct_from_repeated_z(z_rep[:, :4], float(ring200["r_star"]), 8)
        p_d8_r8, _ = direct_from_repeated_z(z_rep[:, :8], float(ring200["r_star"]), 8)
        ev_d4_1 = evaluate_static_and_s30_mlx(W13, "Direct4", p_d4_r1, s30, ring200, batch_size=100)
        ev_d8_1 = evaluate_static_and_s30_mlx(W13, "Direct8", p_d8_r1, s30, ring200, batch_size=100)
        ev_d8_4 = evaluate_static_and_s30_mlx(W13, "Direct8", p_d8_r4, s30, ring200, batch_size=100)
        ev_d8_8 = evaluate_static_and_s30_mlx(W13, "Direct8", p_d8_r8, s30, ring200, batch_size=100)
        diff_4_8 = summarize_paired_pp(ev_d4_1["s30_seq_pass_pct"], ev_d8_1["s30_seq_pass_pct"])
        diff_r8_r1 = summarize_paired_pp(ev_d8_8["s30_seq_pass_pct"], ev_d8_1["s30_seq_pass_pct"])
        m4b_res[f"{sig:.2f}"] = {
            "Direct4_R1": summarize_array_boot(ev_d4_1["s30_seq_pass_pct"]),
            "Direct8_R1": summarize_array_boot(ev_d8_1["s30_seq_pass_pct"]),
            "Direct8_R4": summarize_array_boot(ev_d8_4["s30_seq_pass_pct"]),
            "Direct8_R8": summarize_array_boot(ev_d8_8["s30_seq_pass_pct"]),
            "Direct4_minus_Direct8_R1": diff_4_8,
            "Direct8_R8_minus_R1": diff_r8_r1,
        }
        print(
            f"  sigma_dyn={sig:.2f}: D4(R=1)={np.mean(ev_d4_1['s30_seq_pass_pct']):.2f}% | "
            f"D8(R=1)={np.mean(ev_d8_1['s30_seq_pass_pct']):.2f}% | D8(R=4)={np.mean(ev_d8_4['s30_seq_pass_pct']):.2f}% | "
            f"D8(R=8)={np.mean(ev_d8_8['s30_seq_pass_pct']):.2f}% | D4-D8={diff_4_8['mean_diff']:+.2f} [{diff_4_8['ci95_mean'][0]:+.2f},{diff_4_8['ci95_mean'][1]:+.2f}]"
        )
    out["M4b_dynamical_noise"] = m4b_res

    # =========================================================================
    # 4. M4(c) Spatially Correlated Mismatch & M4(d) 6-bit Signed Bypass Quantization
    # =========================================================================
    print("\n=== [4/7] M4(c) Spatially Correlated Mismatch (n=50) & M4(d) 6-bit Bypass Quantization ===")
    W_sc = generate_spatial_corr_chips_fp64(ring200["W_q_np"], exp_id=4, sub_id=30, role_id=2, num_chips=50).astype(np.float32)
    ev_sc_b0 = evaluate_static_and_s30_mlx(W_sc, "B0", None, s30, ring200, batch_size=50)
    h_sc_b0 = extract_64angle_harmonics_mlx(W_sc, "B0", None, ring200, batch_size=50)
    z_sc = rollout_hold_z_mlx(W_sc, "B0", None, TRAIN_ANGLES_DEG, ring200, batch_size=50)
    f_sc1 = direct_from_z_safe(z_sc, float(ring200["r_star"]), bias=False)
    p_sc1 = np.stack([f_sc1["C"][:, 0, 0], f_sc1["C"][:, 0, 1]], axis=1).astype(np.float32)
    ev_sc_d8 = evaluate_static_and_s30_mlx(W_sc, "Direct8", p_sc1, s30, ring200, batch_size=50)
    z_sc2 = rollout_hold_z_mlx(W_sc, "Direct8", p_sc1, TRAIN_ANGLES_DEG, ring200, batch_size=50)
    f_sc2 = direct_from_z_safe(z_sc2, float(ring200["r_star"]), bias=False)
    p_sc2 = p_sc1 + np.stack([f_sc2["C"][:, 0, 0], f_sc2["C"][:, 0, 1]], axis=1).astype(np.float32)
    p_sc2[f_sc1["cal_failed"] | f_sc2["cal_failed"]] = 0.0
    ev_sc_it2 = evaluate_static_and_s30_mlx(W_sc, "Direct8_iter2", p_sc2, s30, ring200, batch_size=50)

    # B1_sym2@1600 & Free_rank2@6400 on spatially correlated mismatch (3 reps/chip = 150 runs)
    W_sc_r3 = np.repeat(W_sc, 3, axis=0)
    rad_sc_b1 = np.empty((50, 150, 2, 2), dtype=np.float32)
    rad_sc_fr = np.empty((200, 150, 2, 800), dtype=np.float32)
    for i in range(150):
        rad_sc_b1[:, i] = make_rng_v15(4, 31, 3, i // 3, 1, i % 3).choice(alphabet, size=(50, 2, 2))
        rad_sc_fr[:, i] = make_rng_v15(4, 32, 3, i // 3, 3, i % 3).choice(alphabet, size=(200, 2, 800))
    sn_sc_b1 = run_scalar_spsa_mlx(W_sc_r3, "B1_sym2", np.zeros((150, 2), dtype=np.float32), ring200, a0=0.3, c0=0.005, rademacher_all=rad_sc_b1, total_steps=50, snapshot_steps=(50,), batch_size=75)
    ev_sc_b1 = evaluate_static_and_s30_mlx(W_sc_r3, "B1_sym2", sn_sc_b1[50], s30, ring200, batch_size=75)
    sc_b1_chip = ev_sc_b1["s30_seq_pass_pct"].reshape(50, 3).mean(axis=1)

    th0_sc_fr = init_spsa_theta("Free_rank2", 200, 150, [make_rng_v15(4, 32, 8, i // 3, 3, i % 3) for i in range(150)])
    sn_sc_fr = run_scalar_spsa_mlx(W_sc_r3, "Free_rank2", th0_sc_fr, ring200, a0=300.0, c0=0.01, rademacher_all=rad_sc_fr, total_steps=200, snapshot_steps=(200,), batch_size=75)
    ev_sc_fr = evaluate_static_and_s30_mlx(W_sc_r3, "Free_rank2", sn_sc_fr[200], s30, ring200, batch_size=75)
    sc_fr_chip = ev_sc_fr["s30_seq_pass_pct"].reshape(50, 3).mean(axis=1)

    out["M4c_spatial_corr"] = {
        "n_chips": 50,
        "B0_harmonics": {"A2_med_deg": float(np.nanmedian(h_sc_b0["A2_deg"])), "A4_med_deg": float(np.nanmedian(h_sc_b0["A4_deg"])), "E2_med_pct": float(np.nanmedian(h_sc_b0["E2"]) * 100.0)},
        "B0": summarize_array_boot(ev_sc_b0["s30_seq_pass_pct"]),
        "Direct8": summarize_array_boot(ev_sc_d8["s30_seq_pass_pct"]),
        "Direct8_iter2": summarize_array_boot(ev_sc_it2["s30_seq_pass_pct"]),
        "B1_sym2@1600": summarize_array_boot(sc_b1_chip),
        "Free_rank2@6400": summarize_array_boot(sc_fr_chip),
        "Free6400_minus_Direct8": summarize_paired_pp(sc_fr_chip, ev_sc_d8["s30_seq_pass_pct"]),
    }
    print(
        f"  Spatial-corr (n=50, B0 A2={out['M4c_spatial_corr']['B0_harmonics']['A2_med_deg']:.2f} deg, A4={out['M4c_spatial_corr']['B0_harmonics']['A4_med_deg']:.2f} deg, E2={out['M4c_spatial_corr']['B0_harmonics']['E2_med_pct']:.1f}%): "
        f"B0={np.mean(ev_sc_b0['s30_seq_pass_pct']):.2f}%, D8={np.mean(ev_sc_d8['s30_seq_pass_pct']):.2f}%, D8_it2={np.mean(ev_sc_it2['s30_seq_pass_pct']):.2f}%, "
        f"B1_sym2={np.mean(sc_b1_chip):.2f}%, Free_r2={np.mean(sc_fr_chip):.2f}%"
    )

    # M4(d): 6-bit signed bypass quantization on Direct8 (Strong n=100), Direct8+bias (lam=0.25 n=50), Free_rank2 (1B g=0.8 n=30)
    p_d8_q6 = np.array([quantize_sym_np(p_fp[i], bits=6, vmax=max(float(np.max(np.abs(p_fp[i]))), 1e-6)) for i in range(100)], dtype=np.float32)
    ev_d8_q6 = evaluate_static_and_s30_mlx(W13, "Direct8", p_d8_q6, s30, ring200, batch_size=100)
    p_s2_q6 = np.empty_like(p_s2_fp)
    for i in range(50):
        p_s2_q6[i, :2] = quantize_sym_np(p_s2_fp[i, :2], bits=6, vmax=max(float(np.max(np.abs(p_s2_fp[i, :2]))), 1e-6))
        p_s2_q6[i, 2:] = quantize_sym_np(p_s2_fp[i, 2:], bits=6, vmax=max(float(np.max(np.abs(p_s2_fp[i, 2:]))), 1e-6))
    ev_s2_q6 = evaluate_static_and_s30_mlx(W13_s2, "Direct8+bias", p_s2_q6, s30, ring200, lam=0.25, batch_size=50)

    # Free_rank2@6400 on v1.4 Track 1B g=0.8 (30 chips x 3 reps) quantized to 6-bit signed U and V
    W14_1b08, _ = reconstruct_v14_stage1_chips(ring200, "1B_StrongRowCol_Bulk", 0.8, 30)
    W14_r3 = np.repeat(W14_1b08, 3, axis=0)
    th0_1b = init_spsa_theta("Free_rank2", 200, 90, [make_rng_v15(4, 40, 8, i // 3, 3, i % 3) for i in range(90)])
    rad_1b = np.empty((200, 90, 2, 800), dtype=np.float32)
    for i in range(90):
        rad_1b[:, i] = make_rng_v15(4, 40, 3, i // 3, 3, i % 3).choice(alphabet, size=(200, 2, 800))
    sn_1b = run_scalar_spsa_mlx(W14_r3, "Free_rank2", th0_1b, ring200, a0=300.0, c0=0.01, rademacher_all=rad_1b, total_steps=200, snapshot_steps=(200,), batch_size=90)
    ev_1b_fp = evaluate_static_and_s30_mlx(W14_r3, "Free_rank2", sn_1b[200], s30, ring200, batch_size=90)
    p_1b_q6 = np.empty_like(sn_1b[200])
    for i in range(90):
        p_1b_q6[i, :400] = quantize_sym_np(sn_1b[200][i, :400], bits=6)
        p_1b_q6[i, 400:] = quantize_sym_np(sn_1b[200][i, 400:], bits=6)
    ev_1b_q6 = evaluate_static_and_s30_mlx(W14_r3, "Free_rank2", p_1b_q6, s30, ring200, batch_size=90)
    fr1b_fp_c = ev_1b_fp["s30_seq_pass_pct"].reshape(30, 3).mean(axis=1)
    fr1b_q6_c = ev_1b_q6["s30_seq_pass_pct"].reshape(30, 3).mean(axis=1)

    out["M4d_6bit_bypass"] = {
        "Direct8_strong_n100_fp32": summarize_array_boot(ev_d8_fp["s30_seq_pass_pct"]),
        "Direct8_strong_n100_6bit": summarize_array_boot(ev_d8_q6["s30_seq_pass_pct"]),
        "Direct8_6bit_minus_fp32": summarize_paired_pp(ev_d8_q6["s30_seq_pass_pct"], ev_d8_fp["s30_seq_pass_pct"]),
        "Direct8bias_lam0p25_n50_fp32": summarize_array_boot(ev_s2_fp["s30_seq_pass_pct"]),
        "Direct8bias_lam0p25_n50_6bit": summarize_array_boot(ev_s2_q6["s30_seq_pass_pct"]),
        "Direct8bias_6bit_minus_fp32": summarize_paired_pp(ev_s2_q6["s30_seq_pass_pct"], ev_s2_fp["s30_seq_pass_pct"]),
        "Free_rank2_1B_g0p8_n30_fp32": summarize_array_boot(fr1b_fp_c),
        "Free_rank2_1B_g0p8_n30_6bit": summarize_array_boot(fr1b_q6_c),
        "Free_rank2_6bit_minus_fp32": summarize_paired_pp(fr1b_q6_c, fr1b_fp_c),
    }
    print(
        f"  6-bit bypass quant: D8 diff={out['M4d_6bit_bypass']['Direct8_6bit_minus_fp32']['mean_diff']:+.2f} pp | "
        f"D8+bias diff={out['M4d_6bit_bypass']['Direct8bias_6bit_minus_fp32']['mean_diff']:+.2f} pp | "
        f"Free_r2(1B g=0.8) {np.mean(fr1b_fp_c):.2f}% -> {np.mean(fr1b_q6_c):.2f}% ({out['M4d_6bit_bypass']['Free_rank2_6bit_minus_fp32']['mean_diff']:+.2f} pp)"
    )

    # =========================================================================
    # 5. M5(a-b): Finite-N Expanded n_chip=30/scale (N=100,200,300,1000,2000)
    #    for both Strong RowCol (g_bulk=0) AND Pure Bulk 1A (g_bulk=0.5)
    # =========================================================================
    print("\n=== [5/7] M5(a-b): Finite-N Expansion (n_chip=30, N=100..2000, RowCol g=0 & Pure Bulk g=0.5) ===")
    Ns_m5 = [100, 200, 300, 1000, 2000]
    m5_res: Dict[str, object] = {"Ns": Ns_m5, "n_chips": 30, "M5a_RowCol_g0": {}, "M5b_PureBulk_g0p5": {}}
    a2_raw_a, a2_raw_b = {}, {}
    for N_val in Ns_m5:
        ringN = build_ideal_ring(N_val, w_bits=4)
        bsN = 30 if N_val <= 300 else (10 if N_val == 1000 else 5)
        W_rc = generate_v15_rowcol_fp64(ringN["W_q_np"], exp_id=5, sub_id=N_val, role_id=2, num_chips=30).astype(np.float32)
        Z_pb = generate_v15_bulk_Z_fp64(N_val, exp_id=5, sub_id=N_val, role_id=5, num_chips=30)
        W_pb = (ringN["W_q_np"][None, :, :] + (0.5 / math.sqrt(N_val)) * Z_pb).astype(np.float32)

        for key_name, W_set, store_a2 in (("M5a_RowCol_g0", W_rc, a2_raw_a), ("M5b_PureBulk_g0p5", W_pb, a2_raw_b)):
            ev0 = evaluate_static_and_s30_mlx(W_set, "B0", None, s30, ringN, batch_size=bsN)
            h0 = extract_64angle_harmonics_mlx(W_set, "B0", None, ringN, batch_size=bsN)
            z8 = rollout_hold_z_mlx(W_set, "B0", None, TRAIN_ANGLES_DEG, ringN, batch_size=bsN)
            f1 = direct_from_z_safe(z8, float(ringN["r_star"]), bias=False)
            p1 = np.stack([f1["C"][:, 0, 0], f1["C"][:, 0, 1]], axis=1).astype(np.float32)
            ev1 = evaluate_static_and_s30_mlx(W_set, "Direct8", p1, s30, ringN, batch_size=bsN)
            h1 = extract_64angle_harmonics_mlx(W_set, "Direct8", p1, ringN, batch_size=bsN)
            z8_2 = rollout_hold_z_mlx(W_set, "Direct8", p1, TRAIN_ANGLES_DEG, ringN, batch_size=bsN)
            f2 = direct_from_z_safe(z8_2, float(ringN["r_star"]), bias=False)
            p2 = p1 + np.stack([f2["C"][:, 0, 0], f2["C"][:, 0, 1]], axis=1).astype(np.float32)
            p2[f1["cal_failed"] | f2["cal_failed"]] = 0.0
            ev2 = evaluate_static_and_s30_mlx(W_set, "Direct8_iter2", p2, s30, ringN, batch_size=bsN)

            store_a2[N_val] = h0["A2_deg"]
            m5_res[key_name][str(N_val)] = {
                "B0_A2": summarize_array_boot(h0["A2_deg"]),
                "B0_A4": summarize_array_boot(h0["A4_deg"]),
                "B0_S30": summarize_array_boot(ev0["s30_seq_pass_pct"]),
                "Direct8_S30": summarize_array_boot(ev1["s30_seq_pass_pct"]),
                "Direct8_static_pct": float(np.mean(ev1["static_pass"]) * 100.0),
                "Direct8_A2": summarize_array_boot(h1["A2_deg"]),
                "Direct8_iter2_S30": summarize_array_boot(ev2["s30_seq_pass_pct"]),
                "Direct8_minus_B0": summarize_paired_pp(ev1["s30_seq_pass_pct"], ev0["s30_seq_pass_pct"]),
            }
            print(
                f"  {key_name:17s} N={N_val:4d}: B0 A2={np.median(h0['A2_deg']):5.2f} deg (A4={np.median(h0['A4_deg']):4.2f}), "
                f"B0 S30={np.mean(ev0['s30_seq_pass_pct']):5.2f}% -> D8={np.mean(ev1['s30_seq_pass_pct']):5.2f}% (it2={np.mean(ev2['s30_seq_pass_pct']):5.2f}%)"
            )

    # Compute 4-point (100..1000) and 5-point (100..2000) slopes with chip-bootstrap 95% CI
    rng_sl = make_rng_v15(5, 99, 6, chip_id=0)
    m5_fits = {}
    for label, store in (("M5a_RowCol_g0", a2_raw_a), ("M5b_PureBulk_g0p5", a2_raw_b)):
        m5_fits[label] = {}
        for tag, n_list in (("4pt_100_to_1000", [100, 200, 300, 1000]), ("5pt_100_to_2000", [100, 200, 300, 1000, 2000])):
            logN = np.log(np.array(n_list, dtype=np.float64))
            arrs = [store[n] for n in n_list]
            meds = np.array([np.median(a) for a in arrs])
            poly = np.polyfit(logN, np.log(meds), 1)
            alpha_pt = -float(poly[0])
            pred = np.polyval(poly, logN)
            ss_res = float(np.sum((np.log(meds) - pred) ** 2))
            ss_tot = float(np.sum((np.log(meds) - np.mean(np.log(meds))) ** 2))
            r2 = 1.0 - ss_res / ss_tot
            bsl = np.empty(10000, dtype=np.float64)
            for b in range(10000):
                bm = np.array([np.median(a[rng_sl.integers(0, len(a), size=len(a))]) for a in arrs])
                bsl[b] = -np.polyfit(logN, np.log(bm), 1)[0]
            lo, hi = np.percentile(bsl, [2.5, 97.5])
            m5_fits[label][tag] = {"alpha": alpha_pt, "r2": r2, "ci95": [float(lo), float(hi)]}
            print(f"  Slope {label} ({tag}): alpha={alpha_pt:.3f} (R2={r2:.4f}), 95% CI [{lo:.3f}, {hi:.3f}]")
    m5_res["scaling_fits"] = m5_fits
    out["M5_finite_N"] = m5_res

    # =========================================================================
    # 6. H3: BrainScaleS-2 Aligned Simulation Baseline (N=128, n_chip=50)
    # =========================================================================
    print("\n=== [6/7] H3: BrainScaleS-2 Aligned Baseline (N=128, 6b W, 5b u-split in, 8b CADC, n=50) ===")
    ring128 = build_ideal_ring(128, w_bits=6)
    n_bss = 50
    W_pos = generate_v15_rowcol_fp64(ring128["W_q_np"], exp_id=6, sub_id=1, role_id=2, num_chips=n_bss, sigma_rc=0.20, sigma_off=0.25)
    W_neg = generate_v15_rowcol_fp64(ring128["W_q_np"], exp_id=6, sub_id=2, role_id=2, num_chips=n_bss, sigma_rc=0.20, sigma_off=0.25)
    # Per-chip CADC neuron offset (breaks odd symmetry!)
    cadc_off = np.empty((n_bss, 128), dtype=np.float32)
    for cid in range(n_bss):
        cadc_off[cid] = make_rng_v15(6, 3, 2, chip_id=cid).normal(0.0, 0.04, size=128).astype(np.float32)
    W_pos_T_mx = mx.swapaxes(mx.array(W_pos.astype(np.float32)), -1, -2)
    W_neg_T_mx = mx.swapaxes(mx.array(W_neg.astype(np.float32)), -1, -2)
    cadc_off_mx = mx.array(cadc_off)

    rng_bss_read = make_rng_v15(6, 4, 5, chip_id=0)
    ev_bss_b0 = run_bss2_hold_and_s30(W_pos_T_mx, W_neg_T_mx, cadc_off_mx, "B0", None, ring128, s30, sigma_read=0.02, rng=rng_bss_read)
    z_tr_bss = ev_bss_b0["z_tr_noisy"]  # (50, 8, 2)
    f_b4 = direct_from_z_safe(z_tr_bss[:, :4, :], float(ring128["r_star"]), bias=False)
    f_b8 = direct_from_z_safe(z_tr_bss, float(ring128["r_star"]), bias=False)
    f_b8b = direct_from_z_safe(z_tr_bss, float(ring128["r_star"]), bias=True)
    p_b4 = np.concatenate([np.stack([f_b4["C"][:, 0, 0], f_b4["C"][:, 0, 1]], axis=1), np.zeros((n_bss, 2))], axis=1)
    p_b8 = np.concatenate([np.stack([f_b8["C"][:, 0, 0], f_b8["C"][:, 0, 1]], axis=1), np.zeros((n_bss, 2))], axis=1)
    p_b8b = np.concatenate([np.stack([f_b8b["C"][:, 0, 0], f_b8b["C"][:, 0, 1]], axis=1), f_b8b["d"]], axis=1)

    ev_bss_d4 = run_bss2_hold_and_s30(W_pos_T_mx, W_neg_T_mx, cadc_off_mx, "Direct4", p_b4, ring128, s30, sigma_read=0.0)
    ev_bss_d8 = run_bss2_hold_and_s30(W_pos_T_mx, W_neg_T_mx, cadc_off_mx, "Direct8", p_b8, ring128, s30, sigma_read=0.0)
    ev_bss_d8b = run_bss2_hold_and_s30(W_pos_T_mx, W_neg_T_mx, cadc_off_mx, "Direct8+bias", p_b8b, ring128, s30, sigma_read=0.0)

    # Also test P2 across 10 independent readout-noise draws per chip to get crisp D8 vs D4 estimate
    d4_noise_s30 = np.zeros((10, n_bss), dtype=np.float64)
    d8_noise_s30 = np.zeros((10, n_bss), dtype=np.float64)
    d8b_noise_s30 = np.zeros((10, n_bss), dtype=np.float64)
    for draw in range(10):
        rng_dr = make_rng_v15(6, 5, 5, chip_id=draw)
        z_dr = quantize_sym_np(ev_bss_b0["z_tr_clean"] + rng_dr.normal(0.0, 0.04, size=ev_bss_b0["z_tr_clean"].shape), bits=8, vmax=2.5)
        f4_d = direct_from_z_safe(z_dr[:, :4, :], float(ring128["r_star"]), bias=False)
        f8_d = direct_from_z_safe(z_dr, float(ring128["r_star"]), bias=False)
        f8b_d = direct_from_z_safe(z_dr, float(ring128["r_star"]), bias=True)
        d4_noise_s30[draw] = run_bss2_hold_and_s30(W_pos_T_mx, W_neg_T_mx, cadc_off_mx, "Direct4", np.concatenate([np.stack([f4_d["C"][:, 0, 0], f4_d["C"][:, 0, 1]], axis=1), np.zeros((n_bss, 2))], axis=1), ring128, s30, sigma_read=0.0)["s30_seq_pass_pct"]
        d8_noise_s30[draw] = run_bss2_hold_and_s30(W_pos_T_mx, W_neg_T_mx, cadc_off_mx, "Direct8", np.concatenate([np.stack([f8_d["C"][:, 0, 0], f8_d["C"][:, 0, 1]], axis=1), np.zeros((n_bss, 2))], axis=1), ring128, s30, sigma_read=0.0)["s30_seq_pass_pct"]
        d8b_noise_s30[draw] = run_bss2_hold_and_s30(W_pos_T_mx, W_neg_T_mx, cadc_off_mx, "Direct8+bias", np.concatenate([np.stack([f8b_d["C"][:, 0, 0], f8b_d["C"][:, 0, 1]], axis=1), f8b_d["d"]], axis=1), ring128, s30, sigma_read=0.0)["s30_seq_pass_pct"]

    d8b_minus_d8 = summarize_paired_pp(ev_bss_d8b["s30_seq_pass_pct"], ev_bss_d8["s30_seq_pass_pct"])
    d8_minus_d4_noisy = summarize_paired_pp(d8_noise_s30.mean(axis=0), d4_noise_s30.mean(axis=0))
    d8b_minus_b0 = summarize_paired_pp(ev_bss_d8b["s30_seq_pass_pct"], ev_bss_b0["s30_seq_pass_pct"])
    out["H3_BrainScaleS2_N128"] = {
        "n_chips": n_bss,
        "B0": {**summarize_array_boot(ev_bss_b0["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_bss_b0["static_pass"]) * 100.0)},
        "Direct4_single_draw": {**summarize_array_boot(ev_bss_d4["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_bss_d4["static_pass"]) * 100.0)},
        "Direct8_single_draw": {**summarize_array_boot(ev_bss_d8["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_bss_d8["static_pass"]) * 100.0)},
        "Direct8_bias_single_draw": {**summarize_array_boot(ev_bss_d8b["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_bss_d8b["static_pass"]) * 100.0)},
        "P1_Direct8bias_minus_Direct8": d8b_minus_d8,
        "P2_10draw_sigma0p04_Direct8_minus_Direct4": d8_minus_d4_noisy,
        "P3_Direct8bias_minus_B0": d8b_minus_b0,
        "predictions_supported": {
            "P1": bool(d8b_minus_d8["ci95_mean"][0] > 0.0),
            "P2": bool(d8_minus_d4_noisy["ci95_mean"][0] > 0.0),
            "P3": bool(np.mean(ev_bss_d8b["static_pass"]) * 100.0 > 80.0 and d8b_minus_b0["ci95_mean"][0] > 0.0),
        },
    }
    print(
        f"  BSS-2 N=128 (n=50): B0={np.mean(ev_bss_b0['s30_seq_pass_pct']):.2f}% (St {np.mean(ev_bss_b0['static_pass'])*100:.1f}%) | "
        f"D8={np.mean(ev_bss_d8['s30_seq_pass_pct']):.2f}% (St {np.mean(ev_bss_d8['static_pass'])*100:.1f}%) | "
        f"D8+bias={np.mean(ev_bss_d8b['s30_seq_pass_pct']):.2f}% (St {np.mean(ev_bss_d8b['static_pass'])*100:.1f}%) | "
        f"P1 D8b-D8={d8b_minus_d8['mean_diff']:+.2f} [{d8b_minus_d8['ci95_mean'][0]:+.2f},{d8b_minus_d8['ci95_mean'][1]:+.2f}] | "
        f"P2(10dr) D8-D4={d8_minus_d4_noisy['mean_diff']:+.2f} [{d8_minus_d4_noisy['ci95_mean'][0]:+.2f},{d8_minus_d4_noisy['ci95_mean'][1]:+.2f}]"
    )

    # =========================================================================
    # 7. m12 (B2@N=1000 Train vs Holdout Curve Diagnosis) & Q5 (Pulse Width T_pulse=25)
    # =========================================================================
    print("\n=== [7/7] m12: B2@N=1000 Chip-6 Diagnosis & Q5: Pulse Width T_pulse=15 vs 25 ===")
    ring1000 = build_ideal_ring(1000, w_bits=4)
    # Reconstruct exact v1.4 Stage 2 N=1000 10 confirmation chips & B2 SPSA trajectories (a0=100, c0=0.01, 5 reps)
    W1000 = np.empty((10, 1000, 1000), dtype=np.float32)
    for cid in range(10):
        rng_c = make_rng_v14(2, 1000, 2, chip_id=cid)
        xi_r, xi_c, a, b = rng_c.standard_normal(1000), rng_c.standard_normal(1000), rng_c.standard_normal(1000), rng_c.standard_normal(1000)
        W1000[cid] = ((1.0 + 0.30 * xi_r)[:, None] * ring1000["W_q_np"] * (1.0 + 0.30 * xi_c)[None, :] + (0.50 / 1000.0) * (a[:, None] + b[None, :])).astype(np.float32)
    W1000_r5 = np.repeat(W1000, 5, axis=0)
    rad1000 = np.empty((200, 50, 2, 2000), dtype=np.float32)
    for idx in range(50):
        cid, rep = idx // 5, idx % 5
        rad1000[:, idx] = make_rng_v14(2, 1000, 3, chip_id=cid, arm_id=2, rep=rep).choice(alphabet, size=(200, 2, 2000))
    sn_steps = (10, 25, 50, 100, 150, 200)
    sn1000 = run_scalar_spsa_mlx(W1000_r5, "B2", np.zeros((50, 2000), dtype=np.float32), ring1000, a0=100.0, c0=0.01, rademacher_all=rad1000, total_steps=200, snapshot_steps=sn_steps, batch_size=10)

    # Evaluate train loss (8 train angles), held-out static loss (8 held-out angles), static drift, and S30 per step
    r_star_1k = float(ring1000["r_star"])
    r_arr_1k = mx.array(r_star_1k, dtype=mx.float32)
    X0_tr1k, cos_tr1k, sin_tr1k = make_initial_states(TRAIN_ANGLES_DEG, ring1000["M_np"], r_star_1k)
    X0_te1k, cos_te1k, sin_te1k = make_initial_states(TEST_ANGLES_DEG, ring1000["M_np"], r_star_1k)
    loss_fn_1k = get_compiled_scalar_loss("B2", 1000)

    def eval_losses_1k(th_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lt, lh = np.empty(50), np.empty(50)
        for s0 in range(0, 50, 10):
            s1 = s0 + 10
            WT = mx.swapaxes(mx.array(W1000_r5[s0:s1]), -1, -2)
            th = mx.array(th_np[s0:s1])[:, None, :]
            a = loss_fn_1k(WT, th, X0_tr1k, ring1000["M_mx"], ring1000["M_T_mx"], cos_tr1k, sin_tr1k, r_arr_1k)[:, 0]
            b = loss_fn_1k(WT, th, X0_te1k, ring1000["M_mx"], ring1000["M_T_mx"], cos_te1k, sin_te1k, r_arr_1k)[:, 0]
            mx.eval(a, b)
            lt[s0:s1] = np.array(a, dtype=np.float64)
            lh[s0:s1] = np.array(b, dtype=np.float64)
        return lt.reshape(10, 5).mean(axis=1), lh.reshape(10, 5).mean(axis=1)

    m12_curve = []
    for st in sn_steps:
        lt_c, lh_c = eval_losses_1k(sn1000[st])
        ev_c = evaluate_static_and_s30_mlx(W1000_r5, "B2", sn1000[st], s30, ring1000, batch_size=10)
        s30_c = ev_c["s30_seq_pass_pct"].reshape(10, 5).mean(axis=1)
        dr_c = ev_c["static_max_drift_deg"].reshape(10, 5).mean(axis=1)
        m12_curve.append({
            "step": st,
            "traj": st * 32,
            "all10_s30_mean": float(np.mean(s30_c)),
            "chip6_train_loss": float(lt_c[6]),
            "chip6_holdout_loss": float(lh_c[6]),
            "chip6_holdout_drift_deg": float(dr_c[6]),
            "chip6_s30_pct": float(s30_c[6]),
            "chip5_train_loss": float(lt_c[5]),
            "chip5_holdout_loss": float(lh_c[5]),
            "chip5_s30_pct": float(s30_c[5]),
            "others8_train_loss": float(np.mean([lt_c[i] for i in range(10) if i not in (5, 6)])),
            "others8_holdout_loss": float(np.mean([lh_c[i] for i in range(10) if i not in (5, 6)])),
        })
        print(
            f"  B2@N=1000 step={st:3d} ({st*32:4d} traj): all10={np.mean(s30_c):5.2f}% | "
            f"chip6 L_tr={lt_c[6]:.5f}, L_ho={lh_c[6]:.5f}, drift={dr_c[6]:5.2f} deg, S30={s30_c[6]:5.2f}% | "
            f"chip5 L_tr={lt_c[5]:.5f}, L_ho={lh_c[5]:.5f}, S30={s30_c[5]:5.2f}%"
        )
    out["m12_B2_N1000_diagnosis"] = {"curve": m12_curve}

    # Q5: Pulse-width sensitivity (T_pulse=25 vs 15) on Ideal + v1.3 S1 Strong 100 chips
    def ideal_max_hop_err(t_p: int) -> float:
        r_st = float(ring200["r_star"])
        M_n = ring200["M_np"]
        target_rad = np.deg2rad(DYN_START_DEG + np.cumsum(s30, axis=1))
        X0_s, _, _ = make_initial_states(np.array([DYN_START_DEG]), M_n, r_st)
        X = np.broadcast_to(np.array(X0_s, dtype=np.float64), (s30.shape[0], 200)).copy()
        W_id = ring200["W_ideal_np"]
        max_e = 0.0
        for h_i in range(s30.shape[1]):
            u_h = np.stack([np.cos(target_rad[:, h_i]), np.sin(target_rad[:, h_i])], axis=0)
            I_h = A_P_LOCKED * (M_n @ u_h).T
            for _ in range(t_p):
                X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_id.T + I_h)
            for _ in range(T_SETTLE):
                X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_id.T)
            z_h = (X @ M_n) / 200.0
            psi_h = np.arctan2(z_h[:, 1], z_h[:, 0])
            err_h = np.abs(np.rad2deg(np.arctan2(np.sin(psi_h - target_rad[:, h_i]), np.cos(psi_h - target_rad[:, h_i]))))
            max_e = max(max_e, float(np.max(err_h)))
        return max_e

    id_max_err_15 = ideal_max_hop_err(15)
    id_max_err_25 = ideal_max_hop_err(25)
    ev_q5_b0_25 = evaluate_static_and_s30_mlx(W13, "B0", None, s30, ring200, t_pulse=25, batch_size=100)
    ev_q5_d8_25 = evaluate_static_and_s30_mlx(W13, "Direct8", p_fp, s30, ring200, t_pulse=25, batch_size=100)
    # Run fresh B1_sym2@1600 (3 reps) on W13 for T_pulse=25 comparison
    sn_q5_b1 = run_scalar_spsa_mlx(W13_r3, "B1_sym2", np.zeros((300, 2), dtype=np.float32), ring200, a0=0.1, c0=0.005, rademacher_all=rad_q8, total_steps=50, snapshot_steps=(50,), batch_size=100, readout_bits=None)
    ev_q5_b1_15 = evaluate_static_and_s30_mlx(W13_r3, "B1_sym2", sn_q5_b1[50], s30, ring200, t_pulse=15, batch_size=100)
    ev_q5_b1_25 = evaluate_static_and_s30_mlx(W13_r3, "B1_sym2", sn_q5_b1[50], s30, ring200, t_pulse=25, batch_size=100)
    b1_15_c = ev_q5_b1_15["s30_seq_pass_pct"].reshape(100, 3).mean(axis=1)
    b1_25_c = ev_q5_b1_25["s30_seq_pass_pct"].reshape(100, 3).mean(axis=1)
    out["Q5_pulse_width_25"] = {
        "ideal_max_hop_err_deg": {"T_pulse_15": id_max_err_15, "T_pulse_25": id_max_err_25},
        "T_pulse_15": {"B0": summarize_array_boot(evaluate_static_and_s30_mlx(W13, "B0", None, s30, ring200, t_pulse=15, batch_size=100)["s30_seq_pass_pct"]), "Direct8": summarize_array_boot(ev_d8_fp["s30_seq_pass_pct"]), "B1_sym2_1600": summarize_array_boot(b1_15_c)},
        "T_pulse_25": {"B0": summarize_array_boot(ev_q5_b0_25["s30_seq_pass_pct"]), "Direct8": summarize_array_boot(ev_q5_d8_25["s30_seq_pass_pct"]), "B1_sym2_1600": summarize_array_boot(b1_25_c), "Direct8_minus_B1_sym2": summarize_paired_pp(ev_q5_d8_25["s30_seq_pass_pct"], b1_25_c)},
    }
    print(f"  Q5 Ideal max hop err: T=15 -> {id_max_err_15:.2f} deg, T=25 -> {id_max_err_25:.2f} deg")
    print(f"  Q5 T_pulse=25: B0={np.mean(ev_q5_b0_25['s30_seq_pass_pct']):.2f}%, D8={np.mean(ev_q5_d8_25['s30_seq_pass_pct']):.2f}%, B1_sym2={np.mean(b1_25_c):.2f}% (D8-B1={out['Q5_pulse_width_25']['T_pulse_25']['Direct8_minus_B1_sym2']['mean_diff']:+.2f} pp)")

    out["elapsed_sec"] = time.perf_counter() - t0
    (RES_DIR / "m3_m4_m5_h3_m12.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== [STEP 3 COMPLETE] elapsed={out['elapsed_sec']:.1f}s -> v1_5/results/m3_m4_m5_h3_m12.json ===")


if __name__ == "__main__":
    main()
