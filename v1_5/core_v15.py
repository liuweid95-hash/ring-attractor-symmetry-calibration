"""Paper 8 v1.5 core simulation engine (Apple Silicon MLX float32 + CPU float64 audit).

Covers all V3 (Round 3) experimental extensions while keeping v1.1-v1.4 strictly read-only:
  - M1: Vector-feedback low-dim LM baseline (VecLM_sym2 / VecLM_B1 / VecLM_Rplane) and
        vector-feedback high-dim Directional Gauss-Newton baseline (VecSPSA_GN for Free_rank2 & B2).
  - M2: Fine-grid regime reversal point g*(N, B) across N in {100, 200, 300}, B in {1600, 6400},
        and g_bulk in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8}.
  - M3(b) & m5: Small-perturbation error bound scaling test across 25 random C_true instances.
  - M4(a)-(d): 8-bit readout quantization, step-wise dynamical noise + multi-repeat averaging,
               spatially correlated row/col mismatch gradients, 6-bit signed bypass quantization.
  - M5(a)-(b): Expanded n_chip=30/scale finite-N sweep for g_bulk=0 and pure bulk g_bulk=0.5 (1A).
  - H3: BrainScaleS-2 aligned N=128 (6-bit signed weight, 5-bit unsigned split input, 8-bit CADC
        with offset & readout noise) hardware-baseline simulation.
  - m12: N=1000 B2 training vs. held-out static loss vs. S30 trajectory curve diagnosis.
  - Q5: Pulse-width sensitivity (T_pulse=15 vs 25).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np

V15_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = V15_ROOT.parent

# Fixed physical / protocol constants (matching v1.2-v1.4)
G_RING: float = 2.0
DT: float = 0.1
T_HOLD: int = 100
T_TOTAL: float = T_HOLD * DT  # 10.0
T_PULSE: int = 15
T_SETTLE: int = 60
A_P_LOCKED: float = 4.4719260710
DYN_START_DEG: float = 22.5
STATIC_DRIFT_THRESH_DEG: float = 15.0
STATIC_MIN_R_RATIO_THRESH: float = 0.5
DYN_ERR_THRESH_DEG: float = 15.0
DYN_MIN_R_ABS: float = 1e-4

SIGMA_RC_STRONG: float = 0.30
SIGMA_OFF_STRONG: float = 0.50

TRAIN_ANGLES_DEG = np.array([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0], dtype=np.float64)
TEST_ANGLES_DEG = np.array([22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5], dtype=np.float64)
HARM64_ANGLES_DEG = np.arange(64, dtype=np.float64) * (360.0 / 64.0)

# SPSA constants (matching v1.2-v1.4)
SPSA_Q: int = 2
TRAJ_PER_STEP: int = 32  # 2 pairs * 2 sides * 8 angles
SPSA_ALPHA: float = 0.602
SPSA_GAMMA: float = 0.101
SPSA_A_OFFSET: float = 20.0
MAX_STEP_CLIP_ELEM: float = 10.0
FREE_RANK2_CLIP_RMS: float = 0.5

# Seed root for all NEW v1.5 random streams
SEED_ROOT_V15: int = 9152026
BOOT_DRAWS: int = 10000


# =============================================================================
# Hashing, RNG, Bootstrap, and S30 Loader
# =============================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def make_rng_v15(exp_id: int, sub_id: int, role_id: int, chip_id: int = 0, arm_id: int = 0, rep: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED_ROOT_V15, exp_id, sub_id, role_id, chip_id, arm_id, rep])))


def make_rng_v13(stage: int, regime_id: int, role_id: int, chip_id: int = 0, arm_id: int = 0, rep: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([9132026, stage, regime_id, role_id, chip_id, arm_id, rep])))


def make_rng_v14(stage: int, track_or_N: int, role_id: int, chip_id: int = 0, arm_id: int = 0, rep: int = 0) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([9142026, stage, track_or_N, role_id, chip_id, arm_id, rep])))


def load_frozen_s30() -> np.ndarray:
    sp13 = json.loads((PROJECT_ROOT / "v1_3/preregistered_spec.json").read_text(encoding="utf-8"))
    return np.array(sp13["sequences"]["S30_deg"], dtype=np.float64)


_BOOT_CACHE: Dict[int, np.ndarray] = {}


def get_boot_indices_v15(n_chips: int) -> np.ndarray:
    if n_chips not in _BOOT_CACHE:
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED_ROOT_V15, 0, n_chips, 6, 0, 0, 0])))
        _BOOT_CACHE[n_chips] = rng.integers(0, n_chips, size=(BOOT_DRAWS, n_chips))
    return _BOOT_CACHE[n_chips]


def summarize_paired_pp(a_pct: np.ndarray, b_pct: np.ndarray) -> Dict[str, object]:
    a = np.asarray(a_pct, dtype=np.float64)
    b = np.asarray(b_pct, dtype=np.float64)
    diff = a - b
    idx = get_boot_indices_v15(len(diff))
    bmean = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bmean, [2.5, 97.5])
    return {
        "n_chips": int(len(diff)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "ci95_mean": [float(lo), float(hi)],
        "wins": int(np.sum(diff > 1e-12)),
        "ties": int(np.sum(np.abs(diff) <= 1e-12)),
        "losses": int(np.sum(diff < -1e-12)),
    }


def summarize_array_boot(vals: np.ndarray) -> Dict[str, object]:
    x = np.asarray(vals, dtype=np.float64)
    idx = get_boot_indices_v15(len(x))
    bmean = x[idx].mean(axis=1)
    lo, hi = np.percentile(bmean, [2.5, 97.5])
    q25, med, q75 = np.percentile(x, [25.0, 50.0, 75.0])
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "ci95_mean": [float(lo), float(hi)],
    }


# =============================================================================
# Ideal Ring, Quantizers, and Chip Generators
# =============================================================================
def quantize_sym_np(x: np.ndarray, bits: int, vmax: Optional[float] = None) -> np.ndarray:
    qmax = float((1 << (bits - 1)) - 1)
    scale_max = float(np.max(np.abs(x))) if vmax is None else float(vmax)
    if scale_max <= 0.0:
        return np.zeros_like(x)
    delta = scale_max / qmax
    return delta * np.clip(np.round(x / delta), -qmax, qmax)


def quantize_sym_mx(x: mx.array, bits: int, vmax: float) -> mx.array:
    qmax = float((1 << (bits - 1)) - 1)
    delta = float(vmax) / qmax
    return delta * mx.clip(mx.round(x / delta), -qmax, qmax)


def build_ideal_ring(N_val: int, w_bits: int = 4) -> Dict[str, object]:
    theta = 2.0 * np.pi * np.arange(N_val, dtype=np.float64) / N_val
    m1 = np.sqrt(2.0) * np.cos(theta)
    m2 = np.sqrt(2.0) * np.sin(theta)
    M = np.stack([m1, m2], axis=1)  # (N, 2)
    W_ideal = (G_RING / N_val) * (M @ M.T)
    W_q = quantize_sym_np(W_ideal, bits=w_bits)
    # Solve fixed-point radius r*
    r = 1.5
    for _ in range(250):
        r = (G_RING / N_val) * float(m1 @ np.tanh(r * m1))
    return {
        "N": int(N_val),
        "w_bits": int(w_bits),
        "theta_np": theta,
        "M_np": M,
        "W_ideal_np": W_ideal,
        "W_q_np": W_q,
        "r_star": float(r),
        "M_mx": mx.array(M.astype(np.float32)),
        "M_T_mx": mx.array(M.T.astype(np.float32)),
    }


def make_initial_states(angles_deg: np.ndarray, M_np: np.ndarray, r_star: float) -> Tuple[mx.array, mx.array, mx.array]:
    rad = np.deg2rad(angles_deg)
    cos_t = np.cos(rad)
    sin_t = np.sin(rad)
    U = np.stack([cos_t, sin_t], axis=0)  # (2, K)
    X0 = (r_star * (M_np @ U).T).astype(np.float32)  # (K, N)
    return mx.array(X0), mx.array(cos_t.astype(np.float32)), mx.array(sin_t.astype(np.float32))


def reconstruct_v13_stage1_strong_chips(ring200: Dict[str, object], num_chips: int = 100) -> Tuple[np.ndarray, List[str]]:
    """Exact bit-for-bit reconstruction of v1.3 Stage 1 Strong confirmation chips (stage=1, regime=2, role=2)."""
    W_q4 = ring200["W_q_np"]
    N_val = 200
    W_out = np.empty((num_chips, N_val, N_val), dtype=np.float32)
    hashes = []
    for cid in range(num_chips):
        rng = make_rng_v13(1, 2, 2, chip_id=cid)
        xi_r = rng.standard_normal(N_val)
        xi_c = rng.standard_normal(N_val)
        a = rng.standard_normal(N_val)
        b = rng.standard_normal(N_val)
        W_fp64 = (1.0 + 0.30 * xi_r)[:, None] * W_q4 * (1.0 + 0.30 * xi_c)[None, :] + (0.50 / N_val) * (a[:, None] + b[None, :])
        W_out[cid] = W_fp64.astype(np.float32)
        hashes.append(sha256_array(W_out[cid]))
    return W_out, hashes


def reconstruct_v13_stage2_chips(ring200: Dict[str, object], num_chips: int = 50) -> Tuple[np.ndarray, List[str]]:
    """Exact reconstruction of v1.3 Stage 2 Strong confirmation chips (stage=2, regime=2, role=2)."""
    W_q4 = ring200["W_q_np"]
    N_val = 200
    W_out = np.empty((num_chips, N_val, N_val), dtype=np.float32)
    hashes = []
    for cid in range(num_chips):
        rng = make_rng_v13(2, 2, 2, chip_id=cid)
        xi_r = rng.standard_normal(N_val)
        xi_c = rng.standard_normal(N_val)
        a = rng.standard_normal(N_val)
        b = rng.standard_normal(N_val)
        W_fp64 = (1.0 + 0.30 * xi_r)[:, None] * W_q4 * (1.0 + 0.30 * xi_c)[None, :] + (0.50 / N_val) * (a[:, None] + b[None, :])
        W_out[cid] = W_fp64.astype(np.float32)
        hashes.append(sha256_array(W_out[cid]))
    return W_out, hashes


def reconstruct_v14_stage1_chips(ring200: Dict[str, object], track: str, g_bulk: float, num_chips: int = 30) -> Tuple[np.ndarray, List[str]]:
    """Exact reconstruction of v1.4 Stage 1 confirmation chips for Track 1A or 1B at given g_bulk."""
    W_q4 = ring200["W_q_np"]
    N_val = 200
    Z_fp64 = np.empty((num_chips, N_val, N_val), dtype=np.float64)
    for cid in range(num_chips):
        rng_z = make_rng_v14(1, 0, 5, chip_id=cid)  # stage=1, track_or_N=0, role=5 (bulk_Z_confirm)
        Z_fp64[cid] = rng_z.standard_normal((N_val, N_val))
    if track == "1A_Q4_Bulk":
        W_base = np.broadcast_to(W_q4[None, :, :], (num_chips, N_val, N_val)).copy()
    elif track == "1B_StrongRowCol_Bulk":
        W_base = np.empty((num_chips, N_val, N_val), dtype=np.float64)
        for cid in range(num_chips):
            rng_c = make_rng_v14(1, 2, 2, chip_id=cid)  # stage=1, track=2, role=2 (confirm_chips)
            xi_r = rng_c.standard_normal(N_val)
            xi_c = rng_c.standard_normal(N_val)
            a = rng_c.standard_normal(N_val)
            b = rng_c.standard_normal(N_val)
            W_base[cid] = (1.0 + 0.30 * xi_r)[:, None] * W_q4 * (1.0 + 0.30 * xi_c)[None, :] + (0.50 / N_val) * (a[:, None] + b[None, :])
    else:
        raise ValueError(f"Unknown track: {track}")
    if g_bulk == 0.0:
        W_fp32 = W_base.astype(np.float32)
    else:
        W_fp32 = (W_base + (g_bulk / math.sqrt(N_val)) * Z_fp64).astype(np.float32)
    hashes = [sha256_array(W_fp32[i]) for i in range(num_chips)]
    return W_fp32, hashes


def generate_v15_rowcol_fp64(
    W_q_np: np.ndarray,
    exp_id: int,
    sub_id: int,
    role_id: int,
    num_chips: int,
    sigma_rc: float = SIGMA_RC_STRONG,
    sigma_off: float = SIGMA_OFF_STRONG,
) -> np.ndarray:
    N_val = W_q_np.shape[0]
    out = np.empty((num_chips, N_val, N_val), dtype=np.float64)
    for cid in range(num_chips):
        rng = make_rng_v15(exp_id, sub_id, role_id, chip_id=cid)
        xi_r = rng.standard_normal(N_val)
        xi_c = rng.standard_normal(N_val)
        a = rng.standard_normal(N_val)
        b = rng.standard_normal(N_val)
        out[cid] = (1.0 + sigma_rc * xi_r)[:, None] * W_q_np * (1.0 + sigma_rc * xi_c)[None, :] + (sigma_off / N_val) * (a[:, None] + b[None, :])
    return out


def generate_v15_bulk_Z_fp64(N_val: int, exp_id: int, sub_id: int, role_id: int, num_chips: int) -> np.ndarray:
    out = np.empty((num_chips, N_val, N_val), dtype=np.float64)
    for cid in range(num_chips):
        rng = make_rng_v15(exp_id, sub_id, role_id, chip_id=cid)
        out[cid] = rng.standard_normal((N_val, N_val))
    return out


def generate_spatial_corr_chips_fp64(
    W_q_np: np.ndarray,
    exp_id: int,
    sub_id: int,
    role_id: int,
    num_chips: int,
    sigma_rc: float = SIGMA_RC_STRONG,
    sigma_off: float = SIGMA_OFF_STRONG,
    corr_var_frac: float = 0.70,
) -> np.ndarray:
    """M4(c): Row/col gains with 70% variance in low-frequency spatial Fourier modes (k=1,2) + 30% i.i.d. residual."""
    N_val = W_q_np.shape[0]
    th = 2.0 * np.pi * np.arange(N_val, dtype=np.float64) / N_val
    # Unit-variance basis functions for k=1,2: sqrt(2)*cos(k*th), sqrt(2)*sin(k*th)
    basis = np.stack([np.sqrt(2.0) * np.cos(th), np.sqrt(2.0) * np.sin(th), np.sqrt(2.0) * np.cos(2 * th), np.sqrt(2.0) * np.sin(2 * th)], axis=0)  # (4, N)
    # 4 modes each with var = corr_var_frac / 4 -> total spatial gradient variance = corr_var_frac
    w_grad = math.sqrt(corr_var_frac / 4.0)
    w_iid = math.sqrt(1.0 - corr_var_frac)
    out = np.empty((num_chips, N_val, N_val), dtype=np.float64)
    for cid in range(num_chips):
        rng = make_rng_v15(exp_id, sub_id, role_id, chip_id=cid)
        c_r = rng.standard_normal(4)
        c_c = rng.standard_normal(4)
        xi_r = w_grad * (c_r @ basis) + w_iid * rng.standard_normal(N_val)
        xi_c = w_grad * (c_c @ basis) + w_iid * rng.standard_normal(N_val)
        # Also spatially correlated offset vectors with same 70/30 variance split
        c_a = rng.standard_normal(4)
        c_b = rng.standard_normal(4)
        a = w_grad * (c_a @ basis) + w_iid * rng.standard_normal(N_val)
        b = w_grad * (c_b @ basis) + w_iid * rng.standard_normal(N_val)
        out[cid] = (1.0 + sigma_rc * xi_r)[:, None] * W_q_np * (1.0 + sigma_rc * xi_c)[None, :] + (sigma_off / N_val) * (a[:, None] + b[None, :])
    return out


# =============================================================================
# Direct Estimators (Direct4, Direct8, Direct8+bias)
# =============================================================================
def direct_from_z_safe(z_obs: np.ndarray, r_star: float, bias: bool = False) -> Dict[str, object]:
    """Compute Direct4/Direct8/Direct8+bias parameters from z_obs [M, K, 2] with safety gate."""
    M_cnt, K, _ = z_obs.shape
    theta_k = np.arange(K, dtype=np.float64) * (np.pi / 4.0)
    C_out = np.zeros((M_cnt, 2, 2), dtype=np.float64)
    d_out = np.zeros((M_cnt, 2), dtype=np.float64)
    failed = np.zeros(M_cnt, dtype=bool)
    for m in range(M_cnt):
        z = z_obs[m]
        if not np.all(np.isfinite(z)):
            failed[m] = True
            continue
        r = np.hypot(z[:, 0], z[:, 1])
        if np.any(r < DYN_MIN_R_ABS):
            failed[m] = True
            continue
        psi = np.arctan2(z[:, 1], z[:, 0])
        D = np.arctan2(np.sin(psi - theta_k), np.cos(psi - theta_k))
        p = (2.0 / K) * (G_RING / T_TOTAL) * float(np.sum(D * np.sin(2.0 * theta_k)))
        q = -(2.0 / K) * (G_RING / T_TOTAL) * float(np.sum(D * np.cos(2.0 * theta_k)))
        C_out[m] = [[p, q], [q, -p]]
        if bias:
            assert K == 8
            d1 = (2.0 / 8.0) * (r_star / T_TOTAL) * float(np.sum(D * np.sin(theta_k)))
            d2 = -(2.0 / 8.0) * (r_star / T_TOTAL) * float(np.sum(D * np.cos(theta_k)))
            d_out[m] = [d1, d2]
    return {"C": C_out, "d": d_out, "cal_failed": failed}


# =============================================================================
# Arm Parameter Packing & MLX Batched Rollouts
# =============================================================================
def get_arm_dim(arm: str, N_val: int) -> int:
    if arm == "B1_sym2":
        return 2
    if arm in ("B1", "R_plane"):
        return 4
    if arm == "B1_sym2+bias":
        return 4
    if arm in ("B2", "VecB2"):
        return 2 * N_val
    if arm in ("Free_rank2", "VecFree_rank2"):
        return 4 * N_val
    raise ValueError(f"Unsupported trainable arm: {arm}")


def apply_phi_mx(X: mx.array, lam: float) -> mx.array:
    th = mx.tanh(X)
    if lam == 0.0:
        return th
    return th + lam * mx.abs(th)


def _apply_step_eval_mx(
    X: mx.array,
    W_T: mx.array,
    arm: str,
    param: mx.array,
    M_mx: mx.array,
    M_T_mx: mx.array,
    N_val: int,
    lam: float = 0.0,
    I_ext: Optional[mx.array] = None,
    R_mx: Optional[mx.array] = None,
    R_T_mx: Optional[mx.array] = None,
) -> mx.array:
    inv_N = 1.0 / float(N_val)
    h = apply_phi_mx(X, lam)  # (B, K, N)
    rec = mx.matmul(h, W_T)
    if arm == "B0":
        pass
    elif arm in ("B1_sym2", "Direct4", "Direct8", "Direct8_iter2", "VecLM_sym2"):
        # param: (B, 2) -> [p, q]
        p = param[:, 0:1]
        q = param[:, 1:2]
        hm = mx.matmul(h, M_mx) * inv_N  # (B, K, 2)
        c0 = hm[:, :, 0] * p + hm[:, :, 1] * q
        c1 = hm[:, :, 0] * q - hm[:, :, 1] * p
        hc = mx.stack([c0, c1], axis=-1)
        rec = rec + mx.matmul(hc, M_T_mx)
    elif arm in ("B1", "VecLM_B1"):
        # param: (B, 4) -> [[c00, c01], [c10, c11]]
        C_T = mx.swapaxes(mx.reshape(param, (-1, 2, 2)), -1, -2)
        hm = mx.matmul(h, M_mx) * inv_N
        rec = rec + mx.matmul(mx.matmul(hm, C_T), M_T_mx)
    elif arm in ("R_plane", "VecLM_Rplane"):
        C_T = mx.swapaxes(mx.reshape(param, (-1, 2, 2)), -1, -2)
        hr = mx.matmul(h, R_mx) * inv_N
        rec = rec + mx.matmul(mx.matmul(hr, C_T), R_T_mx)
    elif arm in ("B1_sym2+bias", "Direct8+bias"):
        # param: (B, 4) -> [p, q, d1, d2]
        p = param[:, 0:1]
        q = param[:, 1:2]
        d = param[:, 2:4]  # (B, 2)
        hm = mx.matmul(h, M_mx) * inv_N
        c0 = hm[:, :, 0] * p + hm[:, :, 1] * q
        c1 = hm[:, :, 0] * q - hm[:, :, 1] * p
        hc = mx.stack([c0, c1], axis=-1)
        rec = rec + mx.matmul(hc, M_T_mx) + mx.matmul(d[:, None, :], M_T_mx)
    elif arm in ("B2", "VecB2"):
        gamma = param[:, :N_val][:, None, :]
        beta = param[:, N_val:][:, None, :]
        rec = (1.0 + gamma) * rec + beta
    elif arm in ("Free_rank2", "VecFree_rank2"):
        U = mx.reshape(param[:, : 2 * N_val], (-1, N_val, 2))
        V = mx.reshape(param[:, 2 * N_val :], (-1, N_val, 2))
        hv = mx.matmul(h, V) * inv_N  # (B, K, 2)
        rec = rec + mx.matmul(hv, mx.swapaxes(U, -1, -2))
    else:
        raise ValueError(f"Unknown arm: {arm}")
    if I_ext is not None:
        rec = rec + I_ext
    return (1.0 - DT) * X + DT * rec


_HOLD_COMPILED: Dict[Tuple[str, int, float], object] = {}


def get_compiled_hold_runner(arm: str, N_val: int, lam: float = 0.0):
    key = (arm, N_val, float(lam))
    if key not in _HOLD_COMPILED:
        if arm in ("R_plane", "VecLM_Rplane"):
            @mx.compile
            def _run_r(X0, W_T, param, M_mx, M_T_mx, R_mx, R_T_mx):
                X = X0
                for _ in range(T_HOLD):
                    X = _apply_step_eval_mx(X, W_T, arm, param, M_mx, M_T_mx, N_val, lam=lam, R_mx=R_mx, R_T_mx=R_T_mx)
                return X
            _HOLD_COMPILED[key] = _run_r
        else:
            @mx.compile
            def _run(X0, W_T, param, M_mx, M_T_mx):
                X = X0
                for _ in range(T_HOLD):
                    X = _apply_step_eval_mx(X, W_T, arm, param, M_mx, M_T_mx, N_val, lam=lam)
                return X
            _HOLD_COMPILED[key] = _run
    return _HOLD_COMPILED[key]


def rollout_hold_z_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    param_np: Optional[np.ndarray],
    angles_deg: np.ndarray,
    ring: Dict[str, object],
    lam: float = 0.0,
    batch_size: int = 100,
    R_np: Optional[np.ndarray] = None,
    readout_bits: Optional[int] = None,
    readout_vmax: float = 2.5,
) -> np.ndarray:
    """Run T_hold free steps and return endpoint latent z [M, K, 2] (float64)."""
    M_all, N_val, _ = W_hw_np.shape
    K = len(angles_deg)
    X0_k, _, _ = make_initial_states(angles_deg, ring["M_np"], float(ring["r_star"]))
    runner = get_compiled_hold_runner(arm, N_val, lam=lam)
    inv_N = 1.0 / float(N_val)
    dummy = mx.zeros((1, 2), dtype=mx.float32)
    z_out = np.empty((M_all, K, 2), dtype=np.float64)
    R_mx = mx.array(R_np.astype(np.float32)) if R_np is not None else None
    R_T_mx = mx.array(R_np.T.astype(np.float32)) if R_np is not None else None

    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        bs = s1 - s0
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        p_arg = dummy if param_np is None else mx.array(param_np[s0:s1].astype(np.float32))
        X0 = mx.broadcast_to(X0_k[None, :, :], (bs, K, N_val))
        if arm in ("R_plane", "VecLM_Rplane"):
            X_end = runner(X0, W_T, p_arg, ring["M_mx"], ring["M_T_mx"], R_mx, R_T_mx)
        else:
            X_end = runner(X0, W_T, p_arg, ring["M_mx"], ring["M_T_mx"])
        z = mx.matmul(X_end, ring["M_mx"]) * inv_N
        if readout_bits is not None:
            z = quantize_sym_mx(z, readout_bits, readout_vmax)
        mx.eval(z)
        z_out[s0:s1] = np.array(z, dtype=np.float64)
    return z_out


def evaluate_static_and_s30_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    param_np: Optional[np.ndarray],
    seqs_deg: np.ndarray,
    ring: Dict[str, object],
    lam: float = 0.0,
    batch_size: int = 100,
    t_pulse: int = T_PULSE,
    t_settle: int = T_SETTLE,
    R_np: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate held-out 8-angle static hold and unreset 5-hop S30 dynamic switching."""
    M_all, N_val, _ = W_hw_np.shape
    r_star = float(ring["r_star"])
    # 1) Static hold on 8 held-out angles
    z_st = rollout_hold_z_mlx(W_hw_np, arm, param_np, TEST_ANGLES_DEG, ring, lam=lam, batch_size=batch_size, R_np=R_np)
    th_test = np.deg2rad(TEST_ANGLES_DEG)[None, :]
    r_st = np.hypot(z_st[:, :, 0], z_st[:, :, 1])
    psi_st = np.arctan2(z_st[:, :, 1], z_st[:, :, 0])
    drift_deg = np.abs(np.rad2deg(np.arctan2(np.sin(psi_st - th_test), np.cos(psi_st - th_test))))
    finite_st = np.all(np.isfinite(z_st), axis=(1, 2))
    max_drift = np.where(finite_st, np.max(drift_deg, axis=1), np.nan)
    min_r_ratio = np.where(finite_st, np.min(r_st, axis=1) / r_star, np.nan)
    static_pass = finite_st & (max_drift < STATIC_DRIFT_THRESH_DEG) & (min_r_ratio > STATIC_MIN_R_RATIO_THRESH)

    # 2) Dynamic S30 (30 sequences x 5 hops)
    n_seq, n_hops = seqs_deg.shape
    target_deg = DYN_START_DEG + np.cumsum(seqs_deg, axis=1)  # (S, H)
    target_rad = np.deg2rad(target_deg)
    # Precompute I_pulse [H, S, N]
    M_np = ring["M_np"]
    I_pulses_mx = []
    for h_idx in range(n_hops):
        u_h = np.stack([np.cos(target_rad[:, h_idx]), np.sin(target_rad[:, h_idx])], axis=0)  # (2, S)
        I_h = (A_P_LOCKED * (M_np @ u_h).T).astype(np.float32)  # (S, N)
        I_pulses_mx.append(mx.array(I_h))
    X0_start, _, _ = make_initial_states(np.array([DYN_START_DEG]), M_np, r_star)  # (1, N)
    X0_seq = mx.broadcast_to(X0_start, (n_seq, N_val))  # (S, N)
    inv_N = 1.0 / float(N_val)
    dummy = mx.zeros((1, 2), dtype=mx.float32)
    R_mx = mx.array(R_np.astype(np.float32)) if R_np is not None else None
    R_T_mx = mx.array(R_np.T.astype(np.float32)) if R_np is not None else None

    @mx.compile
    def _pulse_settle(X, W_T, param, I_h, M_mx, M_T_mx):
        for _ in range(t_pulse):
            X = _apply_step_eval_mx(X, W_T, arm, param, M_mx, M_T_mx, N_val, lam=lam, I_ext=I_h)
        for _ in range(t_settle):
            X = _apply_step_eval_mx(X, W_T, arm, param, M_mx, M_T_mx, N_val, lam=lam)
        return X

    @mx.compile
    def _pulse_settle_r(X, W_T, param, I_h, M_mx, M_T_mx, R_mx_, R_T_mx_):
        for _ in range(t_pulse):
            X = _apply_step_eval_mx(X, W_T, arm, param, M_mx, M_T_mx, N_val, lam=lam, I_ext=I_h, R_mx=R_mx_, R_T_mx=R_T_mx_)
        for _ in range(t_settle):
            X = _apply_step_eval_mx(X, W_T, arm, param, M_mx, M_T_mx, N_val, lam=lam, R_mx=R_mx_, R_T_mx=R_T_mx_)
        return X

    s30_seq_pass_pct = np.empty(M_all, dtype=np.float64)
    s30_hop_acc_pct = np.empty(M_all, dtype=np.float64)
    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        bs = s1 - s0
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        p_arg = dummy if param_np is None else mx.array(param_np[s0:s1].astype(np.float32))
        X = mx.broadcast_to(X0_seq[None, :, :], (bs, n_seq, N_val))
        z_hops = []
        for h_idx in range(n_hops):
            I_h = mx.broadcast_to(I_pulses_mx[h_idx][None, :, :], (bs, n_seq, N_val))
            if arm in ("R_plane", "VecLM_Rplane"):
                X = _pulse_settle_r(X, W_T, p_arg, I_h, ring["M_mx"], ring["M_T_mx"], R_mx, R_T_mx)
            else:
                X = _pulse_settle(X, W_T, p_arg, I_h, ring["M_mx"], ring["M_T_mx"])
            z_h = mx.matmul(X, ring["M_mx"]) * inv_N
            z_hops.append(z_h)
        z_all = mx.stack(z_hops, axis=2)  # (bs, S, H, 2)
        mx.eval(z_all)
        z_np = np.array(z_all, dtype=np.float64)
        r_np = np.hypot(z_np[:, :, :, 0], z_np[:, :, :, 1])
        psi_np = np.arctan2(z_np[:, :, :, 1], z_np[:, :, :, 0])
        err_deg = np.abs(np.rad2deg(np.arctan2(np.sin(psi_np - target_rad[None, :, :]), np.cos(psi_np - target_rad[None, :, :]))))
        hop_ok = np.isfinite(r_np) & np.isfinite(err_deg) & (r_np >= DYN_MIN_R_ABS) & (err_deg < DYN_ERR_THRESH_DEG)
        seq_ok = np.all(hop_ok, axis=2)  # (bs, S)
        s30_seq_pass_pct[s0:s1] = np.mean(seq_ok, axis=1) * 100.0
        s30_hop_acc_pct[s0:s1] = np.mean(hop_ok, axis=(1, 2)) * 100.0

    return {
        "static_pass": static_pass,
        "static_max_drift_deg": max_drift,
        "static_min_r_ratio": min_r_ratio,
        "s30_seq_pass_pct": s30_seq_pass_pct,
        "s30_hop_acc_pct": s30_hop_acc_pct,
    }


def extract_64angle_harmonics_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    param_np: Optional[np.ndarray],
    ring: Dict[str, object],
    lam: float = 0.0,
    batch_size: int = 50,
) -> Dict[str, np.ndarray]:
    """Compute A1..A4 and E2 on 64 uniform angles."""
    z64 = rollout_hold_z_mlx(W_hw_np, arm, param_np, HARM64_ANGLES_DEG, ring, lam=lam, batch_size=batch_size)
    th64 = np.deg2rad(HARM64_ANGLES_DEG)[None, :]
    psi64 = np.arctan2(z64[:, :, 1], z64[:, :, 0])
    D64 = np.arctan2(np.sin(psi64 - th64), np.cos(psi64 - th64))
    amps_deg = np.abs(np.fft.rfft(D64, axis=1)) * (2.0 / 64.0) * (180.0 / np.pi)
    e_tot = np.sum(amps_deg[:, 1:] ** 2, axis=1)
    e2 = np.where(e_tot > 1e-12, (amps_deg[:, 2] ** 2) / e_tot, np.nan)
    return {
        "A1_deg": amps_deg[:, 1],
        "A2_deg": amps_deg[:, 2],
        "A3_deg": amps_deg[:, 3],
        "A4_deg": amps_deg[:, 4],
        "E2": e2,
    }


# =============================================================================
# M1(a): Vector-Feedback Low-Dim Finite-Difference Levenberg-Marquardt
# =============================================================================
def run_veclm_lowdim_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    ring: Dict[str, object],
    n_iters: int = 3,
    fd_eps: float = 0.02,
    lm_damp: float = 1e-3,
    lam: float = 0.0,
    R_np: Optional[np.ndarray] = None,
    batch_size: int = 100,
) -> Tuple[Dict[int, np.ndarray], Dict[int, int]]:
    """Forward finite-difference Levenberg-Marquardt using ONLY 8 signed endpoint angles (same interface as Direct8).

    Tracks exact trajectory counts per iteration:
      - Init baseline eval: 8 traj
      - Per iter: D probe evals (8*D traj) + 1 trial/accept eval (8 traj) = 8*(D+1) traj
      - For D=2 (VecLM_sym2): iter 1 -> 32 traj, iter 2 -> 56 traj, iter 3 -> 80 traj.
      - For D=4 (VecLM_B1 / VecLM_Rplane): iter 1 -> 48 traj, iter 2 -> 88 traj, iter 3 -> 128 traj.
    """
    M_all = W_hw_np.shape[0]
    D = 2 if arm == "VecLM_sym2" else 4
    th8 = np.deg2rad(TRAIN_ANGLES_DEG)[None, :]  # (1, 8)

    def eval_res(params: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z = rollout_hold_z_mlx(W_hw_np, arm, params, TRAIN_ANGLES_DEG, ring, lam=lam, batch_size=batch_size, R_np=R_np)
        r_rad = np.hypot(z[:, :, 0], z[:, :, 1])
        ok = np.all(np.isfinite(z), axis=(1, 2)) & np.all(r_rad >= DYN_MIN_R_ABS, axis=1)
        psi = np.arctan2(z[:, :, 1], z[:, :, 0])
        res = np.arctan2(np.sin(psi - th8), np.cos(psi - th8))  # (M, 8) radians
        res[~ok] = np.pi
        return res, ok

    theta = np.zeros((M_all, D), dtype=np.float64)
    res, ok = eval_res(theta)
    cost = 0.5 * np.sum(res * res, axis=1)
    obs_used = 8
    snaps: Dict[int, np.ndarray] = {}
    traj_counts: Dict[int, int] = {}

    for it in range(1, n_iters + 1):
        J = np.zeros((M_all, 8, D), dtype=np.float64)
        for j in range(D):
            th_p = theta.copy()
            th_p[:, j] += fd_eps
            res_p, _ = eval_res(th_p)
            J[:, :, j] = (res_p - res) / fd_eps
        obs_used += 8 * D

        # Solve damped LM step per chip
        th_trial = theta.copy()
        eye_d = np.eye(D, dtype=np.float64)
        for m in range(M_all):
            if not ok[m]:
                continue
            Jm = J[m]
            rm = res[m]
            A = Jm.T @ Jm + lm_damp * eye_d
            g_vec = Jm.T @ rm
            try:
                step = -np.linalg.solve(A, g_vec)
            except np.linalg.LinAlgError:
                step = np.zeros(D, dtype=np.float64)
            step = np.clip(step, -1.5, 1.5)
            th_trial[m] = np.clip(theta[m] + step, -MAX_STEP_CLIP_ELEM, MAX_STEP_CLIP_ELEM)

        res_trial, ok_trial = eval_res(th_trial)
        obs_used += 8
        cost_trial = 0.5 * np.sum(res_trial * res_trial, axis=1)
        accept = ok_trial & (cost_trial < cost)
        theta[accept] = th_trial[accept]
        res[accept] = res_trial[accept]
        cost[accept] = cost_trial[accept]
        ok[accept] = ok_trial[accept]

        snaps[it] = theta.astype(np.float32).copy()
        traj_counts[it] = obs_used

    return snaps, traj_counts


# =============================================================================
# SPSA (Scalar) & M1(b) VecSPSA_GN (Vector-Feedback Directional Gauss-Newton)
# =============================================================================
def _apply_step_spsa_mx(X, W_T, arm: str, theta, M_mx, M_T_mx, N_val: int, lam: float = 0.0):
    """X: (B, P, K, N), theta: (B, P, D)."""
    inv_N = 1.0 / float(N_val)
    h = apply_phi_mx(X, lam)
    rec = mx.matmul(h, W_T[:, None, :, :])
    if arm == "B1_sym2":
        p = theta[:, :, 0:1]  # (B, P, 1)
        q = theta[:, :, 1:2]
        hm = mx.matmul(h, M_mx) * inv_N  # (B, P, K, 2)
        c0 = hm[:, :, :, 0] * p + hm[:, :, :, 1] * q
        c1 = hm[:, :, :, 0] * q - hm[:, :, :, 1] * p
        hc = mx.stack([c0, c1], axis=-1)
        rec = rec + mx.matmul(hc, M_T_mx)
    elif arm == "B1_sym2+bias":
        p = theta[:, :, 0:1]
        q = theta[:, :, 1:2]
        d = theta[:, :, 2:4]  # (B, P, 2)
        hm = mx.matmul(h, M_mx) * inv_N
        c0 = hm[:, :, :, 0] * p + hm[:, :, :, 1] * q
        c1 = hm[:, :, :, 0] * q - hm[:, :, :, 1] * p
        hc = mx.stack([c0, c1], axis=-1)
        rec = rec + mx.matmul(hc, M_T_mx) + mx.matmul(d[:, :, None, :], M_T_mx)
    elif arm in ("B2", "VecB2"):
        gamma = theta[:, :, :N_val][:, :, None, :]
        beta = theta[:, :, N_val:][:, :, None, :]
        rec = (1.0 + gamma) * rec + beta
    elif arm in ("Free_rank2", "VecFree_rank2"):
        B_dim, P_dim, _ = theta.shape
        U = mx.reshape(theta[:, :, : 2 * N_val], (B_dim, P_dim, N_val, 2))
        V = mx.reshape(theta[:, :, 2 * N_val :], (B_dim, P_dim, N_val, 2))
        hv = mx.matmul(h, V) * inv_N
        rec = rec + mx.matmul(hv, mx.swapaxes(U, -1, -2))
    else:
        raise ValueError(f"Unsupported SPSA arm: {arm}")
    return (1.0 - DT) * X + DT * rec


_SPSA_LOSS_COMPILED: Dict[Tuple[str, int, float, Optional[int]], object] = {}
_SPSA_VEC_COMPILED: Dict[Tuple[str, int, float], object] = {}


def get_compiled_scalar_loss(arm: str, N_val: int, lam: float = 0.0, readout_bits: Optional[int] = None):
    key = (arm, N_val, float(lam), readout_bits)
    if key not in _SPSA_LOSS_COMPILED:
        inv_N = 1.0 / float(N_val)

        @mx.compile
        def _loss(W_T, theta, X0_k, M_mx, M_T_mx, cos_t, sin_t, r_star_arr):
            B_dim, P_dim, _ = theta.shape
            X = mx.broadcast_to(X0_k[None, None, :, :], (B_dim, P_dim, 8, N_val))
            for _ in range(T_HOLD):
                X = _apply_step_spsa_mx(X, W_T, arm, theta, M_mx, M_T_mx, N_val, lam=lam)
            z = mx.matmul(X, M_mx) * inv_N  # (B, P, 8, 2)
            if readout_bits is not None:
                z = quantize_sym_mx(z, readout_bits, 2.5)
            r = mx.sqrt(z[:, :, :, 0] ** 2 + z[:, :, :, 1] ** 2 + 1e-12)
            cos_err = (z[:, :, :, 0] * cos_t[None, None, :] + z[:, :, :, 1] * sin_t[None, None, :]) / r
            ang_loss = 1.0 - cos_err
            rad_loss = 0.5 * ((r - r_star_arr) / r_star_arr) ** 2
            return mx.mean(ang_loss + rad_loss, axis=-1)  # (B, P)

        _SPSA_LOSS_COMPILED[key] = _loss
    return _SPSA_LOSS_COMPILED[key]


def get_compiled_vec_residual(arm: str, N_val: int, lam: float = 0.0):
    """Returns 16-D vector residual [dpsi_0..7 (rad), (r - r*)/(sqrt(2)*r*)_0..7] for shape (B, P, 16)."""
    key = (arm, N_val, float(lam))
    if key not in _SPSA_VEC_COMPILED:
        inv_N = 1.0 / float(N_val)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)

        @mx.compile
        def _vec(W_T, theta, X0_k, M_mx, M_T_mx, cos_t, sin_t, r_star_arr):
            B_dim, P_dim, _ = theta.shape
            X = mx.broadcast_to(X0_k[None, None, :, :], (B_dim, P_dim, 8, N_val))
            for _ in range(T_HOLD):
                X = _apply_step_spsa_mx(X, W_T, arm, theta, M_mx, M_T_mx, N_val, lam=lam)
            z = mx.matmul(X, M_mx) * inv_N  # (B, P, 8, 2)
            r = mx.sqrt(z[:, :, :, 0] ** 2 + z[:, :, :, 1] ** 2 + 1e-12)
            # Signed angle error wrap(psi - theta) = atan2(sin(psi-th), cos(psi-th))
            cos_d = (z[:, :, :, 0] * cos_t[None, None, :] + z[:, :, :, 1] * sin_t[None, None, :]) / r
            sin_d = (z[:, :, :, 1] * cos_t[None, None, :] - z[:, :, :, 0] * sin_t[None, None, :]) / r
            dpsi = mx.arctan2(sin_d, cos_d)  # (B, P, 8)
            drad = inv_sqrt2 * (r - r_star_arr) / r_star_arr  # (B, P, 8)
            return mx.concatenate([dpsi, drad], axis=-1)  # (B, P, 16)

        _SPSA_VEC_COMPILED[key] = _vec
    return _SPSA_VEC_COMPILED[key]


def init_spsa_theta(arm: str, N_val: int, n_runs: int, rng_list: List[np.random.Generator]) -> np.ndarray:
    D = get_arm_dim(arm, N_val)
    th = np.zeros((n_runs, D), dtype=np.float32)
    if arm in ("Free_rank2", "VecFree_rank2"):
        for idx, rng in enumerate(rng_list):
            V = rng.standard_normal((N_val, 2))
            for col in range(2):
                V[:, col] /= math.sqrt(float(np.mean(V[:, col] ** 2)))
            th[idx, 2 * N_val :] = V.reshape(-1).astype(np.float32)
    return th


def run_scalar_spsa_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    theta_init_np: np.ndarray,
    ring: Dict[str, object],
    a0: float,
    c0: float,
    rademacher_all: np.ndarray,
    total_steps: int = 200,
    snapshot_steps: Iterable[int] = (50, 200),
    batch_size: int = 100,
    lam: float = 0.0,
    readout_bits: Optional[int] = None,
) -> Dict[int, np.ndarray]:
    """Dual-perturbation scalar SPSA (32 traj/step, identical schedule to v1.4)."""
    M_all, N_val, _ = W_hw_np.shape
    D = theta_init_np.shape[1]
    snap_set = set(snapshot_steps)
    snaps = {s: np.empty((M_all, D), dtype=np.float32) for s in snap_set}
    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    X0_k, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    loss_fn = get_compiled_scalar_loss(arm, N_val, lam=lam, readout_bits=readout_bits)
    use_rms_clip = arm == "Free_rank2"

    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        bs = s1 - s0
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        theta = mx.array(theta_init_np[s0:s1].astype(np.float32))
        for step in range(1, total_steps + 1):
            ak = float(a0) / ((step + SPSA_A_OFFSET) ** SPSA_ALPHA)
            ck = float(c0) / (step ** SPSA_GAMMA)
            delta = mx.array(rademacher_all[step - 1, s0:s1])  # (bs, 2, D)
            th_p = theta[:, None, :] + ck * delta
            th_m = theta[:, None, :] - ck * delta
            th_all = mx.concatenate([th_p, th_m], axis=1)  # (bs, 4, D)
            L_all = loss_fn(W_T, th_all, X0_k, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr)  # (bs, 4)
            diff_L = (L_all[:, :2] - L_all[:, 2:]) / (2.0 * ck)  # (bs, 2)
            ghat = mx.mean(diff_L[:, :, None] * delta, axis=1)  # (bs, D)
            step_vec = -ak * ghat
            if use_rms_clip:
                rms = mx.sqrt(mx.mean(step_vec * step_vec, axis=-1, keepdims=True) + 1e-12)
                scale = mx.minimum(1.0, FREE_RANK2_CLIP_RMS / rms)
                step_vec = step_vec * scale
            else:
                step_vec = mx.clip(step_vec, -MAX_STEP_CLIP_ELEM, MAX_STEP_CLIP_ELEM)
            good = mx.all(mx.isfinite(step_vec), axis=-1, keepdims=True)
            theta = mx.where(good, theta + step_vec, theta)
            if step in snap_set:
                mx.eval(theta)
                snaps[step][s0:s1] = np.array(theta, dtype=np.float32)
        mx.eval(theta)
    return snaps


def run_vec_spsa_gn_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    theta_init_np: np.ndarray,
    ring: Dict[str, object],
    eta0: float,
    c0: float,
    rademacher_all: np.ndarray,
    total_steps: int = 200,
    snapshot_steps: Iterable[int] = (50, 200),
    batch_size: int = 100,
    lam: float = 0.0,
    gn_damp: float = 1e-2,
) -> Dict[int, np.ndarray]:
    """M1(b): Vector-feedback Directional Gauss-Newton (exact same 32 traj/step as dual SPSA).

    Uses 16-D residual vector (8 signed endpoint angles + 8 normalized radii) along 2 Rademacher
    directions per step to solve the 2x2 damped Gauss-Newton normal equations:
        (J^T J + gn_damp * I_2) alpha = -J^T r0
        step = eta_k * (d1 * alpha_1 + d2 * alpha_2).
    """
    M_all, N_val, _ = W_hw_np.shape
    D = theta_init_np.shape[1]
    snap_set = set(snapshot_steps)
    snaps = {s: np.empty((M_all, D), dtype=np.float32) for s in snap_set}
    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    X0_k, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    vec_fn = get_compiled_vec_residual(arm, N_val, lam=lam)
    use_rms_clip = arm in ("Free_rank2", "VecFree_rank2")

    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        theta = mx.array(theta_init_np[s0:s1].astype(np.float32))
        for step in range(1, total_steps + 1):
            etak = float(eta0) / ((step + SPSA_A_OFFSET) ** 0.35)
            ck = float(c0) / (step ** SPSA_GAMMA)
            delta = mx.array(rademacher_all[step - 1, s0:s1])  # (bs, 2, D)
            th_p = theta[:, None, :] + ck * delta
            th_m = theta[:, None, :] - ck * delta
            th_all = mx.concatenate([th_p, th_m], axis=1)  # (bs, 4, D)
            R_all = vec_fn(W_T, th_all, X0_k, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr)  # (bs, 4, 16)
            # Directional Jacobian columns j1, j2: (bs, 16)
            j1 = (R_all[:, 0, :] - R_all[:, 2, :]) / (2.0 * ck)
            j2 = (R_all[:, 1, :] - R_all[:, 3, :]) / (2.0 * ck)
            r0 = 0.25 * (R_all[:, 0, :] + R_all[:, 1, :] + R_all[:, 2, :] + R_all[:, 3, :])  # (bs, 16)
            # 2x2 normal matrix A = [[a11, a12], [a12, a22]], rhs = [-b1, -b2]
            a11 = mx.sum(j1 * j1, axis=-1) + gn_damp
            a22 = mx.sum(j2 * j2, axis=-1) + gn_damp
            a12 = mx.sum(j1 * j2, axis=-1)
            b1 = -mx.sum(j1 * r0, axis=-1)
            b2 = -mx.sum(j2 * r0, axis=-1)
            det = a11 * a22 - a12 * a12 + 1e-12
            alpha1 = (a22 * b1 - a12 * b2) / det
            alpha2 = (-a12 * b1 + a11 * b2) / det
            step_vec = etak * (alpha1[:, None] * delta[:, 0, :] + alpha2[:, None] * delta[:, 1, :])
            if use_rms_clip:
                rms = mx.sqrt(mx.mean(step_vec * step_vec, axis=-1, keepdims=True) + 1e-12)
                scale = mx.minimum(1.0, FREE_RANK2_CLIP_RMS / rms)
                step_vec = step_vec * scale
            else:
                step_vec = mx.clip(step_vec, -MAX_STEP_CLIP_ELEM, MAX_STEP_CLIP_ELEM)
            good = mx.all(mx.isfinite(step_vec), axis=-1, keepdims=True)
            theta = mx.where(good, theta + step_vec, theta)
            if step in snap_set:
                mx.eval(theta)
                snaps[step][s0:s1] = np.array(theta, dtype=np.float32)
        mx.eval(theta)
    return snaps


# =============================================================================
# Independent CPU float64 Fixed-Parameter Evaluator (for v1.5 Audit Replay)
# =============================================================================
def cpu_fp64_eval_single_chip(
    W_hw: np.ndarray,
    arm: str,
    param: Optional[np.ndarray],
    seqs_deg: np.ndarray,
    ring: Dict[str, object],
    lam: float = 0.0,
) -> Dict[str, float]:
    """Dense CPU float64 evaluator mirroring MLX float32 dynamics for independent precision audit."""
    N_val = W_hw.shape[0]
    M = ring["M_np"].astype(np.float64)
    r_star = float(ring["r_star"])
    W_eff = W_hw.astype(np.float64).copy()
    b_eff = np.zeros(N_val, dtype=np.float64)

    if arm in ("B1_sym2", "Direct4", "Direct8", "Direct8_iter2", "VecLM_sym2") and param is not None:
        p, q = float(param[0]), float(param[1])
        C = np.array([[p, q], [q, -p]], dtype=np.float64)
        W_eff = W_eff + (1.0 / N_val) * (M @ C @ M.T)
    elif arm in ("B1", "VecLM_B1") and param is not None:
        C = np.asarray(param, dtype=np.float64).reshape(2, 2)
        W_eff = W_eff + (1.0 / N_val) * (M @ C @ M.T)
    elif arm in ("B1_sym2+bias", "Direct8+bias") and param is not None:
        p, q, d1, d2 = [float(x) for x in param[:4]]
        C = np.array([[p, q], [q, -p]], dtype=np.float64)
        W_eff = W_eff + (1.0 / N_val) * (M @ C @ M.T)
        b_eff = M @ np.array([d1, d2], dtype=np.float64)
    elif arm in ("B2", "VecB2") and param is not None:
        gamma = np.asarray(param[:N_val], dtype=np.float64)
        beta = np.asarray(param[N_val:], dtype=np.float64)
        W_eff = (1.0 + gamma)[:, None] * W_eff
        b_eff = beta
    elif arm in ("Free_rank2", "VecFree_rank2") and param is not None:
        U = np.asarray(param[: 2 * N_val], dtype=np.float64).reshape(N_val, 2)
        V = np.asarray(param[2 * N_val :], dtype=np.float64).reshape(N_val, 2)
        W_eff = W_eff + (1.0 / N_val) * (U @ V.T)

    def phi_fn(x: np.ndarray) -> np.ndarray:
        t = np.tanh(x)
        return t if lam == 0.0 else (t + lam * np.abs(t))

    # Static hold on 8 held-out angles
    th_test = np.deg2rad(TEST_ANGLES_DEG)
    X = (r_star * (M @ np.stack([np.cos(th_test), np.sin(th_test)], axis=0)).T).copy()  # (8, N)
    for _ in range(T_HOLD):
        X = (1.0 - DT) * X + DT * (phi_fn(X) @ W_eff.T + b_eff[None, :])
    z_st = (X @ M) / N_val
    r_st = np.hypot(z_st[:, 0], z_st[:, 1])
    psi_st = np.arctan2(z_st[:, 1], z_st[:, 0])
    drift_deg = np.abs(np.rad2deg(np.arctan2(np.sin(psi_st - th_test), np.cos(psi_st - th_test))))
    st_max = float(np.max(drift_deg))
    st_pass = bool(np.all(np.isfinite(z_st)) and st_max < STATIC_DRIFT_THRESH_DEG and float(np.min(r_st)) / r_star > STATIC_MIN_R_RATIO_THRESH)

    # S30 dynamic switching
    n_seq, n_hops = seqs_deg.shape
    target_rad = np.deg2rad(DYN_START_DEG + np.cumsum(seqs_deg, axis=1))
    u0 = np.array([math.cos(math.radians(DYN_START_DEG)), math.sin(math.radians(DYN_START_DEG))])
    X_dyn = np.tile((r_star * (M @ u0))[None, :], (n_seq, 1))
    seq_ok = np.ones(n_seq, dtype=bool)
    max_hop_err = 0.0
    for h_idx in range(n_hops):
        u_h = np.stack([np.cos(target_rad[:, h_idx]), np.sin(target_rad[:, h_idx])], axis=0)
        I_h = A_P_LOCKED * (M @ u_h).T
        for _ in range(T_PULSE):
            X_dyn = (1.0 - DT) * X_dyn + DT * (phi_fn(X_dyn) @ W_eff.T + b_eff[None, :] + I_h)
        for _ in range(T_SETTLE):
            X_dyn = (1.0 - DT) * X_dyn + DT * (phi_fn(X_dyn) @ W_eff.T + b_eff[None, :])
        z_h = (X_dyn @ M) / N_val
        r_h = np.hypot(z_h[:, 0], z_h[:, 1])
        psi_h = np.arctan2(z_h[:, 1], z_h[:, 0])
        err_h = np.abs(np.rad2deg(np.arctan2(np.sin(psi_h - target_rad[:, h_idx]), np.cos(psi_h - target_rad[:, h_idx]))))
        max_hop_err = max(max_hop_err, float(np.max(err_h)))
        seq_ok &= np.isfinite(r_h) & np.isfinite(err_h) & (r_h >= DYN_MIN_R_ABS) & (err_h < DYN_ERR_THRESH_DEG)

    return {
        "static_pass": st_pass,
        "static_max_drift_deg": st_max,
        "s30_seq_pass_count": int(np.sum(seq_ok)),
        "s30_seq_pass_pct": float(np.mean(seq_ok) * 100.0),
        "max_hop_err_deg": max_hop_err,
    }
