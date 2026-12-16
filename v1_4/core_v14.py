"""Paper 8 v1.4 核心模型（任意尺度 N）、双轨满秩底噪生成、Direct8 / Direct8_iter2、
MLX 编译批量前向滚动（含 Free_rank2 因子旁路）、体噪声谱半径/斜率诊断、
全局一次性复用 Bootstrap 与独立 CPU float64 稠密验证器。

严格遵守：
- 导入 mlx.core 前设置 MLX_ENABLE_TF32=0（IEEE-754 float32）
- 严禁修改 v1.1、v1_2、v1_3 任何原件
- 所有随机流通过 SeedSequence([9142026, stage, track_or_N, role, chip_id, arm_id, rep]) 派生
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Dict, List, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np
from scipy.optimize import brentq

# =============================================================================
# 冻结模型与实验常量（v1.4）
# =============================================================================
G_RING: float = 2.0
DT: float = 0.1
T_HOLD: int = 100
T_PULSE: int = 15
T_SETTLE: int = 60
R_STAR_REF: float = 1.6379023619937596
A_P_FIXED: float = 4.4719260710477835

K_TRAIN: int = 8
K_TEST: int = 8
K_HARMONIC: int = 64

TRAIN_ANGLES_DEG = np.array([45.0 * k for k in range(K_TRAIN)], dtype=np.float64)
TRAIN_ANGLES_RAD = np.arange(K_TRAIN, dtype=np.float64) * (np.pi / 4.0)
TEST_ANGLES_DEG = np.array([22.5 + 45.0 * k for k in range(K_TEST)], dtype=np.float64)
HARMONIC_ANGLES_DEG = np.array([360.0 * j / K_HARMONIC for j in range(K_HARMONIC)], dtype=np.float64)
DYN_START_DEG: float = 22.5
N_S30_SEQUENCES: int = 30
DYN_HOPS_PER_SEQ: int = 5

SIGMA_RC_STRONG: float = 0.30
SIGMA_OFF_STRONG: float = 0.50

# 阶段 1（Step B1）设计常量
STAGE1_N: int = 200
STAGE1_G_BULKS: Tuple[float, ...] = (0.0, 0.2, 0.5, 0.8, 1.1)
STAGE1_TRACKS: Tuple[str, ...] = ("1A_Q4_Bulk", "1B_StrongRowCol_Bulk")
STAGE1_TRACK_IDS: Dict[str, int] = {"1A_Q4_Bulk": 1, "1B_StrongRowCol_Bulk": 2}
STAGE1_N_DEV: int = 5
STAGE1_N_CONFIRM: int = 30
STAGE1_N_REPS: int = 5
STAGE1_BUDGET_STEPS: Tuple[int, ...] = (50, 200)  # 1600, 6400

# 阶段 2（Step B2）设计常量
STAGE2_N_LIST: Tuple[int, ...] = (100, 200, 300, 1000)
STAGE2_N_DEV: int = 5
STAGE2_N_CONFIRM: int = 10
STAGE2_N_REPS: int = 5
STAGE2_BUDGET_STEPS: Tuple[int, ...] = (10, 25, 50, 100, 200)  # 320, 800, 1600, 3200, 6400
STAGE2_LIGHT_N_CONFIRM: int = 30
STAGE2_LIGHT_G_BULK: float = 0.5

# 实验臂清单
ALL_ARMS: Tuple[str, ...] = ("B0", "Direct8", "Direct8_iter2", "B1_sym2", "B2", "Free_rank2")
SPSA_ARMS: Tuple[str, ...] = ("B1_sym2", "B2", "Free_rank2")

# SPSA 通用调度
SPSA_Q: int = 2
TRAJ_PER_STEP: int = 2 * SPSA_Q * K_TRAIN  # 32
SPSA_ALPHA: float = 0.602
SPSA_GAMMA: float = 0.101
SPSA_A_OFFSET: float = 20.0
MAX_STEP_CLIP_ELEM: float = 10.0
FREE_RANK2_CLIP_RMS: float = 0.5  # scale-aware 方向保持 RMS 裁剪上限（即 L2 上限 0.5 * sqrt(4N)）

# 验收与诊断判据（沿用 v1.3）
DRIFT_PASS_DEG: float = 15.0
MIN_R_RATIO_PASS: float = 0.5
MIN_DECODABLE_R: float = 1e-4
WRAP_BOUNDARY_DEG: float = 175.0
E2_VAR_EPS_RAD2: float = 1e-10
NEAR_BOUNDARY_TOL_DEG: float = 0.05

# 同等尺寸 8 组合开发搜索网格（每臂每条件均严格为 4 x 2 = 8 个组合）
def get_dev_grid(arm: str, N_val: int) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    if arm == "B1_sym2":
        return (0.03, 0.1, 0.3, 1.0), (0.005, 0.02)
    if arm == "B2":
        if N_val >= 1000:
            return (10.0, 30.0, 100.0, 300.0), (0.01, 0.05)
        return (3.0, 10.0, 30.0, 100.0), (0.01, 0.05)
    if arm == "Free_rank2":
        if N_val >= 1000:
            return (300.0, 1000.0, 3000.0, 10000.0), (0.01, 0.05)
        return (100.0, 300.0, 1000.0, 3000.0), (0.01, 0.05)
    raise ValueError(f"Unknown SPSA arm: {arm}")


def get_arm_dim(arm: str, N_val: int) -> int:
    if arm == "B1_sym2":
        return 2
    if arm == "B2":
        return 2 * N_val
    if arm == "Free_rank2":
        return 4 * N_val
    raise ValueError(f"Unknown SPSA arm: {arm}")


# =============================================================================
# 确定性 SeedSequence 工厂与全局唯一 Bootstrap 索引缓存
# =============================================================================
SEED_ROOT: int = 9142026

ROLE_IDS: Dict[str, int] = {
    "dev_chips": 1,
    "confirm_chips": 2,
    "spsa": 3,
    "bulk_Z_dev": 4,
    "bulk_Z_confirm": 5,
    "bootstrap": 6,
    "init_V_dev": 7,
    "init_V_confirm": 8,
}

ARM_BASE_IDS: Dict[str, int] = {
    "B0": 0,
    "B1_sym2": 1,
    "B2": 2,
    "Free_rank2": 3,
    "Direct8": 11,
    "Direct8_iter2": 12,
}

BOOTSTRAP_SAMPLES: int = 10000
_BOOT_IDX_CACHE: Dict[int, np.ndarray] = {}


def make_rng(
    stage: int,
    track_or_N: int,
    role: int,
    chip_id: int = 0,
    arm_id: int = 0,
    rep: int = 0,
) -> np.random.Generator:
    ss = np.random.SeedSequence(
        [SEED_ROOT, int(stage), int(track_or_N), int(role), int(chip_id), int(arm_id), int(rep)]
    )
    return np.random.Generator(np.random.PCG64(ss))


def get_boot_indices(n_chips: int) -> np.ndarray:
    """修复 v1.3 细节：对每个样本量 M 一次性抽样 10,000 × M 并全局复用，保证全文区间逐位一致。"""
    if n_chips not in _BOOT_IDX_CACHE:
        rng = make_rng(stage=0, track_or_N=n_chips, role=ROLE_IDS["bootstrap"], chip_id=0, arm_id=0, rep=0)
        _BOOT_IDX_CACHE[n_chips] = rng.integers(0, n_chips, size=(BOOTSTRAP_SAMPLES, n_chips))
    return _BOOT_IDX_CACHE[n_chips]


def paired_boot_diff_consistent(a: np.ndarray, b: np.ndarray, scale: float = 100.0) -> dict:
    """使用全局唯一 Bootstrap 索引矩阵计算芯片级配对差值 a - b 与 95% 百分位区间。"""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    diff = (a_arr - b_arr) * scale
    n = len(diff)
    idx = get_boot_indices(n)
    boot_mat = diff[idx]
    ci_mean = np.percentile(np.mean(boot_mat, axis=1), [2.5, 97.5])
    ci_med = np.percentile(np.median(boot_mat, axis=1), [2.5, 97.5])
    tol = 1e-12 * max(1.0, abs(scale))
    return {
        "n_chips": int(n),
        "mean_a": float(np.mean(a_arr) * scale),
        "mean_b": float(np.mean(b_arr) * scale),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "bootstrap_95ci_mean": [float(ci_mean[0]), float(ci_mean[1])],
        "bootstrap_95ci_median": [float(ci_med[0]), float(ci_med[1])],
        "ci_crosses_zero": bool(ci_mean[0] <= 0.0 <= ci_mean[1]),
        "wins_pos": int(np.sum(diff > tol)),
        "ties_zero": int(np.sum(np.abs(diff) <= tol)),
        "losses_neg": int(np.sum(diff < -tol)),
    }


# =============================================================================
# 哈希工具、任意尺度理想环、芯片与满秩矩阵 Z 生成
# =============================================================================
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(arr).tobytes())


def build_ideal_ring_N(N_val: int) -> Dict[str, object]:
    """按任意规模 N 构建理想环、求解精确稳态半径 r*(N) 与 4-bit 对称量化权重 W_q4(N)。"""
    theta = 2.0 * np.pi * np.arange(N_val, dtype=np.float64) / N_val
    m1 = np.sqrt(2.0) * np.cos(theta)
    m2 = np.sqrt(2.0) * np.sin(theta)
    M = np.stack([m1, m2], axis=1)  # [N, 2], M^T M = N I_2
    W_ideal = (G_RING / N_val) * (M @ M.T)

    def self_consistency(r: float) -> float:
        return float((G_RING / N_val) * np.dot(m1, np.tanh(r * m1)) - r)

    r_star = float(brentq(self_consistency, 0.1, 10.0, xtol=1e-15, rtol=1e-15))
    assert abs(r_star - R_STAR_REF) < 1e-6, f"r*(N={N_val})={r_star} deviates from {R_STAR_REF}"

    delta_q4 = float(np.max(np.abs(W_ideal)) / 7.0)
    W_q4 = delta_q4 * np.clip(np.round(W_ideal / delta_q4), -7.0, 7.0)

    return {
        "N": N_val,
        "theta": theta,
        "M_np": M,
        "W_ideal_np": W_ideal,
        "W_q4_np": W_q4,
        "delta_q4": delta_q4,
        "r_star": r_star,
        "M_mx": mx.array(M.astype(np.float32)),
        "M_T_mx": mx.array(M.T.astype(np.float32)),
    }


def generate_rowcol_chips_fp64(
    W_q4_np: np.ndarray,
    stage: int,
    track_or_N: int,
    role_name: str,
    num_chips: int,
) -> np.ndarray:
    """生成 Strong RowCol 基础硬件权重 [M, N, N] (float64，叠加 bulk 后再统一转 float32)。"""
    N_val = W_q4_np.shape[0]
    role_id = ROLE_IDS[role_name]
    out = np.empty((num_chips, N_val, N_val), dtype=np.float64)
    for cid in range(num_chips):
        rng = make_rng(stage, track_or_N, role_id, chip_id=cid, arm_id=0, rep=0)
        xi_row = rng.standard_normal(N_val)
        xi_col = rng.standard_normal(N_val)
        a = rng.standard_normal(N_val)
        b = rng.standard_normal(N_val)
        out[cid] = (
            (1.0 + SIGMA_RC_STRONG * xi_row)[:, None] * W_q4_np * (1.0 + SIGMA_RC_STRONG * xi_col)[None, :]
            + (SIGMA_OFF_STRONG / N_val) * (a[:, None] + b[None, :])
        )
    return out


def generate_bulk_Z_fp64(
    N_val: int,
    stage: int,
    track_or_N: int,
    role_name: str,
    num_chips: int,
) -> np.ndarray:
    """逐芯片独立生成标准高斯满秩矩阵 Z [M, N, N] (float64)，跨 g_bulk 与跨轨道共用。"""
    role_id = ROLE_IDS[role_name]
    out = np.empty((num_chips, N_val, N_val), dtype=np.float64)
    for cid in range(num_chips):
        rng = make_rng(stage, track_or_N, role_id, chip_id=cid, arm_id=0, rep=0)
        out[cid] = rng.standard_normal((N_val, N_val))
    return out


def combine_bulk_weights(W_base_fp64: np.ndarray, Z_fp64: np.ndarray, g_bulk: float) -> Tuple[np.ndarray, List[str]]:
    """合成 W = W_base + (g_bulk / sqrt(N)) * Z -> float32 及逐芯片哈希。"""
    N_val = W_base_fp64.shape[1]
    if g_bulk == 0.0:
        W_fp32 = W_base_fp64.astype(np.float32)
    else:
        W_fp32 = (W_base_fp64 + (g_bulk / math.sqrt(N_val)) * Z_fp64).astype(np.float32)
    hashes = [sha256_array(W_fp32[i]) for i in range(W_fp32.shape[0])]
    return W_fp32, hashes


def compute_bulk_spectral_radius(W_batch_fp32: np.ndarray, M_np: np.ndarray) -> np.ndarray:
    """计算每块芯片去掉环平面投影后的体矩阵 W_bulk = (I - P_M) W (I - P_M) 谱半径 max|lambda|。"""
    N_val = M_np.shape[0]
    Q = np.eye(N_val, dtype=np.float64) - (1.0 / N_val) * (M_np @ M_np.T)
    radii = np.empty(W_batch_fp32.shape[0], dtype=np.float64)
    for i in range(W_batch_fp32.shape[0]):
        W_b = Q @ W_batch_fp32[i].astype(np.float64) @ Q
        eigs = np.linalg.eigvals(W_b)
        radii[i] = float(np.max(np.abs(eigs)))
    return radii


# =============================================================================
# Direct8 与 Direct8_iter2 闭式估计器（沿用 v1.3 精确公式）
# =============================================================================
def direct_sym2(theta: np.ndarray, psi_end: np.ndarray) -> Tuple[np.ndarray, float]:
    t = np.asarray(theta, dtype=float)
    y = np.asarray(psi_end, dtype=float)
    assert t.ndim == 1 and t.size == 8 and y.shape == t.shape
    D = np.arctan2(np.sin(y - t), np.cos(y - t))
    s, c = np.sin(2.0 * t), np.cos(2.0 * t)
    k = 2.0 / 8.0
    p = k * 0.2 * (D @ s)
    q = -k * 0.2 * (D @ c)
    C = np.array([[p, q], [q, -p]], dtype=float)
    res = D + 5.0 * (q * c - p * s)
    return C, float(np.sqrt(np.mean(res ** 2)))


def direct_from_z8_safe(z_obs: np.ndarray) -> Dict[str, object]:
    r_obs = np.linalg.norm(z_obs, axis=-1)
    bad = (~np.isfinite(z_obs[:, 0])) | (~np.isfinite(z_obs[:, 1])) | (~np.isfinite(r_obs)) | (r_obs < MIN_DECODABLE_R)
    if np.any(bad):
        return {"cal_failed": True, "C": np.zeros((2, 2), dtype=np.float64), "risk_rad": float("nan")}
    psi = np.arctan2(z_obs[:, 1], z_obs[:, 0])
    C, risk = direct_sym2(TRAIN_ANGLES_RAD, psi)
    return {"cal_failed": False, "C": C, "risk_rad": risk}


def make_initial_states(angles_deg: np.ndarray, M_np: np.ndarray, r_star: float) -> Tuple[mx.array, mx.array, mx.array]:
    rad = np.deg2rad(angles_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    X0 = r_star * (cos_a[:, None] * M_np[None, :, 0] + sin_a[:, None] * M_np[None, :, 1])
    return (
        mx.array(X0.astype(np.float32)),
        mx.array(cos_a.astype(np.float32)),
        mx.array(sin_a.astype(np.float32)),
    )


def init_spsa_theta_for_runs(
    arm: str,
    N_val: int,
    stage: int,
    track_or_N: int,
    is_dev: bool,
    chip_ids: List[int],
    arm_id: int,
    reps: List[int],
) -> np.ndarray:
    """初始化 SPSA 参数 [M_runs, D]：B1_sym2 与 B2 全零；Free_rank2 为 U=0, V 各列独立高斯归一化至 RMS=1。"""
    D = get_arm_dim(arm, N_val)
    n_runs = len(chip_ids)
    if arm in ("B1_sym2", "B2"):
        return np.zeros((n_runs, D), dtype=np.float32)
    if arm == "Free_rank2":
        role_id = ROLE_IDS["init_V_dev"] if is_dev else ROLE_IDS["init_V_confirm"]
        out = np.zeros((n_runs, D), dtype=np.float32)
        for i, (cid, rep) in enumerate(zip(chip_ids, reps)):
            rng = make_rng(stage, track_or_N, role_id, chip_id=cid, arm_id=arm_id, rep=rep)
            V_raw = rng.standard_normal((N_val, 2))
            V0 = V_raw / np.sqrt(np.mean(V_raw * V_raw, axis=0, keepdims=True))
            out[i, 2 * N_val :] = V0.reshape(-1).astype(np.float32)
        return out
    raise ValueError(f"Unknown SPSA arm: {arm}")


# =============================================================================
# 编译好的 MLX 批量前向滚动核心（支持任意尺度 N，按 N 缓存编译图避免重复编译）
# =============================================================================
def _decode_and_loss_mx(
    X: mx.array,
    M_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
    inv_N: float,
) -> mx.array:
    z = mx.matmul(X, M_mx) * inv_N
    z1, z2 = z[..., 0], z[..., 1]
    r_end = mx.sqrt(z1 * z1 + z2 * z2 + 1e-12)
    cos_diff = mx.clip((z1 * cos_t[None, None, :] + z2 * sin_t[None, None, :]) / r_end, -1.0, 1.0)
    return mx.mean((1.0 - cos_diff) + 0.5 * mx.square((r_end - r_star_arr) / r_star_arr), axis=-1)


_SPSA_LOSS_CACHE: Dict[Tuple[str, int], object] = {}
_HOLD_EVAL_CACHE: Dict[Tuple[str, int], object] = {}
_DYN_HOP_CACHE: Dict[Tuple[str, int], object] = {}


def get_compiled_spsa_loss(arm: str, N_val: int):
    key = (arm, N_val)
    if key in _SPSA_LOSS_CACHE:
        return _SPSA_LOSS_CACHE[key]
    inv_N = 1.0 / N_val
    decay = 1.0 - DT

    if arm == "B1_sym2":
        @mx.compile
        def _fn(W_T, th_eval, X0_k, M_mx, M_T_mx, cos_t, sin_t, r_star_arr):
            M_all, P, _ = th_eval.shape
            K = X0_k.shape[0]
            p, q = th_eval[..., 0], th_eval[..., 1]
            C = mx.stack([mx.stack([p, q], axis=-1), mx.stack([q, -p], axis=-1)], axis=-2)
            X = mx.broadcast_to(X0_k[None, None, :, :], (M_all, P, K, N_val))
            for _ in range(T_HOLD):
                h = mx.tanh(X)
                base = mx.reshape(mx.matmul(mx.reshape(h, (M_all, P * K, N_val)), W_T), (M_all, P, K, N_val))
                delta = mx.matmul(mx.matmul(mx.matmul(h, M_mx), C), M_T_mx) * inv_N
                X = decay * X + DT * (base + delta)
            return _decode_and_loss_mx(X, M_mx, cos_t, sin_t, r_star_arr, inv_N)

    elif arm == "B2":
        @mx.compile
        def _fn(W_T, th_eval, X0_k, M_mx, M_T_mx, cos_t, sin_t, r_star_arr):
            M_all, P, _ = th_eval.shape
            K = X0_k.shape[0]
            gain = 1.0 + th_eval[:, :, None, :N_val]
            bias = th_eval[:, :, None, N_val:]
            X = mx.broadcast_to(X0_k[None, None, :, :], (M_all, P, K, N_val))
            for _ in range(T_HOLD):
                h = mx.tanh(X)
                base = mx.reshape(mx.matmul(mx.reshape(h, (M_all, P * K, N_val)), W_T), (M_all, P, K, N_val))
                X = decay * X + DT * (base * gain + bias)
            return _decode_and_loss_mx(X, M_mx, cos_t, sin_t, r_star_arr, inv_N)

    elif arm == "Free_rank2":
        @mx.compile
        def _fn(W_T, th_eval, X0_k, M_mx, M_T_mx, cos_t, sin_t, r_star_arr):
            M_all, P, _ = th_eval.shape
            K = X0_k.shape[0]
            U = mx.reshape(th_eval[:, :, : 2 * N_val], (M_all, P, N_val, 2))
            V = mx.reshape(th_eval[:, :, 2 * N_val :], (M_all, P, N_val, 2))
            U_T = mx.swapaxes(U, -1, -2) * inv_N
            X = mx.broadcast_to(X0_k[None, None, :, :], (M_all, P, K, N_val))
            for _ in range(T_HOLD):
                h = mx.tanh(X)
                base = mx.reshape(mx.matmul(mx.reshape(h, (M_all, P * K, N_val)), W_T), (M_all, P, K, N_val))
                delta = mx.matmul(mx.matmul(h, V), U_T)
                X = decay * X + DT * (base + delta)
            return _decode_and_loss_mx(X, M_mx, cos_t, sin_t, r_star_arr, inv_N)
    else:
        raise ValueError(f"Unsupported SPSA arm: {arm}")

    _SPSA_LOSS_CACHE[key] = _fn
    return _fn


def _step_eval_arm(X, W_T, arm: str, param, M_mx, M_T_mx, N_val: int, I_ext=None):
    h = mx.tanh(X)
    rec = mx.matmul(h, W_T)
    inv_N = 1.0 / N_val
    if arm == "B0":
        pass
    elif arm in ("Direct8", "Direct8_iter2", "B1_sym2"):
        # param: [M, 2] -> (p, q)
        p, q = param[:, 0], param[:, 1]
        C = mx.stack([mx.stack([p, q], axis=-1), mx.stack([q, -p], axis=-1)], axis=-2)
        rec = rec + mx.matmul(mx.matmul(mx.matmul(h, M_mx), C), M_T_mx) * inv_N
    elif arm == "B2":
        rec = rec * (1.0 + param[:, None, :N_val]) + param[:, None, N_val:]
    elif arm == "Free_rank2":
        M_all = param.shape[0]
        U = mx.reshape(param[:, : 2 * N_val], (M_all, N_val, 2))
        V = mx.reshape(param[:, 2 * N_val :], (M_all, N_val, 2))
        U_T = mx.swapaxes(U, -1, -2) * inv_N
        rec = rec + mx.matmul(mx.matmul(h, V), U_T)
    else:
        raise ValueError(f"Unknown arm: {arm}")
    if I_ext is not None:
        rec = rec + I_ext
    return (1.0 - DT) * X + DT * rec


def _get_hold_eval_runner(arm: str, N_val: int):
    key = (arm, N_val)
    if key not in _HOLD_EVAL_CACHE:
        @mx.compile
        def _run(X0, W_T, param, M_mx, M_T_mx):
            X = X0
            for _ in range(T_HOLD):
                X = _step_eval_arm(X, W_T, arm, param, M_mx, M_T_mx, N_val, None)
            return X
        _HOLD_EVAL_CACHE[key] = _run
    return _HOLD_EVAL_CACHE[key]


def _get_dyn_hop_runner(arm: str, N_val: int):
    key = (arm, N_val)
    if key not in _DYN_HOP_CACHE:
        @mx.compile
        def _run(X0, W_T, param, M_mx, M_T_mx, I_ext):
            X = X0
            for _ in range(T_PULSE):
                X = _step_eval_arm(X, W_T, arm, param, M_mx, M_T_mx, N_val, I_ext)
            for _ in range(T_SETTLE):
                X = _step_eval_arm(X, W_T, arm, param, M_mx, M_T_mx, N_val, None)
            return X
        _DYN_HOP_CACHE[key] = _run
    return _DYN_HOP_CACHE[key]


def run_hold_arm_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    param_np: np.ndarray | None,
    angles_deg: np.ndarray,
    ring: Dict[str, object],
    batch_size: int = 150,
    return_state_stats: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray] | None]:
    """通用 100 步自由保持验收（支持任意 N），可选返回离平面度与 ⟨tanh'(x)⟩ / rms(tanh'(x))。"""
    M_all, N_val, _ = W_hw_np.shape
    K = len(angles_deg)
    r_star = float(ring["r_star"])
    X0_k, _, _ = make_initial_states(angles_deg, ring["M_np"], r_star)
    runner = _get_hold_eval_runner(arm, N_val)
    inv_N = 1.0 / N_val

    z_out = np.empty((M_all, K, 2), dtype=np.float64)
    off_plane = np.empty(M_all, dtype=np.float64) if return_state_stats else None
    mean_tp = np.empty(M_all, dtype=np.float64) if return_state_stats else None
    rms_tp = np.empty(M_all, dtype=np.float64) if return_state_stats else None

    dummy = mx.zeros((1,), dtype=mx.float32)
    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        bs = s1 - s0
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        p_arg = dummy if param_np is None else mx.array(param_np[s0:s1].astype(np.float32))
        X0 = mx.broadcast_to(X0_k[None, :, :], (bs, K, N_val))
        X_end = runner(X0, W_T, p_arg, ring["M_mx"], ring["M_T_mx"])
        z = mx.matmul(X_end, ring["M_mx"]) * inv_N
        if return_state_stats:
            X_proj = mx.matmul(z, ring["M_T_mx"])
            diff = X_end - X_proj
            opr = mx.sqrt(mx.mean(diff * diff, axis=(1, 2)) + 1e-24) / mx.sqrt(mx.mean(X_end * X_end, axis=(1, 2)) + 1e-24)
            th = mx.tanh(X_end)
            tp = 1.0 - th * th
            mtp = mx.mean(tp, axis=(1, 2))
            rtp = mx.sqrt(mx.mean(tp * tp, axis=(1, 2)) + 1e-24)
            mx.eval(z, opr, mtp, rtp)
            off_plane[s0:s1] = np.array(opr, dtype=np.float64)
            mean_tp[s0:s1] = np.array(mtp, dtype=np.float64)
            rms_tp[s0:s1] = np.array(rtp, dtype=np.float64)
        else:
            mx.eval(z)
        z_out[s0:s1] = np.array(z, dtype=np.float64)

    extra = (
        {"off_plane_rms_ratio": off_plane, "mean_tanh_prime": mean_tp, "rms_tanh_prime": rms_tp}
        if return_state_stats
        else None
    )
    return z_out, extra


def evaluate_dynamic_arm_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    param_np: np.ndarray | None,
    seqs_deg: np.ndarray,
    ring: Dict[str, object],
    start_deg: float = DYN_START_DEG,
    batch_size: int = 100,
) -> Dict[str, np.ndarray]:
    """通用无重置 5 跳动态切换验收（支持任意 N）。"""
    M_all, N_val, _ = W_hw_np.shape
    n_seq, n_hops = seqs_deg.shape
    M_np = ring["M_np"]
    r_star = float(ring["r_star"])
    inv_N = 1.0 / N_val
    runner = _get_dyn_hop_runner(arm, N_val)

    targets_deg = start_deg + np.cumsum(seqs_deg, axis=1)
    srad = math.radians(start_deg)
    x0_single = r_star * (math.cos(srad) * M_np[:, 0] + math.sin(srad) * M_np[:, 1])
    x0_mx = mx.array(x0_single.astype(np.float32))

    I_hops = []
    for h_idx in range(n_hops):
        trad = np.deg2rad(targets_deg[:, h_idx])
        I_vec = A_P_FIXED * (
            np.cos(trad)[:, None] * M_np[None, :, 0] + np.sin(trad)[:, None] * M_np[None, :, 1]
        )
        I_hops.append(mx.array(I_vec.astype(np.float32))[None, :, :])

    all_z = np.empty((M_all, n_seq, n_hops, 2), dtype=np.float64)
    dummy = mx.zeros((1,), dtype=mx.float32)
    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        bs = s1 - s0
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        p_arg = dummy if param_np is None else mx.array(param_np[s0:s1].astype(np.float32))
        X = mx.broadcast_to(x0_mx[None, None, :], (bs, n_seq, N_val))
        for h_idx in range(n_hops):
            X = runner(X, W_T, p_arg, ring["M_mx"], ring["M_T_mx"], I_hops[h_idx])
            z = mx.matmul(X, ring["M_mx"]) * inv_N
            mx.eval(z)
            all_z[s0:s1, :, h_idx, :] = np.array(z, dtype=np.float64)

    return score_dynamic_from_z(all_z, targets_deg, r_star)


def signed_angle_diff_rad(psi_rad: np.ndarray, targ_rad: np.ndarray) -> np.ndarray:
    d = psi_rad - targ_rad
    return np.arctan2(np.sin(d), np.cos(d))


def score_static_from_z(z_np: np.ndarray, angles_deg: np.ndarray, r_star: float) -> Dict[str, np.ndarray]:
    r_end = np.linalg.norm(z_np, axis=-1)
    psi_rad = np.arctan2(z_np[..., 1], z_np[..., 0])
    abs_deg = np.abs(np.rad2deg(signed_angle_diff_rad(psi_rad, np.deg2rad(angles_deg)[None, :])))
    nonfinite = (~np.isfinite(z_np[..., 0])) | (~np.isfinite(z_np[..., 1])) | (~np.isfinite(r_end))
    undec = nonfinite | (r_end < MIN_DECODABLE_R)
    abs_safe = np.where(undec, 180.0, abs_deg)
    r_safe = np.where(nonfinite, 0.0, r_end)
    max_dr = np.max(abs_safe, axis=-1)
    mean_dr = np.mean(abs_safe, axis=-1)
    min_rr = np.min(r_safe, axis=-1) / r_star
    st_pass = (max_dr < DRIFT_PASS_DEG) & (min_rr > MIN_R_RATIO_PASS) & (~np.any(nonfinite, axis=-1))
    near_15 = np.any(np.abs(abs_safe - DRIFT_PASS_DEG) <= NEAR_BOUNDARY_TOL_DEG, axis=-1)
    return {
        "static_max_drift_deg": max_dr,
        "static_mean_drift_deg": mean_dr,
        "static_min_r_ratio": min_rr,
        "static_pass": st_pass,
        "static_near_15deg": near_15,
        "static_any_nonfinite": np.any(nonfinite, axis=-1),
    }


def score_dynamic_from_z(all_z: np.ndarray, targets_deg: np.ndarray, r_star: float) -> Dict[str, np.ndarray]:
    r_now = np.linalg.norm(all_z, axis=-1)
    psi_rad = np.arctan2(all_z[..., 1], all_z[..., 0])
    abs_err = np.abs(np.rad2deg(signed_angle_diff_rad(psi_rad, np.deg2rad(targets_deg)[None, :, :])))
    nonfinite = (~np.isfinite(all_z[..., 0])) | (~np.isfinite(all_z[..., 1])) | (~np.isfinite(r_now))
    undec = nonfinite | (r_now < MIN_DECODABLE_R)
    abs_safe = np.where(undec, 180.0, abs_err)
    r_ratio = np.where(nonfinite, 0.0, r_now / r_star)
    hop_ok = (~undec) & (abs_safe < DRIFT_PASS_DEG)
    seq_ok = np.all(hop_ok, axis=-1)
    seq_near_15 = np.any((~undec) & (np.abs(abs_safe - DRIFT_PASS_DEG) <= NEAR_BOUNDARY_TOL_DEG), axis=-1)
    return {
        "dyn_seq_pass_count": np.sum(seq_ok, axis=-1).astype(np.int64),
        "dyn_seq_pass_rate": np.mean(seq_ok, axis=-1),
        "dyn_hop_pass_count": np.sum(hop_ok, axis=(1, 2)).astype(np.int64),
        "dyn_hop_acc": np.mean(hop_ok, axis=(1, 2)),
        "dyn_max_err_deg": np.max(abs_safe, axis=(1, 2)),
        "dyn_min_r_ratio": np.min(r_ratio, axis=(1, 2)),
        "dyn_any_nonfinite": np.any(nonfinite, axis=(1, 2)),
        "dyn_near_15deg_seq_mask": seq_near_15,
    }


def score_harmonics_from_z(z_np: np.ndarray, r_star: float) -> Dict[str, np.ndarray]:
    M_all = z_np.shape[0]
    theta_j = 2.0 * np.pi * np.arange(K_HARMONIC, dtype=np.float64) / K_HARMONIC
    r_end = np.linalg.norm(z_np, axis=-1)
    nonfinite = (~np.isfinite(z_np[..., 0])) | (~np.isfinite(z_np[..., 1])) | (~np.isfinite(r_end))
    undec = nonfinite | (r_end < MIN_DECODABLE_R)
    psi = np.arctan2(z_np[..., 1], z_np[..., 0])
    D = signed_angle_diff_rad(psi, theta_j[None, :])
    D_safe = np.where(undec, 0.0, D)

    max_abs_deg = np.max(np.abs(np.rad2deg(D_safe)), axis=-1)
    near_wrap = max_abs_deg >= WRAP_BOUNDARY_DEG
    any_bad = np.any(undec, axis=-1)
    mean_D = np.mean(D_safe, axis=-1)
    var_D = np.mean((D_safe - mean_D[:, None]) ** 2, axis=-1)
    e2_def = (~any_bad) & (var_D >= E2_VAR_EPS_RAD2)

    rad2deg = 180.0 / np.pi
    amps = {}
    c2_abs2 = None
    for k in (1, 2, 3, 4):
        ck_c = (2.0 / K_HARMONIC) * np.sum(D_safe * np.cos(k * theta_j)[None, :], axis=-1)
        ck_s = (2.0 / K_HARMONIC) * np.sum(D_safe * np.sin(k * theta_j)[None, :], axis=-1)
        amps[k] = np.sqrt(ck_c * ck_c + ck_s * ck_s) * rad2deg
        if k == 2:
            c2_abs2 = 0.25 * (ck_c * ck_c + ck_s * ck_s)
    E2 = np.full(M_all, np.nan, dtype=np.float64)
    E2[e2_def] = (2.0 * c2_abs2[e2_def]) / var_D[e2_def]
    min_rr = np.min(np.where(nonfinite, 0.0, r_end), axis=-1) / r_star
    return {
        "A1_deg": np.where(any_bad, np.nan, amps[1]),
        "A2_deg": np.where(any_bad, np.nan, amps[2]),
        "A3_deg": np.where(any_bad, np.nan, amps[3]),
        "A4_deg": np.where(any_bad, np.nan, amps[4]),
        "mean_drift_signed_deg": np.where(any_bad, np.nan, mean_D * rad2deg),
        "E2": E2,
        "e2_defined": e2_def,
        "min_r_ratio_64": min_rr,
        "undecodable_or_nonfinite": any_bad,
        "near_wrap_boundary": near_wrap,
        "harmonic_valid": (~any_bad) & (~near_wrap) & e2_def,
    }


def run_direct8_and_iter2_mlx(
    W_hw_np: np.ndarray,
    ring: Dict[str, object],
    batch_size: int = 100,
) -> Dict[str, np.ndarray]:
    """在同一批芯片上运行 Direct8（8 条观测）与两轮闭式迭代 Direct8_iter2（额外 8 条观测，共 16 条）。"""
    M_chips = W_hw_np.shape[0]
    # Round 1: 在原始 W 上测 8 训练角
    z1, _ = run_hold_arm_mlx(W_hw_np, "B0", None, TRAIN_ANGLES_DEG, ring, batch_size=batch_size)
    pq_d8 = np.zeros((M_chips, 2), dtype=np.float32)
    fail_d8 = np.zeros(M_chips, dtype=bool)
    for cid in range(M_chips):
        res1 = direct_from_z8_safe(z1[cid])
        fail_d8[cid] = bool(res1["cal_failed"])
        pq_d8[cid, 0] = float(res1["C"][0, 0])
        pq_d8[cid, 1] = float(res1["C"][0, 1])

    # Round 2: 在 W + M C1 M^T / N 上再测 8 训练角残差
    z2, _ = run_hold_arm_mlx(W_hw_np, "Direct8", pq_d8, TRAIN_ANGLES_DEG, ring, batch_size=batch_size)
    pq_it2 = pq_d8.copy()
    fail_it2 = fail_d8.copy()
    for cid in range(M_chips):
        if fail_d8[cid]:
            continue
        res2 = direct_from_z8_safe(z2[cid])
        if res2["cal_failed"]:
            fail_it2[cid] = True
            pq_it2[cid] = 0.0
        else:
            pq_it2[cid, 0] = float(pq_d8[cid, 0] + res2["C"][0, 0])
            pq_it2[cid, 1] = float(pq_d8[cid, 1] + res2["C"][0, 1])

    return {
        "pq_Direct8": pq_d8,
        "fail_Direct8": fail_d8,
        "pq_Direct8_iter2": pq_it2,
        "fail_Direct8_iter2": fail_it2,
    }


# =============================================================================
# 独立 CPU float64 稠密重放验证器（支持任意 N 与全部 6 臂）
# =============================================================================
def build_effective_weights_fp64(
    W_single: np.ndarray,
    arm: str,
    param_single: np.ndarray | None,
    M_np: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    N_val = M_np.shape[0]
    W = np.asarray(W_single, dtype=np.float64)
    b = np.zeros(N_val, dtype=np.float64)
    if arm == "B0":
        return W.copy(), b
    th = np.asarray(param_single, dtype=np.float64)
    if arm in ("Direct8", "Direct8_iter2", "B1_sym2"):
        p, q = th[0], th[1]
        C = np.array([[p, q], [q, -p]], dtype=np.float64)
        return W + (1.0 / N_val) * (M_np @ C @ M_np.T), b
    if arm == "B2":
        gamma, beta = th[:N_val], th[N_val:]
        return (1.0 + gamma)[:, None] * W, beta.copy()
    if arm == "Free_rank2":
        U = th[: 2 * N_val].reshape(N_val, 2)
        V = th[2 * N_val :].reshape(N_val, 2)
        return W + (1.0 / N_val) * (U @ V.T), b
    raise ValueError(f"Unknown arm: {arm}")


def replay_hold_cpu_fp64(
    W_single: np.ndarray,
    arm: str,
    param_single: np.ndarray | None,
    angles_deg: np.ndarray,
    ring: Dict[str, object],
) -> np.ndarray:
    M_np = ring["M_np"]
    N_val = M_np.shape[0]
    r_star = float(ring["r_star"])
    W_eff, b_eff = build_effective_weights_fp64(W_single, arm, param_single, M_np)
    rad = np.deg2rad(angles_deg)
    X = r_star * (np.cos(rad)[:, None] * M_np[None, :, 0] + np.sin(rad)[:, None] * M_np[None, :, 1])
    for _ in range(T_HOLD):
        X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_eff.T + b_eff[None, :])
    return (X @ M_np) / N_val


def replay_dynamic_cpu_fp64(
    W_single: np.ndarray,
    arm: str,
    param_single: np.ndarray | None,
    seqs_deg: np.ndarray,
    ring: Dict[str, object],
    start_deg: float = DYN_START_DEG,
) -> Dict[str, np.ndarray]:
    M_np = ring["M_np"]
    N_val = M_np.shape[0]
    r_star = float(ring["r_star"])
    W_eff, b_eff = build_effective_weights_fp64(W_single, arm, param_single, M_np)
    seqs = np.atleast_2d(np.asarray(seqs_deg, dtype=np.float64))
    n_seq, n_hops = seqs.shape
    targets_deg = start_deg + np.cumsum(seqs, axis=1)
    srad = math.radians(start_deg)
    x0 = r_star * (math.cos(srad) * M_np[:, 0] + math.sin(srad) * M_np[:, 1])
    X = np.tile(x0[None, :], (n_seq, 1))
    all_z = np.empty((1, n_seq, n_hops, 2), dtype=np.float64)

    for h_idx in range(n_hops):
        trad = np.deg2rad(targets_deg[:, h_idx])
        I_ext = A_P_FIXED * (
            np.cos(trad)[:, None] * M_np[None, :, 0] + np.sin(trad)[:, None] * M_np[None, :, 1]
        )
        for _ in range(T_PULSE):
            X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_eff.T + b_eff[None, :] + I_ext)
        for _ in range(T_SETTLE):
            X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_eff.T + b_eff[None, :])
        all_z[0, :, h_idx, :] = (X @ M_np) / N_val
    return score_dynamic_from_z(all_z, targets_deg, r_star)
