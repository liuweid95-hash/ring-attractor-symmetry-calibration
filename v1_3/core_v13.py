"""Paper 8 v1.3 核心模型、确定性 SeedSequence 随机流、direct() 估计器、
通用 (C, d, phi_lam) MLX 编译批量滚动内核与独立 CPU float64 稠密验证器。

严格遵守：
- 导入 mlx.core 前设置 MLX_ENABLE_TF32=0（IEEE-754 float32）
- 严禁修改 paper8_mve/v1_1 或 paper8_mve/v1_2 任何源文件
- 所有随机流均通过 SeedSequence([9132026, stage, regime, role, chip_id, arm_id, rep]) 生成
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
# 冻结模型常量（沿用 v1.2）
# =============================================================================
N: int = 200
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

DYN_START_BASE_DEG: float = 22.5
ROTATED_START_OFFSETS_DEG: Tuple[float, ...] = (0.0, 9.0, 18.0, 27.0)
ROTATED_STARTS_DEG: Tuple[float, ...] = tuple(DYN_START_BASE_DEG + off for off in ROTATED_START_OFFSETS_DEG)
DYN_STEP_ALPHABET_DEG = np.array([-144.0, -108.0, -72.0, 72.0, 108.0, 144.0], dtype=np.float64)
N_S30_SEQUENCES: int = 30
DYN_HOPS_PER_SEQ: int = 5

REGIMES: Dict[str, Dict[str, float]] = {
    "moderate": {"id": 1, "sigma_rc": 0.15, "sigma_off": 0.20},
    "strong": {"id": 2, "sigma_rc": 0.30, "sigma_off": 0.50},
}

# 阶段样本量与重复设置（冻结）
STAGE1_N_CHIPS: int = 100
STAGE1_N_REPS: int = 5
STAGE1_NOISE_SIGMAS_DEG: Tuple[float, ...] = (1.0, 3.0)
STAGE1_NOISE_REPS: int = 20

STAGE2_N_DEV: int = 5
STAGE2_N_CONFIRM: int = 50
STAGE2_N_REPS: int = 5
STAGE2_LAMBDAS: Tuple[float, ...] = (0.0, 0.25, 1.0)
STAGE2_DEV_A0_GRID: Tuple[float, ...] = (0.03, 0.1, 0.3, 1.0)
STAGE2_DEV_C0_GRID: Tuple[float, ...] = (0.005, 0.02)

# 阶段 1 锁定的 v1.2 SPSA 超参（严禁调整）
STAGE1_SPSA_HP: Dict[str, Dict[str, Tuple[float, float]]] = {
    "moderate": {"B1_sym2": (0.3, 0.005), "B1": (1.0, 0.005)},
    "strong": {"B1_sym2": (0.1, 0.005), "B1": (0.3, 0.02)},
}

# SPSA 调度与预算（沿用 v1.2）
SPSA_Q: int = 2
TRAJ_PER_STEP: int = 2 * SPSA_Q * K_TRAIN  # 32
BUDGET_STEPS: Tuple[int, int] = (50, 200)  # 1,600 和 6,400 条轨迹
SPSA_ALPHA: float = 0.602
SPSA_GAMMA: float = 0.101
SPSA_A_OFFSET: float = 20.0
MAX_STEP_CLIP: float = 10.0

# 验收与诊断阈值（冻结）
DRIFT_PASS_DEG: float = 15.0
MIN_R_RATIO_PASS: float = 0.5
MIN_DECODABLE_R: float = 1e-4
WRAP_BOUNDARY_DEG: float = 175.0
E2_VAR_EPS_RAD2: float = 1e-10
NEAR_BOUNDARY_TOL_DEG: float = 0.05  # 距 15° 判据 0.05° 内进入 CPU 重放

# =============================================================================
# 确定性 SeedSequence 映射表（0.1 节强制要求）
# =============================================================================
SEED_ROOT: int = 9132026

ROLE_IDS: Dict[str, int] = {
    "dev_chips": 1,
    "confirm_chips": 2,
    "spsa": 3,
    "sequences": 4,
    "meas_noise": 5,
    "bootstrap": 6,
}

# 确认阶段 SPSA arm_id 区间 1..99；开发阶段 SPSA arm_id 区间 101..199
ARM_IDS_CONFIRM: Dict[str, int] = {
    "B0": 0,
    "B1_sym2": 1,
    "B1": 2,
    "B1_sym2+bias": 3,
    "B1+": 4,
    "Direct4": 11,
    "Direct8": 12,
    "Direct8+bias": 13,
}
ARM_IDS_DEV: Dict[str, int] = {
    "B1_sym2": 101,
    "B1": 102,
    "B1_sym2+bias": 103,
    "B1+": 104,
}
SPSA_PARAM_DIMS: Dict[str, int] = {
    "B1_sym2": 2,
    "B1": 4,
    "B1_sym2+bias": 4,
    "B1+": 6,
}


def make_rng(
    stage: int,
    regime: int,
    role: int,
    chip_id: int = 0,
    arm_id: int = 0,
    rep: int = 0,
) -> np.random.Generator:
    """强制随机流工厂：NumPy PCG64 + SeedSequence([9132026, stage, regime, role, chip_id, arm_id, rep])。"""
    ss = np.random.SeedSequence([SEED_ROOT, int(stage), int(regime), int(role), int(chip_id), int(arm_id), int(rep)])
    return np.random.Generator(np.random.PCG64(ss))


# =============================================================================
# 哈希工具、理想环、逐芯片权重生成与 S30 序列生成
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


def build_ideal_ring() -> Dict[str, object]:
    """构建理想环吸引子、求解精确稳态半径 r* 与 4-bit 量化权重。"""
    theta = 2.0 * np.pi * np.arange(N, dtype=np.float64) / N
    m1 = np.sqrt(2.0) * np.cos(theta)
    m2 = np.sqrt(2.0) * np.sin(theta)
    M = np.stack([m1, m2], axis=1)  # [N, 2], M^T M = N I_2
    W_ideal = (G_RING / N) * (M @ M.T)

    def self_consistency(r: float) -> float:
        return float((G_RING / N) * np.dot(m1, np.tanh(r * m1)) - r)

    r_star = float(brentq(self_consistency, 0.1, 10.0, xtol=1e-15, rtol=1e-15))
    assert abs(r_star - R_STAR_REF) < 1e-12, f"r* mismatch: {r_star:.16f}"

    delta_q4 = float(np.max(np.abs(W_ideal)) / 7.0)
    W_q4 = delta_q4 * np.clip(np.round(W_ideal / delta_q4), -7.0, 7.0)

    return {
        "theta": theta,
        "m1": m1,
        "m2": m2,
        "M_np": M,
        "W_ideal_np": W_ideal,
        "W_q4_np": W_q4,
        "delta_q4": delta_q4,
        "r_star": r_star,
        "M_mx": mx.array(M.astype(np.float32)),
        "M_T_mx": mx.array(M.T.astype(np.float32)),
        "W_ideal_mx": mx.array(W_ideal.astype(np.float32)),
        "W_q4_mx": mx.array(W_q4.astype(np.float32)),
    }


def generate_chips_seeded(
    W_q4_np: np.ndarray,
    stage: int,
    regime_name: str,
    role_name: str,
    num_chips: int,
) -> Tuple[np.ndarray, mx.array, List[str]]:
    """逐芯片使用独立 SeedSequence([9132026, stage, regime_id, role_id, chip_id, 0, 0]) 生成硬件权重。"""
    reg_cfg = REGIMES[regime_name]
    reg_id = int(reg_cfg["id"])
    sigma_rc = float(reg_cfg["sigma_rc"])
    sigma_off = float(reg_cfg["sigma_off"])
    role_id = ROLE_IDS[role_name]

    W_list = np.empty((num_chips, N, N), dtype=np.float32)
    hashes: List[str] = []
    for cid in range(num_chips):
        rng = make_rng(stage, reg_id, role_id, chip_id=cid, arm_id=0, rep=0)
        xi_row = rng.standard_normal(N)
        xi_col = rng.standard_normal(N)
        a = rng.standard_normal(N)
        b = rng.standard_normal(N)
        W_hw_fp64 = (
            (1.0 + sigma_rc * xi_row)[:, None] * W_q4_np * (1.0 + sigma_rc * xi_col)[None, :]
            + (sigma_off / N) * (a[:, None] + b[None, :])
        )
        W_hw_fp32 = W_hw_fp64.astype(np.float32)
        W_list[cid] = W_hw_fp32
        hashes.append(sha256_array(W_hw_fp32))
    return W_list, mx.array(W_list), hashes


def generate_s30_sequences(
    v1_2_orig3: np.ndarray,
    v1_2_new30: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """按 0.2 节组合规则生成新主集 S30（接受第一张无重复且不与 v1.2 的 3+30 条重合的合格表）。"""
    forbidden = {tuple(int(round(x)) for x in row) for row in v1_2_orig3} | {
        tuple(int(round(x)) for x in row) for row in v1_2_new30
    }
    base_col = np.repeat(DYN_STEP_ALPHABET_DEG, N_S30_SEQUENCES // len(DYN_STEP_ALPHABET_DEG))
    assert base_col.size == N_S30_SEQUENCES

    rng = make_rng(stage=0, regime=0, role=ROLE_IDS["sequences"], chip_id=0, arm_id=0, rep=0)
    draws = 0
    while True:
        draws += 1
        cols = [rng.permutation(base_col) for _ in range(DYN_HOPS_PER_SEQ)]
        mat = np.stack(cols, axis=1)  # [30, 5]
        rows_tup = [tuple(int(round(x)) for x in row) for row in mat]
        if len(set(rows_tup)) == N_S30_SEQUENCES and all(rt not in forbidden for rt in rows_tup):
            return mat.astype(np.float64), draws


def count_covered_target_directions(seqs_deg: np.ndarray, start_angles_deg: Tuple[float, ...]) -> Dict[str, object]:
    """统计各起点与合并旋转复测实际覆盖的不同目标方向数（取模 360°，保留 0.1° 精度）。"""
    per_start = {}
    all_angles = set()
    for st in start_angles_deg:
        targets = (st + np.cumsum(seqs_deg, axis=1)) % 360.0
        uniq = sorted({round(float(x), 4) for x in targets.ravel()})
        per_start[f"{st:.1f}"] = {"n_unique_targets": len(uniq), "targets_deg": uniq}
        all_angles.update(uniq)
    return {
        "n_unique_total_across_all_starts": len(all_angles),
        "per_start": per_start,
    }


# =============================================================================
# 1.1 节参考直接估计函数（零修改严格保持）
# =============================================================================
def direct(theta: np.ndarray, psi_end: np.ndarray, *, bias: bool = False) -> Tuple[np.ndarray, np.ndarray, float]:
    """文档 1.1 节精确参考实现；输入、输出角度均为弧度。"""
    t = np.asarray(theta, dtype=float)
    y = np.asarray(psi_end, dtype=float)
    assert t.ndim == 1 and t.size in (4, 8) and y.shape == t.shape
    assert np.allclose(t, np.arange(t.size) * np.pi / 4, atol=1e-12, rtol=0)
    D = np.arctan2(np.sin(y - t), np.cos(y - t))
    s, c = np.sin(2 * t), np.cos(2 * t)
    k = 2.0 / t.size
    p = k * 0.2 * (D @ s)
    q = -k * 0.2 * (D @ c)
    C = np.array([[p, q], [q, -p]], dtype=float)
    d = np.zeros(2, dtype=float)
    if bias:
        assert t.size == 8
        d = k * (R_STAR_REF / 10.0) * np.array([D @ np.sin(t), -D @ np.cos(t)], dtype=float)
    residual = D + 5.0 * (q * c - p * s)
    return C, d, float(np.sqrt(np.mean(residual ** 2)))


def direct_from_z_safe(
    z_obs: np.ndarray,
    *,
    K: int,
    bias: bool = False,
) -> Dict[str, object]:
    """从原始终点 2D 投影 z_obs [K, 2] 执行 direct()，显式检测解码失败与非有限异常。"""
    assert z_obs.shape == (K, 2)
    r_obs = np.linalg.norm(z_obs, axis=-1)
    bad = (~np.isfinite(z_obs[:, 0])) | (~np.isfinite(z_obs[:, 1])) | (~np.isfinite(r_obs)) | (r_obs < MIN_DECODABLE_R)
    theta = np.arange(K, dtype=np.float64) * (np.pi / 4.0)
    if np.any(bad):
        return {
            "cal_failed": True,
            "C": np.zeros((2, 2), dtype=np.float64),
            "d": np.zeros(2, dtype=np.float64),
            "risk_rad": float("nan"),
            "raw_rms_rad": float("nan"),
            "D_rad": np.full(K, np.nan, dtype=np.float64),
            "psi_rad": np.full(K, np.nan, dtype=np.float64),
            "r_obs": r_obs,
        }
    psi = np.arctan2(z_obs[:, 1], z_obs[:, 0])
    D = np.arctan2(np.sin(psi - theta), np.cos(psi - theta))
    C, d, risk = direct(theta, psi, bias=bias)
    raw_rms = float(np.sqrt(np.mean(D * D)))
    return {
        "cal_failed": False,
        "C": C,
        "d": d,
        "risk_rad": risk,
        "raw_rms_rad": raw_rms,
        "D_rad": D,
        "psi_rad": psi,
        "r_obs": r_obs,
    }


def make_initial_states(
    angles_deg: np.ndarray,
    M_np: np.ndarray,
    r_val: float,
) -> Tuple[mx.array, mx.array, mx.array]:
    rad = np.deg2rad(angles_deg)
    cos_a = np.cos(rad)
    sin_a = np.sin(rad)
    X0 = r_val * (cos_a[:, None] * M_np[None, :, 0] + sin_a[:, None] * M_np[None, :, 1])
    return (
        mx.array(X0.astype(np.float32)),
        mx.array(cos_a.astype(np.float32)),
        mx.array(sin_a.astype(np.float32)),
    )


def unpack_spsa_theta_to_Cd_np(arm: str, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """将 SPSA 展平参数 theta [M, D] 映射为通用 (C [M, 2, 2], d [M, 2]) (float32)。"""
    th = np.asarray(theta, dtype=np.float32)
    M_all = th.shape[0]
    C = np.zeros((M_all, 2, 2), dtype=np.float32)
    d = np.zeros((M_all, 2), dtype=np.float32)
    if arm == "B1_sym2":
        p, q = th[:, 0], th[:, 1]
        C[:, 0, 0] = p
        C[:, 0, 1] = q
        C[:, 1, 0] = q
        C[:, 1, 1] = -p
    elif arm == "B1":
        C = th.reshape(M_all, 2, 2)
    elif arm == "B1_sym2+bias":
        p, q = th[:, 0], th[:, 1]
        C[:, 0, 0] = p
        C[:, 0, 1] = q
        C[:, 1, 0] = q
        C[:, 1, 1] = -p
        d = th[:, 2:4]
    elif arm == "B1+":
        C = th[:, :4].reshape(M_all, 2, 2)
        d = th[:, 4:6]
    else:
        raise ValueError(f"Unsupported SPSA arm: {arm}")
    return C, d


# =============================================================================
# MLX 编译核心：通用 (C, d, phi_lam) 前向滚动与 SPSA 损失评估
# =============================================================================
def _phi_lam_mx(X: mx.array, lam_arr: mx.array) -> mx.array:
    th = mx.tanh(X)
    return th + lam_arr * mx.abs(th)


def _decode_and_loss_mx(
    X: mx.array,
    M_mx: mx.array,
    cos_target: mx.array,
    sin_target: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    z = mx.matmul(X, M_mx) * (1.0 / N)
    z1 = z[..., 0]
    z2 = z[..., 1]
    r_end = mx.sqrt(z1 * z1 + z2 * z2 + 1e-12)
    cos_diff = (z1 * cos_target[None, None, :] + z2 * sin_target[None, None, :]) / r_end
    cos_diff = mx.clip(cos_diff, -1.0, 1.0)
    return mx.mean((1.0 - cos_diff) + 0.5 * mx.square((r_end - r_star_arr) / r_star_arr), axis=-1)


@mx.compile
def rollout_cd_spsa_loss(
    W_T: mx.array,
    C_batch: mx.array,
    d_batch: mx.array,
    lam_arr: mx.array,
    X0_k: mx.array,
    M_mx: mx.array,
    M_T_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """通用 SPSA 批量前向滚动，W_T: [M, N, N], C_batch: [M, P, 2, 2], d_batch: [M, P, 2]。"""
    M_all, P = C_batch.shape[0], C_batch.shape[1]
    K = X0_k.shape[0]
    C_T = mx.swapaxes(C_batch, -1, -2)
    b_eff = mx.matmul(d_batch, M_T_mx)[:, :, None, :]  # [M, P, 1, N]
    X = mx.broadcast_to(X0_k[None, None, :, :], (M_all, P, K, N))
    decay = 1.0 - DT
    inv_N = 1.0 / N
    for _ in range(T_HOLD):
        h = _phi_lam_mx(X, lam_arr)
        base = mx.reshape(mx.matmul(mx.reshape(h, (M_all, P * K, N)), W_T), (M_all, P, K, N))
        delta = mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N
        X = decay * X + DT * (base + delta + b_eff)
    return _decode_and_loss_mx(X, M_mx, cos_t, sin_t, r_star_arr)


@mx.compile
def _compiled_hold_cd_100(
    X0: mx.array,
    W_T: mx.array,
    C: mx.array,
    d: mx.array,
    lam_arr: mx.array,
    M_mx: mx.array,
    M_T_mx: mx.array,
) -> mx.array:
    """通用 100 步自由演化，X0: [M, K, N], C: [M, 2, 2], d: [M, 2]。"""
    C_T = mx.swapaxes(C, -1, -2)
    b_eff = mx.matmul(d, M_T_mx)[:, None, :]  # [M, 1, N]
    X = X0
    decay = 1.0 - DT
    inv_N = 1.0 / N
    for _ in range(T_HOLD):
        h = _phi_lam_mx(X, lam_arr)
        rec = mx.matmul(h, W_T) + mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N + b_eff
        X = decay * X + DT * rec
    return X


@mx.compile
def _compiled_dyn_hop_cd(
    X0: mx.array,
    W_T: mx.array,
    C: mx.array,
    d: mx.array,
    lam_arr: mx.array,
    M_mx: mx.array,
    M_T_mx: mx.array,
    I_ext: mx.array,
) -> mx.array:
    """通用单跳（15 步脉冲 + 60 步保持），X0: [M, S, N], I_ext: [1, S, N]。"""
    C_T = mx.swapaxes(C, -1, -2)
    b_eff = mx.matmul(d, M_T_mx)[:, None, :]
    X = X0
    decay = 1.0 - DT
    inv_N = 1.0 / N
    for _ in range(T_PULSE):
        h = _phi_lam_mx(X, lam_arr)
        rec = mx.matmul(h, W_T) + mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N + b_eff + I_ext
        X = decay * X + DT * rec
    for _ in range(T_SETTLE):
        h = _phi_lam_mx(X, lam_arr)
        rec = mx.matmul(h, W_T) + mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N + b_eff
        X = decay * X + DT * rec
    return X


def run_hold_cd_mlx(
    W_hw_np: np.ndarray,
    C_np: np.ndarray,
    d_np: np.ndarray,
    angles_deg: np.ndarray,
    ring: Dict[str, object],
    lam: float = 0.0,
    batch_size: int = 250,
    return_full_state_stats: bool = False,
) -> Tuple[np.ndarray, Dict[str, np.ndarray] | None]:
    """按块批量运行 100 步自由保持，返回 z [M, K, 2] 及可选的终态活动与离平面度统计。"""
    M_all = W_hw_np.shape[0]
    K = len(angles_deg)
    r_star = float(ring["r_star"])
    X0_k, _, _ = make_initial_states(angles_deg, ring["M_np"], r_star)
    lam_arr = mx.array(float(lam), dtype=mx.float32)

    z_out = np.empty((M_all, K, 2), dtype=np.float64)
    mean_phi = np.empty(M_all, dtype=np.float64) if return_full_state_stats else None
    mean_abs_phi = np.empty(M_all, dtype=np.float64) if return_full_state_stats else None
    off_plane_ratio = np.empty(M_all, dtype=np.float64) if return_full_state_stats else None

    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        bs = s1 - s0
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        C_mx = mx.array(C_np[s0:s1].astype(np.float32))
        d_mx = mx.array(d_np[s0:s1].astype(np.float32))
        X0 = mx.broadcast_to(X0_k[None, :, :], (bs, K, N))

        X_end = _compiled_hold_cd_100(X0, W_T, C_mx, d_mx, lam_arr, ring["M_mx"], ring["M_T_mx"])
        z = mx.matmul(X_end, ring["M_mx"]) * (1.0 / N)
        if return_full_state_stats:
            h_end = _phi_lam_mx(X_end, lam_arr)
            m_phi = mx.mean(h_end, axis=(1, 2))
            m_aphi = mx.mean(mx.abs(h_end), axis=(1, 2))
            X_proj = mx.matmul(z, ring["M_T_mx"])  # P_M X = (1/N) M M^T X
            diff = X_end - X_proj
            num = mx.sqrt(mx.mean(diff * diff, axis=(1, 2)) + 1e-24)
            den = mx.sqrt(mx.mean(X_end * X_end, axis=(1, 2)) + 1e-24)
            opr = num / den
            mx.eval(z, m_phi, m_aphi, opr)
            mean_phi[s0:s1] = np.array(m_phi, dtype=np.float64)
            mean_abs_phi[s0:s1] = np.array(m_aphi, dtype=np.float64)
            off_plane_ratio[s0:s1] = np.array(opr, dtype=np.float64)
        else:
            mx.eval(z)
        z_out[s0:s1] = np.array(z, dtype=np.float64)

    extra = (
        {
            "mean_activity_phi": mean_phi,
            "mean_abs_activity_phi": mean_abs_phi,
            "off_plane_rms_ratio": off_plane_ratio,
        }
        if return_full_state_stats
        else None
    )
    return z_out, extra


def signed_angle_diff_rad(psi_rad: np.ndarray, target_rad: np.ndarray) -> np.ndarray:
    d = psi_rad - target_rad
    return np.arctan2(np.sin(d), np.cos(d))


def score_static_from_z(z_np: np.ndarray, angles_deg: np.ndarray, r_star: float) -> Dict[str, np.ndarray]:
    r_end = np.linalg.norm(z_np, axis=-1)
    psi_rad = np.arctan2(z_np[..., 1], z_np[..., 0])
    targ_rad = np.deg2rad(angles_deg)[None, :]
    abs_deg = np.abs(np.rad2deg(signed_angle_diff_rad(psi_rad, targ_rad)))

    nonfinite = (~np.isfinite(z_np[..., 0])) | (~np.isfinite(z_np[..., 1])) | (~np.isfinite(r_end))
    undecodable = nonfinite | (r_end < MIN_DECODABLE_R)
    abs_safe = np.where(undecodable, 180.0, abs_deg)
    r_safe = np.where(nonfinite, 0.0, r_end)

    max_drift = np.max(abs_safe, axis=-1)
    mean_drift = np.mean(abs_safe, axis=-1)
    min_r_ratio = np.min(r_safe, axis=-1) / r_star
    static_pass = (max_drift < DRIFT_PASS_DEG) & (min_r_ratio > MIN_R_RATIO_PASS) & (~np.any(nonfinite, axis=-1))
    near_15 = np.any(np.abs(abs_safe - DRIFT_PASS_DEG) <= NEAR_BOUNDARY_TOL_DEG, axis=-1)

    return {
        "static_max_drift_deg": max_drift,
        "static_mean_drift_deg": mean_drift,
        "static_min_r_ratio": min_r_ratio,
        "static_pass": static_pass,
        "static_any_nonfinite": np.any(nonfinite, axis=-1),
        "static_any_undecodable": np.any(undecodable, axis=-1),
        "static_near_15deg": near_15,
    }


def evaluate_dynamic_cd_mlx(
    W_hw_np: np.ndarray,
    C_np: np.ndarray,
    d_np: np.ndarray,
    sequences_deg: np.ndarray,
    start_deg: float,
    ring: Dict[str, object],
    lam: float = 0.0,
    batch_size: int = 200,
    return_hop_arrays: bool = False,
) -> Dict[str, np.ndarray]:
    """按块批量运行无重置连续 5 跳动态切换验收。"""
    M_all = W_hw_np.shape[0]
    n_seq, n_hops = sequences_deg.shape
    M_np = ring["M_np"]
    r_star = float(ring["r_star"])
    lam_arr = mx.array(float(lam), dtype=mx.float32)

    targets_deg = start_deg + np.cumsum(sequences_deg, axis=1)  # [n_seq, n_hops]
    start_rad = math.radians(start_deg)
    x0_single = r_star * (math.cos(start_rad) * M_np[:, 0] + math.sin(start_rad) * M_np[:, 1])
    x0_mx = mx.array(x0_single.astype(np.float32))

    # 预计算每跳脉冲张量
    I_hops = []
    for h_idx in range(n_hops):
        trad = np.deg2rad(targets_deg[:, h_idx])
        I_vec = A_P_FIXED * (
            np.cos(trad)[:, None] * M_np[None, :, 0] + np.sin(trad)[:, None] * M_np[None, :, 1]
        )
        I_hops.append(mx.array(I_vec.astype(np.float32))[None, :, :])  # [1, n_seq, N]

    all_z = np.empty((M_all, n_seq, n_hops, 2), dtype=np.float64)
    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        bs = s1 - s0
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        C_mx = mx.array(C_np[s0:s1].astype(np.float32))
        d_mx = mx.array(d_np[s0:s1].astype(np.float32))
        X = mx.broadcast_to(x0_mx[None, None, :], (bs, n_seq, N))

        for h_idx in range(n_hops):
            X = _compiled_dyn_hop_cd(X, W_T, C_mx, d_mx, lam_arr, ring["M_mx"], ring["M_T_mx"], I_hops[h_idx])
            z = mx.matmul(X, ring["M_mx"]) * (1.0 / N)
            mx.eval(z)
            all_z[s0:s1, :, h_idx, :] = np.array(z, dtype=np.float64)

    return score_dynamic_from_z(all_z, targets_deg, r_star, return_hop_arrays=return_hop_arrays)


def score_dynamic_from_z(
    all_z: np.ndarray,
    targets_deg: np.ndarray,
    r_star: float,
    return_hop_arrays: bool = False,
) -> Dict[str, np.ndarray]:
    """每跳绝对误差 < 15° 且 r >= 1e-4 算成功；5 跳全过才算整条通过。"""
    r_now = np.linalg.norm(all_z, axis=-1)  # [M, n_seq, n_hops]
    psi_rad = np.arctan2(all_z[..., 1], all_z[..., 0])
    targ_rad = np.deg2rad(targets_deg)[None, :, :]
    signed_err_deg = np.rad2deg(signed_angle_diff_rad(psi_rad, targ_rad))
    abs_err_deg = np.abs(signed_err_deg)
    meas_deg = np.rad2deg(psi_rad) % 360.0

    nonfinite = (~np.isfinite(all_z[..., 0])) | (~np.isfinite(all_z[..., 1])) | (~np.isfinite(r_now))
    undecodable = nonfinite | (r_now < MIN_DECODABLE_R)
    abs_err_safe = np.where(undecodable, 180.0, abs_err_deg)
    r_ratio = np.where(nonfinite, 0.0, r_now / r_star)

    hop_ok = (~undecodable) & (abs_err_safe < DRIFT_PASS_DEG)
    seq_ok = np.all(hop_ok, axis=-1)  # [M, n_seq]
    hop_near_15 = (~undecodable) & (np.abs(abs_err_safe - DRIFT_PASS_DEG) <= NEAR_BOUNDARY_TOL_DEG)
    seq_near_15 = np.any(hop_near_15, axis=-1)  # [M, n_seq]

    out = {
        "dyn_seq_pass_count": np.sum(seq_ok, axis=-1).astype(np.int64),
        "dyn_seq_pass_rate": np.mean(seq_ok, axis=-1),
        "dyn_hop_pass_count": np.sum(hop_ok, axis=(1, 2)).astype(np.int64),
        "dyn_hop_acc": np.mean(hop_ok, axis=(1, 2)),
        "dyn_max_err_deg": np.max(abs_err_safe, axis=(1, 2)),
        "dyn_min_r_ratio": np.min(r_ratio, axis=(1, 2)),
        "dyn_any_nonfinite": np.any(nonfinite, axis=(1, 2)),
        "dyn_any_undecodable": np.any(undecodable, axis=(1, 2)),
        "dyn_any_near_15deg": np.any(seq_near_15, axis=-1),
        "dyn_near_15deg_seq_mask": seq_near_15,
    }
    if return_hop_arrays:
        out["hop_meas_deg"] = meas_deg
        out["hop_signed_err_deg"] = np.where(undecodable, np.nan, signed_err_deg)
        out["hop_abs_err_deg"] = abs_err_safe
        out["hop_r_ratio"] = r_ratio
        out["hop_ok"] = hop_ok
        out["hop_undecodable"] = undecodable
    return out


def score_harmonics_from_z(z_np: np.ndarray, r_star: float) -> Dict[str, np.ndarray]:
    """按第 1.3 / 2.2 节定义计算 64 角有符号漂移谐波 A1..A4、E2、均值漂移与半周不对称。"""
    M_all = z_np.shape[0]
    theta_j = 2.0 * np.pi * np.arange(K_HARMONIC, dtype=np.float64) / K_HARMONIC

    r_end = np.linalg.norm(z_np, axis=-1)
    nonfinite = (~np.isfinite(z_np[..., 0])) | (~np.isfinite(z_np[..., 1])) | (~np.isfinite(r_end))
    undecodable = nonfinite | (r_end < MIN_DECODABLE_R)

    psi = np.arctan2(z_np[..., 1], z_np[..., 0])
    D = signed_angle_diff_rad(psi, theta_j[None, :])
    D_safe = np.where(undecodable, 0.0, D)

    max_abs_deg = np.max(np.abs(np.rad2deg(D_safe)), axis=-1)
    near_wrap = max_abs_deg >= WRAP_BOUNDARY_DEG
    any_bad = np.any(undecodable, axis=-1)

    mean_D = np.mean(D_safe, axis=-1)
    var_D = np.mean((D_safe - mean_D[:, None]) ** 2, axis=-1)
    e2_defined = (~any_bad) & (var_D >= E2_VAR_EPS_RAD2)

    rad2deg = 180.0 / np.pi
    amps: Dict[int, np.ndarray] = {}
    c2_abs2 = None
    for k in (1, 2, 3, 4):
        # 2/64 归一的 sin(k*theta)、cos(k*theta) 欧氏范数恒等于 2*|mean(D*exp(-i*k*theta))|
        ck_cos = (2.0 / K_HARMONIC) * np.sum(D_safe * np.cos(k * theta_j)[None, :], axis=-1)
        ck_sin = (2.0 / K_HARMONIC) * np.sum(D_safe * np.sin(k * theta_j)[None, :], axis=-1)
        amps[k] = np.sqrt(ck_cos * ck_cos + ck_sin * ck_sin) * rad2deg
        if k == 2:
            c2_abs2 = 0.25 * (ck_cos * ck_cos + ck_sin * ck_sin)

    E2 = np.full(M_all, np.nan, dtype=np.float64)
    E2[e2_defined] = (2.0 * c2_abs2[e2_defined]) / var_D[e2_defined]

    half = K_HARMONIC // 2
    asym = D_safe[:, half:] - D_safe[:, :half]
    asym_max_deg = np.max(np.abs(asym), axis=-1) * rad2deg
    asym_rms_deg = np.sqrt(np.mean(asym * asym, axis=-1)) * rad2deg
    min_r_ratio = np.min(np.where(nonfinite, 0.0, r_end), axis=-1) / r_star
    harmonic_valid = (~any_bad) & (~near_wrap) & e2_defined

    return {
        "A1_deg": np.where(any_bad, np.nan, amps[1]),
        "A2_deg": np.where(any_bad, np.nan, amps[2]),
        "A3_deg": np.where(any_bad, np.nan, amps[3]),
        "A4_deg": np.where(any_bad, np.nan, amps[4]),
        "mean_drift_signed_deg": np.where(any_bad, np.nan, mean_D * rad2deg),
        "max_abs_drift_64_deg": np.where(any_bad, np.nan, max_abs_deg),
        "E2": E2,
        "e2_defined": e2_defined,
        "half_period_asym_max_deg": np.where(any_bad, np.nan, asym_max_deg),
        "half_period_asym_rms_deg": np.where(any_bad, np.nan, asym_rms_deg),
        "min_r_ratio_64": min_r_ratio,
        "undecodable_or_nonfinite": any_bad,
        "near_wrap_boundary": near_wrap,
        "harmonic_valid": harmonic_valid,
    }


# =============================================================================
# 独立 CPU float64 稠密重放验证器（不共享任何 MLX 路径）
# =============================================================================
def phi_lam_np(x: np.ndarray, lam: float) -> np.ndarray:
    th = np.tanh(x)
    return th if lam == 0.0 else (th + lam * np.abs(th))


def replay_hold_cpu_fp64(
    W_hw_single: np.ndarray,
    C_single: np.ndarray,
    d_single: np.ndarray,
    angles_deg: np.ndarray,
    ring: Dict[str, object],
    lam: float = 0.0,
    r_init: float | None = None,
    steps: int = T_HOLD,
) -> np.ndarray:
    M_np = ring["M_np"]
    r_val = float(ring["r_star"]) if r_init is None else float(r_init)
    W_eff = np.asarray(W_hw_single, dtype=np.float64) + (1.0 / N) * (
        M_np @ np.asarray(C_single, dtype=np.float64) @ M_np.T
    )
    b_eff = M_np @ np.asarray(d_single, dtype=np.float64)
    rad = np.deg2rad(angles_deg)
    X = r_val * (np.cos(rad)[:, None] * M_np[None, :, 0] + np.sin(rad)[:, None] * M_np[None, :, 1])
    for _ in range(steps):
        X = (1.0 - DT) * X + DT * (phi_lam_np(X, lam) @ W_eff.T + b_eff[None, :])
    return (X @ M_np) / N  # [K, 2]


def replay_dynamic_cpu_fp64(
    W_hw_single: np.ndarray,
    C_single: np.ndarray,
    d_single: np.ndarray,
    seqs_deg: np.ndarray,
    start_deg: float,
    ring: Dict[str, object],
    lam: float = 0.0,
) -> Dict[str, np.ndarray]:
    """完全独立的 CPU float64 稠密动态重放；支持整套 30 序列或单条临界序列。"""
    M_np = ring["M_np"]
    r_star = float(ring["r_star"])
    W_eff = np.asarray(W_hw_single, dtype=np.float64) + (1.0 / N) * (
        M_np @ np.asarray(C_single, dtype=np.float64) @ M_np.T
    )
    b_eff = M_np @ np.asarray(d_single, dtype=np.float64)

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
            X = (1.0 - DT) * X + DT * (phi_lam_np(X, lam) @ W_eff.T + b_eff[None, :] + I_ext)
        for _ in range(T_SETTLE):
            X = (1.0 - DT) * X + DT * (phi_lam_np(X, lam) @ W_eff.T + b_eff[None, :])
        all_z[0, :, h_idx, :] = (X @ M_np) / N

    return score_dynamic_from_z(all_z, targets_deg, r_star, return_hop_arrays=True)
