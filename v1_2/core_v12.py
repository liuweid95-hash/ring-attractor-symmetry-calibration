"""Paper 8 MVE v1.2 核心模型、9 臂 MLX 编译前向滚动、64 角谐波诊断、
校正结构审计与独立 CPU float64 验收模块。

严禁修改 v1.1 任何文件；所有运算在导入 mlx.core 前显式设置 MLX_ENABLE_TF32=0。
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
# 冻结模型与协议常量（v1.2）
# =============================================================================
N: int = 200
G_RING: float = 2.0
DT: float = 0.1
T_HOLD: int = 100
T_PULSE: int = 15
T_SETTLE: int = 60

K_TRAIN: int = 8
K_TEST: int = 8
K_HARMONIC: int = 64
M_CONFIRM: int = 30
M_DEV: int = 5
N_OPT_SEEDS: int = 5

# 固定脉冲幅值（沿用 v1.1 标定值，严禁重新标定）
A_P_FIXED: float = 4.4719260710477835

# 角度网格（度）
TRAIN_ANGLES_DEG = np.array([45.0 * k for k in range(K_TRAIN)], dtype=np.float64)
TEST_ANGLES_DEG = np.array([22.5 + 45.0 * k for k in range(K_TEST)], dtype=np.float64)
HARMONIC_ANGLES_DEG = np.array([360.0 * j / K_HARMONIC for j in range(K_HARMONIC)], dtype=np.float64)

# 动态切换：起点 22.5°，原 3 条标定序列（仅作复现）
DYN_START_DEG: float = 22.5
ORIG3_SEQUENCES_DEG = np.array(
    [
        [+72.0, -144.0, +108.0, -72.0, +144.0],
        [-108.0, +144.0, -72.0, +108.0, -144.0],
        [+144.0, +72.0, -108.0, -72.0, +108.0],
    ],
    dtype=np.float64,
)
DYN_STEP_ALPHABET_DEG = np.array([-144.0, -108.0, -72.0, 72.0, 108.0, 144.0], dtype=np.float64)
N_NEW_SEQUENCES: int = 30
DYN_STEPS_PER_SEQ: int = 5

# 硬件失配两档规格（冻结）
REGIMES: Dict[str, Dict[str, float]] = {
    "moderate": {"sigma_rc": 0.15, "sigma_off": 0.20},
    "strong": {"sigma_rc": 0.30, "sigma_off": 0.50},
}

# 全部实验臂清单（B0 + 8 个可训练臂；协议第 4 节 & 第 7 节完整覆盖）
TRAINABLE_ARMS: Tuple[str, ...] = (
    "B1",
    "B1_sym2",
    "B1+",
    "R_plane",
    "M_rank1",
    "B2",
    "B3",
    "Free_rank2",
)
ALL_ARMS: Tuple[str, ...] = ("B0",) + TRAINABLE_ARMS
LOW_DIM_ARMS: Tuple[str, ...] = ("B1", "B1_sym2", "B1+", "R_plane", "M_rank1")

ARM_PARAM_COUNTS: Dict[str, int] = {
    "B0": 0,
    "B1": 4,
    "B1_sym2": 2,
    "B1+": 6,
    "R_plane": 4,
    "M_rank1": 4,
    "B2": 2 * N,
    "B3": 2 * N,
    "Free_rank2": 4 * N,
}

# 全新且与 v1.1 互不重叠的确定性种子表（全部 88xxxxxx 命名空间）
SEEDS_V12 = {
    "confirm_chips": {"moderate": 88100101, "strong": 88100201},
    "dev_chips": {"moderate": 88200101, "strong": 88200201},
    "new30_sequences": 88300001,
    # R_plane：每次重复（rep 0..4）预抽一组随机正交平面，跨芯片共用；dev 另设独立平面
    "r_plane_dev": {"moderate": 88400001, "strong": 88400002},
    "r_plane_confirm_reps": {
        "moderate": [88410100 + r for r in range(N_OPT_SEEDS)],
        "strong": [88420100 + r for r in range(N_OPT_SEEDS)],
    },
    # M_rank1 / B3 / Free_rank2 的随机非对称初始因子种子基址
    "init_factor_dev_base": 88500000,
    "init_factor_confirm_base": 88550000,
    # SPSA Rademacher 扰动种子基址
    "spsa_dev_base": 88600000,
    "spsa_confirm_base": 88700000,
    # Bootstrap 统计重采样种子
    "bootstrap": 88900001,
}

# 验收与诊断阈值（冻结）
DRIFT_PASS_DEG: float = 15.0
MIN_R_RATIO_PASS: float = 0.5
E2_VAR_EPS_RAD2: float = 1e-10
MIN_DECODABLE_R: float = 1e-4
WRAP_BOUNDARY_DEG: float = 175.0
NUM_RANK_REL_TOL: float = 1e-5

# SPSA 预算与衰减调度（沿用 v1.1）
SPSA_Q: int = 2
TRAJ_PER_STEP: int = 2 * SPSA_Q * K_TRAIN  # 32
BUDGET_STEPS: Tuple[int, int] = (50, 200)  # 1,600 和 6,400 条轨迹
SPSA_ALPHA: float = 0.602
SPSA_GAMMA: float = 0.101
SPSA_A_OFFSET: float = 20.0
MAIN_MAX_STEP_CLIP: float = 10.0
SENS_MAX_STEP_CLIP: float = 0.5

# 同等开发搜索资源：全部 8 个可训练臂均为 8 x 7 = 56 个 (a0, c0) 组合
DEV_A0_GRIDS: Dict[str, List[float]] = {
    "B1": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
    "B1_sym2": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
    "B1+": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
    "R_plane": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
    "M_rank1": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
    "B2": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0],
    "B3": [30.0, 100.0, 300.0, 750.0, 1500.0, 3000.0, 6000.0, 12000.0],
    "Free_rank2": [30.0, 100.0, 300.0, 750.0, 1500.0, 3000.0, 6000.0, 12000.0],
}
DEV_C0_GRIDS: Dict[str, List[float]] = {
    arm: [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4] for arm in TRAINABLE_ARMS
}


# =============================================================================
# 哈希工具、理想环、芯片、新序列与随机平面生成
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

    r_star = float(brentq(self_consistency, 0.1, 10.0, xtol=1e-14, rtol=1e-14))
    assert abs(r_star - 1.63790236) < 1e-5, f"r* out of tolerance: {r_star}"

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


def generate_chips_np_and_mx(
    W_q4_np: np.ndarray,
    num_chips: int,
    sigma_rc: float,
    sigma_off: float,
    seed: int,
) -> Tuple[np.ndarray, mx.array, List[str]]:
    """生成批量硬件失配权重矩阵，返回 float32 numpy、MLX 张量与逐芯片权重哈希。"""
    rng = np.random.Generator(np.random.PCG64(seed))
    xi_row = rng.standard_normal((num_chips, N))
    xi_col = rng.standard_normal((num_chips, N))
    a = rng.standard_normal((num_chips, N))
    b = rng.standard_normal((num_chips, N))

    scale_row = (1.0 + sigma_rc * xi_row)[:, :, None]
    scale_col = (1.0 + sigma_rc * xi_col)[:, None, :]
    offset = (sigma_off / N) * (a[:, :, None] + b[:, None, :])
    W_hw_fp64 = scale_row * W_q4_np[None, :, :] * scale_col + offset
    W_hw_fp32 = W_hw_fp64.astype(np.float32)
    hashes = [sha256_array(W_hw_fp32[i]) for i in range(num_chips)]
    return W_hw_fp32, mx.array(W_hw_fp32), hashes


def generate_new30_sequences(seed: int = SEEDS_V12["new30_sequences"]) -> np.ndarray:
    """从 {±72°, ±108°, ±144°} 等概率独立抽取 30 条互不重复且不与原 3 条重复的 5 跳序列。"""
    rng = np.random.Generator(np.random.PCG64(seed))
    forbidden = {tuple(int(round(x)) for x in row) for row in ORIG3_SEQUENCES_DEG}
    seen = set(forbidden)
    chosen: List[Tuple[int, ...]] = []
    while len(chosen) < N_NEW_SEQUENCES:
        idx = rng.integers(0, len(DYN_STEP_ALPHABET_DEG), size=DYN_STEPS_PER_SEQ)
        seq = tuple(int(round(DYN_STEP_ALPHABET_DEG[i])) for i in idx)
        if seq not in seen:
            seen.add(seq)
            chosen.append(seq)
    return np.array(chosen, dtype=np.float64)


def generate_random_plane(seed: int) -> np.ndarray:
    """高斯矩阵 QR 正交化并缩放，使 R^T R = N I_2（返回 float64 [N, 2]）。"""
    rng = np.random.Generator(np.random.PCG64(seed))
    G = rng.standard_normal((N, 2))
    Q, R_upper = np.linalg.qr(G, mode="reduced")  # Q: [N, 2], Q^T Q = I_2
    # 固定 QR 符号约定（对角元非负）保证严格可复现
    signs = np.sign(np.diag(R_upper))
    signs[signs == 0.0] = 1.0
    Q = Q * signs[None, :]
    R = math.sqrt(N) * Q
    # 验证正交归一化
    assert np.allclose(R.T @ R, N * np.eye(2), atol=1e-10)
    return R


def subspace_principal_cosines(R: np.ndarray, M: np.ndarray) -> List[float]:
    """计算两个已归一化至 R^T R = M^T M = N I_2 的二维子空间主夹角余弦。"""
    G = (R.T @ M) / N
    s = np.linalg.svd(G, compute_uv=False)
    return [float(x) for x in s]


def make_initial_states(
    angles_deg: np.ndarray,
    M_np: np.ndarray,
    r_star: float,
) -> Tuple[mx.array, mx.array, mx.array]:
    """根据给定角度列表（度）生成初始状态 X0 [K, N] 及目标 cos/sin [K]。"""
    rad = np.deg2rad(angles_deg)
    cos_a = np.cos(rad)
    sin_a = np.sin(rad)
    X0 = r_star * (cos_a[:, None] * M_np[None, :, 0] + sin_a[:, None] * M_np[None, :, 1])
    return (
        mx.array(X0.astype(np.float32)),
        mx.array(cos_a.astype(np.float32)),
        mx.array(sin_a.astype(np.float32)),
    )


def init_arm_theta_np(
    arm: str,
    num_chips: int,
    factor_seed: int,
) -> np.ndarray:
    """按第 4 节规格生成各可训练臂初始参数（float32 [M, D]），确保所有臂初始校正严格为零。"""
    rng = np.random.Generator(np.random.PCG64(factor_seed))
    if arm == "B1":
        return np.zeros((num_chips, 4), dtype=np.float32)
    if arm == "B1_sym2":
        return np.zeros((num_chips, 2), dtype=np.float32)
    if arm == "B1+":
        return np.zeros((num_chips, 6), dtype=np.float32)
    if arm == "R_plane":
        return np.zeros((num_chips, 4), dtype=np.float32)
    if arm == "M_rank1":
        # a = (0, 0), b 为随机二维单位向量
        a0 = np.zeros((num_chips, 2), dtype=np.float64)
        b_raw = rng.standard_normal((num_chips, 2))
        b0 = b_raw / np.linalg.norm(b_raw, axis=-1, keepdims=True)
        return np.concatenate([a0, b0], axis=-1).astype(np.float32)
    if arm == "B2":
        return np.zeros((num_chips, 2 * N), dtype=np.float32)
    if arm == "B3":
        # u = 0, v ~ N(0, I_N) 归一化至 RMS = 1
        u0 = np.zeros((num_chips, N), dtype=np.float64)
        v_raw = rng.standard_normal((num_chips, N))
        v0 = v_raw / np.sqrt(np.mean(v_raw * v_raw, axis=-1, keepdims=True))
        return np.concatenate([u0, v0], axis=-1).astype(np.float32)
    if arm == "Free_rank2":
        # U: [M, N, 2] = 0, V: [M, N, 2] 各列独立高斯并分别归一化至 RMS = 1
        U0 = np.zeros((num_chips, N, 2), dtype=np.float64)
        V_raw = rng.standard_normal((num_chips, N, 2))
        V0 = V_raw / np.sqrt(np.mean(V_raw * V_raw, axis=1, keepdims=True))
        return np.concatenate([U0.reshape(num_chips, 2 * N), V0.reshape(num_chips, 2 * N)], axis=-1).astype(
            np.float32
        )
    raise ValueError(f"Unknown trainable arm: {arm}")


# =============================================================================
# 编译好的 MLX 批量前向滚动核心（所有 8 个可训练臂）
# =============================================================================
def _decode_and_loss(
    X: mx.array,
    M_mx: mx.array,
    cos_target: mx.array,
    sin_target: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """X: [M, P, K, N] -> L_static [M, P]。"""
    z = mx.matmul(X, M_mx) * (1.0 / N)
    z1 = z[..., 0]
    z2 = z[..., 1]
    r_end = mx.sqrt(z1 * z1 + z2 * z2 + 1e-12)
    cos_diff = (z1 * cos_target[None, None, :] + z2 * sin_target[None, None, :]) / r_end
    cos_diff = mx.clip(cos_diff, -1.0, 1.0)
    ang_term = 1.0 - cos_diff
    rad_term = 0.5 * mx.square((r_end - r_star_arr) / r_star_arr)
    return mx.mean(ang_term + rad_term, axis=-1)


@mx.compile
def rollout_b1_loss(
    W_T: mx.array,
    theta_eval: mx.array,
    X0_k: mx.array,
    M_mx: mx.array,
    M_T_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """B1: DeltaW = M C M^T / N，theta_eval [M, P, 4]。"""
    M_chips, P, _ = theta_eval.shape
    K = X0_k.shape[0]
    C_batch = mx.reshape(theta_eval, (M_chips, P, 2, 2))
    C_T = mx.swapaxes(C_batch, -1, -2)
    X = mx.broadcast_to(X0_k[None, None, :, :], (M_chips, P, K, N))
    decay = 1.0 - DT
    inv_N = 1.0 / N
    for _ in range(T_HOLD):
        h = mx.tanh(X)
        base = mx.reshape(mx.matmul(mx.reshape(h, (M_chips, P * K, N)), W_T), (M_chips, P, K, N))
        delta = mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N
        X = decay * X + DT * (base + delta)
    return _decode_and_loss(X, M_mx, cos_t, sin_t, r_star_arr)


@mx.compile
def rollout_b1_sym2_loss(
    W_T: mx.array,
    theta_eval: mx.array,
    X0_k: mx.array,
    M_mx: mx.array,
    M_T_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """B1_sym2: C = [[p, q], [q, -p]]，theta_eval [M, P, 2]。"""
    M_chips, P, _ = theta_eval.shape
    K = X0_k.shape[0]
    p = theta_eval[..., 0]
    q = theta_eval[..., 1]
    row0 = mx.stack([p, q], axis=-1)
    row1 = mx.stack([q, -p], axis=-1)
    C_batch = mx.stack([row0, row1], axis=-2)  # [M, P, 2, 2], 对称故 C^T = C
    X = mx.broadcast_to(X0_k[None, None, :, :], (M_chips, P, K, N))
    decay = 1.0 - DT
    inv_N = 1.0 / N
    for _ in range(T_HOLD):
        h = mx.tanh(X)
        base = mx.reshape(mx.matmul(mx.reshape(h, (M_chips, P * K, N)), W_T), (M_chips, P, K, N))
        delta = mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_batch), M_T_mx) * inv_N
        X = decay * X + DT * (base + delta)
    return _decode_and_loss(X, M_mx, cos_t, sin_t, r_star_arr)


@mx.compile
def rollout_b1_plus_loss(
    W_T: mx.array,
    theta_eval: mx.array,
    X0_k: mx.array,
    M_mx: mx.array,
    M_T_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """B1+: B1 加 b_eff = M d，theta_eval [M, P, 6]（前 4 为 C，后 2 为 d）。"""
    M_chips, P, _ = theta_eval.shape
    K = X0_k.shape[0]
    C_batch = mx.reshape(theta_eval[..., :4], (M_chips, P, 2, 2))
    C_T = mx.swapaxes(C_batch, -1, -2)
    d_batch = theta_eval[..., 4:6]  # [M, P, 2]
    b_eff = mx.matmul(d_batch, M_T_mx)[:, :, None, :]  # [M, P, 1, N]
    X = mx.broadcast_to(X0_k[None, None, :, :], (M_chips, P, K, N))
    decay = 1.0 - DT
    inv_N = 1.0 / N
    for _ in range(T_HOLD):
        h = mx.tanh(X)
        base = mx.reshape(mx.matmul(mx.reshape(h, (M_chips, P * K, N)), W_T), (M_chips, P, K, N))
        delta = mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N
        X = decay * X + DT * (base + delta + b_eff)
    return _decode_and_loss(X, M_mx, cos_t, sin_t, r_star_arr)


@mx.compile
def rollout_r_plane_loss(
    W_T: mx.array,
    theta_eval: mx.array,
    R_batch: mx.array,
    X0_k: mx.array,
    M_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """R_plane: DeltaW = R C R^T / N，theta_eval [M, P, 4]，R_batch [M, N, 2]。"""
    M_chips, P, _ = theta_eval.shape
    K = X0_k.shape[0]
    C_batch = mx.reshape(theta_eval, (M_chips, P, 2, 2))
    C_T = mx.swapaxes(C_batch, -1, -2)  # [M, P, 2, 2]
    R_exp = R_batch[:, None, :, :]  # [M, 1, N, 2]
    R_T_exp = mx.swapaxes(R_exp, -1, -2)  # [M, 1, 2, N]
    X = mx.broadcast_to(X0_k[None, None, :, :], (M_chips, P, K, N))
    decay = 1.0 - DT
    inv_N = 1.0 / N
    for _ in range(T_HOLD):
        h = mx.tanh(X)
        base = mx.reshape(mx.matmul(mx.reshape(h, (M_chips, P * K, N)), W_T), (M_chips, P, K, N))
        proj = mx.matmul(h, R_exp)  # [M, P, K, 2]
        mid = mx.matmul(proj, C_T)  # [M, P, K, 2]
        delta = mx.matmul(mid, R_T_exp) * inv_N  # [M, P, K, N]
        X = decay * X + DT * (base + delta)
    return _decode_and_loss(X, M_mx, cos_t, sin_t, r_star_arr)


@mx.compile
def rollout_m_rank1_loss(
    W_T: mx.array,
    theta_eval: mx.array,
    X0_k: mx.array,
    M_mx: mx.array,
    M_T_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """M_rank1: DeltaW = M (a b^T) M^T / N，theta_eval [M, P, 4]（前 2 为 a，后 2 为 b）。"""
    M_chips, P, _ = theta_eval.shape
    K = X0_k.shape[0]
    a_b = theta_eval[..., :2]  # [M, P, 2]
    b_b = theta_eval[..., 2:4]  # [M, P, 2]
    # C = a b^T -> C^T = b a^T: [M, P, 2, 2]
    C_T = b_b[..., :, None] * a_b[..., None, :]
    X = mx.broadcast_to(X0_k[None, None, :, :], (M_chips, P, K, N))
    decay = 1.0 - DT
    inv_N = 1.0 / N
    for _ in range(T_HOLD):
        h = mx.tanh(X)
        base = mx.reshape(mx.matmul(mx.reshape(h, (M_chips, P * K, N)), W_T), (M_chips, P, K, N))
        delta = mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N
        X = decay * X + DT * (base + delta)
    return _decode_and_loss(X, M_mx, cos_t, sin_t, r_star_arr)


@mx.compile
def rollout_b2_loss(
    W_T: mx.array,
    theta_eval: mx.array,
    X0_k: mx.array,
    M_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """B2: W_eff = diag(1 + gamma) W_hw, b_eff = beta，theta_eval [M, P, 2N]。"""
    M_chips, P, _ = theta_eval.shape
    K = X0_k.shape[0]
    gain = 1.0 + theta_eval[:, :, None, :N]
    bias = theta_eval[:, :, None, N:]
    X = mx.broadcast_to(X0_k[None, None, :, :], (M_chips, P, K, N))
    decay = 1.0 - DT
    for _ in range(T_HOLD):
        h = mx.tanh(X)
        base = mx.reshape(mx.matmul(mx.reshape(h, (M_chips, P * K, N)), W_T), (M_chips, P, K, N))
        X = decay * X + DT * (base * gain + bias)
    return _decode_and_loss(X, M_mx, cos_t, sin_t, r_star_arr)


@mx.compile
def rollout_b3_loss(
    W_T: mx.array,
    theta_eval: mx.array,
    X0_k: mx.array,
    M_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """B3: 因子旁路 (tanh(X) @ v) * u / N，theta_eval [M, P, 2N]。"""
    M_chips, P, _ = theta_eval.shape
    K = X0_k.shape[0]
    u_exp = theta_eval[:, :, None, :N] * (1.0 / N)
    v_exp = theta_eval[:, :, None, N:]
    X = mx.broadcast_to(X0_k[None, None, :, :], (M_chips, P, K, N))
    decay = 1.0 - DT
    for _ in range(T_HOLD):
        h = mx.tanh(X)
        base = mx.reshape(mx.matmul(mx.reshape(h, (M_chips, P * K, N)), W_T), (M_chips, P, K, N))
        dot = mx.sum(h * v_exp, axis=-1, keepdims=True)
        X = decay * X + DT * (base + dot * u_exp)
    return _decode_and_loss(X, M_mx, cos_t, sin_t, r_star_arr)


@mx.compile
def rollout_free_rank2_loss(
    W_T: mx.array,
    theta_eval: mx.array,
    X0_k: mx.array,
    M_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
) -> mx.array:
    """Free_rank2: 因子旁路 (tanh(X) @ V) @ U.T / N，theta_eval [M, P, 4N]。"""
    M_chips, P, _ = theta_eval.shape
    K = X0_k.shape[0]
    U = mx.reshape(theta_eval[:, :, : 2 * N], (M_chips, P, N, 2))
    V = mx.reshape(theta_eval[:, :, 2 * N :], (M_chips, P, N, 2))
    U_T = mx.swapaxes(U, -1, -2) * (1.0 / N)  # [M, P, 2, N]
    X = mx.broadcast_to(X0_k[None, None, :, :], (M_chips, P, K, N))
    decay = 1.0 - DT
    for _ in range(T_HOLD):
        h = mx.tanh(X)
        base = mx.reshape(mx.matmul(mx.reshape(h, (M_chips, P * K, N)), W_T), (M_chips, P, K, N))
        # (tanh(X) @ V) @ U.T / N
        delta = mx.matmul(mx.matmul(h, V), U_T)
        X = decay * X + DT * (base + delta)
    return _decode_and_loss(X, M_mx, cos_t, sin_t, r_star_arr)


def eval_arm_batch_loss(
    arm: str,
    W_T: mx.array,
    theta_eval: mx.array,
    X0_train: mx.array,
    M_mx: mx.array,
    M_T_mx: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    r_star_arr: mx.array,
    R_batch: mx.array | None = None,
) -> mx.array:
    """统一分发接口：theta_eval [M, P, D] -> L_static [M, P]。"""
    if arm == "B1":
        return rollout_b1_loss(W_T, theta_eval, X0_train, M_mx, M_T_mx, cos_t, sin_t, r_star_arr)
    if arm == "B1_sym2":
        return rollout_b1_sym2_loss(W_T, theta_eval, X0_train, M_mx, M_T_mx, cos_t, sin_t, r_star_arr)
    if arm == "B1+":
        return rollout_b1_plus_loss(W_T, theta_eval, X0_train, M_mx, M_T_mx, cos_t, sin_t, r_star_arr)
    if arm == "R_plane":
        assert R_batch is not None
        return rollout_r_plane_loss(W_T, theta_eval, R_batch, X0_train, M_mx, cos_t, sin_t, r_star_arr)
    if arm == "M_rank1":
        return rollout_m_rank1_loss(W_T, theta_eval, X0_train, M_mx, M_T_mx, cos_t, sin_t, r_star_arr)
    if arm == "B2":
        return rollout_b2_loss(W_T, theta_eval, X0_train, M_mx, cos_t, sin_t, r_star_arr)
    if arm == "B3":
        return rollout_b3_loss(W_T, theta_eval, X0_train, M_mx, cos_t, sin_t, r_star_arr)
    if arm == "Free_rank2":
        return rollout_free_rank2_loss(W_T, theta_eval, X0_train, M_mx, cos_t, sin_t, r_star_arr)
    raise ValueError(f"Unsupported arm: {arm}")


# =============================================================================
# 编译好的快速验收滚动核心（静态 / 64 角谐波 / 任意数量动态切换序列）
# =============================================================================
def _step_arm_flat(
    X: mx.array,
    W_T: mx.array,
    arm: str,
    theta: mx.array | None,
    M_mx: mx.array,
    M_T_mx: mx.array,
    R_batch: mx.array | None,
    I_ext: mx.array | None,
) -> mx.array:
    """单步推进，X: [M_all, B, N]，W_T: [M_all, N, N]，theta: [M_all, D]。"""
    h = mx.tanh(X)
    rec = mx.matmul(h, W_T)
    inv_N = 1.0 / N
    if arm == "B0":
        pass
    elif arm == "B1":
        C = mx.reshape(theta, (theta.shape[0], 2, 2))
        C_T = mx.swapaxes(C, -1, -2)
        rec = rec + mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N
    elif arm == "B1_sym2":
        p = theta[:, 0]
        q = theta[:, 1]
        C = mx.stack([mx.stack([p, q], axis=-1), mx.stack([q, -p], axis=-1)], axis=-2)
        rec = rec + mx.matmul(mx.matmul(mx.matmul(h, M_mx), C), M_T_mx) * inv_N
    elif arm == "B1+":
        C = mx.reshape(theta[:, :4], (theta.shape[0], 2, 2))
        C_T = mx.swapaxes(C, -1, -2)
        b_eff = mx.matmul(theta[:, 4:6], M_T_mx)[:, None, :]
        rec = rec + mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N + b_eff
    elif arm == "R_plane":
        C = mx.reshape(theta, (theta.shape[0], 2, 2))
        C_T = mx.swapaxes(C, -1, -2)
        R_T = mx.swapaxes(R_batch, -1, -2)
        rec = rec + mx.matmul(mx.matmul(mx.matmul(h, R_batch), C_T), R_T) * inv_N
    elif arm == "M_rank1":
        a_b = theta[:, :2]
        b_b = theta[:, 2:4]
        C_T = b_b[:, :, None] * a_b[:, None, :]
        rec = rec + mx.matmul(mx.matmul(mx.matmul(h, M_mx), C_T), M_T_mx) * inv_N
    elif arm == "B2":
        rec = rec * (1.0 + theta[:, None, :N]) + theta[:, None, N:]
    elif arm == "B3":
        dot = mx.sum(h * theta[:, None, N:], axis=-1, keepdims=True)
        rec = rec + dot * theta[:, None, :N] * inv_N
    elif arm == "Free_rank2":
        M_all = theta.shape[0]
        U = mx.reshape(theta[:, : 2 * N], (M_all, N, 2))
        V = mx.reshape(theta[:, 2 * N :], (M_all, N, 2))
        U_T = mx.swapaxes(U, -1, -2) * inv_N
        rec = rec + mx.matmul(mx.matmul(h, V), U_T)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    if I_ext is not None:
        rec = rec + I_ext
    return (1.0 - DT) * X + DT * rec


def _make_compiled_hold_runner(arm: str, steps: int):
    @mx.compile
    def _run(X0, W_T, theta, M_mx, M_T_mx, R_batch):
        X = X0
        for _ in range(steps):
            X = _step_arm_flat(X, W_T, arm, theta, M_mx, M_T_mx, R_batch, None)
        return X

    return _run


def _make_compiled_dyn_hop_runner(arm: str):
    @mx.compile
    def _run_hop(X0, W_T, theta, M_mx, M_T_mx, R_batch, I_ext):
        X = X0
        for _ in range(T_PULSE):
            X = _step_arm_flat(X, W_T, arm, theta, M_mx, M_T_mx, R_batch, I_ext)
        for _ in range(T_SETTLE):
            X = _step_arm_flat(X, W_T, arm, theta, M_mx, M_T_mx, R_batch, None)
        return X

    return _run_hop


_COMPILED_HOLD_CACHE: Dict[Tuple[str, int], object] = {}
_COMPILED_HOP_CACHE: Dict[str, object] = {}


def _run_hold_mlx(
    W_hw: mx.array,
    arm: str,
    theta: mx.array | None,
    X0_k: mx.array,
    ring: Dict[str, object],
    R_batch: mx.array | None = None,
    steps: int = T_HOLD,
) -> np.ndarray:
    """运行 steps 步自由保持并返回终态 2D 潜变量 z [M_all, K, 2] (float64 numpy)。"""
    key = (arm, steps)
    if key not in _COMPILED_HOLD_CACHE:
        _COMPILED_HOLD_CACHE[key] = _make_compiled_hold_runner(arm, steps)
    runner = _COMPILED_HOLD_CACHE[key]

    M_all = W_hw.shape[0]
    K = X0_k.shape[0]
    W_T = mx.swapaxes(W_hw, -1, -2)
    X0 = mx.broadcast_to(X0_k[None, :, :], (M_all, K, N))
    dummy = mx.zeros((1,), dtype=mx.float32)
    th_arg = dummy if theta is None else theta
    R_arg = dummy if R_batch is None else R_batch

    X_end = runner(X0, W_T, th_arg, ring["M_mx"], ring["M_T_mx"], R_arg)
    z = mx.matmul(X_end, ring["M_mx"]) * (1.0 / N)
    mx.eval(z)
    return np.array(z, dtype=np.float64)


def signed_angle_diff_rad(psi_rad: np.ndarray, target_rad: np.ndarray) -> np.ndarray:
    """按第 6 节冻结公式：D = atan2(sin(psi - theta), cos(psi - theta))。"""
    diff = psi_rad - target_rad
    return np.arctan2(np.sin(diff), np.cos(diff))


def evaluate_static_mlx(
    W_hw: mx.array,
    arm: str,
    theta: mx.array | None,
    ring: Dict[str, object],
    angles_deg: np.ndarray = TEST_ANGLES_DEG,
    R_batch: mx.array | None = None,
) -> Dict[str, np.ndarray]:
    """留出角静态保持验收（MLX float32 批量）。"""
    r_star = float(ring["r_star"])
    X0_k, _, _ = make_initial_states(angles_deg, ring["M_np"], r_star)
    z_np = _run_hold_mlx(W_hw, arm, theta, X0_k, ring, R_batch=R_batch, steps=T_HOLD)
    return _score_static_from_z(z_np, angles_deg, r_star)


def _score_static_from_z(
    z_np: np.ndarray,
    angles_deg: np.ndarray,
    r_star: float,
) -> Dict[str, np.ndarray]:
    r_end = np.linalg.norm(z_np, axis=-1)  # [M, K]
    psi_rad = np.arctan2(z_np[..., 1], z_np[..., 0])
    targ_rad = np.deg2rad(angles_deg)[None, :]
    signed_deg = np.rad2deg(signed_angle_diff_rad(psi_rad, targ_rad))
    abs_deg = np.abs(signed_deg)

    nonfinite = (~np.isfinite(z_np[..., 0])) | (~np.isfinite(z_np[..., 1])) | (~np.isfinite(r_end))
    undecodable = nonfinite | (r_end < MIN_DECODABLE_R)
    abs_deg_safe = np.where(undecodable, 180.0, abs_deg)
    r_end_safe = np.where(nonfinite, 0.0, r_end)

    max_drift = np.max(abs_deg_safe, axis=-1)
    mean_drift = np.mean(abs_deg_safe, axis=-1)
    min_r_ratio = np.min(r_end_safe, axis=-1) / r_star
    mean_r = np.mean(r_end_safe, axis=-1)
    static_pass = (max_drift < DRIFT_PASS_DEG) & (min_r_ratio > MIN_R_RATIO_PASS) & (~np.any(nonfinite, axis=-1))

    return {
        "static_max_drift_deg": max_drift,
        "static_mean_drift_deg": mean_drift,
        "static_min_r_ratio": min_r_ratio,
        "static_mean_r": mean_r,
        "static_pass": static_pass,
        "static_any_nonfinite": np.any(nonfinite, axis=-1),
        "static_any_undecodable": np.any(undecodable, axis=-1),
    }


def evaluate_dynamic_mlx(
    W_hw: mx.array,
    arm: str,
    theta: mx.array | None,
    ring: Dict[str, object],
    sequences_deg: np.ndarray,
    A_p: float = A_P_FIXED,
    R_batch: mx.array | None = None,
) -> Dict[str, np.ndarray]:
    """连续无重置动态切换验收（MLX float32 批量），支持原 3 条或新 30 条序列。"""
    if arm not in _COMPILED_HOP_CACHE:
        _COMPILED_HOP_CACHE[arm] = _make_compiled_dyn_hop_runner(arm)
    hop_runner = _COMPILED_HOP_CACHE[arm]

    M_all = W_hw.shape[0]
    n_seq, n_steps = sequences_deg.shape
    W_T = mx.swapaxes(W_hw, -1, -2)
    M_np = ring["M_np"]
    r_star = float(ring["r_star"])

    targets_deg = DYN_START_DEG + np.cumsum(sequences_deg, axis=1)
    start_rad = math.radians(DYN_START_DEG)
    x0_single = r_star * (math.cos(start_rad) * M_np[:, 0] + math.sin(start_rad) * M_np[:, 1])
    X = mx.broadcast_to(mx.array(x0_single.astype(np.float32))[None, None, :], (M_all, n_seq, N))
    dummy = mx.zeros((1,), dtype=mx.float32)
    th_arg = dummy if theta is None else theta
    R_arg = dummy if R_batch is None else R_batch

    all_z = np.zeros((M_all, n_seq, n_steps, 2), dtype=np.float64)
    for s in range(n_steps):
        targ_rad = np.deg2rad(targets_deg[:, s])
        I_vec = A_p * (
            np.cos(targ_rad)[:, None] * M_np[None, :, 0]
            + np.sin(targ_rad)[:, None] * M_np[None, :, 1]
        )
        I_mx = mx.array(I_vec.astype(np.float32))[None, :, :]
        X = hop_runner(X, W_T, th_arg, ring["M_mx"], ring["M_T_mx"], R_arg, I_mx)
        z = mx.matmul(X, ring["M_mx"]) * (1.0 / N)
        mx.eval(z)
        all_z[:, :, s, :] = np.array(z, dtype=np.float64)

    return _score_dynamic_from_z(all_z, targets_deg, r_star)


def _score_dynamic_from_z(
    all_z: np.ndarray,
    targets_deg: np.ndarray,
    r_star: float,
) -> Dict[str, np.ndarray]:
    """all_z: [M, n_seq, n_steps, 2], targets_deg: [n_seq, n_steps]。"""
    r_now = np.linalg.norm(all_z, axis=-1)  # [M, n_seq, n_steps]
    psi_rad = np.arctan2(all_z[..., 1], all_z[..., 0])
    targ_rad = np.deg2rad(targets_deg)[None, :, :]
    abs_err = np.abs(np.rad2deg(signed_angle_diff_rad(psi_rad, targ_rad)))

    nonfinite = (~np.isfinite(all_z[..., 0])) | (~np.isfinite(all_z[..., 1])) | (~np.isfinite(r_now))
    undecodable = nonfinite | (r_now < MIN_DECODABLE_R)
    abs_err_safe = np.where(undecodable, 180.0, abs_err)
    r_ratio = np.where(nonfinite, 0.0, r_now / r_star)

    # 按第 6 节：每跳终点角误差 < 15° 算成功，五跳全部成功才算整条通过；另记半径
    step_ok = abs_err_safe < DRIFT_PASS_DEG
    seq_ok = np.all(step_ok, axis=-1)  # [M, n_seq]

    return {
        "dyn_seq_pass_count": np.sum(seq_ok, axis=-1).astype(np.int64),
        "dyn_seq_pass_rate": np.mean(seq_ok, axis=-1),
        "dyn_step_pass_count": np.sum(step_ok, axis=(1, 2)).astype(np.int64),
        "dyn_step_acc": np.mean(step_ok, axis=(1, 2)),
        "dyn_max_err_deg": np.max(abs_err_safe, axis=(1, 2)),
        "dyn_min_r_ratio": np.min(r_ratio, axis=(1, 2)),
        "dyn_any_nonfinite": np.any(nonfinite, axis=(1, 2)),
        "dyn_any_r_below_half": np.any(r_ratio <= MIN_R_RATIO_PASS, axis=(1, 2)),
    }


def evaluate_harmonics_mlx(
    W_hw: mx.array,
    arm: str,
    theta: mx.array | None,
    ring: Dict[str, object],
    R_batch: mx.array | None = None,
) -> Dict[str, np.ndarray]:
    """64 角均匀初始化、100 步后有符号漂移谐波诊断（MLX float32 批量）。"""
    r_star = float(ring["r_star"])
    X0_k, _, _ = make_initial_states(HARMONIC_ANGLES_DEG, ring["M_np"], r_star)
    z_np = _run_hold_mlx(W_hw, arm, theta, X0_k, ring, R_batch=R_batch, steps=T_HOLD)
    return score_harmonics_from_z(z_np, r_star)


def score_harmonics_from_z(z_np: np.ndarray, r_star: float) -> Dict[str, np.ndarray]:
    """按第 6 节冻结公式对 z_np [M, 64, 2] 逐行计算 64 角谐波指标。"""
    M_all = z_np.shape[0]
    theta_j = 2.0 * np.pi * np.arange(K_HARMONIC, dtype=np.float64) / K_HARMONIC  # [64]

    r_end = np.linalg.norm(z_np, axis=-1)  # [M, 64]
    nonfinite = (~np.isfinite(z_np[..., 0])) | (~np.isfinite(z_np[..., 1])) | (~np.isfinite(r_end))
    undecodable = nonfinite | (r_end < MIN_DECODABLE_R)

    psi = np.arctan2(z_np[..., 1], z_np[..., 0])
    D = signed_angle_diff_rad(psi, theta_j[None, :])  # [M, 64], rad
    D_safe = np.where(undecodable, 0.0, D)

    max_abs_deg = np.max(np.abs(np.rad2deg(D_safe)), axis=-1)
    near_wrap = max_abs_deg >= WRAP_BOUNDARY_DEG
    any_bad = np.any(undecodable, axis=-1)

    # 均值与方差
    mean_D = np.mean(D_safe, axis=-1)  # rad
    var_D = np.mean((D_safe - mean_D[:, None]) ** 2, axis=-1)  # rad^2
    e2_defined = (~any_bad) & (var_D >= E2_VAR_EPS_RAD2)

    # 傅里叶系数 c_k = mean_j[D_j exp(-i k theta_j)]
    rad2deg = 180.0 / np.pi
    amps: Dict[int, np.ndarray] = {}
    c2_abs2 = None
    for k in (1, 2, 3, 4, 5, 6):
        basis = np.exp(-1j * k * theta_j)[None, :]  # [1, 64]
        c_k = np.mean(D_safe * basis, axis=-1)  # [M]
        amps[k] = 2.0 * np.abs(c_k) * rad2deg
        if k == 2:
            c2_abs2 = np.abs(c_k) ** 2

    E2 = np.full(M_all, np.nan, dtype=np.float64)
    E2[e2_defined] = (2.0 * c2_abs2[e2_defined]) / var_D[e2_defined]

    # 半周对称性残差 D(theta + pi) - D(theta)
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
        "A5_deg": np.where(any_bad, np.nan, amps[5]),
        "A6_deg": np.where(any_bad, np.nan, amps[6]),
        "mean_drift_signed_deg": np.where(any_bad, np.nan, mean_D * rad2deg),
        "drift_std_deg": np.where(any_bad, np.nan, np.sqrt(np.maximum(var_D, 0.0)) * rad2deg),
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
# 独立 CPU float64 验证引擎（用于算子等价性单测 + 固定参数验收交叉复核）
# =============================================================================
def build_effective_weights_fp64(
    W_hw_single: np.ndarray,
    arm: str,
    theta_single: np.ndarray | None,
    M_np: np.ndarray,
    R_single: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """显式构造 CPU float64 (W_eff, b_eff, DeltaW) 用于等价性验证、结构审计和 CPU 复核。"""
    W = np.asarray(W_hw_single, dtype=np.float64)
    b = np.zeros(N, dtype=np.float64)
    if arm == "B0":
        return W.copy(), b, np.zeros_like(W)
    th = np.asarray(theta_single, dtype=np.float64)
    if arm == "B1":
        C = th.reshape(2, 2)
        dW = (1.0 / N) * (M_np @ C @ M_np.T)
        return W + dW, b, dW
    if arm == "B1_sym2":
        p, q = th[0], th[1]
        C = np.array([[p, q], [q, -p]], dtype=np.float64)
        dW = (1.0 / N) * (M_np @ C @ M_np.T)
        return W + dW, b, dW
    if arm == "B1+":
        C = th[:4].reshape(2, 2)
        d = th[4:6]
        dW = (1.0 / N) * (M_np @ C @ M_np.T)
        b = M_np @ d
        return W + dW, b, dW
    if arm == "R_plane":
        assert R_single is not None
        R = np.asarray(R_single, dtype=np.float64)
        C = th.reshape(2, 2)
        dW = (1.0 / N) * (R @ C @ R.T)
        return W + dW, b, dW
    if arm == "M_rank1":
        a_v = th[:2]
        b_v = th[2:4]
        C = np.outer(a_v, b_v)
        dW = (1.0 / N) * (M_np @ C @ M_np.T)
        return W + dW, b, dW
    if arm == "B2":
        gamma = th[:N]
        beta = th[N:]
        dW = gamma[:, None] * W
        return W + dW, beta.copy(), dW
    if arm == "B3":
        u = th[:N]
        v = th[N:]
        dW = (1.0 / N) * np.outer(u, v)
        return W + dW, b, dW
    if arm == "Free_rank2":
        U = th[: 2 * N].reshape(N, 2)
        V = th[2 * N :].reshape(N, 2)
        dW = (1.0 / N) * (U @ V.T)
        return W + dW, b, dW
    raise ValueError(f"Unknown arm: {arm}")


def evaluate_single_cpu_fp64(
    W_hw_single: np.ndarray,
    arm: str,
    theta_single: np.ndarray | None,
    ring: Dict[str, object],
    orig3_seq: np.ndarray,
    new30_seq: np.ndarray,
    A_p: float = A_P_FIXED,
    R_single: np.ndarray | None = None,
) -> Dict[str, object]:
    """完全独立的 CPU numpy float64 前向验收（静态 + orig3 + new30 + 64 角谐波）。"""
    M_np = ring["M_np"]
    r_star = float(ring["r_star"])
    W_eff, b_eff, _ = build_effective_weights_fp64(W_hw_single, arm, theta_single, M_np, R_single)

    def _run_hold(angles_deg: np.ndarray) -> np.ndarray:
        rad = np.deg2rad(angles_deg)
        X = r_star * (np.cos(rad)[:, None] * M_np[None, :, 0] + np.sin(rad)[:, None] * M_np[None, :, 1])
        for _ in range(T_HOLD):
            X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_eff.T + b_eff[None, :])
        return (X @ M_np) / N  # [K, 2]

    def _run_dyn(seqs_deg: np.ndarray) -> Dict[str, np.ndarray]:
        n_seq, n_steps = seqs_deg.shape
        targets_deg = DYN_START_DEG + np.cumsum(seqs_deg, axis=1)
        srad = math.radians(DYN_START_DEG)
        x0 = r_star * (math.cos(srad) * M_np[:, 0] + math.sin(srad) * M_np[:, 1])
        X = np.tile(x0[None, :], (n_seq, 1))
        all_z = np.zeros((1, n_seq, n_steps, 2), dtype=np.float64)
        for s in range(n_steps):
            trad = np.deg2rad(targets_deg[:, s])
            I_ext = A_p * (
                np.cos(trad)[:, None] * M_np[None, :, 0] + np.sin(trad)[:, None] * M_np[None, :, 1]
            )
            for _ in range(T_PULSE):
                X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_eff.T + b_eff[None, :] + I_ext)
            for _ in range(T_SETTLE):
                X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_eff.T + b_eff[None, :])
            all_z[0, :, s, :] = (X @ M_np) / N
        return _score_dynamic_from_z(all_z, targets_deg, r_star)

    z_static = _run_hold(TEST_ANGLES_DEG)[None, :, :]
    st = _score_static_from_z(z_static, TEST_ANGLES_DEG, r_star)
    z_harm = _run_hold(HARMONIC_ANGLES_DEG)[None, :, :]
    hm = score_harmonics_from_z(z_harm, r_star)
    dy_orig = _run_dyn(orig3_seq)
    dy_new = _run_dyn(new30_seq)

    return {
        "static_max_drift_deg": float(st["static_max_drift_deg"][0]),
        "static_mean_drift_deg": float(st["static_mean_drift_deg"][0]),
        "static_min_r_ratio": float(st["static_min_r_ratio"][0]),
        "static_pass": bool(st["static_pass"][0]),
        "dyn_orig3_seq_pass_rate": float(dy_orig["dyn_seq_pass_rate"][0]),
        "dyn_orig3_step_acc": float(dy_orig["dyn_step_acc"][0]),
        "dyn_new30_seq_pass_count": int(dy_new["dyn_seq_pass_count"][0]),
        "dyn_new30_seq_pass_rate": float(dy_new["dyn_seq_pass_rate"][0]),
        "dyn_new30_step_acc": float(dy_new["dyn_step_acc"][0]),
        "A2_deg": float(hm["A2_deg"][0]),
        "E2": float(hm["E2"][0]) if np.isfinite(hm["E2"][0]) else None,
        "half_period_asym_max_deg": float(hm["half_period_asym_max_deg"][0]),
    }


def audit_correction_structure(
    W_hw_batch: np.ndarray,
    arm: str,
    theta_batch: np.ndarray | None,
    M_np: np.ndarray,
    R_batch_np: np.ndarray | None = None,
) -> Dict[str, object]:
    """统计校正矩阵范数、奇异值、数值秩（规则固定：sigma > 1e-5 * max(sigma_1, 1e-12)）与 2D 平面投影分解。"""
    n_items = W_hw_batch.shape[0]
    frob_norms = []
    spec_norms = []
    bias_norms = []
    num_ranks = []
    sv_top4 = []
    sym2_norms = []
    iso_norms = []
    skew_norms = []

    for i in range(n_items):
        R_i = None if R_batch_np is None else R_batch_np[i]
        th_i = None if theta_batch is None else theta_batch[i]
        _, b_eff, dW = build_effective_weights_fp64(W_hw_batch[i], arm, th_i, M_np, R_i)
        s = np.linalg.svd(dW, compute_uv=False)
        s1 = float(s[0]) if len(s) > 0 else 0.0
        frob_norms.append(float(np.linalg.norm(dW, ord="fro")))
        spec_norms.append(s1)
        bias_norms.append(float(np.linalg.norm(b_eff)))
        thresh = NUM_RANK_REL_TOL * max(s1, 1e-12)
        num_ranks.append(int(np.sum(s > thresh)))
        sv_top4.append([float(x) for x in s[:4]])

        # 在 2D 理想环子空间上的有效算子 C_eff = M^T dW M / N 分解为：各向同性 + 无迹对称(sym2) + 反对称(旋转)
        C_eff = (M_np.T @ dW @ M_np) / N
        tr_half = 0.5 * (C_eff[0, 0] + C_eff[1, 1])
        p_sym = 0.5 * (C_eff[0, 0] - C_eff[1, 1])
        q_sym = 0.5 * (C_eff[0, 1] + C_eff[1, 0])
        w_skew = 0.5 * (C_eff[0, 1] - C_eff[1, 0])
        iso_norms.append(float(abs(tr_half) * math.sqrt(2.0)))
        sym2_norms.append(float(math.sqrt(2.0 * (p_sym ** 2 + q_sym ** 2))))
        skew_norms.append(float(abs(w_skew) * math.sqrt(2.0)))

    sv_arr = np.array(sv_top4, dtype=np.float64)
    return {
        "nominal_params": ARM_PARAM_COUNTS[arm],
        "numerical_rank_rule": f"count(sigma_i > {NUM_RANK_REL_TOL} * max(sigma_1, 1e-12))",
        "frob_norm_median": float(np.median(frob_norms)),
        "frob_norm_iqr": float(np.percentile(frob_norms, 75) - np.percentile(frob_norms, 25)),
        "spectral_norm_median": float(np.median(spec_norms)),
        "bias_l2_norm_median": float(np.median(bias_norms)),
        "numerical_rank_median": float(np.median(num_ranks)),
        "numerical_rank_min": int(np.min(num_ranks)),
        "numerical_rank_max": int(np.max(num_ranks)),
        "top4_singular_values_median": [float(x) for x in np.median(sv_arr, axis=0)],
        "ring_subspace_C_eff_fro_median": {
            "sym2_traceless_sym": float(np.median(sym2_norms)),
            "isotropic_trace": float(np.median(iso_norms)),
            "skew_rotation": float(np.median(skew_norms)),
        },
    }


def measure_initial_perturbation_response(
    W_hw_batch: np.ndarray,
    arm: str,
    theta0_batch: np.ndarray,
    ring: Dict[str, object],
    c_val: float,
    seed: int = 88999901,
    R_batch_np: np.ndarray | None = None,
) -> Dict[str, float]:
    """测量初始参数处施加一次 ±c_val Rademacher 扰动在 X0(train) 上引起的单步递归输出变化 RMS。"""
    rng = np.random.Generator(np.random.PCG64(seed))
    M_np = ring["M_np"]
    r_star = float(ring["r_star"])
    rad = np.deg2rad(TRAIN_ANGLES_DEG)
    X0 = r_star * (np.cos(rad)[:, None] * M_np[None, :, 0] + np.sin(rad)[:, None] * M_np[None, :, 1])
    h0 = np.tanh(X0)  # [K, N]

    n_items, D = theta0_batch.shape
    delta = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_items, D))
    full_rms = []
    ring_rms = []
    for i in range(n_items):
        R_i = None if R_batch_np is None else R_batch_np[i]
        W0, b0, _ = build_effective_weights_fp64(W_hw_batch[i], arm, theta0_batch[i], M_np, R_i)
        Wp, bp, _ = build_effective_weights_fp64(
            W_hw_batch[i], arm, theta0_batch[i] + c_val * delta[i], M_np, R_i
        )
        rec0 = h0 @ W0.T + b0[None, :]
        recp = h0 @ Wp.T + bp[None, :]
        diff = recp - rec0  # [K, N]
        full_rms.append(float(np.sqrt(np.mean(diff * diff))))
        z_diff = (diff @ M_np) / N  # [K, 2]
        ring_rms.append(float(np.sqrt(np.mean(z_diff * z_diff))))
    return {
        "c_probe": float(c_val),
        "single_step_rec_rms_median": float(np.median(full_rms)),
        "single_step_ring_proj_rms_median": float(np.median(ring_rms)),
    }
