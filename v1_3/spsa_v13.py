"""Paper 8 v1.3 对偶 SPSA 引擎（严格按逐 (chip_id, rep) SeedSequence 独立随机流，分批不改结果）。"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np

from core_v13 import (
    BUDGET_STEPS,
    MAX_STEP_CLIP,
    ROLE_IDS,
    SPSA_A_OFFSET,
    SPSA_ALPHA,
    SPSA_GAMMA,
    SPSA_PARAM_DIMS,
    SPSA_Q,
    TRAIN_ANGLES_DEG,
    make_initial_states,
    make_rng,
    rollout_cd_spsa_loss,
)


def _theta_eval_to_Cd_mx(arm: str, theta_eval: mx.array) -> Tuple[mx.array, mx.array]:
    """将 theta_eval [M, P, D] 映射为通用 (C_batch [M, P, 2, 2], d_batch [M, P, 2])。"""
    M_all, P, _ = theta_eval.shape
    zeros_d = mx.zeros((M_all, P, 2), dtype=mx.float32)
    if arm == "B1_sym2":
        p = theta_eval[..., 0]
        q = theta_eval[..., 1]
        C = mx.stack([mx.stack([p, q], axis=-1), mx.stack([q, -p], axis=-1)], axis=-2)
        return C, zeros_d
    if arm == "B1":
        return mx.reshape(theta_eval, (M_all, P, 2, 2)), zeros_d
    if arm == "B1_sym2+bias":
        p = theta_eval[..., 0]
        q = theta_eval[..., 1]
        C = mx.stack([mx.stack([p, q], axis=-1), mx.stack([q, -p], axis=-1)], axis=-2)
        return C, theta_eval[..., 2:4]
    if arm == "B1+":
        return mx.reshape(theta_eval[..., :4], (M_all, P, 2, 2)), theta_eval[..., 4:6]
    raise ValueError(f"Unsupported SPSA arm: {arm}")


def generate_rademacher_for_runs(
    stage: int,
    regime_id: int,
    arm_id: int,
    chip_ids: List[int],
    reps: List[int],
    dim: int,
    total_steps: int = 200,
) -> np.ndarray:
    """为每个 (chip_id, rep) 独立从 SeedSequence([9132026, stage, regime, 3, chip_id, arm_id, rep]) 生成扰动流。

    返回形状 [total_steps, len(chip_ids), SPSA_Q, dim] (float32)。
    因为每条运行使用完全独立的 RNG，按任意批次大小切分都能保证逐位一致。
    """
    n_runs = len(chip_ids)
    out = np.empty((total_steps, n_runs, SPSA_Q, dim), dtype=np.float32)
    alphabet = np.array([-1.0, 1.0], dtype=np.float32)
    for idx, (cid, rep) in enumerate(zip(chip_ids, reps)):
        rng = make_rng(stage, regime_id, ROLE_IDS["spsa"], chip_id=cid, arm_id=arm_id, rep=rep)
        out[:, idx, :, :] = rng.choice(alphabet, size=(total_steps, SPSA_Q, dim))
    return out


def eval_unperturbed_train_loss_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    theta_np: np.ndarray,
    ring: Dict[str, object],
    lam: float = 0.0,
    batch_size: int = 250,
) -> np.ndarray:
    """精确评估无扰动 8 角训练损失 L_static [M_all]（用于阶段 2 开发集 50/200 步快照重评）。"""
    M_all = W_hw_np.shape[0]
    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    lam_arr = mx.array(float(lam), dtype=mx.float32)
    X0_train, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)

    out = np.empty(M_all, dtype=np.float64)
    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        th_eval = mx.array(theta_np[s0:s1].astype(np.float32))[:, None, :]  # [bs, 1, D]
        C_b, d_b = _theta_eval_to_Cd_mx(arm, th_eval)
        loss = rollout_cd_spsa_loss(
            W_T, C_b, d_b, lam_arr, X0_train, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr
        )[:, 0]
        mx.eval(loss)
        out[s0:s1] = np.array(loss, dtype=np.float64)
    return out


def run_spsa_chunked(
    W_hw_np: np.ndarray,
    arm: str,
    ring: Dict[str, object],
    a0: float | np.ndarray,
    c0: float | np.ndarray,
    rademacher_all: np.ndarray,
    lam: float = 0.0,
    total_steps: int = 200,
    snapshot_steps: Iterable[int] = BUDGET_STEPS,
    max_step_clip: float = MAX_STEP_CLIP,
    batch_size: int = 250,
) -> Tuple[Dict[int, np.ndarray], Dict[int, Dict[str, np.ndarray]]]:
    """按 batch_size 切分执行对偶 SPSA（零初始化、逐分量截断 max_step_clip），保持逻辑随机流严格不变。"""
    M_all = W_hw_np.shape[0]
    D = SPSA_PARAM_DIMS[arm]
    assert rademacher_all.shape == (total_steps, M_all, SPSA_Q, D)

    a0_full = np.full(M_all, float(a0), dtype=np.float32) if np.ndim(a0) == 0 else np.asarray(a0, dtype=np.float32)
    c0_full = np.full(M_all, float(c0), dtype=np.float32) if np.ndim(c0) == 0 else np.asarray(c0, dtype=np.float32)

    snap_list = sorted(set(snapshot_steps))
    snapshots: Dict[int, np.ndarray] = {s: np.empty((M_all, D), dtype=np.float32) for s in snap_list}
    diags: Dict[int, Dict[str, np.ndarray]] = {
        s: {
            "max_raw_step": np.zeros(M_all, dtype=np.float64),
            "clip_steps": np.zeros(M_all, dtype=np.int64),
            "clip_elems": np.zeros(M_all, dtype=np.int64),
            "nonfinite_events": np.zeros(M_all, dtype=np.int64),
        }
        for s in snap_list
    }

    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    lam_arr = mx.array(float(lam), dtype=mx.float32)
    X0_train, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    snap_set = set(snap_list)

    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        bs = s1 - s0
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        theta = mx.zeros((bs, D), dtype=mx.float32)
        a0_mx = mx.array(a0_full[s0:s1])
        c0_mx = mx.array(c0_full[s0:s1])

        max_raw = np.zeros(bs, dtype=np.float64)
        c_steps = np.zeros(bs, dtype=np.int64)
        c_elems = np.zeros(bs, dtype=np.int64)
        nf_cnt = np.zeros(bs, dtype=np.int64)

        for step_idx in range(total_steps):
            t = step_idx + 1
            a_t = a0_mx * float(1.0 / ((t + SPSA_A_OFFSET) ** SPSA_ALPHA))
            c_t = c0_mx * float(1.0 / (t ** SPSA_GAMMA))
            c_col = c_t[:, None]

            delta = mx.array(rademacher_all[step_idx, s0:s1])  # [bs, 2, D]
            d0, d1 = delta[:, 0, :], delta[:, 1, :]
            theta_eval = mx.stack(
                [theta + c_col * d0, theta - c_col * d0, theta + c_col * d1, theta - c_col * d1],
                axis=1,
            )  # [bs, 4, D]
            C_b, d_b = _theta_eval_to_Cd_mx(arm, theta_eval)
            losses = rollout_cd_spsa_loss(
                W_T, C_b, d_b, lam_arr, X0_train, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr
            )

            finite_mask = mx.all(mx.isfinite(losses), axis=-1)
            safe_losses = mx.where(mx.isfinite(losses), losses, mx.array(0.0, dtype=mx.float32))
            diff0 = (safe_losses[:, 0] - safe_losses[:, 1]) / (2.0 * c_t)
            diff1 = (safe_losses[:, 2] - safe_losses[:, 3]) / (2.0 * c_t)
            g_hat = 0.5 * (diff0[:, None] * d0 + diff1[:, None] * d1)
            g_hat = mx.where(finite_mask[:, None], g_hat, mx.array(0.0, dtype=mx.float32))

            raw_step = a_t[:, None] * g_hat
            abs_raw = mx.abs(raw_step)
            s_max = mx.max(abs_raw, axis=-1)
            e_clip = mx.sum(abs_raw > max_step_clip, axis=-1)
            theta = theta - mx.clip(raw_step, -max_step_clip, max_step_clip)

            mx.eval(theta, finite_mask, s_max, e_clip)
            fin_np = np.array(finite_mask, dtype=bool)
            s_max_np = np.array(s_max, dtype=np.float64)
            e_clip_np = np.array(e_clip, dtype=np.int64)

            max_raw = np.maximum(max_raw, np.where(fin_np, s_max_np, 0.0))
            c_steps += (e_clip_np > 0).astype(np.int64)
            c_elems += e_clip_np
            nf_cnt += (~fin_np).astype(np.int64)

            if t in snap_set:
                snapshots[t][s0:s1] = np.array(theta, dtype=np.float32)
                diags[t]["max_raw_step"][s0:s1] = max_raw
                diags[t]["clip_steps"][s0:s1] = c_steps
                diags[t]["clip_elems"][s0:s1] = c_elems
                diags[t]["nonfinite_events"][s0:s1] = nf_cnt

    return snapshots, diags
