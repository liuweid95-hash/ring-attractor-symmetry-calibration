"""Paper 8 v1.4 对偶 SPSA 引擎（支持任意尺度 N、多预算快照、Free_rank2 scale-aware RMS 步长裁剪与逻辑随机流隔离）。"""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np

from core_v14 import (
    FREE_RANK2_CLIP_RMS,
    MAX_STEP_CLIP_ELEM,
    ROLE_IDS,
    SPSA_A_OFFSET,
    SPSA_ALPHA,
    SPSA_GAMMA,
    SPSA_Q,
    TRAIN_ANGLES_DEG,
    get_arm_dim,
    get_compiled_spsa_loss,
    make_initial_states,
    make_rng,
)


def generate_rademacher_for_runs(
    stage: int,
    track_or_N: int,
    arm_id: int,
    chip_ids: List[int],
    reps: List[int],
    dim: int,
    total_steps: int = 200,
) -> np.ndarray:
    """按逐 (chip_id, rep) 独立 SeedSequence 生成 Rademacher 扰动流 [total_steps, n_runs, 2, dim]。"""
    n_runs = len(chip_ids)
    out = np.empty((total_steps, n_runs, SPSA_Q, dim), dtype=np.float32)
    alphabet = np.array([-1.0, 1.0], dtype=np.float32)
    for idx, (cid, rep) in enumerate(zip(chip_ids, reps)):
        rng = make_rng(stage, track_or_N, ROLE_IDS["spsa"], chip_id=cid, arm_id=arm_id, rep=rep)
        out[:, idx, :, :] = rng.choice(alphabet, size=(total_steps, SPSA_Q, dim))
    return out


def eval_unperturbed_train_loss_mlx(
    W_hw_np: np.ndarray,
    arm: str,
    theta_np: np.ndarray,
    ring: Dict[str, object],
    batch_size: int = 50,
) -> np.ndarray:
    """精确重评 8 训练角无扰动损失 L_static [M_all]。"""
    M_all, N_val, _ = W_hw_np.shape
    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    X0_train, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    loss_fn = get_compiled_spsa_loss(arm, N_val)

    out = np.empty(M_all, dtype=np.float64)
    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        th_eval = mx.array(theta_np[s0:s1].astype(np.float32))[:, None, :]
        l_val = loss_fn(W_T, th_eval, X0_train, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr)[:, 0]
        mx.eval(l_val)
        out[s0:s1] = np.array(l_val, dtype=np.float64)
    return out


def run_spsa_chunked_v14(
    W_hw_np: np.ndarray,
    arm: str,
    theta_init_np: np.ndarray,
    ring: Dict[str, object],
    a0: float | np.ndarray,
    c0: float | np.ndarray,
    rademacher_all: np.ndarray,
    total_steps: int = 200,
    snapshot_steps: Iterable[int] = (50, 200),
    batch_size: int = 150,
) -> Tuple[Dict[int, np.ndarray], Dict[int, Dict[str, np.ndarray]]]:
    """按 batch_size 切分执行对偶 SPSA（支持任意尺度 N 与 Free_rank2 scale-aware RMS 方向保持裁剪）。"""
    M_all, N_val, _ = W_hw_np.shape
    D = get_arm_dim(arm, N_val)
    assert theta_init_np.shape == (M_all, D)
    assert rademacher_all.shape == (total_steps, M_all, SPSA_Q, D)

    a0_full = np.full(M_all, float(a0), dtype=np.float32) if np.ndim(a0) == 0 else np.asarray(a0, dtype=np.float32)
    c0_full = np.full(M_all, float(c0), dtype=np.float32) if np.ndim(c0) == 0 else np.asarray(c0, dtype=np.float32)

    snap_list = sorted(set(snapshot_steps))
    snap_set = set(snap_list)
    snapshots: Dict[int, np.ndarray] = {s: np.empty((M_all, D), dtype=np.float32) for s in snap_list}
    diags: Dict[int, Dict[str, np.ndarray]] = {
        s: {
            "max_raw_step": np.zeros(M_all, dtype=np.float64),
            "clip_steps": np.zeros(M_all, dtype=np.int64),
            "nonfinite_events": np.zeros(M_all, dtype=np.int64),
        }
        for s in snap_list
    }

    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    X0_train, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    loss_fn = get_compiled_spsa_loss(arm, N_val)
    use_scale_aware = arm == "Free_rank2"

    for s0 in range(0, M_all, batch_size):
        s1 = min(s0 + batch_size, M_all)
        bs = s1 - s0
        W_T = mx.swapaxes(mx.array(W_hw_np[s0:s1].astype(np.float32)), -1, -2)
        theta = mx.array(theta_init_np[s0:s1].astype(np.float32))
        a0_mx = mx.array(a0_full[s0:s1])
        c0_mx = mx.array(c0_full[s0:s1])

        max_raw = np.zeros(bs, dtype=np.float64)
        c_steps = np.zeros(bs, dtype=np.int64)
        nf_cnt = np.zeros(bs, dtype=np.int64)

        for step_idx in range(total_steps):
            t = step_idx + 1
            a_t = a0_mx * float(1.0 / ((t + SPSA_A_OFFSET) ** SPSA_ALPHA))
            c_t = c0_mx * float(1.0 / (t ** SPSA_GAMMA))
            c_col = c_t[:, None]

            delta = mx.array(rademacher_all[step_idx, s0:s1])
            d0, d1 = delta[:, 0, :], delta[:, 1, :]
            theta_eval = mx.stack(
                [theta + c_col * d0, theta - c_col * d0, theta + c_col * d1, theta - c_col * d1],
                axis=1,
            )
            losses = loss_fn(W_T, theta_eval, X0_train, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr)

            finite_mask = mx.all(mx.isfinite(losses), axis=-1)
            safe_losses = mx.where(mx.isfinite(losses), losses, mx.array(0.0, dtype=mx.float32))
            diff0 = (safe_losses[:, 0] - safe_losses[:, 1]) / (2.0 * c_t)
            diff1 = (safe_losses[:, 2] - safe_losses[:, 3]) / (2.0 * c_t)
            g_hat = 0.5 * (diff0[:, None] * d0 + diff1[:, None] * d1)
            g_hat = mx.where(finite_mask[:, None], g_hat, mx.array(0.0, dtype=mx.float32))

            raw_step = a_t[:, None] * g_hat
            abs_raw = mx.abs(raw_step)
            s_max = mx.max(abs_raw, axis=-1)

            if use_scale_aware:
                # 方向保持 scale-aware RMS 裁剪（等价于 L2 上限 clip_rms * sqrt(4N)）
                step_rms = mx.sqrt(mx.mean(raw_step * raw_step, axis=-1) + 1e-24)
                scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(FREE_RANK2_CLIP_RMS, dtype=mx.float32) / step_rms)
                was_clipped = (step_rms > FREE_RANK2_CLIP_RMS) | (s_max > MAX_STEP_CLIP_ELEM)
                upd = mx.clip(raw_step * scale[:, None], -MAX_STEP_CLIP_ELEM, MAX_STEP_CLIP_ELEM)
            else:
                was_clipped = s_max > MAX_STEP_CLIP_ELEM
                upd = mx.clip(raw_step, -MAX_STEP_CLIP_ELEM, MAX_STEP_CLIP_ELEM)

            theta = theta - upd
            mx.eval(theta, finite_mask, s_max, was_clipped)

            fin_np = np.array(finite_mask, dtype=bool)
            max_raw = np.maximum(max_raw, np.where(fin_np, np.array(s_max, dtype=np.float64), 0.0))
            c_steps += np.array(was_clipped, dtype=bool).astype(np.int64)
            nf_cnt += (~fin_np).astype(np.int64)

            if t in snap_set:
                snapshots[t][s0:s1] = np.array(theta, dtype=np.float32)
                diags[t]["max_raw_step"][s0:s1] = max_raw
                diags[t]["clip_steps"][s0:s1] = c_steps
                diags[t]["nonfinite_events"][s0:s1] = nf_cnt

    return snapshots, diags
