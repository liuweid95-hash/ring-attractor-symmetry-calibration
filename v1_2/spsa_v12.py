"""Paper 8 MVE v1.2 对偶 SPSA 引擎（支持批量多芯片×多种子并行与完整更新诊断）。"""

from __future__ import annotations

import os
from typing import Dict, Iterable, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np

from core_v12 import (
    BUDGET_STEPS,
    MAIN_MAX_STEP_CLIP,
    SPSA_A_OFFSET,
    SPSA_ALPHA,
    SPSA_GAMMA,
    SPSA_Q,
    TRAIN_ANGLES_DEG,
    eval_arm_batch_loss,
    make_initial_states,
)


def run_spsa_batch(
    W_hw: mx.array,
    arm: str,
    theta_init: mx.array,
    ring: Dict[str, object],
    a0: float | np.ndarray,
    c0: float | np.ndarray,
    total_steps: int = 200,
    snapshot_steps: Iterable[int] = BUDGET_STEPS,
    rademacher_all: np.ndarray | None = None,
    spsa_seed: int = 88700001,
    max_step_clip: float = MAIN_MAX_STEP_CLIP,
    R_batch: mx.array | None = None,
    record_trajectory_for_idx: int | None = None,
) -> Tuple[Dict[int, np.ndarray], Dict[str, object]]:
    """对 M_all 个独立运行（如 30 芯片 × 5 种子 = 150）并行执行对偶 SPSA。

    每步 q = 2 组 Rademacher 正负扰动 = 4 次评估 × 8 训练角 = 32 条轨迹/步。
    调度：a_t = a0 / (t + 20)^0.602, c_t = c0 / t^0.101（t 从 1 开始）。
    严格按逐样本记录：最大原始步幅、截断次数（按步计与按分量计）及非有限事件数。
    """
    M_all = W_hw.shape[0]
    D = theta_init.shape[1]
    W_T = mx.swapaxes(W_hw, -1, -2)
    M_mx = ring["M_mx"]
    M_T_mx = ring["M_T_mx"]
    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)

    X0_train, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    theta = mx.array(np.array(theta_init, dtype=np.float32))

    if np.ndim(a0) == 0:
        a0_mx = mx.full((M_all,), float(a0), dtype=mx.float32)
    else:
        a0_mx = mx.array(np.asarray(a0, dtype=np.float32))
    if np.ndim(c0) == 0:
        c0_mx = mx.full((M_all,), float(c0), dtype=mx.float32)
    else:
        c0_mx = mx.array(np.asarray(c0, dtype=np.float32))

    if rademacher_all is None:
        rng = np.random.Generator(np.random.PCG64(spsa_seed))
        rademacher_all = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float32),
            size=(total_steps, M_all, SPSA_Q, D),
        )

    snapshot_set = set(snapshot_steps)
    snapshots: Dict[int, np.ndarray] = {}

    # 逐样本累计诊断（按预算节点分别快照，确保 1600 和 6400 各自精确）
    max_raw_step_per_run = np.zeros(M_all, dtype=np.float64)
    clip_steps_per_run = np.zeros(M_all, dtype=np.int64)
    clip_elems_per_run = np.zeros(M_all, dtype=np.int64)
    nonfinite_per_run = np.zeros(M_all, dtype=np.int64)

    diag_at_snapshot: Dict[int, Dict[str, np.ndarray]] = {}
    mean_loss_curve = []
    traj_trace = []

    for step_idx in range(total_steps):
        t = step_idx + 1  # t 从 1 开始
        a_scale = float(1.0 / ((t + SPSA_A_OFFSET) ** SPSA_ALPHA))
        c_scale = float(1.0 / (t ** SPSA_GAMMA))
        a_t = a0_mx * a_scale  # [M_all]
        c_t = c0_mx * c_scale  # [M_all]
        c_col = c_t[:, None]

        delta = mx.array(rademacher_all[step_idx])  # [M_all, 2, D]
        d0 = delta[:, 0, :]
        d1 = delta[:, 1, :]
        theta_eval = mx.stack(
            [
                theta + c_col * d0,
                theta - c_col * d0,
                theta + c_col * d1,
                theta - c_col * d1,
            ],
            axis=1,
        )  # [M_all, 4, D]

        losses = eval_arm_batch_loss(
            arm,
            W_T,
            theta_eval,
            X0_train,
            M_mx,
            M_T_mx,
            cos_t,
            sin_t,
            r_star_arr,
            R_batch=R_batch,
        )  # [M_all, 4]

        finite_mask = mx.all(mx.isfinite(losses), axis=-1)  # [M_all]
        safe_losses = mx.where(mx.isfinite(losses), losses, mx.array(0.0, dtype=mx.float32))

        diff0 = (safe_losses[:, 0] - safe_losses[:, 1]) / (2.0 * c_t)
        diff1 = (safe_losses[:, 2] - safe_losses[:, 3]) / (2.0 * c_t)
        g_hat = 0.5 * (diff0[:, None] * d0 + diff1[:, None] * d1)
        g_hat = mx.where(finite_mask[:, None], g_hat, mx.array(0.0, dtype=mx.float32))

        raw_step = a_t[:, None] * g_hat  # [M_all, D]
        abs_raw_step = mx.abs(raw_step)
        step_max_per_run = mx.max(abs_raw_step, axis=-1)  # [M_all]
        elem_clipped_per_run = mx.sum(abs_raw_step > max_step_clip, axis=-1)  # [M_all]

        clipped_step = mx.clip(raw_step, -max_step_clip, max_step_clip)
        theta = theta - clipped_step
        mean_l = mx.mean(safe_losses)

        mx.eval(theta, finite_mask, step_max_per_run, elem_clipped_per_run, mean_l)

        step_max_np = np.array(step_max_per_run, dtype=np.float64)
        elem_clip_np = np.array(elem_clipped_per_run, dtype=np.int64)
        finite_np = np.array(finite_mask, dtype=bool)

        max_raw_step_per_run = np.maximum(max_raw_step_per_run, np.where(finite_np, step_max_np, 0.0))
        clip_steps_per_run += (elem_clip_np > 0).astype(np.int64)
        clip_elems_per_run += elem_clip_np
        nonfinite_per_run += (~finite_np).astype(np.int64)
        mean_loss_curve.append(float(mean_l.item()))

        if record_trajectory_for_idx is not None:
            i_tr = record_trajectory_for_idx
            th_i = np.array(theta[i_tr], dtype=np.float64).tolist()
            losses_i = np.array(losses[i_tr], dtype=np.float64).tolist()
            traj_trace.append(
                {
                    "step": t,
                    "a_t": float(np.array(a_t[i_tr]).item()),
                    "c_t": float(np.array(c_t[i_tr]).item()),
                    "losses_4": losses_i,
                    "max_abs_raw_step": float(step_max_np[i_tr]),
                    "clipped_elems": int(elem_clip_np[i_tr]),
                    "theta": th_i,
                }
            )

        if t in snapshot_set:
            snapshots[t] = np.array(theta, dtype=np.float32).copy()
            diag_at_snapshot[t] = {
                "max_raw_step": max_raw_step_per_run.copy(),
                "clip_steps": clip_steps_per_run.copy(),
                "clip_elems": clip_elems_per_run.copy(),
                "nonfinite_events": nonfinite_per_run.copy(),
            }

    diag = {
        "loss_step_1": mean_loss_curve[0] if mean_loss_curve else None,
        "loss_step_50": mean_loss_curve[49] if len(mean_loss_curve) >= 50 else None,
        "loss_step_end": mean_loss_curve[-1] if mean_loss_curve else None,
        "at_snapshot": diag_at_snapshot,
        "trajectory_trace": traj_trace if record_trajectory_for_idx is not None else None,
    }
    return snapshots, diag
