"""Step 2 (v1.2)：严格按预注册方案与锁定开发超参执行全新 30 芯片 × 5 种子确认实验、
低维臂截断敏感性分析（max_step_clip=0.5）、64 角谐波诊断与校正结构审计。

输出：
- paper8_mve/v1_2/results/paired_chips_by_seed.csv
- paper8_mve/v1_2/results/paired_chips_mean.csv
- paper8_mve/v1_2/results/harmonic_analysis.csv
- paper8_mve/v1_2/clip_sensitivity_results.json
- paper8_mve/v1_2/run_metadata.json
- paper8_mve/v1_2/checkpoints/frozen_params_6400.npz（供 Step 3 独立 CPU float64 交叉复核）
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np

from core_v12 import (
    A_P_FIXED,
    ALL_ARMS,
    ARM_PARAM_COUNTS,
    BUDGET_STEPS,
    K_HARMONIC,
    K_TEST,
    LOW_DIM_ARMS,
    M_CONFIRM,
    MAIN_MAX_STEP_CLIP,
    N_NEW_SEQUENCES,
    N_OPT_SEEDS,
    ORIG3_SEQUENCES_DEG,
    REGIMES,
    SEEDS_V12,
    SENS_MAX_STEP_CLIP,
    SPSA_Q,
    TRAJ_PER_STEP,
    TRAINABLE_ARMS,
    audit_correction_structure,
    build_ideal_ring,
    evaluate_dynamic_mlx,
    evaluate_harmonics_mlx,
    evaluate_static_mlx,
    generate_chips_np_and_mx,
    generate_new30_sequences,
    generate_random_plane,
    init_arm_theta_np,
    sha256_file,
)
from spsa_v12 import run_spsa_batch

V1_2_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = V1_2_ROOT / "results"
CKPT_DIR = V1_2_ROOT / "checkpoints"


def _make_r_plane_batch(regime: str) -> Tuple[np.ndarray, mx.array]:
    """为 5 个重复各抽一组跨 30 芯片共用的随机正交平面，排列顺序为 [seed_idx * 30 + chip_id]。"""
    blocks = []
    for rep_idx in range(N_OPT_SEEDS):
        r_seed = SEEDS_V12["r_plane_confirm_reps"][regime][rep_idx]
        R_rep = generate_random_plane(r_seed)  # [N, 2]
        blocks.append(np.tile(R_rep[None, :, :], (M_CONFIRM, 1, 1)))
    R_np = np.concatenate(blocks, axis=0)  # [150, N, 2]
    return R_np, mx.array(R_np.astype(np.float32))


def _make_init_theta_150(arm: str, r_idx: int, a_idx: int) -> np.ndarray:
    """为 5 个优化种子独立生成初始化参数，排列顺序 [seed_idx * 30 + chip_id]。"""
    blocks = []
    for seed_idx in range(N_OPT_SEEDS):
        f_seed = SEEDS_V12["init_factor_confirm_base"] + r_idx * 10000 + a_idx * 100 + seed_idx
        blocks.append(init_arm_theta_np(arm, M_CONFIRM, f_seed))
    return np.concatenate(blocks, axis=0)


def _make_rademacher_150(arm: str, r_idx: int, a_idx: int) -> np.ndarray:
    """为 5 个优化种子 × 30 芯片生成确定性 Rademacher 扰动序列 [200, 150, 2, D]。"""
    D = ARM_PARAM_COUNTS[arm]
    blocks = []
    for seed_idx in range(N_OPT_SEEDS):
        s_seed = SEEDS_V12["spsa_confirm_base"] + r_idx * 10000 + a_idx * 100 + seed_idx
        rng = np.random.Generator(np.random.PCG64(s_seed))
        blocks.append(
            rng.choice(
                np.array([-1.0, 1.0], dtype=np.float32),
                size=(max(BUDGET_STEPS), M_CONFIRM, SPSA_Q, D),
            )
        )
    return np.concatenate(blocks, axis=1)


def main() -> None:
    t_total_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    spec_root = V1_2_ROOT / "preregistered_spec.json"
    spec_res = RESULTS_DIR / "preregistered_spec.json"
    dev_lock_path = V1_2_ROOT / "dev_locked_hyperparams.json"
    assert spec_root.exists() and spec_res.exists(), "Missing preregistered_spec.json"
    assert dev_lock_path.exists(), "Missing dev_locked_hyperparams.json"
    assert sha256_file(spec_root) == sha256_file(spec_res), "preregistered_spec.json hash mismatch!"

    spec = json.loads(spec_root.read_text(encoding="utf-8"))
    dev_lock = json.loads(dev_lock_path.read_text(encoding="utf-8"))
    assert dev_lock["preregistered_spec_sha256"] == sha256_file(spec_root), (
        "dev_locked_hyperparams.json was built against a different preregistered_spec.json!"
    )

    ring = build_ideal_ring()
    new30_seq = np.array(spec["dynamic_sequences"]["new30_deg"], dtype=np.float64)
    assert np.array_equal(new30_seq, generate_new30_sequences(SEEDS_V12["new30_sequences"]))

    by_seed_rows: List[dict] = []
    harmonic_rows: List[dict] = []
    clip_sens_records: Dict[str, Dict[str, dict]] = {}
    structure_audits: Dict[str, Dict[str, Dict[str, dict]]] = {}
    timing_log: Dict[str, Dict[str, dict]] = {}
    ckpt_arrays: Dict[str, np.ndarray] = {}

    # 精确分项轨迹计费计数器
    cost_counts = {
        "main_training_trajectories": 0,
        "main_eval_static_trajectories": 0,
        "main_eval_orig3_dyn_trajectories": 0,
        "main_eval_new30_dyn_trajectories": 0,
        "main_eval_harmonic64_trajectories": 0,
        "clip0p5_sens_training_trajectories": 0,
        "clip0p5_sens_eval_trajectories": 0,
    }

    for r_idx, (regime, cfg) in enumerate(REGIMES.items()):
        W_conf_np, W_conf_mx, h_conf = generate_chips_np_and_mx(
            ring["W_q4_np"],
            M_CONFIRM,
            cfg["sigma_rc"],
            cfg["sigma_off"],
            SEEDS_V12["confirm_chips"][regime],
        )
        assert h_conf == spec["chip_manifest"]["confirm"][regime]["weight_sha256"], (
            f"Confirm chip hash mismatch in {regime}!"
        )
        ckpt_arrays[f"W_hw_{regime}"] = W_conf_np

        # 展平 150 份：seed_idx 0..4，每个 seed 对应全部 30 块芯片
        W_150_np = np.tile(W_conf_np, (N_OPT_SEEDS, 1, 1))
        W_150_mx = mx.array(W_150_np)
        R_150_np, R_150_mx = _make_r_plane_batch(regime)
        ckpt_arrays[f"R_plane_150_{regime}"] = R_150_np.astype(np.float32)

        structure_audits[regime] = {"1600": {}, "6400": {}}
        timing_log[regime] = {}
        clip_sens_records[regime] = {}

        # ---------------------------------------------------------------------
        # 1. B0 基线（0 参数，实际只需评估 30 块芯片一次，结果复用至各预算与配对键）
        # ---------------------------------------------------------------------
        t0 = time.perf_counter()
        b0_st = evaluate_static_mlx(W_conf_mx, "B0", None, ring)
        b0_d3 = evaluate_dynamic_mlx(W_conf_mx, "B0", None, ring, ORIG3_SEQUENCES_DEG, A_p=A_P_FIXED)
        b0_d30 = evaluate_dynamic_mlx(W_conf_mx, "B0", None, ring, new30_seq, A_p=A_P_FIXED)
        b0_hm = evaluate_harmonics_mlx(W_conf_mx, "B0", None, ring)
        timing_log[regime]["B0"] = {"eval_sec": round(time.perf_counter() - t0, 4)}

        cost_counts["main_eval_static_trajectories"] += M_CONFIRM * K_TEST
        cost_counts["main_eval_orig3_dyn_trajectories"] += M_CONFIRM * 3
        cost_counts["main_eval_new30_dyn_trajectories"] += M_CONFIRM * N_NEW_SEQUENCES
        cost_counts["main_eval_harmonic64_trajectories"] += M_CONFIRM * K_HARMONIC

        b0_A2_by_chip = b0_hm["A2_deg"].copy()  # [30]
        b0_struct = audit_correction_structure(W_conf_np, "B0", None, ring["M_np"])
        structure_audits[regime]["1600"]["B0"] = b0_struct
        structure_audits[regime]["6400"]["B0"] = b0_struct

        print(
            f"\n=== [Confirm {regime.upper()}] B0 baseline: static_pass={np.sum(b0_st['static_pass'])}/30, "
            f"med_drift={np.median(b0_st['static_max_drift_deg']):.2f}°, "
            f"orig3={np.mean(b0_d3['dyn_seq_pass_rate'])*100:.1f}%, "
            f"new30={np.mean(b0_d30['dyn_seq_pass_rate'])*100:.1f}%, "
            f"B0_A2={np.nanmedian(b0_A2_by_chip):.2f}°, B0_E2={np.nanmedian(b0_hm['E2'])*100:.2f}% ==="
        )

        for step_num in BUDGET_STEPS:
            budget_traj = step_num * TRAJ_PER_STEP
            for seed_idx in range(N_OPT_SEEDS):
                for chip_id in range(M_CONFIRM):
                    by_seed_rows.append(
                        {
                            "regime": regime,
                            "budget_traj": budget_traj,
                            "chip_id": chip_id,
                            "arm": "B0",
                            "seed_idx": seed_idx,
                            "static_max_drift_deg": float(b0_st["static_max_drift_deg"][chip_id]),
                            "static_mean_drift_deg": float(b0_st["static_mean_drift_deg"][chip_id]),
                            "static_min_r_ratio": float(b0_st["static_min_r_ratio"][chip_id]),
                            "static_pass": bool(b0_st["static_pass"][chip_id]),
                            "dyn_orig3_seq_pass_count": int(b0_d3["dyn_seq_pass_count"][chip_id]),
                            "dyn_orig3_seq_pass_rate": float(b0_d3["dyn_seq_pass_rate"][chip_id]),
                            "dyn_orig3_step_pass_count": int(b0_d3["dyn_step_pass_count"][chip_id]),
                            "dyn_orig3_step_acc": float(b0_d3["dyn_step_acc"][chip_id]),
                            "dyn_orig3_min_r_ratio": float(b0_d3["dyn_min_r_ratio"][chip_id]),
                            "dyn_new30_seq_pass_count": int(b0_d30["dyn_seq_pass_count"][chip_id]),
                            "dyn_new30_seq_pass_rate": float(b0_d30["dyn_seq_pass_rate"][chip_id]),
                            "dyn_new30_step_pass_count": int(b0_d30["dyn_step_pass_count"][chip_id]),
                            "dyn_new30_step_acc": float(b0_d30["dyn_step_acc"][chip_id]),
                            "dyn_new30_min_r_ratio": float(b0_d30["dyn_min_r_ratio"][chip_id]),
                            "spsa_max_raw_step": 0.0,
                            "spsa_clip_steps": 0,
                            "spsa_clip_elems": 0,
                            "spsa_nonfinite_events": 0,
                            "any_eval_nonfinite": bool(
                                b0_st["static_any_nonfinite"][chip_id]
                                or b0_d3["dyn_any_nonfinite"][chip_id]
                                or b0_d30["dyn_any_nonfinite"][chip_id]
                            ),
                            "dyn_new30_any_r_below_half": bool(b0_d30["dyn_any_r_below_half"][chip_id]),
                        }
                    )
                    harmonic_rows.append(
                        {
                            "regime": regime,
                            "budget_traj": budget_traj,
                            "chip_id": chip_id,
                            "arm": "B0",
                            "seed_idx": seed_idx,
                            "A1_deg": float(b0_hm["A1_deg"][chip_id]),
                            "A2_deg": float(b0_hm["A2_deg"][chip_id]),
                            "A3_deg": float(b0_hm["A3_deg"][chip_id]),
                            "A4_deg": float(b0_hm["A4_deg"][chip_id]),
                            "A5_deg": float(b0_hm["A5_deg"][chip_id]),
                            "A6_deg": float(b0_hm["A6_deg"][chip_id]),
                            "mean_drift_signed_deg": float(b0_hm["mean_drift_signed_deg"][chip_id]),
                            "drift_std_deg": float(b0_hm["drift_std_deg"][chip_id]),
                            "E2": float(b0_hm["E2"][chip_id]) if b0_hm["e2_defined"][chip_id] else float("nan"),
                            "e2_defined": bool(b0_hm["e2_defined"][chip_id]),
                            "delta_A2_vs_B0_deg": 0.0,
                            "A2_ratio_vs_B0": 1.0,
                            "A2_reduced_vs_B0": False,
                            "half_period_asym_max_deg": float(b0_hm["half_period_asym_max_deg"][chip_id]),
                            "half_period_asym_rms_deg": float(b0_hm["half_period_asym_rms_deg"][chip_id]),
                            "min_r_ratio_64": float(b0_hm["min_r_ratio_64"][chip_id]),
                            "undecodable_or_nonfinite": bool(b0_hm["undecodable_or_nonfinite"][chip_id]),
                            "near_wrap_boundary": bool(b0_hm["near_wrap_boundary"][chip_id]),
                            "harmonic_valid": bool(b0_hm["harmonic_valid"][chip_id]),
                        }
                    )

        # ---------------------------------------------------------------------
        # 2. 全部 8 个可训练臂（30 芯片 × 5 优化种子并行 = 150 运行）
        # ---------------------------------------------------------------------
        for a_idx, arm in enumerate(TRAINABLE_ARMS):
            hp = dev_lock["selected"][regime][arm]
            a0 = float(hp["a0"])
            c0 = float(hp["c0"])
            th_init_150 = _make_init_theta_150(arm, r_idx, a_idx)
            rad_150 = _make_rademacher_150(arm, r_idx, a_idx)
            R_arg_mx = R_150_mx if arm == "R_plane" else None
            R_arg_np = R_150_np if arm == "R_plane" else None

            t_train0 = time.perf_counter()
            snaps, diag = run_spsa_batch(
                W_150_mx,
                arm,
                mx.array(th_init_150),
                ring,
                a0=a0,
                c0=c0,
                total_steps=max(BUDGET_STEPS),
                snapshot_steps=BUDGET_STEPS,
                rademacher_all=rad_150,
                max_step_clip=MAIN_MAX_STEP_CLIP,
                R_batch=R_arg_mx,
            )
            train_sec = time.perf_counter() - t_train0
            cost_counts["main_training_trajectories"] += M_CONFIRM * N_OPT_SEEDS * max(BUDGET_STEPS) * TRAJ_PER_STEP

            # 保存 6,400 步冻结参数供 Step 3 做 CPU float64 独立复核
            ckpt_arrays[f"theta_{regime}_{arm}_6400"] = snaps[200]

            t_eval0 = time.perf_counter()
            for step_num in BUDGET_STEPS:
                budget_traj = step_num * TRAJ_PER_STEP
                b_key = str(budget_traj)
                th_snap = snaps[step_num]  # [150, D]
                th_snap_mx = mx.array(th_snap)
                s_diag = diag["at_snapshot"][step_num]

                st = evaluate_static_mlx(W_150_mx, arm, th_snap_mx, ring, R_batch=R_arg_mx)
                d3 = evaluate_dynamic_mlx(
                    W_150_mx, arm, th_snap_mx, ring, ORIG3_SEQUENCES_DEG, A_p=A_P_FIXED, R_batch=R_arg_mx
                )
                d30 = evaluate_dynamic_mlx(
                    W_150_mx, arm, th_snap_mx, ring, new30_seq, A_p=A_P_FIXED, R_batch=R_arg_mx
                )
                hm = evaluate_harmonics_mlx(W_150_mx, arm, th_snap_mx, ring, R_batch=R_arg_mx)

                cost_counts["main_eval_static_trajectories"] += M_CONFIRM * N_OPT_SEEDS * K_TEST
                cost_counts["main_eval_orig3_dyn_trajectories"] += M_CONFIRM * N_OPT_SEEDS * 3
                cost_counts["main_eval_new30_dyn_trajectories"] += M_CONFIRM * N_OPT_SEEDS * N_NEW_SEQUENCES
                cost_counts["main_eval_harmonic64_trajectories"] += M_CONFIRM * N_OPT_SEEDS * K_HARMONIC

                structure_audits[regime][b_key][arm] = audit_correction_structure(
                    W_150_np, arm, th_snap, ring["M_np"], R_arg_np
                )

                for run_idx in range(M_CONFIRM * N_OPT_SEEDS):
                    seed_idx = run_idx // M_CONFIRM
                    chip_id = run_idx % M_CONFIRM
                    a2_val = float(hm["A2_deg"][run_idx])
                    b0_a2 = float(b0_A2_by_chip[chip_id])
                    by_seed_rows.append(
                        {
                            "regime": regime,
                            "budget_traj": budget_traj,
                            "chip_id": chip_id,
                            "arm": arm,
                            "seed_idx": seed_idx,
                            "static_max_drift_deg": float(st["static_max_drift_deg"][run_idx]),
                            "static_mean_drift_deg": float(st["static_mean_drift_deg"][run_idx]),
                            "static_min_r_ratio": float(st["static_min_r_ratio"][run_idx]),
                            "static_pass": bool(st["static_pass"][run_idx]),
                            "dyn_orig3_seq_pass_count": int(d3["dyn_seq_pass_count"][run_idx]),
                            "dyn_orig3_seq_pass_rate": float(d3["dyn_seq_pass_rate"][run_idx]),
                            "dyn_orig3_step_pass_count": int(d3["dyn_step_pass_count"][run_idx]),
                            "dyn_orig3_step_acc": float(d3["dyn_step_acc"][run_idx]),
                            "dyn_orig3_min_r_ratio": float(d3["dyn_min_r_ratio"][run_idx]),
                            "dyn_new30_seq_pass_count": int(d30["dyn_seq_pass_count"][run_idx]),
                            "dyn_new30_seq_pass_rate": float(d30["dyn_seq_pass_rate"][run_idx]),
                            "dyn_new30_step_pass_count": int(d30["dyn_step_pass_count"][run_idx]),
                            "dyn_new30_step_acc": float(d30["dyn_step_acc"][run_idx]),
                            "dyn_new30_min_r_ratio": float(d30["dyn_min_r_ratio"][run_idx]),
                            "spsa_max_raw_step": float(s_diag["max_raw_step"][run_idx]),
                            "spsa_clip_steps": int(s_diag["clip_steps"][run_idx]),
                            "spsa_clip_elems": int(s_diag["clip_elems"][run_idx]),
                            "spsa_nonfinite_events": int(s_diag["nonfinite_events"][run_idx]),
                            "any_eval_nonfinite": bool(
                                st["static_any_nonfinite"][run_idx]
                                or d3["dyn_any_nonfinite"][run_idx]
                                or d30["dyn_any_nonfinite"][run_idx]
                            ),
                            "dyn_new30_any_r_below_half": bool(d30["dyn_any_r_below_half"][run_idx]),
                        }
                    )
                    harmonic_rows.append(
                        {
                            "regime": regime,
                            "budget_traj": budget_traj,
                            "chip_id": chip_id,
                            "arm": arm,
                            "seed_idx": seed_idx,
                            "A1_deg": float(hm["A1_deg"][run_idx]),
                            "A2_deg": a2_val,
                            "A3_deg": float(hm["A3_deg"][run_idx]),
                            "A4_deg": float(hm["A4_deg"][run_idx]),
                            "A5_deg": float(hm["A5_deg"][run_idx]),
                            "A6_deg": float(hm["A6_deg"][run_idx]),
                            "mean_drift_signed_deg": float(hm["mean_drift_signed_deg"][run_idx]),
                            "drift_std_deg": float(hm["drift_std_deg"][run_idx]),
                            "E2": float(hm["E2"][run_idx]) if hm["e2_defined"][run_idx] else float("nan"),
                            "e2_defined": bool(hm["e2_defined"][run_idx]),
                            "delta_A2_vs_B0_deg": a2_val - b0_a2 if np.isfinite(a2_val) else float("nan"),
                            "A2_ratio_vs_B0": (a2_val / b0_a2) if (np.isfinite(a2_val) and b0_a2 > 0) else float("nan"),
                            "A2_reduced_vs_B0": bool(np.isfinite(a2_val) and a2_val < b0_a2),
                            "half_period_asym_max_deg": float(hm["half_period_asym_max_deg"][run_idx]),
                            "half_period_asym_rms_deg": float(hm["half_period_asym_rms_deg"][run_idx]),
                            "min_r_ratio_64": float(hm["min_r_ratio_64"][run_idx]),
                            "undecodable_or_nonfinite": bool(hm["undecodable_or_nonfinite"][run_idx]),
                            "near_wrap_boundary": bool(hm["near_wrap_boundary"][run_idx]),
                            "harmonic_valid": bool(hm["harmonic_valid"][run_idx]),
                        }
                    )

                if step_num == 200:
                    print(
                        f"  [{arm:<10}] (train {train_sec:4.1f}s) 6400: "
                        f"static={np.mean(st['static_pass'])*100:5.1f}%, "
                        f"med_drift={np.median(st['static_max_drift_deg']):5.2f}°, "
                        f"orig3={np.mean(d3['dyn_seq_pass_rate'])*100:5.1f}%, "
                        f"new30={np.mean(d30['dyn_seq_pass_rate'])*100:5.1f}%, "
                        f"A2={np.nanmedian(hm['A2_deg']):4.2f}°, "
                        f"max_raw={np.max(s_diag['max_raw_step']):.3f}, "
                        f"clips={int(np.sum(s_diag['clip_steps']))}, "
                        f"nonfin={int(np.sum(s_diag['nonfinite_events']))}"
                    )

            eval_sec = time.perf_counter() - t_eval0
            timing_log[regime][arm] = {
                "a0": a0,
                "c0": c0,
                "train_sec_150runs": round(train_sec, 4),
                "eval_sec_both_budgets": round(eval_sec, 4),
                "loss_step_1": diag["loss_step_1"],
                "loss_step_50": diag["loss_step_50"],
                "loss_step_200": diag["loss_step_end"],
            }

            # -----------------------------------------------------------------
            # 3. 低维 5 臂配对截断敏感性分析（max_step_clip = 0.5，完全同种子同超参）
            # -----------------------------------------------------------------
            if arm in LOW_DIM_ARMS:
                t_s0 = time.perf_counter()
                snaps_s, diag_s = run_spsa_batch(
                    W_150_mx,
                    arm,
                    mx.array(th_init_150),
                    ring,
                    a0=a0,
                    c0=c0,
                    total_steps=max(BUDGET_STEPS),
                    snapshot_steps=BUDGET_STEPS,
                    rademacher_all=rad_150,
                    max_step_clip=SENS_MAX_STEP_CLIP,
                    R_batch=R_arg_mx,
                )
                cost_counts["clip0p5_sens_training_trajectories"] += (
                    M_CONFIRM * N_OPT_SEEDS * max(BUDGET_STEPS) * TRAJ_PER_STEP
                )
                sens_by_budget = {}
                for step_num in BUDGET_STEPS:
                    b_key = str(step_num * TRAJ_PER_STEP)
                    th_s_mx = mx.array(snaps_s[step_num])
                    st_s = evaluate_static_mlx(W_150_mx, arm, th_s_mx, ring, R_batch=R_arg_mx)
                    d30_s = evaluate_dynamic_mlx(
                        W_150_mx, arm, th_s_mx, ring, new30_seq, A_p=A_P_FIXED, R_batch=R_arg_mx
                    )
                    cost_counts["clip0p5_sens_eval_trajectories"] += M_CONFIRM * N_OPT_SEEDS * (K_TEST + N_NEW_SEQUENCES)

                    # 与主实验 (clip=10.0) 逐运行精确配对对比
                    main_sub = [
                        r
                        for r in by_seed_rows
                        if r["regime"] == regime and r["budget_traj"] == step_num * TRAJ_PER_STEP and r["arm"] == arm
                    ]
                    # 按 run_idx = seed_idx * 30 + chip_id 排序对齐
                    main_sub.sort(key=lambda r: (r["seed_idx"], r["chip_id"]))
                    m_sp = np.array([r["static_pass"] for r in main_sub], dtype=np.float64)
                    m_dr = np.array([r["static_max_drift_deg"] for r in main_sub], dtype=np.float64)
                    m_d30 = np.array([r["dyn_new30_seq_pass_rate"] for r in main_sub], dtype=np.float64)

                    s_sp = st_s["static_pass"].astype(np.float64)
                    s_dr = st_s["static_max_drift_deg"]
                    s_d30 = d30_s["dyn_seq_pass_rate"]
                    sd = diag_s["at_snapshot"][step_num]

                    changed_runs = int(
                        np.sum(
                            (np.abs(s_dr - m_dr) > 1e-6)
                            | (s_sp != m_sp)
                            | (np.abs(s_d30 - m_d30) > 1e-6)
                        )
                    )
                    changed_cases = []
                    for ridx in range(M_CONFIRM * N_OPT_SEEDS):
                        if sd["clip_steps"][ridx] > 0:
                            changed_cases.append(
                                {
                                    "chip_id": int(ridx % M_CONFIRM),
                                    "seed_idx": int(ridx // M_CONFIRM),
                                    "clip0p5_clip_steps": int(sd["clip_steps"][ridx]),
                                    "clip0p5_max_raw_step": float(sd["max_raw_step"][ridx]),
                                    "main_clip10_drift": float(m_dr[ridx]),
                                    "clip0p5_drift": float(s_dr[ridx]),
                                    "main_clip10_new30": float(m_d30[ridx]),
                                    "clip0p5_new30": float(s_d30[ridx]),
                                }
                            )

                    sens_by_budget[b_key] = {
                        "clip0p5_static_pass_rate": float(np.mean(s_sp)),
                        "main_clip10_static_pass_rate": float(np.mean(m_sp)),
                        "diff_static_pass_rate_c0p5_minus_c10": float(np.mean(s_sp - m_sp)),
                        "clip0p5_static_max_drift_median_deg": float(np.median(s_dr)),
                        "main_clip10_static_max_drift_median_deg": float(np.median(m_dr)),
                        "clip0p5_new30_seq_pass_rate_mean": float(np.mean(s_d30)),
                        "main_clip10_new30_seq_pass_rate_mean": float(np.mean(m_d30)),
                        "diff_new30_mean_c0p5_minus_c10": float(np.mean(s_d30 - m_d30)),
                        "runs_with_clip_triggered": int(np.sum(sd["clip_steps"] > 0)),
                        "total_clip_steps_across_150runs": int(np.sum(sd["clip_steps"])),
                        "max_raw_step_across_150runs": float(np.max(sd["max_raw_step"])),
                        "nonfinite_events": int(np.sum(sd["nonfinite_events"])),
                        "runs_differing_from_clip10": changed_runs,
                        "triggered_cases_sample": changed_cases[:15],
                    }
                clip_sens_records[regime][arm] = {
                    "elapsed_sec": round(time.perf_counter() - t_s0, 3),
                    "by_budget": sens_by_budget,
                }
                s64 = sens_by_budget["6400"]
                print(
                    f"    [clip=0.5 sens {arm:<8}] 6400: triggered_runs={s64['runs_with_clip_triggered']}/150, "
                    f"new30={s64['clip0p5_new30_seq_pass_rate_mean']*100:.2f}% "
                    f"(vs clip10 {s64['main_clip10_new30_seq_pass_rate_mean']*100:.2f}%, "
                    f"diff={s64['diff_new30_mean_c0p5_minus_c10']*100:+.2f} pp)"
                )

    # -------------------------------------------------------------------------
    # 4. 写 paired_chips_by_seed.csv
    # -------------------------------------------------------------------------
    by_seed_rows.sort(key=lambda r: (r["regime"], r["budget_traj"], r["arm"], r["chip_id"], r["seed_idx"]))
    by_seed_cols = list(by_seed_rows[0].keys())
    by_seed_path = RESULTS_DIR / "paired_chips_by_seed.csv"
    with by_seed_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=by_seed_cols)
        w.writeheader()
        w.writerows(by_seed_rows)
    print(f"\n[Output] Saved -> {by_seed_path} ({len(by_seed_rows)} rows)")

    # -------------------------------------------------------------------------
    # 5. 生成并写 paired_chips_mean.csv（每芯片内 5 种子均值、标准差与总成功次数）
    # -------------------------------------------------------------------------
    mean_rows: List[dict] = []
    grouped: Dict[tuple, List[dict]] = {}
    for r in by_seed_rows:
        key = (r["regime"], r["budget_traj"], r["arm"], r["chip_id"])
        grouped.setdefault(key, []).append(r)

    for (regime, budget_traj, arm, chip_id), grp in sorted(grouped.items()):
        assert len(grp) == N_OPT_SEEDS
        sp = np.array([r["static_pass"] for r in grp], dtype=np.float64)
        md = np.array([r["static_max_drift_deg"] for r in grp], dtype=np.float64)
        meand = np.array([r["static_mean_drift_deg"] for r in grp], dtype=np.float64)
        mr = np.array([r["static_min_r_ratio"] for r in grp], dtype=np.float64)
        o3_c = np.array([r["dyn_orig3_seq_pass_count"] for r in grp], dtype=np.int64)
        o3_r = np.array([r["dyn_orig3_seq_pass_rate"] for r in grp], dtype=np.float64)
        o3_sa = np.array([r["dyn_orig3_step_acc"] for r in grp], dtype=np.float64)
        n30_c = np.array([r["dyn_new30_seq_pass_count"] for r in grp], dtype=np.int64)
        n30_r = np.array([r["dyn_new30_seq_pass_rate"] for r in grp], dtype=np.float64)
        n30_sc = np.array([r["dyn_new30_step_pass_count"] for r in grp], dtype=np.int64)
        n30_sa = np.array([r["dyn_new30_step_acc"] for r in grp], dtype=np.float64)
        n30_mr = np.array([r["dyn_new30_min_r_ratio"] for r in grp], dtype=np.float64)

        mean_rows.append(
            {
                "regime": regime,
                "budget_traj": budget_traj,
                "chip_id": chip_id,
                "arm": arm,
                "n_seeds": N_OPT_SEEDS,
                "static_pass_count_of_5": int(np.sum(sp)),
                "static_pass_rate_mean": float(np.mean(sp)),
                "static_pass_rate_std": float(np.std(sp, ddof=1)),
                "static_max_drift_deg_mean": float(np.mean(md)),
                "static_max_drift_deg_std": float(np.std(md, ddof=1)),
                "static_mean_drift_deg_mean": float(np.mean(meand)),
                "static_min_r_ratio_mean": float(np.mean(mr)),
                "dyn_orig3_seq_pass_count_of_15": int(np.sum(o3_c)),
                "dyn_orig3_seq_pass_rate_mean": float(np.mean(o3_r)),
                "dyn_orig3_seq_pass_rate_std": float(np.std(o3_r, ddof=1)),
                "dyn_orig3_step_acc_mean": float(np.mean(o3_sa)),
                "dyn_new30_seq_pass_count_of_150": int(np.sum(n30_c)),
                "dyn_new30_seq_pass_rate_mean": float(np.mean(n30_r)),
                "dyn_new30_seq_pass_rate_std": float(np.std(n30_r, ddof=1)),
                "dyn_new30_step_pass_count_of_750": int(np.sum(n30_sc)),
                "dyn_new30_step_acc_mean": float(np.mean(n30_sa)),
                "dyn_new30_step_acc_std": float(np.std(n30_sa, ddof=1)),
                "dyn_new30_min_r_ratio_mean": float(np.mean(n30_mr)),
                "spsa_max_raw_step_max": float(max(r["spsa_max_raw_step"] for r in grp)),
                "spsa_clip_steps_sum": int(sum(r["spsa_clip_steps"] for r in grp)),
                "spsa_nonfinite_events_sum": int(sum(r["spsa_nonfinite_events"] for r in grp)),
                "any_eval_nonfinite_count": int(sum(1 for r in grp if r["any_eval_nonfinite"])),
            }
        )

    mean_path = RESULTS_DIR / "paired_chips_mean.csv"
    with mean_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mean_rows[0].keys()))
        w.writeheader()
        w.writerows(mean_rows)
    print(f"[Output] Saved -> {mean_path} ({len(mean_rows)} rows)")

    # -------------------------------------------------------------------------
    # 6. 写 harmonic_analysis.csv
    # -------------------------------------------------------------------------
    harmonic_rows.sort(key=lambda r: (r["regime"], r["budget_traj"], r["arm"], r["chip_id"], r["seed_idx"]))
    harm_path = RESULTS_DIR / "harmonic_analysis.csv"
    with harm_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(harmonic_rows[0].keys()))
        w.writeheader()
        w.writerows(harmonic_rows)
    print(f"[Output] Saved -> {harm_path} ({len(harmonic_rows)} rows)")

    # -------------------------------------------------------------------------
    # 7. 保存检查点、敏感性分析与元数据
    # -------------------------------------------------------------------------
    ckpt_path = CKPT_DIR / "frozen_params_6400.npz"
    np.savez_compressed(ckpt_path, **ckpt_arrays)
    print(f"[Output] Saved -> {ckpt_path}")

    sens_path = V1_2_ROOT / "clip_sensitivity_results.json"
    sens_path.write_text(json.dumps(clip_sens_records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    meta = {
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_elapsed_sec": round(time.perf_counter() - t_total_start, 3),
        "preregistered_spec_sha256": sha256_file(spec_root),
        "dev_locked_hyperparams_sha256": sha256_file(dev_lock_path),
        "trajectory_costs": cost_counts,
        "timing_log": timing_log,
        "correction_structure_audits": structure_audits,
    }
    meta_path = V1_2_ROOT / "run_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Output] Saved -> {meta_path} (total elapsed = {meta['total_elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
