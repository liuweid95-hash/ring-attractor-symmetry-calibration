"""Step 0 (v1.2)：只读核对 v1.1 原件、复核 v1.1 探索性谐波与 chip_id=3 案例、
验证 v1.2 全部 9 臂算子等价性与 MLX 算力，并在运行任何新确认数据前冻结 preregistered_spec.json。
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np
import scipy

from core_v12 import (
    A_P_FIXED,
    ALL_ARMS,
    ARM_PARAM_COUNTS,
    BUDGET_STEPS,
    DEV_A0_GRIDS,
    DEV_C0_GRIDS,
    DRIFT_PASS_DEG,
    DT,
    DYN_START_DEG,
    DYN_STEP_ALPHABET_DEG,
    E2_VAR_EPS_RAD2,
    G_RING,
    HARMONIC_ANGLES_DEG,
    K_HARMONIC,
    K_TEST,
    K_TRAIN,
    LOW_DIM_ARMS,
    M_CONFIRM,
    M_DEV,
    MAIN_MAX_STEP_CLIP,
    MIN_DECODABLE_R,
    MIN_R_RATIO_PASS,
    N,
    N_NEW_SEQUENCES,
    N_OPT_SEEDS,
    NUM_RANK_REL_TOL,
    ORIG3_SEQUENCES_DEG,
    REGIMES,
    SEEDS_V12,
    SENS_MAX_STEP_CLIP,
    SPSA_A_OFFSET,
    SPSA_ALPHA,
    SPSA_GAMMA,
    SPSA_Q,
    T_HOLD,
    T_PULSE,
    T_SETTLE,
    TEST_ANGLES_DEG,
    TRAJ_PER_STEP,
    TRAIN_ANGLES_DEG,
    TRAINABLE_ARMS,
    WRAP_BOUNDARY_DEG,
    build_effective_weights_fp64,
    build_ideal_ring,
    eval_arm_batch_loss,
    evaluate_dynamic_mlx,
    evaluate_harmonics_mlx,
    evaluate_single_cpu_fp64,
    evaluate_static_mlx,
    generate_chips_np_and_mx,
    generate_new30_sequences,
    generate_random_plane,
    init_arm_theta_np,
    make_initial_states,
    score_harmonics_from_z,
    sha256_array,
    sha256_file,
    subspace_principal_cosines,
)
from spsa_v12 import run_spsa_batch


V1_1_ROOT = Path(__file__).resolve().parent.parent
V1_2_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = V1_2_ROOT / "results"

V1_1_FILES_TO_HASH = [
    "core.py",
    "spsa.py",
    "step0_verify_and_bench.py",
    "step1a_dev_tune.py",
    "run_experiment.py",
    "results/benchmark_timing.json",
    "results/paired_chips.csv",
    "results/summary_report.json",
]

V1_2_CODE_FILES = [
    "core_v12.py",
    "spsa_v12.py",
    "step0_preregister_and_audit_v11.py",
    "step1_dev_tune_v12.py",
    "step2_run_confirmatory_v12.py",
    "step3_analyze_and_report_v12.py",
]


def get_device_and_env_info() -> dict:
    def _sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    mem_str = _sysctl("hw.memsize")
    mem_gb = round(int(mem_str) / (1024 ** 3), 2) if mem_str.isdigit() else None
    return {
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "memory_gb": mem_gb,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "mlx_version": mx.__version__,
        "mlx_default_device": str(mx.default_device()),
        "mlx_metal_available": bool(mx.metal.is_available()),
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "unset"),
        "dtype": "float32",
    }


def compute_v1_1_hashes() -> dict:
    hashes = {}
    for rel in V1_1_FILES_TO_HASH:
        p = V1_1_ROOT / rel
        assert p.exists(), f"Missing v1.1 file: {p}"
        hashes[rel] = sha256_file(p)
    return hashes


def verify_all_arm_equivalences(ring: dict) -> dict:
    """验证全部 8 个可训练臂的 MLX 编译旁路与独立 CPU float64 稠密矩阵损失完全一致。"""
    rng = np.random.Generator(np.random.PCG64(88001234))
    M_small = 3
    P_small = 2
    W_np, W_mx, _ = generate_chips_np_and_mx(ring["W_q4_np"], M_small, 0.2, 0.3, seed=88009999)
    W_T = mx.swapaxes(W_mx, -1, -2)
    M_np = ring["M_np"]
    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    X0_k, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, M_np, r_star)
    X0_np = np.array(X0_k, dtype=np.float64)
    cos_np = np.array(cos_t, dtype=np.float64)
    sin_np = np.array(sin_t, dtype=np.float64)

    R_single = generate_random_plane(88007777)
    R_batch_np = np.tile(R_single[None, :, :], (M_small, 1, 1))
    R_batch_mx = mx.array(R_batch_np.astype(np.float32))

    def dense_loss_fp64(W_eff: np.ndarray, b_eff: np.ndarray) -> float:
        X = X0_np.copy()
        for _ in range(T_HOLD):
            X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_eff.T + b_eff[None, :])
        z = (X @ M_np) / N
        r = np.sqrt(z[:, 0] ** 2 + z[:, 1] ** 2 + 1e-12)
        c = np.clip((z[:, 0] * cos_np + z[:, 1] * sin_np) / r, -1.0, 1.0)
        return float(np.mean((1.0 - c) + 0.5 * ((r - r_star) / r_star) ** 2))

    diffs = {}
    for arm in TRAINABLE_ARMS:
        D = ARM_PARAM_COUNTS[arm]
        scale = 0.25 if D <= 6 else 0.1
        th_np = rng.normal(0.0, scale, size=(M_small, P_small, D)).astype(np.float32)
        l_mx = np.array(
            eval_arm_batch_loss(
                arm,
                W_T,
                mx.array(th_np),
                X0_k,
                ring["M_mx"],
                ring["M_T_mx"],
                cos_t,
                sin_t,
                r_star_arr,
                R_batch=R_batch_mx if arm == "R_plane" else None,
            ),
            dtype=np.float64,
        )
        l_ref = np.zeros((M_small, P_small), dtype=np.float64)
        for m in range(M_small):
            for p in range(P_small):
                W_eff, b_eff, _ = build_effective_weights_fp64(
                    W_np[m], arm, th_np[m, p], M_np, R_single if arm == "R_plane" else None
                )
                l_ref[m, p] = dense_loss_fp64(W_eff, b_eff)
        max_diff = float(np.max(np.abs(l_mx - l_ref)))
        diffs[arm] = max_diff
        assert max_diff < 1e-4, f"{arm} equivalence error too large: {max_diff}"
    return diffs


def benchmark_mlx_v12(ring: dict) -> dict:
    """预热并用 mx.eval 同步，测量全部 8 个可训练臂单步 SPSA rollout 耗时（M=30 与 M=150）。"""
    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    X0_k, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    R_one = generate_random_plane(88007777).astype(np.float32)

    out = {"warmup_runs": 5, "timed_runs": 15, "single_step_ms_M30": {}, "single_step_ms_M150": {}}
    for M_bench, key in ((30, "single_step_ms_M30"), (150, "single_step_ms_M150")):
        _, W_mx, _ = generate_chips_np_and_mx(ring["W_q4_np"], M_bench, 0.3, 0.5, seed=88005555)
        W_T = mx.swapaxes(W_mx, -1, -2)
        R_b = mx.array(np.tile(R_one[None, :, :], (M_bench, 1, 1)))
        for arm in TRAINABLE_ARMS:
            D = ARM_PARAM_COUNTS[arm]
            th_eval = mx.zeros((M_bench, 4, D), dtype=mx.float32)
            for _ in range(5):
                res = eval_arm_batch_loss(
                    arm,
                    W_T,
                    th_eval,
                    X0_k,
                    ring["M_mx"],
                    ring["M_T_mx"],
                    cos_t,
                    sin_t,
                    r_star_arr,
                    R_batch=R_b if arm == "R_plane" else None,
                )
                mx.eval(res)
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                res = eval_arm_batch_loss(
                    arm,
                    W_T,
                    th_eval,
                    X0_k,
                    ring["M_mx"],
                    ring["M_T_mx"],
                    cos_t,
                    sin_t,
                    r_star_arr,
                    R_batch=R_b if arm == "R_plane" else None,
                )
                mx.eval(res)
                times.append((time.perf_counter() - t0) * 1000.0)
            out[key][arm] = round(float(np.mean(times)), 4)
    return out


def audit_v1_1_exploratory_and_chip3(ring: dict) -> dict:
    """复核 v1.1 旧样本 64 角谐波探索性表、奇偶对称性以及 v1.1 moderate B1 chip_id=3 失败案例。"""
    v1_bench = json.loads((V1_1_ROOT / "results/benchmark_timing.json").read_text(encoding="utf-8"))
    v1_summary = json.loads((V1_1_ROOT / "results/summary_report.json").read_text(encoding="utf-8"))
    v1_seeds_chips = v1_summary["experiment_config"]["seeds"]["test_chips"]
    v1_spsa_base = int(v1_summary["experiment_config"]["seeds"]["spsa_base"])
    v1_dev_hp = v1_bench["dev_spsa_hyperparams"]["selected"]

    gpt_ref = {
        "moderate": {
            "B0_E2_median": 0.9047,
            "B0_A2_median_deg": 6.19,
            "B1_1600_A2_median_deg": 1.00,
            "B1_6400_A2_median_deg": 0.71,
            "B1_6400_A2_lt_B0_count": 29,
        },
        "strong": {
            "B0_E2_median": 0.8902,
            "B0_A2_median_deg": 13.44,
            "B1_1600_A2_median_deg": 0.72,
            "B1_6400_A2_median_deg": 0.89,
            "B1_6400_A2_lt_B0_count": 30,
        },
    }

    recheck = {}
    chip3_audit = None

    for r_idx, (regime, cfg) in enumerate(REGIMES.items()):
        W_np, W_mx, _ = generate_chips_np_and_mx(
            ring["W_q4_np"], 30, cfg["sigma_rc"], cfg["sigma_off"], seed=int(v1_seeds_chips[regime])
        )
        # B0 64 角谐波（MLX float32）
        hm_b0 = evaluate_harmonics_mlx(W_mx, "B0", None, ring)

        # 重建 v1.1 B1（与 v1.1 run_experiment.py 完全一致的种子和超参）
        hp_b1 = v1_dev_hp[regime]["B1"]
        th0 = mx.zeros((30, 4), dtype=mx.float32)
        spsa_seed_b1 = v1_spsa_base + r_idx * 100 + 0
        snaps_b1, diag_b1 = run_spsa_batch(
            W_mx,
            "B1",
            th0,
            ring,
            a0=float(hp_b1["a0"]),
            c0=float(hp_b1["c0"]),
            total_steps=200,
            snapshot_steps=BUDGET_STEPS,
            spsa_seed=spsa_seed_b1,
            max_step_clip=10.0,
            record_trajectory_for_idx=3 if regime == "moderate" else None,
        )
        hm_b1_50 = evaluate_harmonics_mlx(W_mx, "B1", mx.array(snaps_b1[50]), ring)
        hm_b1_200 = evaluate_harmonics_mlx(W_mx, "B1", mx.array(snaps_b1[200]), ring)

        # 对旧样本 B0 与 B1(6400) 同时做 CPU float64 谐波复算，核对数值精度
        M_np = ring["M_np"]
        r_star = float(ring["r_star"])
        rad64 = np.deg2rad(HARMONIC_ANGLES_DEG)
        X0_64 = r_star * (np.cos(rad64)[:, None] * M_np[None, :, 0] + np.sin(rad64)[:, None] * M_np[None, :, 1])

        def cpu_harm64(W_batch: np.ndarray, arm_name: str, th_batch: np.ndarray | None) -> dict:
            z_all = np.zeros((W_batch.shape[0], K_HARMONIC, 2), dtype=np.float64)
            for i in range(W_batch.shape[0]):
                th_i = None if th_batch is None else th_batch[i]
                W_eff, b_eff, _ = build_effective_weights_fp64(W_batch[i], arm_name, th_i, M_np)
                X = X0_64.copy()
                for _ in range(T_HOLD):
                    X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_eff.T + b_eff[None, :])
                z_all[i] = (X @ M_np) / N
            return score_harmonics_from_z(z_all, r_star)

        hm_b0_cpu = cpu_harm64(W_np, "B0", None)
        hm_b1_200_cpu = cpu_harm64(W_np, "B1", snaps_b1[200])

        # 验证奇偶对称性：对 B0 与 B1(6400) 报告奇数阶振幅 A1, A3, A5 与半周残差；并对比加小偏置 B1+ 的破坏效果
        th_b1p_probe = np.zeros((30, 6), dtype=np.float32)
        th_b1p_probe[:, :4] = snaps_b1[200]
        th_b1p_probe[:, 4] = 0.05  # 施加常量偏置 d = [0.05, 0] 演示打破 F(-x)=-F(x)
        hm_b1p_probe = evaluate_harmonics_mlx(W_mx, "B1+", mx.array(th_b1p_probe), ring)

        recheck[regime] = {
            "gpt_reference": gpt_ref[regime],
            "mlx_fp32": {
                "B0_E2_median": float(np.nanmedian(hm_b0["E2"])),
                "B0_A2_median_deg": float(np.nanmedian(hm_b0["A2_deg"])),
                "B1_1600_A2_median_deg": float(np.nanmedian(hm_b1_50["A2_deg"])),
                "B1_6400_A2_median_deg": float(np.nanmedian(hm_b1_200["A2_deg"])),
                "B1_6400_A2_lt_B0_count": int(np.sum(hm_b1_200["A2_deg"] < hm_b0["A2_deg"])),
                "B0_A1_max_deg": float(np.nanmax(hm_b0["A1_deg"])),
                "B0_A3_max_deg": float(np.nanmax(hm_b0["A3_deg"])),
                "B0_A5_max_deg": float(np.nanmax(hm_b0["A5_deg"])),
                "B0_half_period_asym_max_deg": float(np.nanmax(hm_b0["half_period_asym_max_deg"])),
                "B1_6400_half_period_asym_max_deg": float(np.nanmax(hm_b1_200["half_period_asym_max_deg"])),
                "B1_plus_d0p05_A1_median_deg": float(np.nanmedian(hm_b1p_probe["A1_deg"])),
                "B1_plus_d0p05_half_period_asym_median_deg": float(
                    np.nanmedian(hm_b1p_probe["half_period_asym_max_deg"])
                ),
            },
            "cpu_fp64_on_same_params": {
                "B0_E2_median": float(np.nanmedian(hm_b0_cpu["E2"])),
                "B0_A2_median_deg": float(np.nanmedian(hm_b0_cpu["A2_deg"])),
                "B1_6400_A2_median_deg": float(np.nanmedian(hm_b1_200_cpu["A2_deg"])),
                "B1_6400_A2_lt_B0_count": int(np.sum(hm_b1_200_cpu["A2_deg"] < hm_b0_cpu["A2_deg"])),
                "B0_A1_max_deg": float(np.nanmax(hm_b0_cpu["A1_deg"])),
                "B0_half_period_asym_max_deg": float(np.nanmax(hm_b0_cpu["half_period_asym_max_deg"])),
            },
        }

        # 专门深度核查 v1.1 moderate B1 chip_id=3（第 5 节第 6 条）
        if regime == "moderate":
            # 1) MLX float32 clip=0.5 复跑（同种子、同超参）
            snaps_c05, diag_c05 = run_spsa_batch(
                W_mx,
                "B1",
                th0,
                ring,
                a0=float(hp_b1["a0"]),
                c0=float(hp_b1["c0"]),
                total_steps=200,
                snapshot_steps=BUDGET_STEPS,
                spsa_seed=spsa_seed_b1,
                max_step_clip=0.5,
                record_trajectory_for_idx=3,
            )
            st_c10 = evaluate_static_mlx(W_mx, "B1", mx.array(snaps_b1[200]), ring)
            st_c05 = evaluate_static_mlx(W_mx, "B1", mx.array(snaps_c05[200]), ring)

            # 2) 纯 CPU float64 端到端重跑 chip_id=3（完全相同 Rademacher 序列，clip=10 与 clip=0.5）
            rng_rad = np.random.Generator(np.random.PCG64(spsa_seed_b1))
            rad_all = rng_rad.choice(
                np.array([-1.0, 1.0], dtype=np.float32), size=(200, 30, SPSA_Q, 4)
            )
            rad_c3 = rad_all[:, 3, :, :].astype(np.float64)
            W_c3 = W_np[3].astype(np.float64)
            rad_tr = np.deg2rad(TRAIN_ANGLES_DEG)
            X0_tr = r_star * (np.cos(rad_tr)[:, None] * M_np[None, :, 0] + np.sin(rad_tr)[:, None] * M_np[None, :, 1])
            cos_tr, sin_tr = np.cos(rad_tr), np.sin(rad_tr)

            def cpu_spsa_chip3(clip_val: float) -> dict:
                th = np.zeros(4, dtype=np.float64)
                max_raw = 0.0
                n_clip_steps = 0
                a0_f = float(hp_b1["a0"])
                c0_f = float(hp_b1["c0"])
                for idx_s in range(200):
                    t = idx_s + 1
                    a_t = a0_f / ((t + SPSA_A_OFFSET) ** SPSA_ALPHA)
                    c_t = c0_f / (t ** SPSA_GAMMA)
                    d0, d1 = rad_c3[idx_s, 0], rad_c3[idx_s, 1]
                    ls = []
                    for th_p in (th + c_t * d0, th - c_t * d0, th + c_t * d1, th - c_t * d1):
                        W_eff = W_c3 + (1.0 / N) * (M_np @ th_p.reshape(2, 2) @ M_np.T)
                        X = X0_tr.copy()
                        for _ in range(T_HOLD):
                            X = (1.0 - DT) * X + DT * (np.tanh(X) @ W_eff.T)
                        z = (X @ M_np) / N
                        r = np.sqrt(z[:, 0] ** 2 + z[:, 1] ** 2 + 1e-12)
                        cd = np.clip((z[:, 0] * cos_tr + z[:, 1] * sin_tr) / r, -1.0, 1.0)
                        ls.append(float(np.mean((1.0 - cd) + 0.5 * ((r - r_star) / r_star) ** 2)))
                    g = 0.5 * (((ls[0] - ls[1]) / (2.0 * c_t)) * d0 + ((ls[2] - ls[3]) / (2.0 * c_t)) * d1)
                    raw = a_t * g
                    m_step = float(np.max(np.abs(raw)))
                    max_raw = max(max_raw, m_step)
                    if m_step > clip_val:
                        n_clip_steps += 1
                    th = th - np.clip(raw, -clip_val, clip_val)
                # 评估留出角静态漂移
                eval_res = evaluate_single_cpu_fp64(
                    W_c3, "B1", th, ring, ORIG3_SEQUENCES_DEG, ORIG3_SEQUENCES_DEG
                )
                C_mat = th.reshape(2, 2)
                eigvals = np.linalg.eigvals(C_mat)
                return {
                    "clip": clip_val,
                    "max_raw_step": max_raw,
                    "clip_steps": n_clip_steps,
                    "final_C": C_mat.tolist(),
                    "final_C_eigvals_real": [float(np.real(e)) for e in eigvals],
                    "final_C_eigvals_imag": [float(np.imag(e)) for e in eigvals],
                    "static_max_drift_deg": eval_res["static_max_drift_deg"],
                    "static_mean_drift_deg": eval_res["static_mean_drift_deg"],
                    "static_min_r_ratio": eval_res["static_min_r_ratio"],
                    "A2_deg": eval_res["A2_deg"],
                }

            # 提取 MLX 轨迹里最大步幅发生的前 5 个步骤
            tr10 = diag_b1["trajectory_trace"]
            top_steps_10 = sorted(tr10, key=lambda x: x["max_abs_raw_step"], reverse=True)[:5]
            tr05 = diag_c05["trajectory_trace"]
            top_steps_05 = sorted(tr05, key=lambda x: x["max_abs_raw_step"], reverse=True)[:5]

            # 检查 chip_id=3 原始 B0 与 6400 步终态在 8 个留出角上的逐角漂移
            C_end_10 = snaps_b1[200][3].reshape(2, 2)
            C_eff_total = (M_np.T @ (W_c3 + (1.0 / N) * (M_np @ C_end_10 @ M_np.T)) @ M_np) / N
            eig_total = np.linalg.eigvals(C_eff_total)

            chip3_audit = {
                "regime": "moderate",
                "chip_id": 3,
                "v1_1_a0": float(hp_b1["a0"]),
                "v1_1_c0": float(hp_b1["c0"]),
                "mlx_fp32_clip10": {
                    "max_raw_step": float(diag_b1["at_snapshot"][200]["max_raw_step"][3]),
                    "clip_steps": int(diag_b1["at_snapshot"][200]["clip_steps"][3]),
                    "static_max_drift_deg": float(st_c10["static_max_drift_deg"][3]),
                    "static_mean_drift_deg": float(st_c10["static_mean_drift_deg"][3]),
                    "static_min_r_ratio": float(st_c10["static_min_r_ratio"][3]),
                    "final_C": C_end_10.tolist(),
                    "effective_2d_W_eigvals_real": [float(np.real(e)) for e in eig_total],
                    "effective_2d_W_eigvals_imag": [float(np.imag(e)) for e in eig_total],
                    "top5_largest_raw_steps": [
                        {
                            "step": s["step"],
                            "max_abs_raw_step": s["max_abs_raw_step"],
                            "losses_4": s["losses_4"],
                            "theta": s["theta"],
                        }
                        for s in top_steps_10
                    ],
                },
                "mlx_fp32_clip0p5": {
                    "max_raw_step": float(diag_c05["at_snapshot"][200]["max_raw_step"][3]),
                    "clip_steps": int(diag_c05["at_snapshot"][200]["clip_steps"][3]),
                    "static_max_drift_deg": float(st_c05["static_max_drift_deg"][3]),
                    "static_mean_drift_deg": float(st_c05["static_mean_drift_deg"][3]),
                    "static_min_r_ratio": float(st_c05["static_min_r_ratio"][3]),
                    "final_C": snaps_c05[200][3].reshape(2, 2).tolist(),
                    "top5_largest_raw_steps": [
                        {
                            "step": s["step"],
                            "max_abs_raw_step": s["max_abs_raw_step"],
                            "clipped_elems": s["clipped_elems"],
                            "theta": s["theta"],
                        }
                        for s in top_steps_05
                    ],
                },
                "cpu_fp64_end_to_end_clip10": cpu_spsa_chip3(10.0),
                "cpu_fp64_end_to_end_clip0p5": cpu_spsa_chip3(0.5),
            }

    return {"harmonic_recheck": recheck, "v1_1_moderate_b1_chip3_audit": chip3_audit}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"[v1.2 Step 0] Timestamp UTC: {ts_utc}")

    # 1. 校验并记录 v1.1 原件哈希（运行前）
    v1_1_hashes_before = compute_v1_1_hashes()
    print(f"[v1.2 Step 0] Recorded {len(v1_1_hashes_before)} v1.1 file SHA-256 hashes (pre-run).")

    # 2. 理想环与 4-bit 量化基础核对
    ring = build_ideal_ring()
    r_star = float(ring["r_star"])
    W_ideal_b = ring["W_ideal_mx"][None, :, :]
    W_q4_b = ring["W_q4_mx"][None, :, :]

    ideal_train = evaluate_static_mlx(W_ideal_b, "B0", None, ring, TRAIN_ANGLES_DEG)
    ideal_test = evaluate_static_mlx(W_ideal_b, "B0", None, ring, TEST_ANGLES_DEG)
    q4_train = evaluate_static_mlx(W_q4_b, "B0", None, ring, TRAIN_ANGLES_DEG)
    q4_test = evaluate_static_mlx(W_q4_b, "B0", None, ring, TEST_ANGLES_DEG)

    assert float(ideal_train["static_max_drift_deg"][0]) < 1e-4
    assert float(ideal_test["static_max_drift_deg"][0]) < 1e-4
    print(
        f"[v1.2 Step 0] r* = {r_star:.10f}, Ideal drift(train/test) = "
        f"{float(ideal_train['static_max_drift_deg'][0]):.2e} / {float(ideal_test['static_max_drift_deg'][0]):.2e} deg, "
        f"Q4 r = {float(q4_test['static_mean_r'][0]):.6f}, drift = {float(q4_test['static_max_drift_deg'][0]):.2e} deg"
    )

    # 3. 全部 8 个可训练臂算子等价性验证
    equiv = verify_all_arm_equivalences(ring)
    print(f"[v1.2 Step 0] All 8 trainable arms vs fp64 dense max abs diff: {equiv}")

    # 4. 生成固定新 30 条动态序列（仅排除重复与原 3 条，严禁按表现筛选）
    new30_seq = generate_new30_sequences(SEEDS_V12["new30_sequences"])
    assert new30_seq.shape == (N_NEW_SEQUENCES, 5)
    assert len({tuple(int(x) for x in r) for r in new30_seq}) == N_NEW_SEQUENCES

    # 评估确定性对照 Ideal / Q4-only 在 orig3 与 new30 上的表现（仅记录，严禁改序列或改 A_p）
    controls_check = {}
    for name, W_b in (("Ideal", W_ideal_b), ("Q4-only", W_q4_b)):
        st = evaluate_static_mlx(W_b, "B0", None, ring, TEST_ANGLES_DEG)
        d3 = evaluate_dynamic_mlx(W_b, "B0", None, ring, ORIG3_SEQUENCES_DEG, A_p=A_P_FIXED)
        d30 = evaluate_dynamic_mlx(W_b, "B0", None, ring, new30_seq, A_p=A_P_FIXED)
        hm = evaluate_harmonics_mlx(W_b, "B0", None, ring)
        controls_check[name] = {
            "static_max_drift_deg": float(st["static_max_drift_deg"][0]),
            "static_min_r_ratio": float(st["static_min_r_ratio"][0]),
            "static_mean_r": float(st["static_mean_r"][0]),
            "static_pass": bool(st["static_pass"][0]),
            "orig3_seq_pass_count": int(d3["dyn_seq_pass_count"][0]),
            "orig3_seq_pass_rate": float(d3["dyn_seq_pass_rate"][0]),
            "orig3_step_acc": float(d3["dyn_step_acc"][0]),
            "orig3_max_err_deg": float(d3["dyn_max_err_deg"][0]),
            "orig3_min_r_ratio": float(d3["dyn_min_r_ratio"][0]),
            "new30_seq_pass_count": int(d30["dyn_seq_pass_count"][0]),
            "new30_seq_pass_rate": float(d30["dyn_seq_pass_rate"][0]),
            "new30_step_acc": float(d30["dyn_step_acc"][0]),
            "new30_max_err_deg": float(d30["dyn_max_err_deg"][0]),
            "new30_min_r_ratio": float(d30["dyn_min_r_ratio"][0]),
            "harmonic_A2_deg": float(hm["A2_deg"][0]),
            "harmonic_e2_defined": bool(hm["e2_defined"][0]),
        }
        print(
            f"[v1.2 Step 0] Control {name:<7}: orig3={controls_check[name]['orig3_seq_pass_count']}/3 "
            f"(maxErr={controls_check[name]['orig3_max_err_deg']:.2f}°), "
            f"new30={controls_check[name]['new30_seq_pass_count']}/30 "
            f"(stepAcc={controls_check[name]['new30_step_acc']*100:.1f}%, maxErr={controls_check[name]['new30_max_err_deg']:.2f}°)"
        )

    # 5. 生成芯片清单与权重哈希、随机平面清单与主夹角（此时仅登记指纹，绝不运行确认实验！）
    chip_manifest = {"confirm": {}, "dev": {}}
    for reg, cfg in REGIMES.items():
        _, _, h_conf = generate_chips_np_and_mx(
            ring["W_q4_np"], M_CONFIRM, cfg["sigma_rc"], cfg["sigma_off"], SEEDS_V12["confirm_chips"][reg]
        )
        _, _, h_dev = generate_chips_np_and_mx(
            ring["W_q4_np"], M_DEV, cfg["sigma_rc"], cfg["sigma_off"], SEEDS_V12["dev_chips"][reg]
        )
        chip_manifest["confirm"][reg] = {
            "seed": SEEDS_V12["confirm_chips"][reg],
            "num_chips": M_CONFIRM,
            "chip_ids": list(range(M_CONFIRM)),
            "weight_sha256": h_conf,
        }
        chip_manifest["dev"][reg] = {
            "seed": SEEDS_V12["dev_chips"][reg],
            "num_chips": M_DEV,
            "chip_ids": list(range(M_DEV)),
            "weight_sha256": h_dev,
        }

    r_plane_manifest = {"dev": {}, "confirm_reps": {}}
    for reg in REGIMES:
        R_dev = generate_random_plane(SEEDS_V12["r_plane_dev"][reg])
        r_plane_manifest["dev"][reg] = {
            "seed": SEEDS_V12["r_plane_dev"][reg],
            "sha256_fp32": sha256_array(R_dev.astype(np.float32)),
            "principal_cosines_with_M": subspace_principal_cosines(R_dev, ring["M_np"]),
        }
        r_plane_manifest["confirm_reps"][reg] = []
        for rep_idx, r_seed in enumerate(SEEDS_V12["r_plane_confirm_reps"][reg]):
            R_rep = generate_random_plane(r_seed)
            r_plane_manifest["confirm_reps"][reg].append(
                {
                    "rep": rep_idx,
                    "seed": r_seed,
                    "sha256_fp32": sha256_array(R_rep.astype(np.float32)),
                    "principal_cosines_with_M": subspace_principal_cosines(R_rep, ring["M_np"]),
                }
            )

    # 6. 复核 v1.1 探索性结果（旧芯片，不碰新确认芯片）
    v1_1_audit = audit_v1_1_exploratory_and_chip3(ring)
    for reg in REGIMES:
        rec = v1_1_audit["harmonic_recheck"][reg]
        print(
            f"[v1.1 Audit] {reg:<8} MLX(fp32) vs GPT_ref: "
            f"B0_E2={rec['mlx_fp32']['B0_E2_median']*100:.2f}% (ref {rec['gpt_reference']['B0_E2_median']*100:.2f}%), "
            f"B0_A2={rec['mlx_fp32']['B0_A2_median_deg']:.2f}° (ref {rec['gpt_reference']['B0_A2_median_deg']:.2f}°), "
            f"B1_1600_A2={rec['mlx_fp32']['B1_1600_A2_median_deg']:.2f}° (ref {rec['gpt_reference']['B1_1600_A2_median_deg']:.2f}°), "
            f"B1_6400_A2={rec['mlx_fp32']['B1_6400_A2_median_deg']:.2f}° (ref {rec['gpt_reference']['B1_6400_A2_median_deg']:.2f}°), "
            f"A2<B0={rec['mlx_fp32']['B1_6400_A2_lt_B0_count']}/30 (ref {rec['gpt_reference']['B1_6400_A2_lt_B0_count']}/30), "
            f"half_asym_max={rec['mlx_fp32']['B0_half_period_asym_max_deg']:.2e}°"
        )
    c3 = v1_1_audit["v1_1_moderate_b1_chip3_audit"]
    print(
        f"[v1.1 Chip3 Audit] MLX clip10 drift={c3['mlx_fp32_clip10']['static_max_drift_deg']:.2f}° "
        f"(max_raw={c3['mlx_fp32_clip10']['max_raw_step']:.4f}, clips={c3['mlx_fp32_clip10']['clip_steps']}), "
        f"MLX clip0.5 drift={c3['mlx_fp32_clip0p5']['static_max_drift_deg']:.2f}° "
        f"(clips={c3['mlx_fp32_clip0p5']['clip_steps']}), "
        f"CPU fp64 clip10 drift={c3['cpu_fp64_end_to_end_clip10']['static_max_drift_deg']:.2f}°, "
        f"CPU fp64 clip0.5 drift={c3['cpu_fp64_end_to_end_clip0p5']['static_max_drift_deg']:.2f}°"
    )
    audit_path = V1_2_ROOT / "v1_1_exploratory_audit.json"
    audit_path.write_text(json.dumps(v1_1_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. MLX 算力实测（全部 8 臂）
    mlx_bench = benchmark_mlx_v12(ring)
    print(f"[v1.2 Step 0] MLX bench M=30 (ms): {mlx_bench['single_step_ms_M30']}")
    print(f"[v1.2 Step 0] MLX bench M=150 (ms): {mlx_bench['single_step_ms_M150']}")

    # 8. 记录全部 v1.2 源码 SHA-256 并冻结 preregistered_spec.json（严格在任何新确认运行前！）
    v1_2_code_hashes = {}
    for fname in V1_2_CODE_FILES:
        fpath = V1_2_ROOT / fname
        assert fpath.exists(), f"Missing v1.2 code file before freeze: {fpath}"
        v1_2_code_hashes[fname] = sha256_file(fpath)

    prereg = {
        "spec_version": "Paper 8 MVE v1.2",
        "frozen_at_utc": ts_utc,
        "protocol_notes": {
            "trainable_arm_count_clarification": (
                "Protocol Section 4 and Section 7 define 8 trainable arms "
                "(B1, B1_sym2, B1+, R_plane, M_rank1, B2, B3, Free_rank2) plus B0 and 2 controls. "
                "All 8 trainable arms are executed in full across 5 optimization seeds "
                "(main training trajectories = 2 * 30 * 8 * 5 * 6,400 = 15,360,000, resolving the '7 arms' typo in Section 5)."
            ),
            "dev_boundary_extension_rule": (
                "Each trainable arm receives an equal 8x7 = 56-point initial (a0, c0) dev grid. "
                "If and only if the best zero-clip dev candidate hits an a0 boundary, "
                "up to 4 deterministic 3x steps beyond that boundary may be evaluated on dev chips only, "
                "with full trajectory cost logged."
            ),
        },
        "environment": get_device_and_env_info(),
        "v1_1_original_files_sha256_before": v1_1_hashes_before,
        "v1_2_code_sha256": v1_2_code_hashes,
        "model": {
            "N": N,
            "g_ring": G_RING,
            "dt": DT,
            "T_hold": T_HOLD,
            "T_pulse": T_PULSE,
            "T_settle": T_SETTLE,
            "r_star": r_star,
            "r_star_abs_diff_from_ref": abs(r_star - 1.63790236),
            "q4_delta": float(ring["delta_q4"]),
            "A_p_fixed": A_P_FIXED,
            "regimes": REGIMES,
            "train_angles_deg": TRAIN_ANGLES_DEG.tolist(),
            "test_angles_deg": TEST_ANGLES_DEG.tolist(),
            "harmonic_angles_count": K_HARMONIC,
            "dyn_start_deg": DYN_START_DEG,
        },
        "arms": {
            "controls": ["Ideal", "Q4-only"],
            "all_arms": list(ALL_ARMS),
            "trainable_arms": list(TRAINABLE_ARMS),
            "low_dim_sensitivity_arms": list(LOW_DIM_ARMS),
            "nominal_param_counts": ARM_PARAM_COUNTS,
            "numerical_rank_rule": f"count(sigma_i > {NUM_RANK_REL_TOL} * max(sigma_1, 1e-12))",
        },
        "seeds": SEEDS_V12,
        "chip_manifest": chip_manifest,
        "r_plane_manifest": r_plane_manifest,
        "dynamic_sequences": {
            "alphabet_deg": DYN_STEP_ALPHABET_DEG.tolist(),
            "orig3_deg": ORIG3_SEQUENCES_DEG.tolist(),
            "orig3_sha256": sha256_array(ORIG3_SEQUENCES_DEG),
            "new30_seed": SEEDS_V12["new30_sequences"],
            "new30_deg": new30_seq.tolist(),
            "new30_sha256": sha256_array(new30_seq),
        },
        "training_and_budget": {
            "M_confirm_per_regime": M_CONFIRM,
            "M_dev_per_regime": M_DEV,
            "n_opt_seeds": N_OPT_SEEDS,
            "spsa_q": SPSA_Q,
            "trajectories_per_step": TRAJ_PER_STEP,
            "budget_steps": list(BUDGET_STEPS),
            "budget_trajectories": [s * TRAJ_PER_STEP for s in BUDGET_STEPS],
            "schedule": {
                "a_t": "a0 / (t + 20)^0.602, t=1..200",
                "c_t": "c0 / t^0.101, t=1..200",
                "alpha": SPSA_ALPHA,
                "gamma": SPSA_GAMMA,
                "A_offset": SPSA_A_OFFSET,
            },
            "main_max_step_clip": MAIN_MAX_STEP_CLIP,
            "low_dim_sensitivity_max_step_clip": SENS_MAX_STEP_CLIP,
            "dev_a0_grids": DEV_A0_GRIDS,
            "dev_c0_grids": DEV_C0_GRIDS,
            "dev_selection_rule": (
                "min mean final unperturbed L_static over 5 dev chips at step 200, "
                "subject to zero nonfinite events and zero clip events under max_step_clip=10.0 "
                "(fallback to zero nonfinite if all candidates clip)"
            ),
        },
        "evaluation_and_failure_criteria": {
            "static_pass_rule": f"(max_drift < {DRIFT_PASS_DEG} deg) and (min_r_ratio > {MIN_R_RATIO_PASS}) and all finite",
            "dynamic_hop_pass_rule": f"abs_err < {DRIFT_PASS_DEG} deg and decodable (r >= {MIN_DECODABLE_R})",
            "dynamic_seq_pass_rule": "all 5 hops pass; radius logged alongside without altering pass rule",
            "harmonic_e2_var_eps_rad2": E2_VAR_EPS_RAD2,
            "harmonic_min_decodable_r": MIN_DECODABLE_R,
            "harmonic_wrap_boundary_deg": WRAP_BOUNDARY_DEG,
        },
        "statistical_plan": {
            "primary_comparison": {
                "regime": "strong",
                "budget_traj": 6400,
                "metric": "dyn_new30_seq_pass_rate (paired chip difference B1 - R_plane; positive favors B1)",
                "aggregation": "mean over 5 optimization seeds per chip, paired across 30 chips; Wilcoxon ranks on exact integer success-count differences out of 150 sequences",
                "bootstrap_samples": 10000,
                "bootstrap_seed": SEEDS_V12["bootstrap"],
                "wilcoxon_alternative": "two-sided",
            },
            "mechanism_family_8_tests_holm": {
                "primary_slice": {"regime": "strong", "budget_traj": 6400},
                "pairs": ["B1_sym2 - B1", "B1 - M_rank1", "B1 - B3", "B1 - Free_rank2"],
                "metrics": ["dyn_new30_seq_pass_rate", "static_max_drift_deg"],
                "multiple_testing": "Holm-Bonferroni across the 8 tests in the family",
            },
            "secondary_pairs": [
                "B1+ - B1",
                "B3 - B2",
                "Free_rank2 - B3",
                "B1 - B0",
                "B1_sym2 - B0",
                "B1+ - B0",
                "R_plane - B0",
                "M_rank1 - B0",
                "B2 - B0",
                "B3 - B0",
                "Free_rank2 - B0",
            ],
            "cpu_fp64_crosscheck_sampling_rule": {
                "budget_traj": 6400,
                "base_sample": "For every regime (2) x every arm (9): chips 0..4 at seed 0 (90 runs)",
                "near_threshold_census": "All runs across all regimes/arms at budget 6400 with static_max_drift_deg in [13, 17] or static_min_r_ratio in [0.45, 0.55]",
                "strong_B2_focus": "All 30 chips at seed 0 plus all failed runs (static_pass == False or nonfinite) in strong B2 at budget 6400",
            },
        },
        "reproduction_commands": [
            "paper8_mve/.venv/bin/python paper8_mve/v1_2/step0_preregister_and_audit_v11.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_2/step1_dev_tune_v12.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_2/step2_run_confirmatory_v12.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_2/step3_analyze_and_report_v12.py",
        ],
        "step0_verification": {
            "ideal_train_max_drift_deg": float(ideal_train["static_max_drift_deg"][0]),
            "ideal_test_max_drift_deg": float(ideal_test["static_max_drift_deg"][0]),
            "q4_train_max_drift_deg": float(q4_train["static_max_drift_deg"][0]),
            "q4_test_max_drift_deg": float(q4_test["static_max_drift_deg"][0]),
            "q4_test_mean_r": float(q4_test["static_mean_r"][0]),
            "arm_equivalence_vs_fp64_dense": equiv,
            "controls_at_fixed_Ap": controls_check,
        },
        "step0_mlx_timing": mlx_bench,
    }

    spec_root_path = V1_2_ROOT / "preregistered_spec.json"
    spec_res_path = RESULTS_DIR / "preregistered_spec.json"
    spec_text = json.dumps(prereg, indent=2, ensure_ascii=False) + "\n"
    spec_root_path.write_text(spec_text, encoding="utf-8")
    shutil.copyfile(spec_root_path, spec_res_path)

    h_root = sha256_file(spec_root_path)
    h_res = sha256_file(spec_res_path)
    assert h_root == h_res
    print(f"[v1.2 Step 0] Frozen preregistered_spec.json (SHA-256 = {h_root})")


if __name__ == "__main__":
    main()
