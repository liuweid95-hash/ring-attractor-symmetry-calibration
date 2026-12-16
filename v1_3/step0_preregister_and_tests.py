"""Paper 8 v1.3 第 0 阶段：只读核对 v1.2/v1.1 原件、单元测试、旧 60 芯片 Direct8 回归、
phi_lam 理想环复核、小批量算力/内存估算，并完成第一次锁定 preregistered_spec.json。

严格在触碰任何阶段 1 或阶段 2 的新确认芯片之前冻结 preregistered_spec.json。
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

os.environ["MLX_ENABLE_TF32"] = "0"

import matplotlib
import mlx.core as mx
import numpy as np
import scipy

from core_v13 import (
    A_P_FIXED,
    ARM_IDS_CONFIRM,
    ARM_IDS_DEV,
    BUDGET_STEPS,
    DRIFT_PASS_DEG,
    DT,
    DYN_HOPS_PER_SEQ,
    DYN_START_BASE_DEG,
    DYN_STEP_ALPHABET_DEG,
    E2_VAR_EPS_RAD2,
    G_RING,
    HARMONIC_ANGLES_DEG,
    K_HARMONIC,
    K_TEST,
    K_TRAIN,
    MAX_STEP_CLIP,
    MIN_DECODABLE_R,
    MIN_R_RATIO_PASS,
    N,
    N_S30_SEQUENCES,
    NEAR_BOUNDARY_TOL_DEG,
    R_STAR_REF,
    REGIMES,
    ROLE_IDS,
    ROTATED_START_OFFSETS_DEG,
    ROTATED_STARTS_DEG,
    SEED_ROOT,
    SPSA_A_OFFSET,
    SPSA_ALPHA,
    SPSA_GAMMA,
    SPSA_PARAM_DIMS,
    SPSA_Q,
    STAGE1_N_CHIPS,
    STAGE1_N_REPS,
    STAGE1_NOISE_REPS,
    STAGE1_NOISE_SIGMAS_DEG,
    STAGE1_SPSA_HP,
    STAGE2_DEV_A0_GRID,
    STAGE2_DEV_C0_GRID,
    STAGE2_LAMBDAS,
    STAGE2_N_CONFIRM,
    STAGE2_N_DEV,
    STAGE2_N_REPS,
    T_HOLD,
    T_PULSE,
    T_SETTLE,
    TEST_ANGLES_DEG,
    TRAJ_PER_STEP,
    TRAIN_ANGLES_DEG,
    WRAP_BOUNDARY_DEG,
    build_ideal_ring,
    count_covered_target_directions,
    direct,
    direct_from_z_safe,
    evaluate_dynamic_cd_mlx,
    generate_s30_sequences,
    make_initial_states,
    replay_dynamic_cpu_fp64,
    replay_hold_cpu_fp64,
    rollout_cd_spsa_loss,
    run_hold_cd_mlx,
    score_dynamic_from_z,
    score_static_from_z,
    sha256_array,
    sha256_file,
    unpack_spsa_theta_to_Cd_np,
)
from spsa_v13 import _theta_eval_to_Cd_mx

V1_3_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = V1_3_ROOT.parent
V1_2_ROOT = PROJECT_ROOT / "v1_2"
RESULTS_DIR = V1_3_ROOT / "results"

V1_2_REQUIRED_HASHES = {
    "preregistered_spec.json": "bcf036528f328fc48d2199a68c393e0897827ad0ae70ef5ef0dc8ce5e8a2f7b3",
    "dev_locked_hyperparams.json": "e7575fe87fd919f8f2483f596e20acf75fcec538e09c9de3392f3b71a3f3334f",
    "checkpoints/frozen_params_6400.npz": "929b8a395ff7545040a50358aa2fbbc6e2aa3dd8a35e0d670578fa0a4b52dfcf",
}

V1_2_READONLY_AUDIT_FILES = [
    "core_v12.py",
    "spsa_v12.py",
    "preregistered_spec.json",
    "dev_locked_hyperparams.json",
    "checkpoints/frozen_params_6400.npz",
    "results/summary_report.json",
    "results/Paper8_MVE_v1_2_Report.md",
]

V1_1_READONLY_AUDIT_FILES = [
    "core.py",
    "spsa.py",
    "run_experiment.py",
    "results/benchmark_timing.json",
    "results/paired_chips.csv",
    "results/summary_report.json",
]

V1_3_CODE_FILES = [
    "core_v13.py",
    "spsa_v13.py",
    "step0_preregister_and_tests.py",
    "step1_dev_lock_stage2.py",
    "step2_run_stage1.py",
    "step3_run_stage2.py",
    "step4_replay_analyze_and_package.py",
    "replay_verify.py",
]


def get_env_info() -> dict:
    def _sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    mem_s = _sysctl("hw.memsize")
    mem_gb = round(int(mem_s) / (1024 ** 3), 2) if mem_s.isdigit() else None
    return {
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "memory_gb": mem_gb,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "mlx_version": mx.__version__,
        "matplotlib_version": matplotlib.__version__,
        "mlx_default_device": str(mx.default_device()),
        "mlx_metal_available": bool(mx.metal.is_available()),
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "unset"),
        "dtype": "float32",
    }


def compute_readonly_hashes() -> dict:
    v1_1 = {}
    for rel in V1_1_READONLY_AUDIT_FILES:
        p = PROJECT_ROOT / rel
        assert p.exists(), f"Missing v1.1 file: {p}"
        v1_1[rel] = sha256_file(p)
    v1_2 = {}
    for rel in V1_2_READONLY_AUDIT_FILES:
        p = V1_2_ROOT / rel
        assert p.exists(), f"Missing v1.2 file: {p}"
        v1_2[rel] = sha256_file(p)
    for rel, expected in V1_2_REQUIRED_HASHES.items():
        actual = v1_2[rel]
        assert actual == expected, f"v1.2 SHA-256 mismatch for {rel}: got {actual}, expected {expected}"
    return {"v1_1": v1_1, "v1_2": v1_2}


def test_direct_synthetic() -> dict:
    """单元测试 A：精确执行 1.1 节合成信号断言。"""
    for K in (4, 8):
        t = np.arange(K) * np.pi / 4.0
        D = 0.1 * np.sin(2 * t) - 0.05 * np.cos(2 * t)
        C, bias_test, risk = direct(t, t + D)
        assert np.allclose(C, [[0.02, 0.01], [0.01, -0.02]], atol=1e-12)
        assert np.allclose(bias_test, 0.0, atol=1e-12)
        assert risk < 1e-12

    t8 = np.arange(8) * np.pi / 4.0
    D1 = 0.1 * np.sin(t8) - 0.2 * np.cos(t8)
    C, bias_test, _ = direct(t8, t8 + D1, bias=True)
    assert np.allclose(C, 0.0, atol=1e-12)
    assert np.allclose(bias_test, (R_STAR_REF / 10.0) * np.array([0.1, 0.2]), atol=1e-12)
    return {"passed": True, "K4_K8_second_harmonic_ok": True, "K8_first_harmonic_bias_ok": True}


def test_v1_2_old60_direct8_regression(ring: dict, v1_2_spec: dict) -> dict:
    """单元测试 B：在旧 60 块 v1.2 芯片 + 原 new30 序列上回归 Direct8，目标：中档 899/900，强档 846/900。"""
    ckpt = np.load(V1_2_ROOT / "checkpoints/frozen_params_6400.npz")
    old30_seq = np.array(v1_2_spec["dynamic_sequences"]["new30_deg"], dtype=np.float64)
    targets = {"moderate": 899, "strong": 846}
    out = {}

    for reg in ("moderate", "strong"):
        W_hw = ckpt[f"W_hw_{reg}"]  # [30, 200, 200] float32
        M_chips = W_hw.shape[0]
        C0 = np.zeros((M_chips, 2, 2), dtype=np.float32)
        d0 = np.zeros((M_chips, 2), dtype=np.float32)

        # MLX float32 路径
        z_obs_mlx, _ = run_hold_cd_mlx(W_hw, C0, d0, TRAIN_ANGLES_DEG, ring, lam=0.0)
        C_d8 = np.zeros((M_chips, 2, 2), dtype=np.float32)
        C_d4 = np.zeros((M_chips, 2, 2), dtype=np.float32)
        d_zero = np.zeros((M_chips, 2), dtype=np.float32)
        for i in range(M_chips):
            res8 = direct_from_z_safe(z_obs_mlx[i], K=8, bias=False)
            res4 = direct_from_z_safe(z_obs_mlx[i, :4], K=4, bias=False)
            assert not res8["cal_failed"] and not res4["cal_failed"]
            C_d8[i] = res8["C"].astype(np.float32)
            C_d4[i] = res4["C"].astype(np.float32)
        max_d4_d8_C_diff = float(np.max(np.abs(C_d8 - C_d4)))

        dy_mlx = evaluate_dynamic_cd_mlx(W_hw, C_d8, d_zero, old30_seq, DYN_START_BASE_DEG, ring, lam=0.0)
        pass_mlx = int(np.sum(dy_mlx["dyn_seq_pass_count"]))

        # 独立 CPU float64 路径对照
        pass_cpu = 0
        for i in range(M_chips):
            z_obs_cpu = replay_hold_cpu_fp64(W_hw[i], np.zeros((2, 2)), np.zeros(2), TRAIN_ANGLES_DEG, ring, lam=0.0)
            res8_cpu = direct_from_z_safe(z_obs_cpu, K=8, bias=False)
            dy_cpu = replay_dynamic_cpu_fp64(W_hw[i], res8_cpu["C"], res8_cpu["d"], old30_seq, DYN_START_BASE_DEG, ring, lam=0.0)
            pass_cpu += int(dy_cpu["dyn_seq_pass_count"][0])

        out[reg] = {
            "target_of_900": targets[reg],
            "mlx_fp32_pass_of_900": pass_mlx,
            "cpu_fp64_pass_of_900": pass_cpu,
            "matches_target_mlx": pass_mlx == targets[reg],
            "matches_target_cpu": pass_cpu == targets[reg],
            "max_abs_C_diff_direct4_vs_direct8": max_d4_d8_C_diff,
            "per_chip_pass_counts_mlx": [int(x) for x in dy_mlx["dyn_seq_pass_count"]],
        }
        print(
            f"[UnitTest B: v1.2 Old-60 Direct8] {reg:<8}: MLX={pass_mlx}/900, CPU64={pass_cpu}/900 "
            f"(target={targets[reg]}/900), max|C_D4-C_D8|={max_d4_d8_C_diff:.2e}"
        )
        assert pass_mlx == targets[reg] and pass_cpu == targets[reg], (
            f"Old-60 Direct8 regression mismatch in {reg}: MLX={pass_mlx}, CPU64={pass_cpu}, target={targets[reg]}"
        )
    return out


def test_phi_lam_ideal_ring_and_controls(ring: dict, s30_seq: np.ndarray, old30_seq: np.ndarray) -> dict:
    """单元测试 C：验证 phi_lam 理想环单步投影与 λ=0 最大差 < 1e-10，100 步径向收敛，并报告纯 ReLU 对照与 Q4/Ideal 在全序列集上的表现。"""
    M_np = ring["M_np"]
    W_ideal = ring["W_ideal_np"]
    W_q4 = ring["W_q4_np"]
    r_star = float(ring["r_star"])
    radii = [0.8 * r_star, r_star, 1.2 * r_star]

    # 1. CPU float64 单步平面投影误差 & 100 步径向收敛
    ideal_checks = {}
    z_step1_lam0 = {}
    for r_init in radii:
        z_step1_lam0[r_init] = replay_hold_cpu_fp64(
            W_ideal, np.zeros((2, 2)), np.zeros(2), HARMONIC_ANGLES_DEG, ring, lam=0.0, r_init=r_init, steps=1
        )

    for lam in STAGE2_LAMBDAS:
        step1_diffs = {}
        r100_summary = {}
        for r_init in radii:
            z1 = replay_hold_cpu_fp64(
                W_ideal, np.zeros((2, 2)), np.zeros(2), HARMONIC_ANGLES_DEG, ring, lam=lam, r_init=r_init, steps=1
            )
            diff = float(np.max(np.abs(z1 - z_step1_lam0[r_init])))
            assert diff < 1e-10, f"Ideal ring step-1 diff too large at lam={lam}, r={r_init}: {diff}"
            z100 = replay_hold_cpu_fp64(
                W_ideal, np.zeros((2, 2)), np.zeros(2), HARMONIC_ANGLES_DEG, ring, lam=lam, r_init=r_init, steps=T_HOLD
            )
            r100 = np.linalg.norm(z100, axis=-1)
            r_label = f"{r_init / r_star:.1f}r*"
            step1_diffs[r_label] = diff
            r100_summary[r_label] = {
                "init_r": float(r_init),
                "end_r_min": float(np.min(r100)),
                "end_r_max": float(np.max(r100)),
                "closer_to_r_star": bool(np.all(np.abs(r100 - r_star) < abs(r_init - r_star))) if r_init != r_star else True,
            }
            if r_init != r_star:
                assert r100_summary[r_label]["closer_to_r_star"], f"Radial convergence failed at lam={lam}, {r_label}"
        ideal_checks[str(lam)] = {
            "max_step1_proj_diff_vs_lam0_fp64": step1_diffs,
            "radial_100steps_fp64": r100_summary,
        }

    # 2. 纯 ReLU (g=2) 数学对照：验证 0.8r* / 1.2r* 在理想环上保持中性不变
    relu_ctrl = {}
    for r_init in radii:
        rad = np.deg2rad(HARMONIC_ANGLES_DEG)
        X = r_init * (np.cos(rad)[:, None] * M_np[None, :, 0] + np.sin(rad)[:, None] * M_np[None, :, 1])
        for _ in range(T_HOLD):
            X = (1.0 - DT) * X + DT * (np.maximum(X, 0.0) @ W_ideal.T)
        r100 = np.linalg.norm((X @ M_np) / N, axis=-1)
        relu_ctrl[f"{r_init / r_star:.1f}r*"] = {
            "init_r": float(r_init),
            "end_r_mean": float(np.mean(r100)),
            "max_abs_radial_change": float(np.max(np.abs(r100 - r_init))),
        }

    # 3. Ideal 和 Q4-only 在所有 λ 与所有序列集上的完整参照表现
    controls_perf = {}
    C0 = np.zeros((1, 2, 2), dtype=np.float32)
    d0 = np.zeros((1, 2), dtype=np.float32)
    for lam in STAGE2_LAMBDAS:
        controls_perf[str(lam)] = {}
        for name, W_mat in (("Ideal", W_ideal.astype(np.float32)), ("Q4-only", W_q4.astype(np.float32))):
            W_b = W_mat[None, :, :]
            z_tr, _ = run_hold_cd_mlx(W_b, C0, d0, TRAIN_ANGLES_DEG, ring, lam=lam)
            z_te, _ = run_hold_cd_mlx(W_b, C0, d0, TEST_ANGLES_DEG, ring, lam=lam)
            st_tr = score_static_from_z(z_tr, TRAIN_ANGLES_DEG, r_star)
            st_te = score_static_from_z(z_te, TEST_ANGLES_DEG, r_star)
            if lam == 0.0 and name == "Ideal":
                assert float(st_tr["static_max_drift_deg"][0]) < 1e-4
                assert float(st_te["static_max_drift_deg"][0]) < 1e-4

            s30_by_start = {}
            for st_deg in ROTATED_STARTS_DEG:
                dy = evaluate_dynamic_cd_mlx(W_b, C0, d0, s30_seq, st_deg, ring, lam=lam)
                s30_by_start[f"{st_deg:.1f}"] = {
                    "seq_pass_count": int(dy["dyn_seq_pass_count"][0]),
                    "seq_pass_rate": float(dy["dyn_seq_pass_rate"][0]),
                    "hop_acc": float(dy["dyn_hop_acc"][0]),
                    "max_err_deg": float(dy["dyn_max_err_deg"][0]),
                    "min_r_ratio": float(dy["dyn_min_r_ratio"][0]),
                }
            dy_old = evaluate_dynamic_cd_mlx(W_b, C0, d0, old30_seq, DYN_START_BASE_DEG, ring, lam=lam)
            controls_perf[str(lam)][name] = {
                "train_max_drift_deg": float(st_tr["static_max_drift_deg"][0]),
                "test_max_drift_deg": float(st_te["static_max_drift_deg"][0]),
                "test_min_r_ratio": float(st_te["static_min_r_ratio"][0]),
                "static_pass": bool(st_te["static_pass"][0]),
                "S30_by_start_deg": s30_by_start,
                "old30_at_22p5": {
                    "seq_pass_count": int(dy_old["dyn_seq_pass_count"][0]),
                    "seq_pass_rate": float(dy_old["dyn_seq_pass_rate"][0]),
                    "hop_acc": float(dy_old["dyn_hop_acc"][0]),
                    "max_err_deg": float(dy_old["dyn_max_err_deg"][0]),
                },
            }
            print(
                f"[UnitTest C: Control lam={lam:<4} {name:<7}] test_drift={st_te['static_max_drift_deg'][0]:.2e}°, "
                f"S30@22.5={s30_by_start['22.5']['seq_pass_count']}/30 "
                f"(rot={s30_by_start['31.5']['seq_pass_count']}/{s30_by_start['40.5']['seq_pass_count']}/{s30_by_start['49.5']['seq_pass_count']}), "
                f"old30={dy_old['dyn_seq_pass_count'][0]}/30"
            )
    return {
        "phi_lam_ideal_checks": ideal_checks,
        "pure_relu_neutral_radius_control": relu_ctrl,
        "controls_performance": controls_perf,
    }


def test_mlx_vs_cpu_and_estimate_timing(ring: dict, s30_seq: np.ndarray) -> dict:
    """单元测试 D：验证全臂与全 λ 的 MLX/CPU 等价性，并预热计时估算全轮耗时与峰值内存。"""
    ckpt = np.load(V1_2_ROOT / "checkpoints/frozen_params_6400.npz")
    W_old = ckpt["W_hw_strong"]  # [30, 200, 200]
    M_np = ring["M_np"]
    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    X0_k, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, M_np, r_star)
    cos_np, sin_np = np.array(cos_t, dtype=np.float64), np.array(sin_t, dtype=np.float64)

    rng = np.random.Generator(np.random.PCG64(9130001))
    equiv_diffs = {}
    W3 = W_old[:3]
    W3_T = mx.swapaxes(mx.array(W3), -1, -2)

    for lam in STAGE2_LAMBDAS:
        lam_arr = mx.array(float(lam), dtype=mx.float32)
        equiv_diffs[str(lam)] = {}
        for arm in ("B1_sym2", "B1", "B1_sym2+bias", "B1+"):
            D = SPSA_PARAM_DIMS[arm]
            th = rng.normal(0.0, 0.15, size=(3, 2, D)).astype(np.float32)
            C_b, d_b = _theta_eval_to_Cd_mx(arm, mx.array(th))
            l_mx = np.array(
                rollout_cd_spsa_loss(W3_T, C_b, d_b, lam_arr, X0_k, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr),
                dtype=np.float64,
            )
            l_ref = np.zeros((3, 2), dtype=np.float64)
            for m in range(3):
                for p in range(2):
                    C_s, d_s = unpack_spsa_theta_to_Cd_np(arm, th[m, p : p + 1])
                    z = replay_hold_cpu_fp64(W3[m], C_s[0], d_s[0], TRAIN_ANGLES_DEG, ring, lam=lam)
                    r = np.sqrt(z[:, 0] ** 2 + z[:, 1] ** 2 + 1e-12)
                    cd = np.clip((z[:, 0] * cos_np + z[:, 1] * sin_np) / r, -1.0, 1.0)
                    l_ref[m, p] = float(np.mean((1.0 - cd) + 0.5 * ((r - r_star) / r_star) ** 2))
            mdiff = float(np.max(np.abs(l_mx - l_ref)))
            equiv_diffs[str(lam)][arm] = mdiff
            assert mdiff < 1e-4, f"MLX vs CPU64 diff too large for lam={lam}, {arm}: {mdiff}"

    # 预热 + 同步计时（小批量 M=50）
    W50 = np.tile(W_old, (2, 1, 1))[:50]
    W50_T = mx.swapaxes(mx.array(W50), -1, -2)
    C50_p = mx.zeros((50, 4, 2, 2), dtype=mx.float32)
    d50_p = mx.zeros((50, 4, 2), dtype=mx.float32)
    lam_025 = mx.array(0.25, dtype=mx.float32)

    for _ in range(5):
        out = rollout_cd_spsa_loss(W50_T, C50_p, d50_p, lam_025, X0_k, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr)
        mx.eval(out)
    t_spsa = []
    for _ in range(15):
        t0 = time.perf_counter()
        out = rollout_cd_spsa_loss(W50_T, C50_p, d50_p, lam_025, X0_k, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr)
        mx.eval(out)
        t_spsa.append((time.perf_counter() - t0) * 1000.0)
    ms_per_step_M50 = float(np.mean(t_spsa))

    # 动态 S30 验收小批量计时（M=50, 30 序列）
    C50_eval = np.zeros((50, 2, 2), dtype=np.float32)
    d50_eval = np.zeros((50, 2), dtype=np.float32)
    _ = evaluate_dynamic_cd_mlx(W50, C50_eval, d50_eval, s30_seq, DYN_START_BASE_DEG, ring, lam=0.25, batch_size=50)
    t0 = time.perf_counter()
    _ = evaluate_dynamic_cd_mlx(W50, C50_eval, d50_eval, s30_seq, DYN_START_BASE_DEG, ring, lam=0.25, batch_size=50)
    sec_s30_M50 = time.perf_counter() - t0

    # CPU float64 单运行 S30 重放计时
    t0 = time.perf_counter()
    for i in range(5):
        _ = replay_dynamic_cpu_fp64(W50[i], np.zeros((2, 2)), np.zeros(2), s30_seq, DYN_START_BASE_DEG, ring, lam=0.0)
    sec_cpu_s30_per_run = (time.perf_counter() - t0) / 5.0

    # 估算整轮耗时（秒）
    # 训练：Stage1 2000 runs + Stage2 dev 480 runs + Stage2 confirm 3000 runs = 5480 runs (200 steps each)
    est_train_sec = (5480 / 50.0) * 200 * (ms_per_step_M50 / 1000.0)
    # 动态验收：Stage1 clean (4600 runs * 5 sets) + noise (16000 runs * 1 set) + Stage2 (6450 runs * 5 sets) = 71,250 run-sets of 30 seqs
    est_eval_sec = (71250 / 50.0) * sec_s30_M50
    # CPU 重放：约 650 runs
    est_cpu_sec = 650 * sec_cpu_s30_per_run
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

    print(
        f"[UnitTest D: Timing] SPSA M=50 step={ms_per_step_M50:.2f}ms, S30 M=50={sec_s30_M50:.3f}s, "
        f"CPU64 S30/run={sec_cpu_s30_per_run*1000:.1f}ms | Est total: train={est_train_sec:.0f}s, "
        f"eval={est_eval_sec:.0f}s, cpu_replay={est_cpu_sec:.0f}s | RSS={rss_mb:.1f}MB"
    )
    return {
        "mlx_vs_cpu64_max_abs_diff": equiv_diffs,
        "microbench": {
            "spsa_step_M50_ms": round(ms_per_step_M50, 4),
            "s30_eval_M50_sec": round(sec_s30_M50, 4),
            "cpu64_s30_per_run_ms": round(sec_cpu_s30_per_run * 1000.0, 3),
            "current_rss_mb": round(rss_mb, 2),
        },
        "estimated_wall_time_sec": {
            "training_all_5480_runs": round(est_train_sec, 1),
            "dynamic_eval_all_sets": round(est_eval_sec, 1),
            "cpu_fp64_replay_est_650_runs": round(est_cpu_sec, 1),
            "total_estimated_min": round((est_train_sec + est_eval_sec + est_cpu_sec) / 60.0, 2),
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"[v1.3 Step 0] Timestamp UTC: {ts_utc}")

    # 1. 核对 v1.1 与 v1.2 只读原件哈希
    readonly_hashes = compute_readonly_hashes()
    print("[v1.3 Step 0] Verified all 3 required v1.2 SHA-256 hashes + recorded v1.1/v1.2 pre-run hashes.")

    v1_2_spec = json.loads((V1_2_ROOT / "preregistered_spec.json").read_text(encoding="utf-8"))
    v1_2_orig3 = np.array(v1_2_spec["dynamic_sequences"]["orig3_deg"], dtype=np.float64)
    v1_2_new30 = np.array(v1_2_spec["dynamic_sequences"]["new30_deg"], dtype=np.float64)

    # 2. 构建理想环并运行单元测试 A、B
    ring = build_ideal_ring()
    unit_a = test_direct_synthetic()
    print("[UnitTest A: direct() synthetic] PASSED.")
    unit_b = test_v1_2_old60_direct8_regression(ring, v1_2_spec)

    # 3. 生成新主集 S30（按 0.2 节规则接受第一张合格表，绝不按表现筛选）
    s30_seq, s30_draws = generate_s30_sequences(v1_2_orig3, v1_2_new30)
    dir_cov = count_covered_target_directions(s30_seq, ROTATED_STARTS_DEG)
    print(
        f"[v1.3 Step 0] Generated S30 in {s30_draws} draw(s), SHA-256={sha256_array(s30_seq)[:16]}..., "
        f"covered unique target angles across 4 starts = {dir_cov['n_unique_total_across_all_starts']}"
    )

    # 4. 运行单元测试 C（phi_lam 理想环复核与参照表现）和 D（算子等价性与算力估算）
    unit_c = test_phi_lam_ideal_ring_and_controls(ring, s30_seq, v1_2_new30)
    unit_d = test_mlx_vs_cpu_and_estimate_timing(ring, s30_seq)

    # 5. 校验全部 v1.3 源码存在并计算 SHA-256，完成第一次锁定 preregistered_spec.json
    code_hashes = {}
    for fname in V1_3_CODE_FILES:
        fpath = V1_3_ROOT / fname
        assert fpath.exists(), f"Missing v1.3 code file before Lock 1: {fpath}"
        code_hashes[fname] = sha256_file(fpath)

    prereg = {
        "spec_version": "Paper 8 v1.3",
        "lock_stage": "Lock 1 (pre-dev, pre-confirm)",
        "frozen_at_utc": ts_utc,
        "environment": get_env_info(),
        "readonly_input_hashes_before": readonly_hashes,
        "v1_2_required_hashes_verified": V1_2_REQUIRED_HASHES,
        "v1_3_code_sha256": code_hashes,
        "model": {
            "N": N,
            "g_ring": G_RING,
            "dt": DT,
            "T_hold": T_HOLD,
            "T_pulse": T_PULSE,
            "T_settle": T_SETTLE,
            "r_star": float(ring["r_star"]),
            "q4_delta": float(ring["delta_q4"]),
            "A_p_fixed": A_P_FIXED,
            "regimes": REGIMES,
            "train_angles_deg": TRAIN_ANGLES_DEG.tolist(),
            "test_angles_deg": TEST_ANGLES_DEG.tolist(),
            "harmonic_angles_count": K_HARMONIC,
            "phi_lam_formula": "phi_lam(x) = tanh(x) + lam * |tanh(x)|",
            "stage2_lambdas": list(STAGE2_LAMBDAS),
        },
        "rng_specification": {
            "generator": "numpy.random.Generator(PCG64(SeedSequence([9132026, stage, regime, role, chip_id, arm_id, rep])))",
            "seed_root": SEED_ROOT,
            "role_ids": ROLE_IDS,
            "regime_ids": {k: int(v["id"]) for k, v in REGIMES.items()},
            "arm_ids_confirm": ARM_IDS_CONFIRM,
            "arm_ids_dev": ARM_IDS_DEV,
            "spsa_param_dims": SPSA_PARAM_DIMS,
            "stage2_dev_rep_mapping": "rep = grid_idx (0..7) for (a0, c0) in cartesian(STAGE2_DEV_A0_GRID, STAGE2_DEV_C0_GRID), shared across lambdas",
            "stage1_noise_mapping": "stage=1, regime=reg_id, role=5, chip_id=cid, arm_id=1(sigma=1deg)/2(sigma=3deg), rep=0..19; Direct4 shares first 4 noise angles with Direct8",
        },
        "sequences": {
            "alphabet_deg": DYN_STEP_ALPHABET_DEG.tolist(),
            "S30_draws_needed": s30_draws,
            "S30_deg": s30_seq.tolist(),
            "S30_sha256": sha256_array(s30_seq),
            "S30_start_deg": DYN_START_BASE_DEG,
            "rotated_start_offsets_deg": list(ROTATED_START_OFFSETS_DEG),
            "rotated_starts_deg": list(ROTATED_STARTS_DEG),
            "target_direction_coverage": dir_cov,
            "old30_v1_2_sha256": sha256_array(v1_2_new30),
        },
        "stage1_design": {
            "n_chips_per_regime": STAGE1_N_CHIPS,
            "regimes": ["moderate", "strong"],
            "arms": ["B0", "Direct4", "Direct8", "B1_sym2", "B1"],
            "spsa_reps": STAGE1_N_REPS,
            "spsa_budget_steps": list(BUDGET_STEPS),
            "spsa_budget_trajectories": [s * TRAJ_PER_STEP for s in BUDGET_STEPS],
            "spsa_locked_hyperparams": {
                reg: {arm: {"a0": hp[0], "c0": hp[1]} for arm, hp in m.items()}
                for reg, m in STAGE1_SPSA_HP.items()
            },
            "noise_diagnostic": {
                "sigmas_deg": list(STAGE1_NOISE_SIGMAS_DEG),
                "reps_per_chip": STAGE1_NOISE_REPS,
                "first_4_angles_shared_between_D4_D8": True,
                "eval_set": "S30 only",
            },
            "primary_estimand": "Strong regime, S30 (start 22.5 deg): paired chip mean difference Direct8 - B1_sym2(1600 traj, avg over 5 seeds) in percentage points, with 10,000 chip-paired bootstrap percentile 95% CI",
            "precalibration_risk_plan": {
                "risk_score": "RMS of 8-angle residual D + 5*(q*cos(2t) - p*sin(2t)) from clean initial observation",
                "baseline_score": "RMS of raw 8-angle signed drift D",
                "metric": "Spearman correlation with Direct8 S30 failure rate on strong regime (100 chips), difference of correlations with 10,000 chip-paired bootstrap 95% CI, and Top-20 failure capture share (tie-break by ascending chip_id)",
            },
        },
        "stage2_design": {
            "regime": "strong",
            "n_dev_chips": STAGE2_N_DEV,
            "n_confirm_chips": STAGE2_N_CONFIRM,
            "lambdas": list(STAGE2_LAMBDAS),
            "arms": ["B0", "Direct8", "Direct8+bias", "B1_sym2", "B1_sym2+bias", "B1", "B1+"],
            "spsa_arms": ["B1_sym2", "B1_sym2+bias", "B1", "B1+"],
            "spsa_reps": STAGE2_N_REPS,
            "dev_grid": {
                "a0": list(STAGE2_DEV_A0_GRID),
                "c0": list(STAGE2_DEV_C0_GRID),
                "selection_rule": "min across 5 dev chips of equal-weighted average of re-evaluated unperturbed train loss at step 50 and step 200; ties broken by smaller a0 then smaller c0; nonfinite -> inf; no grid expansion",
            },
            "primary_mechanism_contrast": "G_0.25 - G_0 on S30 at 1,600 trajectories, where G_lam = pass_rate(B1_sym2+bias) - pass_rate(B1_sym2) per chip (avg over 5 seeds), with 10,000 chip-paired bootstrap 95% CI",
        },
        "spsa_schedule": {
            "q_dual": SPSA_Q,
            "trajectories_per_step": TRAJ_PER_STEP,
            "alpha": SPSA_ALPHA,
            "gamma": SPSA_GAMMA,
            "A_offset": SPSA_A_OFFSET,
            "max_step_clip": MAX_STEP_CLIP,
        },
        "evaluation_and_exception_rules": {
            "static_pass": f"max_abs_drift < {DRIFT_PASS_DEG} deg and min_r > {MIN_R_RATIO_PASS}*r* and finite",
            "dynamic_hop_pass": f"abs_err < {DRIFT_PASS_DEG} deg and r >= {MIN_DECODABLE_R} and finite",
            "dynamic_seq_pass": "all 5 hops pass",
            "direct_calibration_failure": "if any required angle observation is nonfinite or r < 1e-4 -> cal_failed=True, static_pass=False, dyn_seq_pass=0, continuous metrics NA with denominator reported; B0 preserved",
            "harmonic_wrap_flag_deg": WRAP_BOUNDARY_DEG,
            "harmonic_e2_var_eps_rad2": E2_VAR_EPS_RAD2,
            "cpu_fp64_replay_rule": {
                "stage1_clean_direct_all": "All 2 regimes x 100 chips x {Direct4, Direct8} = 400 runs (static + S30)",
                "fixed_spsa_sample": "Every stage, regime, lambda, SPSA arm, budget at chip_id 0..4 and rep 0 (plus Stage 2 Direct8/Direct8+bias chips 0..4)",
                "near_15deg_boundary": f"All runs with any static angle or S30 hop within +/-{NEAR_BOUNDARY_TOL_DEG} deg of 15.0 deg (dynamic boundary replays full 5-hop sequence for touching sequences)",
            },
        },
        "planned_budget_verification": {
            "stage1_spsa_train": 2 * STAGE1_N_CHIPS * 2 * STAGE1_N_REPS * 6400,
            "stage1_direct_obs": 2 * STAGE1_N_CHIPS * (4 + 8),
            "stage2_dev_spsa_train": STAGE2_N_DEV * 3 * 4 * 8 * 6400,
            "stage2_dev_snap_reeval": STAGE2_N_DEV * 3 * 4 * 8 * 2 * 8,
            "stage2_confirm_spsa_train": STAGE2_N_CONFIRM * 3 * 4 * STAGE2_N_REPS * 6400,
            "stage2_direct_shared_obs": STAGE2_N_CONFIRM * 3 * 8,
            "total_cal_and_dev_static_trajectories": (
                2 * STAGE1_N_CHIPS * 2 * STAGE1_N_REPS * 6400
                + 2 * STAGE1_N_CHIPS * (4 + 8)
                + STAGE2_N_DEV * 3 * 4 * 8 * 6400
                + STAGE2_N_DEV * 3 * 4 * 8 * 2 * 8
                + STAGE2_N_CONFIRM * 3 * 4 * STAGE2_N_REPS * 6400
                + STAGE2_N_CONFIRM * 3 * 8
            ),
        },
        "reproduction_commands": [
            "paper8_mve/.venv/bin/python paper8_mve/v1_3/step0_preregister_and_tests.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_3/step1_dev_lock_stage2.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_3/step2_run_stage1.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_3/step3_run_stage2.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_3/step4_replay_analyze_and_package.py",
        ],
        "stage0_tests": {
            "unit_a_direct_synthetic": unit_a,
            "unit_b_old60_direct8_regression": unit_b,
            "unit_c_phi_lam_and_controls": unit_c,
            "unit_d_equiv_and_timing": unit_d,
        },
    }
    assert prereg["planned_budget_verification"]["total_cal_and_dev_static_trajectories"] == 35083280

    spec_path = V1_3_ROOT / "preregistered_spec.json"
    spec_path.write_text(json.dumps(prereg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[v1.3 Step 0] LOCK 1 COMPLETE -> {spec_path} (SHA-256 = {sha256_file(spec_path)})")


if __name__ == "__main__":
    main()
