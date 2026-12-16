"""Paper 8 v1.4 第 0 阶段：只读校验 v1.1/v1.2/v1.3 原件哈希、单元测试（含 Direct8_iter2、
跨尺度 N=100..1000 理想环与全臂等价性）、小批量含 N=1000 算力估算，并完成第一次锁定 preregistered_spec.json。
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

from core_v14 import (
    A_P_FIXED,
    ALL_ARMS,
    ARM_BASE_IDS,
    DRIFT_PASS_DEG,
    DT,
    DYN_START_DEG,
    E2_VAR_EPS_RAD2,
    FREE_RANK2_CLIP_RMS,
    G_RING,
    K_HARMONIC,
    K_TEST,
    K_TRAIN,
    MAX_STEP_CLIP_ELEM,
    MIN_DECODABLE_R,
    MIN_R_RATIO_PASS,
    NEAR_BOUNDARY_TOL_DEG,
    ROLE_IDS,
    SEED_ROOT,
    SIGMA_OFF_STRONG,
    SIGMA_RC_STRONG,
    SPSA_A_OFFSET,
    SPSA_ALPHA,
    SPSA_ARMS,
    SPSA_GAMMA,
    SPSA_Q,
    STAGE1_BUDGET_STEPS,
    STAGE1_G_BULKS,
    STAGE1_N,
    STAGE1_N_CONFIRM,
    STAGE1_N_DEV,
    STAGE1_N_REPS,
    STAGE1_TRACK_IDS,
    STAGE1_TRACKS,
    STAGE2_BUDGET_STEPS,
    STAGE2_LIGHT_G_BULK,
    STAGE2_LIGHT_N_CONFIRM,
    STAGE2_N_CONFIRM,
    STAGE2_N_DEV,
    STAGE2_N_LIST,
    STAGE2_N_REPS,
    T_HOLD,
    T_PULSE,
    T_SETTLE,
    TEST_ANGLES_DEG,
    TRAJ_PER_STEP,
    TRAIN_ANGLES_DEG,
    WRAP_BOUNDARY_DEG,
    build_ideal_ring_N,
    evaluate_dynamic_arm_mlx,
    get_arm_dim,
    get_compiled_spsa_loss,
    get_dev_grid,
    make_initial_states,
    replay_hold_cpu_fp64,
    run_direct8_and_iter2_mlx,
    run_hold_arm_mlx,
    score_static_from_z,
    sha256_array,
    sha256_file,
)

V1_4_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = V1_4_ROOT.parent
V1_2_ROOT = PROJECT_ROOT / "v1_2"
V1_3_ROOT = PROJECT_ROOT / "v1_3"
RESULTS_DIR = V1_4_ROOT / "results"

READONLY_FILES = {
    "v1_1": [
        "core.py",
        "spsa.py",
        "run_experiment.py",
        "results/benchmark_timing.json",
        "results/paired_chips.csv",
        "results/summary_report.json",
    ],
    "v1_2": [
        "preregistered_spec.json",
        "dev_locked_hyperparams.json",
        "results/summary_report.json",
        "results/Paper8_MVE_v1_2_Report.md",
    ],
    "v1_3": [
        "preregistered_spec.json",
        "dev_lock.json",
        "manifest.sha256",
        "results/summary.json",
        "results/GPT_Paper8_v1_3_Report.md",
    ],
}

V1_4_CODE_FILES = [
    "core_v14.py",
    "spsa_v14.py",
    "step0_preregister_and_tests_v14.py",
    "step1_dev_lock_v14.py",
    "step2_run_stage1_b1.py",
    "step3_run_stage2_b2.py",
    "step4_replay_analyze_and_report_v14.py",
]


def get_env_info() -> dict:
    def _sysctl(k: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", k], text=True).strip()
        except Exception:
            return "unknown"

    mem_s = _sysctl("hw.memsize")
    mem_gb = round(int(mem_s) / (1024 ** 3), 2) if mem_s.isdigit() else None
    return {
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "memory_gb": mem_gb,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "mlx_version": mx.__version__,
        "matplotlib_version": matplotlib.__version__,
        "mlx_default_device": str(mx.default_device()),
        "mlx_enable_tf32": os.environ.get("MLX_ENABLE_TF32", "unset"),
        "dtype": "float32",
    }


def compute_readonly_hashes() -> dict:
    roots = {"v1_1": PROJECT_ROOT, "v1_2": V1_2_ROOT, "v1_3": V1_3_ROOT}
    out = {}
    for ver, rels in READONLY_FILES.items():
        out[ver] = {}
        for rel in rels:
            p = roots[ver] / rel
            assert p.exists(), f"Missing readonly file {ver}/{rel}"
            out[ver][rel] = sha256_file(p)
    return out


def test_direct8_iter2_strong_pinning(ring200: dict) -> dict:
    """单元测试 A：构造大二阶各向异性网络（强钉扎非线性区），验证 Direct8_iter2 显著降低残差漂移。"""
    M = ring200["M_np"]
    C_true = np.array([[0.18, -0.10], [-0.10, -0.18]], dtype=np.float64)
    W_dist = (ring200["W_ideal_np"] + (1.0 / 200.0) * (M @ C_true @ M.T)).astype(np.float32)[None, :, :]
    res = run_direct8_and_iter2_mlx(W_dist, ring200, batch_size=1)
    assert not res["fail_Direct8"][0] and not res["fail_Direct8_iter2"][0]

    z0, _ = run_hold_arm_mlx(W_dist, "B0", None, TEST_ANGLES_DEG, ring200, batch_size=1)
    z1, _ = run_hold_arm_mlx(W_dist, "Direct8", res["pq_Direct8"], TEST_ANGLES_DEG, ring200, batch_size=1)
    z2, _ = run_hold_arm_mlx(W_dist, "Direct8_iter2", res["pq_Direct8_iter2"], TEST_ANGLES_DEG, ring200, batch_size=1)
    d0 = float(score_static_from_z(z0, TEST_ANGLES_DEG, float(ring200["r_star"]))["static_max_drift_deg"][0])
    d1 = float(score_static_from_z(z1, TEST_ANGLES_DEG, float(ring200["r_star"]))["static_max_drift_deg"][0])
    d2 = float(score_static_from_z(z2, TEST_ANGLES_DEG, float(ring200["r_star"]))["static_max_drift_deg"][0])
    assert d1 < d0 and d2 < d1 and d2 < 1.0, f"Direct8_iter2 failed convergence test: B0={d0}, D8={d1}, D8_iter2={d2}"
    print(f"[UnitTest A: Direct8_iter2 nonlinear pinning] B0={d0:.2f}° -> Direct8={d1:.2f}° -> Direct8_iter2={d2:.3f}° (PASSED)")
    return {"B0_drift_deg": d0, "Direct8_drift_deg": d1, "Direct8_iter2_drift_deg": d2}


def test_multiscale_rings_and_arm_equivalence(s30_seq: np.ndarray) -> dict:
    """单元测试 B/C：独立复核 N∈{100,200,300,1000} 的 r*(N)、Ideal/Q4-only 基线与全臂 MLX vs CPU64 等价性。"""
    rng = np.random.Generator(np.random.PCG64(9140001))
    per_N = {}
    for N_val in STAGE2_N_LIST:
        ring = build_ideal_ring_N(N_val)
        r_star = float(ring["r_star"])
        controls = {}
        for cname, W_mat in (("Ideal", ring["W_ideal_np"]), ("Q4-only", ring["W_q4_np"])):
            W_b = W_mat.astype(np.float32)[None, :, :]
            z_tr, _ = run_hold_arm_mlx(W_b, "B0", None, TRAIN_ANGLES_DEG, ring, batch_size=1)
            z_te, _ = run_hold_arm_mlx(W_b, "B0", None, TEST_ANGLES_DEG, ring, batch_size=1)
            st_tr = score_static_from_z(z_tr, TRAIN_ANGLES_DEG, r_star)
            st_te = score_static_from_z(z_te, TEST_ANGLES_DEG, r_star)
            dy = evaluate_dynamic_arm_mlx(W_b, "B0", None, s30_seq, ring, batch_size=1)
            if cname == "Ideal":
                assert float(st_tr["static_max_drift_deg"][0]) < 1e-4
                assert float(st_te["static_max_drift_deg"][0]) < 1e-4
            controls[cname] = {
                "train_max_drift_deg": float(st_tr["static_max_drift_deg"][0]),
                "test_max_drift_deg": float(st_te["static_max_drift_deg"][0]),
                "test_min_r_ratio": float(st_te["static_min_r_ratio"][0]),
                "static_pass": bool(st_te["static_pass"][0]),
                "S30_pass_count": int(dy["dyn_seq_pass_count"][0]),
                "S30_max_err_deg": float(dy["dyn_max_err_deg"][0]),
            }

        # 全臂（B1_sym2, B2, Free_rank2）MLX vs CPU64 损失等价性单测
        W_probe = (ring["W_q4_np"] + (0.2 / np.sqrt(N_val)) * rng.standard_normal((N_val, N_val))).astype(np.float32)[None, :, :]
        W_T = mx.swapaxes(mx.array(W_probe), -1, -2)
        X0_k, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
        cos_np, sin_np = np.array(cos_t, dtype=np.float64), np.array(sin_t, dtype=np.float64)
        r_star_arr = mx.array(r_star, dtype=mx.float32)

        equiv = {}
        for arm in SPSA_ARMS:
            D = get_arm_dim(arm, N_val)
            scale = 0.2 if arm == "B1_sym2" else 0.08
            th = rng.normal(0.0, scale, size=(1, 2, D)).astype(np.float32)
            l_mx = np.array(
                get_compiled_spsa_loss(arm, N_val)(W_T, mx.array(th), X0_k, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr),
                dtype=np.float64,
            )
            l_ref = np.zeros((1, 2), dtype=np.float64)
            for p in range(2):
                z_cpu = replay_hold_cpu_fp64(W_probe[0], arm, th[0, p], TRAIN_ANGLES_DEG, ring)
                r = np.sqrt(z_cpu[:, 0] ** 2 + z_cpu[:, 1] ** 2 + 1e-12)
                cd = np.clip((z_cpu[:, 0] * cos_np + z_cpu[:, 1] * sin_np) / r, -1.0, 1.0)
                l_ref[0, p] = float(np.mean((1.0 - cd) + 0.5 * ((r - r_star) / r_star) ** 2))
            diff = float(np.max(np.abs(l_mx - l_ref)))
            equiv[arm] = diff
            assert diff < 1e-4, f"Equivalence mismatch at N={N_val}, {arm}: {diff}"

        per_N[str(N_val)] = {
            "r_star": r_star,
            "q4_delta": float(ring["delta_q4"]),
            "controls": controls,
            "arm_equiv_max_abs_diff_vs_fp64": equiv,
        }
        print(
            f"[UnitTest B/C: N={N_val:<4}] r*={r_star:.10f}, Ideal S30={controls['Ideal']['S30_pass_count']}/30, "
            f"Q4 S30={controls['Q4-only']['S30_pass_count']}/30 (r_ratio={controls['Q4-only']['test_min_r_ratio']:.4f}), "
            f"equiv_max={max(equiv.values()):.2e}"
        )
    return per_N


def benchmark_timing_v14() -> dict:
    """单元测试 D：预热并同步计时（N=200 batch=50 与 N=1000 batch=10），估算整轮耗时与峰值内存。"""
    bench = {}
    for N_val, bs in ((200, 50), (1000, 10)):
        ring = build_ideal_ring_N(N_val)
        W_b = np.tile(ring["W_q4_np"].astype(np.float32)[None, :, :], (bs, 1, 1))
        W_T = mx.swapaxes(mx.array(W_b), -1, -2)
        X0_k, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], float(ring["r_star"]))
        r_star_arr = mx.array(float(ring["r_star"]), dtype=mx.float32)

        per_arm_ms = {}
        for arm in SPSA_ARMS:
            D = get_arm_dim(arm, N_val)
            th_eval = mx.zeros((bs, 4, D), dtype=mx.float32)
            fn = get_compiled_spsa_loss(arm, N_val)
            for _ in range(3):
                out = fn(W_T, th_eval, X0_k, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr)
                mx.eval(out)
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                out = fn(W_T, th_eval, X0_k, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_star_arr)
                mx.eval(out)
                ts.append((time.perf_counter() - t0) * 1000.0)
            per_arm_ms[arm] = round(float(np.mean(ts)), 3)
        bench[f"N={N_val}_batch={bs}"] = per_arm_ms

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    print(f"[UnitTest D: Timing] {bench} | RSS={rss_mb:.1f}MB")
    return {"single_spsa_step_ms": bench, "rss_mb": round(rss_mb, 2)}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"[v1.4 Step 0] Timestamp UTC: {ts_utc}")

    readonly_before = compute_readonly_hashes()
    print("[v1.4 Step 0] Recorded readonly SHA-256 hashes for v1.1, v1.2, and v1.3.")

    # 只读复用 v1.3 已冻结的 S30 序列
    v1_3_spec = json.loads((V1_3_ROOT / "preregistered_spec.json").read_text(encoding="utf-8"))
    s30_seq = np.array(v1_3_spec["sequences"]["S30_deg"], dtype=np.float64)
    s30_sha = sha256_array(s30_seq)
    assert s30_sha == v1_3_spec["sequences"]["S30_sha256"]
    print(f"[v1.4 Step 0] Reused frozen v1.3 S30 sequences (SHA-256={s30_sha[:16]}...).")

    ring200 = build_ideal_ring_N(200)
    unit_a = test_direct8_iter2_strong_pinning(ring200)
    unit_bc = test_multiscale_rings_and_arm_equivalence(s30_seq)
    unit_d = benchmark_timing_v14()

    # 记录全部 v1.4 源码 SHA-256，完成第一次锁定 preregistered_spec.json
    code_hashes = {}
    for fname in V1_4_CODE_FILES:
        fpath = V1_4_ROOT / fname
        assert fpath.exists(), f"Missing v1.4 code file before Lock 1: {fpath}"
        code_hashes[fname] = sha256_file(fpath)

    dev_grids_doc = {
        f"N={N_val}": {
            arm: {"a0": list(get_dev_grid(arm, N_val)[0]), "c0": list(get_dev_grid(arm, N_val)[1])}
            for arm in SPSA_ARMS
        }
        for N_val in STAGE2_N_LIST
    }

    prereg = {
        "spec_version": "Paper 8 v1.4",
        "lock_stage": "Lock 1 (pre-dev, pre-confirm)",
        "frozen_at_utc": ts_utc,
        "environment": get_env_info(),
        "readonly_hashes_before": readonly_before,
        "v1_4_code_sha256": code_hashes,
        "model": {
            "activation": "tanh",
            "g_ring": G_RING,
            "dt": DT,
            "T_hold": T_HOLD,
            "T_pulse": T_PULSE,
            "T_settle": T_SETTLE,
            "A_p_fixed": A_P_FIXED,
            "strong_rowcol_params": {"sigma_rc": SIGMA_RC_STRONG, "sigma_off": SIGMA_OFF_STRONG},
            "train_angles_deg": TRAIN_ANGLES_DEG.tolist(),
            "test_angles_deg": TEST_ANGLES_DEG.tolist(),
            "harmonic_angles_count": K_HARMONIC,
            "S30_reused_from": "v1_3/preregistered_spec.json",
            "S30_sha256": s30_sha,
            "S30_start_deg": DYN_START_DEG,
            "S30_deg": s30_seq.tolist(),
        },
        "rng_specification": {
            "generator": "numpy.random.Generator(PCG64(SeedSequence([9142026, stage, track_or_N, role, chip_id, arm_id, rep])))",
            "seed_root": SEED_ROOT,
            "role_ids": ROLE_IDS,
            "stage1_track_ids": STAGE1_TRACK_IDS,
            "arm_base_ids": ARM_BASE_IDS,
            "arm_id_encoding": "confirm SPSA/init_V: g_idx*10 + arm_base (Stage 1) or arm_base (Stage 2); dev SPSA/init_V: 100 + confirm_arm_id",
            "bootstrap_consistency_fix": "Single global 10,000 x M index draw per sample size M using SeedSequence([9142026, 0, M, 6, 0, 0, 0]), reused identically across summary.json, report tables, and figures",
        },
        "stage1_b1_design": {
            "N": STAGE1_N,
            "tracks": list(STAGE1_TRACKS),
            "g_bulks": list(STAGE1_G_BULKS),
            "n_dev_chips": STAGE1_N_DEV,
            "n_confirm_chips": STAGE1_N_CONFIRM,
            "shared_Z_across_tracks_and_g_bulk": True,
            "arms": list(ALL_ARMS),
            "spsa_reps": STAGE1_N_REPS,
            "spsa_budget_steps": list(STAGE1_BUDGET_STEPS),
            "spsa_budget_trajectories": [s * TRAJ_PER_STEP for s in STAGE1_BUDGET_STEPS],
        },
        "stage2_b2_design": {
            "N_list": list(STAGE2_N_LIST),
            "main_track": "Strong RowCol, g_bulk=0.0",
            "n_dev_chips_per_N": STAGE2_N_DEV,
            "n_confirm_chips_per_N": STAGE2_N_CONFIRM,
            "arms": list(ALL_ARMS),
            "spsa_reps": STAGE2_N_REPS,
            "spsa_budget_steps": list(STAGE2_BUDGET_STEPS),
            "spsa_budget_trajectories": [s * TRAJ_PER_STEP for s in STAGE2_BUDGET_STEPS],
            "light_non_self_averaging_control": {
                "stage_id": 3,
                "track": f"Strong RowCol + g_bulk={STAGE2_LIGHT_G_BULK}",
                "n_confirm_chips_per_N": STAGE2_LIGHT_N_CONFIRM,
                "arms": ["B0", "Direct8", "Direct8_iter2"],
            },
        },
        "spsa_and_dev_rules": {
            "q_dual": SPSA_Q,
            "trajectories_per_step": TRAJ_PER_STEP,
            "alpha": SPSA_ALPHA,
            "gamma": SPSA_GAMMA,
            "A_offset": SPSA_A_OFFSET,
            "elem_max_step_clip": MAX_STEP_CLIP_ELEM,
            "free_rank2_scale_aware_clip_rms": FREE_RANK2_CLIP_RMS,
            "dev_8point_grids": dev_grids_doc,
            "dev_selection_rule": "min across 5 dev chips of equal-weighted average of re-evaluated unperturbed train loss at step 50 and step 200; ties broken by smaller a0 then smaller c0; nonfinite -> inf; no grid expansion",
        },
        "evaluation_and_replay_rules": {
            "static_pass": f"max_abs_drift < {DRIFT_PASS_DEG} deg and min_r > {MIN_R_RATIO_PASS}*r* and finite",
            "dynamic_hop_pass": f"abs_err < {DRIFT_PASS_DEG} deg and r >= {MIN_DECODABLE_R} and finite",
            "direct8_iter2_rule": "Round 1 on W -> C1; Round 2 on W + M C1 M^T / N -> dC2; final C = C1 + dC2; any undecodable/nonfinite observation in either round -> cal_failed=True",
            "harmonic_wrap_flag_deg": WRAP_BOUNDARY_DEG,
            "harmonic_e2_var_eps_rad2": E2_VAR_EPS_RAD2,
            "bulk_spectral_radius_def": "max|eig((I - P_M) W (I - P_M))| where P_M = M M^T / N",
            "cpu_fp64_replay_rule": {
                "stage1": "All Direct8/Direct8_iter2 clean runs (600) + fixed chip 0..2 rep 0 across all (track, g_bulk, SPSA arm, budget) + all runs within +/-0.05 deg of 15 deg threshold",
                "stage2": "N in {100,200,300}: all Direct8/Direct8_iter2 + fixed chip 0..2 rep 0 across SPSA arms/budgets; N=1000: first 3 chips across Direct8/Direct8_iter2 and fixed SPSA sample",
            },
        },
        "reproduction_commands": [
            "paper8_mve/.venv/bin/python paper8_mve/v1_4/step0_preregister_and_tests_v14.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_4/step1_dev_lock_v14.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_4/step2_run_stage1_b1.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_4/step3_run_stage2_b2.py",
            "paper8_mve/.venv/bin/python paper8_mve/v1_4/step4_replay_analyze_and_report_v14.py",
        ],
        "stage0_tests": {
            "unit_a_direct8_iter2": unit_a,
            "unit_bc_multiscale_rings_and_equiv": unit_bc,
            "unit_d_timing": unit_d,
        },
    }

    spec_path = V1_4_ROOT / "preregistered_spec.json"
    spec_path.write_text(json.dumps(prereg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[v1.4 Step 0] LOCK 1 COMPLETE -> {spec_path} (SHA-256 = {sha256_file(spec_path)})")


if __name__ == "__main__":
    main()
