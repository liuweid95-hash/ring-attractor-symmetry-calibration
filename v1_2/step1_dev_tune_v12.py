"""Step 1 (v1.2)：在全新 5 块开发芯片（dev chips）上以同等搜索资源为全部 8 个可训练臂选参并锁定。

严格只读取 preregistered_spec.json 中的 dev 芯片种子、dev 随机平面与 dev 网格，绝不触碰 30 块确认芯片。
选参结果锁定写入 paper8_mve/v1_2/dev_locked_hyperparams.json。
"""

from __future__ import annotations

import datetime
import json
import os
import time
from pathlib import Path
from typing import Dict, List

os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np

from core_v12 import (
    ARM_PARAM_COUNTS,
    DEV_A0_GRIDS,
    DEV_C0_GRIDS,
    M_DEV,
    MAIN_MAX_STEP_CLIP,
    REGIMES,
    SEEDS_V12,
    SPSA_A_OFFSET,
    SPSA_ALPHA,
    SPSA_GAMMA,
    SPSA_Q,
    TEST_ANGLES_DEG,
    TRAJ_PER_STEP,
    TRAIN_ANGLES_DEG,
    TRAINABLE_ARMS,
    build_ideal_ring,
    eval_arm_batch_loss,
    evaluate_static_mlx,
    generate_chips_np_and_mx,
    generate_random_plane,
    init_arm_theta_np,
    make_initial_states,
    measure_initial_perturbation_response,
    sha256_file,
)
from spsa_v12 import run_spsa_batch

V1_2_ROOT = Path(__file__).resolve().parent


def evaluate_dev_grid(
    W_dev_np: np.ndarray,
    W_dev_mx: mx.array,
    arm: str,
    ring: dict,
    a0_grid: List[float],
    c0_grid: List[float],
    spsa_seed: int,
    factor_seed: int,
    R_dev_np: np.ndarray | None = None,
) -> dict:
    """将全部 (a0, c0) 组合 × 5 块 dev 芯片打包并行运行 200 步对偶 SPSA。"""
    pairs = [(float(a0), float(c0)) for a0 in a0_grid for c0 in c0_grid]
    G = len(pairs)
    M_total = G * M_DEV

    W_tiled_np = np.tile(W_dev_np, (G, 1, 1))
    W_tiled_mx = mx.array(W_tiled_np)
    W_T = mx.swapaxes(W_tiled_mx, -1, -2)

    th_base = init_arm_theta_np(arm, M_DEV, factor_seed)  # [M_DEV, D]
    D = th_base.shape[1]
    th_tiled = mx.array(np.tile(th_base, (G, 1)))

    a0_vec = np.repeat(np.array([p[0] for p in pairs], dtype=np.float32), M_DEV)
    c0_vec = np.repeat(np.array([p[1] for p in pairs], dtype=np.float32), M_DEV)

    R_batch_mx = None
    if arm == "R_plane":
        assert R_dev_np is not None
        R_batch_mx = mx.array(np.tile(R_dev_np.astype(np.float32)[None, :, :], (M_total, 1, 1)))

    # 每组超参共享相同的 5 块 dev 芯片 Rademacher 扰动序列（配对降低选参方差）
    rng = np.random.Generator(np.random.PCG64(spsa_seed))
    rad_base = rng.choice(
        np.array([-1.0, 1.0], dtype=np.float32), size=(200, M_DEV, SPSA_Q, D)
    )
    rad_all = np.tile(rad_base, (1, G, 1, 1))

    snaps, diag = run_spsa_batch(
        W_tiled_mx,
        arm,
        th_tiled,
        ring,
        a0=a0_vec,
        c0=c0_vec,
        total_steps=200,
        snapshot_steps=(200,),
        rademacher_all=rad_all,
        max_step_clip=MAIN_MAX_STEP_CLIP,
        R_batch=R_batch_mx,
    )
    theta_200 = snaps[200]  # [M_total, D]
    snap_diag = diag["at_snapshot"][200]

    # 在 5 块 dev 芯片上评估终态无扰动训练损失 L_static（唯一选参准则）
    r_star = float(ring["r_star"])
    r_star_arr = mx.array(r_star, dtype=mx.float32)
    X0_train, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    final_loss = eval_arm_batch_loss(
        arm,
        W_T,
        mx.array(theta_200)[:, None, :],
        X0_train,
        ring["M_mx"],
        ring["M_T_mx"],
        cos_t,
        sin_t,
        r_star_arr,
        R_batch=R_batch_mx,
    )[:, 0]
    mx.eval(final_loss)
    final_loss_mat = np.array(final_loss, dtype=np.float64).reshape(G, M_DEV)

    nonfinite_mat = snap_diag["nonfinite_events"].reshape(G, M_DEV)
    clip_steps_mat = snap_diag["clip_steps"].reshape(G, M_DEV)
    max_raw_mat = snap_diag["max_raw_step"].reshape(G, M_DEV)

    # 附带记录 dev 留出角漂移（仅日志观测，不参与选参）
    st_dev = evaluate_static_mlx(
        W_tiled_mx, arm, mx.array(theta_200), ring, TEST_ANGLES_DEG, R_batch=R_batch_mx
    )
    dev_drift_mat = st_dev["static_max_drift_deg"].reshape(G, M_DEV)
    dev_pass_mat = st_dev["static_pass"].reshape(G, M_DEV)

    records = []
    for idx, (a0, c0) in enumerate(pairs):
        lg = final_loss_mat[idx]
        n_bad = int(np.sum(nonfinite_mat[idx])) + int(np.sum(~np.isfinite(lg)))
        n_clip = int(np.sum(clip_steps_mat[idx]))
        mean_l = float(np.mean(lg)) if n_bad == 0 else float("inf")
        records.append(
            {
                "a0": a0,
                "c0": c0,
                "mean_train_loss": mean_l,
                "median_train_loss": float(np.median(lg)) if n_bad == 0 else float("inf"),
                "max_raw_step": float(np.max(max_raw_mat[idx])),
                "clip_steps_total": n_clip,
                "nonfinite_events": n_bad,
                "dev_holdout_med_drift_deg": float(np.median(dev_drift_mat[idx])),
                "dev_holdout_pass_rate": float(np.mean(dev_pass_mat[idx])),
            }
        )

    trajectories_used = G * M_DEV * 200 * TRAJ_PER_STEP
    return {"records": records, "trajectories_used": trajectories_used, "theta0_base": th_base}


def select_best_record(records: List[dict]) -> tuple[dict, List[dict], bool]:
    """按预注册规则选参：优先 zero nonfinite & zero clip 中平均训练损失最小。"""
    strict = [
        r
        for r in records
        if r["nonfinite_events"] == 0 and r["clip_steps_total"] == 0 and np.isfinite(r["mean_train_loss"])
    ]
    used_fallback = False
    pool = strict
    if not pool:
        used_fallback = True
        pool = [r for r in records if r["nonfinite_events"] == 0 and np.isfinite(r["mean_train_loss"])]
    pool.sort(key=lambda r: (r["mean_train_loss"], r["clip_steps_total"], r["a0"], r["c0"]))
    return pool[0], pool[:5], used_fallback


def main() -> None:
    spec_path = V1_2_ROOT / "preregistered_spec.json"
    assert spec_path.exists(), "Run step0_preregister_and_audit_v11.py before dev tuning."
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec_sha = sha256_file(spec_path)

    ring = build_ideal_ring()
    t_all = time.perf_counter()

    selected: Dict[str, Dict[str, dict]] = {}
    details: Dict[str, Dict[str, dict]] = {}
    total_dev_trajectories = 0
    dev_trajectories_by_arm_regime: Dict[str, Dict[str, int]] = {}

    for r_idx, (regime, cfg) in enumerate(REGIMES.items()):
        W_dev_np, W_dev_mx, _ = generate_chips_np_and_mx(
            ring["W_q4_np"], M_DEV, cfg["sigma_rc"], cfg["sigma_off"], SEEDS_V12["dev_chips"][regime]
        )
        R_dev_np = generate_random_plane(SEEDS_V12["r_plane_dev"][regime])
        b0_dev = evaluate_static_mlx(W_dev_mx, "B0", None, ring, TEST_ANGLES_DEG)
        print(
            f"\n=== [v1.2 Dev Tune] Regime: {regime} (M_dev={M_DEV}, seed={SEEDS_V12['dev_chips'][regime]}) ==="
        )
        print(
            f"  B0 dev holdout: med_max_drift={np.median(b0_dev['static_max_drift_deg']):.2f}°, "
            f"pass={np.mean(b0_dev['static_pass'])*100:.0f}%"
        )

        selected[regime] = {}
        details[regime] = {}
        dev_trajectories_by_arm_regime[regime] = {}

        for a_idx, arm in enumerate(TRAINABLE_ARMS):
            t0 = time.perf_counter()
            a0_grid = list(DEV_A0_GRIDS[arm])
            c0_grid = list(DEV_C0_GRIDS[arm])
            spsa_seed = SEEDS_V12["spsa_dev_base"] + r_idx * 1000 + a_idx * 10
            factor_seed = SEEDS_V12["init_factor_dev_base"] + r_idx * 1000 + a_idx * 10

            ev = evaluate_dev_grid(
                W_dev_np,
                W_dev_mx,
                arm,
                ring,
                a0_grid,
                c0_grid,
                spsa_seed=spsa_seed,
                factor_seed=factor_seed,
                R_dev_np=R_dev_np if arm == "R_plane" else None,
            )
            all_records = list(ev["records"])
            traj_arm = ev["trajectories_used"]
            best, top5, used_fb = select_best_record(all_records)

            # 预注册边界扩展规则：仅当最佳无截断候选撞上 a0 边界时，向边界外扩展最多 4 个 3x 步
            extended_a0: List[float] = []
            if best["clip_steps_total"] == 0 and best["a0"] in (a0_grid[0], a0_grid[-1]):
                if best["a0"] == a0_grid[-1]:
                    extended_a0 = [round(a0_grid[-1] * (3.0 ** k), 6) for k in (1, 2, 3, 4)]
                else:
                    extended_a0 = [round(a0_grid[0] / (3.0 ** k), 8) for k in (1, 2, 3, 4)]
                ev_ext = evaluate_dev_grid(
                    W_dev_np,
                    W_dev_mx,
                    arm,
                    ring,
                    extended_a0,
                    c0_grid,
                    spsa_seed=spsa_seed,
                    factor_seed=factor_seed,
                    R_dev_np=R_dev_np if arm == "R_plane" else None,
                )
                all_records.extend(ev_ext["records"])
                traj_arm += ev_ext["trajectories_used"]
                best, top5, used_fb = select_best_record(all_records)

            full_a0_vals = sorted(set(a0_grid + extended_a0))
            hit_a0_bound = best["a0"] in (full_a0_vals[0], full_a0_vals[-1])
            hit_c0_bound = best["c0"] in (c0_grid[0], c0_grid[-1])

            # 测量初始扰动引起的输出变化（同时在 c_ref=0.05 与选定 c0 下）
            R_dev_b = (
                np.tile(R_dev_np[None, :, :], (M_DEV, 1, 1)) if arm == "R_plane" else None
            )
            init_resp_ref = measure_initial_perturbation_response(
                W_dev_np, arm, ev["theta0_base"], ring, c_val=0.05, R_batch_np=R_dev_b
            )
            init_resp_sel = measure_initial_perturbation_response(
                W_dev_np, arm, ev["theta0_base"], ring, c_val=best["c0"], R_batch_np=R_dev_b
            )

            dt_s = time.perf_counter() - t0
            total_dev_trajectories += traj_arm
            dev_trajectories_by_arm_regime[regime][arm] = traj_arm

            sel_entry = {
                "a0": best["a0"],
                "c0": best["c0"],
                "a_step1": round(best["a0"] / ((1.0 + SPSA_A_OFFSET) ** SPSA_ALPHA), 6),
                "a_step200": round(best["a0"] / ((200.0 + SPSA_A_OFFSET) ** SPSA_ALPHA), 6),
                "c_step1": round(best["c0"], 6),
                "c_step200": round(best["c0"] / (200.0 ** SPSA_GAMMA), 6),
                "dev_mean_train_loss": best["mean_train_loss"],
                "dev_holdout_med_drift_deg": best["dev_holdout_med_drift_deg"],
                "dev_holdout_pass_rate": best["dev_holdout_pass_rate"],
                "dev_max_raw_step": best["max_raw_step"],
                "dev_clip_steps_total": best["clip_steps_total"],
                "dev_nonfinite_events": best["nonfinite_events"],
                "used_clip_fallback": used_fb,
                "boundary_extension_a0": extended_a0,
                "hit_a0_boundary_final": hit_a0_bound,
                "hit_c0_boundary_final": hit_c0_bound,
                "initial_perturbation_response_c0p05": init_resp_ref,
                "initial_perturbation_response_selected_c0": init_resp_sel,
                "dev_tuning_elapsed_sec": round(dt_s, 3),
                "dev_trajectories_used": traj_arm,
            }
            selected[regime][arm] = sel_entry
            details[regime][arm] = {
                "top5": top5,
                "n_grid_points_evaluated": len(all_records),
                "n_nonfinite_candidates": int(sum(1 for r in all_records if r["nonfinite_events"] > 0)),
                "n_clipped_candidates": int(sum(1 for r in all_records if r["clip_steps_total"] > 0)),
            }

            print(
                f"  [{arm:<10}] ({dt_s:5.1f}s) a0={best['a0']:<8} c0={best['c0']:<5} | "
                f"L={best['mean_train_loss']:.5f}, holdout={best['dev_holdout_med_drift_deg']:5.2f}° "
                f"({best['dev_holdout_pass_rate']*100:3.0f}%), max_raw={best['max_raw_step']:.3f}, "
                f"clips={best['clip_steps_total']}, ext={bool(extended_a0)}, "
                f"bound=(a0:{hit_a0_bound},c0:{hit_c0_bound})"
            )

    out_payload = {
        "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "preregistered_spec_sha256": spec_sha,
        "total_dev_tuning_elapsed_sec": round(time.perf_counter() - t_all, 3),
        "total_dev_trajectories": total_dev_trajectories,
        "dev_trajectories_by_arm_regime": dev_trajectories_by_arm_regime,
        "selected": selected,
        "grid_diagnostics": details,
    }
    out_path = V1_2_ROOT / "dev_locked_hyperparams.json"
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[v1.2 Step 1] Locked dev hyperparams -> {out_path} (SHA-256 = {sha256_file(out_path)})")
    print(f"[v1.2 Step 1] Total dev trajectories = {total_dev_trajectories:,}, elapsed = {out_payload['total_dev_tuning_elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
