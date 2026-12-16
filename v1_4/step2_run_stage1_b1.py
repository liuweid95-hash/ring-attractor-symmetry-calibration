"""Paper 8 v1.4 阶段 1（Step B1）：满秩突触底噪边界（N=200, tanh）。

双轨归因：1A_Q4_Bulk 与 1B_StrongRowCol_Bulk，g_bulk ∈ {0.0, 0.2, 0.5, 0.8, 1.1}，
跨轨道与跨 g_bulk 共用 30 块全新确认芯片的 Z 矩阵。
6 臂严格配对：B0, Direct8, Direct8_iter2, B1_sym2, B2, Free_rank2（SPSA 5 种子，1600/6400 快照）。
支持按 (track, g_bulk, arm) 检查点断点续跑。
"""

from __future__ import annotations

import datetime
import json
import os
import resource
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import numpy as np

from core_v14 import (
    ARM_BASE_IDS,
    HARMONIC_ANGLES_DEG,
    K_HARMONIC,
    K_TEST,
    N_S30_SEQUENCES,
    SPSA_ARMS,
    STAGE1_BUDGET_STEPS,
    STAGE1_G_BULKS,
    STAGE1_N,
    STAGE1_N_CONFIRM,
    STAGE1_N_REPS,
    STAGE1_TRACK_IDS,
    STAGE1_TRACKS,
    TEST_ANGLES_DEG,
    TRAJ_PER_STEP,
    build_ideal_ring_N,
    combine_bulk_weights,
    compute_bulk_spectral_radius,
    evaluate_dynamic_arm_mlx,
    generate_bulk_Z_fp64,
    generate_rowcol_chips_fp64,
    get_arm_dim,
    init_spsa_theta_for_runs,
    run_direct8_and_iter2_mlx,
    run_hold_arm_mlx,
    score_harmonics_from_z,
    score_static_from_z,
    sha256_file,
)
from spsa_v14 import generate_rademacher_for_runs, run_spsa_chunked_v14

V1_4_ROOT = Path(__file__).resolve().parent
CKPT_DIR = V1_4_ROOT / "checkpoints"
RESULTS_DIR = V1_4_ROOT / "results"


def verify_double_lock_v14() -> Tuple[dict, dict]:
    spec_path = V1_4_ROOT / "preregistered_spec.json"
    dev_path = V1_4_ROOT / "dev_lock.json"
    assert spec_path.exists(), "Missing Lock 1: preregistered_spec.json"
    assert dev_path.exists(), "Missing Lock 2: dev_lock.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    assert dev["preregistered_spec_sha256"] == sha256_file(spec_path), "dev_lock mismatch with preregistered_spec!"
    for fname, exp_h in spec["v1_4_code_sha256"].items():
        assert sha256_file(V1_4_ROOT / fname) == exp_h, f"Code changed after Lock 1: {fname}"
    return spec, dev


def eval_arm_bundle(
    *,
    stage: int,
    track: str,
    N_val: int,
    g_bulk: float,
    arm: str,
    budget: int,
    W_runs: np.ndarray,
    param_runs: np.ndarray | None,
    chip_ids: List[int],
    reps: List[int],
    ring: dict,
    s30_seq: np.ndarray,
    rho_bulk_by_chip: np.ndarray | None = None,
    spsa_diag: Dict[str, np.ndarray] | None = None,
    cal_failed_mask: np.ndarray | None = None,
    batch_size_hold: int = 150,
    batch_size_dyn: int = 100,
    compute_harmonics: bool = True,
) -> Tuple[List[dict], List[dict], dict]:
    """统一执行静态、S30 与（可选）64 角谐波+斜率+离平面度验收。"""
    n_runs = W_runs.shape[0]
    r_star = float(ring["r_star"])

    z_st, _ = run_hold_arm_mlx(W_runs, arm, param_runs, TEST_ANGLES_DEG, ring, batch_size=batch_size_hold)
    st = score_static_from_z(z_st, TEST_ANGLES_DEG, r_star)
    dy = evaluate_dynamic_arm_mlx(W_runs, arm, param_runs, s30_seq, ring, batch_size=batch_size_dyn)

    hm = None
    hm_extra = None
    if compute_harmonics:
        z_hm, hm_extra = run_hold_arm_mlx(
            W_runs, arm, param_runs, HARMONIC_ANGLES_DEG, ring, batch_size=batch_size_hold, return_state_stats=True
        )
        hm = score_harmonics_from_z(z_hm, r_star)

    run_rows: List[dict] = []
    harm_rows: List[dict] = []
    for i in range(n_runs):
        cid = chip_ids[i]
        rep = reps[i]
        c_fail = False if cal_failed_mask is None else bool(cal_failed_mask[i])
        near_seqs = [int(s) for s in np.where(dy["dyn_near_15deg_seq_mask"][i])[0]] if not c_fail else []

        def _f(val: float) -> float:
            return float("nan") if c_fail else float(val)

        run_rows.append(
            {
                "stage": stage,
                "track": track,
                "N": N_val,
                "g_bulk": g_bulk,
                "chip_id": cid,
                "arm": arm,
                "budget": budget,
                "rep": rep,
                "cal_failed": c_fail,
                "static_pass": False if c_fail else bool(st["static_pass"][i]),
                "static_max_drift_deg": _f(st["static_max_drift_deg"][i]),
                "static_mean_drift_deg": _f(st["static_mean_drift_deg"][i]),
                "static_min_r_ratio": _f(st["static_min_r_ratio"][i]),
                "static_near_15deg": False if c_fail else bool(st["static_near_15deg"][i]),
                "S30_seq_pass_count": 0 if c_fail else int(dy["dyn_seq_pass_count"][i]),
                "S30_seq_pass_rate": 0.0 if c_fail else float(dy["dyn_seq_pass_rate"][i]),
                "S30_hop_pass_count": 0 if c_fail else int(dy["dyn_hop_pass_count"][i]),
                "S30_hop_acc": 0.0 if c_fail else float(dy["dyn_hop_acc"][i]),
                "S30_max_err_deg": _f(dy["dyn_max_err_deg"][i]),
                "S30_min_r_ratio": _f(dy["dyn_min_r_ratio"][i]),
                "S30_near_15deg_seqs": ";".join(str(x) for x in near_seqs),
                "spsa_max_raw_step": 0.0 if spsa_diag is None else float(spsa_diag["max_raw_step"][i]),
                "spsa_clip_steps": 0 if spsa_diag is None else int(spsa_diag["clip_steps"][i]),
                "spsa_nonfinite_events": 0 if spsa_diag is None else int(spsa_diag["nonfinite_events"][i]),
                "any_eval_nonfinite": bool(st["static_any_nonfinite"][i] or dy["dyn_any_nonfinite"][i]),
            }
        )

        if compute_harmonics:
            rho_b = float(rho_bulk_by_chip[cid]) if rho_bulk_by_chip is not None else float("nan")
            rms_tp = _f(hm_extra["rms_tanh_prime"][i])
            rho_eff = rho_b * rms_tp if (np.isfinite(rho_b) and np.isfinite(rms_tp)) else float("nan")
            harm_rows.append(
                {
                    "stage": stage,
                    "track": track,
                    "N": N_val,
                    "g_bulk": g_bulk,
                    "chip_id": cid,
                    "arm": arm,
                    "budget": budget,
                    "rep": rep,
                    "cal_failed": c_fail,
                    "mean_drift_signed_deg": _f(hm["mean_drift_signed_deg"][i]),
                    "A1_deg": _f(hm["A1_deg"][i]),
                    "A2_deg": _f(hm["A2_deg"][i]),
                    "A3_deg": _f(hm["A3_deg"][i]),
                    "A4_deg": _f(hm["A4_deg"][i]),
                    "E2": _f(hm["E2"][i]) if hm["e2_defined"][i] else float("nan"),
                    "e2_defined": False if c_fail else bool(hm["e2_defined"][i]),
                    "min_r_ratio_64": _f(hm["min_r_ratio_64"][i]),
                    "off_plane_rms_ratio": _f(hm_extra["off_plane_rms_ratio"][i]),
                    "mean_tanh_prime": _f(hm_extra["mean_tanh_prime"][i]),
                    "rms_tanh_prime": rms_tp,
                    "rho_bulk": rho_b,
                    "rho_eff_local": rho_eff,
                    "undecodable_or_nonfinite": True if c_fail else bool(hm["undecodable_or_nonfinite"][i]),
                    "near_wrap_boundary": False if c_fail else bool(hm["near_wrap_boundary"][i]),
                    "harmonic_valid": False if c_fail else bool(hm["harmonic_valid"][i]),
                }
            )

    eval_cost = {
        "static_trajs": n_runs * K_TEST,
        "dyn_seqs": n_runs * N_S30_SEQUENCES,
        "harm_trajs": (n_runs * K_HARMONIC) if compute_harmonics else 0,
    }
    return run_rows, harm_rows, eval_cost


def main() -> None:
    t_start = time.perf_counter()
    spec, dev = verify_double_lock_v14()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ring = build_ideal_ring_N(STAGE1_N)
    s30_seq = np.array(spec["model"]["S30_deg"], dtype=np.float64)

    # 共用 30 块确认 Z 与 30 块 Strong RowCol 底层权重
    Z_conf = generate_bulk_Z_fp64(STAGE1_N, stage=1, track_or_N=0, role_name="bulk_Z_confirm", num_chips=STAGE1_N_CONFIRM)
    W_q4_base = np.tile(ring["W_q4_np"][None, :, :], (STAGE1_N_CONFIRM, 1, 1))
    W_rc_base = generate_rowcol_chips_fp64(
        ring["W_q4_np"], stage=1, track_or_N=STAGE1_TRACK_IDS["1B_StrongRowCol_Bulk"],
        role_name="confirm_chips", num_chips=STAGE1_N_CONFIRM,
    )

    run_rows_all: List[dict] = []
    harm_rows_all: List[dict] = []
    spectral_summary: Dict[str, Dict[str, dict]] = {}
    direct_ckpts: Dict[str, np.ndarray] = {}
    costs = {
        "direct_obs_trajectories": 0,
        "spsa_train_trajectories": 0,
        "static_eval_trajectories": 0,
        "dyn_eval_sequences": 0,
        "harmonic64_trajectories": 0,
    }

    chip_ids_30 = list(range(STAGE1_N_CONFIRM))
    reps_zero_30 = [0] * STAGE1_N_CONFIRM
    chip_ids_150 = [cid for _ in range(STAGE1_N_REPS) for cid in range(STAGE1_N_CONFIRM)]
    reps_150 = [rep for rep in range(STAGE1_N_REPS) for _ in range(STAGE1_N_CONFIRM)]

    for track in STAGE1_TRACKS:
        tid = STAGE1_TRACK_IDS[track]
        W_base = W_q4_base if track == "1A_Q4_Bulk" else W_rc_base
        spectral_summary[track] = {}

        for g_idx, g_bulk in enumerate(STAGE1_G_BULKS):
            gk = str(g_bulk)
            gtag = gk.replace(".", "p")
            W_fp32, _ = combine_bulk_weights(W_base, Z_conf, g_bulk)
            rho_bulk = compute_bulk_spectral_radius(W_fp32, ring["M_np"])
            spectral_summary[track][gk] = {
                "rho_bulk_median": float(np.median(rho_bulk)),
                "rho_bulk_mean": float(np.mean(rho_bulk)),
                "rho_bulk_max": float(np.max(rho_bulk)),
            }
            direct_ckpts[f"W_{track}_g{gtag}"] = W_fp32
            direct_ckpts[f"rho_bulk_{track}_g{gtag}"] = rho_bulk

            print(f"\n=== [Stage 1 B1] {track} | g_bulk={g_bulk} (rho_bulk med={np.median(rho_bulk):.3f}) ===")

            # 1. B0
            rr, hr, ec = eval_arm_bundle(
                stage=1, track=track, N_val=STAGE1_N, g_bulk=g_bulk, arm="B0", budget=0,
                W_runs=W_fp32, param_runs=None, chip_ids=chip_ids_30, reps=reps_zero_30,
                ring=ring, s30_seq=s30_seq, rho_bulk_by_chip=rho_bulk,
            )
            run_rows_all.extend(rr); harm_rows_all.extend(hr)
            costs["static_eval_trajectories"] += ec["static_trajs"]
            costs["dyn_eval_sequences"] += ec["dyn_seqs"]
            costs["harmonic64_trajectories"] += ec["harm_trajs"]
            print(
                f"  [B0           ] st={np.mean([r['static_pass'] for r in rr])*100:5.1f}%, "
                f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr])*100:5.2f}%, "
                f"A2={np.nanmedian([h['A2_deg'] for h in hr]):5.2f}°, "
                f"opr={np.nanmedian([h['off_plane_rms_ratio'] for h in hr]):.3f}, "
                f"<tp>={np.nanmedian([h['mean_tanh_prime'] for h in hr]):.3f}, "
                f"rho_eff={np.nanmedian([h['rho_eff_local'] for h in hr]):.3f}"
            )

            # 2. Direct8 & Direct8_iter2 (第 1 轮 8 条 + 第 2 轮 8 条 = 共 16 条，Direct8 复用第 1 轮)
            d_res = run_direct8_and_iter2_mlx(W_fp32, ring, batch_size=30)
            costs["direct_obs_trajectories"] += STAGE1_N_CONFIRM * 16
            direct_ckpts[f"pq_D8_{track}_g{gtag}"] = d_res["pq_Direct8"]
            direct_ckpts[f"pq_D8it2_{track}_g{gtag}"] = d_res["pq_Direct8_iter2"]

            for arm_n, p_arr, f_arr, bud_c in (
                ("Direct8", d_res["pq_Direct8"], d_res["fail_Direct8"], 8),
                ("Direct8_iter2", d_res["pq_Direct8_iter2"], d_res["fail_Direct8_iter2"], 16),
            ):
                rr, hr, ec = eval_arm_bundle(
                    stage=1, track=track, N_val=STAGE1_N, g_bulk=g_bulk, arm=arm_n, budget=bud_c,
                    W_runs=W_fp32, param_runs=p_arr, chip_ids=chip_ids_30, reps=reps_zero_30,
                    ring=ring, s30_seq=s30_seq, rho_bulk_by_chip=rho_bulk, cal_failed_mask=f_arr,
                )
                run_rows_all.extend(rr); harm_rows_all.extend(hr)
                costs["static_eval_trajectories"] += ec["static_trajs"]
                costs["dyn_eval_sequences"] += ec["dyn_seqs"]
                costs["harmonic64_trajectories"] += ec["harm_trajs"]
                print(
                    f"  [{arm_n:<13}] st={np.mean([r['static_pass'] for r in rr])*100:5.1f}%, "
                    f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr])*100:5.2f}%, "
                    f"A2={np.nanmedian([h['A2_deg'] for h in hr]):5.2f}°, cal_fail={int(np.sum(f_arr))}"
                )

            # 3. SPSA 3 臂（B1_sym2, B2, Free_rank2）× 5 种子 × 200 步（断点续跑）
            W_150 = np.tile(W_fp32, (STAGE1_N_REPS, 1, 1))
            for arm in SPSA_ARMS:
                hp = dev["stage1_selected"][track][gk][arm]
                a0, c0 = float(hp["a0"]), float(hp["c0"])
                ckpt_p = CKPT_DIR / f"stage1_{track}_g{gtag}_{arm}.npz"
                if ckpt_p.exists():
                    ld = np.load(ckpt_p)
                    snaps = {st_n: ld[f"theta_{st_n}"] for st_n in STAGE1_BUDGET_STEPS}
                    diags = {
                        st_n: {k: ld[f"{k}_{st_n}"] for k in ("max_raw_step", "clip_steps", "nonfinite_events")}
                        for st_n in STAGE1_BUDGET_STEPS
                    }
                    tr_sec = float(ld["train_sec"][0])
                else:
                    t_tr0 = time.perf_counter()
                    conf_arm_id = g_idx * 10 + ARM_BASE_IDS[arm]
                    D = get_arm_dim(arm, STAGE1_N)
                    th0 = init_spsa_theta_for_runs(
                        arm, STAGE1_N, stage=1, track_or_N=tid, is_dev=False,
                        chip_ids=chip_ids_150, arm_id=conf_arm_id, reps=reps_150,
                    )
                    rad = generate_rademacher_for_runs(
                        stage=1, track_or_N=tid, arm_id=conf_arm_id,
                        chip_ids=chip_ids_150, reps=reps_150, dim=D, total_steps=200,
                    )
                    snaps, diags = run_spsa_chunked_v14(
                        W_150, arm, th0, ring, a0=a0, c0=c0, rademacher_all=rad,
                        total_steps=200, snapshot_steps=STAGE1_BUDGET_STEPS, batch_size=150,
                    )
                    tr_sec = time.perf_counter() - t_tr0
                    np.savez_compressed(
                        ckpt_p,
                        train_sec=np.array([tr_sec], dtype=np.float64),
                        **{f"theta_{st_n}": snaps[st_n] for st_n in STAGE1_BUDGET_STEPS},
                        **{f"{k}_{st_n}": diags[st_n][k] for st_n in STAGE1_BUDGET_STEPS for k in diags[st_n]},
                    )

                costs["spsa_train_trajectories"] += STAGE1_N_CONFIRM * STAGE1_N_REPS * 200 * TRAJ_PER_STEP
                for st_n in STAGE1_BUDGET_STEPS:
                    b_traj = st_n * TRAJ_PER_STEP
                    rr, hr, ec = eval_arm_bundle(
                        stage=1, track=track, N_val=STAGE1_N, g_bulk=g_bulk, arm=arm, budget=b_traj,
                        W_runs=W_150, param_runs=snaps[st_n], chip_ids=chip_ids_150, reps=reps_150,
                        ring=ring, s30_seq=s30_seq, rho_bulk_by_chip=rho_bulk, spsa_diag=diags[st_n],
                        compute_harmonics=(st_n == 200),
                    )
                    run_rows_all.extend(rr); harm_rows_all.extend(hr)
                    costs["static_eval_trajectories"] += ec["static_trajs"]
                    costs["dyn_eval_sequences"] += ec["dyn_seqs"]
                    costs["harmonic64_trajectories"] += ec["harm_trajs"]
                    if st_n == 200:
                        print(
                            f"  [{arm:<10} @6400] (tr {tr_sec:4.1f}s, a0={a0}, c0={c0}) "
                            f"st={np.mean([r['static_pass'] for r in rr])*100:5.1f}%, "
                            f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr])*100:5.2f}%, "
                            f"clips={int(np.sum(diags[st_n]['clip_steps']))}"
                        )

    np.savez_compressed(CKPT_DIR / "stage1_weights_and_direct.npz", **direct_ckpts)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    bundle = {
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "peak_rss_mb": round(rss_mb, 2),
        "spectral_summary": spectral_summary,
        "costs": costs,
        "by_run": run_rows_all,
        "harmonics": harm_rows_all,
    }
    (CKPT_DIR / "stage1_bundle.json").write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print(f"\n[v1.4 Stage 1] COMPLETE in {bundle['elapsed_sec']}s (RSS={rss_mb:.1f}MB). Saved stage1_bundle.json.")


if __name__ == "__main__":
    main()
