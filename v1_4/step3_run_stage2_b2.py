"""Paper 8 v1.4 阶段 2（Step B2）：大尺度标度行为与预算曲线（N ∈ {100, 200, 300, 1000}）。

包含两部分：
1) 主尺度实验（Strong RowCol, g_bulk=0.0, 每档 N 10 块新芯片, 6 臂, SPSA 5 种子, 320/800/1600/3200/6400 五预算快照）
2) 轻量非自平均对照（Strong RowCol + g_bulk=0.5, 每档 N 30 块全新芯片, B0/Direct8/Direct8_iter2）

N=1000 时缩小并行 batch_size=10 控制统一内存，逻辑随机流严格不变。支持断点续跑。
"""

from __future__ import annotations

import datetime
import json
import os
import resource
import time
from pathlib import Path
from typing import Dict, List

os.environ["MLX_ENABLE_TF32"] = "0"

import numpy as np

from core_v14 import (
    ARM_BASE_IDS,
    SPSA_ARMS,
    STAGE2_BUDGET_STEPS,
    STAGE2_LIGHT_G_BULK,
    STAGE2_LIGHT_N_CONFIRM,
    STAGE2_N_CONFIRM,
    STAGE2_N_LIST,
    STAGE2_N_REPS,
    TRAJ_PER_STEP,
    build_ideal_ring_N,
    combine_bulk_weights,
    generate_bulk_Z_fp64,
    generate_rowcol_chips_fp64,
    get_arm_dim,
    init_spsa_theta_for_runs,
    run_direct8_and_iter2_mlx,
)
from spsa_v14 import generate_rademacher_for_runs, run_spsa_chunked_v14
from step2_run_stage1_b1 import eval_arm_bundle, verify_double_lock_v14

V1_4_ROOT = Path(__file__).resolve().parent
CKPT_DIR = V1_4_ROOT / "checkpoints"


def main() -> None:
    t_start = time.perf_counter()
    spec, dev = verify_double_lock_v14()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    s30_seq = np.array(spec["model"]["S30_deg"], dtype=np.float64)

    run_rows_all: List[dict] = []
    harm_rows_all: List[dict] = []
    light_run_rows: List[dict] = []
    light_harm_rows: List[dict] = []
    direct_ckpts: Dict[str, np.ndarray] = {}

    costs = {
        "stage2_main_direct_obs_trajectories": 0,
        "stage2_main_spsa_train_trajectories": 0,
        "stage2_main_static_eval_trajectories": 0,
        "stage2_main_dyn_eval_sequences": 0,
        "stage2_main_harmonic64_trajectories": 0,
        "stage2_light_direct_obs_trajectories": 0,
        "stage2_light_static_eval_trajectories": 0,
        "stage2_light_dyn_eval_sequences": 0,
        "stage2_light_harmonic64_trajectories": 0,
    }

    # =========================================================================
    # 1. 主尺度实验（Strong RowCol, g_bulk=0.0, 10 芯片/档, 6 臂, 5 预算快照）
    # =========================================================================
    t_main0 = time.perf_counter()
    chip_ids_10 = list(range(STAGE2_N_CONFIRM))
    reps_zero_10 = [0] * STAGE2_N_CONFIRM
    chip_ids_50 = [cid for _ in range(STAGE2_N_REPS) for cid in range(STAGE2_N_CONFIRM)]
    reps_50 = [rep for rep in range(STAGE2_N_REPS) for _ in range(STAGE2_N_CONFIRM)]

    for N_val in STAGE2_N_LIST:
        nk = str(N_val)
        ringN = build_ideal_ring_N(N_val)
        bs_train = 10 if N_val >= 1000 else 50
        bs_eval = 10 if N_val >= 1000 else 50

        W_fp64 = generate_rowcol_chips_fp64(
            ringN["W_q4_np"], stage=2, track_or_N=N_val, role_name="confirm_chips", num_chips=STAGE2_N_CONFIRM
        )
        W_fp32 = W_fp64.astype(np.float32)
        direct_ckpts[f"W_main_N{N_val}"] = W_fp32
        print(f"\n================ [Stage 2 B2 Main] N={N_val} (Strong RowCol, g_bulk=0, M=10, batch={bs_train}) ================")

        # B0
        rr, hr, ec = eval_arm_bundle(
            stage=2, track="2_Scale_StrongRowCol", N_val=N_val, g_bulk=0.0, arm="B0", budget=0,
            W_runs=W_fp32, param_runs=None, chip_ids=chip_ids_10, reps=reps_zero_10,
            ring=ringN, s30_seq=s30_seq, batch_size_hold=bs_eval, batch_size_dyn=bs_eval,
        )
        run_rows_all.extend(rr); harm_rows_all.extend(hr)
        costs["stage2_main_static_eval_trajectories"] += ec["static_trajs"]
        costs["stage2_main_dyn_eval_sequences"] += ec["dyn_seqs"]
        costs["stage2_main_harmonic64_trajectories"] += ec["harm_trajs"]
        print(
            f"  [B0           ] st={np.mean([r['static_pass'] for r in rr])*100:5.1f}%, "
            f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr])*100:5.2f}%, "
            f"A2={np.nanmedian([h['A2_deg'] for h in hr]):5.2f}°"
        )

        # Direct8 & Direct8_iter2
        d_res = run_direct8_and_iter2_mlx(W_fp32, ringN, batch_size=bs_eval)
        costs["stage2_main_direct_obs_trajectories"] += STAGE2_N_CONFIRM * 16
        direct_ckpts[f"pq_D8_N{N_val}"] = d_res["pq_Direct8"]
        direct_ckpts[f"pq_D8it2_N{N_val}"] = d_res["pq_Direct8_iter2"]

        for arm_n, p_arr, f_arr, bud_c in (
            ("Direct8", d_res["pq_Direct8"], d_res["fail_Direct8"], 8),
            ("Direct8_iter2", d_res["pq_Direct8_iter2"], d_res["fail_Direct8_iter2"], 16),
        ):
            rr, hr, ec = eval_arm_bundle(
                stage=2, track="2_Scale_StrongRowCol", N_val=N_val, g_bulk=0.0, arm=arm_n, budget=bud_c,
                W_runs=W_fp32, param_runs=p_arr, chip_ids=chip_ids_10, reps=reps_zero_10,
                ring=ringN, s30_seq=s30_seq, cal_failed_mask=f_arr,
                batch_size_hold=bs_eval, batch_size_dyn=bs_eval,
            )
            run_rows_all.extend(rr); harm_rows_all.extend(hr)
            costs["stage2_main_static_eval_trajectories"] += ec["static_trajs"]
            costs["stage2_main_dyn_eval_sequences"] += ec["dyn_seqs"]
            costs["stage2_main_harmonic64_trajectories"] += ec["harm_trajs"]
            print(
                f"  [{arm_n:<13}] st={np.mean([r['static_pass'] for r in rr])*100:5.1f}%, "
                f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr])*100:5.2f}%, "
                f"A2={np.nanmedian([h['A2_deg'] for h in hr]):5.2f}°"
            )

        # SPSA 3 臂 × 5 种子 × 5 预算快照 (320 / 800 / 1600 / 3200 / 6400)
        W_50 = np.tile(W_fp32, (STAGE2_N_REPS, 1, 1))
        for arm in SPSA_ARMS:
            hp = dev["stage2_selected"][nk][arm]
            a0, c0 = float(hp["a0"]), float(hp["c0"])
            ckpt_p = CKPT_DIR / f"stage2_N{N_val}_{arm}.npz"
            if ckpt_p.exists():
                ld = np.load(ckpt_p)
                snaps = {st_n: ld[f"theta_{st_n}"] for st_n in STAGE2_BUDGET_STEPS}
                diags = {
                    st_n: {k: ld[f"{k}_{st_n}"] for k in ("max_raw_step", "clip_steps", "nonfinite_events")}
                    for st_n in STAGE2_BUDGET_STEPS
                }
                tr_sec = float(ld["train_sec"][0])
            else:
                t_tr0 = time.perf_counter()
                conf_arm_id = ARM_BASE_IDS[arm]
                D = get_arm_dim(arm, N_val)
                th0 = init_spsa_theta_for_runs(
                    arm, N_val, stage=2, track_or_N=N_val, is_dev=False,
                    chip_ids=chip_ids_50, arm_id=conf_arm_id, reps=reps_50,
                )
                rad = generate_rademacher_for_runs(
                    stage=2, track_or_N=N_val, arm_id=conf_arm_id,
                    chip_ids=chip_ids_50, reps=reps_50, dim=D, total_steps=200,
                )
                snaps, diags = run_spsa_chunked_v14(
                    W_50, arm, th0, ringN, a0=a0, c0=c0, rademacher_all=rad,
                    total_steps=200, snapshot_steps=STAGE2_BUDGET_STEPS, batch_size=bs_train,
                )
                tr_sec = time.perf_counter() - t_tr0
                np.savez_compressed(
                    ckpt_p,
                    train_sec=np.array([tr_sec], dtype=np.float64),
                    **{f"theta_{st_n}": snaps[st_n] for st_n in STAGE2_BUDGET_STEPS},
                    **{f"{k}_{st_n}": diags[st_n][k] for st_n in STAGE2_BUDGET_STEPS for k in diags[st_n]},
                )

            costs["stage2_main_spsa_train_trajectories"] += STAGE2_N_CONFIRM * STAGE2_N_REPS * 200 * TRAJ_PER_STEP
            curve_str = []
            for st_n in STAGE2_BUDGET_STEPS:
                b_traj = st_n * TRAJ_PER_STEP
                rr, hr, ec = eval_arm_bundle(
                    stage=2, track="2_Scale_StrongRowCol", N_val=N_val, g_bulk=0.0, arm=arm, budget=b_traj,
                    W_runs=W_50, param_runs=snaps[st_n], chip_ids=chip_ids_50, reps=reps_50,
                    ring=ringN, s30_seq=s30_seq, spsa_diag=diags[st_n],
                    batch_size_hold=bs_eval, batch_size_dyn=bs_eval,
                    compute_harmonics=(st_n in (50, 200)),
                )
                run_rows_all.extend(rr); harm_rows_all.extend(hr)
                costs["stage2_main_static_eval_trajectories"] += ec["static_trajs"]
                costs["stage2_main_dyn_eval_sequences"] += ec["dyn_seqs"]
                costs["stage2_main_harmonic64_trajectories"] += ec["harm_trajs"]
                curve_str.append(f"@{b_traj}:{np.mean([r['S30_seq_pass_rate'] for r in rr])*100:.1f}%")
            print(f"  [{arm:<10}] (tr {tr_sec:4.1f}s, a0={a0}, c0={c0}) S30={' | '.join(curve_str)}")

    main_elapsed_sec = round(time.perf_counter() - t_main0, 3)

    # =========================================================================
    # 2. 轻量非自平均对照（Strong RowCol + g_bulk=0.5, 30 芯片/档, B0/Direct8/Direct8_iter2）
    # =========================================================================
    t_light0 = time.perf_counter()
    chip_ids_30 = list(range(STAGE2_LIGHT_N_CONFIRM))
    reps_zero_30 = [0] * STAGE2_LIGHT_N_CONFIRM
    print(f"\n================ [Stage 2 Light Control] Strong RowCol + g_bulk={STAGE2_LIGHT_G_BULK} (M=30/N) ================")
    for N_val in STAGE2_N_LIST:
        ringN = build_ideal_ring_N(N_val)
        bs_eval = 10 if N_val >= 1000 else 30
        W_rc = generate_rowcol_chips_fp64(
            ringN["W_q4_np"], stage=3, track_or_N=N_val, role_name="confirm_chips", num_chips=STAGE2_LIGHT_N_CONFIRM
        )
        Z_lt = generate_bulk_Z_fp64(
            N_val, stage=3, track_or_N=N_val, role_name="bulk_Z_confirm", num_chips=STAGE2_LIGHT_N_CONFIRM
        )
        W_lt, _ = combine_bulk_weights(W_rc, Z_lt, STAGE2_LIGHT_G_BULK)
        d_res = run_direct8_and_iter2_mlx(W_lt, ringN, batch_size=bs_eval)
        costs["stage2_light_direct_obs_trajectories"] += STAGE2_LIGHT_N_CONFIRM * 16

        for arm_n, p_arr, f_arr, bud_c in (
            ("B0", None, None, 0),
            ("Direct8", d_res["pq_Direct8"], d_res["fail_Direct8"], 8),
            ("Direct8_iter2", d_res["pq_Direct8_iter2"], d_res["fail_Direct8_iter2"], 16),
        ):
            rr, hr, ec = eval_arm_bundle(
                stage=3, track="2L_Light_StrongRowCol_Bulk0p5", N_val=N_val, g_bulk=STAGE2_LIGHT_G_BULK,
                arm=arm_n, budget=bud_c, W_runs=W_lt, param_runs=p_arr, chip_ids=chip_ids_30, reps=reps_zero_30,
                ring=ringN, s30_seq=s30_seq, cal_failed_mask=f_arr,
                batch_size_hold=bs_eval, batch_size_dyn=bs_eval,
            )
            light_run_rows.extend(rr); light_harm_rows.extend(hr)
            costs["stage2_light_static_eval_trajectories"] += ec["static_trajs"]
            costs["stage2_light_dyn_eval_sequences"] += ec["dyn_seqs"]
            costs["stage2_light_harmonic64_trajectories"] += ec["harm_trajs"]
            print(
                f"  [N={N_val:<4} {arm_n:<13}] st={np.mean([r['static_pass'] for r in rr])*100:5.1f}%, "
                f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr])*100:5.2f}%, "
                f"A2={np.nanmedian([h['A2_deg'] for h in hr]):5.2f}°"
            )

    light_elapsed_sec = round(time.perf_counter() - t_light0, 3)
    np.savez_compressed(CKPT_DIR / "stage2_weights_and_direct.npz", **direct_ckpts)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    bundle = {
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "main_elapsed_sec": main_elapsed_sec,
        "light_elapsed_sec": light_elapsed_sec,
        "peak_rss_mb": round(rss_mb, 2),
        "costs": costs,
        "main_by_run": run_rows_all,
        "main_harmonics": harm_rows_all,
        "light_by_run": light_run_rows,
        "light_harmonics": light_harm_rows,
    }
    (CKPT_DIR / "stage2_bundle.json").write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print(f"\n[v1.4 Stage 2] COMPLETE in {bundle['elapsed_sec']}s (RSS={rss_mb:.1f}MB). Saved stage2_bundle.json.")


if __name__ == "__main__":
    main()
