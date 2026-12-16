"""Paper 8 v1.4 第 1 步（Lock 2）：在独立 5 块开发芯片上为阶段 1（2 轨道 × 5 g_bulk × 3 臂）
与阶段 2（4 档 N × 3 臂）完成同等尺寸 8 组合网格选参，并锁定写入 dev_lock.json。

严格在生成任何阶段 1 或阶段 2 确认芯片前完成。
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
    K_TRAIN,
    SPSA_ARMS,
    STAGE1_G_BULKS,
    STAGE1_N,
    STAGE1_N_DEV,
    STAGE1_TRACK_IDS,
    STAGE1_TRACKS,
    STAGE2_N_DEV,
    STAGE2_N_LIST,
    TRAJ_PER_STEP,
    build_ideal_ring_N,
    combine_bulk_weights,
    generate_bulk_Z_fp64,
    generate_rowcol_chips_fp64,
    get_arm_dim,
    get_dev_grid,
    init_spsa_theta_for_runs,
    sha256_array,
    sha256_file,
)
from spsa_v14 import (
    eval_unperturbed_train_loss_mlx,
    generate_rademacher_for_runs,
    run_spsa_chunked_v14,
)

V1_4_ROOT = Path(__file__).resolve().parent


def tune_one_condition(
    W_dev_fp32: np.ndarray,
    ring: dict,
    arm: str,
    stage: int,
    track_or_N: int,
    dev_arm_id: int,
    batch_size: int,
) -> dict:
    """在 5 块开发芯片上遍历 8 组合 (a0, c0)，按 50/200 步快照无扰动训练损失等权平均选最优。"""
    n_dev, N_val, _ = W_dev_fp32.shape
    a0_grid, c0_grid = get_dev_grid(arm, N_val)
    pairs = [(float(a0), float(c0)) for a0 in a0_grid for c0 in c0_grid]
    G = len(pairs)  # 8
    M_total = G * n_dev  # 40

    W_tiled = np.tile(W_dev_fp32, (G, 1, 1))
    a0_vec = np.repeat(np.array([p[0] for p in pairs], dtype=np.float32), n_dev)
    c0_vec = np.repeat(np.array([p[1] for p in pairs], dtype=np.float32), n_dev)
    chip_ids = [cid for _ in range(G) for cid in range(n_dev)]
    reps = [g_idx for g_idx in range(G) for _ in range(n_dev)]

    D = get_arm_dim(arm, N_val)
    th0 = init_spsa_theta_for_runs(
        arm, N_val, stage=stage, track_or_N=track_or_N, is_dev=True,
        chip_ids=chip_ids, arm_id=dev_arm_id, reps=reps,
    )
    rad = generate_rademacher_for_runs(
        stage=stage, track_or_N=track_or_N, arm_id=dev_arm_id,
        chip_ids=chip_ids, reps=reps, dim=D, total_steps=200,
    )

    t0 = time.perf_counter()
    snaps, diags = run_spsa_chunked_v14(
        W_tiled, arm, th0, ring, a0=a0_vec, c0=c0_vec, rademacher_all=rad,
        total_steps=200, snapshot_steps=(50, 200), batch_size=batch_size,
    )
    l50 = eval_unperturbed_train_loss_mlx(W_tiled, arm, snaps[50], ring, batch_size=batch_size).reshape(G, n_dev)
    l200 = eval_unperturbed_train_loss_mlx(W_tiled, arm, snaps[200], ring, batch_size=batch_size).reshape(G, n_dev)
    nf_mat = diags[200]["nonfinite_events"].reshape(G, n_dev)
    cl_mat = diags[200]["clip_steps"].reshape(G, n_dev)
    raw_mat = diags[200]["max_raw_step"].reshape(G, n_dev)

    grid_rows = []
    for g_idx, (a0_v, c0_v) in enumerate(pairs):
        n_bad = int(np.sum(nf_mat[g_idx])) + int(np.sum(~np.isfinite(l50[g_idx]))) + int(np.sum(~np.isfinite(l200[g_idx])))
        if n_bad > 0:
            score, m50, m200 = float("inf"), float("inf"), float("inf")
        else:
            score = float(np.mean(0.5 * (l50[g_idx] + l200[g_idx])))
            m50 = float(np.mean(l50[g_idx]))
            m200 = float(np.mean(l200[g_idx]))
        grid_rows.append(
            {
                "grid_idx": g_idx,
                "a0": a0_v,
                "c0": c0_v,
                "score_eq_avg_50_200": score,
                "mean_loss_50": m50,
                "mean_loss_200": m200,
                "max_raw_step": float(np.max(raw_mat[g_idx])),
                "clip_steps_total": int(np.sum(cl_mat[g_idx])),
                "nonfinite_events": n_bad,
            }
        )

    sorted_rows = sorted(
        grid_rows,
        key=lambda r: (float("inf") if not np.isfinite(r["score_eq_avg_50_200"]) else r["score_eq_avg_50_200"], r["a0"], r["c0"]),
    )
    best = sorted_rows[0]
    all_inv = not np.isfinite(best["score_eq_avg_50_200"])
    return {
        "a0": best["a0"],
        "c0": best["c0"],
        "all_candidates_invalid": all_inv,
        "score_eq_avg_50_200": None if all_inv else best["score_eq_avg_50_200"],
        "mean_loss_50": None if all_inv else best["mean_loss_50"],
        "mean_loss_200": None if all_inv else best["mean_loss_200"],
        "max_raw_step": best["max_raw_step"],
        "clip_steps_total": best["clip_steps_total"],
        "nonfinite_events": best["nonfinite_events"],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "train_trajectories": M_total * 200 * TRAJ_PER_STEP,
        "reeval_trajectories": M_total * 2 * K_TRAIN,
        "grid_summary": [
            {
                "a0": r["a0"],
                "c0": r["c0"],
                "score": None if not np.isfinite(r["score_eq_avg_50_200"]) else round(r["score_eq_avg_50_200"], 6),
                "clips": r["clip_steps_total"],
                "nf": r["nonfinite_events"],
            }
            for r in grid_rows
        ],
    }


def main() -> None:
    t_start = time.perf_counter()
    spec_path = V1_4_ROOT / "preregistered_spec.json"
    assert spec_path.exists(), "Run step0_preregister_and_tests_v14.py before Lock 2!"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    for fname, exp_h in spec["v1_4_code_sha256"].items():
        assert sha256_file(V1_4_ROOT / fname) == exp_h, f"Code changed after Lock 1: {fname}"

    dev_lock_path = V1_4_ROOT / "dev_lock.json"
    stage1_selected: Dict[str, Dict[str, Dict[str, dict]]] = {}
    stage2_selected: Dict[str, Dict[str, dict]] = {}
    total_train_traj = 0
    total_reeval_traj = 0
    dev_chip_hashes: Dict[str, object] = {"stage1": {}, "stage2": {}}

    # =========================================================================
    # 1. 阶段 1 开发选参（N=200，5 块共用 Z，2 轨道 × 5 g_bulk × 3 臂）
    # =========================================================================
    ring200 = build_ideal_ring_N(STAGE1_N)
    Z_dev_s1 = generate_bulk_Z_fp64(STAGE1_N, stage=1, track_or_N=0, role_name="bulk_Z_dev", num_chips=STAGE1_N_DEV)
    W_q4_dev_base = np.tile(ring200["W_q4_np"][None, :, :], (STAGE1_N_DEV, 1, 1))
    W_rc_dev_base = generate_rowcol_chips_fp64(
        ring200["W_q4_np"], stage=1, track_or_N=STAGE1_TRACK_IDS["1B_StrongRowCol_Bulk"],
        role_name="dev_chips", num_chips=STAGE1_N_DEV,
    )

    for track in STAGE1_TRACKS:
        tid = STAGE1_TRACK_IDS[track]
        W_base = W_q4_dev_base if track == "1A_Q4_Bulk" else W_rc_dev_base
        stage1_selected[track] = {}
        dev_chip_hashes["stage1"][track] = {}
        for g_idx, g_bulk in enumerate(STAGE1_G_BULKS):
            gk = str(g_bulk)
            W_dev_fp32, h_dev = combine_bulk_weights(W_base, Z_dev_s1, g_bulk)
            dev_chip_hashes["stage1"][track][gk] = h_dev
            stage1_selected[track][gk] = {}
            print(f"\n=== [Dev Lock S1] {track} | g_bulk={g_bulk} ===")
            for arm in SPSA_ARMS:
                dev_arm_id = 100 + g_idx * 10 + ARM_BASE_IDS[arm]
                res = tune_one_condition(
                    W_dev_fp32, ring200, arm, stage=1, track_or_N=tid, dev_arm_id=dev_arm_id, batch_size=40
                )
                stage1_selected[track][gk][arm] = res
                total_train_traj += res["train_trajectories"]
                total_reeval_traj += res["reeval_trajectories"]
                print(
                    f"  [{arm:<10}] ({res['elapsed_sec']:4.1f}s) a0={res['a0']:<7} c0={res['c0']:<5} "
                    f"score={res['score_eq_avg_50_200'] if res['score_eq_avg_50_200'] is not None else 'INF'} "
                    f"clips={res['clip_steps_total']} nf={res['nonfinite_events']}"
                )

    # =========================================================================
    # 2. 阶段 2 开发选参（N ∈ {100, 200, 300, 1000}，每档 5 块新开发芯片 × 3 臂）
    # =========================================================================
    for N_val in STAGE2_N_LIST:
        nk = str(N_val)
        ringN = build_ideal_ring_N(N_val)
        W_dev_fp64 = generate_rowcol_chips_fp64(
            ringN["W_q4_np"], stage=2, track_or_N=N_val, role_name="dev_chips", num_chips=STAGE2_N_DEV
        )
        W_dev_fp32 = W_dev_fp64.astype(np.float32)
        dev_chip_hashes["stage2"][nk] = [sha256_array(W_dev_fp32[i]) for i in range(STAGE2_N_DEV)]
        stage2_selected[nk] = {}
        bs_N = 10 if N_val >= 1000 else 40
        print(f"\n=== [Dev Lock S2] N={N_val} (Strong RowCol, g_bulk=0, batch={bs_N}) ===")
        for arm in SPSA_ARMS:
            dev_arm_id = 100 + ARM_BASE_IDS[arm]
            res = tune_one_condition(
                W_dev_fp32, ringN, arm, stage=2, track_or_N=N_val, dev_arm_id=dev_arm_id, batch_size=bs_N
            )
            stage2_selected[nk][arm] = res
            total_train_traj += res["train_trajectories"]
            total_reeval_traj += res["reeval_trajectories"]
            print(
                f"  [{arm:<10}] ({res['elapsed_sec']:4.1f}s) a0={res['a0']:<7} c0={res['c0']:<5} "
                f"score={res['score_eq_avg_50_200'] if res['score_eq_avg_50_200'] is not None else 'INF'} "
                f"clips={res['clip_steps_total']} nf={res['nonfinite_events']}"
            )

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    payload = {
        "spec_version": "Paper 8 v1.4",
        "lock_stage": "Lock 2 (Stage 1 & Stage 2 dev hyperparams locked before any confirm chips)",
        "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "preregistered_spec_sha256": sha256_file(spec_path),
        "v1_4_code_sha256": {fname: sha256_file(V1_4_ROOT / fname) for fname in spec["v1_4_code_sha256"]},
        "dev_chip_hashes": dev_chip_hashes,
        "trajectories": {
            "dev_spsa_train_total": total_train_traj,
            "dev_snap_reeval_total": total_reeval_traj,
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "peak_rss_mb": round(rss_mb, 2),
        "stage1_selected": stage1_selected,
        "stage2_selected": stage2_selected,
    }
    dev_lock_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[v1.4 Step 1] LOCK 2 COMPLETE -> {dev_lock_path} (SHA-256 = {sha256_file(dev_lock_path)})")
    print(f"  Total dev train={total_train_traj:,}, reeval={total_reeval_traj:,}, elapsed={payload['elapsed_sec']}s, RSS={payload['peak_rss_mb']}MB")


if __name__ == "__main__":
    main()
