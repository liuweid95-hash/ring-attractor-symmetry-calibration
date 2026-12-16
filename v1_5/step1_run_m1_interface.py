#!/usr/bin/env python3
"""Step 1 (Paper 8 v1.5 — M1): Same-Feedback-Interface Baselines.

Part A (v1.3 Stage 1 Strong, exact 100 frozen chips):
  - Vector-feedback low-dim baselines on identical 8 signed endpoint angles:
      * Direct8 (8 traj), Direct8_iter2 (16 traj)
      * VecLM_sym2 (forward-FD LM on (p,q), 32 / 56 / 80 traj for 1 / 2 / 3 iters)
      * VecLM_B1 (forward-FD LM on full 2x2 C, 48 / 88 / 128 traj)
      * VecLM_Rplane (forward-FD LM on random plane R, 48 / 88 / 128 traj, 5 random planes)
  - Paired 1-to-1 against frozen scalar B1_sym2@1600 & B0 from v1_3/results/by_chip.csv.

Part B (v1.4 Stage 1 Track 1A & 1B at g_bulk in {0.0, 0.5, 0.8}, exact 30 frozen chips):
  - Dev-tuned (5 fresh dev chips, 8-pt grid) vector-feedback Directional Gauss-Newton:
      * VecFree_rank2 (32 traj/step -> 1,600 & 6,400 traj, 5 seeds/chip)
      * VecB2 (32 traj/step -> 1,600 & 6,400 traj, 5 seeds/chip)
      * VecLM_sym2 (80 traj, 3 iters)
  - Paired 1-to-1 against frozen scalar Free_rank2@6400, B2@6400, B1_sym2@6400, Direct8 from v1_4/results/by_chip.csv.

Saves results to `v1_5/results/m1_same_interface.json` and checkpoints for CPU fp64 replay.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from core_v15 import (
    PROJECT_ROOT,
    TRAIN_ANGLES_DEG,
    V15_ROOT,
    build_ideal_ring,
    direct_from_z_safe,
    evaluate_static_and_s30_mlx,
    generate_v15_bulk_Z_fp64,
    generate_v15_rowcol_fp64,
    get_arm_dim,
    get_compiled_scalar_loss,
    init_spsa_theta,
    load_frozen_s30,
    make_initial_states,
    make_rng_v15,
    reconstruct_v13_stage1_strong_chips,
    reconstruct_v14_stage1_chips,
    rollout_hold_z_mlx,
    run_vec_spsa_gn_mlx,
    run_veclm_lowdim_mlx,
    summarize_array_boot,
    summarize_paired_pp,
)
import mlx.core as mx

RES_DIR = V15_ROOT / "results"
CKPT_DIR = V15_ROOT / "checkpoints"


def eval_train_loss_np(W_np: np.ndarray, arm: str, theta_np: np.ndarray, ring: Dict[str, object]) -> np.ndarray:
    r_star = float(ring["r_star"])
    r_arr = mx.array(r_star, dtype=mx.float32)
    X0, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    loss_fn = get_compiled_scalar_loss(arm, int(ring["N"]))
    W_T = mx.swapaxes(mx.array(W_np.astype(np.float32)), -1, -2)
    th = mx.array(theta_np.astype(np.float32))[:, None, :]
    lv = loss_fn(W_T, th, X0, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_arr)[:, 0]
    mx.eval(lv)
    return np.array(lv, dtype=np.float64)


def dev_tune_vecspsa_gn(
    W_dev: np.ndarray,
    arm: str,
    ring: Dict[str, object],
    sub_id: int,
) -> Tuple[float, float, List[Dict[str, object]]]:
    """8-point dev grid on 5 fresh dev chips, minimizing 0.5*(L_50 + L_200)."""
    N_val = int(ring["N"])
    D = get_arm_dim(arm, N_val)
    if arm == "VecFree_rank2":
        eta_grid = [0.2, 0.5, 1.0, 2.0]
        c_grid = [0.01, 0.05]
    else:  # VecB2
        eta_grid = [0.1, 0.3, 0.8, 1.5]
        c_grid = [0.01, 0.05]

    pairs = [(e, c) for e in eta_grid for c in c_grid]
    n_dev = W_dev.shape[0]
    th_init = init_spsa_theta(arm, N_val, n_dev, [make_rng_v15(1, sub_id, 7, cid) for cid in range(n_dev)])
    alphabet = np.array([-1.0, 1.0], dtype=np.float32)
    rad = np.empty((200, n_dev, 2, D), dtype=np.float32)
    for cid in range(n_dev):
        rad[:, cid, :, :] = make_rng_v15(1, sub_id, 3, cid, arm_id=100 + (1 if arm == "VecB2" else 2)).choice(alphabet, size=(200, 2, D))

    logs = []
    best_score = float("inf")
    best_pair = pairs[0]
    for eta0, c0 in pairs:
        sn = run_vec_spsa_gn_mlx(W_dev, arm, th_init, ring, eta0=eta0, c0=c0, rademacher_all=rad, total_steps=200, snapshot_steps=(50, 200), batch_size=n_dev)
        l50 = eval_train_loss_np(W_dev, arm, sn[50], ring)
        l200 = eval_train_loss_np(W_dev, arm, sn[200], ring)
        ok = np.all(np.isfinite(l50)) and np.all(np.isfinite(l200))
        score = float(np.mean(0.5 * (l50 + l200))) if ok else float("inf")
        logs.append({"eta0": eta0, "c0": c0, "score_50_200": None if not math.isfinite(score) else score})
        if score < best_score:
            best_score = score
            best_pair = (eta0, c0)
    return best_pair[0], best_pair[1], logs


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    s30 = load_frozen_s30()
    ring200 = build_ideal_ring(200, w_bits=4)

    # =========================================================================
    # PART A: v1.3 Stage 1 Strong (exact 100 frozen chips)
    # =========================================================================
    print("\n=== [M1 Part A] v1.3 Stage 1 Strong (exact n_chip=100) ===")
    W13, _ = reconstruct_v13_stage1_strong_chips(ring200, 100)

    # Load frozen v1.3 S1 Strong chip-level S30 scores for B0, Direct8, B1_sym2@1600, B1@1600
    v13_frozen: Dict[str, np.ndarray] = {k: np.zeros(100, dtype=np.float64) for k in ("B0@0", "Direct8@8", "B1_sym2@1600", "B1@1600")}
    with open(PROJECT_ROOT / "v1_3/results/by_chip.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["stage"] == "1" and r["regime"] == "strong":
                ab = f"{r['arm']}@{r['budget']}"
                if ab in v13_frozen:
                    v13_frozen[ab][int(r["chip_id"])] = float(r["S30_seq_pass_rate_mean"]) * 100.0

    # Verify Direct8 + run Direct8_iter2
    z_d8 = rollout_hold_z_mlx(W13, "B0", None, TRAIN_ANGLES_DEG, ring200, batch_size=100)
    d8_fit = direct_from_z_safe(z_d8, float(ring200["r_star"]), bias=False)
    p_d8 = np.stack([d8_fit["C"][:, 0, 0], d8_fit["C"][:, 0, 1]], axis=1).astype(np.float32)
    ev_d8 = evaluate_static_and_s30_mlx(W13, "Direct8", p_d8, s30, ring200, batch_size=100)
    assert np.max(np.abs(ev_d8["s30_seq_pass_pct"] - v13_frozen["Direct8@8"])) < 1e-6, "Direct8 parity mismatch!"

    z_d8_r2 = rollout_hold_z_mlx(W13, "Direct8", p_d8, TRAIN_ANGLES_DEG, ring200, batch_size=100)
    d8_r2_fit = direct_from_z_safe(z_d8_r2, float(ring200["r_star"]), bias=False)
    p_d8_it2 = p_d8 + np.stack([d8_r2_fit["C"][:, 0, 0], d8_r2_fit["C"][:, 0, 1]], axis=1).astype(np.float32)
    p_d8_it2[d8_fit["cal_failed"] | d8_r2_fit["cal_failed"]] = 0.0
    ev_d8_it2 = evaluate_static_and_s30_mlx(W13, "Direct8_iter2", p_d8_it2, s30, ring200, batch_size=100)

    # VecLM_sym2 (2 params, 32 / 56 / 80 traj)
    sn_lm2, tr_lm2 = run_veclm_lowdim_mlx(W13, "VecLM_sym2", ring200, n_iters=3, batch_size=100)
    ev_lm2 = {it: evaluate_static_and_s30_mlx(W13, "VecLM_sym2", sn_lm2[it], s30, ring200, batch_size=100) for it in (1, 2, 3)}

    # VecLM_B1 (4 params, 48 / 88 / 128 traj)
    sn_lmb1, tr_lmb1 = run_veclm_lowdim_mlx(W13, "VecLM_B1", ring200, n_iters=3, batch_size=100)
    ev_lmb1 = {it: evaluate_static_and_s30_mlx(W13, "VecLM_B1", sn_lmb1[it], s30, ring200, batch_size=100) for it in (1, 2, 3)}

    # VecLM_Rplane (4 params, random orthonormal basis R = sqrt(N)*Q, 5 random planes averaged per chip)
    rplane_s30 = np.zeros((5, 100), dtype=np.float64)
    rplane_st = np.zeros((5, 100), dtype=np.float64)
    for rp_idx in range(5):
        rng_rp = make_rng_v15(1, 10, 9, chip_id=rp_idx)
        Q, _ = np.linalg.qr(rng_rp.standard_normal((200, 2)))
        R_np = math.sqrt(200.0) * Q
        sn_rp, tr_rp = run_veclm_lowdim_mlx(W13, "VecLM_Rplane", ring200, n_iters=3, R_np=R_np, batch_size=100)
        ev_rp = evaluate_static_and_s30_mlx(W13, "VecLM_Rplane", sn_rp[3], s30, ring200, R_np=R_np, batch_size=100)
        rplane_s30[rp_idx] = ev_rp["s30_seq_pass_pct"]
        rplane_st[rp_idx] = ev_rp["static_pass"].astype(np.float64) * 100.0
    rplane_s30_chip = np.mean(rplane_s30, axis=0)
    rplane_st_chip = np.mean(rplane_st, axis=0)

    part_a_arms = {
        "B0@0": {"traj": 0, "interface": "none", "s30": summarize_array_boot(v13_frozen["B0@0"]), "static_pass_pct": 54.0},
        "Direct8@8": {"traj": 8, "interface": "vector_8ang", "s30": summarize_array_boot(ev_d8["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_d8["static_pass"]) * 100.0)},
        "Direct8_iter2@16": {"traj": 16, "interface": "vector_8ang", "s30": summarize_array_boot(ev_d8_it2["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_d8_it2["static_pass"]) * 100.0)},
        "VecLM_sym2_it1@32": {"traj": tr_lm2[1], "interface": "vector_8ang", "s30": summarize_array_boot(ev_lm2[1]["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_lm2[1]["static_pass"]) * 100.0)},
        "VecLM_sym2_it2@56": {"traj": tr_lm2[2], "interface": "vector_8ang", "s30": summarize_array_boot(ev_lm2[2]["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_lm2[2]["static_pass"]) * 100.0)},
        "VecLM_sym2_it3@80": {"traj": tr_lm2[3], "interface": "vector_8ang", "s30": summarize_array_boot(ev_lm2[3]["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_lm2[3]["static_pass"]) * 100.0)},
        "VecLM_B1_it3@128": {"traj": tr_lmb1[3], "interface": "vector_8ang", "s30": summarize_array_boot(ev_lmb1[3]["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_lmb1[3]["static_pass"]) * 100.0)},
        "VecLM_Rplane_it3@128": {"traj": tr_rp[3], "interface": "vector_8ang", "s30": summarize_array_boot(rplane_s30_chip), "static_pass_pct": float(np.mean(rplane_st_chip))},
        "B1_sym2@1600_scalar": {"traj": 1600, "interface": "scalar_loss", "s30": summarize_array_boot(v13_frozen["B1_sym2@1600"]), "static_pass_pct": 100.0},
        "B1@1600_scalar": {"traj": 1600, "interface": "scalar_loss", "s30": summarize_array_boot(v13_frozen["B1@1600"]), "static_pass_pct": 99.0},
    }
    part_a_paired = {
        "Direct8_minus_VecLM_sym2_it1": summarize_paired_pp(ev_d8["s30_seq_pass_pct"], ev_lm2[1]["s30_seq_pass_pct"]),
        "Direct8_minus_VecLM_sym2_it3": summarize_paired_pp(ev_d8["s30_seq_pass_pct"], ev_lm2[3]["s30_seq_pass_pct"]),
        "Direct8_iter2_minus_VecLM_sym2_it3": summarize_paired_pp(ev_d8_it2["s30_seq_pass_pct"], ev_lm2[3]["s30_seq_pass_pct"]),
        "VecLM_sym2_it3_minus_B1_sym2_1600": summarize_paired_pp(ev_lm2[3]["s30_seq_pass_pct"], v13_frozen["B1_sym2@1600"]),
        "VecLM_B1_it3_minus_VecLM_Rplane_it3": summarize_paired_pp(ev_lmb1[3]["s30_seq_pass_pct"], rplane_s30_chip),
        "Direct8_iter2_minus_Direct8": summarize_paired_pp(ev_d8_it2["s30_seq_pass_pct"], ev_d8["s30_seq_pass_pct"]),
    }

    for k, v in part_a_arms.items():
        print(f"  {k:24s} ({v['traj']:4d} traj, {v['interface']:11s}): S30={v['s30']['mean']:6.2f}% [{v['s30']['ci95_mean'][0]:5.2f}, {v['s30']['ci95_mean'][1]:5.2f}], Static={v['static_pass_pct']:5.1f}%")
    print("  Paired contrasts:")
    for k, d in part_a_paired.items():
        print(f"    {k:38s}: {d['mean_diff']:+6.2f} pp [{d['ci95_mean'][0]:+6.2f}, {d['ci95_mean'][1]:+6.2f}] ({d['wins']}/{d['ties']}/{d['losses']})")

    # =========================================================================
    # PART B: v1.4 Stage 1 Track 1A & 1B at g_bulk in {0.0, 0.5, 0.8} (exact 30 chips)
    # =========================================================================
    print("\n=== [M1 Part B] v1.4 Stage 1 Track 1A & 1B (exact n_chip=30, g_bulk in {0.0, 0.5, 0.8}) ===")
    # Load frozen v1.4 scalar chip scores
    v14_frozen: Dict[Tuple[str, float, str, int], np.ndarray] = {}
    with open(PROJECT_ROOT / "v1_4/results/by_chip.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["stage"] == "1" and float(r["g_bulk"]) in (0.0, 0.5, 0.8):
                key = (r["track"], float(r["g_bulk"]), r["arm"], int(r["budget"]))
                if key not in v14_frozen:
                    v14_frozen[key] = np.zeros(30, dtype=np.float64)
                v14_frozen[key][int(r["chip_id"])] = float(r["S30_seq_pass_rate_mean"]) * 100.0

    # Dev-tune VecFree_rank2 and VecB2 on 5 fresh dev chips per condition
    W_dev_rc = generate_v15_rowcol_fp64(ring200["W_q_np"], exp_id=1, sub_id=20, role_id=1, num_chips=5)
    Z_dev = generate_v15_bulk_Z_fp64(200, exp_id=1, sub_id=20, role_id=4, num_chips=5)
    W_q4_dev = np.broadcast_to(ring200["W_q_np"][None, :, :], (5, 200, 200)).copy()

    part_b_res: Dict[str, Dict[str, object]] = {"1A_Q4_Bulk": {}, "1B_StrongRowCol_Bulk": {}}
    replay_samples: List[Dict[str, object]] = []
    # Save 3 samples from Part A too
    for cid in (0, 1, 2):
        replay_samples.append({"tag": f"M1A_VecLM_sym2_c{cid}", "N": 200, "arm": "VecLM_sym2", "W": W13[cid], "param": sn_lm2[3][cid], "mlx_s30_pct": float(ev_lm2[3]["s30_seq_pass_pct"][cid]), "mlx_st_pass": bool(ev_lm2[3]["static_pass"][cid]), "mlx_st_drift": float(ev_lm2[3]["static_max_drift_deg"][cid])})

    n_reps = 5
    alphabet = np.array([-1.0, 1.0], dtype=np.float32)

    for t_idx, track in enumerate(("1A_Q4_Bulk", "1B_StrongRowCol_Bulk"), start=1):
        for g_idx, g_val in enumerate((0.0, 0.5, 0.8)):
            sub_id = t_idx * 100 + g_idx * 10
            W_dev_base = W_q4_dev if track == "1A_Q4_Bulk" else W_dev_rc
            W_dev = (W_dev_base + (g_val / math.sqrt(200.0)) * Z_dev).astype(np.float32)

            eta_fr, c_fr, log_fr = dev_tune_vecspsa_gn(W_dev, "VecFree_rank2", ring200, sub_id=sub_id + 1)
            eta_b2, c_b2, log_b2 = dev_tune_vecspsa_gn(W_dev, "VecB2", ring200, sub_id=sub_id + 2)

            W30, _ = reconstruct_v14_stage1_chips(ring200, track, g_val, 30)
            # 1) VecLM_sym2 (3 iters = 80 traj)
            sn_lm_b, _ = run_veclm_lowdim_mlx(W30, "VecLM_sym2", ring200, n_iters=3, batch_size=30)
            ev_lm_b = evaluate_static_and_s30_mlx(W30, "VecLM_sym2", sn_lm_b[3], s30, ring200, batch_size=30)

            # 2) VecFree_rank2 & VecB2 (30 chips x 5 reps = 150 runs)
            W_rep = np.repeat(W30, n_reps, axis=0)
            chip_ids_rep = [c for c in range(30) for _ in range(n_reps)]
            reps_list = [r for _ in range(30) for r in range(n_reps)]

            vec_scores: Dict[str, Dict[int, np.ndarray]] = {}
            vec_static: Dict[str, Dict[int, float]] = {}
            for arm_name, eta0, c0, aid in (("VecFree_rank2", eta_fr, c_fr, 2), ("VecB2", eta_b2, c_b2, 1)):
                D = get_arm_dim(arm_name, 200)
                th0 = init_spsa_theta(arm_name, 200, 150, [make_rng_v15(1, sub_id, 8, c, aid, r) for c, r in zip(chip_ids_rep, reps_list)])
                rad = np.empty((200, 150, 2, D), dtype=np.float32)
                for idx_run, (c, r) in enumerate(zip(chip_ids_rep, reps_list)):
                    rad[:, idx_run, :, :] = make_rng_v15(1, sub_id, 3, c, aid, r).choice(alphabet, size=(200, 2, D))
                sn = run_vec_spsa_gn_mlx(W_rep, arm_name, th0, ring200, eta0=eta0, c0=c0, rademacher_all=rad, total_steps=200, snapshot_steps=(50, 200), batch_size=75)
                vec_scores[arm_name] = {}
                vec_static[arm_name] = {}
                for step_k, bud in ((50, 1600), (200, 6400)):
                    ev = evaluate_static_and_s30_mlx(W_rep, arm_name, sn[step_k], s30, ring200, batch_size=75)
                    vec_scores[arm_name][bud] = ev["s30_seq_pass_pct"].reshape(30, n_reps).mean(axis=1)
                    vec_static[arm_name][bud] = float(np.mean(ev["static_pass"]) * 100.0)
                    if bud == 6400 and g_val in (0.5, 0.8):
                        replay_samples.append({
                            "tag": f"M1B_{track}_g{g_val}_{arm_name}_c0r0",
                            "N": 200,
                            "arm": arm_name,
                            "W": W30[0],
                            "param": sn[200][0],
                            "mlx_s30_pct": float(ev["s30_seq_pass_pct"][0]),
                            "mlx_st_pass": bool(ev["static_pass"][0]),
                            "mlx_st_drift": float(ev["static_max_drift_deg"][0]),
                        })

            # Frozen scalar reference chip vectors
            fr_scal_6400 = v14_frozen[(track, g_val, "Free_rank2", 6400)]
            fr_scal_1600 = v14_frozen[(track, g_val, "Free_rank2", 1600)]
            b2_scal_6400 = v14_frozen[(track, g_val, "B2", 6400)]
            b1s2_scal_6400 = v14_frozen[(track, g_val, "B1_sym2", 6400)]
            d8_ref = v14_frozen[(track, g_val, "Direct8", 8)]

            cell_out = {
                "dev_selected": {
                    "VecFree_rank2": {"eta0": eta_fr, "c0": c_fr, "grid": log_fr},
                    "VecB2": {"eta0": eta_b2, "c0": c_b2, "grid": log_b2},
                },
                "arms": {
                    "Direct8@8": summarize_array_boot(d8_ref),
                    "VecLM_sym2@80": {**summarize_array_boot(ev_lm_b["s30_seq_pass_pct"]), "static_pass_pct": float(np.mean(ev_lm_b["static_pass"]) * 100.0)},
                    "B1_sym2@6400_scalar": summarize_array_boot(b1s2_scal_6400),
                    "Free_rank2@1600_scalar": summarize_array_boot(fr_scal_1600),
                    "Free_rank2@6400_scalar": summarize_array_boot(fr_scal_6400),
                    "B2@6400_scalar": summarize_array_boot(b2_scal_6400),
                    "VecFree_rank2@1600": {**summarize_array_boot(vec_scores["VecFree_rank2"][1600]), "static_pass_pct": vec_static["VecFree_rank2"][1600]},
                    "VecFree_rank2@6400": {**summarize_array_boot(vec_scores["VecFree_rank2"][6400]), "static_pass_pct": vec_static["VecFree_rank2"][6400]},
                    "VecB2@1600": {**summarize_array_boot(vec_scores["VecB2"][1600]), "static_pass_pct": vec_static["VecB2"][1600]},
                    "VecB2@6400": {**summarize_array_boot(vec_scores["VecB2"][6400]), "static_pass_pct": vec_static["VecB2"][6400]},
                },
                "paired_diffs": {
                    "VecFree6400_minus_VecLM80": summarize_paired_pp(vec_scores["VecFree_rank2"][6400], ev_lm_b["s30_seq_pass_pct"]),
                    "VecFree6400_minus_Direct8": summarize_paired_pp(vec_scores["VecFree_rank2"][6400], d8_ref),
                    "VecFree6400_minus_ScalarFree6400": summarize_paired_pp(vec_scores["VecFree_rank2"][6400], fr_scal_6400),
                    "VecB2_6400_minus_VecLM80": summarize_paired_pp(vec_scores["VecB2"][6400], ev_lm_b["s30_seq_pass_pct"]),
                    "VecB2_6400_minus_ScalarB2_6400": summarize_paired_pp(vec_scores["VecB2"][6400], b2_scal_6400),
                    "VecLM80_minus_Direct8": summarize_paired_pp(ev_lm_b["s30_seq_pass_pct"], d8_ref),
                },
            }
            part_b_res[track][f"{g_val:.1f}"] = cell_out
            d_rev = cell_out["paired_diffs"]["VecFree6400_minus_VecLM80"]
            d_vs_sc = cell_out["paired_diffs"]["VecFree6400_minus_ScalarFree6400"]
            print(
                f"  {track:20s} g={g_val:.1f}: D8={np.mean(d8_ref):5.2f} | VecLM={np.mean(ev_lm_b['s30_seq_pass_pct']):5.2f} | "
                f"ScFree={np.mean(fr_scal_6400):5.2f} | VecFree={np.mean(vec_scores['VecFree_rank2'][6400]):5.2f} | "
                f"VecB2={np.mean(vec_scores['VecB2'][6400]):5.2f} | "
                f"VecFree-VecLM={d_rev['mean_diff']:+6.2f} [{d_rev['ci95_mean'][0]:+5.2f},{d_rev['ci95_mean'][1]:+5.2f}] | "
                f"VecFree-ScFree={d_vs_sc['mean_diff']:+6.2f}"
            )

    elapsed = time.perf_counter() - t0
    out_json = {
        "experiment": "M1_same_feedback_interface",
        "elapsed_sec": elapsed,
        "part_a_v13_strong_n100": {"arms": part_a_arms, "paired_diffs": part_a_paired},
        "part_b_v14_tracks_n30": part_b_res,
    }
    (RES_DIR / "m1_same_interface.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    # Save replay checkpoints npz
    np.savez_compressed(
        CKPT_DIR / "m1_replay_samples.npz",
        meta=json.dumps([{k: v for k, v in s.items() if k not in ("W", "param")} for s in replay_samples]),
        **{f"W_{i}": s["W"] for i, s in enumerate(replay_samples)},
        **{f"P_{i}": s["param"] for i, s in enumerate(replay_samples)},
    )
    print(f"\n=== [M1 COMPLETE] elapsed={elapsed:.1f}s -> v1_5/results/m1_same_interface.json ===")


if __name__ == "__main__":
    main()
