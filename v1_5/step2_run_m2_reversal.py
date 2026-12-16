#!/usr/bin/env python3
"""Step 2 (Paper 8 v1.5 — M2): Fine-Grid Regime Reversal Point g*(N, B) and Preregistered Prediction Test.

Tests the preregistered semi-quantitative predictions (M2-P1, M2-P2, M2-P3) from preregistered_spec.json:
  - Grid: N in {100, 200, 300}, Tracks in {1A_Q4_Bulk, 1B_StrongRowCol_Bulk},
          g_bulk in {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8}, B in {1600, 6400}.
  - Fresh independent confirmation pool per N (n_chip=30, shared Z across g_bulk & tracks).
  - SPSA runs: 3 optimization seeds per chip (90 parallel runs/condition), dev-tuned on 5 fresh dev chips per N.
  - Also evaluates Direct8 (8 obs) at every cell for reference.
  - Computes empirical g*(N, B) = smallest g_bulk > 0 with paired 95% CI lower bound of
    (Free_rank2@B - B1_sym2@B) strictly > 0, and compares against preregistered predictions without post hoc adjustment.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mlx.core as mx
import numpy as np

from core_v15 import (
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
    rollout_hold_z_mlx,
    run_scalar_spsa_mlx,
    summarize_array_boot,
    summarize_paired_pp,
)

RES_DIR = V15_ROOT / "results"
CKPT_DIR = V15_ROOT / "checkpoints"


def eval_train_loss(W_np: np.ndarray, arm: str, theta_np: np.ndarray, ring: Dict[str, object]) -> np.ndarray:
    r_star = float(ring["r_star"])
    r_arr = mx.array(r_star, dtype=mx.float32)
    X0, cos_t, sin_t = make_initial_states(TRAIN_ANGLES_DEG, ring["M_np"], r_star)
    loss_fn = get_compiled_scalar_loss(arm, int(ring["N"]))
    W_T = mx.swapaxes(mx.array(W_np.astype(np.float32)), -1, -2)
    th = mx.array(theta_np.astype(np.float32))[:, None, :]
    lv = loss_fn(W_T, th, X0, ring["M_mx"], ring["M_T_mx"], cos_t, sin_t, r_arr)[:, 0]
    mx.eval(lv)
    return np.array(lv, dtype=np.float64)


def dev_tune_scalar(W_dev: np.ndarray, arm: str, ring: Dict[str, object], N_val: int, track_id: int) -> Tuple[float, float, List[dict]]:
    """8-point dev grid on 5 fresh dev chips at representative g_bulk=0.4."""
    D = get_arm_dim(arm, N_val)
    if arm == "B1_sym2":
        a0_grid = [0.1, 0.3, 1.0, 3.0]
        c0_grid = [0.005, 0.02]
    else:  # Free_rank2 scale-aligned grid
        scale = N_val / 200.0
        a0_grid = [round(x * scale, 2) for x in (150.0, 300.0, 1000.0, 3000.0)]
        c0_grid = [0.01, 0.05]

    pairs = [(a0, c0) for a0 in a0_grid for c0 in c0_grid]
    n_dev = W_dev.shape[0]
    th0 = init_spsa_theta(arm, N_val, n_dev, [make_rng_v15(2, N_val * 10 + track_id, 7, cid) for cid in range(n_dev)])
    alphabet = np.array([-1.0, 1.0], dtype=np.float32)
    rad = np.empty((200, n_dev, 2, D), dtype=np.float32)
    aid = 1 if arm == "B1_sym2" else 3
    for cid in range(n_dev):
        rad[:, cid, :, :] = make_rng_v15(2, N_val * 10 + track_id, 3, cid, arm_id=100 + aid).choice(alphabet, size=(200, 2, D))

    best_score = float("inf")
    best_pair = pairs[0]
    logs = []
    for a0, c0 in pairs:
        sn = run_scalar_spsa_mlx(W_dev, arm, th0, ring, a0=a0, c0=c0, rademacher_all=rad, total_steps=200, snapshot_steps=(50, 200), batch_size=n_dev)
        l50 = eval_train_loss(W_dev, arm, sn[50], ring)
        l200 = eval_train_loss(W_dev, arm, sn[200], ring)
        ok = np.all(np.isfinite(l50)) and np.all(np.isfinite(l200))
        score = float(np.mean(0.5 * (l50 + l200))) if ok else float("inf")
        logs.append({"a0": a0, "c0": c0, "score_50_200": None if not math.isfinite(score) else score})
        if score < best_score:
            best_score = score
            best_pair = (a0, c0)
    return best_pair[0], best_pair[1], logs


def main() -> None:
    t0 = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    s30 = load_frozen_s30()
    Ns = [100, 200, 300]
    g_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8]
    tracks = ["1A_Q4_Bulk", "1B_StrongRowCol_Bulk"]
    n_chips = 30
    n_reps = 3
    alphabet = np.array([-1.0, 1.0], dtype=np.float32)

    results: Dict[str, object] = {"grid": {"N": Ns, "g_bulk": g_grid, "tracks": tracks, "n_chips": n_chips, "n_reps": n_reps}, "dev_locked": {}, "cells": {}, "g_star": {}}
    replay_samples: List[Dict[str, object]] = []

    for N_val in Ns:
        print(f"\n=== [M2 Reversal Fine Grid] N = {N_val} ===")
        ring = build_ideal_ring(N_val, w_bits=4)
        bs = 90 if N_val <= 200 else 45

        # Dev chips (n=5, representative g=0.4)
        W_dev_rc = generate_v15_rowcol_fp64(ring["W_q_np"], exp_id=2, sub_id=N_val, role_id=1, num_chips=5)
        Z_dev = generate_v15_bulk_Z_fp64(N_val, exp_id=2, sub_id=N_val, role_id=4, num_chips=5)
        W_dev_q4 = np.broadcast_to(ring["W_q_np"][None, :, :], (5, N_val, N_val)).copy()

        # Confirmation base chips (n=30, shared Z across tracks and g_bulk)
        W_conf_rc = generate_v15_rowcol_fp64(ring["W_q_np"], exp_id=2, sub_id=N_val, role_id=2, num_chips=n_chips)
        Z_conf = generate_v15_bulk_Z_fp64(N_val, exp_id=2, sub_id=N_val, role_id=5, num_chips=n_chips)
        W_conf_q4 = np.broadcast_to(ring["W_q_np"][None, :, :], (n_chips, N_val, N_val)).copy()

        results["dev_locked"][str(N_val)] = {}
        results["cells"][str(N_val)] = {}
        results["g_star"][str(N_val)] = {}

        chip_ids_rep = [c for c in range(n_chips) for _ in range(n_reps)]
        reps_list = [r for _ in range(n_chips) for r in range(n_reps)]

        for t_idx, track in enumerate(tracks, start=1):
            W_dev_base = W_dev_q4 if track == "1A_Q4_Bulk" else W_dev_rc
            W_dev_rep = (W_dev_base + (0.4 / math.sqrt(N_val)) * Z_dev).astype(np.float32)
            a0_b1, c0_b1, log_b1 = dev_tune_scalar(W_dev_rep, "B1_sym2", ring, N_val, t_idx)
            a0_fr, c0_fr, log_fr = dev_tune_scalar(W_dev_rep, "Free_rank2", ring, N_val, t_idx)
            results["dev_locked"][str(N_val)][track] = {
                "B1_sym2": {"a0": a0_b1, "c0": c0_b1},
                "Free_rank2": {"a0": a0_fr, "c0": c0_fr},
            }
            print(f"  [{track}] dev lock @g=0.4: B1_sym2=({a0_b1},{c0_b1}), Free_rank2=({a0_fr},{c0_fr})")

            results["cells"][str(N_val)][track] = {}
            W_conf_base = W_conf_q4 if track == "1A_Q4_Bulk" else W_conf_rc

            for g_idx, g_val in enumerate(g_grid):
                W_cur = (W_conf_base if g_val == 0.0 else W_conf_base + (g_val / math.sqrt(N_val)) * Z_conf).astype(np.float32)
                # B0 & Direct8
                ev_b0 = evaluate_static_and_s30_mlx(W_cur, "B0", None, s30, ring, batch_size=30)
                z8 = rollout_hold_z_mlx(W_cur, "B0", None, TRAIN_ANGLES_DEG, ring, batch_size=30)
                d8_fit = direct_from_z_safe(z8, float(ring["r_star"]), bias=False)
                p_d8 = np.stack([d8_fit["C"][:, 0, 0], d8_fit["C"][:, 0, 1]], axis=1).astype(np.float32)
                ev_d8 = evaluate_static_and_s30_mlx(W_cur, "Direct8", p_d8, s30, ring, batch_size=30)

                # SPSA B1_sym2 & Free_rank2 (30 chips x 3 reps = 90 runs)
                W_rep = np.repeat(W_cur, n_reps, axis=0)
                sub_code = N_val * 100 + t_idx * 10 + g_idx

                spsa_scores: Dict[str, Dict[int, np.ndarray]] = {}
                for arm_name, a0, c0, aid in (("B1_sym2", a0_b1, c0_b1, 1), ("Free_rank2", a0_fr, c0_fr, 3)):
                    D = get_arm_dim(arm_name, N_val)
                    th0 = init_spsa_theta(arm_name, N_val, n_chips * n_reps, [make_rng_v15(2, sub_code, 8, c, aid, r) for c, r in zip(chip_ids_rep, reps_list)])
                    rad = np.empty((200, n_chips * n_reps, 2, D), dtype=np.float32)
                    for idx_run, (c, r) in enumerate(zip(chip_ids_rep, reps_list)):
                        rad[:, idx_run, :, :] = make_rng_v15(2, sub_code, 3, c, aid, r).choice(alphabet, size=(200, 2, D))
                    sn = run_scalar_spsa_mlx(W_rep, arm_name, th0, ring, a0=a0, c0=c0, rademacher_all=rad, total_steps=200, snapshot_steps=(50, 200), batch_size=bs)
                    spsa_scores[arm_name] = {}
                    for step_k, bud in ((50, 1600), (200, 6400)):
                        ev = evaluate_static_and_s30_mlx(W_rep, arm_name, sn[step_k], s30, ring, batch_size=bs)
                        spsa_scores[arm_name][bud] = ev["s30_seq_pass_pct"].reshape(n_chips, n_reps).mean(axis=1)
                        if arm_name == "Free_rank2" and bud == 6400 and g_val == 0.4 and t_idx == 2:
                            replay_samples.append({
                                "tag": f"M2_N{N_val}_{track}_g0.4_Free_c0r0",
                                "N": N_val,
                                "arm": "Free_rank2",
                                "W": W_cur[0],
                                "param": sn[200][0],
                                "mlx_s30_pct": float(ev["s30_seq_pass_pct"][0]),
                                "mlx_st_pass": bool(ev["static_pass"][0]),
                                "mlx_st_drift": float(ev["static_max_drift_deg"][0]),
                            })

                diff_1600 = summarize_paired_pp(spsa_scores["Free_rank2"][1600], spsa_scores["B1_sym2"][1600])
                diff_6400 = summarize_paired_pp(spsa_scores["Free_rank2"][6400], spsa_scores["B1_sym2"][6400])
                results["cells"][str(N_val)][track][f"{g_val:.1f}"] = {
                    "B0": summarize_array_boot(ev_b0["s30_seq_pass_pct"]),
                    "Direct8": summarize_array_boot(ev_d8["s30_seq_pass_pct"]),
                    "B1_sym2@1600": summarize_array_boot(spsa_scores["B1_sym2"][1600]),
                    "B1_sym2@6400": summarize_array_boot(spsa_scores["B1_sym2"][6400]),
                    "Free_rank2@1600": summarize_array_boot(spsa_scores["Free_rank2"][1600]),
                    "Free_rank2@6400": summarize_array_boot(spsa_scores["Free_rank2"][6400]),
                    "Free_minus_B1_1600": diff_1600,
                    "Free_minus_B1_6400": diff_6400,
                }
                print(
                    f"    N={N_val:3d} {track[:2]} g={g_val:.1f}: B0={np.mean(ev_b0['s30_seq_pass_pct']):5.1f} | D8={np.mean(ev_d8['s30_seq_pass_pct']):5.1f} | "
                    f"B1@64={np.mean(spsa_scores['B1_sym2'][6400]):5.1f} | Fr@64={np.mean(spsa_scores['Free_rank2'][6400]):5.1f} | "
                    f"d@1600={diff_1600['mean_diff']:+5.1f} [{diff_1600['ci95_mean'][0]:+5.1f},{diff_1600['ci95_mean'][1]:+5.1f}] | "
                    f"d@6400={diff_6400['mean_diff']:+5.1f} [{diff_6400['ci95_mean'][0]:+5.1f},{diff_6400['ci95_mean'][1]:+5.1f}]"
                )

            # Determine empirical g*(N, B) strictly per preregistered rule
            g_star_track = {}
            for bud in (1600, 6400):
                found = None
                for g_val in g_grid:
                    if g_val == 0.0:
                        continue
                    d = results["cells"][str(N_val)][track][f"{g_val:.1f}"][f"Free_minus_B1_{bud}"]
                    if d["ci95_mean"][0] > 0.0:
                        found = g_val
                        break
                g_star_track[str(bud)] = found
            results["g_star"][str(N_val)][track] = g_star_track
            print(f"  --> Empirical g*(N={N_val}, {track}): B=1600 -> {g_star_track['1600']}, B=6400 -> {g_star_track['6400']}")

    # Evaluate preregistered M2 predictions strictly
    gs = results["g_star"]
    def _val_or_inf(x):
        return float("inf") if x is None else float(x)

    p1_vals = [_val_or_inf(gs[str(n)]["1A_Q4_Bulk"]["6400"]) for n in Ns]
    p1_ok = (p1_vals[0] <= p1_vals[1] <= p1_vals[2]) and (p1_vals[0] < float("inf"))
    p2_checks = [
        _val_or_inf(gs[str(n)][tr]["6400"]) <= _val_or_inf(gs[str(n)][tr]["1600"])
        for n in Ns for tr in tracks
    ]
    p3_checks = [
        _val_or_inf(gs[str(n)]["1B_StrongRowCol_Bulk"][str(b)]) >= _val_or_inf(gs[str(n)]["1A_Q4_Bulk"][str(b)])
        for n in Ns for b in (1600, 6400)
    ]
    results["prediction_verdict"] = {
        "M2_P1_1A_gstar_nondecreasing_with_N_at_6400": {"values_N100_200_300": [gs[str(n)]["1A_Q4_Bulk"]["6400"] for n in Ns], "supported": p1_ok},
        "M2_P2_higher_budget_lower_or_equal_gstar": {"n_passed_of_6": int(sum(p2_checks)), "all_supported": all(p2_checks)},
        "M2_P3_1B_gstar_ge_1A_gstar": {"n_passed_of_6": int(sum(p3_checks)), "all_supported": all(p3_checks)},
    }

    results["elapsed_sec"] = time.perf_counter() - t0
    (RES_DIR / "m2_reversal_fine_grid.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    np.savez_compressed(
        CKPT_DIR / "m2_replay_samples.npz",
        meta=json.dumps([{k: v for k, v in s.items() if k not in ("W", "param")} for s in replay_samples]),
        **{f"W_{i}": s["W"] for i, s in enumerate(replay_samples)},
        **{f"P_{i}": s["param"] for i, s in enumerate(replay_samples)},
    )
    print(f"\n=== [M2 COMPLETE] elapsed={results['elapsed_sec']:.1f}s -> v1_5/results/m2_reversal_fine_grid.json ===")
    print("Prediction verdicts:", json.dumps(results["prediction_verdict"], indent=2))


if __name__ == "__main__":
    main()
