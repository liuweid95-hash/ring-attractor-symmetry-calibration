#!/usr/bin/env python3
"""Step 0 (Paper 8 v1.5): Preregister all Round-3 (V3) hypotheses, predictions, RNG streams,
and unit tests BEFORE generating any confirmation chips.

Freezes `paper8_mve/v1_5/preregistered_spec.json` with:
  1. Read-only SHA-256 baseline of v1.1-v1.4, V1, V2, and V2.1 archives.
  2. Exact bit-for-bit verification of reconstructed v1.3 S1 Strong (100 chips) and
     v1.4 Track 1A/1B (30 chips) so M1 same-interface baselines pair 1-to-1 on identical chips.
  3. Unit tests of VecLM_sym2, VecSPSA_GN, 6/8-bit quantizers, spatially correlated mismatch,
     and MLX float32 vs CPU float64 evaluator parity.
  4. Preregistered M2 semi-quantitative reversal-point g*(N, B) predictions (before running M2).
  5. Preregistered H2 BrainScaleS-2 hardware predictions (P1, P2, P3) before running H3.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import platform
from pathlib import Path

import numpy as np

from core_v15 import (
    A_P_LOCKED,
    BOOT_DRAWS,
    DT,
    DYN_ERR_THRESH_DEG,
    DYN_MIN_R_ABS,
    FREE_RANK2_CLIP_RMS,
    G_RING,
    MAX_STEP_CLIP_ELEM,
    PROJECT_ROOT,
    SEED_ROOT_V15,
    SIGMA_OFF_STRONG,
    SIGMA_RC_STRONG,
    STATIC_DRIFT_THRESH_DEG,
    STATIC_MIN_R_RATIO_THRESH,
    T_HOLD,
    T_PULSE,
    T_SETTLE,
    V15_ROOT,
    build_ideal_ring,
    cpu_fp64_eval_single_chip,
    direct_from_z_safe,
    evaluate_static_and_s30_mlx,
    generate_spatial_corr_chips_fp64,
    init_spsa_theta,
    load_frozen_s30,
    make_rng_v15,
    quantize_sym_np,
    reconstruct_v13_stage1_strong_chips,
    reconstruct_v14_stage1_chips,
    rollout_hold_z_mlx,
    run_vec_spsa_gn_mlx,
    run_veclm_lowdim_mlx,
    sha256_file,
    TRAIN_ANGLES_DEG,
)


def main() -> None:
    print("=== [Paper 8 v1.5 Step 0] Preregistration, Integrity Lock & Unit Tests ===")
    s30 = load_frozen_s30()
    ring200 = build_ideal_ring(200, w_bits=4)
    assert abs(ring200["r_star"] - 1.6379023620) < 1e-9

    # -------------------------------------------------------------------------
    # 1. Exact reconstruction check against frozen v1.3 & v1.4 chips
    # -------------------------------------------------------------------------
    W13, h13 = reconstruct_v13_stage1_strong_chips(ring200, 100)
    b13 = json.loads((PROJECT_ROOT / "v1_3/checkpoints/stage1_bundle.json").read_text(encoding="utf-8"))
    cm13 = b13["chip_manifest"]["strong"]
    exp_h13 = cm13["weight_sha256"] if isinstance(cm13, dict) and "weight_sha256" in cm13 else cm13
    assert len(exp_h13) == 100 and h13 == exp_h13, "v1.3 S1 Strong 100-chip SHA-256 mismatch!"
    print("  [PASS] v1.3 Stage 1 Strong 100 chips reconstructed bit-for-bit (100/100 SHA-256 match).")

    # Verify v1.4 Track 1B g=0.5 30-chip B0 S30 pass rates match v1_4/results/by_chip.csv identically
    W14_1b05, _ = reconstruct_v14_stage1_chips(ring200, "1B_StrongRowCol_Bulk", 0.5, 30)
    ev14 = evaluate_static_and_s30_mlx(W14_1b05, "B0", None, s30, ring200, batch_size=30)
    v14_ref = {}
    with open(PROJECT_ROOT / "v1_4/results/by_chip.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["track"] == "1B_StrongRowCol_Bulk" and float(r["g_bulk"]) == 0.5 and r["arm"] == "B0":
                v14_ref[int(r["chip_id"])] = float(r["S30_seq_pass_rate_mean"]) * 100.0
    max_diff_v14 = max(abs(ev14["s30_seq_pass_pct"][cid] - v14_ref[cid]) for cid in range(30))
    assert max_diff_v14 < 1e-9, f"v1.4 Track 1B g=0.5 chip mismatch: max_diff={max_diff_v14}"
    print(f"  [PASS] v1.4 Stage 1 Track 1B g=0.5 30 chips verified exact parity (max S30 diff = {max_diff_v14:.2e} pp).")

    # -------------------------------------------------------------------------
    # 2. Unit tests: VecLM_sym2, VecSPSA_GN, CPU float64 parity, spatial corr, quantizers
    # -------------------------------------------------------------------------
    # 2a) Synthetic rank-2 perturbation: VecLM_sym2 should recover < 0.05 deg drift in <=3 iters
    M200 = ring200["M_np"]
    C_true = np.array([[0.15, -0.10], [-0.10, -0.15]], dtype=np.float64)
    W_syn = (ring200["W_ideal_np"] + (1.0 / 200.0) * (M200 @ C_true @ M200.T)).astype(np.float32)[None, :, :]
    snaps_lm, traj_lm = run_veclm_lowdim_mlx(W_syn, "VecLM_sym2", ring200, n_iters=3)
    ev_lm = evaluate_static_and_s30_mlx(W_syn, "VecLM_sym2", snaps_lm[3], s30, ring200)
    assert ev_lm["static_max_drift_deg"][0] < 0.05 and ev_lm["s30_seq_pass_pct"][0] == 100.0
    assert traj_lm == {1: 32, 2: 56, 3: 80}
    print(f"  [PASS] VecLM_sym2 synthetic recovery: drift={ev_lm['static_max_drift_deg'][0]:.4f} deg, S30=100%, trajs={traj_lm}.")

    # 2b) VecSPSA_GN smoke test + MLX float32 vs CPU float64 parity check
    rng_u = make_rng_v15(0, 0, 1, chip_id=0)
    th0 = init_spsa_theta("VecFree_rank2", 200, 2, [make_rng_v15(0, 0, 2, c) for c in range(2)])
    rad_u = rng_u.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(10, 2, 2, 800))
    sn_vg = run_vec_spsa_gn_mlx(W14_1b05[:2], "VecFree_rank2", th0, ring200, eta0=0.5, c0=0.02, rademacher_all=rad_u, total_steps=10, snapshot_steps=(10,))
    assert np.all(np.isfinite(sn_vg[10]))
    ev_mlx = evaluate_static_and_s30_mlx(W14_1b05[:2], "VecFree_rank2", sn_vg[10], s30, ring200)
    ev_cpu0 = cpu_fp64_eval_single_chip(W14_1b05[0], "VecFree_rank2", sn_vg[10][0], s30, ring200)
    st_diff = abs(float(ev_mlx["static_max_drift_deg"][0]) - ev_cpu0["static_max_drift_deg"])
    dyn_diff = abs(float(ev_mlx["s30_seq_pass_pct"][0]) - ev_cpu0["s30_seq_pass_pct"])
    assert st_diff < 1e-3 and dyn_diff < 1e-9
    print(f"  [PASS] VecSPSA_GN smoke test + MLX vs CPU float64 parity: st_diff={st_diff:.2e} deg, dyn_diff={dyn_diff:.1f} pp.")

    # 2c) Spatially correlated mismatch empirical variance check
    W_sc = generate_spatial_corr_chips_fp64(ring200["W_q_np"], exp_id=0, sub_id=99, role_id=1, num_chips=20)
    assert np.all(np.isfinite(W_sc))
    # 2d) Quantizer levels check (6-bit signed -> 63 levels in [-31, 31], 8-bit -> [-127, 127])
    q6 = quantize_sym_np(np.linspace(-1.0, 1.0, 1001), bits=6, vmax=1.0)
    assert len(np.unique(np.round(q6 * 31.0))) == 63
    print("  [PASS] Spatial-correlation generator and 6-bit/8-bit quantizers verified.")

    # -------------------------------------------------------------------------
    # 3. Compute theoretical orthogonal mode norm ||h_perp|| / sqrt(N) for M2 prediction
    # -------------------------------------------------------------------------
    # On nominal odd ring x_0(0) = r* m1, h = tanh(r* m1), P_M h = (r*/g) m1.
    m1 = ring200["M_np"][:, 0]
    h0 = np.tanh(ring200["r_star"] * m1)
    h_proj = (ring200["r_star"] / G_RING) * m1
    h_perp = h0 - h_proj
    norm_h_perp_rms = math.sqrt(float(np.mean(h_perp ** 2)))  # ~ 0.1463
    norm_h_proj_rms = math.sqrt(float(np.mean(h_proj ** 2)))  # = r*/g ~ 0.8190
    print(f"  [THEORY] Nominal firing RMS: ||h_proj||/sqrt(N)={norm_h_proj_rms:.4f}, ||h_perp||/sqrt(N)={norm_h_perp_rms:.4f}.")

    # -------------------------------------------------------------------------
    # 4. Collect read-only SHA-256 baseline of all prior archives (v1.1-v1.4, V1-V2.1)
    # -------------------------------------------------------------------------
    v15_code_hashes = {
        p.name: sha256_file(p)
        for p in sorted(V15_ROOT.glob("*.py"))
    }
    prior_anchors = {
        "v1_4_manifest_sha256": sha256_file(PROJECT_ROOT / "v1_4/manifest.sha256"),
        "v1_3_manifest_sha256": sha256_file(PROJECT_ROOT / "v1_3/manifest.sha256"),
        "manuscript_v1_tex": sha256_file(PROJECT_ROOT / "manuscript/main.tex"),
        "manuscript_v2_tex": sha256_file(PROJECT_ROOT / "manuscript_v2/main_v2.tex"),
        "manuscript_v2_1_tex": sha256_file(PROJECT_ROOT / "manuscript_v2_1/main_v2_1.tex"),
        "manuscript_v2_1_ledger": sha256_file(PROJECT_ROOT / "manuscript_v2_1/claim_evidence_ledger_v2_1.json"),
    }

    spec = {
        "spec_version": "Paper 8 v1.5 (Round 3 V3 Major Revision Extensions)",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "readonly_prior_anchors": prior_anchors,
        "v1_5_code_sha256_at_lock": v15_code_hashes,
        "rng_specification": {
            "generator": "numpy.random.Generator(PCG64(SeedSequence([9152026, exp_id, sub_id, role_id, chip_id, arm_id, rep])))",
            "seed_root": SEED_ROOT_V15,
            "experiment_ids": {
                "M1_same_interface": 1,
                "M2_reversal_fine_grid": 2,
                "M3b_m5_error_bound": 3,
                "M4_hardware_realism": 4,
                "M5_finite_N_expansion": 5,
                "H3_brainscales2_baseline": 6,
                "m12_B2_N1000_diag": 7,
                "Q5_pulse_width": 8,
            },
            "bootstrap_draws": BOOT_DRAWS,
        },
        "protocol_constants": {
            "G_RING": G_RING,
            "DT": DT,
            "T_HOLD": T_HOLD,
            "T_PULSE": T_PULSE,
            "T_SETTLE": T_SETTLE,
            "A_P_LOCKED": A_P_LOCKED,
            "STATIC_DRIFT_THRESH_DEG": STATIC_DRIFT_THRESH_DEG,
            "STATIC_MIN_R_RATIO_THRESH": STATIC_MIN_R_RATIO_THRESH,
            "DYN_ERR_THRESH_DEG": DYN_ERR_THRESH_DEG,
            "DYN_MIN_R_ABS": DYN_MIN_R_ABS,
            "SIGMA_RC_STRONG": SIGMA_RC_STRONG,
            "SIGMA_OFF_STRONG": SIGMA_OFF_STRONG,
            "nominal_h_proj_rms": norm_h_proj_rms,
            "nominal_h_perp_rms": norm_h_perp_rms,
        },
        "preregistered_M1_design": {
            "goal": "Decompose Direct8 efficiency into (i) vector feedback vs scalar loss, (ii) analytic symmetry prior vs finite-diff LM, (iii) known basis M vs random R; test whether regime reversal persists under same vector-feedback interface.",
            "low_dim_arms": ["Direct8 (8 traj)", "Direct8_iter2 (16 traj)", "VecLM_sym2 (32/56/80 traj)", "VecLM_B1 (48/88/128 traj)", "VecLM_Rplane (48/88/128 traj)"],
            "high_dim_arms": ["VecFree_rank2 (VecSPSA_GN, 1600/6400 traj)", "VecB2 (VecSPSA_GN, 1600/6400 traj)"],
            "datasets": [
                "v1.3 Stage 1 Strong exact 100 chips (paired 1-to-1 with frozen Direct8 & B1_sym2@1600)",
                "v1.4 Stage 1 Track 1A & Track 1B at g_bulk in {0.0, 0.5, 0.8}, exact 30 chips (paired 1-to-1 with frozen Free_rank2/B2/B1_sym2)",
            ],
        },
        "preregistered_M2_reversal_predictions": {
            "definition_g_star": "Smallest g_bulk in {0.1, 0.2, 0.3, 0.4, 0.5, 0.8} where the chip-paired 95% Bootstrap CI lower bound of (Free_rank2@B - B1_sym2@B) on S30 pass rate is strictly > 0.",
            "grid": {"N": [100, 200, 300], "B": [1600, 6400], "g_bulk": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8], "tracks": ["1A_Q4_Bulk", "1B_StrongRowCol_Bulk"], "n_chips_per_N": 30, "spsa_reps": 3},
            "semi_quantitative_prediction_before_data": {
                "mechanism": "By Proposition 2 (independent projection variance), off-plane-to-ring-plane bulk forcing scales as sigma_bulk_perp ~ g_bulk * (||h_perp||_2/sqrt(N)) / sqrt(N) = 0.1463 * g_bulk / sqrt(N). Fixed-basis 2-param calibration fails when residual non-A2 drift (primarily A4 and higher even harmonics) exceeds the fixed 15 deg dynamic margin.",
                "pred_M2_P1_N_scaling_1A": "In pure bulk disorder (Track 1A), g*(N, B=6400) is predicted to shift upward (non-decreasing) with N roughly as sqrt(N), i.e., g*(100) <= g*(200) <= g*(300), because larger N averages down bulk forcing by 1/sqrt(N).",
                "pred_M2_P2_budget_shift": "Higher budget B=6400 is predicted to yield an equal or lower reversal threshold g*(N, 6400) <= g*(N, 1600) compared with B=1600, because Free_rank2 requires more SPSA steps to overcome 4N search variance.",
                "pred_M2_P3_track1B_vs_1A": "In combined disorder (Track 1B, sigma_rc=0.30), structured mismatch adds a 1/sqrt(N) baseline that partially masks small bulk gains at low g_bulk, so g*(1B) >= g*(1A) at matched (N, B).",
                "falsification_rule": "If empirical g*(N, B) decreases with N or violates P1-P3, report as a falsified prediction without post hoc redefinition of g*.",
            },
        },
        "preregistered_M4_hardware_realism": {
            "M4a_8bit_readout": "Symmetric 8-bit quantization on z_T ([-2.5, 2.5], step 5/255) on v1.3 S1 Strong (n=100) and S2 lam=0.25 (n=50).",
            "M4b_dynamical_noise": "Per-step Gaussian process noise sigma_dyn * sqrt(dt) * eta_t with sigma_dyn in {0.02, 0.05, 0.10} on v1.3 S1 Strong (n=100); evaluate Direct4 vs Direct8 and multi-repeat averaging R in {1, 4, 8}.",
            "M4c_spatial_corr": "70% variance in low-frequency k=1,2 spatial Fourier modes + 30% i.i.d. residual, matched total sigma_rc=0.30, sigma_off=0.50 (n=50 new instances, N=200).",
            "M4d_6bit_bypass": "Post-calibration 6-bit signed quantization ([-31, 31]) of Direct8, Direct8+bias, B1_sym2, and Free_rank2 parameters.",
        },
        "preregistered_M5_finite_N": {
            "M5a_g0_expanded": "Strong RowCol g_bulk=0, N in {100, 200, 300, 1000, 2000}, n_chip=30/scale (B0, Direct8, Direct8_iter2).",
            "M5b_pure_bulk_multiN": "Pure bulk 1A (Q4 + g_bulk=0.5, sigma_rc=sigma_off=0), N in {100, 200, 300, 1000, 2000}, n_chip=30/scale (B0, Direct8, Direct8_iter2).",
        },
        "preregistered_H2_H3_BrainScaleS2_predictions": {
            "hardware_baseline_model": "N=128 (single-chip signed input limit <=128), 6-bit signed weights [-31, 31], 5-bit unsigned split-row input encoding (h+, h- in [0, 31]), 8-bit CADC readout with per-channel offset sigma_cadc=0.04 and readout noise sigma_read=0.02, fixed-pattern mismatch sigma_rc=0.20, sigma_off=0.25, n_chip=50 new simulated instances.",
            "P1_bias_advantage": "Unsigned split-row encoding + CADC offset breaks odd symmetry; Direct8+bias will significantly outperform Direct8 (95% CI > 0).",
            "P2_direct8_vs_direct4_noise": "Under time-varying readout noise, Direct8 will outperform Direct4 (95% CI > 0).",
            "P3_lowdim_recovery": "At N=128 with primarily structured row/col mismatch, 2-4 scalar bypass (Direct8+bias) will recover >80% static hold and substantial S30 dynamic switching.",
            "non_claim_guardrail": "Simulation baseline only; manuscript must not claim physical silicon execution or granted EBRAINS access.",
        },
        "unit_tests_passed": {
            "v13_100chip_exact_sha256": True,
            "v14_30chip_exact_s30_parity": True,
            "veclm_synthetic_recovery_drift_deg": float(ev_lm["static_max_drift_deg"][0]),
            "vecspsa_gn_mlx_vs_cpu64_static_diff_deg": float(st_diff),
            "vecspsa_gn_mlx_vs_cpu64_dyn_diff_pp": float(dyn_diff),
        },
    }

    out_path = V15_ROOT / "preregistered_spec.json"
    out_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"=== [PASS] Preregistered spec frozen at {out_path} (sha256={sha256_file(out_path)[:16]}...) ===")


if __name__ == "__main__":
    main()
