"""Paper 8 v1.3 第 1 阶段：每档 100 块全新模拟芯片独立确认直接估计（Direct4/Direct8）
与校准前失败预警，并与 5 种子 SPSA（B1_sym2, B1 @ 1600/6400）严格配对，另行 1°/3° 观测噪声诊断。

必须在 preregistered_spec.json 与 dev_lock.json 两次锁定全部完成后运行。
支持按 (regime, arm) 检查点断点续跑。
"""

from __future__ import annotations

import datetime
import gzip
import json
import os
import resource
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import numpy as np

from core_v13 import (
    ARM_IDS_CONFIRM,
    BUDGET_STEPS,
    DYN_START_BASE_DEG,
    HARMONIC_ANGLES_DEG,
    K_HARMONIC,
    K_TEST,
    N_S30_SEQUENCES,
    REGIMES,
    ROLE_IDS,
    ROTATED_STARTS_DEG,
    SPSA_PARAM_DIMS,
    STAGE1_N_CHIPS,
    STAGE1_N_REPS,
    STAGE1_NOISE_REPS,
    STAGE1_NOISE_SIGMAS_DEG,
    STAGE1_SPSA_HP,
    TEST_ANGLES_DEG,
    TRAJ_PER_STEP,
    TRAIN_ANGLES_DEG,
    build_ideal_ring,
    direct,
    direct_from_z_safe,
    evaluate_dynamic_cd_mlx,
    generate_chips_seeded,
    make_rng,
    run_hold_cd_mlx,
    score_harmonics_from_z,
    score_static_from_z,
    sha256_array,
    sha256_file,
    unpack_spsa_theta_to_Cd_np,
)
from spsa_v13 import generate_rademacher_for_runs, run_spsa_chunked

V1_3_ROOT = Path(__file__).resolve().parent
V1_2_ROOT = V1_3_ROOT.parent / "v1_2"
CKPT_DIR = V1_3_ROOT / "checkpoints"
RESULTS_DIR = V1_3_ROOT / "results"


def verify_double_lock() -> tuple[dict, dict]:
    spec_path = V1_3_ROOT / "preregistered_spec.json"
    dev_path = V1_3_ROOT / "dev_lock.json"
    assert spec_path.exists(), "Missing Lock 1: preregistered_spec.json"
    assert dev_path.exists(), "Missing Lock 2: dev_lock.json (must lock Stage 2 dev before running Stage 1!)"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    assert dev["preregistered_spec_sha256"] == sha256_file(spec_path), "dev_lock does not match preregistered_spec!"
    for fname, expected_h in spec["v1_3_code_sha256"].items():
        assert sha256_file(V1_3_ROOT / fname) == expected_h, f"Code modified after Lock 1: {fname}"
    return spec, dev


def _write_hops_block(
    gz_f,
    stage: int,
    regime: str,
    lam: float,
    arm: str,
    budget: int,
    chip_ids: List[int],
    reps: List[int],
    seq_set: str,
    start_deg: float,
    seqs_deg: np.ndarray,
    dy: Dict[str, np.ndarray],
    cal_failed_mask: np.ndarray | None = None,
) -> None:
    """将单块运行的逐跳结果流式写入 gzip CSV（精简小数、零额外内存膨胀）。"""
    targets = (start_deg + np.cumsum(seqs_deg, axis=1)) % 360.0  # [n_seq, 5]
    n_runs, n_seq, n_hops = dy["hop_abs_err_deg"].shape
    meas = dy["hop_meas_deg"]
    serr = dy["hop_signed_err_deg"]
    aerr = dy["hop_abs_err_deg"]
    rr = dy["hop_r_ratio"]
    hok = dy["hop_ok"]
    undec = dy["hop_undecodable"]

    lines: List[str] = []
    lam_s = f"{lam:g}"
    st_s = f"{start_deg:.1f}"
    for i in range(n_runs):
        cid = chip_ids[i]
        rep = reps[i]
        c_fail = False if cal_failed_mask is None else bool(cal_failed_mask[i])
        prefix = f"{stage},{regime},{lam_s},{cid},{arm},{budget},{rep},{seq_set},{st_s}"
        for s_idx in range(n_seq):
            for h_idx in range(n_hops):
                cmd = int(round(seqs_deg[s_idx, h_idx]))
                trg = targets[s_idx, h_idx]
                if c_fail:
                    lines.append(f"{prefix},{s_idx},{h_idx},{cmd},{trg:.1f},NA,NA,NA,NA,0,cal_failed\n")
                else:
                    is_u = bool(undec[i, s_idx, h_idx])
                    ok_i = 1 if bool(hok[i, s_idx, h_idx]) else 0
                    flag = "undecodable" if is_u else ("near15" if abs(aerr[i, s_idx, h_idx] - 15.0) <= 0.05 else "ok")
                    if is_u:
                        lines.append(f"{prefix},{s_idx},{h_idx},{cmd},{trg:.1f},NA,NA,180.000,{rr[i,s_idx,h_idx]:.4f},0,{flag}\n")
                    else:
                        lines.append(
                            f"{prefix},{s_idx},{h_idx},{cmd},{trg:.1f},"
                            f"{meas[i,s_idx,h_idx]:.3f},{serr[i,s_idx,h_idx]:.3f},"
                            f"{aerr[i,s_idx,h_idx]:.3f},{rr[i,s_idx,h_idx]:.4f},{ok_i},{flag}\n"
                        )
        if len(lines) >= 20000:
            gz_f.write("".join(lines))
            lines.clear()
    if lines:
        gz_f.write("".join(lines))


def _evaluate_and_collect_arm(
    *,
    stage: int,
    regime: str,
    lam: float,
    arm: str,
    budget: int,
    W_runs: np.ndarray,
    C_runs: np.ndarray,
    d_runs: np.ndarray,
    chip_ids: List[int],
    reps: List[int],
    ring: dict,
    s30_seq: np.ndarray,
    old30_seq: np.ndarray,
    gz_hops,
    spsa_diag: Dict[str, np.ndarray] | None = None,
    cal_failed_mask: np.ndarray | None = None,
) -> Tuple[List[dict], List[dict], dict]:
    """对一组运行完成静态、S30、旋转 3 起点、旧 30 条与 64 角谐波验收。"""
    n_runs = W_runs.shape[0]
    r_star = float(ring["r_star"])

    # 1. 静态留出角
    z_st, _ = run_hold_cd_mlx(W_runs, C_runs, d_runs, TEST_ANGLES_DEG, ring, lam=lam, batch_size=250)
    st = score_static_from_z(z_st, TEST_ANGLES_DEG, r_star)

    # 2. 动态：S30 (22.5°) + 旋转 3 起点 (31.5°, 40.5°, 49.5°) + 旧 30 条 (22.5°)
    seq_labels = [
        ("S30", ROTATED_STARTS_DEG[0], s30_seq, True),
        ("rot9", ROTATED_STARTS_DEG[1], s30_seq, True),
        ("rot18", ROTATED_STARTS_DEG[2], s30_seq, True),
        ("rot27", ROTATED_STARTS_DEG[3], s30_seq, True),
        ("old30", DYN_START_BASE_DEG, old30_seq, False),
    ]
    dyn_res = {}
    for label, st_deg, seq_mat, write_hops in seq_labels:
        dy = evaluate_dynamic_cd_mlx(
            W_runs, C_runs, d_runs, seq_mat, st_deg, ring, lam=lam, batch_size=200, return_hop_arrays=write_hops
        )
        dyn_res[label] = dy
        if write_hops:
            _write_hops_block(
                gz_hops, stage, regime, lam, arm, budget, chip_ids, reps, label, st_deg, seq_mat, dy, cal_failed_mask
            )

    # 3. 独立 64 角谐波诊断（参数写入后才做）
    z_hm, hm_extra = run_hold_cd_mlx(
        W_runs, C_runs, d_runs, HARMONIC_ANGLES_DEG, ring, lam=lam, batch_size=250, return_full_state_stats=True
    )
    hm = score_harmonics_from_z(z_hm, r_star)

    # 4. 组装 by_run 行与 harmonics 行（严格按硬性数据纪律处理 cal_failed）
    run_rows: List[dict] = []
    harm_rows: List[dict] = []
    for i in range(n_runs):
        c_fail = False if cal_failed_mask is None else bool(cal_failed_mask[i])
        max_raw = 0.0 if spsa_diag is None else float(spsa_diag["max_raw_step"][i])
        c_steps = 0 if spsa_diag is None else int(spsa_diag["clip_steps"][i])
        c_elems = 0 if spsa_diag is None else int(spsa_diag["clip_elems"][i])
        nf_spsa = 0 if spsa_diag is None else int(spsa_diag["nonfinite_events"][i])

        # 记录 S30 距 15° 边界 0.05° 内的具体序列索引（供 CPU 重放用）
        near15_s30_seqs = [
            int(s) for s in np.where(dyn_res["S30"]["dyn_near_15deg_seq_mask"][i])[0]
        ] if not c_fail else []

        def _f_or_nan(val: float) -> float:
            return float("nan") if c_fail else float(val)

        row = {
            "stage": stage,
            "regime": regime,
            "lam": lam,
            "chip_id": chip_ids[i],
            "arm": arm,
            "budget": budget,
            "rep": reps[i],
            "cal_failed": c_fail,
            "static_pass": False if c_fail else bool(st["static_pass"][i]),
            "static_max_drift_deg": _f_or_nan(st["static_max_drift_deg"][i]),
            "static_mean_drift_deg": _f_or_nan(st["static_mean_drift_deg"][i]),
            "static_min_r_ratio": _f_or_nan(st["static_min_r_ratio"][i]),
            "static_near_15deg": False if c_fail else bool(st["static_near_15deg"][i]),
            "S30_seq_pass_count": 0 if c_fail else int(dyn_res["S30"]["dyn_seq_pass_count"][i]),
            "S30_seq_pass_rate": 0.0 if c_fail else float(dyn_res["S30"]["dyn_seq_pass_rate"][i]),
            "S30_hop_pass_count": 0 if c_fail else int(dyn_res["S30"]["dyn_hop_pass_count"][i]),
            "S30_hop_acc": 0.0 if c_fail else float(dyn_res["S30"]["dyn_hop_acc"][i]),
            "S30_max_err_deg": _f_or_nan(dyn_res["S30"]["dyn_max_err_deg"][i]),
            "S30_min_r_ratio": _f_or_nan(dyn_res["S30"]["dyn_min_r_ratio"][i]),
            "S30_near_15deg_seqs": ";".join(str(x) for x in near15_s30_seqs),
            "rot9_seq_pass_count": 0 if c_fail else int(dyn_res["rot9"]["dyn_seq_pass_count"][i]),
            "rot9_seq_pass_rate": 0.0 if c_fail else float(dyn_res["rot9"]["dyn_seq_pass_rate"][i]),
            "rot18_seq_pass_count": 0 if c_fail else int(dyn_res["rot18"]["dyn_seq_pass_count"][i]),
            "rot18_seq_pass_rate": 0.0 if c_fail else float(dyn_res["rot18"]["dyn_seq_pass_rate"][i]),
            "rot27_seq_pass_count": 0 if c_fail else int(dyn_res["rot27"]["dyn_seq_pass_count"][i]),
            "rot27_seq_pass_rate": 0.0 if c_fail else float(dyn_res["rot27"]["dyn_seq_pass_rate"][i]),
            "old30_seq_pass_count": 0 if c_fail else int(dyn_res["old30"]["dyn_seq_pass_count"][i]),
            "old30_seq_pass_rate": 0.0 if c_fail else float(dyn_res["old30"]["dyn_seq_pass_rate"][i]),
            "spsa_max_raw_step": max_raw,
            "spsa_clip_steps": c_steps,
            "spsa_clip_elems": c_elems,
            "spsa_nonfinite_events": nf_spsa,
            "any_eval_nonfinite": bool(
                st["static_any_nonfinite"][i]
                or dyn_res["S30"]["dyn_any_nonfinite"][i]
                or dyn_res["rot9"]["dyn_any_nonfinite"][i]
                or dyn_res["rot18"]["dyn_any_nonfinite"][i]
                or dyn_res["rot27"]["dyn_any_nonfinite"][i]
            ),
            "any_eval_undecodable": bool(
                st["static_any_undecodable"][i] or dyn_res["S30"]["dyn_any_undecodable"][i]
            ),
        }
        run_rows.append(row)

        h_row = {
            "stage": stage,
            "regime": regime,
            "lam": lam,
            "chip_id": chip_ids[i],
            "arm": arm,
            "budget": budget,
            "rep": reps[i],
            "cal_failed": c_fail,
            "mean_drift_signed_deg": _f_or_nan(hm["mean_drift_signed_deg"][i]),
            "A1_deg": _f_or_nan(hm["A1_deg"][i]),
            "A2_deg": _f_or_nan(hm["A2_deg"][i]),
            "A3_deg": _f_or_nan(hm["A3_deg"][i]),
            "A4_deg": _f_or_nan(hm["A4_deg"][i]),
            "E2": _f_or_nan(hm["E2"][i]) if hm["e2_defined"][i] else float("nan"),
            "e2_defined": False if c_fail else bool(hm["e2_defined"][i]),
            "half_period_asym_max_deg": _f_or_nan(hm["half_period_asym_max_deg"][i]),
            "half_period_asym_rms_deg": _f_or_nan(hm["half_period_asym_rms_deg"][i]),
            "min_r_ratio_64": _f_or_nan(hm["min_r_ratio_64"][i]),
            "mean_activity_phi": _f_or_nan(hm_extra["mean_activity_phi"][i]),
            "mean_abs_activity_phi": _f_or_nan(hm_extra["mean_abs_activity_phi"][i]),
            "off_plane_rms_ratio": _f_or_nan(hm_extra["off_plane_rms_ratio"][i]),
            "undecodable_or_nonfinite": True if c_fail else bool(hm["undecodable_or_nonfinite"][i]),
            "near_wrap_boundary": False if c_fail else bool(hm["near_wrap_boundary"][i]),
            "harmonic_valid": False if c_fail else bool(hm["harmonic_valid"][i]),
        }
        harm_rows.append(h_row)

    eval_counts = {
        "static_eval_trajs": n_runs * K_TEST,
        "dyn_eval_seq_runs": n_runs * (4 * N_S30_SEQUENCES + N_S30_SEQUENCES),
        "harmonic64_trajs": n_runs * K_HARMONIC,
    }
    return run_rows, harm_rows, eval_counts


def main() -> None:
    t_stage_start = time.perf_counter()
    spec, dev = verify_double_lock()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ring = build_ideal_ring()
    s30_seq = np.array(spec["sequences"]["S30_deg"], dtype=np.float64)
    v1_2_spec = json.loads((V1_2_ROOT / "preregistered_spec.json").read_text(encoding="utf-8"))
    old30_seq = np.array(v1_2_spec["dynamic_sequences"]["new30_deg"], dtype=np.float64)

    # 收集 v1.2 芯片哈希与 stage2 dev 哈希做去重排查
    used_hashes = set(dev["dev_chips"]["weight_sha256"])
    for split in ("confirm", "dev"):
        for reg in ("moderate", "strong"):
            used_hashes.update(v1_2_spec["chip_manifest"][split][reg]["weight_sha256"])

    obs_rows: List[dict] = []
    run_rows_all: List[dict] = []
    harm_rows_all: List[dict] = []
    noise_rows_all: List[dict] = []
    chip_manifest: Dict[str, dict] = {}
    ckpt_arrays: Dict[str, np.ndarray] = {}

    costs = {
        "direct_obs_trajectories": 0,
        "spsa_train_trajectories": 0,
        "static_eval_trajectories": 0,
        "dyn_eval_sequences": 0,
        "harmonic64_trajectories": 0,
        "noise_diag_dyn_sequences": 0,
    }
    direct_reuse_checks: Dict[str, dict] = {}

    hops_path = CKPT_DIR / "stage1_hops.csv.gz"
    hops_header = "stage,regime,lam,chip_id,arm,budget,rep,seq_set,start_deg,seq_id,hop,cmd_deg,target_deg,meas_deg,signed_err_deg,abs_err_deg,r_ratio,pass,flag\n"

    with gzip.open(hops_path, "wt", encoding="utf-8", compresslevel=5) as gz_hops:
        gz_hops.write(hops_header)

        for regime in ("moderate", "strong"):
            reg_id = int(REGIMES[regime]["id"])
            W_np, _, w_hashes = generate_chips_seeded(
                ring["W_q4_np"], stage=1, regime_name=regime, role_name="confirm_chips", num_chips=STAGE1_N_CHIPS
            )
            assert not (set(w_hashes) & used_hashes), f"Stage 1 {regime} chip hash collision detected!"
            used_hashes.update(w_hashes)
            chip_manifest[regime] = {
                "n_chips": STAGE1_N_CHIPS,
                "array_sha256": sha256_array(W_np),
                "weight_sha256": w_hashes,
            }
            ckpt_arrays[f"W_hw_{regime}"] = W_np

            chip_ids_100 = list(range(STAGE1_N_CHIPS))
            reps_zero_100 = [0] * STAGE1_N_CHIPS
            C_zero = np.zeros((STAGE1_N_CHIPS, 2, 2), dtype=np.float32)
            d_zero = np.zeros((STAGE1_N_CHIPS, 2), dtype=np.float32)

            print(f"\n================ [Stage 1: {regime.upper()} (M={STAGE1_N_CHIPS})] ================")

            # -----------------------------------------------------------------
            # 1. B0 基线
            # -----------------------------------------------------------------
            rr_b0, hr_b0, ec_b0 = _evaluate_and_collect_arm(
                stage=1, regime=regime, lam=0.0, arm="B0", budget=0,
                W_runs=W_np, C_runs=C_zero, d_runs=d_zero,
                chip_ids=chip_ids_100, reps=reps_zero_100, ring=ring,
                s30_seq=s30_seq, old30_seq=old30_seq, gz_hops=gz_hops,
            )
            run_rows_all.extend(rr_b0)
            harm_rows_all.extend(hr_b0)
            costs["static_eval_trajectories"] += ec_b0["static_eval_trajs"]
            costs["dyn_eval_sequences"] += ec_b0["dyn_eval_seq_runs"]
            costs["harmonic64_trajectories"] += ec_b0["harmonic64_trajs"]
            print(
                f"  [B0      ] static={np.mean([r['static_pass'] for r in rr_b0])*100:5.1f}%, "
                f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr_b0])*100:5.2f}%"
            )

            # -----------------------------------------------------------------
            # 2. Direct4 与 Direct8 分开独立运行，并核对前四角重用结果
            # -----------------------------------------------------------------
            z_obs4, _ = run_hold_cd_mlx(W_np, C_zero, d_zero, TRAIN_ANGLES_DEG[:4], ring, lam=0.0, batch_size=100)
            z_obs8, _ = run_hold_cd_mlx(W_np, C_zero, d_zero, TRAIN_ANGLES_DEG, ring, lam=0.0, batch_size=100)
            costs["direct_obs_trajectories"] += STAGE1_N_CHIPS * (4 + 8)

            C_d4 = np.zeros((STAGE1_N_CHIPS, 2, 2), dtype=np.float32)
            C_d4_reuse = np.zeros((STAGE1_N_CHIPS, 2, 2), dtype=np.float32)
            C_d8 = np.zeros((STAGE1_N_CHIPS, 2, 2), dtype=np.float32)
            d4_fail = np.zeros(STAGE1_N_CHIPS, dtype=bool)
            d8_fail = np.zeros(STAGE1_N_CHIPS, dtype=bool)
            psi8_clean = np.full((STAGE1_N_CHIPS, 8), np.nan, dtype=np.float64)

            for cid in range(STAGE1_N_CHIPS):
                res4 = direct_from_z_safe(z_obs4[cid], K=4, bias=False)
                res4_r = direct_from_z_safe(z_obs8[cid, :4], K=4, bias=False)
                res8 = direct_from_z_safe(z_obs8[cid], K=8, bias=False)

                d4_fail[cid] = bool(res4["cal_failed"])
                d8_fail[cid] = bool(res8["cal_failed"])
                C_d4[cid] = res4["C"].astype(np.float32)
                C_d4_reuse[cid] = res4_r["C"].astype(np.float32)
                C_d8[cid] = res8["C"].astype(np.float32)
                if not res8["cal_failed"]:
                    psi8_clean[cid] = res8["psi_rad"]

                obs_rows.append(
                    {
                        "stage": 1,
                        "regime": regime,
                        "lam": 0.0,
                        "chip_id": cid,
                        "weight_sha256": w_hashes[cid],
                        "direct4_cal_failed": bool(res4["cal_failed"]),
                        "direct8_cal_failed": bool(res8["cal_failed"]),
                        "D8_deg_json": json.dumps([round(float(np.rad2deg(x)), 6) if np.isfinite(x) else None for x in res8["D_rad"]]),
                        "r8_ratio_json": json.dumps([round(float(x / ring["r_star"]), 6) for x in res8["r_obs"]]),
                        "D4_p": float(res4["C"][0, 0]),
                        "D4_q": float(res4["C"][0, 1]),
                        "D8_p": float(res8["C"][0, 0]),
                        "D8_q": float(res8["C"][0, 1]),
                        "D8_d1": 0.0,
                        "D8_d2": 0.0,
                        "risk_rms_deg": float(np.rad2deg(res8["risk_rad"])) if np.isfinite(res8["risk_rad"]) else float("nan"),
                        "raw_rms_deg": float(np.rad2deg(res8["raw_rms_rad"])) if np.isfinite(res8["raw_rms_rad"]) else float("nan"),
                        "max_abs_C_diff_D4_vs_D4reuse": float(np.max(np.abs(res4["C"] - res4_r["C"]))),
                        "max_abs_C_diff_D4_vs_D8": float(np.max(np.abs(res4["C"] - res8["C"]))),
                    }
                )

            direct_reuse_checks[regime] = {
                "max_abs_C_diff_D4_independent_vs_D4_reuse_first4": float(np.max(np.abs(C_d4 - C_d4_reuse))),
                "max_abs_C_diff_D4_vs_D8": float(np.max(np.abs(C_d4 - C_d8))),
                "direct4_cal_failed_count": int(np.sum(d4_fail)),
                "direct8_cal_failed_count": int(np.sum(d8_fail)),
            }
            ckpt_arrays[f"C_Direct4_{regime}"] = C_d4
            ckpt_arrays[f"C_Direct8_{regime}"] = C_d8
            ckpt_arrays[f"d_Direct_zero_{regime}"] = d_zero
            ckpt_arrays[f"z_obs8_{regime}"] = z_obs8

            for arm_name, C_mat, fail_m, b_cost in (
                ("Direct4", C_d4, d4_fail, 4),
                ("Direct8", C_d8, d8_fail, 8),
            ):
                rr_d, hr_d, ec_d = _evaluate_and_collect_arm(
                    stage=1, regime=regime, lam=0.0, arm=arm_name, budget=b_cost,
                    W_runs=W_np, C_runs=C_mat, d_runs=d_zero,
                    chip_ids=chip_ids_100, reps=reps_zero_100, ring=ring,
                    s30_seq=s30_seq, old30_seq=old30_seq, gz_hops=gz_hops,
                    cal_failed_mask=fail_m,
                )
                run_rows_all.extend(rr_d)
                harm_rows_all.extend(hr_d)
                costs["static_eval_trajectories"] += ec_d["static_eval_trajs"]
                costs["dyn_eval_sequences"] += ec_d["dyn_eval_seq_runs"]
                costs["harmonic64_trajectories"] += ec_d["harmonic64_trajs"]
                print(
                    f"  [{arm_name:<8}] static={np.mean([r['static_pass'] for r in rr_d])*100:5.1f}%, "
                    f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr_d])*100:5.2f}%, "
                    f"old30={np.mean([r['old30_seq_pass_rate'] for r in rr_d])*100:5.2f}%"
                )

            # -----------------------------------------------------------------
            # 3. 附加噪声诊断（σ=1°, 3°，每芯片 20 次，前四角共享噪声，仅复测 S30）
            # -----------------------------------------------------------------
            t_n0 = time.perf_counter()
            theta4 = np.arange(4, dtype=np.float64) * (np.pi / 4.0)
            theta8 = np.arange(8, dtype=np.float64) * (np.pi / 4.0)
            for s_idx_n, sigma_deg in enumerate(STAGE1_NOISE_SIGMAS_DEG):
                sigma_rad = float(np.deg2rad(sigma_deg))
                noise_arm_id = s_idx_n + 1  # 1 -> 1deg, 2 -> 3deg
                n_total = STAGE1_N_CHIPS * STAGE1_NOISE_REPS  # 2000
                C_n4 = np.zeros((n_total, 2, 2), dtype=np.float32)
                C_n8 = np.zeros((n_total, 2, 2), dtype=np.float32)
                d_n = np.zeros((n_total, 2), dtype=np.float32)
                W_n = np.repeat(W_np, STAGE1_NOISE_REPS, axis=0)
                fail_n = np.zeros(n_total, dtype=bool)

                for cid in range(STAGE1_N_CHIPS):
                    for nrep in range(STAGE1_NOISE_REPS):
                        flat_i = cid * STAGE1_NOISE_REPS + nrep
                        if d8_fail[cid]:
                            fail_n[flat_i] = True
                            continue
                        rng_n = make_rng(1, reg_id, ROLE_IDS["meas_noise"], chip_id=cid, arm_id=noise_arm_id, rep=nrep)
                        eps = rng_n.normal(0.0, sigma_rad, size=8)
                        psi_noisy = np.arctan2(
                            np.sin(psi8_clean[cid] + eps), np.cos(psi8_clean[cid] + eps)
                        )
                        c4_m, _, _ = direct(theta4, psi_noisy[:4], bias=False)
                        c8_m, _, _ = direct(theta8, psi_noisy, bias=False)
                        C_n4[flat_i] = c4_m.astype(np.float32)
                        C_n8[flat_i] = c8_m.astype(np.float32)

                dy_n4 = evaluate_dynamic_cd_mlx(W_n, C_n4, d_n, s30_seq, DYN_START_BASE_DEG, ring, lam=0.0, batch_size=250)
                dy_n8 = evaluate_dynamic_cd_mlx(W_n, C_n8, d_n, s30_seq, DYN_START_BASE_DEG, ring, lam=0.0, batch_size=250)
                costs["noise_diag_dyn_sequences"] += 2 * n_total * N_S30_SEQUENCES

                for cid in range(STAGE1_N_CHIPS):
                    sl = slice(cid * STAGE1_NOISE_REPS, (cid + 1) * STAGE1_NOISE_REPS)
                    c4_cnts = np.where(fail_n[sl], 0, dy_n4["dyn_seq_pass_count"][sl])
                    c8_cnts = np.where(fail_n[sl], 0, dy_n8["dyn_seq_pass_count"][sl])
                    noise_rows_all.append(
                        {
                            "regime": regime,
                            "sigma_deg": sigma_deg,
                            "chip_id": cid,
                            "n_reps": STAGE1_NOISE_REPS,
                            "D4_S30_pass_rate_mean": float(np.mean(c4_cnts) / N_S30_SEQUENCES),
                            "D4_S30_pass_rate_std": float(np.std(c4_cnts / N_S30_SEQUENCES, ddof=1)),
                            "D8_S30_pass_rate_mean": float(np.mean(c8_cnts) / N_S30_SEQUENCES),
                            "D8_S30_pass_rate_std": float(np.std(c8_cnts / N_S30_SEQUENCES, ddof=1)),
                            "D8_minus_D4_pp": float((np.mean(c8_cnts) - np.mean(c4_cnts)) / N_S30_SEQUENCES * 100.0),
                        }
                    )
                m4 = np.mean([r["D4_S30_pass_rate_mean"] for r in noise_rows_all if r["regime"] == regime and r["sigma_deg"] == sigma_deg]) * 100
                m8 = np.mean([r["D8_S30_pass_rate_mean"] for r in noise_rows_all if r["regime"] == regime and r["sigma_deg"] == sigma_deg]) * 100
                print(f"  [Noise {sigma_deg:.0f}°] D4 S30={m4:5.2f}%, D8 S30={m8:5.2f}% (D8-D4={m8-m4:+.2f} pp)")
            print(f"  [Noise diag elapsed: {time.perf_counter()-t_n0:.1f}s]")

            # -----------------------------------------------------------------
            # 4. SPSA 2 臂（B1_sym2, B1）× 5 种子 × 200 步（按 250 批并行，支持检查点续跑）
            # -----------------------------------------------------------------
            W_500 = np.tile(W_np, (STAGE1_N_REPS, 1, 1))  # [rep * 100 + chip_id]
            chip_ids_500 = [cid for _ in range(STAGE1_N_REPS) for cid in range(STAGE1_N_CHIPS)]
            reps_500 = [rep for rep in range(STAGE1_N_REPS) for _ in range(STAGE1_N_CHIPS)]

            for arm in ("B1_sym2", "B1"):
                a0, c0 = STAGE1_SPSA_HP[regime][arm]
                arm_ckpt = CKPT_DIR / f"stage1_spsa_{regime}_{arm}.npz"
                if arm_ckpt.exists():
                    loaded = np.load(arm_ckpt)
                    snaps = {50: loaded["theta_50"], 200: loaded["theta_200"]}
                    diags = {
                        step: {
                            k: loaded[f"{k}_{step}"]
                            for k in ("max_raw_step", "clip_steps", "clip_elems", "nonfinite_events")
                        }
                        for step in BUDGET_STEPS
                    }
                    train_sec = float(loaded["train_sec"][0])
                    print(f"  [{arm:<8}] Resumed from checkpoint {arm_ckpt.name}")
                else:
                    t_tr0 = time.perf_counter()
                    rad_500 = generate_rademacher_for_runs(
                        stage=1,
                        regime_id=reg_id,
                        arm_id=ARM_IDS_CONFIRM[arm],
                        chip_ids=chip_ids_500,
                        reps=reps_500,
                        dim=SPSA_PARAM_DIMS[arm],
                        total_steps=200,
                    )
                    snaps, diags = run_spsa_chunked(
                        W_500, arm, ring, a0=a0, c0=c0, rademacher_all=rad_500,
                        lam=0.0, total_steps=200, snapshot_steps=BUDGET_STEPS, batch_size=250,
                    )
                    train_sec = time.perf_counter() - t_tr0
                    np.savez_compressed(
                        arm_ckpt,
                        theta_50=snaps[50],
                        theta_200=snaps[200],
                        train_sec=np.array([train_sec], dtype=np.float64),
                        **{f"{k}_{st}": diags[st][k] for st in BUDGET_STEPS for k in diags[st]},
                    )

                costs["spsa_train_trajectories"] += STAGE1_N_CHIPS * STAGE1_N_REPS * 200 * TRAJ_PER_STEP
                for step_num in BUDGET_STEPS:
                    b_traj = step_num * TRAJ_PER_STEP
                    C_s, d_s = unpack_spsa_theta_to_Cd_np(arm, snaps[step_num])
                    rr_s, hr_s, ec_s = _evaluate_and_collect_arm(
                        stage=1, regime=regime, lam=0.0, arm=arm, budget=b_traj,
                        W_runs=W_500, C_runs=C_s, d_runs=d_s,
                        chip_ids=chip_ids_500, reps=reps_500, ring=ring,
                        s30_seq=s30_seq, old30_seq=old30_seq, gz_hops=gz_hops,
                        spsa_diag=diags[step_num],
                    )
                    run_rows_all.extend(rr_s)
                    harm_rows_all.extend(hr_s)
                    costs["static_eval_trajectories"] += ec_s["static_eval_trajs"]
                    costs["dyn_eval_sequences"] += ec_s["dyn_eval_seq_runs"]
                    costs["harmonic64_trajectories"] += ec_s["harmonic64_trajs"]
                    print(
                        f"  [{arm:<8} @{b_traj}] (train {train_sec:4.1f}s) "
                        f"static={np.mean([r['static_pass'] for r in rr_s])*100:5.1f}%, "
                        f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr_s])*100:5.2f}%, "
                        f"clips={int(np.sum(diags[step_num]['clip_steps']))}"
                    )

    # 校验阶段 1 校准轨迹精确一致
    assert costs["spsa_train_trajectories"] == 12800000
    assert costs["direct_obs_trajectories"] == 2400

    # 保存阶段 1 检查点与独立可审阅中间包
    np.savez_compressed(CKPT_DIR / "stage1_chips_and_direct.npz", **ckpt_arrays)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    s1_out = {
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_stage_start, 3),
        "peak_rss_mb": round(rss_mb, 2),
        "chip_manifest": chip_manifest,
        "direct_reuse_checks": direct_reuse_checks,
        "costs": costs,
        "observations": obs_rows,
        "by_run": run_rows_all,
        "harmonics": harm_rows_all,
        "noise_diagnostic": noise_rows_all,
    }
    (CKPT_DIR / "stage1_bundle.json").write_text(json.dumps(s1_out, ensure_ascii=False), encoding="utf-8")

    # 保存独立的阶段 1 可审阅摘要表
    s1_preview = {
        "completed_at_utc": s1_out["completed_at_utc"],
        "elapsed_sec": s1_out["elapsed_sec"],
        "peak_rss_mb": s1_out["peak_rss_mb"],
        "direct_reuse_checks": direct_reuse_checks,
        "costs": costs,
        "summary_by_regime_arm_budget": {},
    }
    for reg in ("moderate", "strong"):
        s1_preview["summary_by_regime_arm_budget"][reg] = {}
        for arm, bud in (("B0", 0), ("Direct4", 4), ("Direct8", 8), ("B1_sym2", 1600), ("B1_sym2", 6400), ("B1", 1600), ("B1", 6400)):
            sub = [r for r in run_rows_all if r["regime"] == reg and r["arm"] == arm and r["budget"] == bud]
            s1_preview["summary_by_regime_arm_budget"][reg][f"{arm}@{bud}"] = {
                "n_runs": len(sub),
                "static_pass_rate": float(np.mean([r["static_pass"] for r in sub])),
                "S30_seq_pass_rate_mean": float(np.mean([r["S30_seq_pass_rate"] for r in sub])),
                "old30_seq_pass_rate_mean": float(np.mean([r["old30_seq_pass_rate"] for r in sub])),
            }
    (RESULTS_DIR / "stage1_preview.json").write_text(
        json.dumps(s1_preview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n[v1.3 Stage 1] COMPLETE in {s1_out['elapsed_sec']}s (RSS={rss_mb:.1f}MB). Saved stage1_bundle.json & stage1_preview.json.")


if __name__ == "__main__":
    main()
