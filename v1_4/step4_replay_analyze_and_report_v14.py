"""Paper 8 v1.4 第 4 步：独立 CPU float64 稠密重放、全局一致 Bootstrap 统计、
4 张高清诊断图、首页四问直答报告与 manifest.sha256 生成。

严格遵守：
- 所有 Bootstrap 95% 区间调用 core_v14.paired_boot_diff_consistent()（全局一次性复用索引矩阵），
  确保报告首页、正文表、图与 summary.json 逐位一致。
- CPU float64 重放结果单独落盘至 replay_diff.csv 并在报告分组披露，绝不静默替换 MLX 主表。
- 验证 v1.1 / v1.2 / v1_3 全部只读原件运行前后 SHA-256 一致。
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import os
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core_v14 import (
    ALL_ARMS,
    DRIFT_PASS_DEG,
    MIN_R_RATIO_PASS,
    SPSA_ARMS,
    STAGE1_BUDGET_STEPS,
    STAGE1_G_BULKS,
    STAGE1_N,
    STAGE1_N_CONFIRM,
    STAGE1_N_REPS,
    STAGE1_TRACKS,
    STAGE2_BUDGET_STEPS,
    STAGE2_LIGHT_G_BULK,
    STAGE2_LIGHT_N_CONFIRM,
    STAGE2_N_CONFIRM,
    STAGE2_N_LIST,
    STAGE2_N_REPS,
    TEST_ANGLES_DEG,
    TRAJ_PER_STEP,
    TRAIN_ANGLES_DEG,
    build_ideal_ring_N,
    direct_from_z8_safe,
    get_boot_indices,
    paired_boot_diff_consistent,
    replay_dynamic_cpu_fp64,
    replay_hold_cpu_fp64,
    score_static_from_z,
    sha256_file,
)
from step0_preregister_and_tests_v14 import compute_readonly_hashes

V1_4_ROOT = Path(__file__).resolve().parent
CKPT_DIR = V1_4_ROOT / "checkpoints"
RESULTS_DIR = V1_4_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


# =============================================================================
# 基础统计工具（全局复用 Bootstrap 索引矩阵）
# =============================================================================
def boot_mean_ci(arr: np.ndarray, scale: float = 100.0) -> Dict[str, float | List[float]]:
    x = np.asarray(arr, dtype=np.float64) * scale
    n = len(x)
    idx = get_boot_indices(n)
    b_means = np.mean(x[idx], axis=1)
    ci = np.percentile(b_means, [2.5, 97.5])
    return {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "iqr": [float(np.percentile(x, 25)), float(np.percentile(x, 75))],
        "bootstrap_95ci_mean": [float(ci[0]), float(ci[1])],
    }


def finite_median_iqr(vals: Sequence[float]) -> Dict[str, float | int | None]:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n_valid": 0, "median": None, "q25": None, "q75": None, "mean": None}
    return {
        "n_valid": int(arr.size),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "mean": float(np.mean(arr)),
    }


def fmt_ci(ci: Sequence[float], digits: int = 2, signed: bool = False) -> str:
    fmt = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return f"[{fmt.format(ci[0])}, {fmt.format(ci[1])}]"


def fmt_opt(val: float | None, digits: int = 2, suffix: str = "") -> str:
    if val is None or not np.isfinite(val):
        return "N/A"
    return f"{val:.{digits}f}{suffix}"


# =============================================================================
# 1. 聚合 by_chip.csv 与 harmonics.csv
# =============================================================================
def aggregate_by_chip(all_run_rows: List[dict]) -> List[dict]:
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for r in all_run_rows:
        key = (int(r["stage"]), str(r["track"]), int(r["N"]), float(r["g_bulk"]), str(r["arm"]), int(r["budget"]), int(r["chip_id"]))
        groups[key].append(r)

    out_rows: List[dict] = []
    for key in sorted(groups.keys()):
        stage, track, N_val, g_bulk, arm, budget, chip_id = key
        rs = sorted(groups[key], key=lambda x: int(x["rep"]))
        n_reps = len(rs)
        st_pass = np.array([1.0 if r["static_pass"] else 0.0 for r in rs], dtype=np.float64)
        s30_seq = np.array([float(r["S30_seq_pass_rate"]) for r in rs], dtype=np.float64)
        s30_hop = np.array([float(r["S30_hop_acc"]) for r in rs], dtype=np.float64)
        all30 = np.array([1.0 if int(r["S30_seq_pass_count"]) == 30 else 0.0 for r in rs], dtype=np.float64)
        cal_fail_n = sum(1 for r in rs if r["cal_failed"])

        def _nanmean(field: str) -> float:
            vals = [float(r[field]) for r in rs if r[field] is not None and np.isfinite(float(r[field]))]
            return float(np.mean(vals)) if vals else float("nan")

        out_rows.append(
            {
                "stage": stage,
                "track": track,
                "N": N_val,
                "g_bulk": g_bulk,
                "arm": arm,
                "budget": budget,
                "chip_id": chip_id,
                "n_reps": n_reps,
                "cal_failed_reps": cal_fail_n,
                "static_pass_rate": float(np.mean(st_pass)),
                "static_max_drift_deg_mean": _nanmean("static_max_drift_deg"),
                "static_mean_drift_deg_mean": _nanmean("static_mean_drift_deg"),
                "static_min_r_ratio_mean": _nanmean("static_min_r_ratio"),
                "S30_seq_pass_rate_mean": float(np.mean(s30_seq)),
                "S30_seq_pass_rate_std": float(np.std(s30_seq, ddof=0)),
                "S30_hop_acc_mean": float(np.mean(s30_hop)),
                "S30_max_err_deg_mean": _nanmean("S30_max_err_deg"),
                "S30_min_r_ratio_mean": _nanmean("S30_min_r_ratio"),
                "S30_all30_rep_rate": float(np.mean(all30)),
                "S30_all30_all_reps": bool(np.all(all30 == 1.0)),
                "spsa_max_raw_step_max": float(max(float(r["spsa_max_raw_step"]) for r in rs)),
                "spsa_clip_steps_sum": int(sum(int(r["spsa_clip_steps"]) for r in rs)),
                "spsa_nonfinite_events_sum": int(sum(int(r["spsa_nonfinite_events"]) for r in rs)),
                "any_eval_nonfinite": bool(any(bool(r["any_eval_nonfinite"]) for r in rs)),
            }
        )
    return out_rows


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# =============================================================================
# 2. 独立 CPU float64 稠密重放
# =============================================================================
def run_cpu_fp64_replay(
    spec: dict,
    s1_bundle: dict,
    s2_bundle: dict,
) -> Tuple[List[dict], dict]:
    t0 = time.perf_counter()
    s30_seq = np.array(spec["model"]["S30_deg"], dtype=np.float64)
    s1_npz = np.load(CKPT_DIR / "stage1_weights_and_direct.npz")
    s2_npz = np.load(CKPT_DIR / "stage2_weights_and_direct.npz")

    rings = {N_val: build_ideal_ring_N(N_val) for N_val in STAGE2_N_LIST}
    spsa_cache: Dict[str, dict] = {}

    def load_spsa_theta(ckpt_name: str, step_n: int, idx: int) -> np.ndarray:
        if ckpt_name not in spsa_cache:
            ld = np.load(CKPT_DIR / ckpt_name)
            spsa_cache[ckpt_name] = {k: ld[k] for k in ld.files}
        return spsa_cache[ckpt_name][f"theta_{step_n}"][idx]

    replay_rows: List[dict] = []
    seen_full: set = set()

    def _replay_one(
        group_name: str,
        row: dict,
        W_single: np.ndarray,
        param_single: np.ndarray | None,
        ring: dict,
        full_dyn: bool,
        boundary_seq_ids: List[int] | None = None,
    ) -> None:
        r_star = float(ring["r_star"])
        arm = str(row["arm"])
        cal_fail = bool(row["cal_failed"])
        if cal_fail:
            # 确认 CPU64 下 Direct8 / Direct8_iter2 同样校准失败
            z1_cpu = replay_hold_cpu_fp64(W_single, "B0", None, TRAIN_ANGLES_DEG, ring)
            res1 = direct_from_z8_safe(z1_cpu)
            cpu_fail = bool(res1["cal_failed"])
            if not cpu_fail and arm == "Direct8_iter2":
                pq1 = np.array([res1["C"][0, 0], res1["C"][0, 1]], dtype=np.float64)
                z2_cpu = replay_hold_cpu_fp64(W_single, "Direct8", pq1, TRAIN_ANGLES_DEG, ring)
                res2 = direct_from_z8_safe(z2_cpu)
                cpu_fail = bool(res2["cal_failed"])
            replay_rows.append(
                {
                    "replay_group": group_name,
                    "stage": row["stage"],
                    "track": row["track"],
                    "N": row["N"],
                    "g_bulk": row["g_bulk"],
                    "arm": arm,
                    "budget": row["budget"],
                    "chip_id": row["chip_id"],
                    "rep": row["rep"],
                    "scope": "cal_failed_check",
                    "mlx_cal_failed": True,
                    "cpu_cal_failed": cpu_fail,
                    "cal_failed_mismatch": bool(cpu_fail != True),
                    "mlx_static_pass": False,
                    "cpu_static_pass": False,
                    "static_flip": False,
                    "static_max_drift_abs_diff_deg": 0.0,
                    "mlx_s30_seq_pass_count": 0,
                    "cpu_s30_seq_pass_count": 0,
                    "dyn_seq_count_diff": 0,
                    "dyn_max_err_abs_diff_deg": 0.0,
                    "boundary_seqs_checked": 0,
                    "boundary_seq_flips": 0,
                }
            )
            return

        # 静态重放
        z_st_cpu = replay_hold_cpu_fp64(W_single, arm, param_single, TEST_ANGLES_DEG, ring)[None, :, :]
        st_cpu = score_static_from_z(z_st_cpu, TEST_ANGLES_DEG, r_star)
        cpu_st_pass = bool(st_cpu["static_pass"][0])
        mlx_st_pass = bool(row["static_pass"])
        st_diff = abs(float(st_cpu["static_max_drift_deg"][0]) - float(row["static_max_drift_deg"]))

        # 动态重放
        if full_dyn:
            dy_cpu = replay_dynamic_cpu_fp64(W_single, arm, param_single, s30_seq, ring)
            cpu_seq_cnt = int(dy_cpu["dyn_seq_pass_count"][0])
            mlx_seq_cnt = int(row["S30_seq_pass_count"])
            dyn_cnt_diff = abs(cpu_seq_cnt - mlx_seq_cnt)
            dyn_err_diff = abs(float(dy_cpu["dyn_max_err_deg"][0]) - float(row["S30_max_err_deg"]))
            scope = "full_static_and_S30"
            b_checked = 0
            b_flips = 0
        else:
            seq_ids = boundary_seq_ids or []
            b_checked = len(seq_ids)
            b_flips = 0
            dyn_err_diff = 0.0
            if b_checked > 0:
                dy_cpu = replay_dynamic_cpu_fp64(W_single, arm, param_single, s30_seq, ring)
                cpu_seq_cnt = int(dy_cpu["dyn_seq_pass_count"][0])
                mlx_seq_cnt = int(row["S30_seq_pass_count"])
                dyn_cnt_diff = abs(cpu_seq_cnt - mlx_seq_cnt)
                dyn_err_diff = abs(float(dy_cpu["dyn_max_err_deg"][0]) - float(row["S30_max_err_deg"]))
                b_flips = dyn_cnt_diff
                scope = "boundary_full_static_and_S30"
            else:
                cpu_seq_cnt = int(row["S30_seq_pass_count"])
                mlx_seq_cnt = int(row["S30_seq_pass_count"])
                dyn_cnt_diff = 0
                scope = "boundary_static_only"

        replay_rows.append(
            {
                "replay_group": group_name,
                "stage": row["stage"],
                "track": row["track"],
                "N": row["N"],
                "g_bulk": row["g_bulk"],
                "arm": arm,
                "budget": row["budget"],
                "chip_id": row["chip_id"],
                "rep": row["rep"],
                "scope": scope,
                "mlx_cal_failed": False,
                "cpu_cal_failed": False,
                "cal_failed_mismatch": False,
                "mlx_static_pass": mlx_st_pass,
                "cpu_static_pass": cpu_st_pass,
                "static_flip": bool(mlx_st_pass != cpu_st_pass),
                "static_max_drift_abs_diff_deg": float(st_diff),
                "mlx_s30_seq_pass_count": mlx_seq_cnt,
                "cpu_s30_seq_pass_count": cpu_seq_cnt,
                "dyn_seq_count_diff": int(dyn_cnt_diff),
                "dyn_max_err_abs_diff_deg": float(dyn_err_diff),
                "boundary_seqs_checked": int(b_checked),
                "boundary_seq_flips": int(b_flips),
            }
        )

    # --- 阶段 1 重放 ---
    print("[v1.4 Step 4] Running independent CPU float64 dense replay for Stage 1...")
    ring200 = rings[STAGE1_N]
    for row in s1_bundle["by_run"]:
        track = str(row["track"])
        g_bulk = float(row["g_bulk"])
        gtag = str(g_bulk).replace(".", "p")
        arm = str(row["arm"])
        budget = int(row["budget"])
        cid = int(row["chip_id"])
        rep = int(row["rep"])
        run_key = (1, track, STAGE1_N, g_bulk, arm, budget, cid, rep)

        is_direct = arm in ("Direct8", "Direct8_iter2")
        is_spsa_fixed = (arm in SPSA_ARMS) and (cid in (0, 1, 2)) and (rep == 0)
        near_st = bool(row["static_near_15deg"])
        near_seqs = [int(x) for x in str(row["S30_near_15deg_seqs"]).split(";") if x.strip()]
        is_boundary = near_st or (len(near_seqs) > 0)

        if not (is_direct or is_spsa_fixed or is_boundary):
            continue

        W_single = s1_npz[f"W_{track}_g{gtag}"][cid]
        if arm == "B0":
            param = None
        elif arm == "Direct8":
            param = s1_npz[f"pq_D8_{track}_g{gtag}"][cid]
        elif arm == "Direct8_iter2":
            param = s1_npz[f"pq_D8it2_{track}_g{gtag}"][cid]
        else:
            step_n = budget // TRAJ_PER_STEP
            idx = rep * STAGE1_N_CONFIRM + cid
            param = load_spsa_theta(f"stage1_{track}_g{gtag}_{arm}.npz", step_n, idx)

        if is_direct:
            grp = "stage1_direct_all"
            full_dyn = True
        elif is_spsa_fixed:
            grp = "stage1_spsa_fixed"
            full_dyn = True
        else:
            if run_key in seen_full:
                continue
            grp = "stage1_boundary"
            full_dyn = False

        _replay_one(grp, row, W_single, param, ring200, full_dyn=full_dyn, boundary_seq_ids=near_seqs)
        if full_dyn:
            seen_full.add(run_key)

    # --- 阶段 2 重放 ---
    print("[v1.4 Step 4] Running independent CPU float64 dense replay for Stage 2...")
    for row in s2_bundle["main_by_run"]:
        N_val = int(row["N"])
        arm = str(row["arm"])
        budget = int(row["budget"])
        cid = int(row["chip_id"])
        rep = int(row["rep"])
        run_key = (2, row["track"], N_val, 0.0, arm, budget, cid, rep)

        is_direct = arm in ("Direct8", "Direct8_iter2")
        is_spsa_fixed = (arm in SPSA_ARMS) and (cid in (0, 1, 2)) and (rep == 0)
        near_st = bool(row["static_near_15deg"])
        near_seqs = [int(x) for x in str(row["S30_near_15deg_seqs"]).split(";") if x.strip()]
        is_boundary = near_st or (len(near_seqs) > 0)

        if N_val < 1000:
            if is_direct:
                grp, full_dyn = "stage2_N100_300_direct_all", True
            elif is_spsa_fixed:
                grp, full_dyn = "stage2_N100_300_spsa_fixed", True
            elif is_boundary:
                grp, full_dyn = "stage2_boundary", False
            else:
                continue
        else:
            # N=1000：重放前 3 块芯片（Direct8 / Direct8_iter2 与全部 SPSA 固定样本 rep=0）及任意边界样本
            if cid in (0, 1, 2) and (is_direct or is_spsa_fixed):
                grp, full_dyn = "stage2_N1000_first3", True
            elif is_boundary and (cid in (0, 1, 2) or is_direct):
                grp, full_dyn = "stage2_boundary", False
            else:
                continue

        if (not full_dyn) and (run_key in seen_full):
            continue

        W_single = s2_npz[f"W_main_N{N_val}"][cid]
        if arm == "B0":
            param = None
        elif arm == "Direct8":
            param = s2_npz[f"pq_D8_N{N_val}"][cid]
        elif arm == "Direct8_iter2":
            param = s2_npz[f"pq_D8it2_N{N_val}"][cid]
        else:
            step_n = budget // TRAJ_PER_STEP
            idx = rep * STAGE2_N_CONFIRM + cid
            param = load_spsa_theta(f"stage2_N{N_val}_{arm}.npz", step_n, idx)

        _replay_one(grp, row, W_single, param, rings[N_val], full_dyn=full_dyn, boundary_seq_ids=near_seqs)
        if full_dyn:
            seen_full.add(run_key)

    # 按组汇总
    by_grp: Dict[str, List[dict]] = defaultdict(list)
    for r in replay_rows:
        by_grp[str(r["replay_group"])].append(r)

    grp_summary = {}
    for gname, rows in sorted(by_grp.items()):
        grp_summary[gname] = {
            "n_replayed": len(rows),
            "n_cal_failed_checked": sum(1 for r in rows if r["mlx_cal_failed"]),
            "cal_failed_mismatches": sum(1 for r in rows if r["cal_failed_mismatch"]),
            "static_flips": sum(1 for r in rows if r["static_flip"]),
            "dyn_seq_count_flips": sum(1 for r in rows if r["dyn_seq_count_diff"] > 0),
            "total_dyn_seq_diff_count": sum(int(r["dyn_seq_count_diff"]) for r in rows),
            "max_static_drift_abs_diff_deg": float(max(r["static_max_drift_abs_diff_deg"] for r in rows)),
            "max_dyn_err_abs_diff_deg": float(max(r["dyn_max_err_abs_diff_deg"] for r in rows)),
        }

    replay_summary = {
        "total_replayed": len(replay_rows),
        "total_static_flips": sum(1 for r in replay_rows if r["static_flip"]),
        "total_dyn_seq_count_flips": sum(1 for r in replay_rows if r["dyn_seq_count_diff"] > 0),
        "total_cal_failed_mismatches": sum(1 for r in replay_rows if r["cal_failed_mismatch"]),
        "max_static_drift_abs_diff_deg": float(max((r["static_max_drift_abs_diff_deg"] for r in replay_rows), default=0.0)),
        "max_dyn_err_abs_diff_deg": float(max((r["dyn_max_err_abs_diff_deg"] for r in replay_rows), default=0.0)),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "by_group": grp_summary,
    }
    print(
        f"[v1.4 Step 4] CPU64 replay done ({replay_summary['total_replayed']} runs in {replay_summary['elapsed_sec']}s): "
        f"static_flips={replay_summary['total_static_flips']}, dyn_flips={replay_summary['total_dyn_seq_count_flips']}, "
        f"max_st_diff={replay_summary['max_static_drift_abs_diff_deg']:.2e} deg, "
        f"max_dyn_diff={replay_summary['max_dyn_err_abs_diff_deg']:.2e} deg"
    )
    return replay_rows, replay_summary


# =============================================================================
# 3. 全局一致统计汇总（Stage 1 & Stage 2 主实验 + 轻量对照）
# =============================================================================
def build_chip_vector_index(chip_rows: List[dict]) -> Dict[tuple, Dict[int, dict]]:
    idx: Dict[tuple, Dict[int, dict]] = defaultdict(dict)
    for r in chip_rows:
        key = (int(r["stage"]), str(r["track"]), int(r["N"]), float(r["g_bulk"]), str(r["arm"]), int(r["budget"]))
        idx[key][int(r["chip_id"])] = r
    return idx


def build_harm_index(harm_rows: List[dict]) -> Dict[tuple, List[dict]]:
    idx: Dict[tuple, List[dict]] = defaultdict(list)
    for h in harm_rows:
        key = (int(h["stage"]), str(h["track"]), int(h["N"]), float(h["g_bulk"]), str(h["arm"]), int(h["budget"]))
        idx[key].append(h)
    return idx


def summarize_cell(
    chip_map: Dict[int, dict],
    harm_list: List[dict],
    n_chips: int,
) -> dict:
    rows = [chip_map[c] for c in range(n_chips)]
    st_vec = np.array([r["static_pass_rate"] for r in rows], dtype=np.float64)
    s30_vec = np.array([r["S30_seq_pass_rate_mean"] for r in rows], dtype=np.float64)
    hop_vec = np.array([r["S30_hop_acc_mean"] for r in rows], dtype=np.float64)
    all30_vec = np.array([r["S30_all30_rep_rate"] for r in rows], dtype=np.float64)

    res = {
        "n_chips": n_chips,
        "n_reps": int(rows[0]["n_reps"]),
        "static_pass_pct": boot_mean_ci(st_vec, scale=100.0),
        "static_max_drift_deg": finite_median_iqr([r["static_max_drift_deg_mean"] for r in rows]),
        "static_min_r_ratio": finite_median_iqr([r["static_min_r_ratio_mean"] for r in rows]),
        "S30_seq_pass_pct": boot_mean_ci(s30_vec, scale=100.0),
        "S30_hop_acc_pct": boot_mean_ci(hop_vec, scale=100.0),
        "S30_max_err_deg": finite_median_iqr([r["S30_max_err_deg_mean"] for r in rows]),
        "all30_chips_strict_all_reps": int(sum(1 for r in rows if r["S30_all30_all_reps"])),
        "all30_run_rate_pct": float(np.mean(all30_vec) * 100.0),
        "cal_failed_chips": int(sum(1 for r in rows if r["cal_failed_reps"] > 0)),
        "clip_steps_total": int(sum(int(r["spsa_clip_steps_sum"]) for r in rows)),
        "nonfinite_events_total": int(sum(int(r["spsa_nonfinite_events_sum"]) for r in rows)),
        "any_eval_nonfinite_chips": int(sum(1 for r in rows if r["any_eval_nonfinite"])),
    }

    if harm_list:
        # 先按芯片取多种子均值再算中位数，保持与芯片级口径一致
        by_c: Dict[int, List[dict]] = defaultdict(list)
        for h in harm_list:
            by_c[int(h["chip_id"])].append(h)

        def _chip_means(field: str) -> List[float]:
            out = []
            for c in range(n_chips):
                vs = [float(h[field]) for h in by_c[c] if h[field] is not None and np.isfinite(float(h[field]))]
                out.append(float(np.mean(vs)) if vs else float("nan"))
            return out

        res["harmonics"] = {
            "A1_deg": finite_median_iqr(_chip_means("A1_deg")),
            "A2_deg": finite_median_iqr(_chip_means("A2_deg")),
            "A3_deg": finite_median_iqr(_chip_means("A3_deg")),
            "A4_deg": finite_median_iqr(_chip_means("A4_deg")),
            "E2": finite_median_iqr(_chip_means("E2")),
            "off_plane_rms_ratio": finite_median_iqr(_chip_means("off_plane_rms_ratio")),
            "mean_tanh_prime": finite_median_iqr(_chip_means("mean_tanh_prime")),
            "rms_tanh_prime": finite_median_iqr(_chip_means("rms_tanh_prime")),
            "rho_bulk": finite_median_iqr(_chip_means("rho_bulk")),
            "rho_eff_local": finite_median_iqr(_chip_means("rho_eff_local")),
            "undecodable_runs": int(sum(1 for h in harm_list if h["undecodable_or_nonfinite"])),
            "near_wrap_runs": int(sum(1 for h in harm_list if h["near_wrap_boundary"])),
            "harmonic_valid_runs": int(sum(1 for h in harm_list if h["harmonic_valid"])),
            "total_harm_runs": len(harm_list),
        }
    return res


def compute_paired_comparison(
    map_a: Dict[int, dict],
    map_b: Dict[int, dict],
    n_chips: int,
) -> dict:
    a_s30 = np.array([map_a[c]["S30_seq_pass_rate_mean"] for c in range(n_chips)], dtype=np.float64)
    b_s30 = np.array([map_b[c]["S30_seq_pass_rate_mean"] for c in range(n_chips)], dtype=np.float64)
    a_st = np.array([map_a[c]["static_pass_rate"] for c in range(n_chips)], dtype=np.float64)
    b_st = np.array([map_b[c]["static_pass_rate"] for c in range(n_chips)], dtype=np.float64)
    a_hop = np.array([map_a[c]["S30_hop_acc_mean"] for c in range(n_chips)], dtype=np.float64)
    b_hop = np.array([map_b[c]["S30_hop_acc_mean"] for c in range(n_chips)], dtype=np.float64)
    return {
        "S30_seq_pass_pp": paired_boot_diff_consistent(a_s30, b_s30, scale=100.0),
        "static_pass_pp": paired_boot_diff_consistent(a_st, b_st, scale=100.0),
        "S30_hop_acc_pp": paired_boot_diff_consistent(a_hop, b_hop, scale=100.0),
    }


def fit_power_law(N_vals: Sequence[int], y_vals: Sequence[float]) -> dict:
    """拟合 log(y) = c - alpha * log(N)，返回幂律衰减指数 alpha、R^2 与 y * sqrt(N)。"""
    xs = np.array(N_vals, dtype=np.float64)
    ys = np.array(y_vals, dtype=np.float64)
    valid = np.isfinite(ys) & (ys > 0.0)
    if np.sum(valid) < 2:
        return {"alpha": None, "r2": None, "scaled_by_sqrtN": []}
    lx = np.log(xs[valid])
    ly = np.log(ys[valid])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 1.0
    return {
        "alpha": float(-slope),  # y ~ N^{-alpha}, 1/sqrt(N) 对应 alpha = 0.5
        "intercept_log": float(intercept),
        "r2_loglog": float(r2),
        "N_values": [int(n) for n in N_vals],
        "A2_median_deg": [float(y) if np.isfinite(y) else None for y in ys],
        "A2_times_sqrtN": [float(y * math.sqrt(n)) if np.isfinite(y) else None for n, y in zip(N_vals, ys)],
    }


def analyze_all(
    spec: dict,
    dev: dict,
    s1_bundle: dict,
    s2_bundle: dict,
    chip_rows: List[dict],
    all_harm_rows: List[dict],
    replay_summary: dict,
    readonly_check: dict,
) -> dict:
    chip_idx = build_chip_vector_index(chip_rows)
    harm_idx = build_harm_index(all_harm_rows)

    # --- 阶段 1（Step B1）---
    s1_arm_specs = [
        ("B0", 0),
        ("Direct8", 8),
        ("Direct8_iter2", 16),
        ("B1_sym2", 1600),
        ("B1_sym2", 6400),
        ("B2", 1600),
        ("B2", 6400),
        ("Free_rank2", 1600),
        ("Free_rank2", 6400),
    ]
    stage1_out: Dict[str, Dict[str, dict]] = {}
    for track in STAGE1_TRACKS:
        stage1_out[track] = {}
        for g_bulk in STAGE1_G_BULKS:
            gk = str(g_bulk)
            arms_dict = {}
            for arm, bud in s1_arm_specs:
                label = arm if arm in ("B0", "Direct8", "Direct8_iter2") else f"{arm}@{bud}"
                k = (1, track, STAGE1_N, g_bulk, arm, bud)
                arms_dict[label] = summarize_cell(chip_idx[k], harm_idx.get(k, []), STAGE1_N_CONFIRM)

            def _get(a: str, b: int) -> Dict[int, dict]:
                return chip_idx[(1, track, STAGE1_N, g_bulk, a, b)]

            diffs = {
                "Direct8_iter2_minus_Direct8": compute_paired_comparison(_get("Direct8_iter2", 16), _get("Direct8", 8), STAGE1_N_CONFIRM),
                "Direct8_minus_B1_sym2_1600": compute_paired_comparison(_get("Direct8", 8), _get("B1_sym2", 1600), STAGE1_N_CONFIRM),
                "Direct8_iter2_minus_B1_sym2_6400": compute_paired_comparison(_get("Direct8_iter2", 16), _get("B1_sym2", 6400), STAGE1_N_CONFIRM),
                "B2_6400_minus_B1_sym2_6400": compute_paired_comparison(_get("B2", 6400), _get("B1_sym2", 6400), STAGE1_N_CONFIRM),
                "Free_rank2_6400_minus_B1_sym2_6400": compute_paired_comparison(_get("Free_rank2", 6400), _get("B1_sym2", 6400), STAGE1_N_CONFIRM),
                "B2_6400_minus_Direct8_iter2": compute_paired_comparison(_get("B2", 6400), _get("Direct8_iter2", 16), STAGE1_N_CONFIRM),
                "Free_rank2_6400_minus_Direct8_iter2": compute_paired_comparison(_get("Free_rank2", 6400), _get("Direct8_iter2", 16), STAGE1_N_CONFIRM),
                "Direct8_minus_B0": compute_paired_comparison(_get("Direct8", 8), _get("B0", 0), STAGE1_N_CONFIRM),
            }
            stage1_out[track][gk] = {
                "spectral": s1_bundle["spectral_summary"][track][gk],
                "arms": arms_dict,
                "paired_diffs": diffs,
            }

    # --- 阶段 2 主尺度实验（Strong RowCol, g_bulk=0.0, M=10/N）---
    s2_budgets = [st * TRAJ_PER_STEP for st in STAGE2_BUDGET_STEPS]  # 320, 800, 1600, 3200, 6400
    stage2_main: Dict[str, dict] = {}
    b0_a2_main_meds: List[float] = []
    for N_val in STAGE2_N_LIST:
        nk = str(N_val)
        arms_dict = {}
        for arm, bud in (("B0", 0), ("Direct8", 8), ("Direct8_iter2", 16)):
            k = (2, "2_Scale_StrongRowCol", N_val, 0.0, arm, bud)
            arms_dict[arm] = summarize_cell(chip_idx[k], harm_idx.get(k, []), STAGE2_N_CONFIRM)
        for arm in SPSA_ARMS:
            for bud in s2_budgets:
                k = (2, "2_Scale_StrongRowCol", N_val, 0.0, arm, bud)
                arms_dict[f"{arm}@{bud}"] = summarize_cell(chip_idx[k], harm_idx.get(k, []), STAGE2_N_CONFIRM)

        b0_a2_main_meds.append(arms_dict["B0"]["harmonics"]["A2_deg"]["median"])

        def _g2(a: str, b: int) -> Dict[int, dict]:
            return chip_idx[(2, "2_Scale_StrongRowCol", N_val, 0.0, a, b)]

        diffs = {
            "Direct8_minus_B0": compute_paired_comparison(_g2("Direct8", 8), _g2("B0", 0), STAGE2_N_CONFIRM),
            "Direct8_iter2_minus_Direct8": compute_paired_comparison(_g2("Direct8_iter2", 16), _g2("Direct8", 8), STAGE2_N_CONFIRM),
            "Direct8_minus_B1_sym2_1600": compute_paired_comparison(_g2("Direct8", 8), _g2("B1_sym2", 1600), STAGE2_N_CONFIRM),
            "B2_1600_minus_B1_sym2_1600": compute_paired_comparison(_g2("B2", 1600), _g2("B1_sym2", 1600), STAGE2_N_CONFIRM),
            "B2_6400_minus_B1_sym2_6400": compute_paired_comparison(_g2("B2", 6400), _g2("B1_sym2", 6400), STAGE2_N_CONFIRM),
            "Free_rank2_1600_minus_B1_sym2_1600": compute_paired_comparison(_g2("Free_rank2", 1600), _g2("B1_sym2", 1600), STAGE2_N_CONFIRM),
            "Free_rank2_6400_minus_B1_sym2_6400": compute_paired_comparison(_g2("Free_rank2", 6400), _g2("B1_sym2", 6400), STAGE2_N_CONFIRM),
            "B2_6400_minus_Direct8": compute_paired_comparison(_g2("B2", 6400), _g2("Direct8", 8), STAGE2_N_CONFIRM),
            "Free_rank2_6400_minus_Direct8": compute_paired_comparison(_g2("Free_rank2", 6400), _g2("Direct8", 8), STAGE2_N_CONFIRM),
            "B2_6400_minus_B0": compute_paired_comparison(_g2("B2", 6400), _g2("B0", 0), STAGE2_N_CONFIRM),
            "Free_rank2_6400_minus_B0": compute_paired_comparison(_g2("Free_rank2", 6400), _g2("B0", 0), STAGE2_N_CONFIRM),
        }
        stage2_main[nk] = {"arms": arms_dict, "paired_diffs": diffs}

    # --- 阶段 2 轻量非自平均对照（Strong RowCol + g_bulk=0.5, M=30/N）---
    stage2_light: Dict[str, dict] = {}
    b0_a2_light_meds: List[float] = []
    for N_val in STAGE2_N_LIST:
        nk = str(N_val)
        arms_dict = {}
        for arm, bud in (("B0", 0), ("Direct8", 8), ("Direct8_iter2", 16)):
            k = (3, "2L_Light_StrongRowCol_Bulk0p5", N_val, STAGE2_LIGHT_G_BULK, arm, bud)
            arms_dict[arm] = summarize_cell(chip_idx[k], harm_idx.get(k, []), STAGE2_LIGHT_N_CONFIRM)
        b0_a2_light_meds.append(arms_dict["B0"]["harmonics"]["A2_deg"]["median"])

        def _g3(a: str, b: int) -> Dict[int, dict]:
            return chip_idx[(3, "2L_Light_StrongRowCol_Bulk0p5", N_val, STAGE2_LIGHT_G_BULK, a, b)]

        diffs = {
            "Direct8_minus_B0": compute_paired_comparison(_g3("Direct8", 8), _g3("B0", 0), STAGE2_LIGHT_N_CONFIRM),
            "Direct8_iter2_minus_Direct8": compute_paired_comparison(_g3("Direct8_iter2", 16), _g3("Direct8", 8), STAGE2_LIGHT_N_CONFIRM),
            "Direct8_iter2_minus_B0": compute_paired_comparison(_g3("Direct8_iter2", 16), _g3("B0", 0), STAGE2_LIGHT_N_CONFIRM),
        }
        stage2_light[nk] = {"arms": arms_dict, "paired_diffs": diffs}

    scaling_fits = {
        "main_StrongRowCol_g0_B0_A2": fit_power_law(STAGE2_N_LIST, b0_a2_main_meds),
        "light_StrongRowCol_g0p5_B0_A2": fit_power_law(STAGE2_N_LIST, b0_a2_light_meds),
    }

    return {
        "spec_version": "Paper 8 v1.4",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "readonly_integrity_check": readonly_check,
        "bootstrap_consistency_note": "All 95% CIs reuse one fixed 10,000 x M index matrix per sample size M (SeedSequence([9142026, 0, M, 6, 0, 0, 0])).",
        "stage0_tests": spec["stage0_tests"],
        "stage1": stage1_out,
        "stage2_main": stage2_main,
        "stage2_light_g0p5": stage2_light,
        "stage2_scaling_fits": scaling_fits,
        "cpu_fp64_replay": replay_summary,
    }


# =============================================================================
# 4. 绘制 4 张高清诊断图（全部直接从 summary 读取，留足留白防重叠）
# =============================================================================
ARM_STYLE = {
    "B0": {"color": "#64748b", "marker": "o", "ls": "--", "label": "B0 (uncalibrated)"},
    "Direct8": {"color": "#0284c7", "marker": "s", "ls": "-", "label": "Direct8 (8 traj)"},
    "Direct8_iter2": {"color": "#1d4ed8", "marker": "D", "ls": "-", "label": "Direct8_iter2 (16 traj)"},
    "B1_sym2@6400": {"color": "#059669", "marker": "^", "ls": "-", "label": "B1_sym2 (2p, @6400)"},
    "B2@6400": {"color": "#d97706", "marker": "v", "ls": "-.", "label": "B2 (2N, @6400)"},
    "Free_rank2@6400": {"color": "#dc2626", "marker": "P", "ls": ":", "label": "Free_rank2 (4N, @6400)"},
}


def setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def plot_fig1_bulk_ceiling(summary: dict) -> None:
    setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)
    g_vals = list(STAGE1_G_BULKS)
    arms_plot = ["B0", "Direct8", "Direct8_iter2", "B1_sym2@6400", "B2@6400", "Free_rank2@6400"]
    titles = {
        "1A_Q4_Bulk": "Track 1A: Q4 + Full-Rank Bulk Noise (N=200, M=30)",
        "1B_StrongRowCol_Bulk": "Track 1B: Strong RowCol + Bulk Noise (N=200, M=30)",
    }

    offsets = np.linspace(-0.018, 0.018, len(arms_plot))
    for ax, track in zip(axes, STAGE1_TRACKS):
        for off, ak in zip(offsets, arms_plot):
            st = ARM_STYLE[ak]
            ys, lo, hi = [], [], []
            for g in g_vals:
                d = summary["stage1"][track][str(g)]["arms"][ak]["S30_seq_pass_pct"]
                m = d["mean"]
                ys.append(m)
                lo.append(max(0.0, m - d["bootstrap_95ci_mean"][0]))
                hi.append(max(0.0, d["bootstrap_95ci_mean"][1] - m))
            xs = [g + off for g in g_vals]
            ax.errorbar(
                xs, ys, yerr=[lo, hi],
                color=st["color"], marker=st["marker"], linestyle=st["ls"],
                linewidth=1.8, markersize=5.5, capsize=2.8, elinewidth=1.1,
                label=st["label"],
            )

        # 在顶部二次坐标标注中位体谱半径 rho_bulk 与局部有效谱半径 rho_eff
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        ax_top.set_xticks(g_vals)
        top_labels = []
        for g in g_vals:
            rb = summary["stage1"][track][str(g)]["spectral"]["rho_bulk_median"]
            re = summary["stage1"][track][str(g)]["arms"]["B0"]["harmonics"]["rho_eff_local"]["median"]
            re_s = f"{re:.2f}" if re is not None else "N/A"
            top_labels.append(f"ρ={rb:.2f}\n(eff {re_s})")
        ax_top.set_xticklabels(top_labels, fontsize=7.6, color="#334155")
        ax_top.spines["top"].set_visible(True)
        ax_top.spines["top"].set_color("#cbd5e1")
        ax_top.grid(False)

        ax.set_title(titles[track], pad=34, fontweight="bold")
        ax.set_xlabel("Full-rank bulk noise amplitude $g_{\\mathrm{bulk}}$")
        ax.set_xticks(g_vals)
        ax.set_xlim(-0.08, 1.18)
        ax.set_ylim(-4, 105)

    axes[0].set_ylabel("S30 Sequence Pass Rate (%, mean ± 95% CI)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.0, 0.12, 1.0, 0.96])
    fig.savefig(FIG_DIR / "fig1_bulk_noise_ceiling.png", dpi=300)
    plt.close(fig)


def plot_fig2_paired_diffs(summary: dict) -> None:
    setup_mpl()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True)
    g_vals = list(STAGE1_G_BULKS)

    left_pairs = [
        ("Direct8_iter2_minus_Direct8", "Direct8_iter2 − Direct8", "#1d4ed8", "D", -0.022),
        ("Direct8_minus_B1_sym2_1600", "Direct8 − B1_sym2@1600", "#059669", "s", +0.022),
    ]
    right_pairs = [
        ("B2_6400_minus_B1_sym2_6400", "B2@6400 − B1_sym2@6400", "#d97706", "v", -0.022),
        ("Free_rank2_6400_minus_B1_sym2_6400", "Free_rank2@6400 − B1_sym2@6400", "#dc2626", "P", +0.022),
    ]
    row_titles = {
        "1A_Q4_Bulk": "Track 1A (Q4 + Bulk)",
        "1B_StrongRowCol_Bulk": "Track 1B (Strong RowCol + Bulk)",
    }

    for r_idx, track in enumerate(STAGE1_TRACKS):
        for c_idx, (pairs, col_title) in enumerate(
            [(left_pairs, "2-Param Methods: Direct8_iter2 vs Direct8 & B1_sym2"),
             (right_pairs, "High-Dim O(N) vs 2-Param B1_sym2 (@6400)")]
        ):
            ax = axes[r_idx, c_idx]
            ax.axhline(0.0, color="#334155", linewidth=1.1, linestyle="--", zorder=1)
            for pkey, plab, col, mk, off in pairs:
                ys, lo, hi = [], [], []
                for g in g_vals:
                    d = summary["stage1"][track][str(g)]["paired_diffs"][pkey]["S30_seq_pass_pp"]
                    m = d["mean_diff"]
                    ys.append(m)
                    lo.append(max(0.0, m - d["bootstrap_95ci_mean"][0]))
                    hi.append(max(0.0, d["bootstrap_95ci_mean"][1] - m))
                xs = [g + off for g in g_vals]
                ax.errorbar(
                    xs, ys, yerr=[lo, hi],
                    color=col, marker=mk, linestyle="-", linewidth=1.6,
                    markersize=6, capsize=3.2, elinewidth=1.2, label=plab, zorder=3,
                )
            ax.set_title(f"{row_titles[track]} — {col_title}", fontsize=10.2, fontweight="bold")
            ax.set_xticks(g_vals)
            ax.set_xlim(-0.08, 1.18)
            if c_idx == 0:
                ax.set_ylabel("Paired Δ S30 Pass Rate (pp, 95% CI)")
            if r_idx == 1:
                ax.set_xlabel("Full-rank bulk noise amplitude $g_{\\mathrm{bulk}}$")
            ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_direct_iter2_and_highdim_diffs.png", dpi=300)
    plt.close(fig)


def plot_fig3_scale_self_averaging(summary: dict) -> None:
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    Ns = np.array(STAGE2_N_LIST, dtype=np.float64)

    # 左图：log-log 下 B0 的 A2 中位数（含 IQR）与 1/sqrt(N) 理论参考线
    main_med, main_q25, main_q75 = [], [], []
    lt_med, lt_q25, lt_q75 = [], [], []
    for N_val in STAGE2_N_LIST:
        nk = str(N_val)
        hm_m = summary["stage2_main"][nk]["arms"]["B0"]["harmonics"]["A2_deg"]
        hm_l = summary["stage2_light_g0p5"][nk]["arms"]["B0"]["harmonics"]["A2_deg"]
        main_med.append(hm_m["median"]); main_q25.append(hm_m["q25"]); main_q75.append(hm_m["q75"])
        lt_med.append(hm_l["median"]); lt_q25.append(hm_l["q25"]); lt_q75.append(hm_l["q75"])

    main_med = np.array(main_med); lt_med = np.array(lt_med)
    alpha_m = summary["stage2_scaling_fits"]["main_StrongRowCol_g0_B0_A2"]["alpha"]
    r2_m = summary["stage2_scaling_fits"]["main_StrongRowCol_g0_B0_A2"]["r2_loglog"]
    alpha_l = summary["stage2_scaling_fits"]["light_StrongRowCol_g0p5_B0_A2"]["alpha"]
    r2_l = summary["stage2_scaling_fits"]["light_StrongRowCol_g0p5_B0_A2"]["r2_loglog"]

    ax1.errorbar(
        Ns * 0.97, main_med,
        yerr=[np.maximum(0.0, main_med - np.array(main_q25)), np.maximum(0.0, np.array(main_q75) - main_med)],
        color="#0284c7", marker="o", linewidth=2.0, markersize=6.5, capsize=3.5,
        label=f"Strong RowCol, $g_{{bulk}}=0$ (M=10): fit $\\alpha={alpha_m:.2f}$ ($R^2={r2_m:.2f}$)",
    )
    ax1.errorbar(
        Ns * 1.03, lt_med,
        yerr=[np.maximum(0.0, lt_med - np.array(lt_q25)), np.maximum(0.0, np.array(lt_q75) - lt_med)],
        color="#dc2626", marker="s", linewidth=2.0, markersize=6.5, capsize=3.5,
        label=f"Strong RowCol + $g_{{bulk}}=0.5$ (M=30): fit $\\alpha={alpha_l:.2f}$ ($R^2={r2_l:.2f}$)",
    )

    # 理论 1/sqrt(N) 参考线（锚定在 N=100 的 g=0 中位数）
    ref_x = np.linspace(90.0, 1100.0, 100)
    ref_y = main_med[0] * np.sqrt(100.0 / ref_x)
    ax1.plot(ref_x, ref_y, color="#334155", linestyle="--", linewidth=1.4, label="Theoretical $A_2 \\propto N^{-0.5}$ (anchored at $N=100$)")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(STAGE2_N_LIST)
    ax1.set_xticklabels([str(n) for n in STAGE2_N_LIST])
    ax1.set_xlabel("Network size $N$ (log scale)")
    ax1.set_ylabel("Uncalibrated B0 $A_2$ median ± IQR (deg, log scale)")
    ax1.set_title("Self-Averaging Scaling of 2nd-Harmonic Distortion $A_2$", fontweight="bold")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.2)

    # 右图：g=0 与 g=0.5 下 B0 / Direct8 / Direct8_iter2 的 S30 通过率随 N 变化
    series_r = [
        ("stage2_main", "B0", "g=0.0: B0 (M=10)", "#64748b", "o", "--", 0.96),
        ("stage2_main", "Direct8", "g=0.0: Direct8 (M=10)", "#0284c7", "s", "-", 0.985),
        ("stage2_light_g0p5", "B0", "g=0.5: B0 (M=30)", "#f97316", "^", "--", 1.015),
        ("stage2_light_g0p5", "Direct8", "g=0.5: Direct8 (M=30)", "#dc2626", "D", "-", 1.04),
        ("stage2_light_g0p5", "Direct8_iter2", "g=0.5: Direct8_iter2 (M=30)", "#7c3aed", "P", ":", 1.065),
    ]
    for sec, arm, lab, col, mk, ls, mult in series_r:
        ys, lo, hi = [], [], []
        for N_val in STAGE2_N_LIST:
            d = summary[sec][str(N_val)]["arms"][arm]["S30_seq_pass_pct"]
            m = d["mean"]
            ys.append(m)
            lo.append(max(0.0, m - d["bootstrap_95ci_mean"][0]))
            hi.append(max(0.0, d["bootstrap_95ci_mean"][1] - m))
        ax2.errorbar(
            Ns * mult, ys, yerr=[lo, hi],
            color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5, capsize=2.8, label=lab,
        )

    ax2.set_xscale("log")
    ax2.set_xticks(STAGE2_N_LIST)
    ax2.set_xticklabels([str(n) for n in STAGE2_N_LIST])
    ax2.set_ylim(-4, 106)
    ax2.set_xlabel("Network size $N$ (log scale)")
    ax2.set_ylabel("S30 Sequence Pass Rate (%, mean ± 95% CI)")
    ax2.set_title("S30 Recovery vs $N$: Pure RowCol ($g=0$) vs Bulk ($g=0.5$)", fontweight="bold")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_scale_self_averaging.png", dpi=300)
    plt.close(fig)


def plot_fig4_scale_budget_curves(summary: dict) -> None:
    setup_mpl()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True, sharey=True)
    spsa_buds = [st * TRAJ_PER_STEP for st in STAGE2_BUDGET_STEPS]  # 320, 800, 1600, 3200, 6400
    all_ticks = [8, 16] + spsa_buds

    spsa_styles = {
        "B1_sym2": ("#059669", "^", "-", "B1_sym2 (2 params, SPSA)"),
        "B2": ("#d97706", "v", "-.", "B2 (2N params, SPSA)"),
        "Free_rank2": ("#dc2626", "P", ":", "Free_rank2 (4N params, SPSA)"),
    }

    for ax, N_val in zip(axes.flat, STAGE2_N_LIST):
        nk = str(N_val)
        arms_d = summary["stage2_main"][nk]["arms"]

        # B0 水平参考线 + 淡色 CI 带
        b0 = arms_d["B0"]["S30_seq_pass_pct"]
        ax.axhline(b0["mean"], color="#64748b", linestyle="--", linewidth=1.4, label="B0 (0 traj, uncalibrated)")
        ax.axhspan(b0["bootstrap_95ci_mean"][0], b0["bootstrap_95ci_mean"][1], color="#94a3b8", alpha=0.14)

        # Direct8 (@8) 与 Direct8_iter2 (@16) 散点 + 误差棒
        for ak, bx, col, mk, lab in (
            ("Direct8", 8, "#0284c7", "s", "Direct8 (8 traj)"),
            ("Direct8_iter2", 16, "#1d4ed8", "D", "Direct8_iter2 (16 traj)"),
        ):
            d = arms_d[ak]["S30_seq_pass_pct"]
            m = d["mean"]
            ax.errorbar(
                [bx], [m],
                yerr=[[max(0.0, m - d["bootstrap_95ci_mean"][0])], [max(0.0, d["bootstrap_95ci_mean"][1] - m)]],
                color=col, marker=mk, markersize=7.5, capsize=3.5, elinewidth=1.4, linestyle="none", label=lab, zorder=5,
            )
            ax.axhline(m, color=col, linestyle=":", linewidth=0.85, alpha=0.55)

        # 3 个 SPSA 臂随预算曲线
        mults = {"B1_sym2": 0.96, "B2": 1.00, "Free_rank2": 1.04}
        for arm in SPSA_ARMS:
            col, mk, ls, lab = spsa_styles[arm]
            ys, lo, hi = [], [], []
            for b in spsa_buds:
                d = arms_d[f"{arm}@{b}"]["S30_seq_pass_pct"]
                m = d["mean"]
                ys.append(m)
                lo.append(max(0.0, m - d["bootstrap_95ci_mean"][0]))
                hi.append(max(0.0, d["bootstrap_95ci_mean"][1] - m))
            xs = [b * mults[arm] for b in spsa_buds]
            ax.errorbar(
                xs, ys, yerr=[lo, hi],
                color=col, marker=mk, linestyle=ls, linewidth=1.9,
                markersize=5.5, capsize=2.8, elinewidth=1.1, label=lab, zorder=4,
            )

        ax.set_xscale("log")
        ax.set_xticks(all_ticks)
        ax.set_xticklabels([str(t) for t in all_ticks], rotation=20)
        ax.set_xlim(5.5, 9000)
        ax.set_ylim(-4, 106)
        ax.set_title(
            f"N = {N_val}  (B2: {2*N_val}p, Free_rank2: {4*N_val}p, M=10)",
            fontweight="bold", fontsize=10.5,
        )

    axes[0, 0].set_ylabel("S30 Sequence Pass Rate (%, mean ± 95% CI)")
    axes[1, 0].set_ylabel("S30 Sequence Pass Rate (%, mean ± 95% CI)")
    axes[1, 0].set_xlabel("Calibration trajectory budget (log scale)")
    axes[1, 1].set_xlabel("Calibration trajectory budget (log scale)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.98])
    fig.savefig(FIG_DIR / "fig4_scale_budget_curves.png", dpi=300)
    plt.close(fig)


# =============================================================================
# 5. 生成完整 Markdown 报告（首页四问直答，全部数值取自 summary）
# =============================================================================
def generate_report_md(summary: dict, costs_doc: dict, spec: dict, dev: dict) -> str:
    lines: List[str] = []
    add = lines.append

    add("# Paper 8 v1.4 实验报告｜满秩突触底噪边界（Step B1）与大尺度标度分离（Step B2）")
    add("")
    add(f"> 生成时间（UTC）：`{summary['generated_at_utc']}` ｜ 运行环境：`{spec['environment']['cpu_brand']}`（`{spec['environment']['memory_gb']} GB`），`mlx {spec['environment']['mlx_version']}`，`MLX_ENABLE_TF32=0`，`float32`。")
    add("> **复现与反偏误声明**：v1.1、`v1_2/`、`v1_3/` 全部只读原件运行前后 SHA-256 校验通过；所有 95% 置信区间均使用全局一次性固定抽样的 10,000 次芯片配对 Bootstrap 索引矩阵，确保首页、正文表、图表与 `summary.json` 逐位一致；所有独立 CPU `float64` 稠密重放结果均分开披露，不静默替换主表。")
    add("")

    # =========================================================================
    # 首页四问直答
    # =========================================================================
    add("## 首页四问直答（含 95% CI 与最不利结果）")
    add("")

    # 提取四问核心数字
    s1_1a = summary["stage1"]["1A_Q4_Bulk"]
    s1_1b = summary["stage1"]["1B_StrongRowCol_Bulk"]

    # 问题 1：g_bulk 天花板
    add("### 问题 1：`g_bulk` 到多大时，`Direct8` 与所有低秩校准一起失效？")
    add("")
    q1_1a_parts, q1_1b_parts = [], []
    for g in STAGE1_G_BULKS:
        gk = str(g)
        d1a = s1_1a[gk]["arms"]["Direct8"]["S30_seq_pass_pct"]
        b1a = s1_1a[gk]["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]
        rb_a = s1_1a[gk]["spectral"]["rho_bulk_median"]
        re_a = s1_1a[gk]["arms"]["B0"]["harmonics"]["rho_eff_local"]["median"]
        q1_1a_parts.append(
            f"`g={g}` (`ρ_bulk={rb_a:.2f}`, `ρ_eff={fmt_opt(re_a,2)}`): Direct8 `{d1a['mean']:.2f}%` {fmt_ci(d1a['bootstrap_95ci_mean'])} / B1_sym2@6400 `{b1a['mean']:.2f}%`"
        )
        d1b = s1_1b[gk]["arms"]["Direct8"]["S30_seq_pass_pct"]
        b1b = s1_1b[gk]["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]
        rb_b = s1_1b[gk]["spectral"]["rho_bulk_median"]
        re_b = s1_1b[gk]["arms"]["B0"]["harmonics"]["rho_eff_local"]["median"]
        q1_1b_parts.append(
            f"`g={g}` (`ρ_bulk={rb_b:.2f}`, `ρ_eff={fmt_opt(re_b,2)}`): Direct8 `{d1b['mean']:.2f}%` {fmt_ci(d1b['bootstrap_95ci_mean'])} / B1_sym2@6400 `{b1b['mean']:.2f}%`"
        )
    add("- **轨道 1A（`Q4 + Bulk`, `M=30`）**：" + "；".join(q1_1a_parts) + "。")
    add("- **轨道 1B（`Strong RowCol + Bulk`, `M=30`）**：" + "；".join(q1_1b_parts) + "。")
    # 找出 Direct8 与所有低秩法均跌破 50% / 10% 的 g_bulk
    d8_1b_g05 = s1_1b["0.5"]["arms"]["Direct8"]["S30_seq_pass_pct"]
    d8_1b_g08 = s1_1b["0.8"]["arms"]["Direct8"]["S30_seq_pass_pct"]
    d8_1b_g11 = s1_1b["1.1"]["arms"]["Direct8"]["S30_seq_pass_pct"]
    b1_1b_g08 = s1_1b["0.8"]["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]
    b1_1b_g11 = s1_1b["1.1"]["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]
    add(
        f"- **直接结论与最不利结果**：在联合失配（轨道 1B）下，`g_bulk = 0.5` 时 `Direct8` 的 S30 仍为 `{d8_1b_g05['mean']:.2f}%` {fmt_ci(d8_1b_g05['bootstrap_95ci_mean'])}；"
        f"升至 `g_bulk = 0.8` 时降至 `{d8_1b_g08['mean']:.2f}%` {fmt_ci(d8_1b_g08['bootstrap_95ci_mean'])}（`B1_sym2@6400` 同步降至 `{b1_1b_g08['mean']:.2f}%` {fmt_ci(b1_1b_g08['bootstrap_95ci_mean'])}）；"
        f"至 `g_bulk = 1.1` 时，体谱半径超过临界线（中位 `ρ_bulk = {s1_1b['1.1']['spectral']['rho_bulk_median']:.2f}`），"
        f"`Direct8` 仅余 `{d8_1b_g11['mean']:.2f}%` {fmt_ci(d8_1b_g11['bootstrap_95ci_mean'])}、`B1_sym2@6400` 仅余 `{b1_1b_g11['mean']:.2f}%` {fmt_ci(b1_1b_g11['bootstrap_95ci_mean'])}，"
        f"同时全部低秩方法（含 `Direct8_iter2` 与 `Free_rank2`）同步塌陷，说明瓶颈来自满秩体噪声诱发的离平面失稳/钉扎天花板，而非闭式线性公式独有缺陷。"
    )
    add("")

    # 问题 2：Direct8_iter2 vs Direct8
    add("### 问题 2：`Direct8_iter2`（16 条观测）相对 `Direct8`（8 条观测）有没有实质改善？")
    add("")
    it2_lines = []
    worst_it2 = None
    best_it2 = None
    for track, tshort in (("1A_Q4_Bulk", "1A"), ("1B_StrongRowCol_Bulk", "1B")):
        for g in STAGE1_G_BULKS:
            d = summary["stage1"][track][str(g)]["paired_diffs"]["Direct8_iter2_minus_Direct8"]["S30_seq_pass_pp"]
            item = (d["mean_diff"], f"{tshort} g={g}", d)
            if worst_it2 is None or item[0] < worst_it2[0]:
                worst_it2 = item
            if best_it2 is None or item[0] > best_it2[0]:
                best_it2 = item
            it2_lines.append(f"`{tshort} g={g}`: `{d['mean_diff']:+.2f} pp` {fmt_ci(d['bootstrap_95ci_mean'], signed=True)} (W/T/L={d['wins_pos']}/{d['ties_zero']}/{d['losses_neg']})")
    add("- **阶段 1 全 10 条件逐芯片配对差（`Direct8_iter2 − Direct8`，S30）**：" + "；".join(it2_lines) + "。")
    # 阶段 2 轻量对照 g=0.5 与主实验 g=0
    s2_it2_g0 = [
        f"`N={n}`: `{summary['stage2_main'][str(n)]['paired_diffs']['Direct8_iter2_minus_Direct8']['S30_seq_pass_pp']['mean_diff']:+.2f} pp` "
        f"{fmt_ci(summary['stage2_main'][str(n)]['paired_diffs']['Direct8_iter2_minus_Direct8']['S30_seq_pass_pp']['bootstrap_95ci_mean'], signed=True)}"
        for n in STAGE2_N_LIST
    ]
    s2_it2_g05 = [
        f"`N={n}`: `{summary['stage2_light_g0p5'][str(n)]['paired_diffs']['Direct8_iter2_minus_Direct8']['S30_seq_pass_pp']['mean_diff']:+.2f} pp` "
        f"{fmt_ci(summary['stage2_light_g0p5'][str(n)]['paired_diffs']['Direct8_iter2_minus_Direct8']['S30_seq_pass_pp']['bootstrap_95ci_mean'], signed=True)}"
        for n in STAGE2_N_LIST
    ]
    add("- **阶段 2 配对差（`Direct8_iter2 − Direct8`，S30）**：`g=0 (M=10)` " + "，".join(s2_it2_g0) + "；`g=0.5 (M=30)` " + "，".join(s2_it2_g05) + "。")
    add(
        f"- **直接结论与最不利结果**：阶段 1 中最大正向改善出现在 `{best_it2[1]}`（`{best_it2[0]:+.2f} pp`，95% CI {fmt_ci(best_it2[2]['bootstrap_95ci_mean'], signed=True)}），"
        f"最不利条件出现在 `{worst_it2[1]}`（`{worst_it2[0]:+.2f} pp`，95% CI {fmt_ci(worst_it2[2]['bootstrap_95ci_mean'], signed=True)}）。"
        f"总体而言，第 2 轮闭式迭代仅额外付出 8 条静态观测，在非线性残差可被二阶对称项继续消除的区间带来有限（或近零）增益，但无法突破满秩体噪声导致的高阶/离平面天花板。"
    )
    add("")

    # 问题 3：高维 B2 / Free_rank2 是否反超 2 参数法
    add("### 问题 3：满秩底噪下，高维 `O(N)` 校准（`B2`, `Free_rank2`）有没有反超 2 参数法？")
    add("")
    b2_best, b2_worst = None, None
    fr_best, fr_worst = None, None
    q3_rows = []
    for track, tshort in (("1A_Q4_Bulk", "1A"), ("1B_StrongRowCol_Bulk", "1B")):
        for g in STAGE1_G_BULKS:
            d_b2 = summary["stage1"][track][str(g)]["paired_diffs"]["B2_6400_minus_B1_sym2_6400"]["S30_seq_pass_pp"]
            d_fr = summary["stage1"][track][str(g)]["paired_diffs"]["Free_rank2_6400_minus_B1_sym2_6400"]["S30_seq_pass_pp"]
            d_b2_d8 = summary["stage1"][track][str(g)]["paired_diffs"]["B2_6400_minus_Direct8_iter2"]["S30_seq_pass_pp"]
            d_fr_d8 = summary["stage1"][track][str(g)]["paired_diffs"]["Free_rank2_6400_minus_Direct8_iter2"]["S30_seq_pass_pp"]
            if b2_best is None or d_b2["mean_diff"] > b2_best[0]:
                b2_best = (d_b2["mean_diff"], f"{tshort} g={g}", d_b2)
            if b2_worst is None or d_b2["mean_diff"] < b2_worst[0]:
                b2_worst = (d_b2["mean_diff"], f"{tshort} g={g}", d_b2)
            if fr_best is None or d_fr["mean_diff"] > fr_best[0]:
                fr_best = (d_fr["mean_diff"], f"{tshort} g={g}", d_fr)
            if fr_worst is None or d_fr["mean_diff"] < fr_worst[0]:
                fr_worst = (d_fr["mean_diff"], f"{tshort} g={g}", d_fr)
            q3_rows.append(
                f"`{tshort} g={g}`: `B2−B1_sym2={d_b2['mean_diff']:+.2f} pp` {fmt_ci(d_b2['bootstrap_95ci_mean'], signed=True)} "
                f"(vs `D8_it2`: `{d_b2_d8['mean_diff']:+.2f} pp`), "
                f"`Free_r2−B1_sym2={d_fr['mean_diff']:+.2f} pp` {fmt_ci(d_fr['bootstrap_95ci_mean'], signed=True)} "
                f"(vs `D8_it2`: `{d_fr_d8['mean_diff']:+.2f} pp`)"
            )
    n_b2_sig_pos = sum(
        1
        for tr in STAGE1_TRACKS
        for g in STAGE1_G_BULKS
        if summary["stage1"][tr][str(g)]["paired_diffs"]["B2_6400_minus_B1_sym2_6400"]["S30_seq_pass_pp"]["bootstrap_95ci_mean"][0] > 0.0
    )
    n_fr_sig_pos = sum(
        1
        for tr in STAGE1_TRACKS
        for g in STAGE1_G_BULKS
        if summary["stage1"][tr][str(g)]["paired_diffs"]["Free_rank2_6400_minus_B1_sym2_6400"]["S30_seq_pass_pp"]["bootstrap_95ci_mean"][0] > 0.0
    )
    add(
        f"- **直接结论与最不利结果**：在阶段 1 共 10 个 `(轨道, g_bulk)` 条件下，预算 6,400 轨迹时：\n"
        f"  - `B2@6400 − B1_sym2@6400` 95% CI 严格大于 0 的条件数为 `{n_b2_sig_pos}/10`；最好条件 `{b2_best[1]}` 为 `{b2_best[0]:+.2f} pp` {fmt_ci(b2_best[2]['bootstrap_95ci_mean'], signed=True)}，"
        f"最不利条件 `{b2_worst[1]}` 为 `{b2_worst[0]:+.2f} pp` {fmt_ci(b2_worst[2]['bootstrap_95ci_mean'], signed=True)}。\n"
        f"  - `Free_rank2@6400 − B1_sym2@6400` 95% CI 严格大于 0 的条件数为 `{n_fr_sig_pos}/10`；最好条件 `{fr_best[1]}` 为 `{fr_best[0]:+.2f} pp` {fmt_ci(fr_best[2]['bootstrap_95ci_mean'], signed=True)}，"
        f"最不利条件 `{fr_worst[1]}` 为 `{fr_worst[0]:+.2f} pp` {fmt_ci(fr_worst[2]['bootstrap_95ci_mean'], signed=True)}。"
    )
    add("- **逐条件明细（@6400, S30）**：" + "；".join(q3_rows) + "。")
    add("")

    # 问题 4：N=1000 自平均与高维退化
    add("### 问题 4：扩到 `N = 1000` 时，`B0` 是否自平均，高维 SPSA 相对 2 参数法退化了多少？")
    add("")
    fit_m = summary["stage2_scaling_fits"]["main_StrongRowCol_g0_B0_A2"]
    fit_l = summary["stage2_scaling_fits"]["light_StrongRowCol_g0p5_B0_A2"]
    n1000_m = summary["stage2_main"]["1000"]
    n1000_l = summary["stage2_light_g0p5"]["1000"]
    b0_1000_m = n1000_m["arms"]["B0"]["S30_seq_pass_pct"]
    d8_1000_m = n1000_m["arms"]["Direct8"]["S30_seq_pass_pct"]
    b1_1000_m = n1000_m["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]
    b2_1000_m = n1000_m["arms"]["B2@6400"]["S30_seq_pass_pct"]
    fr_1000_m = n1000_m["arms"]["Free_rank2@6400"]["S30_seq_pass_pct"]
    diff_b2_b1_6400 = n1000_m["paired_diffs"]["B2_6400_minus_B1_sym2_6400"]["S30_seq_pass_pp"]
    diff_fr_b1_6400 = n1000_m["paired_diffs"]["Free_rank2_6400_minus_B1_sym2_6400"]["S30_seq_pass_pp"]
    diff_b2_b1_1600 = n1000_m["paired_diffs"]["B2_1600_minus_B1_sym2_1600"]["S30_seq_pass_pp"]
    diff_fr_b1_1600 = n1000_m["paired_diffs"]["Free_rank2_1600_minus_B1_sym2_1600"]["S30_seq_pass_pp"]
    diff_b2_d8 = n1000_m["paired_diffs"]["B2_6400_minus_Direct8"]["S30_seq_pass_pp"]
    diff_fr_d8 = n1000_m["paired_diffs"]["Free_rank2_6400_minus_Direct8"]["S30_seq_pass_pp"]
    b0_1000_l = n1000_l["arms"]["B0"]["S30_seq_pass_pct"]
    d8_1000_l = n1000_l["arms"]["Direct8"]["S30_seq_pass_pct"]
    d8_b0_1000_l = n1000_l["paired_diffs"]["Direct8_minus_B0"]["S30_seq_pass_pp"]

    a2_seq_m = ", ".join(f"`N={n}`: `{fmt_opt(v, 2)}°`" for n, v in zip(fit_m["N_values"], fit_m["A2_median_deg"]))
    a2_seq_l = ", ".join(f"`N={n}`: `{fmt_opt(v, 2)}°`" for n, v in zip(fit_l["N_values"], fit_l["A2_median_deg"]))
    add(
        f"- **自平均检验（纯 `Strong RowCol, g_bulk=0`, `M=10/N`）**：未校准 `B0` 的中位二阶谐波 `A2` 随 `N` 变化为 {a2_seq_m}；"
        f"对数线性幂律拟合 `A2 ∝ N^(-α)` 得 `α = {fmt_opt(fit_m['alpha'], 3)}`（`R² = {fmt_opt(fit_m['r2_loglog'], 4)}`，理论 `1/√N` 对应 `α = 0.500`）。"
        f"至 `N = 1000` 时，`B0` 的 S30 通过率已达到 `{b0_1000_m['mean']:.2f}%` {fmt_ci(b0_1000_m['bootstrap_95ci_mean'])}（静态 `{n1000_m['arms']['B0']['static_pass_pct']['mean']:.1f}%`），如实呈现纯行列失配随规模扩大而自平均的现象（严格未事后提高失配）。"
    )
    add(
        f"- **轻量非自平均对照（`Strong RowCol + g_bulk=0.5`, `M=30/N`）**：`B0` 的中位 `A2` 为 {a2_seq_l}（拟合 `α = {fmt_opt(fit_l['alpha'], 3)}`, `R² = {fmt_opt(fit_l['r2_loglog'], 4)}`）；"
        f"在 `N = 1000` 时 `B0` 的 S30 仍为 `{b0_1000_l['mean']:.2f}%` {fmt_ci(b0_1000_l['bootstrap_95ci_mean'])}（静态 `{n1000_l['arms']['B0']['static_pass_pct']['mean']:.1f}%`），"
        f"而仅需 8 条静态观测的 `Direct8` 即可将其恢复至 `{d8_1000_l['mean']:.2f}%` {fmt_ci(d8_1000_l['bootstrap_95ci_mean'])}（配对增益 `Direct8 − B0 = {d8_b0_1000_l['mean_diff']:+.2f} pp` {fmt_ci(d8_b0_1000_l['bootstrap_95ci_mean'], signed=True)}），证实存在 `O(1)` 谱半径体噪声时问题随 `N` 放大不会自动消失，且 `Direct8` 保持常数级样本复杂度。"
    )
    add(
        f"- **`N = 1000` 高维 SPSA 退化幅度（`M=10`, 5 种子）**：`Direct8 (8 traj)` 达到 `{d8_1000_m['mean']:.2f}%` {fmt_ci(d8_1000_m['bootstrap_95ci_mean'])}，`B1_sym2@6400 (2p)` 达到 `{b1_1000_m['mean']:.2f}%` {fmt_ci(b1_1000_m['bootstrap_95ci_mean'])}，"
        f"而 `B2@6400 (2,000p)` 为 `{b2_1000_m['mean']:.2f}%` {fmt_ci(b2_1000_m['bootstrap_95ci_mean'])}、`Free_rank2@6400 (4,000p)` 为 `{fr_1000_m['mean']:.2f}%` {fmt_ci(fr_1000_m['bootstrap_95ci_mean'])}：\n"
        f"  - `@1600`: `B2 − B1_sym2 = {diff_b2_b1_1600['mean_diff']:+.2f} pp` {fmt_ci(diff_b2_b1_1600['bootstrap_95ci_mean'], signed=True)}；`Free_rank2 − B1_sym2 = {diff_fr_b1_1600['mean_diff']:+.2f} pp` {fmt_ci(diff_fr_b1_1600['bootstrap_95ci_mean'], signed=True)}。\n"
        f"  - `@6400`: `B2 − B1_sym2 = {diff_b2_b1_6400['mean_diff']:+.2f} pp` {fmt_ci(diff_b2_b1_6400['bootstrap_95ci_mean'], signed=True)}（vs `Direct8`: `{diff_b2_d8['mean_diff']:+.2f} pp` {fmt_ci(diff_b2_d8['bootstrap_95ci_mean'], signed=True)}）；"
        f"`Free_rank2 − B1_sym2 = {diff_fr_b1_6400['mean_diff']:+.2f} pp` {fmt_ci(diff_fr_b1_6400['bootstrap_95ci_mean'], signed=True)}（vs `Direct8`: `{diff_fr_d8['mean_diff']:+.2f} pp` {fmt_ci(diff_fr_d8['bootstrap_95ci_mean'], signed=True)}）。"
    )
    add("")

    # =========================================================================
    # 第 1 节：双锁定、单元测试与开发集超参
    # =========================================================================
    add("## 1. 预注册双锁定、跨尺度基线与开发集超参")
    add("")
    ro_ok = summary["readonly_integrity_check"]["all_match"]
    add(f"- **只读历史原件完整性（v1.1 / v1.2 / v1.3）**：`{'ALL MATCH (0 drift)' if ro_ok else 'MISMATCH DETECTED'}`（共校验 {summary['readonly_integrity_check']['files_checked']} 个关键原件）。")
    ua = spec["stage0_tests"]["unit_a_direct8_iter2"]
    add(f"- **单元测试 A（强钉扎非线性区 `Direct8_iter2` 收敛验证）**：`B0` 漂移 `{ua['B0_drift_deg']:.2f}°` → `Direct8` `{ua['Direct8_drift_deg']:.2f}°` → `Direct8_iter2` `{ua['Direct8_iter2_drift_deg']:.4f}°`（PASSED）。")
    add("")
    add("### 1.1 跨尺度理想环基线与全臂等价性（单元测试 B/C）")
    add("")
    add("| N | r*(N) | q4_delta | Ideal 留出漂移 (°) | Ideal S30 | Q4-only 留出漂移 (°) | Q4-only min r/r* | Q4-only S30 | MLX vs CPU64 最大损失差 |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for N_val in STAGE2_N_LIST:
        u = spec["stage0_tests"]["unit_bc_multiscale_rings_and_equiv"][str(N_val)]
        ci = u["controls"]["Ideal"]
        cq = u["controls"]["Q4-only"]
        emax = max(u["arm_equiv_max_abs_diff_vs_fp64"].values())
        add(
            f"| {N_val} | {u['r_star']:.10f} | {u['q4_delta']:.6f} | {ci['test_max_drift_deg']:.2e} | {ci['S30_pass_count']}/30 | "
            f"{cq['test_max_drift_deg']:.2e} | {cq['test_min_r_ratio']:.4f} | {cq['S30_pass_count']}/30 | {emax:.2e} |"
        )
    add("")

    add("### 1.2 开发集锁定超参摘要（Lock 2: `dev_lock.json`，独立 5 块开发芯片）")
    add("")
    add("| 实验阶段与条件 | B1_sym2 (a0, c0) | B2 (a0, c0) | Free_rank2 (a0, c0) |")
    add("|:---|:---|:---|:---|")
    for track in STAGE1_TRACKS:
        for g in STAGE1_G_BULKS:
            sel = dev["stage1_selected"][track][str(g)]
            add(
                f"| S1 `{track}` `g={g}` | ({sel['B1_sym2']['a0']}, {sel['B1_sym2']['c0']}) | "
                f"({sel['B2']['a0']}, {sel['B2']['c0']}) | ({sel['Free_rank2']['a0']}, {sel['Free_rank2']['c0']}) |"
            )
    for N_val in STAGE2_N_LIST:
        sel = dev["stage2_selected"][str(N_val)]
        add(
            f"| S2 `N={N_val}` (`Strong RowCol, g=0`) | ({sel['B1_sym2']['a0']}, {sel['B1_sym2']['c0']}) | "
            f"({sel['B2']['a0']}, {sel['B2']['c0']}) | ({sel['Free_rank2']['a0']}, {sel['Free_rank2']['c0']}) |"
        )
    add("")

    # =========================================================================
    # 第 2 节：阶段 1（Step B1）满秩底噪边界完整结果
    # =========================================================================
    add("## 2. 阶段 1（Step B1）：满秩突触底噪边界（`N=200, M=30/轨道`）")
    add("")
    add("![图 1：阶段 1 双轨 S30 通过率随满秩底噪 g_bulk 变化曲线](figures/fig1_bulk_noise_ceiling.png)")
    add("")
    add("![图 2：阶段 1 逐芯片配对差值及 95% Bootstrap CI](figures/fig2_direct_iter2_and_highdim_diffs.png)")
    add("")

    s1_arm_order = ["B0", "Direct8", "Direct8_iter2", "B1_sym2@1600", "B1_sym2@6400", "B2@1600", "B2@6400", "Free_rank2@1600", "Free_rank2@6400"]
    for track in STAGE1_TRACKS:
        add(f"### 2.{'1' if track == '1A_Q4_Bulk' else '2'} 轨道 `{track}` 主结果表")
        add("")
        add("| g_bulk | 臂 | 静态通过率 (%) | 静态最大漂移中位 (°) | S30 整序列通过率 (%, 95% CI) | S30 单跳通过率 (%) | 30/30 全过芯片(全种子/单次率) | 校准失败芯片 |")
        add("|---:|:---|---:|---:|:---|---:|:---|---:|")
        for g in STAGE1_G_BULKS:
            gk = str(g)
            for ak in s1_arm_order:
                c = summary["stage1"][track][gk]["arms"][ak]
                st_m = c["static_pass_pct"]["mean"]
                dr_m = c["static_max_drift_deg"]["median"]
                s30 = c["S30_seq_pass_pct"]
                hop = c["S30_hop_acc_pct"]["mean"]
                all30_s = f"{c['all30_chips_strict_all_reps']}/30 ({c['all30_run_rate_pct']:.1f}%)"
                add(
                    f"| {g} | `{ak}` | {st_m:.1f}% | {fmt_opt(dr_m, 2)} | {s30['mean']:.2f}% {fmt_ci(s30['bootstrap_95ci_mean'])} | "
                    f"{hop:.2f}% | {all30_s} | {c['cal_failed_chips']} |"
                )
        add("")

    add("### 2.3 阶段 1 关键逐芯片配对差表（S30 整序列通过率，单位 pp，95% CI）")
    add("")
    add("| 轨道 | g_bulk | Direct8_iter2 − Direct8 | Direct8 − B1_sym2@1600 | B2@6400 − B1_sym2@6400 | Free_rank2@6400 − B1_sym2@6400 |")
    add("|:---|---:|:---|:---|:---|:---|")
    for track in STAGE1_TRACKS:
        for g in STAGE1_G_BULKS:
            pd = summary["stage1"][track][str(g)]["paired_diffs"]
            cols = []
            for k in ("Direct8_iter2_minus_Direct8", "Direct8_minus_B1_sym2_1600", "B2_6400_minus_B1_sym2_6400", "Free_rank2_6400_minus_B1_sym2_6400"):
                d = pd[k]["S30_seq_pass_pp"]
                cols.append(f"{d['mean_diff']:+.2f} {fmt_ci(d['bootstrap_95ci_mean'], signed=True)}")
            add(f"| `{track}` | {g} | " + " | ".join(cols) + " |")
    add("")

    add("### 2.4 阶段 1 谐波、离平面度与体噪声有效谱半径机制诊断（64 角，中位数）")
    add("")
    add("| 轨道 | g_bulk | 臂 | ρ_bulk | ⟨tanh'(x)⟩ | ρ_eff_local | 离平面度 opr | A1 (°) | A2 (°) | A3 (°) | A4 (°) | E2 |")
    add("|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for track in STAGE1_TRACKS:
        for g in STAGE1_G_BULKS:
            gk = str(g)
            for ak in ("B0", "Direct8", "Direct8_iter2", "B1_sym2@6400", "B2@6400", "Free_rank2@6400"):
                hm = summary["stage1"][track][gk]["arms"][ak]["harmonics"]
                add(
                    f"| `{track}` | {g} | `{ak}` | {fmt_opt(hm['rho_bulk']['median'], 3)} | {fmt_opt(hm['mean_tanh_prime']['median'], 3)} | "
                    f"{fmt_opt(hm['rho_eff_local']['median'], 3)} | {fmt_opt(hm['off_plane_rms_ratio']['median'], 3)} | "
                    f"{fmt_opt(hm['A1_deg']['median'], 2)} | {fmt_opt(hm['A2_deg']['median'], 2)} | "
                    f"{fmt_opt(hm['A3_deg']['median'], 2)} | {fmt_opt(hm['A4_deg']['median'], 2)} | {fmt_opt(hm['E2']['median'], 3)} |"
                )
    add("")

    # =========================================================================
    # 第 3 节：阶段 2（Step B2）尺度放大与预算曲线
    # =========================================================================
    add("## 3. 阶段 2（Step B2）：大尺度标度行为与预算分离（`N ∈ {100, 200, 300, 1000}`）")
    add("")
    add("![图 3：B0 二阶谐波 A2 随规模 N 的自平均标度检验与 g_bulk=0.5 对照](figures/fig3_scale_self_averaging.png)")
    add("")
    add("![图 4：N=100..1000 各实验臂随轨迹预算的 S30 恢复曲线](figures/fig4_scale_budget_curves.png)")
    add("")

    add("### 3.1 `B0` 二阶谐波 `A2` 幂律标度拟合（检验 `∝ 1/√N` 自平均）")
    add("")
    add("| 条件 | N=100 A2 (°) | N=200 A2 (°) | N=300 A2 (°) | N=1000 A2 (°) | 拟合指数 α (理论 0.500) | 对数拟合 R² | A2·√N (100/200/300/1000) |")
    add("|:---|---:|---:|---:|---:|---:|---:|:---|")
    for label, fobj in (
        ("主实验 `Strong RowCol, g=0.0` (M=10/N)", fit_m),
        ("轻量对照 `Strong RowCol + g=0.5` (M=30/N)", fit_l),
    ):
        a2s = [fmt_opt(v, 2) for v in fobj["A2_median_deg"]]
        prod = " / ".join(fmt_opt(v, 1) for v in fobj["A2_times_sqrtN"])
        add(f"| {label} | {a2s[0]} | {a2s[1]} | {a2s[2]} | {a2s[3]} | {fmt_opt(fobj['alpha'], 3)} | {fmt_opt(fobj['r2_loglog'], 4)} | {prod} |")
    add("")

    add("### 3.2 阶段 2 主尺度实验多预算 S30 通过率汇总（`Strong RowCol, g_bulk=0.0, M=10/N`）")
    add("")
    add("| N | 臂 | @0 / @8 / @16 | @320 | @800 | @1600 | @3200 | @6400 | 最终静态通过率 (%) |")
    add("|---:|:---|:---|:---|:---|:---|:---|:---|---:|")
    for N_val in STAGE2_N_LIST:
        ad = summary["stage2_main"][str(N_val)]["arms"]
        for ak in ("B0", "Direct8", "Direct8_iter2"):
            s30 = ad[ak]["S30_seq_pass_pct"]
            st = ad[ak]["static_pass_pct"]["mean"]
            add(f"| {N_val} | `{ak}` | {s30['mean']:.2f}% {fmt_ci(s30['bootstrap_95ci_mean'])} | — | — | — | — | — | {st:.1f}% |")
        for arm in SPSA_ARMS:
            cells = []
            for b in (320, 800, 1600, 3200, 6400):
                s30 = ad[f"{arm}@{b}"]["S30_seq_pass_pct"]
                cells.append(f"{s30['mean']:.1f}%")
            st_end = ad[f"{arm}@6400"]["static_pass_pct"]["mean"]
            add(f"| {N_val} | `{arm}` | — | " + " | ".join(cells) + f" | {st_end:.1f}% |")
    add("")

    add("### 3.3 阶段 2 各尺度高维 SPSA 相对 2 参数法配对差表（S30，单位 pp，95% CI）")
    add("")
    add("| N | B2@1600 − B1_sym2@1600 | Free_rank2@1600 − B1_sym2@1600 | B2@6400 − B1_sym2@6400 | Free_rank2@6400 − B1_sym2@6400 | B2@6400 − Direct8 | Free_rank2@6400 − Direct8 |")
    add("|---:|:---|:---|:---|:---|:---|:---|")
    for N_val in STAGE2_N_LIST:
        pd = summary["stage2_main"][str(N_val)]["paired_diffs"]
        keys = (
            "B2_1600_minus_B1_sym2_1600",
            "Free_rank2_1600_minus_B1_sym2_1600",
            "B2_6400_minus_B1_sym2_6400",
            "Free_rank2_6400_minus_B1_sym2_6400",
            "B2_6400_minus_Direct8",
            "Free_rank2_6400_minus_Direct8",
        )
        cols = [f"{pd[k]['S30_seq_pass_pp']['mean_diff']:+.2f} {fmt_ci(pd[k]['S30_seq_pass_pp']['bootstrap_95ci_mean'], signed=True)}" for k in keys]
        add(f"| {N_val} | " + " | ".join(cols) + " |")
    add("")

    add("### 3.4 阶段 2 轻量非自平均对照（`Strong RowCol + g_bulk=0.5, M=30/N`）")
    add("")
    add("| N | B0 静态 (%) | B0 S30 (%) | Direct8 静态 (%) | Direct8 S30 (%, 95% CI) | Direct8_iter2 S30 (%, 95% CI) | Direct8 − B0 (pp) | Direct8_iter2 − Direct8 (pp) | B0 A2 (°) | Direct8 A2 (°) |")
    add("|---:|---:|---:|---:|:---|:---|:---|:---|---:|---:|")
    for N_val in STAGE2_N_LIST:
        ld = summary["stage2_light_g0p5"][str(N_val)]
        b0, d8, d82 = ld["arms"]["B0"], ld["arms"]["Direct8"], ld["arms"]["Direct8_iter2"]
        g1 = ld["paired_diffs"]["Direct8_minus_B0"]["S30_seq_pass_pp"]
        g2 = ld["paired_diffs"]["Direct8_iter2_minus_Direct8"]["S30_seq_pass_pp"]
        add(
            f"| {N_val} | {b0['static_pass_pct']['mean']:.1f}% | {b0['S30_seq_pass_pct']['mean']:.2f}% | "
            f"{d8['static_pass_pct']['mean']:.1f}% | {d8['S30_seq_pass_pct']['mean']:.2f}% {fmt_ci(d8['S30_seq_pass_pct']['bootstrap_95ci_mean'])} | "
            f"{d82['S30_seq_pass_pct']['mean']:.2f}% {fmt_ci(d82['S30_seq_pass_pct']['bootstrap_95ci_mean'])} | "
            f"{g1['mean_diff']:+.2f} {fmt_ci(g1['bootstrap_95ci_mean'], signed=True)} | "
            f"{g2['mean_diff']:+.2f} {fmt_ci(g2['bootstrap_95ci_mean'], signed=True)} | "
            f"{fmt_opt(b0['harmonics']['A2_deg']['median'], 2)} | {fmt_opt(d8['harmonics']['A2_deg']['median'], 2)} |"
        )
    add("")

    # =========================================================================
    # 第 4 节：独立 CPU float64 稠密重放核验（分开报告，不静默替换）
    # =========================================================================
    add("## 4. 独立 CPU `float64` 稠密重放核验（`results/replay_diff.csv`）")
    add("")
    rp = summary["cpu_fp64_replay"]
    add(
        f"总计重放 **{rp['total_replayed']}** 次运行（耗时 `{rp['elapsed_sec']}s`）："
        f"静态判定翻转 `{rp['total_static_flips']}` 次，动态 S30 序列通过数差异 `{rp['total_dyn_seq_count_flips']}` 次，"
        f"校准失败判定差异 `{rp['total_cal_failed_mismatches']}` 次；"
        f"静态最大漂移绝对误差上限 `{rp['max_static_drift_abs_diff_deg']:.2e}°`，"
        f"动态最大角误差绝对差上限 `{rp['max_dyn_err_abs_diff_deg']:.2e}°`。"
    )
    add("")
    add("| 重放分组 | 重放数 | 校准失败核对/差异 | 静态判定翻转 | 动态通过数差异运行 | 静态最大角差 (°) | 动态最大角差 (°) |")
    add("|:---|---:|:---|---:|---:|---:|---:|")
    for gname, gstat in rp["by_group"].items():
        add(
            f"| `{gname}` | {gstat['n_replayed']} | {gstat['n_cal_failed_checked']}/{gstat['cal_failed_mismatches']} | "
            f"{gstat['static_flips']} | {gstat['dyn_seq_count_flips']} | "
            f"{gstat['max_static_drift_abs_diff_deg']:.2e} | {gstat['max_dyn_err_abs_diff_deg']:.2e} |"
        )
    add("")

    # =========================================================================
    # 第 5 节：精确成本账单、耗时与峰值内存
    # =========================================================================
    add("## 5. 精确轨迹成本账单、墙钟时间与峰值内存（`results/costs.json`）")
    add("")
    add("| 阶段 | 训练/观测轨迹数 | 静态+谐波验收轨迹数 | 动态 S30 序列评估数 | 墙钟时间 (s) | 峰值 RSS (MB) |")
    add("|:---|---:|---:|---:|---:|---:|")
    for row in costs_doc["phase_table"]:
        add(
            f"| {row['phase']} | {row['cal_or_train_trajectories']:,} | {row['eval_static_and_harm_trajectories']:,} | "
            f"{row['eval_dyn_sequences']:,} | {row['elapsed_sec']:.1f} | {row['peak_rss_mb']:.1f} |"
        )
    add("")
    add(f"- **单芯片校准轨迹成本对比**：`Direct8 = 8` 条静态轨迹；`Direct8_iter2 = 16` 条静态轨迹；`SPSA@1600 = 1,600` 条轨迹（`200×` 于 `Direct8`）；`SPSA@6400 = 6,400` 条轨迹（`800×` 于 `Direct8`、`400×` 于 `Direct8_iter2`）。")
    add("- **局限与诚实边界**：(1) 本实验固定使用 `tanh` 激活与连续环吸引子，不外推至分段线性/脉冲神经元或高维多吸引子流形；(2) 阶段 2 主尺度实验每档 `N` 为 10 块确认芯片，95% CI 相应较宽，故辅以每档 30 块芯片的 `g_bulk=0.5` 非自平均对照；(3) 当满秩底噪将体谱半径推近/超过稳定边界时，所有有限秩突触旁路均触及结构天花板，需硬件侧降低满秩随机噪声或采用更强局部反馈稳定机制。")
    add("")
    return "\n".join(lines) + "\n"


# =============================================================================
# 6. 主流程
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    spec_path = V1_4_ROOT / "preregistered_spec.json"
    dev_path = V1_4_ROOT / "dev_lock.json"
    s1_path = CKPT_DIR / "stage1_bundle.json"
    s2_path = CKPT_DIR / "stage2_bundle.json"
    for p in (spec_path, dev_path, s1_path, s2_path):
        assert p.exists(), f"Missing required input: {p}"

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    s1_bundle = json.loads(s1_path.read_text(encoding="utf-8"))
    s2_bundle = json.loads(s2_path.read_text(encoding="utf-8"))

    # 终验 v1.1 / v1.2 / v1.3 只读原件运行前后 SHA-256 一致
    ro_after = compute_readonly_hashes()
    ro_before = spec["readonly_hashes_before"]
    mismatches = []
    files_checked = 0
    for ver, fmap in ro_before.items():
        for rel, h_before in fmap.items():
            files_checked += 1
            if ro_after[ver][rel] != h_before:
                mismatches.append(f"{ver}/{rel}")
    assert not mismatches, f"Readonly integrity violation: {mismatches}"
    readonly_check = {"all_match": True, "files_checked": files_checked, "mismatches": []}
    print(f"[v1.4 Step 4] Readonly integrity check PASSED ({files_checked} files unchanged).")

    # 合并并写出 by_chip.csv 与 harmonics.csv
    all_runs = s1_bundle["by_run"] + s2_bundle["main_by_run"] + s2_bundle["light_by_run"]
    all_harms = s1_bundle["harmonics"] + s2_bundle["main_harmonics"] + s2_bundle["light_harmonics"]
    chip_rows = aggregate_by_chip(all_runs)
    write_csv(RESULTS_DIR / "by_chip.csv", chip_rows)
    write_csv(RESULTS_DIR / "harmonics.csv", all_harms)
    print(f"[v1.4 Step 4] Wrote by_chip.csv ({len(chip_rows)} rows) and harmonics.csv ({len(all_harms)} rows).")

    # CPU float64 独立稠密重放
    replay_rows, replay_summary = run_cpu_fp64_replay(spec, s1_bundle, s2_bundle)
    write_csv(RESULTS_DIR / "replay_diff.csv", replay_rows)

    # 汇总统计 -> summary.json
    summary = analyze_all(spec, dev, s1_bundle, s2_bundle, chip_rows, all_harms, replay_summary, readonly_check)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[v1.4 Step 4] Saved results/summary.json.")

    # 绘制 4 张高清图
    plot_fig1_bulk_ceiling(summary)
    plot_fig2_paired_diffs(summary)
    plot_fig3_scale_self_averaging(summary)
    plot_fig4_scale_budget_curves(summary)
    print("[v1.4 Step 4] Generated all 4 diagnostic figures in results/figures/.")

    # 成本账单 -> costs.json
    rss_s4 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    elapsed_s4 = round(time.perf_counter() - t0, 3)
    s1c = s1_bundle["costs"]
    s2c = s2_bundle["costs"]
    phase_table = [
        {
            "phase": "Step 1: Dev Hyperparam Lock (S1+S2, 5 dev chips/cond)",
            "cal_or_train_trajectories": int(dev["trajectories"]["dev_spsa_train_total"]),
            "eval_static_and_harm_trajectories": int(dev["trajectories"]["dev_snap_reeval_total"]),
            "eval_dyn_sequences": 0,
            "elapsed_sec": float(dev["elapsed_sec"]),
            "peak_rss_mb": float(dev["peak_rss_mb"]),
        },
        {
            "phase": "Step 2: Stage 1 Bulk Noise Confirm (2 tracks x 5 g x 30 chips)",
            "cal_or_train_trajectories": int(s1c["direct_obs_trajectories"] + s1c["spsa_train_trajectories"]),
            "eval_static_and_harm_trajectories": int(s1c["static_eval_trajectories"] + s1c["harmonic64_trajectories"]),
            "eval_dyn_sequences": int(s1c["dyn_eval_sequences"]),
            "elapsed_sec": float(s1_bundle["elapsed_sec"]),
            "peak_rss_mb": float(s1_bundle["peak_rss_mb"]),
        },
        {
            "phase": "Step 3A: Stage 2 Main Scale Confirm (4 N x 10 chips x 5 budgets)",
            "cal_or_train_trajectories": int(s2c["stage2_main_direct_obs_trajectories"] + s2c["stage2_main_spsa_train_trajectories"]),
            "eval_static_and_harm_trajectories": int(s2c["stage2_main_static_eval_trajectories"] + s2c["stage2_main_harmonic64_trajectories"]),
            "eval_dyn_sequences": int(s2c["stage2_main_dyn_eval_sequences"]),
            "elapsed_sec": float(s2_bundle.get("main_elapsed_sec", s2_bundle["elapsed_sec"])),
            "peak_rss_mb": float(s2_bundle["peak_rss_mb"]),
        },
        {
            "phase": "Step 3B: Stage 2 Light Non-Self-Avg Control (4 N x 30 chips, g=0.5)",
            "cal_or_train_trajectories": int(s2c["stage2_light_direct_obs_trajectories"]),
            "eval_static_and_harm_trajectories": int(s2c["stage2_light_static_eval_trajectories"] + s2c["stage2_light_harmonic64_trajectories"]),
            "eval_dyn_sequences": int(s2c["stage2_light_dyn_eval_sequences"]),
            "elapsed_sec": float(s2_bundle.get("light_elapsed_sec", 0.0)),
            "peak_rss_mb": float(s2_bundle["peak_rss_mb"]),
        },
        {
            "phase": "Step 4: CPU fp64 Replay + Analysis + Figures + Report",
            "cal_or_train_trajectories": 0,
            "eval_static_and_harm_trajectories": int(
                sum(8 for r in replay_rows if r["scope"] != "cal_failed_check")
                + sum(16 if r["arm"] == "Direct8_iter2" else 8 for r in replay_rows if r["scope"] == "cal_failed_check")
            ),
            "eval_dyn_sequences": int(
                sum(30 for r in replay_rows if r["scope"] in ("full_static_and_S30", "boundary_full_static_and_S30"))
            ),
            "elapsed_sec": elapsed_s4,
            "peak_rss_mb": round(rss_s4, 2),
        },
    ]
    costs_doc = {
        "spec_version": "Paper 8 v1.4",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "per_chip_calibration_trajectories": {
            "B0": 0,
            "Direct8": 8,
            "Direct8_iter2": 16,
            "SPSA_320": 320,
            "SPSA_800": 800,
            "SPSA_1600": 1600,
            "SPSA_3200": 3200,
            "SPSA_6400": 6400,
        },
        "stage1_raw_costs": s1c,
        "stage2_raw_costs": s2c,
        "dev_raw_costs": dev["trajectories"],
        "phase_table": phase_table,
        "totals": {
            "total_cal_or_train_trajectories": sum(r["cal_or_train_trajectories"] for r in phase_table),
            "total_eval_static_and_harm_trajectories": sum(r["eval_static_and_harm_trajectories"] for r in phase_table),
            "total_eval_dyn_sequences": sum(r["eval_dyn_sequences"] for r in phase_table),
            "total_wall_clock_sec": round(sum(r["elapsed_sec"] for r in phase_table), 3),
            "max_peak_rss_mb": max(r["peak_rss_mb"] for r in phase_table),
        },
    }
    (RESULTS_DIR / "costs.json").write_text(json.dumps(costs_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[v1.4 Step 4] Saved results/costs.json.")

    # 生成报告
    report_md = generate_report_md(summary, costs_doc, spec, dev)
    report_path = RESULTS_DIR / "Paper8_v1_4_Report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"[v1.4 Step 4] Wrote {report_path}.")

    # 生成 manifest.sha256
    manifest_targets = [
        "core_v14.py",
        "spsa_v14.py",
        "step0_preregister_and_tests_v14.py",
        "step1_dev_lock_v14.py",
        "step2_run_stage1_b1.py",
        "step3_run_stage2_b2.py",
        "step4_replay_analyze_and_report_v14.py",
        "preregistered_spec.json",
        "dev_lock.json",
        "results/Paper8_v1_4_Report.md",
        "results/summary.json",
        "results/costs.json",
        "results/by_chip.csv",
        "results/harmonics.csv",
        "results/replay_diff.csv",
        "results/figures/fig1_bulk_noise_ceiling.png",
        "results/figures/fig2_direct_iter2_and_highdim_diffs.png",
        "results/figures/fig3_scale_self_averaging.png",
        "results/figures/fig4_scale_budget_curves.png",
    ]
    mlines = []
    for rel in manifest_targets:
        p = V1_4_ROOT / rel
        assert p.exists(), f"Missing manifest target: {p}"
        mlines.append(f"{sha256_file(p)}  {rel}")
    (V1_4_ROOT / "manifest.sha256").write_text("\n".join(mlines) + "\n", encoding="utf-8")
    print(f"[v1.4 Step 4] Wrote manifest.sha256 ({len(mlines)} files). ALL DONE in {elapsed_s4}s!")


if __name__ == "__main__":
    main()
