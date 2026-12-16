"""Paper 8 v1.3 第 4 阶段：汇总表生成、独立 CPU float64 数值重放、全套统计分析、
路线 B 预算估算、四张出版级图表、首页直答报告、manifest.sha256 与可复算 ZIP 空目录自测。
"""

from __future__ import annotations

import csv
import datetime
import gzip
import json
import math
import os
import resource
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["MLX_ENABLE_TF32"] = "0"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from core_v13 import (
    DYN_START_BASE_DEG,
    K_HARMONIC,
    K_TEST,
    N_S30_SEQUENCES,
    ROLE_IDS,
    ROTATED_STARTS_DEG,
    STAGE1_N_CHIPS,
    STAGE1_NOISE_SIGMAS_DEG,
    STAGE2_LAMBDAS,
    STAGE2_N_CONFIRM,
    TEST_ANGLES_DEG,
    build_ideal_ring,
    make_rng,
    replay_dynamic_cpu_fp64,
    replay_hold_cpu_fp64,
    score_static_from_z,
    sha256_file,
    unpack_spsa_theta_to_Cd_np,
)
from step0_preregister_and_tests import compute_readonly_hashes

V1_3_ROOT = Path(__file__).resolve().parent
CKPT_DIR = V1_3_ROOT / "checkpoints"
RESULTS_DIR = V1_3_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

BOOTSTRAP_SAMPLES = 10000


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _dist(arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "iqr": None, "q25": None, "q75": None, "min": None, "max": None}
    q25, med, q75 = np.percentile(a, [25.0, 50.0, 75.0])
    return {
        "n": int(len(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "median": float(med),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def paired_boot_diff(a: np.ndarray, b: np.ndarray, rng: np.random.Generator, scale: float = 1.0) -> dict:
    """芯片级配对差值 a - b 及 10,000 次百分位 95% Bootstrap 区间。"""
    diff = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) * scale
    n = len(diff)
    idx = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n))
    boot_means = np.mean(diff[idx], axis=1)
    boot_meds = np.median(diff[idx], axis=1)
    ci_mean = np.percentile(boot_means, [2.5, 97.5])
    ci_med = np.percentile(boot_meds, [2.5, 97.5])
    # 使用极小容差避免浮点微小噪声影响胜平负计数
    tol = 1e-12 * max(1.0, abs(scale))
    wins = int(np.sum(diff > tol))
    ties = int(np.sum(np.abs(diff) <= tol))
    losses = int(np.sum(diff < -tol))
    return {
        "n_chips": int(n),
        "mean_a": float(np.mean(a) * scale),
        "mean_b": float(np.mean(b) * scale),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "bootstrap_95ci_mean": [float(ci_mean[0]), float(ci_mean[1])],
        "bootstrap_95ci_median": [float(ci_med[0]), float(ci_med[1])],
        "ci_crosses_zero": bool(ci_mean[0] <= 0.0 <= ci_mean[1]),
        "wins_pos": wins,
        "ties_zero": ties,
        "losses_neg": losses,
    }


def build_by_chip_rows(by_run_rows: List[dict]) -> List[dict]:
    """按 (stage, regime, lam, chip_id, arm, budget) 聚合多种子，生成 results/by_chip.csv。"""
    grouped: Dict[tuple, List[dict]] = {}
    for r in by_run_rows:
        key = (r["stage"], r["regime"], r["lam"], r["chip_id"], r["arm"], r["budget"])
        grouped.setdefault(key, []).append(r)

    out: List[dict] = []
    for (stage, regime, lam, cid, arm, bud), grp in sorted(grouped.items()):
        n_r = len(grp)
        sp = np.array([r["static_pass"] for r in grp], dtype=np.float64)
        md = np.array([r["static_max_drift_deg"] for r in grp], dtype=np.float64)
        mr = np.array([r["static_min_r_ratio"] for r in grp], dtype=np.float64)
        s30_c = np.array([r["S30_seq_pass_count"] for r in grp], dtype=np.int64)
        s30_r = np.array([r["S30_seq_pass_rate"] for r in grp], dtype=np.float64)
        s30_h = np.array([r["S30_hop_acc"] for r in grp], dtype=np.float64)
        r9 = np.array([r["rot9_seq_pass_rate"] for r in grp], dtype=np.float64)
        r18 = np.array([r["rot18_seq_pass_rate"] for r in grp], dtype=np.float64)
        r27 = np.array([r["rot27_seq_pass_rate"] for r in grp], dtype=np.float64)
        o30 = np.array([r["old30_seq_pass_rate"] for r in grp], dtype=np.float64)

        def _nanmean(arr: np.ndarray) -> float:
            f = arr[np.isfinite(arr)]
            return float(np.mean(f)) if len(f) > 0 else float("nan")

        out.append(
            {
                "stage": stage,
                "regime": regime,
                "lam": lam,
                "chip_id": cid,
                "arm": arm,
                "budget": bud,
                "n_reps": n_r,
                "cal_failed_count": int(sum(1 for r in grp if r["cal_failed"])),
                "static_pass_count": int(np.sum(sp)),
                "static_pass_rate_mean": float(np.mean(sp)),
                "static_max_drift_deg_mean": _nanmean(md),
                "static_min_r_ratio_mean": _nanmean(mr),
                "S30_seq_pass_count_sum": int(np.sum(s30_c)),
                "S30_seq_total": int(n_r * N_S30_SEQUENCES),
                "S30_seq_fail_count_sum": int(n_r * N_S30_SEQUENCES - np.sum(s30_c)),
                "S30_seq_pass_rate_mean": float(np.mean(s30_r)),
                "S30_seq_pass_rate_std": float(np.std(s30_r, ddof=1)) if n_r > 1 else 0.0,
                "S30_hop_acc_mean": float(np.mean(s30_h)),
                "rot9_seq_pass_rate_mean": float(np.mean(r9)),
                "rot18_seq_pass_rate_mean": float(np.mean(r18)),
                "rot27_seq_pass_rate_mean": float(np.mean(r27)),
                "rot_all4_seq_pass_rate_mean": float(np.mean(0.25 * (s30_r + r9 + r18 + r27))),
                "old30_seq_pass_rate_mean": float(np.mean(o30)),
                "spsa_max_raw_step_max": float(max(r["spsa_max_raw_step"] for r in grp)),
                "spsa_clip_steps_sum": int(sum(r["spsa_clip_steps"] for r in grp)),
                "spsa_nonfinite_sum": int(sum(r["spsa_nonfinite_events"] for r in grp)),
            }
        )
    return out


def merge_hops_and_compute_hop_stratification() -> Tuple[dict, int]:
    """流式合并 stage1_hops.csv.gz 与 stage2_hops.csv.gz 至 results/hops.csv.gz，同时按跳幅分层统计阶段 1。"""
    out_path = RESULTS_DIR / "hops.csv.gz"
    s1_path = CKPT_DIR / "stage1_hops.csv.gz"
    s2_path = CKPT_DIR / "stage2_hops.csv.gz"

    # 统计阶段 1 强/中档在 S30 与全部 4 起点下按 |cmd| (72, 108, 144) 与有符号 cmd 的逐跳成功率
    hop_stats: Dict[str, Dict[str, List[int]]] = {}
    total_rows = 0

    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=5) as fout:
        header_written = False
        for src in (s1_path, s2_path):
            with gzip.open(src, "rt", encoding="utf-8") as fin:
                hdr = fin.readline()
                if not header_written:
                    fout.write(hdr)
                    header_written = True
                for line in fin:
                    fout.write(line)
                    total_rows += 1
                    # 仅对阶段 1 做按跳幅分层统计（避免过多字典开销）
                    if line.startswith("1,"):
                        parts = line.split(",")
                        # stage,regime,lam,chip_id,arm,budget,rep,seq_set,start_deg,seq_id,hop,cmd_deg,...,pass,flag
                        reg = parts[1]
                        arm = parts[4]
                        bud = parts[5]
                        seq_set = parts[7]
                        cmd = int(parts[11])
                        ok = int(parts[17])
                        if seq_set == "S30":
                            k_abs = f"{reg}|{arm}@{bud}|abs{abs(cmd)}"
                            slot = hop_stats.setdefault(k_abs, [0, 0])
                            slot[0] += ok
                            slot[1] += 1
                            k_sgn = f"{reg}|{arm}@{bud}|cmd{cmd:+d}"
                            slot2 = hop_stats.setdefault(k_sgn, [0, 0])
                            slot2[0] += ok
                            slot2[1] += 1

    formatted: Dict[str, dict] = {}
    for k, (ok_c, tot_c) in sorted(hop_stats.items()):
        formatted[k] = {"pass": ok_c, "total": tot_c, "rate": float(ok_c / tot_c) if tot_c > 0 else None}
    return formatted, total_rows


def run_cpu_fp64_replay(
    by_run_rows: List[dict],
    s30_seq: np.ndarray,
    ring: dict,
) -> Tuple[List[dict], dict]:
    """按第 4 节规则独立 CPU float64 稠密重放：
    1) 阶段 1 全部干净 Direct4/Direct8 (400 runs, static + S30)
    2) 每阶段、条件、SPSA 臂与预算固定 ID 0-4、rep=0（加阶段 2 Direct8/Direct8+bias ID 0-4）
    3) 全部距 15° 判据 0.05° 内的静态或 S30 临界运行（动态临界重放触及边界的完整 5 跳序列）
    """
    t0 = time.perf_counter()
    s1_npz = np.load(CKPT_DIR / "stage1_chips_and_direct.npz")
    s2_npz = np.load(CKPT_DIR / "stage2_chips_and_direct.npz")

    spsa_cache: Dict[str, object] = {}

    def get_params(stage: int, regime: str, lam: float, arm: str, budget: int, cid: int, rep: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if stage == 1:
            W = s1_npz[f"W_hw_{regime}"][cid]
            if arm == "B0":
                return W, np.zeros((2, 2)), np.zeros(2)
            if arm in ("Direct4", "Direct8"):
                return W, s1_npz[f"C_{arm}_{regime}"][cid], np.zeros(2)
            key = f"stage1_spsa_{regime}_{arm}.npz"
            if key not in spsa_cache:
                spsa_cache[key] = np.load(CKPT_DIR / key)
            step = 50 if budget == 1600 else 200
            th = spsa_cache[key][f"theta_{step}"][rep * STAGE1_N_CHIPS + cid : rep * STAGE1_N_CHIPS + cid + 1]
            C, d = unpack_spsa_theta_to_Cd_np(arm, th)
            return W, C[0], d[0]
        else:
            W = s2_npz["W_hw_stage2_strong"][cid]
            lam_tag = str(lam).replace(".", "p")
            if arm == "B0":
                return W, np.zeros((2, 2)), np.zeros(2)
            if arm == "Direct8":
                return W, s2_npz[f"C_Direct8_lam{lam_tag}"][cid], np.zeros(2)
            if arm == "Direct8+bias":
                return W, s2_npz[f"C_Direct8_lam{lam_tag}"][cid], s2_npz[f"d_Direct8bias_lam{lam_tag}"][cid]
            key = f"stage2_spsa_lam{lam_tag}_{arm}.npz"
            if key not in spsa_cache:
                spsa_cache[key] = np.load(CKPT_DIR / key)
            step = 50 if budget == 1600 else 200
            th = spsa_cache[key][f"theta_{step}"][rep * STAGE2_N_CONFIRM + cid : rep * STAGE2_N_CONFIRM + cid + 1]
            C, d = unpack_spsa_theta_to_Cd_np(arm, th)
            return W, C[0], d[0]

    # 建立重放任务清单（带严格分组标签：direct_clean_all / fixed_sample / near_15deg_boundary）
    tasks: Dict[tuple, dict] = {}
    for r in by_run_rows:
        key = (r["stage"], r["regime"], r["lam"], r["chip_id"], r["arm"], r["budget"], r["rep"])
        groups = []
        full_s30 = False
        if r["stage"] == 1 and r["arm"] in ("Direct4", "Direct8"):
            groups.append("direct_clean_all")
            full_s30 = True
        if r["chip_id"] < 5 and r["rep"] == 0 and r["arm"] != "B0" and not (r["stage"] == 1 and r["arm"] in ("Direct4", "Direct8")):
            groups.append("fixed_sample")
            full_s30 = True
        has_near_st = bool(r["static_near_15deg"])
        near_seqs = [int(x) for x in r["S30_near_15deg_seqs"].split(";") if x != ""]
        if has_near_st or near_seqs:
            groups.append("near_15deg_boundary")
        if groups:
            tasks[key] = {
                "row": r,
                "groups": groups,
                "full_s30": full_s30,
                "near_static": has_near_st,
                "near_s30_seqs": near_seqs,
            }

    replay_rows: List[dict] = []
    replay_trajs = 0
    r_star = float(ring["r_star"])

    for key, info in sorted(tasks.items()):
        stage, regime, lam, cid, arm, bud, rep = key
        r = info["row"]
        W, C, d = get_params(stage, regime, lam, arm, bud, cid, rep)

        # 静态重放（所有选中运行均重放 8 留出角）
        z_st = replay_hold_cpu_fp64(W, C, d, TEST_ANGLES_DEG, ring, lam=lam)[None, :, :]
        st_cpu = score_static_from_z(z_st, TEST_ANGLES_DEG, r_star)
        replay_trajs += K_TEST

        cpu_sp = bool(st_cpu["static_pass"][0])
        cpu_dr = float(st_cpu["static_max_drift_deg"][0])
        mlx_sp = bool(r["static_pass"])
        mlx_dr = float(r["static_max_drift_deg"])
        sp_mismatch = (cpu_sp != mlx_sp) if not r["cal_failed"] else False
        dr_diff = abs(cpu_dr - mlx_dr) if np.isfinite(mlx_dr) else float("nan")

        # 动态重放：full_s30 重放全部 30 序列；仅 near_15deg_boundary 时只重放触及边界的完整 5 跳序列
        if info["full_s30"]:
            dy_cpu = replay_dynamic_cpu_fp64(W, C, d, s30_seq, DYN_START_BASE_DEG, ring, lam=lam)
            replay_trajs += N_S30_SEQUENCES
            cpu_s30_cnt = int(dy_cpu["dyn_seq_pass_count"][0])
            mlx_s30_cnt = int(r["S30_seq_pass_count"])
            s30_cnt_diff = abs(cpu_s30_cnt - mlx_s30_cnt)
            s30_mismatch = (s30_cnt_diff > 0) if not r["cal_failed"] else False
            max_err_diff = abs(float(dy_cpu["dyn_max_err_deg"][0]) - float(r["S30_max_err_deg"])) if np.isfinite(r["S30_max_err_deg"]) else float("nan")
            n_seqs_replayed = N_S30_SEQUENCES
            dyn_mode = "full_S30"
        elif info["near_s30_seqs"]:
            sub_seqs = s30_seq[info["near_s30_seqs"]]
            dy_cpu = replay_dynamic_cpu_fp64(W, C, d, sub_seqs, DYN_START_BASE_DEG, ring, lam=lam)
            replay_trajs += len(info["near_s30_seqs"])
            # 与 MLX 同子序列对比（按最坏触界误差判断是否翻转）
            cpu_sub_pass = int(dy_cpu["dyn_seq_pass_count"][0])
            # 读取 MLX 在该运行的全 S30 判定：为了精确对比单条触界序列，重跑 MLX 仅该子序列比较最严格
            # 直接通过 cpu_sub 与 mlx 单条比较：
            from core_v13 import evaluate_dynamic_cd_mlx

            dy_mlx_sub = evaluate_dynamic_cd_mlx(
                W[None, :, :], C[None, :, :].astype(np.float32), d[None, :].astype(np.float32),
                sub_seqs, DYN_START_BASE_DEG, ring, lam=lam, batch_size=1,
            )
            mlx_sub_pass = int(dy_mlx_sub["dyn_seq_pass_count"][0])
            cpu_s30_cnt = cpu_sub_pass
            mlx_s30_cnt = mlx_sub_pass
            s30_cnt_diff = abs(cpu_sub_pass - mlx_sub_pass)
            s30_mismatch = s30_cnt_diff > 0
            max_err_diff = abs(float(dy_cpu["dyn_max_err_deg"][0]) - float(dy_mlx_sub["dyn_max_err_deg"][0]))
            n_seqs_replayed = len(info["near_s30_seqs"])
            dyn_mode = "boundary_seqs_only"
        else:
            cpu_s30_cnt = -1
            mlx_s30_cnt = -1
            s30_cnt_diff = 0
            s30_mismatch = False
            max_err_diff = 0.0
            n_seqs_replayed = 0
            dyn_mode = "static_only"

        replay_rows.append(
            {
                "stage": stage,
                "regime": regime,
                "lam": lam,
                "chip_id": cid,
                "arm": arm,
                "budget": bud,
                "rep": rep,
                "sample_groups": "|".join(info["groups"]),
                "dyn_replay_mode": dyn_mode,
                "n_dyn_seqs_replayed": n_seqs_replayed,
                "mlx_static_pass": mlx_sp,
                "cpu_static_pass": cpu_sp,
                "static_pass_mismatch": sp_mismatch,
                "mlx_static_max_drift_deg": mlx_dr,
                "cpu_static_max_drift_deg": cpu_dr,
                "abs_static_drift_diff_deg": dr_diff,
                "mlx_dyn_pass_count": mlx_s30_cnt,
                "cpu_dyn_pass_count": cpu_s30_cnt,
                "abs_dyn_pass_count_diff": s30_cnt_diff,
                "dyn_pass_mismatch": s30_mismatch,
                "abs_dyn_max_err_diff_deg": max_err_diff,
            }
        )

    # 分组汇总（分开报告 direct_clean_all、fixed_sample 与 near_15deg_boundary）
    by_group = {}
    for gname in ("direct_clean_all", "fixed_sample", "near_15deg_boundary"):
        sub = [r for r in replay_rows if gname in r["sample_groups"].split("|")]
        by_group[gname] = {
            "n_runs": len(sub),
            "static_pass_mismatch_count": int(sum(1 for r in sub if r["static_pass_mismatch"])),
            "dyn_pass_mismatch_count": int(sum(1 for r in sub if r["dyn_pass_mismatch"])),
            "max_abs_static_drift_diff_deg": float(np.nanmax([r["abs_static_drift_diff_deg"] for r in sub])) if sub else 0.0,
            "max_abs_dyn_err_diff_deg": float(np.nanmax([r["abs_dyn_max_err_diff_deg"] for r in sub])) if sub else 0.0,
        }

    replay_summary = {
        "total_unique_runs_replayed": len(replay_rows),
        "replay_trajectories_count": replay_trajs,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "by_sample_group": by_group,
    }
    return replay_rows, replay_summary


def analyze_risk_prediction(obs_rows: List[dict], chip_rows: List[dict]) -> Tuple[List[dict], dict]:
    """阶段 1 校准前风险预测分析（risk vs raw_rms），输出 results/risk.csv 与统计摘要。"""
    risk_csv_rows: List[dict] = []
    summary = {}
    obs_map = {(r["regime"], r["chip_id"]): r for r in obs_rows if r["stage"] == 1}
    d8_map = {
        (r["regime"], r["chip_id"]): r
        for r in chip_rows
        if r["stage"] == 1 and r["arm"] == "Direct8" and r["budget"] == 8
    }

    for reg_id, regime in ((1, "moderate"), (2, "strong")):
        entries = []
        for cid in range(STAGE1_N_CHIPS):
            ob = obs_map[(regime, cid)]
            d8 = d8_map[(regime, cid)]
            fail_cnt = int(d8["S30_seq_fail_count_sum"])
            fail_rate = float(fail_cnt / N_S30_SEQUENCES)
            entries.append(
                {
                    "regime": regime,
                    "chip_id": cid,
                    "risk_rms_deg": float(ob["risk_rms_deg"]),
                    "raw_rms_deg": float(ob["raw_rms_deg"]),
                    "direct8_S30_pass_count": int(d8["S30_seq_pass_count_sum"]),
                    "direct8_S30_fail_count": fail_cnt,
                    "direct8_S30_fail_rate": fail_rate,
                    "direct8_static_pass": bool(d8["static_pass_count"] == 1),
                    "direct8_static_max_drift_deg": float(d8["static_max_drift_deg_mean"]),
                }
            )

        # 严格按分数降序、平分按 chip_id 升序排名
        order_risk = sorted(range(STAGE1_N_CHIPS), key=lambda i: (-entries[i]["risk_rms_deg"], entries[i]["chip_id"]))
        order_raw = sorted(range(STAGE1_N_CHIPS), key=lambda i: (-entries[i]["raw_rms_deg"], entries[i]["chip_id"]))
        order_fail = sorted(range(STAGE1_N_CHIPS), key=lambda i: (-entries[i]["direct8_S30_fail_count"], entries[i]["chip_id"]))

        rank_risk = {idx: r + 1 for r, idx in enumerate(order_risk)}
        rank_raw = {idx: r + 1 for r, idx in enumerate(order_raw)}
        worst10_set = set(order_fail[:10])

        for i, e in enumerate(entries):
            e["rank_by_risk"] = rank_risk[i]
            e["in_top20_risk"] = rank_risk[i] <= 20
            e["rank_by_raw_rms"] = rank_raw[i]
            e["in_top20_raw_rms"] = rank_raw[i] <= 20
            e["in_worst10_direct8_fails"] = i in worst10_set
            risk_csv_rows.append(e)

        risk_v = np.array([e["risk_rms_deg"] for e in entries], dtype=np.float64)
        raw_v = np.array([e["raw_rms_deg"] for e in entries], dtype=np.float64)
        fail_v = np.array([e["direct8_S30_fail_rate"] for e in entries], dtype=np.float64)
        fail_c = np.array([e["direct8_S30_fail_count"] for e in entries], dtype=np.int64)
        tot_fails = int(np.sum(fail_c))
        tot_seqs = STAGE1_N_CHIPS * N_S30_SEQUENCES

        top20_risk_fails = int(np.sum([entries[i]["direct8_S30_fail_count"] for i in order_risk[:20]]))
        top20_raw_fails = int(np.sum([entries[i]["direct8_S30_fail_count"] for i in order_raw[:20]]))
        worst10_fails = int(np.sum([entries[i]["direct8_S30_fail_count"] for i in order_fail[:10]]))

        if tot_fails == 0 or np.std(fail_v) < 1e-12 or np.std(risk_v) < 1e-12:
            summary[regime] = {
                "n_chips": STAGE1_N_CHIPS,
                "total_S30_sequences": tot_seqs,
                "total_direct8_S30_failures": tot_fails,
                "rho_risk_spearman": None,
                "rho_raw_rms_spearman": None,
                "rho_diff_risk_minus_raw": None,
                "rho_diff_bootstrap_95ci": None,
                "top20_risk_captured_failures": top20_risk_fails,
                "top20_risk_capture_share": None,
                "top20_raw_captured_failures": top20_raw_fails,
                "top20_raw_capture_share": None,
                "worst10_chips_failures": worst10_fails,
                "worst10_chips_share": None,
            }
        else:
            rho_rk = float(spearmanr(risk_v, fail_v).statistic)
            p_rk = float(spearmanr(risk_v, fail_v).pvalue)
            rho_rw = float(spearmanr(raw_v, fail_v).statistic)
            p_rw = float(spearmanr(raw_v, fail_v).pvalue)

            rng = make_rng(1, reg_id, ROLE_IDS["bootstrap"], chip_id=0, arm_id=90, rep=0)
            b_rk, b_rw, b_diff = [], [], []
            idx_mat = rng.integers(0, STAGE1_N_CHIPS, size=(BOOTSTRAP_SAMPLES, STAGE1_N_CHIPS))
            for b_idx in idx_mat:
                fb = fail_v[b_idx]
                if np.std(fb) < 1e-12:
                    continue
                rr1 = float(spearmanr(risk_v[b_idx], fb).statistic)
                rr2 = float(spearmanr(raw_v[b_idx], fb).statistic)
                if np.isfinite(rr1) and np.isfinite(rr2):
                    b_rk.append(rr1)
                    b_rw.append(rr2)
                    b_diff.append(rr1 - rr2)
            ci_rk = np.percentile(b_rk, [2.5, 97.5]).tolist() if b_rk else [None, None]
            ci_rw = np.percentile(b_rw, [2.5, 97.5]).tolist() if b_rw else [None, None]
            ci_df = np.percentile(b_diff, [2.5, 97.5]).tolist() if b_diff else [None, None]

            summary[regime] = {
                "n_chips": STAGE1_N_CHIPS,
                "total_S30_sequences": tot_seqs,
                "total_direct8_S30_failures": tot_fails,
                "chips_with_any_direct8_failure": int(np.sum(fail_c > 0)),
                "rho_risk_spearman": rho_rk,
                "rho_risk_p": p_rk,
                "rho_risk_bootstrap_95ci": ci_rk,
                "rho_raw_rms_spearman": rho_rw,
                "rho_raw_rms_p": p_rw,
                "rho_raw_rms_bootstrap_95ci": ci_rw,
                "rho_diff_risk_minus_raw": rho_rk - rho_rw,
                "rho_diff_bootstrap_95ci": ci_df,
                "rho_diff_ci_crosses_zero": bool(ci_df[0] <= 0.0 <= ci_df[1]) if ci_df[0] is not None else True,
                "valid_bootstrap_draws": len(b_diff),
                "top20_risk_captured_failures": top20_risk_fails,
                "top20_risk_capture_share": float(top20_risk_fails / tot_fails),
                "top20_raw_captured_failures": top20_raw_fails,
                "top20_raw_capture_share": float(top20_raw_fails / tot_fails),
                "worst10_chips_ids": [entries[i]["chip_id"] for i in order_fail[:10]],
                "worst10_chips_failures": worst10_fails,
                "worst10_chips_share": float(worst10_fails / tot_fails),
            }
    return risk_csv_rows, summary


def make_four_figures(
    chip_rows: List[dict],
    noise_rows: List[dict],
    risk_rows: List[dict],
    harm_rows: List[dict],
    summary: dict,
) -> List[str]:
    """按文档第 4 节要求生成四张高清图（均保存在 results/figures/）。"""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 180,
            "savefig.bbox": "tight",
        }
    )

    def get_cvec(stage: int, regime: str, lam: float, arm: str, bud: int, col: str) -> np.ndarray:
        sub = [
            r for r in chip_rows
            if r["stage"] == stage and r["regime"] == regime and abs(r["lam"] - lam) < 1e-9 and r["arm"] == arm and r["budget"] == bud
        ]
        sub.sort(key=lambda r: r["chip_id"])
        return np.array([float(r[col]) for r in sub], dtype=np.float64)

    paths: List[str] = []

    # -------------------------------------------------------------------------
    # Fig 1: Stage 1 配对差值（Strong & Moderate S30）
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), sharey=False)
    fig.subplots_adjust(wspace=0.26)
    comps = [
        ("D8 − B1_sym2\n(1,600)\n[Primary]", "Direct8", 8, "B1_sym2", 1600, "#1f77b4"),
        ("D8 − B1_sym2\n(6,400)", "Direct8", 8, "B1_sym2", 6400, "#2ca02c"),
        ("D8 − B1\n(1,600)", "Direct8", 8, "B1", 1600, "#ff7f0e"),
        ("D8 − B1\n(6,400)", "Direct8", 8, "B1", 6400, "#9467bd"),
        ("D8 − B0\n(Uncal.)", "Direct8", 8, "B0", 0, "#7f7f7f"),
    ]
    for ax, reg, title in zip(axes, ("strong", "moderate"), ("Strong Mismatch (100 new chips)", "Moderate Mismatch (100 new chips)")):
        xs = np.arange(len(comps))
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
        for i, (lbl, a_arm, a_b, b_arm, b_b, col) in enumerate(comps):
            diff = (get_cvec(1, reg, 0.0, a_arm, a_b, "S30_seq_pass_rate_mean") - get_cvec(1, reg, 0.0, b_arm, b_b, "S30_seq_pass_rate_mean")) * 100.0
            jitter = np.linspace(-0.18, 0.18, len(diff))
            ax.scatter(np.full_like(diff, i) + jitter, diff, s=11, alpha=0.35, color=col, edgecolors="none")
            m = float(np.mean(diff))
            rng_p = make_rng(1, 2, 6, 99, i, 0)
            ci = np.percentile(np.mean(diff[rng_p.integers(0, len(diff), size=(4000, len(diff)))], axis=1), [2.5, 97.5])
            ax.errorbar(i, m, yerr=[[m - ci[0]], [ci[1] - m]], fmt="o", color="black", markersize=6, capsize=4, linewidth=1.6, zorder=5)
            ax.text(i, ci[1] + (3.0 if reg == "strong" else 1.8), f"{m:+.2f} pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels([c[0] for c in comps], fontsize=8.5)
        ax.set_ylabel("Paired S30 Sequence Pass Rate Diff (pp)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Fig 1. Stage 1 Direct8 (D8) Paired Comparisons on New S30 Sequences (Mean & 95% Chip-Bootstrap CI)", fontsize=11.5, fontweight="bold", y=1.01)
    p1 = FIG_DIR / "fig1_stage1_paired_diffs.png"
    fig.savefig(p1)
    plt.close(fig)
    paths.append(str(p1))

    # -------------------------------------------------------------------------
    # Fig 2: Direct4 vs Direct8 干净与 1°/3° 观测噪声敏感性
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
    fig.subplots_adjust(wspace=0.26)
    sigmas = [0.0, 1.0, 3.0]
    for ax, reg, title in zip(axes, ("strong", "moderate"), ("Strong Mismatch (100 chips × 20 noise reps)", "Moderate Mismatch (100 chips × 20 noise reps)")):
        d4_means, d4_los, d4_his = [], [], []
        d8_means, d8_los, d8_his = [], [], []
        for sg in sigmas:
            if sg == 0.0:
                v4 = get_cvec(1, reg, 0.0, "Direct4", 4, "S30_seq_pass_rate_mean") * 100.0
                v8 = get_cvec(1, reg, 0.0, "Direct8", 8, "S30_seq_pass_rate_mean") * 100.0
            else:
                sub = [r for r in noise_rows if r["regime"] == reg and abs(r["sigma_deg"] - sg) < 1e-9]
                sub.sort(key=lambda r: r["chip_id"])
                v4 = np.array([r["D4_S30_pass_rate_mean"] * 100.0 for r in sub])
                v8 = np.array([r["D8_S30_pass_rate_mean"] * 100.0 for r in sub])
            rng_p = make_rng(1, 2, 6, 98, int(sg), 0)
            idx = rng_p.integers(0, len(v4), size=(4000, len(v4)))
            c4 = np.percentile(np.mean(v4[idx], axis=1), [2.5, 97.5])
            c8 = np.percentile(np.mean(v8[idx], axis=1), [2.5, 97.5])
            d4_means.append(float(np.mean(v4))); d4_los.append(float(np.mean(v4) - c4[0])); d4_his.append(float(c4[1] - np.mean(v4)))
            d8_means.append(float(np.mean(v8))); d8_los.append(float(np.mean(v8) - c8[0])); d8_his.append(float(c8[1] - np.mean(v8)))
        x = np.arange(len(sigmas))
        ax.errorbar(x - 0.06, d4_means, yerr=[d4_los, d4_his], fmt="-s", color="#d62728", label="Direct4 (4 angles)", capsize=4, linewidth=2)
        ax.errorbar(x + 0.06, d8_means, yerr=[d8_los, d8_his], fmt="-o", color="#1f77b4", label="Direct8 (8 angles)", capsize=4, linewidth=2)
        ylo = min(m - lo for m, lo in zip(d4_means + d8_means, d4_los + d8_los))
        yhi = max(m + hi for m, hi in zip(d4_means + d8_means, d4_his + d8_his))
        span = max(1.0, yhi - ylo)
        ax.set_ylim(ylo - 0.14 * span, yhi + 0.16 * span)
        for xi, (m4, m8, hi8) in enumerate(zip(d4_means, d8_means, d8_his)):
            ax.annotate(
                f"D8−D4={m8-m4:+.2f} pp",
                (xi, m8 + hi8 + 0.03 * span),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(["Clean (0°)", "Noise σ=1°", "Noise σ=3°"])
        ax.set_ylabel("S30 Sequence Pass Rate (%)")
        ax.set_title(title)
        ax.legend(frameon=False, loc="lower left")
        ax.grid(alpha=0.25)
    fig.suptitle("Fig 2. Direct4 vs Direct8 Noise Sensitivity on S30 (First 4 Angles Share Measurement Noise)", fontsize=11.5, fontweight="bold", y=1.01)
    p2 = FIG_DIR / "fig2_direct4_vs_8_noise.png"
    fig.savefig(p2)
    plt.close(fig)
    paths.append(str(p2))

    # -------------------------------------------------------------------------
    # Fig 3: 风险排序捕获曲线 & 强档失败集中度
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    rk_s = [r for r in risk_rows if r["regime"] == "strong"]
    tot_f = max(1, sum(r["direct8_S30_fail_count"] for r in rk_s))
    ord_risk = sorted(rk_s, key=lambda r: (-r["risk_rms_deg"], r["chip_id"]))
    ord_raw = sorted(rk_s, key=lambda r: (-r["raw_rms_deg"], r["chip_id"]))
    ord_oracle = sorted(rk_s, key=lambda r: (-r["direct8_S30_fail_count"], r["chip_id"]))

    k_axis = np.arange(1, len(rk_s) + 1)
    cum_risk = np.cumsum([r["direct8_S30_fail_count"] for r in ord_risk]) / tot_f * 100.0
    cum_raw = np.cumsum([r["direct8_S30_fail_count"] for r in ord_raw]) / tot_f * 100.0
    cum_oracle = np.cumsum([r["direct8_S30_fail_count"] for r in ord_oracle]) / tot_f * 100.0

    ax = axes[0]
    rs = summary["stage1"]["risk_prediction"]["strong"]
    rho_rk_s = f"{rs['rho_risk_spearman']:.3f}" if rs["rho_risk_spearman"] is not None else "NA"
    rho_rw_s = f"{rs['rho_raw_rms_spearman']:.3f}" if rs["rho_raw_rms_spearman"] is not None else "NA"
    ax.plot(k_axis, cum_oracle, linestyle=":", color="#444444", linewidth=1.6, label="Oracle Concentration")
    ax.plot(k_axis, cum_risk, color="#1f77b4", linewidth=2.2, label=f"Residual Risk (ρ={rho_rk_s})")
    ax.plot(k_axis, cum_raw, color="#ff7f0e", linewidth=2.0, linestyle="--", label=f"Raw Drift RMS (ρ={rho_rw_s})")
    ax.plot([0, 100], [0, 100], color="#aaaaaa", linestyle="-.", linewidth=1.0, label="Random Baseline")
    ax.axvline(20, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.scatter([20, 20], [cum_risk[19], cum_raw[19]], color=["#1f77b4", "#ff7f0e"], zorder=5)
    ax.text(22, cum_risk[19] - 4, f"Top-20 Risk: {cum_risk[19]:.1f}%", fontsize=8.5, color="#1f77b4", fontweight="bold")
    ax.text(22, max(8, cum_raw[19] - 11), f"Top-20 Raw: {cum_raw[19]:.1f}%", fontsize=8.5, color="#ff7f0e")
    ax.set_xlabel("Top-K Flagged Chips (out of 100 Strong Chips)")
    ax.set_ylabel("Cumulative Share of Direct8 S30 Failures (%)")
    ax.set_title(f"Pre-Calibration Risk Ranking (Total Fails = {tot_f}/3,000)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.25)

    # 右图：不同校准臂在强档的失败集中度（最差 10% 芯片占比）
    ax2 = axes[1]
    arm_specs = [
        ("Direct8", 8, "#1f77b4"),
        ("B1_sym2@1600", 1600, "#2ca02c"),
        ("B1_sym2@6400", 6400, "#17becf"),
        ("B1@1600", 1600, "#ff7f0e"),
        ("B0", 0, "#7f7f7f"),
    ]
    for lbl, bud, col in arm_specs:
        arm_name = lbl.split("@")[0]
        fc = get_cvec(1, "strong", 0.0, arm_name, bud, "S30_seq_fail_count_sum")
        tot_a = max(1.0, float(np.sum(fc)))
        fc_sorted = np.sort(fc)[::-1]
        cum_a = np.cumsum(fc_sorted) / tot_a * 100.0
        w10 = cum_a[9]
        ax2.plot(k_axis, cum_a, linewidth=2.0, color=col, label=f"{lbl}: worst-10%={w10:.1f}%")
    ax2.axvline(10, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_xlabel("Worst-K Chips Ranked by Own Failure Count (out of 100)")
    ax2.set_ylabel("Cumulative Failure Share (%)")
    ax2.set_title("Failure Concentration Across Strong Chips")
    ax2.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax2.grid(alpha=0.25)
    fig.suptitle("Fig 3. Pre-Calibration Failure Risk Prediction & Chip-Level Failure Concentration (Strong)", fontsize=11.5, fontweight="bold")
    p3 = FIG_DIR / "fig3_risk_ranking_concentration.png"
    fig.savefig(p3)
    plt.close(fig)
    paths.append(str(p3))

    # -------------------------------------------------------------------------
    # Fig 4: Stage 2 破缺强度 λ 下的 A1 变化与偏置增益 G_λ
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    fig.subplots_adjust(wspace=0.28)
    lams = list(STAGE2_LAMBDAS)
    xl = np.arange(len(lams))

    # 左图：64 角 A1 中位数随 λ 变化（B0, B1_sym2@1600, B1_sym2+bias@1600, Direct8, Direct8+bias）
    ax = axes[0]
    harm_curves = [
        ("B0", 0, "#7f7f7f", "-o"),
        ("B1_sym2@1600", 1600, "#1f77b4", "--s"),
        ("B1_sym2+bias@1600", 1600, "#2ca02c", "-s"),
        ("Direct8", 8, "#ff7f0e", "--^"),
        ("Direct8+bias", 8, "#d62728", "-^"),
    ]
    for lbl, bud, col, fmt in harm_curves:
        arm_n = lbl.split("@")[0]
        meds = []
        for lm in lams:
            vals = [
                h["A1_deg"] for h in harm_rows
                if h["stage"] == 2 and abs(h["lam"] - lm) < 1e-9 and h["arm"] == arm_n and h["budget"] == bud and np.isfinite(h["A1_deg"])
            ]
            meds.append(float(np.median(vals)) if vals else float("nan"))
        ax.plot(xl, meds, fmt, color=col, linewidth=2.0, markersize=6, label=lbl)
    ax.set_xticks(xl)
    ax.set_xticklabels([f"λ={lm:g}" for lm in lams])
    ax.set_ylabel("Median 1st-Harmonic Amplitude A1 (deg)")
    ax.set_title("First-Harmonic Drift A1 vs λ")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # 右图：偏置增益 G_λ（S30 整序列通过率差 pp，带 95% Bootstrap CI）
    ax2 = axes[1]
    ax2.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    gain_curves = [
        ("G_λ: B1_sym2+bias − B1_sym2 (1,600) [Key]", "B1_sym2+bias", "B1_sym2", 1600, "#2ca02c", -0.10),
        ("Direct8+bias − Direct8 (8 obs)", "Direct8+bias", "Direct8", 8, "#d62728", 0.0),
        ("B1+ − B1 (1,600)", "B1+", "B1", 1600, "#1f77b4", +0.10),
    ]
    for lbl, a_arm, b_arm, bud, col, off in gain_curves:
        ms, los, his = [], [], []
        for lm in lams:
            va = get_cvec(2, "strong", lm, a_arm, bud, "S30_seq_pass_rate_mean")
            vb = get_cvec(2, "strong", lm, b_arm, bud, "S30_seq_pass_rate_mean")
            res_p = paired_boot_diff(va, vb, make_rng(2, 2, 6, 77, bud, int(lm * 100)), scale=100.0)
            m = res_p["mean_diff"]
            ci = res_p["bootstrap_95ci_mean"]
            ms.append(m); los.append(m - ci[0]); his.append(ci[1] - m)
        ax2.errorbar(xl + off, ms, yerr=[los, his], fmt="-o", color=col, capsize=4, linewidth=2.0, label=lbl)
    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"λ={lm:g}" for lm in lams])
    ax2.set_ylabel("Bias Gain on S30 Sequence Pass Rate (pp)")
    ax2.set_title("Dynamic Recovery Gain from Planar Bias (50 Chips)")
    ax2.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax2.grid(alpha=0.25)

    fig.suptitle("Fig 4. Controlled Symmetry Breaking φ_λ(x) = tanh(x) + λ|tanh(x)|: A1 Emergence & Bias Gain", fontsize=11.5, fontweight="bold", y=1.01)
    p4 = FIG_DIR / "fig4_stage2_symmetry_bias_gain.png"
    fig.savefig(p4)
    plt.close(fig)
    paths.append(str(p4))
    return paths


def estimate_route_b_budget(spec: dict) -> dict:
    """按第 3 节要求仅提交路线 B 的轨迹、耗时与显存估算，不启动计算。"""
    ms_m50 = float(spec["stage0_tests"]["unit_d_equiv_and_timing"]["microbench"]["spsa_step_M50_ms"])
    # 单 run 200 步耗时基准 (N=200)
    sec_per_run_n200 = (ms_m50 / 50.0) * 200.0 / 1000.0

    # 1. 先改失配（N=200, tanh, g_bulk ∈ {0, 0.2, 0.5}, 30 chips + Q4+Z 对照）
    # 假设评估 B0, Direct8, B1_sym2, B1+, B2, Free_rank2（4 个 SPSA 臂 × 5 seeds × 6400 + dev 5 chips × 3 g_bulk）
    b1_confirm_spsa = 30 * 3 * 4 * 5 * 6400
    b1_dev_spsa = 5 * 3 * 4 * 16 * 6400  # 16 grid pts
    b1_direct = 30 * 3 * 8
    b1_total = b1_confirm_spsa + b1_dev_spsa + b1_direct

    # 2. 再改规模（N ∈ {100, 200, 300, 1000}, 每点 10 芯片试跑, 6 臂：B0, Direct8, B1_sym2, B1+, B2, Free_rank2）
    # 4 个 SPSA 臂 × 5 seeds × 6400 + 同等 dev (5 chips × 16 grid pts × 4 arms × 6400)
    scale_rows = {}
    total_b2_traj = 0
    total_b2_sec = 0.0
    for N_val in (100, 200, 300, 1000):
        confirm_t = 10 * 4 * 5 * 6400
        dev_t = 5 * 4 * 16 * 6400
        dir_t = 10 * 8
        tot_t = confirm_t + dev_t + dir_t
        total_b2_traj += tot_t
        # GEMM 复杂度按 (N/200)^2 粗估，Free_rank2/B2 额外开销 ~1.4x
        cost_factor = max(0.4, (N_val / 200.0) ** 2) * 1.35
        n_runs = 10 * 4 * 5 + 5 * 4 * 16  # 520 runs
        est_sec = n_runs * sec_per_run_n200 * cost_factor
        total_b2_sec += est_sec
        # 显存粗估：batch M=50, 32 traj, N, fp32 -> weights + activations
        est_mem_mb = round((50 * N_val * N_val * 4 + 50 * 32 * N_val * 4 * 6) / (1024 ** 2), 1)
        scale_rows[f"N={N_val}"] = {
            "n_confirm_chips_pilot": 10,
            "n_dev_chips": 5,
            "confirm_spsa_trajectories": confirm_t,
            "dev_spsa_trajectories": dev_t,
            "direct8_obs_trajectories": dir_t,
            "total_static_trajectories": tot_t,
            "est_wall_time_sec_M5_GPU": round(est_sec, 1),
            "est_batch50_peak_gpu_mb": est_mem_mb,
            "budget_curve_eval_points": [320, 800, 1600, 3200, 6400],
        }

    return {
        "note": "Budget estimate only; zero Route B computation was executed in v1.3.",
        "step1_independent_bulk_mismatch_N200": {
            "g_bulk_grid": [0.0, 0.2, 0.5],
            "n_confirm_chips": 30,
            "includes_Q4_plus_Z_attribution_control": True,
            "confirm_spsa_trajectories": b1_confirm_spsa,
            "dev_spsa_trajectories": b1_dev_spsa,
            "direct8_obs_trajectories": b1_direct,
            "total_static_trajectories": b1_total,
            "est_wall_time_min_M5_GPU": round(((30 * 3 * 4 * 5 + 5 * 3 * 4 * 16) * sec_per_run_n200 * 1.35) / 60.0, 2),
        },
        "step2_scale_pilot_10chips_per_N": {
            "arms": ["B0", "Direct8", "B1_sym2", "B1+", "B2", "Free_rank2"],
            "by_N": scale_rows,
            "total_static_trajectories_all_N": total_b2_traj,
            "total_est_wall_time_min_M5_GPU": round(total_b2_sec / 60.0, 2),
        },
        "step3_interaction_grid": "Deferred until Step 1 and Step 2 results are reviewed; would require separate preregistration of full (N x g_bulk) table and right-censored time-to-target analysis.",
    }


def write_report_md(
    path: Path,
    spec: dict,
    dev_lock: dict,
    summary: dict,
    costs: dict,
    replay_summary: dict,
    readonly_ok: bool,
) -> None:
    s1 = summary["stage1"]
    p_est = s1["primary_estimand"]
    rk_s = s1["risk_prediction"]["strong"]
    s2 = summary["stage2"]
    g_key = s2["primary_contrast_G0p25_minus_G0_1600"]
    n_s = s1["noise_diagnostic"]["strong"]
    n_m = s1["noise_diagnostic"]["moderate"]

    # 提取最不利结果用于首页直答
    d8_s_w10 = rk_s.get("worst10_chips_share")
    d8_s_w10_str = f"{d8_s_w10*100:.1f}%" if d8_s_w10 is not None else "NA"
    ci_p = p_est["bootstrap_95ci_mean"]
    ci_g = g_key["bootstrap_95ci_mean"]

    lines = [
        "# Paper 8 v1.3 — 直接角度估计、失败预警与受控对称性破缺独立确认报告",
        "",
        f"- **生成时间（UTC）**：`{summary['generated_at_utc']}`",
        f"- **双锁定指纹**：`preregistered_spec.json` (`{summary['locks']['preregistered_spec_sha256'][:16]}...`)、`dev_lock.json` (`{summary['locks']['dev_lock_sha256'][:16]}...`)",
        f"- **旧版本只读保护**：v1.1 与 v1.2 原件运行前后 SHA-256 全部未变（`all_unchanged = {readonly_ok}`）",
        f"- **旧 60 芯片回归验证**：中档 `899/900`、强档 `846/900`（MLX `float32` 与 CPU `float64` 均精确吻合目标）",
        "",
        "## 首页四问直答（含不确定性与最不利结果）",
        "",
        f"1. **8 角直接法相对基准差多少？**（唯一主估计量：强档、新主集 `S30`、`Direct8 − B1_sym2@1600`）",
        f"   - 强档 100 块新芯片上，`Direct8`（8 条静态观测）整序列通过率为 **`{p_est['mean_a']:.2f}%`**，`B1_sym2@1600`（5 种子平均）为 **`{p_est['mean_b']:.2f}%`**（未校准 `B0` 为 `{s1['group_summary']['strong']['B0@0']['S30_seq_pass_rate_mean']*100:.2f}%`）。",
        f"   - 芯片级配对均值差 **`{p_est['mean_diff_pp']:+.2f}` pp**（中位差 `{p_est['median_diff_pp']:+.2f}` pp，胜/平/负 = `{p_est['wins_pos']}/{p_est['ties_zero']}/{p_est['losses_neg']}`），10,000 次芯片配对 Bootstrap 95% 区间为 **`[{ci_p[0]:+.2f}, {ci_p[1]:+.2f}]` pp**（{'**区间跨零，方向仍不确定**' if p_est['ci_crosses_zero'] else '区间不跨零'}；均针对固定序列 `S30`）。",
        f"   - **最不利结果**：强档 `Direct8` 仍有 `{rk_s['total_direct8_S30_failures']}/3,000` 条序列失败，分布在 `{rk_s.get('chips_with_any_direct8_failure', 'NA')}/100` 块芯片上，其中最差 10% 芯片（10 块）贡献了 `{rk_s['worst10_chips_failures']}/{rk_s['total_direct8_S30_failures']}`（**`{d8_s_w10_str}`**）的失败；相对 `B1@1600` 的配对差为 `{s1['secondary_contrasts']['strong']['Direct8 - B1@1600']['mean_diff_pp']:+.2f}` pp（95% CI `[{s1['secondary_contrasts']['strong']['Direct8 - B1@1600']['bootstrap_95ci_mean'][0]:+.2f}, {s1['secondary_contrasts']['strong']['Direct8 - B1@1600']['bootstrap_95ci_mean'][1]:+.2f}]` pp）。",
        "",
        f"2. **4 角在干净和有噪声时分别损失多少？**（`Direct4` vs `Direct8`，均在 `S30` 上，前四角共享噪声）",
        f"   - **无噪声（干净）**：因无偏置 `tanh` 环严格满足 `D(θ+π)=D(θ)`，`Direct4` 与 `Direct8` 的估计矩阵最大差仅 `{max(s1['direct_reuse_checks']['moderate']['max_abs_C_diff_D4_vs_D8'], s1['direct_reuse_checks']['strong']['max_abs_C_diff_D4_vs_D8']):.2e}`，两档损失均为 **`0.00 pp`**（此一致为奇对称代数必然，不作两次独立成功）。",
        f"   - **有观测噪声（合成角噪声，20 重复/芯片）**：",
        f"     - 强档 `σ=1°`：`Direct4 = {n_s['1.0']['D4_mean_pct']:.2f}%` vs `Direct8 = {n_s['1.0']['D8_mean_pct']:.2f}%`，4 角损失 **`{n_s['1.0']['D4_minus_D8']['mean_diff']:+.2f}` pp**（95% CI `[{n_s['1.0']['D4_minus_D8']['bootstrap_95ci_mean'][0]:+.2f}, {n_s['1.0']['D4_minus_D8']['bootstrap_95ci_mean'][1]:+.2f}]` pp）；",
        f"     - 强档 `σ=3°`：`Direct4 = {n_s['3.0']['D4_mean_pct']:.2f}%` vs `Direct8 = {n_s['3.0']['D8_mean_pct']:.2f}%`，4 角损失 **`{n_s['3.0']['D4_minus_D8']['mean_diff']:+.2f}` pp**（95% CI `[{n_s['3.0']['D4_minus_D8']['bootstrap_95ci_mean'][0]:+.2f}, {n_s['3.0']['D4_minus_D8']['bootstrap_95ci_mean'][1]:+.2f}]` pp）；",
        f"     - 中档 `σ=1° / 3°`：4 角损失分别为 `{n_m['1.0']['D4_minus_D8']['mean_diff']:+.2f}` pp 与 `{n_m['3.0']['D4_minus_D8']['mean_diff']:+.2f}` pp。",
        f"   - **最不利结果**：强档在 `σ=3°` 下，即使使用 8 角平均降噪，`Direct8` 仍从干净的 `{p_est['mean_a']:.2f}%` 下降至 `{n_s['3.0']['D8_mean_pct']:.2f}%`（降 `{n_s['3.0']['D8_mean_pct'] - p_est['mean_a']:+.2f}` pp），而 4 角额外损失扩大至 `{n_s['3.0']['D4_minus_D8']['mean_diff']:+.2f}` pp。",
        "",
        f"3. **事先能否找到容易失败的芯片？**（强档 100 芯片，仅用首次 8 角观测的残差 `risk` vs 原始漂移 `raw_rms`）",
        f"   - 残差风险 `risk` 与 `Direct8` `S30` 失败率的 Spearman 相关为 **`ρ = {rk_s['rho_risk_spearman']:.4f}`**（95% CI `[{rk_s['rho_risk_bootstrap_95ci'][0]:.3f}, {rk_s['rho_risk_bootstrap_95ci'][1]:.3f}]`）；简单基线 `raw_rms` 为 **`ρ = {rk_s['rho_raw_rms_spearman']:.4f}`**（95% CI `[{rk_s['rho_raw_rms_bootstrap_95ci'][0]:.3f}, {rk_s['rho_raw_rms_bootstrap_95ci'][1]:.3f}]`）。",
        f"   - 两相关之差 `ρ_risk − ρ_raw` = **`{rk_s['rho_diff_risk_minus_raw']:+.4f}`**，95% Bootstrap 区间 **`[{rk_s['rho_diff_bootstrap_95ci'][0]:+.3f}, {rk_s['rho_diff_bootstrap_95ci'][1]:+.3f}]`**（{'**区间跨零，相对原始漂移基线的增量预测价值不稳定，按预注册规则保留为探索结果或放弃增量预警主张**' if rk_s['rho_diff_ci_crosses_zero'] else '区间不跨零，残差风险显著优于原始漂移基线'}）。",
        f"   - Top-20 捕获失败占比：`risk` 捕获 **`{rk_s['top20_risk_captured_failures']}/{rk_s['total_direct8_S30_failures']}` ({rk_s['top20_risk_capture_share']*100:.1f}%)**，`raw_rms` 捕获 **`{rk_s['top20_raw_captured_failures']}/{rk_s['total_direct8_S30_failures']}` ({rk_s['top20_raw_capture_share']*100:.1f}%)**。",
        f"   - **最不利结果与边界**：即使 `risk` 有效，Top-20 之外仍遗漏 `{(1-rk_s['top20_risk_capture_share'])*100:.1f}%` 的失败；且 8 角采样存在混叠（无法识别全部四阶相位），不得将四阶漂移写成已证实的唯一失败原因。",
        "",
        f"4. **打破对称后，增加偏置有没有恢复连续切换？**（阶段 2，50 块新强档芯片，`φ_λ(x) = tanh(x) + λ|tanh(x)|`）",
        f"   - `B0` 一阶谐波 `A1` 中位数随 `λ = 0 → 0.25 → 1` 由 **`{s2['b0_harmonics_by_lambda']['0.0']['A1_median_deg']:.4f}° → {s2['b0_harmonics_by_lambda']['0.25']['A1_median_deg']:.2f}° → {s2['b0_harmonics_by_lambda']['1.0']['A1_median_deg']:.2f}°`**（半周不对称最大值中位数 `{s2['b0_harmonics_by_lambda']['0.0']['half_asym_median_deg']:.2e}° → {s2['b0_harmonics_by_lambda']['0.25']['half_asym_median_deg']:.2f}° → {s2['b0_harmonics_by_lambda']['1.0']['half_asym_median_deg']:.2f}°`）。",
        f"   - **关键机制对比（`S30`, 1,600 轨迹，`G_0.25 − G_0`，其中 `G_λ = B1_sym2+bias − B1_sym2`）**：",
        f"     - `G_0 = {s2['G_by_lambda_1600']['0.0']['mean_diff']:+.2f}` pp，`G_0.25 = {s2['G_by_lambda_1600']['0.25']['mean_diff']:+.2f}` pp，`G_1.0 = {s2['G_by_lambda_1600']['1.0']['mean_diff']:+.2f}` pp；",
        f"     - **`G_0.25 − G_0` = `{g_key['mean_diff_pp']:+.2f}` pp**（中位差 `{g_key['median_diff_pp']:+.2f}` pp，胜/平/负 = `{g_key['wins_pos']}/{g_key['ties_zero']}/{g_key['losses_neg']}`），95% Bootstrap 区间 **`[{ci_g[0]:+.2f}, {ci_g[1]:+.2f}]` pp**（{'**区间跨零**' if g_key['ci_crosses_zero'] else '区间不跨零'}）。",
        f"   - 辅助对比（`λ=0.25`）：`Direct8+bias − Direct8` = `{s2['auxiliary_contrasts']['0.25']['Direct8+bias - Direct8@8']['mean_diff']:+.2f}` pp（`λ=1`: `{s2['auxiliary_contrasts']['1.0']['Direct8+bias - Direct8@8']['mean_diff']:+.2f}` pp）；`B1+ − B1@1600` = `{s2['auxiliary_contrasts']['0.25']['B1+ - B1@1600']['mean_diff']:+.2f}` pp（`λ=1`: `{s2['auxiliary_contrasts']['1.0']['B1+ - B1@1600']['mean_diff']:+.2f}` pp）；同为 4 参数的 `B1_sym2+bias − B1@1600` 在 `λ=0.25 / 1.0` 为 `{s2['auxiliary_contrasts']['0.25']['B1_sym2+bias - B1@1600']['mean_diff']:+.2f}` pp / `{s2['auxiliary_contrasts']['1.0']['B1_sym2+bias - B1@1600']['mean_diff']:+.2f}` pp。",
        f"   - **最不利结果与边界**：随着 `λ` 增至 `1.0`，`B0` 平均活动与离平面度同步上升（`off_plane_rms_ratio` 由 `{s2['b0_harmonics_by_lambda']['0.0']['off_plane_median']:.3f}` 升至 `{s2['b0_harmonics_by_lambda']['1.0']['off_plane_median']:.3f}`），直接法的线性小扰动一阶偏置近似在 `λ=1.0` 下若出现落后于 SPSA 联合训练的现象，应保留为线性近似失效证据而非归因于单因素。",
        "",
        "---",
        "",
        "## 一、四张核心诊断与结果图",
        "",
        "![Fig 1](figures/fig1_stage1_paired_diffs.png)",
        "",
        "![Fig 2](figures/fig2_direct4_vs_8_noise.png)",
        "",
        "![Fig 3](figures/fig3_risk_ranking_concentration.png)",
        "",
        "![Fig 4](figures/fig4_stage2_symmetry_bias_gain.png)",
        "",
        "---",
        "",
        "## 二、阶段 1 完整汇总表（每档 100 块新芯片）",
        "",
        "### 2.1 主表（静态留出角、`S30`、旋转复测 3 起点、旧 30 条附表、静动缺口）",
        "",
        "| Regime | Arm@Budget | 静态通过率 | 静态最大漂移 中位数 (IQR) | **`S30` 整序列通过率** | `S30` 单跳率 | 30/30 全过芯片 | 旋转 3 起点 (`31.5°/40.5°/49.5°`) | 旧 30 条附表 | 静态通过但有动态失败运行 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |",
    ]

    for reg in ("strong", "moderate"):
        for arm_b in ("B0@0", "Direct4@4", "Direct8@8", "B1_sym2@1600", "B1_sym2@6400", "B1@1600", "B1@6400"):
            g = s1["group_summary"][reg][arm_b]
            md = g["static_max_drift_deg"]
            gap_n, gap_d = g["static_pass_with_dyn_fail_runs"], g["static_pass_runs_total"]
            gap_s = f"{gap_n}/{gap_d} ({gap_n/gap_d*100:.1f}%)" if gap_d > 0 else "0/0 (NA)"
            lines.append(
                f"| {reg} | `{arm_b}` | {g['static_pass_rate']*100:.1f}% | "
                f"{md['median']:.2f}° ({md['iqr']:.2f}°) | **{g['S30_seq_pass_rate_mean']*100:.2f}%** | "
                f"{g['S30_hop_acc_mean']*100:.2f}% | {g['all30_pass_chips']}/100 | "
                f"{g['rot9_mean']*100:.1f}% / {g['rot18_mean']*100:.1f}% / {g['rot27_mean']*100:.1f}% | "
                f"{g['old30_mean']*100:.2f}% | {gap_s} |"
            )

    lines.extend(
        [
            "",
            f"- 旋转复测方向覆盖：4 个起点合计覆盖 **`{spec['sequences']['target_direction_coverage']['n_unique_total_across_all_starts']}`** 个不同目标方向（单起点 `22.5°` 覆盖 `{spec['sequences']['target_direction_coverage']['per_start']['22.5']['n_unique_targets']}` 个）。",
            "- 参照（`Ideal` / `Q4-only`，`λ=0`）：`S30@22.5°` 与 3 个旋转起点及旧 30 条均完整报告于 `preregistered_spec.json` 与 `summary.json`。",
            "",
            "### 2.2 阶段 1 配对差值与按跳幅分层（强档 `S30`）",
            "",
            "| 对比（强档 `S30`） | 均值差 (pp) | 中位差 (pp) | 95% Boot CI (pp) | 胜/平/负 |",
            "| --- | ---: | ---: | --- | --- |",
        ]
    )
    for cname, cd in s1["secondary_contrasts"]["strong"].items():
        ci = cd["bootstrap_95ci_mean"]
        lines.append(
            f"| `{cname}` | {cd['mean_diff_pp']:+.2f} | {cd['median_diff_pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
            f"{cd['wins_pos']}/{cd['ties_zero']}/{cd['losses_neg']} |"
        )

    lines.extend(
        [
            "",
            "| 强档 `S30` 按跳幅分层单跳通过率（分母均为每档每运行 50 跳 × 运行数） | `|Δ|=72°` | `|Δ|=108°` | `|Δ|=144°` |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    hs_d = s1["hop_stratification_S30"]
    for arm_b in ("B0@0", "Direct8@8", "B1_sym2@1600", "B1@1600"):
        c72 = hs_d[f"strong|{arm_b}|abs72"]
        c108 = hs_d[f"strong|{arm_b}|abs108"]
        c144 = hs_d[f"strong|{arm_b}|abs144"]
        lines.append(
            f"| `{arm_b}` | {c72['rate']*100:.2f}% ({c72['pass']}/{c72['total']}) | "
            f"{c108['rate']*100:.2f}% ({c108['pass']}/{c108['total']}) | "
            f"{c144['rate']*100:.2f}% ({c144['pass']}/{c144['total']}) |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 三、阶段 2 完整汇总表（50 块全新强档芯片 × 3 个 `λ`）",
            "",
            "### 3.1 `B0` 64 角谐波与活动/离平面诊断随 `λ` 变化",
            "",
            "| `λ` | `B0` 静态通过率 | `B0` `S30` 通过率 | `A1` 中位数 | `A2` 中位数 | `A3` 中位数 | 半周不对称中位数 | 平均活动 `mean(φ)` | 离平面度 `off_plane` | 包角风险 (`|D|≥175°`) | 不可解码 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for lm in STAGE2_LAMBDAS:
        bh = s2["b0_harmonics_by_lambda"][str(lm)]
        bg = s2["group_summary"][str(lm)]["B0@0"]
        lines.append(
            f"| `{lm:g}` | {bg['static_pass_rate']*100:.1f}% | {bg['S30_seq_pass_rate_mean']*100:.2f}% | "
            f"{bh['A1_median_deg']:.3f}° | {bh['A2_median_deg']:.2f}° | {bh['A3_median_deg']:.3f}° | "
            f"{bh['half_asym_median_deg']:.3f}° | {bh['mean_activity_median']:.4f} | "
            f"{bh['off_plane_median']:.4f} | {bh['near_wrap_count']}/50 | {bh['undecodable_count']}/50 |"
        )

    lines.extend(
        [
            "",
            "### 3.2 各 `λ` 下 7 臂表现（`S30` 整序列通过率 / 静态通过率 / 64 角 `A1` 中位数）",
            "",
            "| Arm@Budget | `λ=0` (`S30` / 静态 / `A1`) | `λ=0.25` (`S30` / 静态 / `A1`) | `λ=1.0` (`S30` / 静态 / `A1`) |",
            "| --- | --- | --- | --- |",
        ]
    )
    for arm_b in (
        "B0@0", "Direct8@8", "Direct8+bias@8",
        "B1_sym2@1600", "B1_sym2+bias@1600", "B1@1600", "B1+@1600",
        "B1_sym2@6400", "B1_sym2+bias@6400", "B1@6400", "B1+@6400",
    ):
        cells = []
        for lm in STAGE2_LAMBDAS:
            g = s2["group_summary"][str(lm)][arm_b]
            a1m = g["A1_median_deg"]
            a1s = f"{a1m:.2f}°" if a1m is not None else "NA"
            cells.append(f"{g['S30_seq_pass_rate_mean']*100:.2f}% / {g['static_pass_rate']*100:.1f}% / {a1s}")
        lines.append(f"| `{arm_b}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.extend(
        [
            "",
            "### 3.3 阶段 2 关键与辅助偏置机制对比（50 芯片配对）",
            "",
            "| 对比 | 均值差 (pp) | 中位差 (pp) | 95% Boot CI (pp) | 胜/平/负 |",
            "| --- | ---: | ---: | --- | --- |",
        ]
    )
    for label, d_obj in [
        ("G_0.25 − G_0 (B1_sym2, 1600) [KEY]", s2["primary_contrast_G0p25_minus_G0_1600"]),
        ("G_1.0 − G_0 (B1_sym2, 1600)", s2["diff_G_contrasts"]["G1p0_minus_G0_1600"]),
        ("G_0.25 − G_0 (B1_sym2, 6400)", s2["diff_G_contrasts"]["G0p25_minus_G0_6400"]),
        ("Direct8: G_0.25 − G_0", s2["diff_G_contrasts"]["Direct8_G0p25_minus_G0"]),
        ("Direct8: G_1.0 − G_0", s2["diff_G_contrasts"]["Direct8_G1p0_minus_G0"]),
        ("B1: G_0.25 − G_0 (1600)", s2["diff_G_contrasts"]["B1_G0p25_minus_G0_1600"]),
        ("B1: G_1.0 − G_0 (1600)", s2["diff_G_contrasts"]["B1_G1p0_minus_G0_1600"]),
        ("λ=0.25: B1_sym2+bias − B1 (4p vs 4p, 1600)", s2["auxiliary_contrasts"]["0.25"]["B1_sym2+bias - B1@1600"]),
        ("λ=1.0: B1_sym2+bias − B1 (4p vs 4p, 1600)", s2["auxiliary_contrasts"]["1.0"]["B1_sym2+bias - B1@1600"]),
    ]:
        ci = d_obj["bootstrap_95ci_mean"]
        md_val = d_obj.get("mean_diff_pp", d_obj["mean_diff"])
        med_val = d_obj.get("median_diff_pp", d_obj["median_diff"])
        lines.append(
            f"| `{label}` | {md_val:+.2f} | {med_val:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
            f"{d_obj['wins_pos']}/{d_obj['ties_zero']}/{d_obj['losses_neg']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 四、独立 CPU `float64` 数值重放、预算账单与路线 B 资源估算",
            "",
            "### 4.1 独立 CPU `float64` 稠密重放（不以 CPU 结果静默替换主表）",
            "",
            "| 抽样分组 | 重放运行数 | 静态判定差异数 | 动态判定差异数 | 最大静态漂移差 (°) | 最大动态误差差 (°) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for gname in ("direct_clean_all", "fixed_sample", "near_15deg_boundary"):
        rg = replay_summary["by_sample_group"][gname]
        lines.append(
            f"| `{gname}` | {rg['n_runs']} | {rg['static_pass_mismatch_count']} | {rg['dyn_pass_mismatch_count']} | "
            f"{rg['max_abs_static_drift_diff_deg']:.3e} | {rg['max_abs_dyn_err_diff_deg']:.3e} |"
        )

    lines.extend(
        [
            "",
            "### 4.2 本轮精确轨迹账单（校准 + 开发选参严格等于 35,083,280 条静态轨迹）",
            "",
            f"- 阶段 1 SPSA 训练：`{costs['cal_and_dev_static_trajectories']['stage1_spsa_train']:,}` 条；`Direct4/8` 实际观测：`{costs['cal_and_dev_static_trajectories']['stage1_direct_obs']:,}` 条",
            f"- 阶段 2 开发选参训练：`{costs['cal_and_dev_static_trajectories']['stage2_dev_spsa_train']:,}` 条；快照重评：`{costs['cal_and_dev_static_trajectories']['stage2_dev_snap_reeval']:,}` 条",
            f"- 阶段 2 确认集 SPSA 训练：`{costs['cal_and_dev_static_trajectories']['stage2_confirm_spsa_train']:,}` 条；`Direct8 / Direct8+bias` 共享观测：`{costs['cal_and_dev_static_trajectories']['stage2_direct_shared_obs']:,}` 条（单独部署各需 8 条）",
            f"- **校准 + 开发静态轨迹总计**：**`{costs['cal_and_dev_static_trajectories']['total']:,}`** 条",
            f"- 另计：阶段 1+2 静态/64角/动态验收轨迹、合成噪声诊断（`{costs['auxiliary_trajectories']['stage1_noise_diag_dyn_sequences']:,}` 条 `S30` 序列，零新增物理静态采样）与 CPU 重放（`{costs['auxiliary_trajectories']['cpu_fp64_replay_trajectories']:,}` 条）均单列于 `results/costs.json`。",
            "",
            "### 4.3 路线 B 后续方案预算估算（仅提交预算，本轮未启动计算）",
            "",
            f"- **Step B1（独立突触失配 `g_bulk ∈ {{0, 0.2, 0.5}}`, `N=200`, `tanh`, 30 芯片 + Q4+Z 对照）**：总静态轨迹约 **`{costs['route_b_budget_estimate']['step1_independent_bulk_mismatch_N200']['total_static_trajectories']:,}`** 条，Apple M5 GPU 预估墙钟时间 **`{costs['route_b_budget_estimate']['step1_independent_bulk_mismatch_N200']['est_wall_time_min_M5_GPU']}` 分钟**。",
            f"- **Step B2（规模试跑 `N ∈ {{100, 200, 300, 1000}}`, 每点 10 芯片 × 6 臂 × 多预算曲线）**：总静态轨迹约 **`{costs['route_b_budget_estimate']['step2_scale_pilot_10chips_per_N']['total_static_trajectories_all_N']:,}`** 条，预估墙钟时间 **`{costs['route_b_budget_estimate']['step2_scale_pilot_10chips_per_N']['total_est_wall_time_min_M5_GPU']}` 分钟**（其中 `N=1000` 在 batch=50 下显存约 `{costs['route_b_budget_estimate']['step2_scale_pilot_10chips_per_N']['by_N']['N=1000']['est_batch50_peak_gpu_mb']}` MB，需缩小并行批次以控制显存）。",
            "",
            "---",
            "",
            "## 五、偏离方案说明与外推限制",
            "",
            "- **协议执行与偏差核查**：全部种子流、新主集 `S30`、旋转复测、两次锁定顺序、开发网格选参规则、阶段 1 与阶段 2 样本量、脉冲幅值与失败判定均 100% 严格按冻结方案执行，**零事后调整、零删芯片、零扩网格**；`preregistered_spec.json` 与 `dev_lock.json` 原样未改动。",
        "- **展示层微调记录（透明留痕）**：在完成全部计算并生成初版交付后，仅对 `step4_replay_analyze_and_package.py` 的展示层做了两处无计算影响的修复（1. 修正末尾终端打印行变量名笔误 `p_est → primary_estimand`；2. 调整 Fig 1/2/4 坐标轴与标注位置避免重叠）。该修订不触碰任何随机流、模型、芯片参数或统计量，全部核心数据表与 `summary.json` 数值完全不变（修订后代码哈希以 `manifest.sha256` 为准，初版锁定哈希保留在 `preregistered_spec.json`）。",
            "- **外推限制**：",
            "  1. 本研究全部结论限定于 `N=200` 均匀环吸引子与指定行列乘性+加性模拟失配，且假设环基 `M` 已知、可精确读出角度、可向环平面写入 `ΔW = M C Mᵀ/N` 与 `M d`；尚未验证真实硬件器件接口。",
            "  2. 8 对 1,600 轨迹是两种不同反馈接口（逐角有符号观测 vs 聚合标量损失）在给定工作点下的轨迹账，不得折算为等信息量、实际运行加速或节能倍数。",
            "  3. 未完成独立随机突触失配（路线 B1）与规模放大（路线 B2）实验，不宣称通用低秩校准或标度律。",
            "  4. 下一步优先建议：若本轮复核通过，优先执行路线 B1（独立突触失配 `g_bulk` 对直接估计与低维环平面校准的破坏边界）。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    spec_path = V1_3_ROOT / "preregistered_spec.json"
    dev_path = V1_3_ROOT / "dev_lock.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    dev_lock = json.loads(dev_path.read_text(encoding="utf-8"))
    s1 = json.loads((CKPT_DIR / "stage1_bundle.json").read_text(encoding="utf-8"))
    s2 = json.loads((CKPT_DIR / "stage2_bundle.json").read_text(encoding="utf-8"))

    ring = build_ideal_ring()
    s30_seq = np.array(spec["sequences"]["S30_deg"], dtype=np.float64)

    # 1. 验证 v1.1 与 v1.2 原件运行前后哈希 100% 未变
    readonly_after = compute_readonly_hashes()
    readonly_ok = readonly_after == spec["readonly_input_hashes_before"]
    assert readonly_ok, "Readonly v1.1/v1.2 original file hash changed!"
    print("[Integrity] All v1.1 & v1.2 original files verified UNCHANGED.")

    # 2. 合并并写 observations.csv, by_run.csv, by_chip.csv, harmonics.csv, hops.csv.gz
    obs_all = s1["observations"] + s2["observations"]
    by_run_all = s1["by_run"] + s2["by_run"]
    harm_all = s1["harmonics"] + s2["harmonics"]
    by_chip_all = build_by_chip_rows(by_run_all)

    _write_csv(RESULTS_DIR / "observations.csv", obs_all)
    _write_csv(RESULTS_DIR / "by_run.csv", by_run_all)
    _write_csv(RESULTS_DIR / "by_chip.csv", by_chip_all)
    _write_csv(RESULTS_DIR / "harmonics.csv", harm_all)
    print(f"[Tables] Saved observations({len(obs_all)}), by_run({len(by_run_all)}), by_chip({len(by_chip_all)}), harmonics({len(harm_all)}).")

    hop_strat, total_hop_rows = merge_hops_and_compute_hop_stratification()
    print(f"[Tables] Merged results/hops.csv.gz ({total_hop_rows:,} hop rows).")

    # 3. 风险预测分析 -> results/risk.csv
    risk_rows, risk_summary = analyze_risk_prediction(obs_all, by_chip_all)
    _write_csv(RESULTS_DIR / "risk.csv", risk_rows)
    print(f"[Risk] Saved results/risk.csv ({len(risk_rows)} rows).")

    # 4. 独立 CPU float64 数值重放 -> results/replay_diff.csv
    print("[CPU Replay] Running independent CPU float64 dense verification...")
    replay_rows, replay_summary = run_cpu_fp64_replay(by_run_all, s30_seq, ring)
    _write_csv(RESULTS_DIR / "replay_diff.csv", replay_rows)
    print(
        f"[CPU Replay] Done {replay_summary['total_unique_runs_replayed']} runs in {replay_summary['elapsed_sec']}s: "
        f"{replay_summary['by_sample_group']}"
    )

    # 5. 统计分析：阶段 1 + 阶段 2
    def cvec(stage: int, reg: str, lam: float, arm: str, bud: int, col: str) -> np.ndarray:
        sub = [
            r for r in by_chip_all
            if r["stage"] == stage and r["regime"] == reg and abs(r["lam"] - lam) < 1e-9 and r["arm"] == arm and r["budget"] == bud
        ]
        sub.sort(key=lambda r: r["chip_id"])
        return np.array([float(r[col]) for r in sub], dtype=np.float64)

    # 阶段 1 分组汇总
    s1_group = {}
    for reg in ("moderate", "strong"):
        s1_group[reg] = {}
        for arm, bud in (("B0", 0), ("Direct4", 4), ("Direct8", 8), ("B1_sym2", 1600), ("B1_sym2", 6400), ("B1", 1600), ("B1", 6400)):
            runs = [r for r in by_run_all if r["stage"] == 1 and r["regime"] == reg and r["arm"] == arm and r["budget"] == bud]
            chips = [r for r in by_chip_all if r["stage"] == 1 and r["regime"] == reg and r["arm"] == arm and r["budget"] == bud]
            sp_runs = [r for r in runs if r["static_pass"]]
            sp_dyn_fail = [r for r in sp_runs if r["S30_seq_pass_count"] < N_S30_SEQUENCES]
            fc = np.array([c["S30_seq_fail_count_sum"] for c in chips], dtype=np.int64)
            tot_f = int(np.sum(fc))
            w10_f = int(np.sum(np.sort(fc)[::-1][:10]))
            s1_group[reg][f"{arm}@{bud}"] = {
                "n_chips": len(chips),
                "n_runs": len(runs),
                "cal_failed_runs": int(sum(1 for r in runs if r["cal_failed"])),
                "static_pass_rate": float(np.mean([r["static_pass"] for r in runs])),
                "static_max_drift_deg": _dist(np.array([c["static_max_drift_deg_mean"] for c in chips])),
                "S30_seq_pass_rate_mean": float(np.mean([c["S30_seq_pass_rate_mean"] for c in chips])),
                "S30_hop_acc_mean": float(np.mean([c["S30_hop_acc_mean"] for c in chips])),
                "all30_pass_chips": int(sum(1 for c in chips if c["S30_seq_pass_count_sum"] == c["S30_seq_total"])),
                "rot9_mean": float(np.mean([c["rot9_seq_pass_rate_mean"] for c in chips])),
                "rot18_mean": float(np.mean([c["rot18_seq_pass_rate_mean"] for c in chips])),
                "rot27_mean": float(np.mean([c["rot27_seq_pass_rate_mean"] for c in chips])),
                "old30_mean": float(np.mean([c["old30_seq_pass_rate_mean"] for c in chips])),
                "static_pass_runs_total": len(sp_runs),
                "static_pass_with_dyn_fail_runs": len(sp_dyn_fail),
                "total_S30_failures": tot_f,
                "worst10_chips_failures": w10_f,
                "worst10_chips_failure_share": float(w10_f / tot_f) if tot_f > 0 else None,
            }

    # 阶段 1 唯一主估计量与次要配对差
    primary_rng = make_rng(1, 2, ROLE_IDS["bootstrap"], 0, 0, 0)
    primary_raw = paired_boot_diff(
        cvec(1, "strong", 0.0, "Direct8", 8, "S30_seq_pass_rate_mean"),
        cvec(1, "strong", 0.0, "B1_sym2", 1600, "S30_seq_pass_rate_mean"),
        primary_rng,
        scale=100.0,
    )
    primary_estimand = {
        **primary_raw,
        "mean_diff_pp": primary_raw["mean_diff"],
        "median_diff_pp": primary_raw["median_diff"],
    }

    s1_contrasts = {}
    for reg_id, reg in ((1, "moderate"), (2, "strong")):
        s1_contrasts[reg] = {}
        pair_list = [
            ("Direct8 - B1_sym2@1600", "Direct8", 8, "B1_sym2", 1600),
            ("Direct8 - B1_sym2@6400", "Direct8", 8, "B1_sym2", 6400),
            ("Direct8 - B1@1600", "Direct8", 8, "B1", 1600),
            ("Direct8 - B1@6400", "Direct8", 8, "B1", 6400),
            ("Direct8 - Direct4", "Direct8", 8, "Direct4", 4),
            ("Direct8 - B0", "Direct8", 8, "B0", 0),
            ("B1_sym2@1600 - B0", "B1_sym2", 1600, "B0", 0),
            ("B1@1600 - B0", "B1", 1600, "B0", 0),
        ]
        for pidx, (pname, aa, ba, ab, bb) in enumerate(pair_list):
            rng_p = make_rng(1, reg_id, ROLE_IDS["bootstrap"], 0, pidx + 1, 0)
            res_p = paired_boot_diff(
                cvec(1, reg, 0.0, aa, ba, "S30_seq_pass_rate_mean"),
                cvec(1, reg, 0.0, ab, bb, "S30_seq_pass_rate_mean"),
                rng_p,
                scale=100.0,
            )
            res_p["mean_diff_pp"] = res_p["mean_diff"]
            res_p["median_diff_pp"] = res_p["median_diff"]
            s1_contrasts[reg][pname] = res_p

    # 阶段 1 噪声诊断统计
    noise_summary = {}
    for reg_id, reg in ((1, "moderate"), (2, "strong")):
        noise_summary[reg] = {}
        for sidx, sg in enumerate(STAGE1_NOISE_SIGMAS_DEG):
            sub = [r for r in s1["noise_diagnostic"] if r["regime"] == reg and abs(r["sigma_deg"] - sg) < 1e-9]
            sub.sort(key=lambda r: r["chip_id"])
            v4 = np.array([r["D4_S30_pass_rate_mean"] for r in sub])
            v8 = np.array([r["D8_S30_pass_rate_mean"] for r in sub])
            rng_n = make_rng(1, reg_id, ROLE_IDS["bootstrap"], 0, 50 + sidx, 0)
            noise_summary[reg][str(sg)] = {
                "D4_mean_pct": float(np.mean(v4) * 100.0),
                "D8_mean_pct": float(np.mean(v8) * 100.0),
                "D4_minus_D8": paired_boot_diff(v4, v8, rng_n, scale=100.0),
            }

    # 阶段 2 分组汇总、B0 谐波与偏置增益对比
    s2_group = {}
    s2_b0_harm = {}
    s2_G_1600 = {}
    s2_aux = {}
    for l_idx, lm in enumerate(STAGE2_LAMBDAS):
        lk = str(lm)
        s2_group[lk] = {}
        for arm, bud in (
            ("B0", 0), ("Direct8", 8), ("Direct8+bias", 8),
            ("B1_sym2", 1600), ("B1_sym2+bias", 1600), ("B1", 1600), ("B1+", 1600),
            ("B1_sym2", 6400), ("B1_sym2+bias", 6400), ("B1", 6400), ("B1+", 6400),
        ):
            runs = [r for r in by_run_all if r["stage"] == 2 and abs(r["lam"] - lm) < 1e-9 and r["arm"] == arm and r["budget"] == bud]
            chips = [r for r in by_chip_all if r["stage"] == 2 and abs(r["lam"] - lm) < 1e-9 and r["arm"] == arm and r["budget"] == bud]
            hs = [h for h in harm_all if h["stage"] == 2 and abs(h["lam"] - lm) < 1e-9 and h["arm"] == arm and h["budget"] == bud]
            a1_vals = [h["A1_deg"] for h in hs if np.isfinite(h["A1_deg"])]
            a2_vals = [h["A2_deg"] for h in hs if np.isfinite(h["A2_deg"])]
            s2_group[lk][f"{arm}@{bud}"] = {
                "n_chips": len(chips),
                "n_runs": len(runs),
                "cal_failed_runs": int(sum(1 for r in runs if r["cal_failed"])),
                "static_pass_rate": float(np.mean([r["static_pass"] for r in runs])),
                "static_max_drift_deg": _dist(np.array([c["static_max_drift_deg_mean"] for c in chips])),
                "S30_seq_pass_rate_mean": float(np.mean([c["S30_seq_pass_rate_mean"] for c in chips])),
                "S30_hop_acc_mean": float(np.mean([c["S30_hop_acc_mean"] for c in chips])),
                "rot_all4_mean": float(np.mean([c["rot_all4_seq_pass_rate_mean"] for c in chips])),
                "old30_mean": float(np.mean([c["old30_seq_pass_rate_mean"] for c in chips])),
                "A1_median_deg": float(np.median(a1_vals)) if a1_vals else None,
                "A2_median_deg": float(np.median(a2_vals)) if a2_vals else None,
                "near_wrap_runs": int(sum(1 for h in hs if h["near_wrap_boundary"])),
                "undecodable_runs": int(sum(1 for h in hs if h["undecodable_or_nonfinite"])),
            }
            if arm == "B0":
                s2_b0_harm[lk] = {
                    "A1_median_deg": float(np.nanmedian([h["A1_deg"] for h in hs])),
                    "A2_median_deg": float(np.nanmedian([h["A2_deg"] for h in hs])),
                    "A3_median_deg": float(np.nanmedian([h["A3_deg"] for h in hs])),
                    "A4_median_deg": float(np.nanmedian([h["A4_deg"] for h in hs])),
                    "E2_median": float(np.nanmedian([h["E2"] for h in hs if h["e2_defined"]])),
                    "half_asym_median_deg": float(np.nanmedian([h["half_period_asym_max_deg"] for h in hs])),
                    "mean_activity_median": float(np.nanmedian([h["mean_activity_phi"] for h in hs])),
                    "off_plane_median": float(np.nanmedian([h["off_plane_rms_ratio"] for h in hs])),
                    "near_wrap_count": int(sum(1 for h in hs if h["near_wrap_boundary"])),
                    "undecodable_count": int(sum(1 for h in hs if h["undecodable_or_nonfinite"])),
                }

        # 单 λ 偏置增益与 4p vs 4p
        s2_G_1600[lk] = paired_boot_diff(
            cvec(2, "strong", lm, "B1_sym2+bias", 1600, "S30_seq_pass_rate_mean"),
            cvec(2, "strong", lm, "B1_sym2", 1600, "S30_seq_pass_rate_mean"),
            make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 10 + l_idx, 0),
            scale=100.0,
        )
        s2_aux[lk] = {
            "Direct8+bias - Direct8@8": paired_boot_diff(
                cvec(2, "strong", lm, "Direct8+bias", 8, "S30_seq_pass_rate_mean"),
                cvec(2, "strong", lm, "Direct8", 8, "S30_seq_pass_rate_mean"),
                make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 20 + l_idx, 0),
                scale=100.0,
            ),
            "B1+ - B1@1600": paired_boot_diff(
                cvec(2, "strong", lm, "B1+", 1600, "S30_seq_pass_rate_mean"),
                cvec(2, "strong", lm, "B1", 1600, "S30_seq_pass_rate_mean"),
                make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 30 + l_idx, 0),
                scale=100.0,
            ),
            "B1_sym2+bias - B1@1600": paired_boot_diff(
                cvec(2, "strong", lm, "B1_sym2+bias", 1600, "S30_seq_pass_rate_mean"),
                cvec(2, "strong", lm, "B1", 1600, "S30_seq_pass_rate_mean"),
                make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 40 + l_idx, 0),
                scale=100.0,
            ),
            "B1_sym2+bias - B1_sym2@6400": paired_boot_diff(
                cvec(2, "strong", lm, "B1_sym2+bias", 6400, "S30_seq_pass_rate_mean"),
                cvec(2, "strong", lm, "B1_sym2", 6400, "S30_seq_pass_rate_mean"),
                make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 50 + l_idx, 0),
                scale=100.0,
            ),
            "B1+ - B1@6400": paired_boot_diff(
                cvec(2, "strong", lm, "B1+", 6400, "S30_seq_pass_rate_mean"),
                cvec(2, "strong", lm, "B1", 6400, "S30_seq_pass_rate_mean"),
                make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 60 + l_idx, 0),
                scale=100.0,
            ),
        }

    def g_vec(lam: float, a_arm: str, b_arm: str, bud: int) -> np.ndarray:
        return cvec(2, "strong", lam, a_arm, bud, "S30_seq_pass_rate_mean") - cvec(
            2, "strong", lam, b_arm, bud, "S30_seq_pass_rate_mean"
        )

    g_key_raw = paired_boot_diff(
        g_vec(0.25, "B1_sym2+bias", "B1_sym2", 1600),
        g_vec(0.0, "B1_sym2+bias", "B1_sym2", 1600),
        make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 1, 0),
        scale=100.0,
    )
    g_key = {**g_key_raw, "mean_diff_pp": g_key_raw["mean_diff"], "median_diff_pp": g_key_raw["median_diff"]}

    s2_diff_G = {
        "G1p0_minus_G0_1600": paired_boot_diff(
            g_vec(1.0, "B1_sym2+bias", "B1_sym2", 1600),
            g_vec(0.0, "B1_sym2+bias", "B1_sym2", 1600),
            make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 2, 0),
            scale=100.0,
        ),
        "G0p25_minus_G0_6400": paired_boot_diff(
            g_vec(0.25, "B1_sym2+bias", "B1_sym2", 6400),
            g_vec(0.0, "B1_sym2+bias", "B1_sym2", 6400),
            make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 3, 0),
            scale=100.0,
        ),
        "Direct8_G0p25_minus_G0": paired_boot_diff(
            g_vec(0.25, "Direct8+bias", "Direct8", 8),
            g_vec(0.0, "Direct8+bias", "Direct8", 8),
            make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 4, 0),
            scale=100.0,
        ),
        "Direct8_G1p0_minus_G0": paired_boot_diff(
            g_vec(1.0, "Direct8+bias", "Direct8", 8),
            g_vec(0.0, "Direct8+bias", "Direct8", 8),
            make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 5, 0),
            scale=100.0,
        ),
        "B1_G0p25_minus_G0_1600": paired_boot_diff(
            g_vec(0.25, "B1+", "B1", 1600),
            g_vec(0.0, "B1+", "B1", 1600),
            make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 6, 0),
            scale=100.0,
        ),
        "B1_G1p0_minus_G0_1600": paired_boot_diff(
            g_vec(1.0, "B1+", "B1", 1600),
            g_vec(0.0, "B1+", "B1", 1600),
            make_rng(2, 2, ROLE_IDS["bootstrap"], 0, 7, 0),
            scale=100.0,
        ),
    }

    # 6. 精确成本与路线 B 预算 -> results/costs.json
    cal_dev_total = (
        s1["costs"]["spsa_train_trajectories"]
        + s1["costs"]["direct_obs_trajectories"]
        + dev_lock["trajectories"]["stage2_dev_spsa_train"]
        + dev_lock["trajectories"]["stage2_dev_snap_reeval"]
        + s2["costs"]["spsa_train_trajectories"]
        + s2["costs"]["direct_shared_obs_trajectories"]
    )
    assert cal_dev_total == 35083280, f"Budget mismatch: {cal_dev_total}"
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    route_b = estimate_route_b_budget(spec)

    costs_out = {
        "spec_version": "Paper 8 v1.3",
        "cal_and_dev_static_trajectories": {
            "stage1_spsa_train": s1["costs"]["spsa_train_trajectories"],
            "stage1_direct_obs": s1["costs"]["direct_obs_trajectories"],
            "stage2_dev_spsa_train": dev_lock["trajectories"]["stage2_dev_spsa_train"],
            "stage2_dev_snap_reeval": dev_lock["trajectories"]["stage2_dev_snap_reeval"],
            "stage2_confirm_spsa_train": s2["costs"]["spsa_train_trajectories"],
            "stage2_direct_shared_obs": s2["costs"]["direct_shared_obs_trajectories"],
            "total": cal_dev_total,
        },
        "auxiliary_trajectories": {
            "stage1_static_eval_trajectories": s1["costs"]["static_eval_trajectories"],
            "stage1_dyn_eval_sequences": s1["costs"]["dyn_eval_sequences"],
            "stage1_harmonic64_trajectories": s1["costs"]["harmonic64_trajectories"],
            "stage1_noise_diag_dyn_sequences": s1["costs"]["noise_diag_dyn_sequences"],
            "stage2_static_eval_trajectories": s2["costs"]["static_eval_trajectories"],
            "stage2_dyn_eval_sequences": s2["costs"]["dyn_eval_sequences"],
            "stage2_harmonic64_trajectories": s2["costs"]["harmonic64_trajectories"],
            "cpu_fp64_replay_trajectories": replay_summary["replay_trajectories_count"],
        },
        "wall_time_and_memory": {
            "stage2_dev_sec": dev_lock["elapsed_sec"],
            "stage1_confirm_sec": s1["elapsed_sec"],
            "stage2_confirm_sec": s2["elapsed_sec"],
            "cpu_fp64_replay_sec": replay_summary["elapsed_sec"],
            "stage4_analysis_sec": round(time.perf_counter() - t0, 3),
            "peak_rss_mb_by_step": {
                "dev_lock": dev_lock["peak_rss_mb"],
                "stage1": s1["peak_rss_mb"],
                "stage2": s2["peak_rss_mb"],
                "stage4": round(rss_mb, 2),
            },
        },
        "cpu_fp64_replay_summary": replay_summary,
        "route_b_budget_estimate": route_b,
    }
    (RESULTS_DIR / "costs.json").write_text(json.dumps(costs_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. 写 summary.json
    summary_out = {
        "spec_version": "Paper 8 v1.3",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "locks": {
            "preregistered_spec_sha256": sha256_file(spec_path),
            "dev_lock_sha256": sha256_file(dev_path),
            "readonly_v1_1_and_v1_2_unchanged": readonly_ok,
        },
        "stage0_regression_and_controls": spec["stage0_tests"],
        "stage1": {
            "primary_estimand": primary_estimand,
            "direct_reuse_checks": s1["direct_reuse_checks"],
            "group_summary": s1_group,
            "secondary_contrasts": s1_contrasts,
            "noise_diagnostic": noise_summary,
            "risk_prediction": risk_summary,
            "hop_stratification_S30": hop_strat,
        },
        "stage2": {
            "primary_contrast_G0p25_minus_G0_1600": g_key,
            "b0_harmonics_by_lambda": s2_b0_harm,
            "group_summary": s2_group,
            "G_by_lambda_1600": s2_G_1600,
            "diff_G_contrasts": s2_diff_G,
            "auxiliary_contrasts": s2_aux,
        },
        "cpu_fp64_replay_summary": replay_summary,
        "route_b_budget_estimate": route_b,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 8. 生成四张高清图表
    fig_paths = make_four_figures(by_chip_all, s1["noise_diagnostic"], risk_rows, harm_all, summary_out)
    print(f"[Figures] Saved 4 figures: {[Path(p).name for p in fig_paths]}")

    # 9. 生成报告 results/GPT_Paper8_v1_3_Report.md
    write_report_md(
        RESULTS_DIR / "GPT_Paper8_v1_3_Report.md",
        spec,
        dev_lock,
        summary_out,
        costs_out,
        replay_summary,
        readonly_ok,
    )
    print(f"[Report] Saved -> {RESULTS_DIR / 'GPT_Paper8_v1_3_Report.md'}")

    # 9.5 生成 README_REPLAY.md（运行说明、依赖版本与相对路径清单）
    env = spec["environment"]
    readme_lines = [
        "# Paper 8 v1.3 可复算材料包说明",
        "",
        "## 环境与依赖版本",
        f"- 硬件：{env['cpu_brand']} ({env['memory_gb']} GB)",
        f"- Python：`{env['python_version']}`",
        f"- NumPy：`{env['numpy_version']}`，SciPy：`{env['scipy_version']}`，MLX：`{env['mlx_version']}` (`MLX_ENABLE_TF32={env['mlx_enable_tf32']}`)，Matplotlib：`{env['matplotlib_version']}`",
        "",
        "## 空目录快速复算验证",
        "```bash",
        "python3 replay_verify.py",
        "```",
        "",
        "## 完整端到端重跑命令（在项目根目录）",
        "```bash",
        *[cmd for cmd in spec["reproduction_commands"]],
        "```",
        "",
        "## 包内相对路径清单",
        "全部文件及 SHA-256 校验值均列于同级 `manifest.sha256` 中（权重矩阵由 `SeedSequence([9132026, ...])` 确定性重建，哈希记录于 `results/observations.csv` 与 `dev_lock.json`）。",
    ]
    (V1_3_ROOT / "README_REPLAY.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    # 10. 生成 manifest.sha256（覆盖全部源码、锁定文件、结果、四图与必要快照）
    manifest_rel_files = [
        "README_REPLAY.md",
        "core_v13.py",
        "spsa_v13.py",
        "step0_preregister_and_tests.py",
        "step1_dev_lock_stage2.py",
        "step2_run_stage1.py",
        "step3_run_stage2.py",
        "step4_replay_analyze_and_package.py",
        "replay_verify.py",
        "preregistered_spec.json",
        "dev_lock.json",
        "results/observations.csv",
        "results/by_run.csv",
        "results/by_chip.csv",
        "results/hops.csv.gz",
        "results/harmonics.csv",
        "results/risk.csv",
        "results/costs.json",
        "results/replay_diff.csv",
        "results/summary.json",
        "results/GPT_Paper8_v1_3_Report.md",
        "results/stage1_preview.json",
        "results/stage2_preview.json",
        "results/figures/fig1_stage1_paired_diffs.png",
        "results/figures/fig2_direct4_vs_8_noise.png",
        "results/figures/fig3_risk_ranking_concentration.png",
        "results/figures/fig4_stage2_symmetry_bias_gain.png",
    ]
    # 亦将必要轻量参数快照纳入 manifest 与压缩包（排除超大原始权重矩阵以保持包体紧凑，权重可由种子 100% 重建，并记录权重哈希）
    for npz_p in sorted(CKPT_DIR.glob("stage*_spsa_*.npz")):
        manifest_rel_files.append(f"checkpoints/{npz_p.name}")

    manifest_lines = []
    for rel in manifest_rel_files:
        p = V1_3_ROOT / rel
        assert p.exists(), f"Missing manifest file: {p}"
        manifest_lines.append(f"{sha256_file(p)}  {rel}")
    manifest_path = V1_3_ROOT / "manifest.sha256"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    print(f"[Manifest] Saved -> {manifest_path} ({len(manifest_lines)} files)")

    # 11. 打包 paper8_v1_3_replay.zip 并解压至临时空目录运行 replay_verify.py 端到端验证！
    zip_path = V1_3_ROOT / "paper8_v1_3_replay.zip"
    zip_entries = manifest_rel_files + ["manifest.sha256"]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in zip_entries:
            zf.write(V1_3_ROOT / rel, arcname=rel)
    zip_mb = zip_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Package] Created -> {zip_path} ({zip_mb:.2f} MB, SHA-256={sha256_file(zip_path)[:16]}...)")

    # 解压至临时空目录验证独立可复算性
    py_exe = str(V1_3_ROOT.parent / ".venv/bin/python")
    with tempfile.TemporaryDirectory(prefix="paper8_v13_verify_") as tmpd:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmpd)
        proc = subprocess.run([py_exe, str(Path(tmpd) / "replay_verify.py")], capture_output=True, text=True)
        print("[Package Empty-Dir Verify stdout]:", proc.stdout.strip())
        if proc.returncode != 0:
            print("[Package Empty-Dir Verify stderr]:", proc.stderr)
            raise RuntimeError("Empty-directory replay_verify.py failed!")

    # 12. 终端打印完整审阅汇总
    print("\n" + "=" * 112)
    print("PAPER 8 v1.3 — 最终确认汇总")
    print("=" * 112)
    print(
        f"[阶段 1 唯一主估计量] 强档 S30 Direct8 ({primary_estimand['mean_a']:.2f}%) − B1_sym2@1600 ({primary_estimand['mean_b']:.2f}%) = "
        f"{primary_estimand['mean_diff_pp']:+.2f} pp (中位 {primary_estimand['median_diff_pp']:+.2f} pp, "
        f"95% CI [{primary_estimand['bootstrap_95ci_mean'][0]:+.2f}, {primary_estimand['bootstrap_95ci_mean'][1]:+.2f}] pp, "
        f"W/T/L={primary_estimand['wins_pos']}/{primary_estimand['ties_zero']}/{primary_estimand['losses_neg']})"
    )
    print(
        f"[阶段 1 噪声敏感性(强档)] σ=1°: D4={noise_summary['strong']['1.0']['D4_mean_pct']:.2f}%, "
        f"D8={noise_summary['strong']['1.0']['D8_mean_pct']:.2f}% (D4-D8={noise_summary['strong']['1.0']['D4_minus_D8']['mean_diff']:+.2f} pp) | "
        f"σ=3°: D4={noise_summary['strong']['3.0']['D4_mean_pct']:.2f}%, "
        f"D8={noise_summary['strong']['3.0']['D8_mean_pct']:.2f}% (D4-D8={noise_summary['strong']['3.0']['D4_minus_D8']['mean_diff']:+.2f} pp)"
    )
    print(
        f"[阶段 1 失败预警(强档)] risk ρ={risk_summary['strong']['rho_risk_spearman']:.4f} vs "
        f"raw_rms ρ={risk_summary['strong']['rho_raw_rms_spearman']:.4f} | "
        f"Δρ={risk_summary['strong']['rho_diff_risk_minus_raw']:+.4f} "
        f"(95% CI [{risk_summary['strong']['rho_diff_bootstrap_95ci'][0]:+.3f}, {risk_summary['strong']['rho_diff_bootstrap_95ci'][1]:+.3f}]) | "
        f"Top-20 捕获: risk={risk_summary['strong']['top20_risk_capture_share']*100:.1f}%, raw={risk_summary['strong']['top20_raw_capture_share']*100:.1f}%"
    )
    print(
        f"[阶段 2 关键机制对比] G_0={s2_G_1600['0.0']['mean_diff']:+.2f} pp, "
        f"G_0.25={s2_G_1600['0.25']['mean_diff']:+.2f} pp, G_1.0={s2_G_1600['1.0']['mean_diff']:+.2f} pp | "
        f"G_0.25 - G_0 = {g_key['mean_diff_pp']:+.2f} pp "
        f"(95% CI [{g_key['bootstrap_95ci_mean'][0]:+.2f}, {g_key['bootstrap_95ci_mean'][1]:+.2f}] pp, "
        f"W/T/L={g_key['wins_pos']}/{g_key['ties_zero']}/{g_key['losses_neg']})"
    )
    print(
        f"[账单与复核] 校准+开发静态轨迹={cal_dev_total:,} (精确匹配 35,083,280) | "
        f"CPU64 重放={replay_summary['total_unique_runs_replayed']} runs "
        f"(direct_clean_all mismatch: st={replay_summary['by_sample_group']['direct_clean_all']['static_pass_mismatch_count']}, "
        f"dyn={replay_summary['by_sample_group']['direct_clean_all']['dyn_pass_mismatch_count']}; "
        f"fixed mismatch: st={replay_summary['by_sample_group']['fixed_sample']['static_pass_mismatch_count']}, "
        f"dyn={replay_summary['by_sample_group']['fixed_sample']['dyn_pass_mismatch_count']}; "
        f"boundary mismatch: st={replay_summary['by_sample_group']['near_15deg_boundary']['static_pass_mismatch_count']}, "
        f"dyn={replay_summary['by_sample_group']['near_15deg_boundary']['dyn_pass_mismatch_count']})"
    )
    print("=" * 112)


if __name__ == "__main__":
    main()
