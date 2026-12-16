"""Paper 8 v1.3 第 2 阶段：50 块全新强档芯片 × 3 个对称破缺强度 λ ∈ {0, 0.25, 1}
（φ_λ(x) = tanh(x) + λ|tanh(x)|）配对实验，使用 dev_lock.json 锁定超参。

共用同一批 50 块芯片与同臂 SPSA 扰动流，测试 7 臂：
B0, Direct8, Direct8+bias, B1_sym2, B1_sym2+bias, B1, B1+。
支持按 (λ, arm) 检查点断点续跑。
"""

from __future__ import annotations

import datetime
import gzip
import json
import os
import resource
import time
from pathlib import Path
from typing import Dict, List

os.environ["MLX_ENABLE_TF32"] = "0"

import numpy as np

from core_v13 import (
    ARM_IDS_CONFIRM,
    BUDGET_STEPS,
    REGIMES,
    SPSA_PARAM_DIMS,
    STAGE2_LAMBDAS,
    STAGE2_N_CONFIRM,
    STAGE2_N_REPS,
    TRAJ_PER_STEP,
    TRAIN_ANGLES_DEG,
    build_ideal_ring,
    direct_from_z_safe,
    generate_chips_seeded,
    run_hold_cd_mlx,
    sha256_array,
    unpack_spsa_theta_to_Cd_np,
)
from spsa_v13 import generate_rademacher_for_runs, run_spsa_chunked
from step2_run_stage1 import _evaluate_and_collect_arm, verify_double_lock

V1_3_ROOT = Path(__file__).resolve().parent
V1_2_ROOT = V1_3_ROOT.parent / "v1_2"
CKPT_DIR = V1_3_ROOT / "checkpoints"
RESULTS_DIR = V1_3_ROOT / "results"
S2_SPSA_ARMS = ("B1_sym2", "B1_sym2+bias", "B1", "B1+")


def main() -> None:
    t_stage_start = time.perf_counter()
    spec, dev = verify_double_lock()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ring = build_ideal_ring()
    s30_seq = np.array(spec["sequences"]["S30_deg"], dtype=np.float64)
    v1_2_spec = json.loads((V1_2_ROOT / "preregistered_spec.json").read_text(encoding="utf-8"))
    old30_seq = np.array(v1_2_spec["dynamic_sequences"]["new30_deg"], dtype=np.float64)

    # 汇总已有芯片哈希排查重复
    used_hashes = set(dev["dev_chips"]["weight_sha256"])
    for split in ("confirm", "dev"):
        for reg in ("moderate", "strong"):
            used_hashes.update(v1_2_spec["chip_manifest"][split][reg]["weight_sha256"])
    s1_bundle_path = CKPT_DIR / "stage1_bundle.json"
    if s1_bundle_path.exists():
        s1_meta = json.loads(s1_bundle_path.read_text(encoding="utf-8"))
        for reg in ("moderate", "strong"):
            used_hashes.update(s1_meta["chip_manifest"][reg]["weight_sha256"])

    # 生成 50 块全新强档确认芯片（跨 3 个 λ 共用）
    W_np, _, w_hashes = generate_chips_seeded(
        ring["W_q4_np"], stage=2, regime_name="strong", role_name="confirm_chips", num_chips=STAGE2_N_CONFIRM
    )
    assert not (set(w_hashes) & used_hashes), "Stage 2 confirm chip hash collision detected!"
    chip_manifest = {
        "regime": "strong",
        "n_chips": STAGE2_N_CONFIRM,
        "array_sha256": sha256_array(W_np),
        "weight_sha256": w_hashes,
    }

    reg_id = int(REGIMES["strong"]["id"])
    chip_ids_50 = list(range(STAGE2_N_CONFIRM))
    reps_zero_50 = [0] * STAGE2_N_CONFIRM
    C_zero = np.zeros((STAGE2_N_CONFIRM, 2, 2), dtype=np.float32)
    d_zero = np.zeros((STAGE2_N_CONFIRM, 2), dtype=np.float32)

    W_250 = np.tile(W_np, (STAGE2_N_REPS, 1, 1))
    chip_ids_250 = [cid for _ in range(STAGE2_N_REPS) for cid in range(STAGE2_N_CONFIRM)]
    reps_250 = [rep for rep in range(STAGE2_N_REPS) for _ in range(STAGE2_N_CONFIRM)]

    # 关键配对设计：3 个 λ 共用同一份同臂 SPSA 扰动流
    rad_by_arm = {
        arm: generate_rademacher_for_runs(
            stage=2,
            regime_id=reg_id,
            arm_id=ARM_IDS_CONFIRM[arm],
            chip_ids=chip_ids_250,
            reps=reps_250,
            dim=SPSA_PARAM_DIMS[arm],
            total_steps=200,
        )
        for arm in S2_SPSA_ARMS
    }

    obs_rows: List[dict] = []
    run_rows_all: List[dict] = []
    harm_rows_all: List[dict] = []
    ckpt_arrays: Dict[str, np.ndarray] = {"W_hw_stage2_strong": W_np}

    costs = {
        "direct_shared_obs_trajectories": 0,
        "spsa_train_trajectories": 0,
        "static_eval_trajectories": 0,
        "dyn_eval_sequences": 0,
        "harmonic64_trajectories": 0,
    }

    hops_path = CKPT_DIR / "stage2_hops.csv.gz"
    hops_header = "stage,regime,lam,chip_id,arm,budget,rep,seq_set,start_deg,seq_id,hop,cmd_deg,target_deg,meas_deg,signed_err_deg,abs_err_deg,r_ratio,pass,flag\n"

    with gzip.open(hops_path, "wt", encoding="utf-8", compresslevel=5) as gz_hops:
        gz_hops.write(hops_header)

        for lam in STAGE2_LAMBDAS:
            lam_key = str(lam)
            lam_tag = lam_key.replace(".", "p")
            print(f"\n================ [Stage 2: STRONG, lambda = {lam} (M={STAGE2_N_CONFIRM})] ================")

            # 1. B0
            rr_b0, hr_b0, ec_b0 = _evaluate_and_collect_arm(
                stage=2, regime="strong", lam=lam, arm="B0", budget=0,
                W_runs=W_np, C_runs=C_zero, d_runs=d_zero,
                chip_ids=chip_ids_50, reps=reps_zero_50, ring=ring,
                s30_seq=s30_seq, old30_seq=old30_seq, gz_hops=gz_hops,
            )
            run_rows_all.extend(rr_b0)
            harm_rows_all.extend(hr_b0)
            costs["static_eval_trajectories"] += ec_b0["static_eval_trajs"]
            costs["dyn_eval_sequences"] += ec_b0["dyn_eval_seq_runs"]
            costs["harmonic64_trajectories"] += ec_b0["harmonic64_trajs"]
            a1_b0 = float(np.nanmedian([h["A1_deg"] for h in hr_b0]))
            a2_b0 = float(np.nanmedian([h["A2_deg"] for h in hr_b0]))
            print(
                f"  [B0           ] static={np.mean([r['static_pass'] for r in rr_b0])*100:5.1f}%, "
                f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr_b0])*100:5.2f}%, "
                f"A1={a1_b0:.2f}°, A2={a2_b0:.2f}°"
            )

            # 2. Direct8 与 Direct8+bias（共享同一份 8 角静态观测，共 50*8=400 条/λ）
            z_obs8, _ = run_hold_cd_mlx(W_np, C_zero, d_zero, TRAIN_ANGLES_DEG, ring, lam=lam, batch_size=50)
            costs["direct_shared_obs_trajectories"] += STAGE2_N_CONFIRM * 8

            C_d8 = np.zeros((STAGE2_N_CONFIRM, 2, 2), dtype=np.float32)
            d_d8b = np.zeros((STAGE2_N_CONFIRM, 2), dtype=np.float32)
            d8_fail = np.zeros(STAGE2_N_CONFIRM, dtype=bool)
            for cid in range(STAGE2_N_CONFIRM):
                res_nb = direct_from_z_safe(z_obs8[cid], K=8, bias=False)
                res_wb = direct_from_z_safe(z_obs8[cid], K=8, bias=True)
                d8_fail[cid] = bool(res_wb["cal_failed"])
                C_d8[cid] = res_wb["C"].astype(np.float32)
                d_d8b[cid] = res_wb["d"].astype(np.float32)
                obs_rows.append(
                    {
                        "stage": 2,
                        "regime": "strong",
                        "lam": lam,
                        "chip_id": cid,
                        "weight_sha256": w_hashes[cid],
                        "direct4_cal_failed": False,
                        "direct8_cal_failed": bool(res_wb["cal_failed"]),
                        "D8_deg_json": json.dumps([round(float(np.rad2deg(x)), 6) if np.isfinite(x) else None for x in res_wb["D_rad"]]),
                        "r8_ratio_json": json.dumps([round(float(x / ring["r_star"]), 6) for x in res_wb["r_obs"]]),
                        "D4_p": float("nan"),
                        "D4_q": float("nan"),
                        "D8_p": float(res_wb["C"][0, 0]),
                        "D8_q": float(res_wb["C"][0, 1]),
                        "D8_d1": float(res_wb["d"][0]),
                        "D8_d2": float(res_wb["d"][1]),
                        "risk_rms_deg": float(np.rad2deg(res_nb["risk_rad"])) if np.isfinite(res_nb["risk_rad"]) else float("nan"),
                        "raw_rms_deg": float(np.rad2deg(res_nb["raw_rms_rad"])) if np.isfinite(res_nb["raw_rms_rad"]) else float("nan"),
                        "max_abs_C_diff_D4_vs_D4reuse": float("nan"),
                        "max_abs_C_diff_D4_vs_D8": float("nan"),
                    }
                )

            ckpt_arrays[f"C_Direct8_lam{lam_tag}"] = C_d8
            ckpt_arrays[f"d_Direct8bias_lam{lam_tag}"] = d_d8b
            ckpt_arrays[f"z_obs8_lam{lam_tag}"] = z_obs8

            for arm_name, d_mat in (("Direct8", d_zero), ("Direct8+bias", d_d8b)):
                rr_d, hr_d, ec_d = _evaluate_and_collect_arm(
                    stage=2, regime="strong", lam=lam, arm=arm_name, budget=8,
                    W_runs=W_np, C_runs=C_d8, d_runs=d_mat,
                    chip_ids=chip_ids_50, reps=reps_zero_50, ring=ring,
                    s30_seq=s30_seq, old30_seq=old30_seq, gz_hops=gz_hops,
                    cal_failed_mask=d8_fail,
                )
                run_rows_all.extend(rr_d)
                harm_rows_all.extend(hr_d)
                costs["static_eval_trajectories"] += ec_d["static_eval_trajs"]
                costs["dyn_eval_sequences"] += ec_d["dyn_eval_seq_runs"]
                costs["harmonic64_trajectories"] += ec_d["harmonic64_trajs"]
                print(
                    f"  [{arm_name:<13}] static={np.mean([r['static_pass'] for r in rr_d])*100:5.1f}%, "
                    f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr_d])*100:5.2f}%, "
                    f"A1={np.nanmedian([h['A1_deg'] for h in hr_d]):.2f}°, A2={np.nanmedian([h['A2_deg'] for h in hr_d]):.2f}°"
                )

            # 3. 4 个 SPSA 臂（使用 dev_lock.json 中锁定的 (a0, c0)）
            for arm in S2_SPSA_ARMS:
                hp = dev["selected"][lam_key][arm]
                assert not hp["all_candidates_invalid"], f"Dev lock invalid for lam={lam}, arm={arm}"
                a0, c0 = float(hp["a0"]), float(hp["c0"])
                arm_ckpt = CKPT_DIR / f"stage2_spsa_lam{lam_tag}_{arm}.npz"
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
                    print(f"  [{arm:<13}] Resumed from checkpoint {arm_ckpt.name}")
                else:
                    t_tr0 = time.perf_counter()
                    snaps, diags = run_spsa_chunked(
                        W_250, arm, ring, a0=a0, c0=c0, rademacher_all=rad_by_arm[arm],
                        lam=lam, total_steps=200, snapshot_steps=BUDGET_STEPS, batch_size=250,
                    )
                    train_sec = time.perf_counter() - t_tr0
                    np.savez_compressed(
                        arm_ckpt,
                        theta_50=snaps[50],
                        theta_200=snaps[200],
                        train_sec=np.array([train_sec], dtype=np.float64),
                        **{f"{k}_{st}": diags[st][k] for st in BUDGET_STEPS for k in diags[st]},
                    )

                costs["spsa_train_trajectories"] += STAGE2_N_CONFIRM * STAGE2_N_REPS * 200 * TRAJ_PER_STEP
                for step_num in BUDGET_STEPS:
                    b_traj = step_num * TRAJ_PER_STEP
                    C_s, d_s = unpack_spsa_theta_to_Cd_np(arm, snaps[step_num])
                    rr_s, hr_s, ec_s = _evaluate_and_collect_arm(
                        stage=2, regime="strong", lam=lam, arm=arm, budget=b_traj,
                        W_runs=W_250, C_runs=C_s, d_runs=d_s,
                        chip_ids=chip_ids_250, reps=reps_250, ring=ring,
                        s30_seq=s30_seq, old30_seq=old30_seq, gz_hops=gz_hops,
                        spsa_diag=diags[step_num],
                    )
                    run_rows_all.extend(rr_s)
                    harm_rows_all.extend(hr_s)
                    costs["static_eval_trajectories"] += ec_s["static_eval_trajs"]
                    costs["dyn_eval_sequences"] += ec_s["dyn_eval_seq_runs"]
                    costs["harmonic64_trajectories"] += ec_s["harmonic64_trajs"]
                    print(
                        f"  [{arm:<13} @{b_traj}] (train {train_sec:4.1f}s, a0={a0}, c0={c0}) "
                        f"static={np.mean([r['static_pass'] for r in rr_s])*100:5.1f}%, "
                        f"S30={np.mean([r['S30_seq_pass_rate'] for r in rr_s])*100:5.2f}%, "
                        f"A1={np.nanmedian([h['A1_deg'] for h in hr_s]):.2f}°, "
                        f"clips={int(np.sum(diags[step_num]['clip_steps']))}"
                    )

    # 校验阶段 2 轨迹预算精确匹配文档
    assert costs["spsa_train_trajectories"] == 19200000
    assert costs["direct_shared_obs_trajectories"] == 1200

    np.savez_compressed(CKPT_DIR / "stage2_chips_and_direct.npz", **ckpt_arrays)
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    s2_out = {
        "completed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_stage_start, 3),
        "peak_rss_mb": round(rss_mb, 2),
        "chip_manifest": chip_manifest,
        "costs": costs,
        "observations": obs_rows,
        "by_run": run_rows_all,
        "harmonics": harm_rows_all,
    }
    (CKPT_DIR / "stage2_bundle.json").write_text(json.dumps(s2_out, ensure_ascii=False), encoding="utf-8")

    # 保存独立的阶段 2 可审阅摘要表
    s2_preview = {
        "completed_at_utc": s2_out["completed_at_utc"],
        "elapsed_sec": s2_out["elapsed_sec"],
        "peak_rss_mb": s2_out["peak_rss_mb"],
        "costs": costs,
        "summary_by_lambda_arm_budget": {},
    }
    for lam in STAGE2_LAMBDAS:
        lk = str(lam)
        s2_preview["summary_by_lambda_arm_budget"][lk] = {}
        for arm, bud in (
            ("B0", 0), ("Direct8", 8), ("Direct8+bias", 8),
            ("B1_sym2", 1600), ("B1_sym2", 6400),
            ("B1_sym2+bias", 1600), ("B1_sym2+bias", 6400),
            ("B1", 1600), ("B1", 6400),
            ("B1+", 1600), ("B1+", 6400),
        ):
            sub = [r for r in run_rows_all if r["lam"] == lam and r["arm"] == arm and r["budget"] == bud]
            hsub = [h for h in harm_rows_all if h["lam"] == lam and h["arm"] == arm and h["budget"] == bud]
            s2_preview["summary_by_lambda_arm_budget"][lk][f"{arm}@{bud}"] = {
                "n_runs": len(sub),
                "static_pass_rate": float(np.mean([r["static_pass"] for r in sub])),
                "S30_seq_pass_rate_mean": float(np.mean([r["S30_seq_pass_rate"] for r in sub])),
                "A1_median_deg": float(np.nanmedian([h["A1_deg"] for h in hsub])),
                "A2_median_deg": float(np.nanmedian([h["A2_deg"] for h in hsub])),
            }
    (RESULTS_DIR / "stage2_preview.json").write_text(
        json.dumps(s2_preview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n[v1.3 Stage 2] COMPLETE in {s2_out['elapsed_sec']}s (RSS={rss_mb:.1f}MB). Saved stage2_bundle.json & stage2_preview.json.")


if __name__ == "__main__":
    main()
