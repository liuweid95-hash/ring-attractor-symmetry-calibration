"""Paper 8 v1.3 第 0/2 阶段衔接：阶段 2 独立开发集选参并完成第二次锁定（dev_lock.json）。

严格在生成任何阶段 1 或阶段 2 新确认芯片之前完成：
- 5 块强档开发芯片 (stage=2, regime=2, role=1, chip_id=0..4)
- 3 个 λ ∈ {0.0, 0.25, 1.0} × 4 个 SPSA 臂 × 8 个 (a0, c0) 组合，每组合每开发芯片 1 种子跑 200 步
- 在第 50、200 步快照上重新评估无扰动 8 训练角损失，取等权平均并跨 5 芯片取均值最小者
- 并列取更小 a0 再取更小 c0；非有限记无穷；不扩网格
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

from core_v13 import (
    ARM_IDS_DEV,
    BUDGET_STEPS,
    K_TRAIN,
    REGIMES,
    SPSA_PARAM_DIMS,
    STAGE2_DEV_A0_GRID,
    STAGE2_DEV_C0_GRID,
    STAGE2_LAMBDAS,
    STAGE2_N_DEV,
    TRAJ_PER_STEP,
    build_ideal_ring,
    generate_chips_seeded,
    sha256_array,
    sha256_file,
)
from spsa_v13 import (
    eval_unperturbed_train_loss_mlx,
    generate_rademacher_for_runs,
    run_spsa_chunked,
)

V1_3_ROOT = Path(__file__).resolve().parent
CKPT_DIR = V1_3_ROOT / "checkpoints"
S2_SPSA_ARMS = ("B1_sym2", "B1_sym2+bias", "B1", "B1+")


def main() -> None:
    t_start = time.perf_counter()
    spec_path = V1_3_ROOT / "preregistered_spec.json"
    assert spec_path.exists(), "Lock 1 (preregistered_spec.json) must exist before dev_lock!"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    # 校验全部源码未在 Lock 1 后变动
    for fname, expected_h in spec["v1_3_code_sha256"].items():
        actual_h = sha256_file(V1_3_ROOT / fname)
        assert actual_h == expected_h, f"Code hash changed after Lock 1 for {fname}!"

    ring = build_ideal_ring()
    # 仅生成阶段 2 的 5 块强档开发芯片
    W_dev_np, _, dev_hashes = generate_chips_seeded(
        ring["W_q4_np"], stage=2, regime_name="strong", role_name="dev_chips", num_chips=STAGE2_N_DEV
    )

    # 排查与 v1.2 开发/确认芯片重复
    v1_2_spec = json.loads((V1_3_ROOT.parent / "v1_2/preregistered_spec.json").read_text(encoding="utf-8"))
    v1_2_all_hashes = set()
    for split in ("confirm", "dev"):
        for reg in ("moderate", "strong"):
            v1_2_all_hashes.update(v1_2_spec["chip_manifest"][split][reg]["weight_sha256"])
    assert not (set(dev_hashes) & v1_2_all_hashes), "Stage 2 dev chip hash collides with v1.2!"

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CKPT_DIR / "stage2_dev_chips.npz", W_dev_strong=W_dev_np)

    pairs = [(float(a0), float(c0)) for a0 in STAGE2_DEV_A0_GRID for c0 in STAGE2_DEV_C0_GRID]
    G = len(pairs)  # 8
    M_total = G * STAGE2_N_DEV  # 40
    W_tiled = np.tile(W_dev_np, (G, 1, 1))
    a0_vec = np.repeat(np.array([p[0] for p in pairs], dtype=np.float32), STAGE2_N_DEV)
    c0_vec = np.repeat(np.array([p[1] for p in pairs], dtype=np.float32), STAGE2_N_DEV)
    chip_ids_40 = [cid for _ in range(G) for cid in range(STAGE2_N_DEV)]
    reps_40 = [g_idx for g_idx in range(G) for _ in range(STAGE2_N_DEV)]

    reg_id = int(REGIMES["strong"]["id"])
    # 各激活条件共用同臂扰动流：预先按臂生成一份 [200, 40, 2, D]
    rad_by_arm = {
        arm: generate_rademacher_for_runs(
            stage=2,
            regime_id=reg_id,
            arm_id=ARM_IDS_DEV[arm],
            chip_ids=chip_ids_40,
            reps=reps_40,
            dim=SPSA_PARAM_DIMS[arm],
            total_steps=200,
        )
        for arm in S2_SPSA_ARMS
    }

    selected: Dict[str, Dict[str, dict]] = {}
    full_grid_log: Dict[str, Dict[str, List[dict]]] = {}
    train_traj = 0
    reeval_traj = 0

    for lam in STAGE2_LAMBDAS:
        lam_key = str(lam)
        selected[lam_key] = {}
        full_grid_log[lam_key] = {}
        print(f"\n=== [v1.3 Stage 2 Dev Lock] lambda = {lam} (M_dev={STAGE2_N_DEV}, 8 grid pts) ===")
        for arm in S2_SPSA_ARMS:
            t0 = time.perf_counter()
            snaps, diags = run_spsa_chunked(
                W_tiled,
                arm,
                ring,
                a0=a0_vec,
                c0=c0_vec,
                rademacher_all=rad_by_arm[arm],
                lam=lam,
                total_steps=200,
                snapshot_steps=BUDGET_STEPS,
                batch_size=40,
            )
            train_traj += M_total * 200 * TRAJ_PER_STEP

            loss_50 = eval_unperturbed_train_loss_mlx(W_tiled, arm, snaps[50], ring, lam=lam, batch_size=40)
            loss_200 = eval_unperturbed_train_loss_mlx(W_tiled, arm, snaps[200], ring, lam=lam, batch_size=40)
            reeval_traj += M_total * 2 * K_TRAIN

            loss_50_mat = loss_50.reshape(G, STAGE2_N_DEV)
            loss_200_mat = loss_200.reshape(G, STAGE2_N_DEV)
            nf_200_mat = diags[200]["nonfinite_events"].reshape(G, STAGE2_N_DEV)
            clip_200_mat = diags[200]["clip_steps"].reshape(G, STAGE2_N_DEV)
            raw_200_mat = diags[200]["max_raw_step"].reshape(G, STAGE2_N_DEV)

            grid_rows = []
            for g_idx, (a0_v, c0_v) in enumerate(pairs):
                l50 = loss_50_mat[g_idx]
                l200 = loss_200_mat[g_idx]
                n_bad = int(np.sum(nf_200_mat[g_idx])) + int(np.sum(~np.isfinite(l50))) + int(np.sum(~np.isfinite(l200)))
                if n_bad > 0:
                    score = float("inf")
                    m50 = float("inf")
                    m200 = float("inf")
                else:
                    eq_avg = 0.5 * (l50 + l200)
                    score = float(np.mean(eq_avg))
                    m50 = float(np.mean(l50))
                    m200 = float(np.mean(l200))
                grid_rows.append(
                    {
                        "grid_idx": g_idx,
                        "a0": a0_v,
                        "c0": c0_v,
                        "score_eq_avg_50_200": score,
                        "mean_loss_50": m50,
                        "mean_loss_200": m200,
                        "max_raw_step": float(np.max(raw_200_mat[g_idx])),
                        "clip_steps_total": int(np.sum(clip_200_mat[g_idx])),
                        "nonfinite_events": n_bad,
                    }
                )

            # 严格选参：score 最小；并列取更小 a0，再取更小 c0；若全无穷则记失败，不扩网格
            sorted_rows = sorted(
                grid_rows,
                key=lambda r: (
                    float("inf") if not np.isfinite(r["score_eq_avg_50_200"]) else r["score_eq_avg_50_200"],
                    r["a0"],
                    r["c0"],
                ),
            )
            best = sorted_rows[0]
            all_invalid = not np.isfinite(best["score_eq_avg_50_200"])
            dt_s = time.perf_counter() - t0

            selected[lam_key][arm] = {
                "a0": best["a0"],
                "c0": best["c0"],
                "all_candidates_invalid": all_invalid,
                "score_eq_avg_50_200": None if all_invalid else best["score_eq_avg_50_200"],
                "mean_loss_50": None if all_invalid else best["mean_loss_50"],
                "mean_loss_200": None if all_invalid else best["mean_loss_200"],
                "max_raw_step": best["max_raw_step"],
                "clip_steps_total": best["clip_steps_total"],
                "nonfinite_events": best["nonfinite_events"],
                "elapsed_sec": round(dt_s, 3),
            }
            full_grid_log[lam_key][arm] = [
                {
                    **r,
                    "score_eq_avg_50_200": None if not np.isfinite(r["score_eq_avg_50_200"]) else r["score_eq_avg_50_200"],
                    "mean_loss_50": None if not np.isfinite(r["mean_loss_50"]) else r["mean_loss_50"],
                    "mean_loss_200": None if not np.isfinite(r["mean_loss_200"]) else r["mean_loss_200"],
                }
                for r in grid_rows
            ]
            print(
                f"  [{arm:<13}] ({dt_s:4.1f}s) best a0={best['a0']:<4} c0={best['c0']:<5} | "
                f"eq_avg={best['score_eq_avg_50_200']:.5f} (L50={best['mean_loss_50']:.5f}, L200={best['mean_loss_200']:.5f}), "
                f"max_raw={best['max_raw_step']:.3f}, clips={best['clip_steps_total']}, invalid={all_invalid}"
            )

    assert train_traj == 3072000, f"Expected 3,072,000 dev train traj, got {train_traj}"
    assert reeval_traj == 7680, f"Expected 7,680 dev reeval traj, got {reeval_traj}"

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    payload = {
        "spec_version": "Paper 8 v1.3",
        "lock_stage": "Lock 2 (Stage 2 dev hyperparams locked before any confirm chips)",
        "locked_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "preregistered_spec_sha256": sha256_file(spec_path),
        "v1_3_code_sha256": {fname: sha256_file(V1_3_ROOT / fname) for fname in spec["v1_3_code_sha256"]},
        "dev_chips": {
            "stage": 2,
            "regime": "strong",
            "n_chips": STAGE2_N_DEV,
            "weight_sha256": dev_hashes,
            "array_sha256": sha256_array(W_dev_np),
        },
        "trajectories": {
            "stage2_dev_spsa_train": train_traj,
            "stage2_dev_snap_reeval": reeval_traj,
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
        "peak_rss_mb": round(rss_mb, 2),
        "selected": selected,
        "full_grid": full_grid_log,
    }
    out_path = V1_3_ROOT / "dev_lock.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[v1.3 Step 1] LOCK 2 COMPLETE -> {out_path} (SHA-256 = {sha256_file(out_path)})")
    print(f"  Dev train={train_traj:,}, reeval={reeval_traj:,}, elapsed={payload['elapsed_sec']}s, RSS={payload['peak_rss_mb']}MB")


if __name__ == "__main__":
    main()
