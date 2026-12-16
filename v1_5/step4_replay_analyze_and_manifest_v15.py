#!/usr/bin/env python3
"""Step 4 (Paper 8 v1.5): Independent CPU float64 Replay Audit, Master Summary,
Historical Read-Only Verification, and SHA-256 Manifest Generation.

Outputs:
  - v1_5/results/replay_diff.csv
  - v1_5/results/summary_v15.json
  - v1_5/manifest.sha256
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from core_v15 import (
    PROJECT_ROOT,
    V15_ROOT,
    build_ideal_ring,
    cpu_fp64_eval_single_chip,
    load_frozen_s30,
)

RES_DIR = V15_ROOT / "results"
CKPT_DIR = V15_ROOT / "checkpoints"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cpu_fp64_replay() -> Dict[str, object]:
    s30 = load_frozen_s30()
    ring_cache: Dict[int, Dict[str, object]] = {}
    rows: List[Dict[str, object]] = []

    for npz_name in ("m1_replay_samples.npz", "m2_replay_samples.npz"):
        npz_path = CKPT_DIR / npz_name
        if not npz_path.exists():
            raise FileNotFoundError(f"Missing replay checkpoint: {npz_path}")
        data = np.load(npz_path, allow_pickle=False)
        meta_list = json.loads(str(data["meta"]))
        for idx, meta in enumerate(meta_list):
            N_val = int(meta["N"])
            if N_val not in ring_cache:
                ring_cache[N_val] = build_ideal_ring(N_val, w_bits=4)
            ring = ring_cache[N_val]
            W = data[f"W_{idx}"].astype(np.float64)
            P = data[f"P_{idx}"].astype(np.float64)
            arm = str(meta["arm"])
            ev_cpu = cpu_fp64_eval_single_chip(W, arm, P, s30, ring)
            drift_diff = abs(ev_cpu["static_max_drift_deg"] - float(meta["mlx_st_drift"]))
            st_flip = int(ev_cpu["static_pass"] != bool(meta["mlx_st_pass"]))
            s30_diff = abs(ev_cpu["s30_seq_pass_pct"] - float(meta["mlx_s30_pct"]))
            dyn_flip = int(s30_diff > 1e-6)
            rows.append({
                "source_ckpt": npz_name,
                "tag": meta["tag"],
                "N": N_val,
                "arm": arm,
                "mlx_static_pass": int(bool(meta["mlx_st_pass"])),
                "cpu_static_pass": int(ev_cpu["static_pass"]),
                "static_flip": st_flip,
                "mlx_static_max_drift_deg": f"{float(meta['mlx_st_drift']):.8f}",
                "cpu_static_max_drift_deg": f"{ev_cpu['static_max_drift_deg']:.8f}",
                "abs_drift_diff_deg": f"{drift_diff:.3e}",
                "mlx_s30_pct": f"{float(meta['mlx_s30_pct']):.6f}",
                "cpu_s30_pct": f"{ev_cpu['s30_seq_pass_pct']:.6f}",
                "abs_s30_diff_pp": f"{s30_diff:.3e}",
                "dyn_flip": dyn_flip,
            })

    csv_path = RES_DIR / "replay_diff.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    max_drift_diff = max(float(r["abs_drift_diff_deg"]) for r in rows)
    max_s30_diff = max(float(r["abs_s30_diff_pp"]) for r in rows)
    total_st_flips = sum(int(r["static_flip"]) for r in rows)
    total_dyn_flips = sum(int(r["dyn_flip"]) for r in rows)
    assert total_st_flips == 0, f"Static flips detected in replay: {total_st_flips}"
    assert total_dyn_flips == 0, f"Dynamic S30 flips detected in replay: {total_dyn_flips}"
    assert max_drift_diff < 1e-3, f"Max drift diff too large: {max_drift_diff}"
    return {
        "n_replayed": len(rows),
        "static_flips": total_st_flips,
        "dyn_flips": total_dyn_flips,
        "max_abs_drift_diff_deg": max_drift_diff,
        "max_abs_s30_diff_pp": max_s30_diff,
        "csv_path": str(csv_path.relative_to(PROJECT_ROOT)),
    }


def compute_v13_stage2_chip_mean_harmonics() -> Dict[str, Dict[str, Dict[str, float]]]:
    """Read-only aggregation of v1.3 Stage 2 harmonics strictly at chip-mean level (m9)."""
    p = PROJECT_ROOT / "v1_3" / "results" / "harmonics.csv"
    rows = list(csv.DictReader(p.open("r", encoding="utf-8")))
    by_key = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["stage"] == "2":
            key = (f"{float(r['lam']):.2f}", f"{r['arm']}@{r['budget']}")
            by_key[key][r["chip_id"]].append((
                float(r["A1_deg"]),
                float(r["A2_deg"]),
                float(r["A3_deg"]),
                float(r["A4_deg"]),
                float(r["off_plane_rms_ratio"]),
            ))
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for (lam_s, arm_b), chips in sorted(by_key.items()):
        out.setdefault(lam_s, {})
        c_a1 = [float(np.mean([x[0] for x in vs])) for vs in chips.values()]
        c_a2 = [float(np.mean([x[1] for x in vs])) for vs in chips.values()]
        c_a3 = [float(np.mean([x[2] for x in vs])) for vs in chips.values()]
        c_a4 = [float(np.mean([x[3] for x in vs])) for vs in chips.values()]
        c_op = [float(np.mean([x[4] for x in vs])) for vs in chips.values()]
        r_a1 = [x[0] for vs in chips.values() for x in vs]
        r_a2 = [x[1] for vs in chips.values() for x in vs]
        out[lam_s][arm_b] = {
            "n_chips": len(chips),
            "chip_mean_med_A1_deg": float(np.median(c_a1)),
            "chip_mean_med_A2_deg": float(np.median(c_a2)),
            "chip_mean_med_A3_deg": float(np.median(c_a3)),
            "chip_mean_med_A4_deg": float(np.median(c_a4)),
            "chip_mean_med_off_plane": float(np.median(c_op)),
            "run_level_med_A1_deg": float(np.median(r_a1)),
            "run_level_med_A2_deg": float(np.median(r_a2)),
        }
    return out


def verify_historical_readonly(spec: Dict[str, object]) -> Dict[str, bool]:
    key_to_rel = {
        "v1_4_manifest_sha256": "v1_4/manifest.sha256",
        "v1_3_manifest_sha256": "v1_3/manifest.sha256",
        "manuscript_v1_tex": "manuscript/main.tex",
        "manuscript_v2_tex": "manuscript_v2/main_v2.tex",
        "manuscript_v2_1_tex": "manuscript_v2_1/main_v2_1.tex",
        "manuscript_v2_1_ledger": "manuscript_v2_1/claim_evidence_ledger_v2_1.json",
    }
    checks = {}
    anchors = spec["readonly_prior_anchors"]
    for key, expected in anchors.items():
        rel = key_to_rel[key]
        p = PROJECT_ROOT / rel
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"Historical read-only file modified! {rel}: {actual} != {expected}")
        checks[rel] = True
    return checks


def write_manifest() -> str:
    tracked = sorted([
        V15_ROOT / "core_v15.py",
        V15_ROOT / "step0_preregister_and_tests_v15.py",
        V15_ROOT / "step1_run_m1_interface.py",
        V15_ROOT / "step2_run_m2_reversal.py",
        V15_ROOT / "step3_run_m4_m5_h3_m12.py",
        V15_ROOT / "step4_replay_analyze_and_manifest_v15.py",
        V15_ROOT / "preregistered_spec.json",
        RES_DIR / "m1_same_interface.json",
        RES_DIR / "m2_reversal_fine_grid.json",
        RES_DIR / "m3_m4_m5_h3_m12.json",
        RES_DIR / "replay_diff.csv",
        RES_DIR / "summary_v15.json",
    ])
    lines = []
    for p in tracked:
        if not p.exists():
            raise FileNotFoundError(f"Cannot hash missing v1.5 file: {p}")
        rel = p.relative_to(V15_ROOT)
        lines.append(f"{sha256_file(p)}  {rel}")
    manifest_path = V15_ROOT / "manifest.sha256"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha256_file(manifest_path)


def main() -> None:
    spec = json.loads((V15_ROOT / "preregistered_spec.json").read_text(encoding="utf-8"))
    hist_ok = verify_historical_readonly(spec)
    print(f"[PASS] All {len(hist_ok)} historical read-only archives unchanged.")

    replay = run_cpu_fp64_replay()
    print(
        f"[PASS] CPU float64 replay: n={replay['n_replayed']}, "
        f"static_flips={replay['static_flips']}, dyn_flips={replay['dyn_flips']}, "
        f"max_drift_diff={replay['max_abs_drift_diff_deg']:.3e} deg"
    )

    m1 = json.loads((RES_DIR / "m1_same_interface.json").read_text(encoding="utf-8"))
    m2 = json.loads((RES_DIR / "m2_reversal_fine_grid.json").read_text(encoding="utf-8"))
    m345 = json.loads((RES_DIR / "m3_m4_m5_h3_m12.json").read_text(encoding="utf-8"))
    harm_chip_mean = compute_v13_stage2_chip_mean_harmonics()

    summary = {
        "protocol_version": spec["spec_version"],
        "preregistered_spec_sha256": sha256_file(V15_ROOT / "preregistered_spec.json"),
        "historical_readonly_verified": hist_ok,
        "cpu_fp64_replay": replay,
        "m1_highlights": {
            "part_a_arms": m1["part_a_v13_strong_n100"]["arms"],
            "part_a_paired_diffs": m1["part_a_v13_strong_n100"]["paired_diffs"],
            "part_b_bulk_tracks": m1["part_b_v14_tracks_n30"],
        },
        "m2_highlights": {
            "g_star": m2["g_star"],
            "prediction_verdict": m2["prediction_verdict"],
        },
        "m3_m4_m5_h3_m12_highlights": {
            "M3b_error_bound_slopes": {
                "Direct8": m345["M3b_m5_error_bound"]["loglog_slope_d8_param_err"],
                "Direct8_iter2": m345["M3b_m5_error_bound"]["loglog_slope_it2_param_err"],
                "A1_odd_breaking": m345["M3b_m5_error_bound"]["A1_odd_breaking_scaling_v13_S2_n50"],
            },
            "M4a_8bit_readout": m345["M4a_8bit_readout"],
            "M4b_dynamical_noise": m345["M4b_dynamical_noise"],
            "M4c_spatial_corr": m345["M4c_spatial_corr"],
            "M4d_6bit_bypass": m345["M4d_6bit_bypass"],
            "M5_scaling_fits": m345["M5_finite_N"]["scaling_fits"],
            "H3_BrainScaleS2_N128": m345["H3_BrainScaleS2_N128"],
            "m12_B2_N1000_diagnosis": m345["m12_B2_N1000_diagnosis"],
            "Q5_pulse_width_25": m345["Q5_pulse_width_25"],
        },
        "m9_v13_stage2_chip_mean_harmonics": harm_chip_mean,
    }
    (RES_DIR / "summary_v15.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    m_hash = write_manifest()
    print(f"[PASS] Wrote v1_5/results/summary_v15.json and v1_5/manifest.sha256 (sha256={m_hash[:16]}...)")


if __name__ == "__main__":
    main()
