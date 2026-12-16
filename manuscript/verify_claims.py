#!/usr/bin/env python3
"""Automated claim, table, math, bibliography, guardrail, and archive auditor.

Runs cleanly on any standard CPU Python environment (no MLX required) directly
from the public repository root or manuscript/ directory.

Outputs:
  - manuscript/claim_evidence_ledger.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

MS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MS_DIR.parent
TEX_PATH = MS_DIR / "main.tex"
BIB_PATH = MS_DIR / "references.bib"
LEDGER_PATH = MS_DIR / "claim_evidence_ledger.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Auditor:
    def __init__(self) -> None:
        self.checks: List[Dict[str, Any]] = []
        self.omitted_large_artifacts: List[str] = []

    def check(self, check_id: str, category: str, passed: bool, expected: Any, observed: Any, source: str) -> None:
        self.checks.append({
            "id": check_id,
            "category": category,
            "passed": bool(passed),
            "expected": expected,
            "observed": observed,
            "source": source,
        })
        if not passed:
            print(f"[FAIL] {check_id} ({category}): expected={expected}, observed={observed} [{source}]")

    def approx(self, check_id: str, category: str, expected: float, observed: float, tol: float, source: str) -> None:
        ok = abs(float(expected) - float(observed)) <= tol
        self.check(check_id, category, ok, round(float(expected), 6), round(float(observed), 6), source)


def parse_tagged_rows(tex: str) -> Dict[str, List[str]]:
    rows: Dict[str, List[str]] = {}
    lines = tex.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"\s*%\s*ROW:\s*(\S+)\s*$", line)
        if m and i + 1 < len(lines):
            row_id = m.group(1)
            raw = lines[i + 1].strip()
            raw = re.sub(r"\\\\.*$", "", raw).strip()
            rows[row_id] = [c.strip() for c in raw.split("&")]
    return rows


def extract_floats(s: str) -> List[float]:
    clean = s.replace("\\pp", "").replace("\\%", "").replace("^\\circ", "").replace("$", "").replace("{,}", "")
    clean = clean.replace("\\times 10^{-", "e-").replace("\\times 10^{", "e")
    clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", clean)
    clean = clean.replace("{", "").replace("}", "")
    return [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", clean)]


def count_prose_words(s: str) -> int:
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r" \1 ", s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = re.sub(r"[\$\{\}\(\)\[\]~]", " ", s)
    return len([w for w in s.split() if re.search(r"[A-Za-z0-9]", w)])


def verify_manifest_file(aud: Auditor, manifest_path: Path, base_dir: Path, prefix: str, strict_all: bool = False) -> int:
    count = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        expected_hash = parts[0]
        rel = parts[-1].lstrip("*")
        target = base_dir / rel
        if not target.exists():
            if strict_all:
                aud.check(f"{prefix}_{rel}", "archive_sha256", False, expected_hash[:16], "MISSING", str(manifest_path.relative_to(PROJECT_ROOT)))
            else:
                aud.omitted_large_artifacts.append(f"{base_dir.name}/{rel}")
            continue
        actual_hash = sha256_file(target)
        aud.check(f"{prefix}_{rel}", "archive_sha256", actual_hash == expected_hash, expected_hash[:16], actual_hash[:16], str(manifest_path.relative_to(PROJECT_ROOT)))
        count += 1
    return count


def run_math_unit_tests(aud: Auditor) -> None:
    N = 40
    th = 2.0 * np.pi * np.arange(N) / N
    M = np.stack([np.sqrt(2.0) * np.cos(th), np.sqrt(2.0) * np.sin(th)], axis=1)
    rng = np.random.default_rng(20260301)
    W = (2.0 / N) * (M @ M.T) + 0.15 * rng.standard_normal((N, N)) / np.sqrt(N)
    angles = np.arange(64) * (2.0 * np.pi / 64.0)
    D = np.empty(64)
    for k, a in enumerate(angles):
        x = 1.637902362 * (M @ np.array([np.cos(a), np.sin(a)]))
        for _ in range(30):
            x = 0.9 * x + 0.1 * (W @ np.tanh(x))
        z = (M.T @ x) / N
        psi = math.atan2(z[1], z[0])
        D[k] = math.atan2(math.sin(psi - a), math.cos(psi - a))
    amps = np.abs(np.fft.rfft(D)) * (2.0 / 64.0)
    max_odd = float(np.max(amps[1::2]))
    aud.check("math_obs1_odd_zero", "math_unit", max_odd < 1e-12, "<1e-12", f"{max_odd:.2e}", "Observation 1")

    D8 = D[::8]
    th8 = angles[::8]
    p8 = (2.0 / 8.0) * 0.2 * float(np.sum(D8 * np.sin(2 * th8)))
    q8 = -(2.0 / 8.0) * 0.2 * float(np.sum(D8 * np.cos(2 * th8)))
    p4 = (2.0 / 4.0) * 0.2 * float(np.sum(D8[:4] * np.sin(2 * th8[:4])))
    q4 = -(2.0 / 4.0) * 0.2 * float(np.sum(D8[:4] * np.cos(2 * th8[:4])))
    aud.check("math_obs1_d4_eq_d8", "math_unit", max(abs(p8 - p4), abs(q8 - q4)) < 1e-14, "<1e-14", f"{max(abs(p8-p4), abs(q8-q4)):.2e}", "Observation 1")

    N_p = 100
    g_b = 0.7
    h_mc = rng.normal(0.0, 0.8, size=(40000, N_p))
    y_mc = rng.normal(0.0, g_b * np.sqrt(np.sum(h_mc ** 2, axis=1)) / N_p)
    theo_var = (g_b ** 2) * (0.8 ** 2 * N_p) / (N_p ** 2)
    rel_err = abs(float(np.var(y_mc)) - theo_var) / theo_var
    aud.check("math_prop1_proj_var", "math_unit", rel_err < 0.03, "<3% rel err", f"{rel_err*100:.2f}%", "Proposition 1")

    N_t = 40
    th_t = 2.0 * np.pi * np.arange(N_t) / N_t
    M_t = np.stack([np.sqrt(2.0) * np.cos(th_t), np.sqrt(2.0) * np.sin(th_t)], axis=1)
    W_id = (2.0 / N_t) * (M_t @ M_t.T)
    C_t = np.array([[0.08, -0.05], [-0.05, -0.08]])

    def direct8_est(C_in: np.ndarray) -> np.ndarray:
        W_cur = W_id + (1.0 / N_t) * (M_t @ C_in @ M_t.T)
        D_k = np.empty(8)
        th_k = np.arange(8) * (np.pi / 4.0)
        for idx_k, a in enumerate(th_k):
            x = 1.637902362 * (M_t @ np.array([np.cos(a), np.sin(a)]))
            for _ in range(100):
                x = 0.9 * x + 0.1 * (W_cur @ np.tanh(x))
            z = (M_t.T @ x) / N_t
            psi = math.atan2(z[1], z[0])
            D_k[idx_k] = math.atan2(math.sin(psi - a), math.cos(psi - a))
        return np.array([(2.0 / 8.0) * 0.2 * float(np.sum(D_k * np.sin(2 * th_k))), -(2.0 / 8.0) * 0.2 * float(np.sum(D_k * np.cos(2 * th_k)))])

    asym_err = float(np.max(np.abs(direct8_est(C_t) + direct8_est(-C_t))))
    aud.check("math_thm1_pi2_antisymmetry", "math_unit", asym_err < 1e-12, "<1e-12", f"{asym_err:.2e}", "Theorem 1")


def main() -> None:
    aud = Auditor()
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    rows = parse_tagged_rows(tex)

    v12_rows = list(csv.DictReader((PROJECT_ROOT / "v1_2" / "results" / "paired_chips_mean.csv").open("r", encoding="utf-8")))
    s13 = json.loads((PROJECT_ROOT / "v1_3" / "results" / "summary.json").read_text(encoding="utf-8"))
    s14 = json.loads((PROJECT_ROOT / "v1_4" / "results" / "summary.json").read_text(encoding="utf-8"))
    m1 = json.loads((PROJECT_ROOT / "v1_5" / "results" / "m1_same_interface.json").read_text(encoding="utf-8"))
    m2 = json.loads((PROJECT_ROOT / "v1_5" / "results" / "m2_reversal_fine_grid.json").read_text(encoding="utf-8"))
    m345 = json.loads((PROJECT_ROOT / "v1_5" / "results" / "m3_m4_m5_h3_m12.json").read_text(encoding="utf-8"))
    sv15 = json.loads((PROJECT_ROOT / "v1_5" / "results" / "summary_v15.json").read_text(encoding="utf-8"))

    # 1. Manifest SHA-256 verification (v1.5 strict 100%; v1.3/v1.4 all present files)
    n13 = verify_manifest_file(aud, PROJECT_ROOT / "v1_3" / "manifest.sha256", PROJECT_ROOT / "v1_3", "v13", strict_all=False)
    n14 = verify_manifest_file(aud, PROJECT_ROOT / "v1_4" / "manifest.sha256", PROJECT_ROOT / "v1_4", "v14", strict_all=False)
    n15 = verify_manifest_file(aud, PROJECT_ROOT / "v1_5" / "manifest.sha256", PROJECT_ROOT / "v1_5", "v15", strict_all=True)

    # 1-byte tamper negative test
    with tempfile.TemporaryDirectory() as td:
        orig_bytes = (PROJECT_ROOT / "v1_5" / "preregistered_spec.json").read_bytes()
        tampered = Path(td) / "tampered.json"
        tampered.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0x01]))
        aud.check("neg_test_1byte_tamper", "tamper_negative_test", hashlib.sha256(orig_bytes).hexdigest() != sha256_file(tampered), "mismatch", "mismatch", "synthetic 1-byte flip")

    # 2. Structured table row verification
    u_bc = s14["stage0_tests"]["unit_bc_multiscale_rings_and_equiv"]
    for n_s in ("100", "200", "300", "1000"):
        vals = extract_floats(" ".join(rows[f"tab_iq_{n_s}"][1:]))
        aud.approx(f"tab1_iq_{n_s}_id_err", "table_cell", u_bc[n_s]["controls"]["Ideal"]["S30_max_err_deg"], vals[3], 0.02, "v1_4/results/summary.json")
        aud.approx(f"tab1_iq_{n_s}_q4_r", "table_cell", u_bc[n_s]["controls"]["Q4-only"]["test_min_r_ratio"], vals[6], 0.0005, "v1_4/results/summary.json")
        aud.approx(f"tab1_iq_{n_s}_q4_err", "table_cell", u_bc[n_s]["controls"]["Q4-only"]["S30_max_err_deg"], vals[7], 0.02, "v1_4/results/summary.json")

    for arm, rid in (("B0", "tab1_v12_B0"), ("R_plane", "tab1_v12_R_plane"), ("B3", "tab1_v12_B3"),
                     ("Free_rank2", "tab1_v12_Free_rank2"), ("B1", "tab1_v12_B1"), ("B1_sym2", "tab1_v12_B1_sym2")):
        sub = [r for r in v12_rows if r["regime"] == "strong" and int(r["budget_traj"]) == 6400 and r["arm"] == arm]
        c = rows[rid]
        aud.approx(f"{rid}_st", "table_cell", float(np.mean([float(r["static_pass_rate_mean"]) * 100.0 for r in sub])), extract_floats(c[2])[0], 0.15, "v1_2/results/paired_chips_mean.csv")
        aud.approx(f"{rid}_dyn", "table_cell", float(np.mean([float(r["dyn_new30_seq_pass_rate_mean"]) * 100.0 for r in sub])), extract_floats(c[4])[0], 0.05, "v1_2/results/paired_chips_mean.csv")

    pa = m1["part_a_v13_strong_n100"]["arms"]
    for rid, m1_key in (
        ("tab1_v13s_B0", "B0@0"), ("tab1_v13s_Direct8", "Direct8@8"), ("tab1_v15_Direct8_iter2", "Direct8_iter2@16"),
        ("tab1_v15_VecLM_sym2_it1", "VecLM_sym2_it1@32"), ("tab1_v15_VecLM_sym2_it3", "VecLM_sym2_it3@80"),
        ("tab1_v15_VecLM_B1_it3", "VecLM_B1_it3@128"), ("tab1_v15_VecLM_Rplane_it3", "VecLM_Rplane_it3@128"),
        ("tab1_v13s_B1_sym2", "B1_sym2@1600_scalar"), ("tab1_v13s_B1", "B1@1600_scalar"),
    ):
        c = rows[rid]
        dyn_nums = extract_floats(c[4])
        aud.approx(f"{rid}_st", "table_cell", pa[m1_key]["static_pass_pct"], extract_floats(c[2])[0], 0.15, "v1_5/results/m1_same_interface.json")
        aud.approx(f"{rid}_s30", "table_cell", pa[m1_key]["s30"]["mean"], dyn_nums[0], 0.05, "v1_5/results/m1_same_interface.json")
        aud.approx(f"{rid}_ci_lo", "table_cell", pa[m1_key]["s30"]["ci95_mean"][0], dyn_nums[1], 0.05, "v1_5/results/m1_same_interface.json")
        aud.approx(f"{rid}_ci_hi", "table_cell", pa[m1_key]["s30"]["ci95_mean"][1], dyn_nums[2], 0.05, "v1_5/results/m1_same_interface.json")

    gs2 = s13["stage2"]["group_summary"]
    cm_harm = sv15["m9_v13_stage2_chip_mean_harmonics"]
    for rid, ak in (
        ("tab2_B0", "B0@0"), ("tab2_Direct8", "Direct8@8"), ("tab2_Direct8_bias", "Direct8+bias@8"),
        ("tab2_B1_sym2", "B1_sym2@1600"), ("tab2_B1_sym2_bias", "B1_sym2+bias@1600"),
        ("tab2_B1", "B1@1600"), ("tab2_B1_plus", "B1+@1600"),
    ):
        c = rows[rid]
        for idx_l, (lk_s13, lk_v15) in enumerate((("0.0", "0.00"), ("0.25", "0.25"), ("1.0", "1.00")), start=1):
            nums = extract_floats(c[idx_l])
            aud.approx(f"{rid}_{lk_s13}_s30", "table_cell", gs2[lk_s13][ak]["S30_seq_pass_rate_mean"] * 100.0, nums[0], 0.05, "v1_3/results/summary.json")
            aud.approx(f"{rid}_{lk_s13}_st", "table_cell", gs2[lk_s13][ak]["static_pass_rate"] * 100.0, nums[1], 0.15, "v1_3/results/summary.json")
            aud.approx(f"{rid}_{lk_s13}_A1_chipmean", "table_cell_m9", cm_harm[lk_v15][ak]["chip_mean_med_A1_deg"], nums[2], 0.02, "v1_5/results/summary_v15.json")

    for tr, pref in (("1A_Q4_Bulk", "tab3_1A"), ("1B_StrongRowCol_Bulk", "tab3_1B")):
        for g_s, gs_tag in (("0.0", "0p0"), ("0.2", "0p2"), ("0.5", "0p5"), ("0.8", "0p8"), ("1.1", "1p1")):
            rid = f"{pref}_{gs_tag}"
            c = rows[rid]
            st_g = s14["stage1"][tr][g_s]["arms"]
            aud.approx(f"{rid}_B0", "table_cell", st_g["B0"]["S30_seq_pass_pct"]["mean"], extract_floats(c[1])[0], 0.05, "v1_4/results/summary.json")
            aud.approx(f"{rid}_D8", "table_cell", st_g["Direct8"]["S30_seq_pass_pct"]["mean"], extract_floats(c[2])[0], 0.05, "v1_4/results/summary.json")
            aud.approx(f"{rid}_B1s2", "table_cell", st_g["B1_sym2@6400"]["S30_seq_pass_pct"]["mean"], extract_floats(c[3])[0], 0.05, "v1_4/results/summary.json")
            aud.approx(f"{rid}_B2", "table_cell", st_g["B2@6400"]["S30_seq_pass_pct"]["mean"], extract_floats(c[4])[0], 0.05, "v1_4/results/summary.json")
            aud.approx(f"{rid}_Fr", "table_cell", st_g["Free_rank2@6400"]["S30_seq_pass_pct"]["mean"], extract_floats(c[5])[0], 0.05, "v1_4/results/summary.json")
            pd_sc = s14["stage1"][tr][g_s]["paired_diffs"]["Free_rank2_6400_minus_B1_sym2_6400"]["S30_seq_pass_pp"]
            aud.approx(f"{rid}_sc_diff", "table_cell", pd_sc["mean_diff"], extract_floats(c[7])[0], 0.05, "v1_4/results/summary.json")
            if g_s in ("0.0", "0.5", "0.8"):
                pb = m1["part_b_v14_tracks_n30"][tr][g_s]
                aud.approx(f"{rid}_VFr", "table_cell_m1", pb["arms"]["VecFree_rank2@6400"]["mean"], extract_floats(c[6])[0], 0.05, "v1_5/results/m1_same_interface.json")
                aud.approx(f"{rid}_VFr_diff", "table_cell_m1", pb["paired_diffs"]["VecFree6400_minus_VecLM80"]["mean_diff"], extract_floats(c[8])[0], 0.05, "v1_5/results/m1_same_interface.json")

    verdict = m2["prediction_verdict"]
    aud.check("m2_p1_supported", "m2_prereg", verdict["M2_P1_1A_gstar_nondecreasing_with_N_at_6400"]["supported"], True, verdict["M2_P1_1A_gstar_nondecreasing_with_N_at_6400"]["values_N100_200_300"], "v1_5/results/m2_reversal_fine_grid.json")
    aud.check("m2_p2_supported", "m2_prereg", verdict["M2_P2_higher_budget_lower_or_equal_gstar"]["all_supported"], True, verdict["M2_P2_higher_budget_lower_or_equal_gstar"]["n_passed_of_6"], "v1_5/results/m2_reversal_fine_grid.json")
    aud.check("m2_p3_supported", "m2_prereg", verdict["M2_P3_1B_gstar_ge_1A_gstar"]["all_supported"], True, verdict["M2_P3_1B_gstar_ge_1A_gstar"]["n_passed_of_6"], "v1_5/results/m2_reversal_fine_grid.json")

    aud.approx("tab4_m4a_d8_val", "table_cell_m4", m345["M4a_8bit_readout"]["strong_n100_Direct8_8bit"]["mean"], extract_floats(rows["tab4_m4a_d8"][3])[0], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")
    aud.approx("tab4_m4a_d8b_val", "table_cell_m4", m345["M4a_8bit_readout"]["lam0p25_n50_Direct8bias_8bit"]["mean"], extract_floats(rows["tab4_m4a_d8b"][3])[0], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")
    aud.approx("tab4_m4d_fr_val", "table_cell_m4", m345["M4d_6bit_bypass"]["Free_rank2_1B_g0p8_n30_6bit"]["mean"], extract_floats(rows["tab4_m4d_fr"][3])[0], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")
    aud.approx("tab4_m4b_010_r1", "table_cell_m4", m345["M4b_dynamical_noise"]["0.10"]["Direct8_R1"]["mean"], extract_floats(rows["tab4_m4b_010"][3])[0], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")
    aud.approx("tab4_m4b_010_r4", "table_cell_m4", m345["M4b_dynamical_noise"]["0.10"]["Direct8_R4"]["mean"], extract_floats(rows["tab4_m4b_010"][3])[1], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")
    aud.approx("tab4_m4c_b0", "table_cell_m4", m345["M4c_spatial_corr"]["B0"]["mean"], extract_floats(rows["tab4_m4c"][2])[0], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")
    aud.approx("tab4_m4c_d8", "table_cell_m4", m345["M4c_spatial_corr"]["Direct8"]["mean"], extract_floats(rows["tab4_m4c"][3])[0], 0.1, "v1_5/results/m3_m4_m5_h3_m12.json")
    aud.approx("tab4_h3_b0", "table_cell_h3", m345["H3_BrainScaleS2_N128"]["B0"]["mean"], extract_floats(rows["tab4_h3"][2])[0], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")
    aud.approx("tab4_h3_d8", "table_cell_h3", m345["H3_BrainScaleS2_N128"]["Direct8_single_draw"]["mean"], extract_floats(rows["tab4_h3"][3])[0], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")
    aud.approx("tab4_h3_d8b", "table_cell_h3", m345["H3_BrainScaleS2_N128"]["Direct8_bias_single_draw"]["mean"], extract_floats(rows["tab4_h3"][3])[1], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")

    for n_s in ("100", "200", "300", "1000", "2000"):
        c = rows[f"tab5_N{n_s}"]
        rc = m345["M5_finite_N"]["M5a_RowCol_g0"][n_s]
        pb = m345["M5_finite_N"]["M5b_PureBulk_g0p5"][n_s]
        aud.approx(f"tab5_N{n_s}_rc_a2", "table_cell_m5", rc["B0_A2"]["median"], extract_floats(c[1])[0], 0.02, "v1_5/results/m3_m4_m5_h3_m12.json")
        aud.approx(f"tab5_N{n_s}_rc_d8", "table_cell_m5", rc["Direct8_S30"]["mean"], extract_floats(c[3])[0], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")
        aud.approx(f"tab5_N{n_s}_pb_a2", "table_cell_m5", pb["B0_A2"]["median"], extract_floats(c[5])[0], 0.02, "v1_5/results/m3_m4_m5_h3_m12.json")
        aud.approx(f"tab5_N{n_s}_pb_d8", "table_cell_m5", pb["Direct8_S30"]["mean"], extract_floats(c[7])[0], 0.05, "v1_5/results/m3_m4_m5_h3_m12.json")

    aud.check("m3b_thm1_slope", "theory_emp", m345["M3b_m5_error_bound"]["loglog_slope_d8_param_err"] > 2.5, ">2.5", round(m345["M3b_m5_error_bound"]["loglog_slope_d8_param_err"], 3), "v1_5/results/m3_m4_m5_h3_m12.json")
    for lam_k in ("0.25", "0.50", "1.00"):
        r_full = m345["M3b_m5_error_bound"]["A1_odd_breaking_scaling_v13_S2_n50"][lam_k]["pearson_r_full_dc"]
        aud.check(f"m3b_prop2_r_{lam_k}", "theory_emp", r_full >= 0.80, ">=0.80", round(r_full, 4), "v1_5/results/m3_m4_m5_h3_m12.json")

    rep15 = sv15["cpu_fp64_replay"]
    aud.check("v15_cpu_replay_zero_flips", "replay_audit", rep15["static_flips"] == 0 and rep15["dyn_flips"] == 0 and rep15["n_replayed"] == 14, "14 runs, 0/0 flips", f"{rep15['n_replayed']} runs, {rep15['static_flips']}/{rep15['dyn_flips']} flips", "v1_5/results/replay_diff.csv")

    # 3. Math unit tests
    run_math_unit_tests(aud)

    # 4. Preprint & integrity guardrails
    ab = tex.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    ab_words = count_prose_words(ab)
    aud.check("guard_abstract_word_limit", "M6_guard", ab_words <= 250, "<=250 words", ab_words, "manuscript/main.tex")
    aud.check("guard_abstract_no_version_tags", "M6_guard", not any(tok in ab for tok in ("v1.1", "v1.2", "v1.3", "v1.4", "v1.5", "S30", "new30")), "none", True, "manuscript/main.tex")
    aud.check("guard_no_mortal_computation", "M6_guard", "mortal computation" not in tex.lower(), "absent", True, "manuscript/main.tex")

    hw = tex.split("% HW_PLAN_START")[1].split("% HW_PLAN_END")[0]
    hw_words = count_prose_words(hw)
    aud.check("guard_hw_plan_word_limit", "H1_guard", hw_words <= 150, "<=150 words", hw_words, "manuscript/main.tex")
    hw_forbidden = ["granted access", "approved proposal", "measured on silicon", "applied to ebrains", "application submitted", "silicon results"]
    aud.check("guard_no_unverified_hw_claims", "H1_H4_guard", not any(p in tex.lower() for p in hw_forbidden), "none", True, "manuscript/main.tex")
    aud.check("guard_author_real_name", "preprint_guard", "Weida Liu" in tex and "Independent Researcher, Guangzhou, China" in tex and "liuweid95@gmail.com" in tex, "real author", True, "manuscript/main.tex")
    aud.check("guard_no_anonymous_or_local_path", "preprint_guard", "Anonymous Author" not in tex and "paper8_mve" not in tex and "Rounds~1--3" not in tex, "clean preprint", True, "manuscript/main.tex")

    entries = re.findall(r"@\w+\{([^,]+),(.*?)\n\}", bib, re.S)
    missing_href = [key for key, body in entries if "\\href{https://doi.org/" not in body and "\\href{https://arxiv.org/abs/" not in body]
    aud.check("guard_bib_all_clickable_links", "M7_guard", len(entries) == 26 and len(missing_href) == 0, "26/26 clickable", f"{len(entries)-len(missing_href)}/{len(entries)}", "manuscript/references.bib")
    aud.check("guard_martinelli_abstract_only", "M7b_guard", "Abstract-only verified" in bib and "abs.-only" in tex, "present", True, "manuscript/references.bib + main.tex")

    # Offline MLX-free figure regeneration test
    with tempfile.TemporaryDirectory() as td:
        tmp_fig = Path(td) / "figs"
        res = subprocess.run([sys.executable, str(MS_DIR / "generate_figures.py"), "--out-dir", str(tmp_fig)], capture_output=True, text=True, check=False)
        gen_files = sorted(p.name for p in tmp_fig.glob("*") if p.stat().st_size > 1000) if tmp_fig.exists() else []
        aud.check("guard_offline_mlx_free_figs", "reproducibility", res.returncode == 0 and len(gen_files) == 12, "rc=0, 12 files", f"rc={res.returncode}, {len(gen_files)} files", "manuscript/generate_figures.py")

    n_pass = sum(1 for c in aud.checks if c["passed"])
    n_tot = len(aud.checks)
    ledger = {
        "total_checks": n_tot,
        "passed_checks": n_pass,
        "failed_checks": n_tot - n_pass,
        "verified_manifest_files": {"v1_3": n13, "v1_4": n14, "v1_5": n15},
        "omitted_large_artifacts_reproducible_via_seed": aud.omitted_large_artifacts,
        "abstract_words": ab_words,
        "hardware_plan_words": hw_words,
        "checks": aud.checks,
    }
    LEDGER_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"=== PUBLIC REPO CLAIM & ARCHIVE AUDIT: {n_pass}/{n_tot} PASSED (failed={n_tot - n_pass}) ===")
    if n_pass != n_tot:
        sys.exit(1)


if __name__ == "__main__":
    main()
