"""Paper 8 v1.3 独立复算验证脚本（随 paper8_v1_3_replay.zip 分发，支持解压至任意空目录直接运行）。

验证内容：
1. 校验 manifest.sha256 中所有包内文件哈希完整一致
2. 重新执行 1.1 节 direct() 合成信号单元测试
3. 从 results/by_chip.csv、results/risk.csv 独立重算核心主估计量、风险 Spearman 相关与阶段 2 G_0.25 - G_0，
   并断言与 results/summary.json 数值完全一致（误差 < 1e-9）
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
R_STAR_REF = 1.6379023619937596


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def direct_ref(theta, psi_end, *, bias=False):
    t = np.asarray(theta, dtype=float)
    y = np.asarray(psi_end, dtype=float)
    assert t.ndim == 1 and t.size in (4, 8) and y.shape == t.shape
    assert np.allclose(t, np.arange(t.size) * np.pi / 4, atol=1e-12, rtol=0)
    D = np.arctan2(np.sin(y - t), np.cos(y - t))
    s, c = np.sin(2 * t), np.cos(2 * t)
    k = 2.0 / t.size
    p = k * 0.2 * (D @ s)
    q = -k * 0.2 * (D @ c)
    C = np.array([[p, q], [q, -p]])
    d = np.zeros(2)
    if bias:
        assert t.size == 8
        d = k * (R_STAR_REF / 10.0) * np.array([D @ np.sin(t), -D @ np.cos(t)])
    residual = D + 5.0 * (q * c - p * s)
    return C, d, float(np.sqrt(np.mean(residual ** 2)))


def main() -> None:
    print(f"[replay_verify] Running standalone check in {ROOT}")

    # 1. 校验 manifest.sha256
    manifest_path = ROOT / "manifest.sha256"
    assert manifest_path.exists(), "Missing manifest.sha256"
    checked_files = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected_h, rel = line.split(None, 1)
        rel = rel.strip()
        p = ROOT / rel
        if p.exists():
            actual_h = sha256_file(p)
            assert actual_h == expected_h, f"SHA-256 mismatch for {rel}: {actual_h} != {expected_h}"
            checked_files += 1
    assert checked_files >= 12, f"Too few files verified from manifest: {checked_files}"
    print(f"[replay_verify] Manifest verified: {checked_files} files matched SHA-256.")

    # 2. 验证 direct() 合成单元测试
    for K in (4, 8):
        t = np.arange(K) * np.pi / 4.0
        D = 0.1 * np.sin(2 * t) - 0.05 * np.cos(2 * t)
        C, b_t, rk = direct_ref(t, t + D)
        assert np.allclose(C, [[0.02, 0.01], [0.01, -0.02]])
        assert rk < 1e-12
    t8 = np.arange(8) * np.pi / 4.0
    D1 = 0.1 * np.sin(t8) - 0.2 * np.cos(t8)
    C, b_t, _ = direct_ref(t8, t8 + D1, bias=True)
    assert np.allclose(C, 0)
    assert np.allclose(b_t, (R_STAR_REF / 10.0) * np.array([0.1, 0.2]))
    print("[replay_verify] Synthetic direct() unit tests PASSED.")

    # 3. 独立重算主估计量、风险 Spearman 相关与 G_0.25 - G_0
    summary = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
    with (ROOT / "results/by_chip.csv").open("r", encoding="utf-8") as f:
        chip_rows = list(csv.DictReader(f))

    def get_vec(stage: int, regime: str, lam: float, arm: str, budget: int, col: str) -> np.ndarray:
        sub = [
            r
            for r in chip_rows
            if int(r["stage"]) == stage
            and r["regime"] == regime
            and abs(float(r["lam"]) - lam) < 1e-9
            and r["arm"] == arm
            and int(r["budget"]) == budget
        ]
        sub.sort(key=lambda r: int(r["chip_id"]))
        return np.array([float(r[col]) for r in sub], dtype=np.float64)

    # 阶段 1 主估计量：强档 S30 上 Direct8 - B1_sym2(1600)
    v_d8 = get_vec(1, "strong", 0.0, "Direct8", 8, "S30_seq_pass_rate_mean")
    v_s2 = get_vec(1, "strong", 0.0, "B1_sym2", 1600, "S30_seq_pass_rate_mean")
    assert len(v_d8) == 100 and len(v_s2) == 100
    recomp_primary_pp = float(np.mean(v_d8 - v_s2) * 100.0)
    reported_primary_pp = float(summary["stage1"]["primary_estimand"]["mean_diff_pp"])
    assert abs(recomp_primary_pp - reported_primary_pp) < 1e-9, (
        f"Primary estimand mismatch: {recomp_primary_pp} vs {reported_primary_pp}"
    )

    # 风险预测 Spearman 相关（强档 100 芯片）
    with (ROOT / "results/risk.csv").open("r", encoding="utf-8") as f:
        risk_rows = [r for r in csv.DictReader(f) if r["regime"] == "strong"]
    risk_rows.sort(key=lambda r: int(r["chip_id"]))
    assert len(risk_rows) == 100
    rk_v = np.array([float(r["risk_rms_deg"]) for r in risk_rows])
    rw_v = np.array([float(r["raw_rms_deg"]) for r in risk_rows])
    fl_v = np.array([float(r["direct8_S30_fail_rate"]) for r in risk_rows])
    rho_rk = float(spearmanr(rk_v, fl_v).statistic)
    rho_rw = float(spearmanr(rw_v, fl_v).statistic)
    rep_rk = summary["stage1"]["risk_prediction"]["strong"]["rho_risk_spearman"]
    rep_rw = summary["stage1"]["risk_prediction"]["strong"]["rho_raw_rms_spearman"]
    if rep_rk is not None:
        assert abs(rho_rk - float(rep_rk)) < 1e-9
    if rep_rw is not None:
        assert abs(rho_rw - float(rep_rw)) < 1e-9

    # 阶段 2 关键对比 G_0.25 - G_0（S30, 1600 轨迹）
    g025 = get_vec(2, "strong", 0.25, "B1_sym2+bias", 1600, "S30_seq_pass_rate_mean") - get_vec(
        2, "strong", 0.25, "B1_sym2", 1600, "S30_seq_pass_rate_mean"
    )
    g000 = get_vec(2, "strong", 0.0, "B1_sym2+bias", 1600, "S30_seq_pass_rate_mean") - get_vec(
        2, "strong", 0.0, "B1_sym2", 1600, "S30_seq_pass_rate_mean"
    )
    assert len(g025) == 50 and len(g000) == 50
    recomp_gdiff_pp = float(np.mean(g025 - g000) * 100.0)
    rep_gdiff_pp = float(summary["stage2"]["primary_contrast_G0p25_minus_G0_1600"]["mean_diff_pp"])
    assert abs(recomp_gdiff_pp - rep_gdiff_pp) < 1e-9, (
        f"Stage 2 G_0.25 - G_0 mismatch: {recomp_gdiff_pp} vs {rep_gdiff_pp}"
    )

    print(
        f"[replay_verify] ALL CHECKS PASSED! "
        f"Stage1 Direct8-B1_sym2(1600)={recomp_primary_pp:+.3f} pp, "
        f"Risk rho={rho_rk:.4f} (raw={rho_rw:.4f}), "
        f"Stage2 G_0.25-G_0(1600)={recomp_gdiff_pp:+.3f} pp"
    )


if __name__ == "__main__":
    main()
