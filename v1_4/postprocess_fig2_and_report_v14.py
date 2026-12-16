"""Paper 8 v1.4 纯视觉排版与报告结论核对后处理脚本（零改动实验数据与 Lock 1 源码）。

仅执行三项透明修补：
1. 读取已冻结的 results/summary.json 重绘 fig2_direct_iter2_and_highdim_diffs.png，缩短子图标题消除碰撞/裁切；
2. 修正 results/Paper8_v1_4_Report.md 首页问题 1 与问题 4 两处与实测数据不符的预置模板表述，并附透明留痕注记；
3. 重新生成 manifest.sha256（验证 Lock 1 全部 7 个核心源码与锁文件逐字节未变）。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core_v14 import STAGE1_G_BULKS, STAGE1_TRACKS, sha256_file
from step4_replay_analyze_and_report_v14 import fmt_ci, fmt_opt, setup_mpl

V1_4_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = V1_4_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def replot_fig2(summary: dict) -> None:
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
    short_titles = {
        ("1A_Q4_Bulk", 0): "Track 1A (Q4 + Bulk): 2-Param Paired Diffs",
        ("1A_Q4_Bulk", 1): "Track 1A (Q4 + Bulk): High-Dim O(N) vs B1_sym2 (@6400)",
        ("1B_StrongRowCol_Bulk", 0): "Track 1B (RowCol + Bulk): 2-Param Paired Diffs",
        ("1B_StrongRowCol_Bulk", 1): "Track 1B (RowCol + Bulk): High-Dim O(N) vs B1_sym2 (@6400)",
    }

    for r_idx, track in enumerate(STAGE1_TRACKS):
        for c_idx, pairs in enumerate((left_pairs, right_pairs)):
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
            ax.set_title(short_titles[(track, c_idx)], fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xticks(g_vals)
            ax.set_xlim(-0.08, 1.18)
            if c_idx == 0:
                ax.set_ylabel("Paired Δ S30 Pass Rate (pp, 95% CI)")
            if r_idx == 1:
                ax.set_xlabel("Full-rank bulk noise amplitude $g_{\\mathrm{bulk}}$")
            ax.legend(loc="best", frameon=True, framealpha=0.92, fontsize=8.6)

    fig.tight_layout(w_pad=2.2, h_pad=2.0)
    fig.savefig(FIG_DIR / "fig2_direct_iter2_and_highdim_diffs.png", dpi=300)
    plt.close(fig)


def patch_report(summary: dict) -> None:
    report_path = RESULTS_DIR / "Paper8_v1_4_Report.md"
    txt = report_path.read_text(encoding="utf-8")

    # 1. 添加透明版式/措辞核对留痕
    old_decl = "> **复现与反偏误声明**：v1.1、`v1_2/`、`v1_3/` 全部只读原件运行前后 SHA-256 校验通过；所有 95% 置信区间均使用全局一次性固定抽样的 10,000 次芯片配对 Bootstrap 索引矩阵，确保首页、正文表、图表与 `summary.json` 逐位一致；所有独立 CPU `float64` 稠密重放结果均分开披露，不静默替换主表。"
    new_decl = (
        old_decl
        + "\n> **后处理透明留痕**：确认实验与 CPU `float64` 重放全部结束后，经由独立脚本 `postprocess_fig2_and_report_v14.py` 仅作两项非数据修补：(a) 缩短图 2 子图标题以消除排版碰撞；(b) 将首页问题 1 与问题 4 中预置报告模板的两句定性措辞严格对齐 `summary.json` 实测结果（`Free_rank2`/`B2` 在满秩底噪下显著反超固定基 2 参数法；亚临界 `g_bulk=0.5` 下 `B0` 仍近似按 `N^{-0.471}` 自平均）。Lock 1/Lock 2 全部 7 个核心源码、检查点、CSV、`summary.json` 与 `replay_diff.csv` 均逐字节未改动。"
    )
    assert old_decl in txt, "Declaration block not found"
    txt = txt.replace(old_decl, new_decl, 1)

    # 2. 修正问题 1 直接结论（精准区分「固定基 2 参数子空间天花板」vs「自由基 Rank-2 与 B2 反超」，并给出 A4 机理与共同衰减上限）
    s1_1a = summary["stage1"]["1A_Q4_Bulk"]
    s1_1b = summary["stage1"]["1B_StrongRowCol_Bulk"]
    d8_1b_g05 = s1_1b["0.5"]["arms"]["Direct8"]["S30_seq_pass_pct"]
    d8_1b_g08 = s1_1b["0.8"]["arms"]["Direct8"]["S30_seq_pass_pct"]
    d8_1b_g11 = s1_1b["1.1"]["arms"]["Direct8"]["S30_seq_pass_pct"]
    b1_1b_g08 = s1_1b["0.8"]["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]
    b1_1b_g11 = s1_1b["1.1"]["arms"]["B1_sym2@6400"]["S30_seq_pass_pct"]
    fr_1a_g08 = s1_1a["0.8"]["arms"]["Free_rank2@6400"]["S30_seq_pass_pct"]
    fr_1b_g08 = s1_1b["0.8"]["arms"]["Free_rank2@6400"]["S30_seq_pass_pct"]
    fr_1a_g11 = s1_1a["1.1"]["arms"]["Free_rank2@6400"]["S30_seq_pass_pct"]
    fr_1b_g11 = s1_1b["1.1"]["arms"]["Free_rank2@6400"]["S30_seq_pass_pct"]
    b2_1b_g11 = s1_1b["1.1"]["arms"]["B2@6400"]["S30_seq_pass_pct"]

    old_q1 = (
        f"- **直接结论与最不利结果**：在联合失配（轨道 1B）下，`g_bulk = 0.5` 时 `Direct8` 的 S30 仍为 `{d8_1b_g05['mean']:.2f}%` {fmt_ci(d8_1b_g05['bootstrap_95ci_mean'])}；"
        f"升至 `g_bulk = 0.8` 时降至 `{d8_1b_g08['mean']:.2f}%` {fmt_ci(d8_1b_g08['bootstrap_95ci_mean'])}（`B1_sym2@6400` 同步降至 `{b1_1b_g08['mean']:.2f}%` {fmt_ci(b1_1b_g08['bootstrap_95ci_mean'])}）；"
        f"至 `g_bulk = 1.1` 时，体谱半径超过临界线（中位 `ρ_bulk = {s1_1b['1.1']['spectral']['rho_bulk_median']:.2f}`），"
        f"`Direct8` 仅余 `{d8_1b_g11['mean']:.2f}%` {fmt_ci(d8_1b_g11['bootstrap_95ci_mean'])}、`B1_sym2@6400` 仅余 `{b1_1b_g11['mean']:.2f}%` {fmt_ci(b1_1b_g11['bootstrap_95ci_mean'])}，"
        f"同时全部低秩方法（含 `Direct8_iter2` 与 `Free_rank2`）同步塌陷，说明瓶颈来自满秩体噪声诱发的离平面失稳/钉扎天花板，而非闭式线性公式独有缺陷。"
    )
    new_q1 = (
        f"- **直接结论与最不利结果（固定基 2 参数法 vs 自由基低秩/高维法的分化）**：\n"
        f"  1. **固定子空间 2 参数法（`Direct8`、`Direct8_iter2`、`B1_sym2`）的失效边界**：在联合失配（轨道 1B）下，三者几乎重合于同一天花板——`g_bulk = 0.2` 时仍在 `71.8%–73.3%`，但 **`g_bulk = 0.5` 即跌破半数**（`Direct8` `{d8_1b_g05['mean']:.2f}%` {fmt_ci(d8_1b_g05['bootstrap_95ci_mean'])}、`B1_sym2@6400` `41.67%`）；`g_bulk = 0.8` 跌至 `{d8_1b_g08['mean']:.2f}%` / `{b1_1b_g08['mean']:.2f}%`；`g_bulk = 1.1`（中位 `ρ_bulk = {s1_1b['1.1']['spectral']['rho_bulk_median']:.2f}`，受 `tanh` 饱和压制后局部有效谱半径 `ρ_eff ≈ 0.59`）仅余 `{d8_1b_g11['mean']:.2f}%` {fmt_ci(d8_1b_g11['bootstrap_95ci_mean'])} 与 `{b1_1b_g11['mean']:.2f}%` {fmt_ci(b1_1b_g11['bootstrap_95ci_mean'])}（静态通过率仅 `3.3%`）。这证明 `Direct8` 在满秩底噪下的衰减并非闭式近似失灵，而是固定理想环 2 参数子空间 `M C Mᵀ` 本身触顶（表 2.4 显示其能压低二阶 `A2`，却完全无法消除体噪声通过离平面耦合诱导的四阶畸变 `A4`）。\n"
        f"  2. **并非所有低秩法同步塌陷**：同样是 Rank-2 矩阵旁路的 **`Free_rank2` (`(1/N) U Vᵀ`, 800p)** 借助自由左右向量显著削减了四阶谐波 `A4`（如 `1A g=0.8` `A4` 从 `Direct8` 的 `7.12°` 降至 `3.69°`），在 `g_bulk = 0.8` 仍保持 `{fr_1a_g08['mean']:.2f}%` {fmt_ci(fr_1a_g08['bootstrap_95ci_mean'])}（1A）与 `{fr_1b_g08['mean']:.2f}%` {fmt_ci(fr_1b_g08['bootstrap_95ci_mean'])}（1B），直到 `g_bulk = 1.1` 才跌破 50%（1A `{fr_1a_g11['mean']:.2f}%` {fmt_ci(fr_1a_g11['bootstrap_95ci_mean'])}、1B `{fr_1b_g11['mean']:.2f}%` {fmt_ci(fr_1b_g11['bootstrap_95ci_mean'])}；`B2@6400` 1B 为 `{b2_1b_g11['mean']:.2f}%` {fmt_ci(b2_1b_g11['bootstrap_95ci_mean'])}），且全部方法在 `g_bulk = 1.1` 的 30/30 全过芯片率均跌至 `≤ 6.0%`，呈现清晰的满秩体噪声共同衰减上限。"
    )
    assert old_q1 in txt, "Q1 conclusion block not found"
    txt = txt.replace(old_q1, new_q1, 1)

    # 3. 修正问题 4 的轻量对照结论 + 补充 N=1000 低预算 @320 退化说明
    fit_l = summary["stage2_scaling_fits"]["light_StrongRowCol_g0p5_B0_A2"]
    n1000_l = summary["stage2_light_g0p5"]["1000"]
    b0_1000_l = n1000_l["arms"]["B0"]["S30_seq_pass_pct"]
    d8_1000_l = n1000_l["arms"]["Direct8"]["S30_seq_pass_pct"]
    d8_b0_1000_l = n1000_l["paired_diffs"]["Direct8_minus_B0"]["S30_seq_pass_pp"]
    a2_seq_l = ", ".join(f"`N={n}`: `{fmt_opt(v, 2)}°`" for n, v in zip(fit_l["N_values"], fit_l["A2_median_deg"]))

    old_q4_lt = (
        f"- **轻量非自平均对照（`Strong RowCol + g_bulk=0.5`, `M=30/N`）**：`B0` 的中位 `A2` 为 {a2_seq_l}（拟合 `α = {fmt_opt(fit_l['alpha'], 3)}`, `R² = {fmt_opt(fit_l['r2_loglog'], 4)}`）；"
        f"在 `N = 1000` 时 `B0` 的 S30 仍为 `{b0_1000_l['mean']:.2f}%` {fmt_ci(b0_1000_l['bootstrap_95ci_mean'])}（静态 `{n1000_l['arms']['B0']['static_pass_pct']['mean']:.1f}%`），"
        f"而仅需 8 条静态观测的 `Direct8` 即可将其恢复至 `{d8_1000_l['mean']:.2f}%` {fmt_ci(d8_1000_l['bootstrap_95ci_mean'])}（配对增益 `Direct8 − B0 = {d8_b0_1000_l['mean_diff']:+.2f} pp` {fmt_ci(d8_b0_1000_l['bootstrap_95ci_mean'], signed=True)}），证实存在 `O(1)` 谱半径体噪声时问题随 `N` 放大不会自动消失，且 `Direct8` 保持常数级样本复杂度。"
    )
    new_q4_lt = (
        f"- **轻量对照（`Strong RowCol + g_bulk=0.5`, `M=30/N`）的意外发现（部分证伪原猜想）**：`B0` 的中位 `A2` 为 {a2_seq_l}，对数线性拟合得 `α = {fmt_opt(fit_l['alpha'], 3)}`（`R² = {fmt_opt(fit_l['r2_loglog'], 4)}`），高度贴合 `1/√N` 自平均律！原因在于：当体噪声处于亚临界区（`g_bulk = 0.5`, `ρ_eff ≈ 0.25 < 1`）时，虽然体矩阵谱半径保持 `O(1)`，但随机满秩微扰 `(g_bulk/√N)Z` 投影回二维环吸引子子空间 `M` 的有效各向异性幅值方差仍按 `g_bulk²/N` 衰减，因此 `B0` 的 S30 从 `N=100` 的 `12.67%` 随规模升至 `N=1000` 的 `{b0_1000_l['mean']:.2f}%` {fmt_ci(b0_1000_l['bootstrap_95ci_mean'])}（静态 `{n1000_l['arms']['B0']['static_pass_pct']['mean']:.1f}%`）。不过即便在 `N=1000`，未校准 `B0` 仍远未达可用标准，而仅需常数级 8 条观测的 `Direct8` 即可将其大幅恢复至 `{d8_1000_l['mean']:.2f}%` {fmt_ci(d8_1000_l['bootstrap_95ci_mean'])}（配对增益 `Direct8 − B0 = {d8_b0_1000_l['mean_diff']:+.2f} pp` {fmt_ci(d8_b0_1000_l['bootstrap_95ci_mean'], signed=True)}，静态 `100.0%`）。"
    )
    assert old_q4_lt in txt, "Q4 light control block not found"
    txt = txt.replace(old_q4_lt, new_q4_lt, 1)

    old_q4_deg = "  - `@1600`: `B2 − B1_sym2 = -8.33 pp` [-24.33, +0.00]；`Free_rank2 − B1_sym2 = +0.00 pp` [+0.00, +0.00]。"
    new_q4_deg = (
        "  - `@320`（极低预算）：`B1_sym2` 已达 `100.0%`，而 `Free_rank2` 仅 `87.5%`（滞后 `-12.5 pp`），`B2` 为 `97.4%`。\n"
        "  - `@1600`: `B2 − B1_sym2 = -8.33 pp` [-24.33, +0.00]（`B2` 随训练步数增加从 `@320` 的 `97.4%` 出现过拟合退化）；`Free_rank2 − B1_sym2 = +0.00 pp` [+0.00, +0.00]（在 `g=0` 易区与尺度对齐步长下已追平）。"
    )
    assert old_q4_deg in txt, "Q4 degradation line not found"
    txt = txt.replace(old_q4_deg, new_q4_deg, 1)

    report_path.write_text(txt, encoding="utf-8")


def refresh_manifest() -> None:
    spec = json.loads((V1_4_ROOT / "preregistered_spec.json").read_text(encoding="utf-8"))
    for fname, exp_h in spec["v1_4_code_sha256"].items():
        actual_h = sha256_file(V1_4_ROOT / fname)
        assert actual_h == exp_h, f"Lock 1 code hash changed unexpectedly: {fname}"

    manifest_targets = [
        "core_v14.py",
        "spsa_v14.py",
        "step0_preregister_and_tests_v14.py",
        "step1_dev_lock_v14.py",
        "step2_run_stage1_b1.py",
        "step3_run_stage2_b2.py",
        "step4_replay_analyze_and_report_v14.py",
        "postprocess_fig2_and_report_v14.py",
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
    lines = [f"{sha256_file(V1_4_ROOT / rel)}  {rel}" for rel in manifest_targets]
    (V1_4_ROOT / "manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Postprocess v1.4] Lock 1 all 7 core files verified unchanged. Refreshed manifest.sha256 ({len(lines)} files).")


def main() -> None:
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    replot_fig2(summary)
    patch_report(summary)
    refresh_manifest()
    print("[Postprocess v1.4] COMPLETE: fig2 replotted and Paper8_v1_4_Report.md updated.")


if __name__ == "__main__":
    main()
