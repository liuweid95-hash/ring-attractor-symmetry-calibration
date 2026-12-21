# Peer-Review Verification Package (RC2)

**Manuscript:** *Mismatch structure guides calibration of ring attractors under limited feedback*  
**Author:** Weida Liu (`liuweid95@gmail.com`)

This self-contained package provides selected-metric recomputation from stored per-instance/per-fold archives, live Theorem 1 analytical/numerical unit tests, fixed-parameter 600-step pure-NumPy forward replay of archived FlyWire parameters, and standalone regeneration of all six main-text figures (`168.1 mm` publication-width vector PDFs + 260 DPI PNGs) strictly from relative paths inside `data/`.

> **Scope notice:** This package performs **selected-value recomputation, fixed-parameter dynamical replay, two-sided source-data cross-checks, and figure regeneration** from archived numerical outputs. It is **not** an end-to-end GPU training suite and does not bundle raw multi-hundred-MB FlyWire synapse tables or per-fold raw JSONs for independent Implementation A. All exclusions are itemized explicitly below.

---

## Quick Start (Isolated Directory)

Tested with Python 3.12 (`numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.7`; see `requirements.txt`):

```bash
# 1. Run all 9 offline verification checks (strictly read-only on data/ and source_data/)
PYTHONDONTWRITEBYTECODE=1 python scripts/verify_all.py

# 2. Regenerate all 6 main-text figures (168.1 mm vector PDF + 260 DPI PNG) from data/ alone
PYTHONDONTWRITEBYTECODE=1 python scripts/replot_figures.py --out-dir reproduced_figures
```

Both commands use only relative paths inside this package and never modify frozen files in `data/`.

---

## Verification Scope: Recomputed, Replayed, Cross-Checked, and Excluded Items

| Category | Claims Covered | Verification Method in `scripts/` | Input Files in `data/` |
|---|---|---|---|
| **1. Recomputation from stored per-network / per-fold records** | Moderate vs. Strong uncalibrated $E_2$ and $A_2$ medians (30 networks/regime); 100-network Strong `B0`, `Direct8`, `B1_sym2@1600` means, paired contrasts, win/tie/loss counts, and 30,000-draw bootstrap CIs; Track 1B post hoc 30-network difference-in-differences curve ($g_{\mathrm{bulk}}\in\{0.2,0.5,0.8,1.1\}$ vs. $0$); FlyWire `OP-A` 75-record fold audit (70 non-oracle + 5 oracle; 16 `FreeAdj` at 4 rounds, 59 variational GN at 5 rounds); `OP-A` 47 distinct endpoint angles (min gap $\approx 3.72\times 10^{-12}\text{ deg}$); 6th-order Fourier Readout all-3-fold matched-baseline control; `OP-B` 25/25 worse fold means and 3 individually improved folds; **E5 5-fold cross-substrate transfer (`W_0 -> W_NM`, `k=16`)** 600-step RMS recomputed from `per_angle_D_deg` (`Direct2`: `46.82°`, `53.64°`, `43.81°`; `Gain94`: `37.59°`, `37.73°`; uncalibrated: `53.57°`) and `|v|=0.8` smooth rates; **all 7 `W_NM` fold-0 smooth-rotation velocity windows** recomputed from `vc_scan` `scan_rows` (`smooth_rot_frac >= 0.5`), max post-convergence zero-drive displacement (`Direct2_k4_f0`, `1.021e-5 deg`), and the **`Gain94_k16_f0` fixed-1,200-step vs. post-convergence zero-drive counterexample** (6/47 initial headings shift `49.15°–52.47°` after 1,200 steps vs. `2.18e-6 deg` after convergence at `2,030` steps, `tol_dx=1e-8`, `max_steps=30,000`) | `verify_all.py` checks 1, 2, 4, 5, 7 | `v12_harmonic_analysis_b0_6400.csv`, `v13_by_chip.csv`, `v14_by_chip.csv`, `flywire_e4_paper8_align.json`, `flywire_e4_paper8_opb.json`, `flywire_e5_calibrated_rotation_align.json`, `wnm_insitu_direct2_results.json`, `r2_flywire_folds_audit.csv`, `r2_flywire_readout_control.csv` |
| **2. Live analytical & numerical unit tests** | Theorem 1 finite-$N$ exact tangent Jacobian $J_N$, full-$N$ central-difference cross-checks ($h=10^{-5}, 10^{-6}$), 20-direction odd parity and $\pi/4$ rotational equivariance ($8\mid N$ of order $10^{-15}$ vs. $N=12,20$), explicit sign check at $N=8$, and row-by-row match to Supplementary Table S3 | `verify_all.py` check 3 | `r1_finite_N_jacobian_equivariance.csv`, `r1_theory_did_results.json` |
| **3. Independent fixed-parameter 600-step NumPy forward replay** | FlyWire `OP-A` baseline `B0` (`41.41162 deg`) and all **57 archived non-oracle holdout records** (`Direct2`, `Direct4`, `Harm10` $\times 15$; `Gain94` $\times 10$; `FreeAdj` $\times 2$); FlyWire `W_NM` baseline (`53.5675 deg`) and 3 representative in-situ calibrated folds (`Direct2 k=16` 5-rd & 25-rd, `Gain94 k=16` 5-rd) | `verify_all.py` checks 6, 7 (pure NumPy 600-step integration, tolerance $<10^{-10}\text{ deg}$) | `substrate_fly-replication.npz`, `a1_arms_fly-replication.npz`, `e4_calibration_align.npz`, `wnm_insitu_direct2_arrays.npz`, `flywire_e4_paper8_align.json`, `wnm_insitu_direct2_results.json` |
| **4. Figure regeneration & two-sided source-data value checks** | All 6 main-text figures (`168.1 mm` vector PDF + 260 DPI PNG) and two-sided numerical comparison of `source_data/fig1..6_source_data.json` against independently parsed `data/` files (including all 5 E5 transfer folds in Fig. 5d and all 7 static-RMS/velocity-window rows in Fig. 6c) | `scripts/replot_figures.py` + `verify_all.py` check 9 | All JSON/CSV files in `data/` |
| **5. Checks of archived summaries & logs** | Stratified 6,135-entry CPU `float64` vs. GPU `float32` replay logs (0 flips across checked decisions); 8-bit readout and 6-bit bypass quantization shifts (max `0.4444 pp < 0.45 pp`; noting 3 new fits/network for `Free_rank2` quantization and spatial-gradient SPSA); `W_NM` 118-row per-fold table and same-index `shift=16` rescue (`24.21` $\to$ `14.91/14.90 deg`); pulsed `P4`/`P5` failures; endpoint-only `FD-Direct2` trajectory accounting (1,500 train + 1,457 eval) and bounds (`<9.3e-8`, `<6.1e-5 deg`) | `verify_all.py` checks 7, 8 | `v12_benchmark_timing.json`, `v13_replay_diff.csv`, `v14_replay_diff.csv`, `v15_replay_diff.csv`, `v15_m3_m4_m5_h3_m12.json`, `wnm_insitu_folds.csv`, `wnm_p0_followup_controls.json`, `flywire_e3_a2_pulse_align.json`, `o1_fd_direct2_results.json` |
| **6. Explicitly NOT covered in this package** | (a) End-to-end GPU SPSA/VecLM/variational-GN training scripts (original synthetic sweeps ran on Apple Silicon MLX; full training code will be archived separately upon public repository release); (b) raw multi-hundred-MB FlyWire FAFB v783 synapse tables (downloadable under CC BY 4.0 from Zenodo DOI `10.5281/zenodo.10676866`; exact table names and SHA-256 checksums in Supplementary Note 1.1); (c) per-fold raw JSONs for independent **Implementation A** (unavailable locally; documented strictly as report-level reference in `data/impl_a_report_summary.md`); (d) raw upstream `er_two_arm_results.json` for the excluded Erdős–Rényi negative-control experiment (unavailable locally; documented descriptively in `data/er_negative_control_record.md` and Supplementary Note 2); (e) pixel-level image diffing or full-text PDF layout auditing | Transparently documented; never fabricated or back-calculated from plots | `data/flywire_substrate_build.json`, `data/impl_a_report_summary.md`, `data/er_negative_control_record.md` |

---

## Directory Contents

- `scripts/verify_all.py` — 9-part offline verification suite (selected-metric recomputation, Theorem 1 unit tests, pure-NumPy 600-step FlyWire forward replay, and two-sided `source_data/` numerical cross-checks).
- `scripts/replot_figures.py` — standalone script regenerating all 6 main-text figures (`168.1 mm` vector PDF + 260 DPI PNG) and `source_data/fig1..6_source_data.json` strictly from `data/`.
- `data/` — 33 frozen CSV, JSON, NPZ, and English provenance files covering synthetic sweeps, FlyWire derived matrices (`CC BY 4.0`), `OP-A`, `OP-B`, `W_NM`, `E5` transfer/rotation, pulsed drive, `FD-Direct2`, and Implementation A / ER provenance records.
- `source_data/` — machine-readable per-figure source data (`fig1_source_data.json` through `fig6_source_data.json`).
- `LICENSE.md` — MIT license for original scripts/synthetic outputs and CC BY 4.0 attribution for derived FlyWire connectome matrices.
- `requirements.txt` — minimal Python dependencies.
