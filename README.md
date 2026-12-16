# Symmetry-Aware Few-Trajectory Calibration and Predictable Regime Reversal in Simulated Quantized Ring Attractors

**Author:** Weida Liu (Independent Researcher, Guangzhou, China; `liuweid95@gmail.com`)  
**Manuscript PDF:** [`manuscript/main.pdf`](manuscript/main.pdf)  
**Zenodo Permanent Archive (Concept DOI):** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25270556.svg)](https://doi.org/10.5281/zenodo.25270556) (`10.5281/zenodo.25270556`)

---

## Overview

This repository contains the manuscript source, offline figure-generation scripts, automated claim/table/math auditor, protocol-locked specifications (`preregistered_spec.json`), SHA-256 manifests, and frozen summary archives for our controlled simulation study of per-instance black-box calibration in quantized low-rank ring attractors.

### Imported Foundations vs. New Results

- **Imported foundations:** Low-rank RNN ring-attractor embeddings (Mastrogiuseppe & Ostojic, 2018), standard antipodal Fourier parity (Observation 1), independent Gaussian linear projection variance (Proposition 1), and dual-perturbation Rademacher SPSA (Spall, 1992, 1998).
- **New theoretical and empirical results:**
  1. **Small-perturbation error bound & cubic parity cancellation (Theorem 1):** Proves $O(\|C\|_F^2 T + A_6^{\mathrm{alias}})$ error bound and exact $\pi/2$-conjugation cancellation tightening pure ring-plane `Direct8` error to $O(\|C\|_F^3)$ (empirical slope `3.07` across 25 random targets; `4.87` for `Direct8_iter2`).
  2. **First-order odd-symmetry breaking law (Proposition 2):** Predicts per-instance first-harmonic drift $A_1^{(1)}(\lambda) = (T/r^*)\|(\bar\phi(\lambda)/N) M^\top W_{\mathrm{hw}}\mathbf{1}\|_2$ across 50 instances ($r = 0.842$–$0.869$).
  3. **Same-interface decomposition (Experiment 1):** Separates 8-angle vector feedback ($\approx 20\times$ trajectory reduction over scalar SPSA) from the symmetry-aligned analytical prior ($5\times$–$10\times$ further reduction + conditioning against radial trace-gain instability).
  4. **Predictable full-rank regime reversal (Experiment 3):** Demonstrates that free-basis rank-two adapters (`Free_rank2`, $4N-4$ effective dof) overtake fixed-basis 2-parameter methods by up to $+36.36\pp$ at $g_{\mathrm{bulk}}=0.8$ even under matched vector interfaces ($+23.87$ to $+31.22\pp$), and confirms three preregistered predictions for the reversal threshold $g^*(N,B)$ across $N\in\{100,200,300\}$.
  5. **Hardware-realism stress tests, $N=128$ mixed-signal baseline, and expanded $N=100\text{--}2000$ scaling (Experiments 4–5):** Quantifies 8-bit readout, 6-bit bypasses, step-wise process noise, spatially correlated gradients, a BrainScaleS-2-aligned $N=128$ simulation baseline (no physical silicon measurements), 5-point finite-$N$ scaling ($n_{\mathrm{chip}}=30$/scale), and diagnoses `B2@N=1000` chip-6 deterioration as SPSA optimization divergence rather than overfitting.

---

## Repository Structure

```text
.
├── manuscript/
│   ├── main.pdf                    # Compiled preprint (16-page main text + refs & appendices)
│   ├── main.tex                    # LaTeX source (XeLaTeX / Tectonic compatible)
│   ├── references.bib              # 26 references with clickable DOI / arXiv links
│   ├── figures/                    # All 6 vector PDF + 300 DPI PNG figures
│   ├── generate_figures.py         # MLX-free offline figure generator
│   ├── verify_claims.py            # Automated table, math, guardrail & SHA-256 auditor
│   └── claim_evidence_ledger.json  # Machine-readable audit ledger
├── v1_2/                           # Structured mismatch & subspace-prior controls
├── v1_3/                           # Direct8 (n=100), readout noise, risk screening, odd breaking
├── v1_4/                           # Full-rank bulk disorder reversal & multi-budget scaling
└── v1_5/                           # M1 same-interface, M2 fine g*, M3-M5, H3 BSS-2 N=128, m12
```

> **Note on large binary artifacts:** To keep the Git repository lightweight (~22 MB), large raw checkpoint archives (`v1_2/checkpoints`, `v1_3/checkpoints`, `v1_4/checkpoints`) and the 88 MB hop-level dump (`v1_3/results/hops.csv.gz`) are excluded from Git tracking. All summary CSV/JSON files, preregistered specs, SHA-256 manifests, and the full `v1_5/checkpoints/` replay bundle are included; all excluded binaries are deterministically reproducible via the locked `NumPy PCG64 SeedSequence` streams in `v1_2/`–`v1_4/`.

---

## Quick Verification (CPU Only, No GPU / MLX Required)

Install lightweight CPU dependencies:

```bash
pip install -r requirements.txt
```

1. **Run the full automated manuscript claim, table, math, and SHA-256 audit:**
   ```bash
   python3 manuscript/verify_claims.py
   ```
2. **Regenerate all 6 publication figures from frozen CSV/JSON archives:**
   ```bash
   python3 manuscript/generate_figures.py
   ```
3. **Inspect independent CPU `float64` fixed-parameter replay audit logs** (`0` static flips, `0` dynamic pass-count flips across `6,135` replayed runs):
   - `v1_3/results/replay_diff.csv`
   - `v1_4/results/replay_diff.csv`
   - `v1_5/results/replay_diff.csv`

To re-run the GPU simulation suites on Apple Silicon (macOS arm64), install `mlx` and execute `v1_5/step0_preregister_and_tests_v15.py` through `v1_5/step4_replay_analyze_and_manifest_v15.py` in order.

---

## Licensing

- **Code & scripts (`*.py`):** Released under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Manuscript text, figures, and frozen simulation summary data (`manuscript/`, `*/results/`):** Released under **CC-BY-4.0** (Creative Commons Attribution 4.0 International).
- All results are strictly numerical simulations without physical silicon measurements.
