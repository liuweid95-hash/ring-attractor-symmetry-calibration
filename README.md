# Mismatch structure guides calibration of ring attractors under limited feedback

**Author:** Weida Liu (Independent Researcher, Guangzhou, China; `liuweid95@gmail.com`; ORCID: [0009-0004-3702-0993](https://orcid.org/0009-0004-3702-0993))  
**Release:** **`v2.0.0`** (Synthetic quantized ring attractors + *Drosophila* FlyWire FAFB v783 connectome rate-model study; historical synthetic-only draft preserved unchanged at tag [`v1.0.1`](https://github.com/liuweid95-hash/ring-attractor-symmetry-calibration/releases/tag/v1.0.1) / Zenodo [`10.5281/zenodo.25270776`](https://doi.org/10.5281/zenodo.25270776))  
**Manuscript PDF:** [`manuscript/main.pdf`](manuscript/main.pdf) · **Supplementary Information:** [`manuscript/Supplementary_Information.pdf`](manuscript/Supplementary_Information.pdf)  
**Zenodo Permanent Archive (Concept DOI):** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25270556.svg)](https://doi.org/10.5281/zenodo.25270556) (`10.5281/zenodo.25270556`)

---

## Overview & Version History (`v2.0.0` vs. `v1.0.1`)

- **`v2.0.0` (current, December 2026):** Full manuscript (*Mismatch structure guides calibration of ring attractors under limited feedback*), Supplementary Information, all six 168.1 mm publication figures, and the self-contained offline verification and figure-regeneration package (`verification_package/`) covering both simulated quantized low-rank ring attractors and a *Drosophila* FlyWire FAFB v783 151-neuron ring-attractor rate model (`OP-A`, `OP-B`, `W_NM`, cross-substrate transfer, and velocity-driven rotation).
- **`v1.0.1` (historical snapshot, December 16, 2026):** Preserved verbatim at Git tag [`v1.0.1`](https://github.com/liuweid95-hash/ring-attractor-symmetry-calibration/releases/tag/v1.0.1) and Zenodo Version DOI [`10.5281/zenodo.25270776`](https://doi.org/10.5281/zenodo.25270776). That earlier release covered simulated synthetic quantized ring attractors only (without the FlyWire connectome study); its raw synthetic sweep archives remain in `v1_2/`–`v1_5/` for full provenance.

### Imported Foundations vs. New Results

- **Imported foundations:**
  - Low-rank RNN ring-attractor embeddings (Mastrogiuseppe & Ostojic, 2018), classical continuous-attractor drift analyses (Amari, 1977; Ben-Yishai et al., 1995; Zhang, 1996; Renart, Song & Wang, 2003), and dual-perturbation Rademacher SPSA (Spall, 1992, 1998).
  - Public *Drosophila* FAFB v783 whole-brain connectome and cell-type annotations released under CC BY 4.0 by the FlyWire consortium (Dorkenwald et al., 2024; Schlegel et al., 2024; Zenodo `10.5281/zenodo.10676866`).
- **New theoretical and numerical contributions in `v2.0.0`:**
  1. **Finite-$N$ symmetry-aligned calibration & parity cancellation (Theorem 1):** Establishes quarter-turn cancellation of even-order errors in the idealized model while quantifying exact finite-$N$ linear-response structure and rotational equivariance (verified numerically to $O(10^{-15})$ for $8 \mid N$).
  2. **Structured vs. full-rank mismatch regime reversal (Synthetic rings):** Shows that an 8-trajectory, 2-parameter symmetry-aligned update raises 5-step switching success from `39.5%` to `89.5%` across 100 paired networks under structured quantization mismatch, adding two biases addresses broken inversion symmetry, and strong full-rank disorder triggers a predictable regime reversal favoring flexible rank-two updates at matched feedback budgets.
  3. **FlyWire connectome static hold vs. dynamic rotation dissociation:** Evaluates calibration families (`Direct2`, `Fly-Direct4`, `Harm10`, `Gain94`, `FreeAdj`, and endpoint-only `FD-Direct2`) on a 151-neuron EPG/$\Delta 7$/PEN FlyWire rate model, showing that a 94-parameter gain-and-bias correction achieves lower static RMS error on the primary static circuit (`OP-A`), yet lower static error does not guarantee smoother continuous rotation in a separate neuropil-separated circuit (`W_NM`), distinguishing storing a direction from updating it.

---

## Repository Structure

```text
.
├── manuscript/
│   ├── main.pdf                      # Compiled main manuscript (23 pages)
│   ├── main.tex                      # LaTeX source (XeLaTeX / Tectonic / pdfLaTeX)
│   ├── Supplementary_Information.pdf # Compiled Supplementary Information
│   ├── Supplementary_Information.tex # Supplementary Information LaTeX source
│   ├── refs.bib                      # Bibliography
│   └── figures/                      # Six 168.1 mm vector PDF + PNG main-text figures
├── verification_package/             # Self-contained offline verification & plotting suite (matches peer-review package)
│   ├── README.md                     # Detailed scope matrix (recomputed, replayed, cross-checked, and excluded items)
│   ├── LICENSE.md                    # Dual licensing & FlyWire CC BY 4.0 attribution
│   ├── requirements.txt              # Minimal CPU Python dependencies
│   ├── scripts/verify_all.py         # 9-part offline verification suite (read-only on data/)
│   ├── scripts/replot_figures.py     # Standalone relative-path regenerator for Figs. 1–6
│   ├── data/                         # 33 frozen CSV, JSON, NPZ & provenance records
│   └── source_data/                  # Per-figure machine-readable source data (fig1..6_source_data.json)
├── v1_2/ ... v1_5/                   # Historical v1.0.1 synthetic-ring sweep scripts & summaries (preserved for provenance)
├── LICENSE                           # MIT License (original code & synthetic outputs)
├── LICENSE_THIRD_PARTY.md            # Explicit MIT vs. FlyWire CC BY 4.0 licensing & citations
└── CITATION.cff                      # Citation metadata (v2.0.0)
```

---

## Quick Offline Verification (CPU Only, No GPU Required)

All offline verification and figure-regeneration checks run strictly from relative paths inside `verification_package/` with standard CPU Python (`numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.7`):

```bash
pip install -r requirements.txt
cd verification_package

# 1. Run all 9 offline verification checks (selected-metric recomputation, Theorem 1 tests,
#    pure-NumPy 600-step FlyWire forward replay, and two-sided source_data cross-checks)
PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify_all.py

# 2. Regenerate all 6 main-text figures (168.1 mm vector PDF + 260 DPI PNG) from data/ alone
PYTHONDONTWRITEBYTECODE=1 python3 scripts/replot_figures.py --out-dir reproduced_figures
```

> **Verification scope boundary:** `verification_package/` corroborates the reported summary metrics, finite-$N$ analytical/numerical Jacobian identities, fixed-parameter 600-step pure-NumPy FlyWire forward replays, two-sided `source_data/` cross-checks, and figure regeneration from archived numerical outputs. It is **not** an end-to-end GPU training suite and does not bundle raw multi-hundred-MB FlyWire synapse tables, per-fold raw JSONs for report-level Implementation A, or the unavailable upstream ER JSON archive; see [`verification_package/README.md`](verification_package/README.md) for the complete itemization.

---

## Licensing & Third-Party Attribution

- **Original scripts, verification/plotting code, and synthetic simulation outputs:** Released under the **MIT License** (see [`LICENSE`](LICENSE) and [`LICENSE_THIRD_PARTY.md`](LICENSE_THIRD_PARTY.md)).
- **Derived FlyWire FAFB v783 connectome matrices and neuron metadata** (`verification_package/data/substrate_fly-replication.npz`, `a1_arms_fly-replication.npz`, `e4_calibration_align.npz`, `wnm_insitu_direct2_arrays.npz`, `flywire_substrate_build.json`): Retain **CC BY 4.0** licensing and attribution to the FlyWire consortium (Dorkenwald et al., *Nature* 634:124–138, 2024; Schlegel et al., *Nature* 634:139–152, 2024; Zenodo `10.5281/zenodo.10676866`). See [`LICENSE_THIRD_PARTY.md`](LICENSE_THIRD_PARTY.md).
- All experiments are strictly numerical simulations without physical neuromorphic silicon measurements.
