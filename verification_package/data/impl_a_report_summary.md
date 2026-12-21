# Implementation A Reference Summary (Report-Level Only)

## Provenance and Scope Boundary

This file records the archived report-level summary values for the independent FlyWire FAFB v783 rate-model codebase referred to as **Implementation A** in Table 3 and Figure 5c of the manuscript.

- **Availability status:** Per-fold raw JSON files and fitted parameter arrays for Implementation A are not present in this archive. Implementation A values therefore serve strictly as **report-level cross-codebase references** and do not independently carry any main-figure mechanism or statistical claim.
- **Primary auditable codebase:** All per-fold holdout audits (`r2_flywire_folds_audit.csv`), fixed-parameter 600-step NumPy forward replays (`substrate_fly-replication.npz`, `e4_calibration_align.npz`), cross-substrate transfer folds (`flywire_e5_calibrated_rotation_align.json`), Fig. 5b harmonic/pinning analyses, Fig. 6 in-situ `W_NM` analyses, and endpoint-only `FD-Direct2` checks are derived directly from **Implementation B**.

## Archived Report-Level Reference Values (Implementation A)

### 1. Core `W_NM` Baseline, `OP-A` `k`-Curves, and Transfer Rotation

| Test / Arm | Condition | Impl. A Report-Level Value |
|---|---|---:|
| Uncalibrated `W_NM` static hold / sites | `v = 0`, 1,200 steps | 47/47 held (2 sites; 600-step RMS 53.21 deg) |
| Uncalibrated `W_NM` smooth rotation onset | Fine `Delta v = 0.01` | `v_c+ = 0.77`, `v_c- = 0.66` |
| Pulsed drive (`v_p = 1.2`, 24 pulses + 1k) | P1–P5 checks | +3573 deg / -2160 deg; P4 (+v drift 27.0 deg) fail; P5 uni 0.503 fail |
| `OP-A` `Direct2` (5-rd GN) | `k = 4 / 8 / 16 / 32` | 17.23 / 14.76 / 12.79 / 13.93 deg |
| `OP-A` `Fly-Direct4` / `Harm10` (5-rd GN) | `k = 16` | 14.41 / 13.28 deg |
| `OP-A` `Gain94` (5-rd GN) | `k = 4 / 8 / 16 / 32` | 54.52 / 31.64 / 15.07 / 12.09 deg |
| `OP-A` `FreeAdj` | `k = 16 / 32` | 11.75 / 13.29 deg |
| Transfer static RMS (`W_0 -> W_NM`, `k = 16`, f0) | `Direct2` / `Gain94` | 42.73 / 46.52 deg (do not combine with Impl. B range) |
| Transfer rotation (`W_0 -> W_NM`, `k = 16`, `v = +/-0.8`) | `Direct2` / `Gain94` f0 | 1.00/1.00 (`Direct2` `v_c`: 0.74/0.64; `Gain94` `v_c`: 0.43/0.65, soft `-v` onset `-0.028 deg/step`) |

### 2. Extra Full-Rank Bulk-Noise Stress Test on `OP-A` (`k = 32`, 2 realizations on fold 0; Source for Fig. 5c Report-Level Markers)

| Noise Multiplier (Native `sigma_bulk`) | Baseline (deg) | `Direct2` (deg) | `Harm10` (deg) | `Gain94` (deg) |
|---:|---:|---:|---:|---:|
| 0.0x (native `k = 32` holdout mean) | 41.39 | 13.93 | --- | 12.09 |
| 0.5x | 37.25 | 15.97 | 14.42 | 11.17 |
| 1.0x | 38.19 | 19.38 | 18.29 | 10.08 |
| 2.0x | 36.04 | 23.63 | 20.12 | 15.49 |
| 4.0x | 49.87 | 60.05 | 53.68 | 42.05 |
