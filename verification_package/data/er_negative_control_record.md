# Descriptive Negative-Control Record: ER Ring-Neuron Visual-Anchoring Experiment

## Status and Provenance Disclosure

- **Disposition:** Excluded from all main-text scientific claims; documented solely in Supplementary Note 2 and Supplementary Table S9 as a descriptive negative-control record.
- **Missing raw source archive:** The raw upstream output archive (`er_two_arm_results.json`, recorded in prior adjudication notes with partial SHA-256 prefix `6ab0c74b...`) is **not** present in this review package. Accordingly, inferential test statistics (`p`-values, confidence intervals), per-group sample counts (`n`), permutation resample counts, and unverified distribution plots have been omitted from Supplementary Note 2 rather than reconstructed or guessed from rendered images.

## Summary of Recorded Outcomes and Protocol Limitations

1. **Prespecified criteria outcomes (qualitative status):**
   - **C1 (Visual-cue anchoring capture):** Partial — error reduction observed on tested probes, but capture success failed to reach the prespecified `>= 0.50` threshold.
   - **C2 (Calibration arm advantage, calibrated vs. uncalibrated):** Fail — did not pass the prespecified primary permutation threshold (`p < 0.05`).
   - **C3 (Paired improvement margin):** Fail — did not reach the prespecified `>= 10 deg` paired median improvement threshold.
2. **Recorded protocol deviations limiting interpretation:**
   - Closed-loop visual exploration failed the angular coverage threshold, forcing fallback to **open-loop clamped training**; results therefore cannot be interpreted as self-organized closed-loop visual anchoring.
   - ER-to-EPG inhibition mapping used the **ER2+ER4d** subset (15,717 synapses), under which neuron `EPG30` receives 0 synapses (compared with 107 synapses under the full-ER definition).
   - Post-training dark-period stability reflected passive settling into discrete pinning wells rather than restoration of a continuous neutral manifold; continuous stripe-following gain was near zero and conflict remapping erased the prior notch without cleanly writing a new map.
