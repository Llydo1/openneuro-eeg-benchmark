# openneuro-eeg-benchmark

[![CI](https://github.com/Llydo1/openneuro-eeg-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Llydo1/openneuro-eeg-benchmark/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25823360.svg)](https://doi.org/10.5281/zenodo.25823360)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This is the field notebook from taking [eeg-leakguard](https://github.com/Llydo1/eeg-leakguard) (`0.2.1`, commit `9d1a376`) out onto ~9.4 GB of public human EEG across **116 participants** (**54,351 clean 4 s epochs** over seeds 42, 123, and 2026). Real BIDS folders are far messier than clean unit tests—USB power drops mid-block, stray event triggers, single-label dementia patients, and multi-week cap refits all turn up—and two of my own `v0.1.0` conclusions did not survive a closer second pass.

![Overview across ds004504, ds003969, and ds006110](docs/assets/benchmark_overview.png)

## Datasets & Preprocessing

Every recording reads `SamplingFrequency` and `PowerLineFrequency` from its BIDS sidecar, keeps 19 canonical 10–20 channels, applies a 1–45 Hz band-pass, notch filtering, and common average reference (CAR), resamples to 128 Hz, windows at 4.0 s with 2.0 s overlap, and rejects epochs above 250 µV peak-to-peak. Checksums live in [docs/download_manifest.json](docs/download_manifest.json); raw binaries stay gitignored.

- **`ds004504` v1.0.9** — 88/88 participants (36 AD, 23 FTD, 29 CN); 35,166 raw → **33,006** clean epochs (AD+CN subset: 65 participants, **25,439** epochs).
- **`ds003969` v1.0.0** — 16/98 participants in `participants.tsv` (10 experienced meditators `htr`, 6 controls `ctr`) with paired continuous meditation and thinking files; 32/32 files, 9,760 raw → **8,906** clean epochs.
- **`ds006110` v1.2.2** — first 12 of 62 PsiConnect participants (`sub-PC001`..`PC012`, EEG-only). Slicing 24 BrainVision recordings by `events.tsv` yields 94 segments (91 kept, 3 failed QC; 13,225 raw → **12,439** clean epochs). Looking closely at raw triggers recovered `sub-PC006 ses-01`'s full 300.05 s `Video` block (149 epochs), while rejecting `sub-PC001 ses-01`'s 69.14 s `Resting_state` span (33 epochs) after a `Guided_meditation` trigger appeared `+1.15 s` after its first marker (leaving 11/12 ID participants with clean `ses-01` resting EEG).

## Results

### `ds004504` — Leakage, Patient Voting, Calibration & Sex Confound

Scores are mean ± SD across 3 seeds. Leakage gaps are subject-cluster paired bootstrap 95% CIs (2,000 resamples; estimand: per-subject accuracy). Test NLL and Pooled ECE share the **same per-fold validation-only `T*` scale** (raw → `T*`). Deep-learning fold predictions and `fixed_mask_ablations` come from cache run `213d747` on the identical epoch sets (OOF logits were not retained in cache, so `subject_level_summary` is `null` for those two models); classical models, subject-majority votes, demographic controls, and CV audits ran fresh under `eeg-leakguard 0.2.1` (`9d1a376`).

**3-class (AD / FTD / CN, N = 88, 33,006 epochs):**

| Model | Random (%) | Grouped (%) | Subj-Maj (%) | Macro-F1 / AUC | Gap [95% CI] | NLL (→ T\*) | ECE (→ T\*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BandPowerLogReg | 84.60 ± 0.07 | 54.74 ± 0.70 | 57.05 ± 2.45 | 54.49 / 0.733 | +28.2 [23.9, 32.6] | 1.515 → 0.923 | 0.269 → 0.065 |
| LogCovTangentLogReg | 85.66 ± 0.08 | 53.65 ± 0.67 | **61.37 ± 1.89** | 53.39 / 0.720 | +30.3 [25.9, 35.0] | 1.724 → 0.933 | 0.291 → 0.057 |
| CompactEEGNet | 92.18 ± 0.55 | 50.09 ± 3.92 | 53.02 ± 7.91 | 50.00 / 0.713 | +41.7 [36.3, 46.9] | 1.125 → 1.023 | 0.154 → 0.114 |
| SpectrogramCNN | 89.08 ± 0.77 | 47.96 ± 2.82 | 49.73 ± 2.23 | 47.85 / 0.674 | +39.9 [34.4, 45.5] | 1.212 → 0.998 | 0.218 → 0.101 |

One neat twist shows up above: at the 4 s epoch level `BandPowerLogReg` leads 3-class (`54.74%`), yet under per-patient majority voting **`LogCovTangentLogReg` rises to `61.37%`**, ahead of `BandPowerLogReg` (`57.05%`).

**AD vs CN (N = 65, 25,439 epochs):**

| Model | Random (%) | Grouped (%) | Subj-Maj (%) | Macro-F1 / AUC | Gap [95% CI] | NLL (→ T\*) | ECE (→ T\*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BandPowerLogReg | 94.11 ± 0.03 | 78.32 ± 0.88 | 84.53 ± 1.00 | 78.09 / 0.866 | +16.4 [11.8, 21.2] | 0.706 → 0.471 | 0.136 → 0.059 |
| LogCovTangentLogReg | 93.31 ± 0.07 | 75.53 ± 3.48 | 84.31 ± 2.45 | 75.42 / 0.827 | +17.7 [13.7, 22.0] | 0.842 → 0.550 | 0.153 → 0.113 |
| CompactEEGNet | 97.79 ± 0.13 | 77.49 ± 1.50 | 81.55 ± 3.32 | 77.42 / 0.849 | +19.8 [14.3, 25.0] | 0.649 → 0.502 | 0.106 → 0.104 |
| SpectrogramCNN | 95.47 ± 0.14 | 71.27 ± 1.44 | 74.41 ± 1.61 | 71.29 / 0.812 | +23.0 [16.3, 29.7] | 0.682 → 0.578 | 0.139 → 0.118 |

Validation-only `T*` lowers Test NLL and Pooled ECE for every model; for `BandPowerLogReg` on AD vs CN, subject-macro Brier drops `0.352 → 0.308` and subject-macro NLL drops `0.725 → 0.475` (`LogCovTangentLogReg`: Brier `0.392 → 0.352`, NLL `0.865 → 0.543`). Dropping 30–45 Hz preserves `BandPowerLogReg` accuracy (`55.05%` 3-class; `76.79%` AD vs CN), whereas 30–45 Hz alone drops to `40.45%` / `55.53%` and skipping CAR costs `3.33` / `2.83 pp`. Without ICA, 1–30 Hz still retains ocular and residual EMG activity alongside cortical and aperiodic `1/f` features.

AD is 66.7% female (`24F/12M`) vs CN `37.9%` (`11F/18M`) and FTD `39.1%` (`9F/14M`). In a 5-fold `Age + Sex` check (no `T*` validation holdout), demographics alone score `37.39 ± 4.27%` on 3-class (EEG-only `56.00%`) and **`61.65 ± 1.14%`** on AD vs CN (AUC `0.631`), collapsing to chance within sex (`46.18% F`, `50.00% M` while EEG holds `78.63% F`, `79.94% M`). Using even per-sex counts with joint `(y, sex)` 2-fold stratification across 50 draws removes modulo fold bias completely: `DemographicsOnlyLogReg` lands at **`49.43 ± 6.89%`** on AD vs CN (`N = 44`; EEG **`76.70 ± 5.43%`**) and **`34.90 ± 5.45%`** on 3-class (`N = 60`; EEG **`54.16 ± 7.04%`**).

### `ds003969` — Matched-Window Temporal Guard-Band Check

![ds003969 matched-window temporal guard-band and cross-subject breakdown](docs/assets/ds003969_temporal_guard_band.png)

Random epoch CV (`2,795` fold-0 overlaps) hits `78.65%–90.66%`; `GroupKFold-5` drops all four models to chance (`49.57%–51.88%`; gaps `+27.8` to `+40.7 pp`), and Panel B plots every individual participant behind the group summaries (including `sub-004` down near `8.4%`). Slicing chronologically *after* sliding windows leaves **31 overlapping pairs** (`exit 2`; `75.90%`, `n = 3,575`). On the matched-window comparison (`2.0 s`-aligned cuts, intersected PTP masks, `31/32` files), deterministic L-BFGS gives **`80.32%`** balanced accuracy for separate-segment FIR vs **`80.26%`** for full-recording FIR (diff `+0.08 pp`, 95% CI `[-0.03, +0.21]`), with raw surviving accuracy flat from `80.47%` (`0 s`) to `80.35%` (`30 s`, `3,390` pairs `< Δ`).

### `ds006110` & 3-Regime OOD (Epoch vs Subject `p > N`)

On multi-label 4-class decoding (subject-majority vote is marked `applicable=False` / `null` when participants carry multiple labels), `BandPowerLogReg` reaches `42.61 ± 1.00%` (AUC `0.689`), and `T*` drops Test NLL `1.791 → 1.172` and subject-macro ECE `0.334 → 0.115` (`LogCovTangentLogReg`: `40.94%`, NLL `2.478 → 1.259`, macro ECE `0.370 → 0.088`). Task-matched `resting_state` session decoding reaches `63.62%` (`BandPowerLogReg`) and `71.44%` (`LogCovTangentLogReg`), **confounded** by a **median 15.0-day gap** (`n = 8/12` with both EEG timestamps in `scans.tsv`; `sub-PC010` reversed by `-11.8` days, `sub-PC004` at `+69.8` days), cap refits, and no placebo arm.

Ledoit-Wolf Mahalanobis (LW) AUROC and `FPR@95TPR` across 15 seed-folds compare epoch embeddings (shrinkage `0.000–0.005`; pseudoreplication flagged) against **subject-mean vectors** (`p = 133 > N_train`, shrinkage `0.081–0.406`) and **LOSO pooled OOF** on `ds006110` R2 (`scale_note: cross_fold_loso_scores`). Whenever `n_id_test <= 19` (`effective_tpr_at_threshold = 1.0`), `FPR@95TPR` actually evaluates `FPR@100%TPR` (`tau = max ID`).

| Regime | ID → OOD (subj) | Epoch LW (FPR95) | Epoch kNN raw/norm | Subj p>N LW (FPR95) | R2 LOSO LW (FPR100) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| R1 same HW | AD+CN → FTD (65/23) | 0.559 ± 0.066 (0.928) | 0.592 / 0.451 | 0.666 ± 0.087 (0.788) | — |
| R2 within-ses | rest s1 → video EO (11/10) | 0.895 ± 0.078 (0.438) | 0.850 / 0.394 | 0.967 ± 0.072 (0.078) | 0.882 (0.500) |
| R2 within-ses | rest s1 → music (11/11) | 0.501 ± 0.089 (0.877) | 0.539 / 0.450 | 0.522 ± 0.302 (0.600) | 0.488 (0.818) |
| R2 within-ses | rest s1 → meditation (11/11) | 0.496 ± 0.072 (0.913) | 0.501 / 0.454 | 0.563 ± 0.260 (0.622) | 0.512 (0.909) |
| R2 cross-ses | rest s1 → rest s2 (11/9) | 0.803 ± 0.164 (0.474) | 0.674 / 0.429 | 0.770 ± 0.242 (0.356) | 0.737 (0.556) |
| R3 cross-HW | ds004504 → ds003969 (88/16) | 0.861 ± 0.032 (0.638) | 0.669 / 0.665 | 0.908 ± 0.050 (0.637) | — |
| R3 cross-HW | ds004504 → ds006110 (88/12) | 0.680 ± 0.041 (0.799) | 0.636 / 0.639 | 0.527 ± 0.085 (0.956) | — |
| R3 control | ds004504 → 6110 rest s1 (88/11) | — | — | **0.674 ± 0.090** (0.958) | — |

Eyes-open video separates cleanly (alpha blocking and blinks); eyes-closed music and meditation stay at chance. Mixing all four tasks drives the drop in subject-level `ds004504 → ds006110` (`0.527`, unit-norm kNN `0.739`): restricting `ds006110` to eyes-closed `ses-01 resting_state` alone recovers LW **`0.674`** (unit-norm kNN **`0.810`**). On epoch-level raw-Volt energies (R3), `ds004504 → ds003969` hits `0.719` (`z-scored: 0.717`, kNN raw/norm `0.661 / 0.685`), and `ds004504 → ds006110` hits `0.654` (`z-scored: 0.666`, kNN raw/norm `0.637 / 0.645`).

## What Broke, Confounds & Open Questions

1. **Single-label per-subject ECE is degenerate.** With one diagnosis label per `ds004504` patient, per-subject ECE mixes accuracy with confidence and log-loss shifts asymmetrically on correctly predicted patients. My `v0.1.0` note claiming global `T*` harmed 39–60% of subjects also mismatched pooled (`0.072`) vs per-fold (`0.104`) ECE; `eeg-leakguard 0.2.1` now emits `CALIBRATION_SINGLE_CLASS_SUBJECT` and steers toward Brier/NLL.
2. **A dropped recording faked `+4.31 pp` FIR leakage.** At the `364 s` cut, `sub-005 think1` loses all `154` train epochs and leaves `0` surviving test epochs in both branches (in `v0.1.0`, dropping its `62` test epochs produced the apparent `80.07%` vs `75.76%` gap). Matching the window grid erases it (`+0.08 pp`).
3. **Cross-session confounds & small-N variance.** Cap refits, eyes-open blinking, reversed `sub-PC010` dates, and `1`-file-per-condition drift drive strong scores independent of biology. On `ds004504` 3-class, `3/15` `CompactEEGNet` folds collapsed to `33.1%–35.5%`.

Two biological questions remain open for me here: how much of `ds006110`'s `ses-02` spectral/`1/f` shift actually tracks `dose_mg_per_kg` once multi-week cap refitting is accounted for, and how far the `ds004504` numbers move if benchmarked directly against the ICA/ASR-cleaned `derivatives` branch.

## Reproducing Locally

```bash
pip install "git+https://github.com/Llydo1/eeg-leakguard.git@9d1a376ac473aaf9bcb6bb429449db775a7948c6"
pip install -e ".[dev,torch]"
openneuro-eeg-benchmark download --dataset-id ds004504 --output-root data
openneuro-eeg-benchmark download --dataset-id ds003969 --output-root data
openneuro-eeg-benchmark download --dataset-id ds006110 --output-root data
openneuro-eeg-benchmark run-all --data-root data --results-dir results
openneuro-eeg-benchmark plot-results --results-dir results --output-dir docs/assets --dpi 300
python scripts/verify_cli_audits.py
```

[results/cli_audit_verification.json](results/cli_audit_verification.json) records exit `0` on all clean grouped splits and `ds003969` within-subject temporal (with explicit `--allow-*-overlap` flags, `status="warn"`), and exit `2` on random splits (`10,285` / `2,795` / `3,854` fold-0 overlaps) plus `ds003969` temporal `audit-overlap` (`31` overlaps).

## Citation & Links

- **Zenodo Concept DOI:** [10.5281/zenodo.25823360](https://doi.org/10.5281/zenodo.25823360) (`v0.1.0` Version DOI: [10.5281/zenodo.25823361](https://doi.org/10.5281/zenodo.25823361); `CITATION.cff` tracks archived `v0.1.0`, while `0.1.1` is unreleased on `main`).
- [docs/REFERENCES.md](docs/REFERENCES.md) · [CHANGELOG.md](CHANGELOG.md) · [CITATION.cff](CITATION.cff) · [docs/ai_disclosure.md](docs/ai_disclosure.md) · [MIT License](LICENSE).
