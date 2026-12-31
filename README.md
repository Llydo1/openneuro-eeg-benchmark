# openneuro-eeg-benchmark

[![CI](https://github.com/Llydo1/openneuro-eeg-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Llydo1/openneuro-eeg-benchmark/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25823360.svg)](https://doi.org/10.5281/zenodo.25823360)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**`v0.1.0`** — Cross-dataset benchmark evaluating split leakage inflation, temporal guard-band behavior, subject-macro calibration drift, EMG/reference shortcut reliance, and same-hardware versus cross-dataset out-of-distribution (OOD) detection across three public `CC0` OpenNeuro human EEG datasets (**116 participants**, **54,277 epochs**) using [`eeg-leakguard`](https://github.com/Llydo1/eeg-leakguard) as the single auditing backend.

![openneuro-eeg-benchmark overview across ds004504, ds003969, and ds006110](docs/assets/benchmark_overview.png)

## Key Empirical Findings

1. **Leakage inflates scores by +16.4 to +41.7 pp and inverts model rankings.** On `ds004504` 3-class dementia classification (`N=88` subjects, `33,006` epochs), `random_epoch` splitting (`eeg-leakguard` `exit_code=2`) puts `CompactEEGNet` (`92.18%`) and `SpectrogramCNN` (`89.08%`) clearly ahead of `LogCovTangentLogReg` (`85.66%`) and `BandPowerLogReg` (`84.60%`). Under clean `groupkfold_5` subject-grouped splits (`exit_code=0`), rankings invert: `BandPowerLogReg` (`54.74%`) and `LogCovTangentLogReg` (`53.65%`) outperform `CompactEEGNet` (`50.09%`) and `SpectrogramCNN` (`47.96%`). On `ds003969` (`N=16`, `8,906` epochs), all four models collapse from `78.65%–90.66%` to chance (`49.54%–51.88%`).
2. **Pooled ECE hides per-subject miscalibration, and global temperature scaling (`T*`) harms ~39%–60% of subjects.** On `ds004504` 3-class `groupkfold_5`, pooled ECE understates subject-macro ECE for every model (for `CompactEEGNet`, `0.142` pooled vs `0.298` subject-macro). On `AD vs CN` (`N=65`), validation-fitted global `T*` **worsens subject-macro ECE on all four models** (`0.153 → 0.163`, `0.169 → 0.184`, `0.159 → 0.178`, `0.202 → 0.239`) and increases NLL on `52.4%–59.8%` of held-out subjects.
3. **Cortical `1–30 Hz` activity drives `ds004504` decoding, not `30–45 Hz` muscle power.** Under fixed-mask ablations (`groupkfold_5`, `BandPowerLogReg`), removing `30–45 Hz` (`low_emg_1_30hz`) preserves balanced accuracy (`55.05%` vs `54.74%` 3-class; `76.79%` vs `78.31%` `AD vs CN`), while restricting strictly to `30–45 Hz` (`emg_only_30_45hz`) drops performance to `40.45%` (3-class) and `55.53%` (`AD vs CN`). Dropping common average referencing (`no_car_1_45hz`) lowers `BandPowerLogReg` by `3.33 pp` (3-class) and `2.83 pp` (`AD vs CN`).
4. **OOD detection succeeds for state shifts and cross-hardware shifts, but fails for clinical `FTD` on the same scanner.** On `log_bandpower` embeddings (15 seed-folds), regularized Mahalanobis (`Ledoit-Wolf`) fails on same-hardware clinical OOD (`ds004504` `AD+CN → FTD`: `0.559` AUROC; `log_cov_tangent`: `0.494`), distinguishes eyes-open `video` (`0.892`) and post-psilocybin `ses-02` resting state (`0.803`) from eyes-closed `ses-01` resting state on `ds006110` (`N=11` ID subjects, held-out test subjects only), stays at chance for `first_music` (`0.501`) and `guided_meditation` (`0.496`), and separates cross-dataset hardware shifts (`ds004504 → ds003969`: `0.861`; `ds004504 → ds006110`: `0.679`). Unit-norm kNN (`knn_l2_norm`) degrades below chance (`0.395–0.477`) in both same-hardware regimes.

## Datasets (`CC0`, OpenNeuro)

All recordings are public `CC0` OpenNeuro datasets downloaded locally (EEG-only for `ds006110`) and verified by SHA-256 checksums in [`docs/download_manifest.json`](docs/download_manifest.json). Common preprocessing: BIDS sidecar metadata inspection, 19 canonical 10-20 channels, `1–45 Hz` band-pass, notch filtering from sidecar `PowerLineFrequency`, common average reference (CAR), anti-aliased resampling to `128 Hz`, `4.0 s` windows with `2.0 s` overlap, and `250 µV` peak-to-peak rejection.

| Dataset | Version / DOI | License | Subjects | Recordings (Kept / Input) | Epochs (Raw / Rejected / Kept) | Task(s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `ds004504` | `v1.0.9` · [`10.18112/openneuro.ds004504.v1.0.9`](https://doi.org/10.18112/openneuro.ds004504.v1.0.9) | `CC0` | 88 (65 `AD+CN`, 23 `FTD`) | 88 / 88 | 35,166 / 2,160 / 33,006 (`AD+CN`: 25,439) | 3-class (`AD`/`FTD`/`CN`), binary (`AD vs CN`), clinical OOD |
| `ds003969` | `v1.0.0` · [`10.18112/openneuro.ds003969.v1.0.0`](https://doi.org/10.18112/openneuro.ds003969.v1.0.0) | `CC0` | 16 (10 `htr`, 6 `ctr`) | 32 / 32 | 9,760 / 854 / 8,906 | `med1breath` vs `think1`, temporal guard-band |
| `ds006110` | `v1.2.2` · [`10.18112/openneuro.ds006110.v1.2.2`](https://doi.org/10.18112/openneuro.ds006110.v1.2.2) | `CC0` | 12 (`sub-PC001..PC012`) | 92 / 95 (3 dropped) | 13,157 / 792 / 12,365 | 4-class task, `ses-01` vs `ses-02` shift, cognitive OOD |

*Total:* **116 participants**, **54,277 clean epochs** (after dropping 3 corrupted/incomplete `ds006110` recordings). In `ds006110`, `sub-PC001` has no retained `ses-01` `resting_state` epochs after QC, so Regime 2 uses `N=11` ID subjects (`1,621` epochs).

## Headline Results

All classification metrics report **mean ± SD across 3 fixed seeds `(42, 123, 2026)`**. Leakage gaps report **subject-cluster paired bootstrap 95% CIs** (`2,000` resamples over subjects, `ddof=1`). Source files: [`results/ds004504_benchmark.json`](results/ds004504_benchmark.json), [`results/ds003969_benchmark.json`](results/ds003969_benchmark.json), [`results/ds006110_ood_benchmark.json`](results/ds006110_ood_benchmark.json), and [`results/summary.json`](results/summary.json).

### `ds004504` — 3-Class (`AD`/`FTD`/`CN`, `N=88` subjects, `33,006` epochs)

| Model | `random_epoch` Bal. Acc. (%) | `groupkfold_5` Bal. Acc. (%) | `groupkfold_5` Macro-F1 (%) | `groupkfold_5` ROC-AUC | Leakage Gap [95% CI] | Pooled ECE (`raw → T*`) | Subj-Macro ECE (`raw → T*`) | % Subj Worsened by `T*` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BandPowerLogReg` | 84.60 ± 0.07 | 54.74 ± 0.71 | 54.48 ± 0.63 | 0.733 ± 0.004 | +28.2 pp [23.9, 32.6] | 0.269 → 0.065 | 0.298 → 0.252 | 40.7% |
| `LogCovTangentLogReg` | 85.66 ± 0.08 | 53.65 ± 0.67 | 53.39 ± 0.59 | 0.720 ± 0.003 | +30.3 pp [25.9, 35.0] | 0.293 → 0.057 | 0.309 → 0.252 | 39.0% |
| `CompactEEGNet` | 92.18 ± 0.55 | 50.09 ± 3.92 | 50.00 ± 3.52 | 0.713 ± 0.024 | +41.7 pp [36.3, 46.9] | 0.142 → 0.114 | 0.298 → 0.299 | 51.7% |
| `SpectrogramCNN` | 89.08 ± 0.77 | 47.96 ± 2.82 | 47.85 ± 2.95 | 0.674 ± 0.029 | +39.9 pp [34.4, 45.5] | 0.219 → 0.101 | 0.333 → 0.322 | 48.3% |

### `ds004504` — Binary (`AD vs CN`, `N=65` subjects, `25,439` epochs)

| Model | `random_epoch` Bal. Acc. (%) | `groupkfold_5` Bal. Acc. (%) | `groupkfold_5` Macro-F1 (%) | `groupkfold_5` ROC-AUC | Leakage Gap [95% CI] | Pooled ECE (`raw → T*`) | Subj-Macro ECE (`raw → T*`) | % Subj Worsened by `T*` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BandPowerLogReg` | 94.12 ± 0.02 | 78.31 ± 0.90 | 78.08 ± 0.92 | 0.866 ± 0.014 | +16.4 pp [11.8, 21.2] | 0.135 → 0.060 | 0.153 → 0.163 | 57.2% |
| `LogCovTangentLogReg` | 93.31 ± 0.07 | 75.53 ± 3.48 | 75.42 ± 3.42 | 0.827 ± 0.039 | +17.7 pp [13.7, 22.0] | 0.153 → 0.113 | 0.169 → 0.184 | 52.4% |
| `CompactEEGNet` | 97.79 ± 0.13 | 77.49 ± 1.50 | 77.42 ± 1.37 | 0.849 ± 0.007 | +19.8 pp [14.3, 25.0] | 0.072 → 0.104 | 0.159 → 0.178 | 59.8% |
| `SpectrogramCNN` | 95.47 ± 0.14 | 71.27 ± 1.44 | 71.29 ± 1.47 | 0.812 ± 0.011 | +23.0 pp [16.3, 29.7] | 0.136 → 0.118 | 0.202 → 0.239 | 57.1% |

### `ds003969` — Meditation vs Thinking (`N=16` subjects, `8,906` epochs)

| Model | `random_epoch` Bal. Acc. (%) | `groupkfold_5` Bal. Acc. (%) | `groupkfold_5` Macro-F1 (%) | `groupkfold_5` ROC-AUC | Leakage Gap [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BandPowerLogReg` | 81.10 ± 0.08 | 49.54 ± 3.80 | 48.94 ± 3.35 | 0.488 ± 0.029 | +29.2 pp [25.2, 32.7] |
| `LogCovTangentLogReg` | 78.65 ± 0.27 | 50.37 ± 0.96 | 50.01 ± 0.56 | 0.512 ± 0.010 | +27.8 pp [24.5, 30.9] |
| `CompactEEGNet` | 90.66 ± 0.68 | 50.58 ± 3.21 | 50.52 ± 3.20 | 0.494 ± 0.033 | +40.7 pp [33.9, 47.1] |
| `SpectrogramCNN` | 82.78 ± 0.76 | 51.88 ± 2.45 | 50.05 ± 3.05 | 0.556 ± 0.012 | +31.8 pp [24.5, 40.3] |

### `ds006110` — Decoding & 3-Regime Real-EEG OOD Detection

Under clean `groupkfold_5`, 4-class task decoding achieves `41.75 ± 0.84%` (`BandPowerLogReg`, ROC-AUC `0.683`) and `41.49 ± 0.40%` (`LogCovTangentLogReg`, ROC-AUC `0.662`; chance `25%`). Task-matched `resting_state` session decoding (`ses-01` baseline vs `ses-02` post-psilocybin) reaches `63.62 ± 2.96%` (`BandPowerLogReg`) and `71.44 ± 3.61%` (`LogCovTangentLogReg`).

OOD scores use `higher_is_ood` direction across 15 seed-folds (`log_bandpower` features; `±1 SD` across folds):

| Regime | Comparison (ID → OOD) | Subjects (ID / OOD) | Epochs (ID / OOD) | Mahalanobis (Ledoit-Wolf) AUROC | `kNN (raw L2)` AUROC | `kNN (unit-norm)` AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **R1: Clinical (same HW)** | `ds004504` `AD+CN` → `FTD` | 65 / 23 | 25,439 / 7,567 | 0.559 ± 0.066 | 0.592 ± 0.065 | 0.451 ± 0.052 |
| **R2: Cognitive (same HW)** | `ds006110` `rest ses-01` → `video ses-01` | 11 / 10 | 1,621 / 1,236 | 0.892 ± 0.079 | 0.876 ± 0.084 | 0.395 ± 0.156 |
| **R2: Cognitive (same HW)** | `ds006110` `rest ses-01` → `rest ses-02` (psilocybin) | 11 / 9 | 1,621 / 1,272 | 0.803 ± 0.164 | 0.674 ± 0.168 | 0.429 ± 0.247 |
| **R2: Cognitive (same HW)** | `ds006110` `rest ses-01` → `first_music ses-01` | 11 / 11 | 1,621 / 1,809 | 0.501 ± 0.089 | 0.539 ± 0.081 | 0.450 ± 0.084 |
| **R2: Cognitive (same HW)** | `ds006110` `rest ses-01` → `guided_meditation ses-01` | 11 / 11 | 1,621 / 1,625 | 0.496 ± 0.072 | 0.501 ± 0.042 | 0.454 ± 0.070 |
| **R3: Cross-Dataset (HW shift)** | `ds004504` → `ds003969` | 88 / 16 | 33,006 / 8,906 | 0.861 ± 0.032 | 0.669 ± 0.053 | 0.665 ± 0.031 |
| **R3: Cross-Dataset (HW shift)** | `ds004504` → `ds006110` | 88 / 12 | 33,006 / 12,365 | 0.679 ± 0.041 | 0.635 ± 0.049 | 0.636 ± 0.034 |

*Note:* Regime 2 evaluates OOD epochs strictly on each fold's held-out test subjects (`ood_subjects ∩ train_subjects == ∅`). On raw Volt spatial energies in Regime 3, Mahalanobis reaches `0.719` (`ds004504 → ds003969`) and `0.653` (`ds004504 → ds006110`). On `ds004504` `AD+CN → FTD` with `log_cov_tangent` features (Helmert CAR basis), Mahalanobis is `0.494 ± 0.050`.

## Temporal Guard-Band & Confound Control (`ds003969`)

![ds003969 temporal guard-band sensitivity curve and confound breakdown](docs/assets/ds003969_temporal_guard_band.png)

For within-subject temporal evaluation (`60/40` split, `BandPowerLogReg`, `seed=42`), slicing raw recording segments **before** zero-phase FIR/notch filtering (`separate_segment`) produces **0 boundary-proximal violating pairs at `0 s`** and stays flat from `0 s` to `30 s` (`80.07%` on `3,462` windows → `80.03%` on `3,030` windows; `3,378` boundary-proximal pairs within `30 s`). Naive full-recording filtering introduces `31` overlapping pairs at `0 s` and drops across the sweep (`75.76%` on `3,544` windows → `75.19%` on `3,096` windows). Under clean cross-subject `groupkfold_5`, subject-level accuracy remains near chance across both meditation experience groups (`htr`, `N=10`: `46.7% ± 16.7%`; `ctr`, `N=6`: `54.9% ± 11.0%`) and first-session order (`meditation`, `N=8`: `54.8% ± 11.6%`; `thinking`, `N=8`: `44.8% ± 17.1%`).

## Quickstart & Reproducibility

**Pinned auditing backend:** `eeg-leakguard v0.1.0` (commit `213d747b87233627815467f66e9770db85862b53`).  
**Repository version:** `v0.1.0` (matching [`pyproject.toml`](pyproject.toml) and [`CITATION.cff`](CITATION.cff)).

```bash
pip install -e ".[dev,torch]"

# 1. Download public CC0 OpenNeuro data (EEG-only enforced for ds006110)
openneuro-eeg-benchmark download --dataset-id ds004504 --output-root data
openneuro-eeg-benchmark download --dataset-id ds003969 --output-root data
openneuro-eeg-benchmark download --dataset-id ds006110 --output-root data

# 2. Run all three benchmarks across seeds (42, 123, 2026)
openneuro-eeg-benchmark run-all --data-root data --results-dir results

# 3. Regenerate both figures directly from saved JSON outputs
openneuro-eeg-benchmark plot-results --results-dir results --output-dir docs/assets --dpi 300

# 4. Decompress ds004504 epoch metadata CSV if needed for CLI auditing
gzip -dk results/ds004504_epochs_meta.csv.gz
eeg-leakguard audit-splits --input results/ds004504_epochs_meta.csv
```

Verification logs from running the `eeg-leakguard` CLI directly on exported real metadata CSVs are recorded in [`results/cli_audit_verification.json`](results/cli_audit_verification.json) (clean subject-grouped splits exit `0`, leaked random-epoch splits exit `2`). To keep every tracked artifact under `1 MB`, `results/ds004504_epochs_meta.csv` is stored compressed as `results/ds004504_epochs_meta.csv.gz` (`gzip -d` restores the `33,006`-row CSV).

## Limitations

- **Compact CPU neural baselines:** `CompactEEGNet` and `SpectrogramCNN` use lightweight CPU-trainable configurations rather than large pretrained EEG foundation models; deeper architectures may change absolute scores under clean splits.
- **Small cohort sizes on `ds003969` and `ds006110`:** With `N=16` (`ds003969`) and `N=12` (`ds006110`, `N=11` with `ses-01` resting state), cross-subject variance and OOD standard deviations across folds are wide.
- **Basic artifact rejection:** Automated preprocessing applies band-pass/notch filtering, CAR, and a `250 µV` peak-to-peak rejection threshold without manual or automated ICA/ASR ocular-muscle decomposition.
- **Raw recordings excluded:** Public `CC0` EEG binaries (`~9.4 GB`) are gitignored and must be downloaded from OpenNeuro; checksum provenance is tracked in [`docs/download_manifest.json`](docs/download_manifest.json).
- **Single-seed temporal guard-band sweep:** The `ds003969` within-subject temporal split and guard-band sensitivity curve are evaluated on `seed=42`.

## Citation & Links

- **Zenodo Concept DOI** (always resolves to latest release): [`10.5281/zenodo.25823360`](https://doi.org/10.5281/zenodo.25823360)
- **`v0.1.0` Version DOI**: [`10.5281/zenodo.25823361`](https://doi.org/10.5281/zenodo.25823361)
- Dataset and method citations (DOIs verified against BIDS `dataset_description.json`, Crossref, OpenNeuro, publisher, and arXiv records): [`docs/REFERENCES.md`](docs/REFERENCES.md)
- Software citation metadata: [`CITATION.cff`](CITATION.cff)
- AI assistance disclosure: [`docs/ai_disclosure.md`](docs/ai_disclosure.md)
- Auditing library and CLI: [`Llydo1/eeg-leakguard`](https://github.com/Llydo1/eeg-leakguard)
- License: [`MIT`](LICENSE)
