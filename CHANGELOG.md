# Changelog

All notable changes to `openneuro-eeg-benchmark` are documented in this file.

## [0.1.1] - Unreleased (on main)

### Fixed
- `ds006110` event parser (`parse_ds006110_task_intervals`): skip aborted restart lead-ins and interleaved aborted transitions (when another task marker fires within 15 s of `onset_a` or the interleaved span is below 180 s), and enforce non-overlapping chronological segments. Recovers `sub-PC006_ses-01`'s full `300.05 s` `Video` block (`149` epochs) while rejecting `sub-PC001_ses-01`'s `69.14 s` `Resting_state` span (`33` epochs, `Guided_meditation` trigger at `+1.15 s`), yielding `94` sliced segments (`91` kept, `12,439` clean epochs; `54,351` total across 116 participants).
- `ds004504` sex-balanced demographic control: switched `sex_balanced_subject_subsample` to even per-sex counts with joint `(y, sex)` 2-fold stratification to remove modulo fold bias (`DemographicsOnlyLogReg`: `49.43 ± 6.89%` on `N = 44` AD vs CN, `34.90 ± 5.45%` on `N = 60` 3-class). Set `subject_level_summary: null` on cached DL calibration entries where OOF logits were not retained.
- `compute_subject_majority_metrics`: return `applicable=False` with `None` metrics whenever any subject carries multiple true labels (`ds003969`, `ds006110`), and filter `preds >= 0` in `_sex_stratified_metrics`.
- `ds003969` matched-window temporal ablation: replaced the mismatched comparison with a 3-seed matched-window ablation (`full_recording_filter` vs `separate_segment_filter` at `2.0 s`-aligned cuts with intersected PTP masks; `31/32` recordings), keeping `window_before_split_60_40` (`31` overlaps, `exit_code=2`) separate.
- `eval/metrics.py` & `eval/runner.py`: retained `effective_tpr_at_threshold` from `eeg-leakguard 0.2.1`, saved `per_subject_accuracies` in `_stratified_accuracy_breakdown`, added `subject_level_p_gt_n_ood` and `inter_session_day_gaps` to `run_all_benchmarks`, pinned `eeg-leakguard` at `9d1a376ac473aaf9bcb6bb429449db775a7948c6`, and kept `CITATION.cff` locked to archived Zenodo `v0.1.0`.
- `scripts/verify_cli_audits.py`: added `.csv.gz` fallback, sub-module finding collection, explicit `--allow-subject-overlap --allow-session-overlap --allow-block-overlap` for `ds003969` within-subject temporal checks, compact overlap summaries (omitting raw `overlap_pairs`), 60 s subprocess timeouts, and exit-code assertions.
- `eval/plots.py`: widened Panel D `xlim` to `0.08`, added `→6110` / `→6110r` to the `p > N` subtitle, clarified Panel C `LogCovTangent` legend, updated `ds003969` Panel A markers and balanced/raw accuracy note, and added jittered individual participant dots (`N = 16`) to Panel B.

### Added
- `extract_ds006110_inter_session_day_gaps` recording `ses-02 - ses-01` EEG timestamp gaps from `*_scans.tsv` (`n = 8/12`, median `14.96` days, `-11.82` at `sub-PC010` to `69.81` at `sub-PC004`).
- `loso_pooled_oof` in `run_subject_level_p_gt_n_ood` when `n_id_subjects <= 20` (`scale_note: cross_fold_loso_scores`) and eyes-closed `ds004504_id_vs_ds006110_ses01_rest_ood` subject-level control (`0.674` vs `0.527` mixed).
- `docs/REFERENCES.md` entries for Log-Euclidean/SPD covariance, aperiodic `1/f`, Welch PSD, and core scientific libraries.

### Removed
- One-off `scripts/update_*_v011.py` patch scripts after refreshing all `results/*.json` artifacts.

## 0.1.0 — 2026-12-30

### Added
- Initial 116-subject public `CC0` OpenNeuro benchmark (`ds004504`, `ds003969`, `ds006110`) with `eeg-leakguard` backend, SHA-256 download manifest, 3-seed evaluation, shortcut ablations, and overview figures.
