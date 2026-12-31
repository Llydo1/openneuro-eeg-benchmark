"""End-to-end real OpenNeuro benchmark runners with eeg-leakguard audits."""

from __future__ import annotations

import csv
import gc
import json
import subprocess
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import eeg_leakguard
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from openneuro_eeg_benchmark.data.bids_loader import (
    LoadedCohort,
    extract_ds006110_inter_session_day_gaps,
    load_bids_dataset,
)
from openneuro_eeg_benchmark.eval.analyses import (
    CETERIS_PARIBUS_GUARD_BANDS_SEC,
    compute_subject_majority_metrics,
    run_ceteris_paribus_temporal_ablation,
    run_demographic_confound_check,
    run_subject_level_p_gt_n_ood,
)
from openneuro_eeg_benchmark.eval.metrics import (
    compute_classification_metrics,
    run_calibration_audit,
    run_ood_audit_suite,
    subject_cluster_paired_bootstrap_ci,
    summarize_across_seeds,
)
from openneuro_eeg_benchmark.eval.parallel import (
    TORCH_MODEL_NAMES,
    resolve_fold_workers,
    run_torch_folds_parallel,
    subset_ds004504_ad_vs_cn,
)
from openneuro_eeg_benchmark.features.preprocess import (
    EpochedCohort,
    assemble_epoched_cohort,
    extract_emg_only_bandpower,
    extract_log_bandpower,
    extract_log_cov_tangent,
    extract_raw_volt_spatial_energies,
    extract_spectrograms,
)
from openneuro_eeg_benchmark.models.baselines import (
    fit_predict_eegnet_torch,
    fit_predict_logreg,
    fit_predict_spec_cnn_with_occlusion,
)
from openneuro_eeg_benchmark.splits.protocols import (
    DEFAULT_GUARD_BANDS_SEC,
    audit_cv_protocol,
    audit_temporal_protocol,
    make_random_epoch_cv,
    make_subject_group_cv,
    make_within_subject_temporal_split,
)

DEFAULT_SEEDS: tuple[int, ...] = (42, 123, 2026)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(path)


_CHECKPOINT_VERSION = 1


def _model_checkpoint_stem(task_mode: str, proto: str, seed: int, model_name: str) -> str:
    return f"ds004504_{task_mode}_{proto}_s{seed}_{model_name}"


def _task_complete_path(cache_dir: Path, task_mode: str) -> Path:
    return cache_dir / f"ds004504_{task_mode}_complete.json"


def _save_model_checkpoint(
    cache_dir: Path,
    stem: str,
    *,
    n_samples: int,
    n_subjects: int,
    seeds: Sequence[int],
    res: dict[str, Any],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"{stem}.npz"
    npz_tmp = cache_dir / f"{stem}.npz.tmp"
    with npz_tmp.open("wb") as fh:
        np.savez_compressed(
            fh,
            oof_preds=np.asarray(res["_oof_preds"]),
            valid_mask=np.asarray(res["_valid_mask"], dtype=bool),
        )
    npz_tmp.replace(npz_path)

    json_path = cache_dir / f"{stem}.json"
    _write_json(
        json_path,
        {
            "cache_version": _CHECKPOINT_VERSION,
            "n_samples": int(n_samples),
            "n_subjects": int(n_subjects),
            "seeds": [int(s) for s in seeds],
            "result": _strip_private_keys(res),
        },
    )


def _load_model_checkpoint(
    cache_dir: Path,
    stem: str,
    *,
    n_samples: int,
    n_subjects: int,
    seeds: Sequence[int],
) -> dict[str, Any] | None:
    json_path = cache_dir / f"{stem}.json"
    npz_path = cache_dir / f"{stem}.npz"
    if not json_path.is_file() or not npz_path.is_file():
        return None
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        if (
            meta.get("cache_version") != _CHECKPOINT_VERSION
            or meta.get("n_samples") != int(n_samples)
            or meta.get("n_subjects") != int(n_subjects)
            or meta.get("seeds") != [int(s) for s in seeds]
            or not isinstance(meta.get("result"), dict)
        ):
            return None
        with np.load(npz_path) as data:
            oof_preds = np.asarray(data["oof_preds"])
            valid_mask = np.asarray(data["valid_mask"], dtype=bool)
        if oof_preds.shape != (n_samples,) or valid_mask.shape != (n_samples,):
            return None
    except Exception:
        return None

    loaded = dict(meta["result"])
    loaded["_oof_preds"] = oof_preds
    loaded["_valid_mask"] = valid_mask
    return loaded


def _save_task_complete_checkpoint(
    cache_dir: Path,
    task_mode: str,
    *,
    n_samples: int,
    n_subjects: int,
    seeds: Sequence[int],
    include_dl: bool,
    include_ablation: bool,
    model_names: Sequence[str],
    task_result: dict[str, Any],
) -> None:
    _write_json(
        _task_complete_path(cache_dir, task_mode),
        {
            "cache_version": _CHECKPOINT_VERSION,
            "task_mode": task_mode,
            "n_samples": int(n_samples),
            "n_subjects": int(n_subjects),
            "seeds": [int(s) for s in seeds],
            "include_dl": bool(include_dl),
            "include_ablation": bool(include_ablation),
            "model_names": list(model_names),
            "task_result": _strip_private_keys(task_result),
        },
    )


def _load_task_complete_checkpoint(
    cache_dir: Path,
    task_mode: str,
    *,
    n_samples: int,
    n_subjects: int,
    seeds: Sequence[int],
    include_dl: bool,
    include_ablation: bool,
    model_names: Sequence[str],
) -> dict[str, Any] | None:
    path = _task_complete_path(cache_dir, task_mode)
    if not path.is_file():
        return None
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
        if (
            meta.get("cache_version") != _CHECKPOINT_VERSION
            or meta.get("task_mode") != task_mode
            or meta.get("n_samples") != int(n_samples)
            or meta.get("n_subjects") != int(n_subjects)
            or meta.get("seeds") != [int(s) for s in seeds]
            or meta.get("include_dl") != bool(include_dl)
            or meta.get("include_ablation") != bool(include_ablation)
            or meta.get("model_names") != list(model_names)
            or not isinstance(meta.get("task_result"), dict)
        ):
            return None
        loaded = dict(meta["task_result"])
        if isinstance(loaded.get("class_names"), dict):
            loaded["class_names"] = {
                int(k) if str(k).isdigit() else k: v
                for k, v in loaded["class_names"].items()
            }
        return loaded
    except Exception:
        return None


def _eeg_leakguard_provenance() -> dict[str, Any]:
    """Record exact eeg-leakguard version and git commit SHA for cross-repo reproducibility."""
    version = str(getattr(eeg_leakguard, "__version__", "unknown"))
    git_sha: str | None = None
    pkg_file = getattr(eeg_leakguard, "__file__", None)
    if pkg_file:
        pkg_dir = Path(pkg_file).resolve().parent
        proc = subprocess.run(
            ["git", "-C", str(pkg_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_sha = proc.stdout.strip()
    return {"version": version, "git_sha": git_sha}


def _log_progress(stage: str, start_t: float | None = None) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    suffix = f" ({time.perf_counter() - start_t:.1f}s)" if start_t is not None else ""
    print(f"[{ts} UTC] {stage}{suffix}", flush=True)


def _cohort_provenance(cohort: LoadedCohort) -> dict[str, Any]:
    """Summarize dynamic DOI, acknowledgment, and QC channel/line-freq flags."""
    bad_ch_recs = sum(1 for r in cohort.qc_records if r.get("bad_status_channels"))
    flat_ch_recs = sum(1 for r in cohort.qc_records if r.get("flat_channels"))
    inferred_lf_recs = sum(1 for r in cohort.qc_records if r.get("line_freq_inferred"))
    flat_ch_names = sorted(
        {ch for r in cohort.qc_records for ch in (r.get("flat_channels") or [])}
    )
    bad_ch_names = sorted(
        {ch for r in cohort.qc_records for ch in (r.get("bad_status_channels") or [])}
    )
    return {
        "dataset_doi": cohort.dataset_doi,
        "how_to_acknowledge": cohort.how_to_acknowledge,
        "n_qc_records": len(cohort.qc_records),
        "n_recordings_with_bad_status_channels": bad_ch_recs,
        "bad_status_channel_names": bad_ch_names,
        "n_recordings_with_flat_channels": flat_ch_recs,
        "flat_channel_names": flat_ch_names,
        "n_recordings_line_freq_inferred": inferred_lf_recs,
    }


def _write_epoch_metadata_csv(
    path: Path,
    epoched: EpochedCohort,
    split_fold0: np.ndarray | None = None,
) -> dict[str, Any]:
    """Write full non-subsampled compact metadata CSV for direct eeg-leakguard CLI checks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(epoched.labels.shape[0])
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "subject", "session", "block", "start", "end", "label"])
        for i in range(n):
            sp = str(split_fold0[i]) if split_fold0 is not None else "all"
            writer.writerow(
                [
                    sp,
                    str(epoched.subjects[i]),
                    str(epoched.sessions[i]),
                    str(epoched.blocks[i]),
                    f"{float(epoched.starts[i]):.3f}",
                    f"{float(epoched.ends[i]):.3f}",
                    int(epoched.labels[i]),
                ]
            )
    return {
        "path": path.name,
        "n_rows": n,
        "subsampled": False,
        "size_bytes": path.stat().st_size,
    }


def _split_train_val_indices(
    train_idx: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    *,
    group_disjoint: bool,
    seed: int,
    val_frac: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    if len(train_idx) < 4:
        return train_idx, np.array([], dtype=np.int64)
    if group_disjoint:
        tr_subj = subjects[train_idx]
        if len(set(tr_subj.tolist())) >= 3:
            gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
            fit_rel, val_rel = next(gss.split(train_idx, y[train_idx], tr_subj))
            if len(set(y[train_idx[fit_rel]].tolist())) >= 2:
                return train_idx[fit_rel], train_idx[val_rel]
        return train_idx, np.array([], dtype=np.int64)

    y_tr = y[train_idx]
    _, counts = np.unique(y_tr, return_counts=True)
    if counts.size >= 2 and int(counts.min()) >= 2:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        fit_rel, val_rel = next(sss.split(train_idx, y_tr))
        return train_idx[fit_rel], train_idx[val_rel]
    return train_idx, np.array([], dtype=np.int64)


def _summarize_band_occlusion(records: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    ok_recs = [r for r in records if r and r.get("status") == "ok" and r.get("bands")]
    if not ok_recs:
        return None
    band_names = sorted({b for r in ok_recs for b in r["bands"]})
    out: dict[str, Any] = {}
    for b_name in band_names:
        rows = [
            {
                "delta_balanced_accuracy": r["bands"][b_name].get("delta_balanced_accuracy"),
                "delta_roc_auc": r["bands"][b_name].get("delta_roc_auc"),
            }
            for r in ok_recs
            if b_name in r["bands"]
        ]
        out[b_name] = summarize_across_seeds(rows)
    return {"method": "frequency_band_occlusion", "n_folds": len(ok_recs), "bands": out}


def _evaluate_cv_model(
    model_name: str,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    epoched: EpochedCohort,
    features: dict[str, Any],
    *,
    n_classes: int,
    group_disjoint: bool,
    seed: int,
    occlusion_h_freq: float | None = None,
    occlusion_n_channels: int = 19,
    occlusion_include_aperiodic: bool = True,
    fold_workers: int | None = None,
    torch_threads: int | None = None,
) -> dict[str, Any]:
    y = epoched.labels
    subjects = epoched.subjects
    n_samples = int(y.shape[0])

    oof_logits = np.full((n_samples, n_classes), np.nan, dtype=np.float64)
    oof_probs = np.full((n_samples, n_classes), np.nan, dtype=np.float64)
    oof_preds = np.full(n_samples, -1, dtype=np.int64)
    valid_mask = np.zeros(n_samples, dtype=bool)
    skipped_folds: list[int] = []

    fold_metrics: list[dict[str, Any]] = []
    fold_cal_audits: list[dict[str, Any]] = []
    occlusion_records: list[dict[str, Any]] = []

    def _record_fold_output(
        fold_i: int, val_idx: np.ndarray, te_idx: np.ndarray, out: dict[str, Any]
    ) -> None:
        if out.get("band_occlusion") is not None and model_name in (
            "BandPowerLogReg",
            "SpectrogramCNN",
        ):
            occlusion_records.append(out["band_occlusion"])

        if out["logits"].shape[1] != n_classes:
            # Handle degenerate fold where a class is missing from training fold.
            skipped_folds.append(int(fold_i))
            return

        oof_logits[te_idx] = out["logits"]
        oof_probs[te_idx] = out["probs"]
        oof_preds[te_idx] = out["preds"]
        valid_mask[te_idx] = True

        fold_metrics.append(
            compute_classification_metrics(
                y[te_idx], out["probs"], out["preds"], subjects=subjects[te_idx]
            )
        )

        # Subject-disjoint inner-val temperature scaling audit per fold (group-disjoint CV only).
        if group_disjoint and out.get("val_logits") is not None and len(val_idx) > 0:
            fold_cal = run_calibration_audit(
                y[te_idx],
                out["logits"],
                subjects[te_idx],
                val_logits=out["val_logits"],
                val_y_true=y[val_idx],
                val_subjects=subjects[val_idx],
            )
            fold_cal_audits.append(fold_cal)

    runnable_folds: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for fold_i, (tr_idx, te_idx) in enumerate(folds):
        fit_idx, val_idx = _split_train_val_indices(
            tr_idx, y, subjects, group_disjoint=group_disjoint, seed=seed + fold_i
        )
        if len(set(y[fit_idx].tolist())) < 2:
            skipped_folds.append(int(fold_i))
            continue
        runnable_folds.append((int(fold_i), fit_idx, val_idx, te_idx))

    n_workers = resolve_fold_workers(fold_workers)
    if n_workers > 1 and len(runnable_folds) > 1 and model_name in TORCH_MODEL_NAMES:
        par_results = run_torch_folds_parallel(
            model_name,
            runnable_folds,
            epoched,
            features,
            n_classes=n_classes,
            seed=seed,
            fold_workers=n_workers,
            torch_threads=torch_threads,
        )
        for fold_i, _fit_idx, val_idx, te_idx in runnable_folds:
            _record_fold_output(fold_i, val_idx, te_idx, par_results[fold_i])
    else:
        for fold_i, fit_idx, val_idx, te_idx in runnable_folds:
            if model_name == "BandPowerLogReg":
                X = features["log_bp"]
                out = fit_predict_logreg(
                    X[fit_idx],
                    y[fit_idx],
                    X[val_idx] if len(val_idx) else None,
                    X[te_idx],
                    y_test=y[te_idx],
                    occlusion_n_channels=occlusion_n_channels,
                    occlusion_h_freq=occlusion_h_freq,
                    occlusion_include_aperiodic=occlusion_include_aperiodic,
                    seed=seed,
                )
            elif model_name == "LogCovTangentLogReg":
                X = features["log_cov"]
                out = fit_predict_logreg(
                    X[fit_idx],
                    y[fit_idx],
                    X[val_idx] if len(val_idx) else None,
                    X[te_idx],
                    seed=seed,
                )
            elif model_name == "CustomFeatureLogReg":
                X = features["custom"]
                out = fit_predict_logreg(
                    X[fit_idx],
                    y[fit_idx],
                    X[val_idx] if len(val_idx) else None,
                    X[te_idx],
                    seed=seed,
                )
            elif model_name == "CompactEEGNet":
                out = fit_predict_eegnet_torch(
                    epoched.data_v[fit_idx],
                    y[fit_idx],
                    epoched.data_v[val_idx] if len(val_idx) else None,
                    y[val_idx] if len(val_idx) else None,
                    epoched.data_v[te_idx],
                    n_classes=n_classes,
                    seed=seed + fold_i,
                )
            elif model_name == "SpectrogramCNN":
                specs = features["specs"]
                freqs_hz = features["freqs_hz"]
                out = fit_predict_spec_cnn_with_occlusion(
                    specs[fit_idx],
                    y[fit_idx],
                    specs[val_idx] if len(val_idx) else None,
                    y[val_idx] if len(val_idx) else None,
                    specs[te_idx],
                    y[te_idx],
                    n_classes=n_classes,
                    freqs_hz=freqs_hz,
                    seed=seed + fold_i,
                )
            else:
                raise ValueError(f"Unknown model_name: {model_name!r}")

            _record_fold_output(fold_i, val_idx, te_idx, out)

    if not np.any(valid_mask):
        raise RuntimeError(
            f"All CV folds were skipped for model={model_name!r} (skipped={skipped_folds})."
        )

    overall = compute_classification_metrics(
        y[valid_mask],
        oof_probs[valid_mask],
        oof_preds[valid_mask],
        subjects=subjects[valid_mask],
    )
    maj = compute_subject_majority_metrics(
        y, subjects, oof_preds, valid_mask, n_classes=n_classes
    )
    overall["subject_majority_accuracy"] = maj["subject_majority_accuracy"]
    overall["subject_majority_balanced_accuracy"] = maj["subject_majority_balanced_accuracy"]
    overall["n_skipped_folds"] = len(skipped_folds)

    # Full out-of-fold calibration audit via eeg-leakguard across ALL valid OOF predictions.
    oof_calibration = run_calibration_audit(
        y[valid_mask],
        oof_logits[valid_mask],
        subjects[valid_mask],
    )
    if fold_cal_audits:
        ts_rows: list[dict[str, Any]] = []
        for fc in fold_cal_audits:
            ts = fc.get("temperature_scaling") or {}
            ts_rows.append(
                {
                    "temperature": ts.get("temperature"),
                    "test_ece_before": ts.get("test_ece_before"),
                    "test_ece_after": ts.get("test_ece_after"),
                    "test_subject_macro_ece_before": ts.get("test_subject_macro_ece_before"),
                    "test_subject_macro_ece_after": ts.get("test_subject_macro_ece_after"),
                    "test_nll_before": ts.get("test_nll_before"),
                    "test_nll_after": ts.get("test_nll_after"),
                    "test_subject_macro_nll_before": ts.get("test_subject_macro_nll_before"),
                    "test_subject_macro_nll_after": ts.get("test_subject_macro_nll_after"),
                    "test_subject_macro_brier_before": ts.get("test_subject_macro_brier_before"),
                    "test_subject_macro_brier_after": ts.get("test_subject_macro_brier_after"),
                    "frac_subjects_worsened_by_global_T": fc.get(
                        "frac_subjects_worsened_by_global_T"
                    ),
                }
            )
        oof_calibration["per_fold_temperature_scaling"] = summarize_across_seeds(ts_rows)
        oof_calibration["n_folds_temperature_scaled"] = len(fold_cal_audits)

    return {
        "metrics": overall,
        "fold_balanced_accuracies": [float(m["balanced_accuracy"]) for m in fold_metrics],
        "skipped_folds": skipped_folds,
        "calibration_oof": oof_calibration,
        "band_occlusion_summary": _summarize_band_occlusion(occlusion_records),
        "_oof_preds": oof_preds,
        "_valid_mask": valid_mask,
    }


def _extract_feature_bundle(
    epoched: EpochedCohort,
    *,
    h_freq: float,
    apply_car: bool,
    include_dl: bool,
) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "log_bp": extract_log_bandpower(
            epoched.data_v,
            sfreq=epoched.sfreq,
            h_freq=h_freq,
            channel_subset="all_19",
            include_aperiodic=True,
            include_relative=False,
        ),
        "log_cov": extract_log_cov_tangent(epoched.data_v, apply_car=apply_car),
    }
    if include_dl:
        specs, freqs_hz = extract_spectrograms(epoched.data_v, sfreq=epoched.sfreq, h_freq=h_freq)
        bundle["specs"] = specs
        bundle["freqs_hz"] = freqs_hz
    return bundle


def _stratified_accuracy_breakdown(
    y_true: np.ndarray,
    subjects: np.ndarray,
    strata: np.ndarray,
    seed_preds_list: Sequence[np.ndarray],
    seed_valid_list: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Compute subject-level accuracy breakdown stratified by a metadata column."""
    unique_strata = sorted({str(v) for v in strata.tolist() if str(v)})
    out: dict[str, Any] = {}
    for st in unique_strata:
        st_mask = strata == st
        st_subj = sorted(set(subjects[st_mask].tolist()))
        per_subj_accs: list[float] = []
        per_subj_map: dict[str, float] = {}
        for s in st_subj:
            sm = st_mask & (subjects == s)
            seed_accs = [
                float(np.mean(p[sm & vm] == y_true[sm & vm]))
                for p, vm in zip(seed_preds_list, seed_valid_list, strict=True)
                if np.any(sm & vm)
            ]
            if seed_accs:
                mean_acc = float(np.mean(seed_accs))
                per_subj_accs.append(mean_acc)
                per_subj_map[str(s)] = mean_acc
        out[st] = {
            "n_subjects": len(st_subj),
            "n_epochs": int(np.count_nonzero(st_mask)),
            "subject_acc_mean": float(np.mean(per_subj_accs)) if per_subj_accs else None,
            "subject_acc_std": (
                float(np.std(per_subj_accs, ddof=1)) if len(per_subj_accs) > 1 else 0.0
            ),
            "per_subject_accuracies": per_subj_map,
        }
    return out


def _run_fixed_mask_ablations(
    cohort: LoadedCohort,
    ep_full: EpochedCohort,
    feat_full: dict[str, Any],
    *,
    n_classes: int,
    seeds: Sequence[int],
    include_log_cov: bool = True,
) -> dict[str, Any]:
    """Run fixed-mask shortcut ablation suite using ``ep_full.kept_masks`` exclusively."""
    ablations: dict[str, Any] = {}

    def _eval_ablation(
        ep_ab: EpochedCohort,
        X_feat: np.ndarray,
        feature_key: str,
        *,
        h_freq_occ: float | None = None,
        n_ch_occ: int = 19,
        inc_ap_occ: bool = True,
        X_cov: np.ndarray | None = None,
    ) -> dict[str, Any]:
        bp_rows: list[dict[str, Any]] = []
        cov_rows: list[dict[str, Any]] = []
        occ_recs: list[dict[str, Any]] = []
        for seed in seeds:
            folds = make_subject_group_cv(ep_ab.subjects, ep_ab.labels, n_splits=5, seed=seed)
            res = _evaluate_cv_model(
                "BandPowerLogReg" if feature_key == "log_bp" else "CustomFeatureLogReg",
                folds,
                ep_ab,
                {feature_key: X_feat},
                n_classes=n_classes,
                group_disjoint=True,
                seed=seed,
                occlusion_h_freq=h_freq_occ,
                occlusion_n_channels=n_ch_occ,
                occlusion_include_aperiodic=inc_ap_occ,
            )
            bp_rows.append(res["metrics"])
            if res.get("band_occlusion_summary") is not None:
                occ_recs.append(res["band_occlusion_summary"])
            if X_cov is not None:
                rc = _evaluate_cv_model(
                    "LogCovTangentLogReg",
                    folds,
                    ep_ab,
                    {"log_cov": X_cov},
                    n_classes=n_classes,
                    group_disjoint=True,
                    seed=seed,
                )
                cov_rows.append(rc["metrics"])

        entry: dict[str, Any] = {
            "qc_summary": ep_ab.qc_summary,
            "BandPowerLogReg": summarize_across_seeds(bp_rows),
        }
        if cov_rows:
            entry["LogCovTangentLogReg"] = summarize_across_seeds(cov_rows)
        return entry

    # 1. full_1_45hz (baseline reference using exact ep_full mask).
    ablations["full_1_45hz"] = _eval_ablation(
        ep_full,
        feat_full["log_bp"],
        "log_bp",
        h_freq_occ=45.0,
        n_ch_occ=19,
        inc_ap_occ=True,
        X_cov=feat_full["log_cov"] if include_log_cov else None,
    )

    # 2. low_emg_1_30hz (reusing exact ep_full.kept_masks).
    ep_low = assemble_epoched_cohort(
        cohort, l_freq=1.0, h_freq=30.0, apply_car=True, fixed_keep_masks=ep_full.kept_masks
    )
    X_low = extract_log_bandpower(
        ep_low.data_v, sfreq=ep_low.sfreq, h_freq=30.0, include_aperiodic=True
    )
    X_low_cov = (
        extract_log_cov_tangent(ep_low.data_v, apply_car=True) if include_log_cov else None
    )
    ablations["low_emg_1_30hz"] = _eval_ablation(
        ep_low, X_low, "log_bp", h_freq_occ=30.0, n_ch_occ=19, inc_ap_occ=True, X_cov=X_low_cov
    )

    # 3. no_car_1_45hz (reusing exact ep_full.kept_masks; full-rank C=19 LogCov).
    ep_nocar = assemble_epoched_cohort(
        cohort, l_freq=1.0, h_freq=45.0, apply_car=False, fixed_keep_masks=ep_full.kept_masks
    )
    X_nocar = extract_log_bandpower(
        ep_nocar.data_v, sfreq=ep_nocar.sfreq, h_freq=45.0, include_aperiodic=True
    )
    X_nocar_cov = (
        extract_log_cov_tangent(ep_nocar.data_v, apply_car=False) if include_log_cov else None
    )
    ablations["no_car_1_45hz"] = _eval_ablation(
        ep_nocar,
        X_nocar,
        "log_bp",
        h_freq_occ=45.0,
        n_ch_occ=19,
        inc_ap_occ=True,
        X_cov=X_nocar_cov,
    )

    # 4. peripheral_only (Fp1,Fp2,F7,F8,T7,T8 — EMG/EOG-prone channels).
    X_periph = extract_log_bandpower(
        ep_full.data_v,
        sfreq=ep_full.sfreq,
        h_freq=45.0,
        channel_subset="peripheral_6",
        include_aperiodic=True,
    )
    ablations["peripheral_only"] = _eval_ablation(
        ep_full, X_periph, "log_bp", h_freq_occ=45.0, n_ch_occ=6, inc_ap_occ=True
    )

    # 5. central_posterior_only (C3,C4,Cz,P3,P4,Pz,O1,O2 — canonical cortical channels).
    X_cp = extract_log_bandpower(
        ep_full.data_v,
        sfreq=ep_full.sfreq,
        h_freq=45.0,
        channel_subset="central_posterior_8",
        include_aperiodic=True,
    )
    ablations["central_posterior_only"] = _eval_ablation(
        ep_full, X_cp, "log_bp", h_freq_occ=45.0, n_ch_occ=8, inc_ap_occ=True
    )

    # 6. emg_only_30_45hz negative control.
    X_emg = extract_emg_only_bandpower(
        ep_full.data_v, sfreq=ep_full.sfreq, f_lo=30.0, f_hi=45.0, channel_subset="all_19"
    )
    ablations["emg_only_30_45hz"] = _eval_ablation(ep_full, X_emg, "custom")

    return ablations


def _aggregate_ood_suites(suites: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not suites:
        return {}
    scorer_names = sorted({k for s in suites for k in s})
    out: dict[str, Any] = {}
    for sc in scorer_names:
        rows = [
            {
                "auroc": s[sc].get("auroc"),
                "auprc": s[sc].get("auprc"),
                "fpr_at_95_tpr": s[sc].get("fpr_at_95_tpr"),
                "effective_tpr_at_threshold": s[sc].get("effective_tpr_at_threshold"),
                "shrinkage_alpha": s[sc].get("shrinkage_alpha"),
                "n_train": s[sc].get("n_train"),
                "n_id_test": s[sc].get("n_id_test"),
                "n_ood_test": s[sc].get("n_ood_test"),
            }
            for s in suites
            if sc in s
        ]
        packed = summarize_across_seeds(rows)
        codes = sorted({c for s in suites if sc in s for c in s[sc].get("finding_codes", [])})
        packed["finding_codes_union"] = codes
        if sc in suites[0] and "feature_dim" in suites[0][sc]:
            packed["feature_dim"] = int(suites[0][sc]["feature_dim"])
        out[sc] = packed
    return out


def _strip_private_keys(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def _run_ds004504_task(
    data_root: str | Path,
    task_mode: str,
    *,
    seeds: Sequence[int],
    max_subjects: int | None,
    include_ablation: bool,
    include_dl: bool,
    fold_workers: int | None = None,
    preloaded: tuple[LoadedCohort, EpochedCohort, dict[str, Any]] | None = None,
    cache_dir: Path | None = None,
    use_cache: bool = False,
) -> dict[str, Any]:
    t_load = time.perf_counter()
    if preloaded is not None:
        cohort, ep_full, feat_full = preloaded
        _log_progress(
            f"ds004504/{task_mode}: reused preloaded cohort "
            f"({len(cohort.recordings)} recs, {int(ep_full.labels.shape[0])} epochs)",
            t_load,
        )
    else:
        cohort = load_bids_dataset(
            "ds004504", data_root, task_mode=task_mode, max_subjects=max_subjects
        )
        ep_full = assemble_epoched_cohort(cohort, l_freq=1.0, h_freq=45.0, apply_car=True)
        feat_full = _extract_feature_bundle(
            ep_full, h_freq=45.0, apply_car=True, include_dl=include_dl
        )
        _log_progress(
            f"ds004504/{task_mode}: loaded & extracted features "
            f"({len(cohort.recordings)} recs, {int(ep_full.labels.shape[0])} epochs)",
            t_load,
        )
    n_classes = len(cohort.class_names)
    n_samples = int(ep_full.labels.shape[0])
    n_subjects = len(set(ep_full.subjects.tolist()))
    n_workers = resolve_fold_workers(fold_workers)

    model_names = ["BandPowerLogReg", "LogCovTangentLogReg"]
    if include_dl:
        model_names.extend(["CompactEEGNet", "SpectrogramCNN"])

    fold0_split_arr = np.full(n_samples, "train", dtype="<U5")
    active_cache = cache_dir if (use_cache and cache_dir is not None) else None

    if active_cache is not None:
        cached_task = _load_task_complete_checkpoint(
            active_cache,
            task_mode,
            n_samples=n_samples,
            n_subjects=n_subjects,
            seeds=seeds,
            include_dl=include_dl,
            include_ablation=include_ablation,
            model_names=model_names,
        )
        if cached_task is not None:
            folds0 = make_subject_group_cv(
                ep_full.subjects, ep_full.labels, n_splits=5, seed=seeds[0]
            )
            if folds0:
                fold0_split_arr[folds0[0][1]] = "test"
            _log_progress(
                f"ds004504/{task_mode}: reloaded completed task checkpoint from {active_cache}",
                t_load,
            )
            cached_task["_cohort_ref"] = cohort
            cached_task["_epoched_ref"] = ep_full
            cached_task["_feat_ref"] = feat_full
            cached_task["_fold0_split"] = fold0_split_arr
            return cached_task

    protocol_results: dict[str, Any] = {}
    audit_logs: dict[str, Any] = {}
    oof_store: dict[str, dict[str, tuple[list[np.ndarray], list[np.ndarray]]]] = {
        proto: {m: ([], []) for m in model_names} for proto in ("random_epoch", "groupkfold_5")
    }

    for proto in ("random_epoch", "groupkfold_5"):
        per_model_seeds: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
        per_model_raw: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
        for seed in seeds:
            if proto == "random_epoch":
                folds = make_random_epoch_cv(
                    n_samples, ep_full.labels, n_splits=5, seed=seed
                )
                group_disjoint = False
            else:
                folds = make_subject_group_cv(
                    ep_full.subjects, ep_full.labels, n_splits=5, seed=seed
                )
                group_disjoint = True
                if seed == seeds[0] and folds:
                    fold0_split_arr[folds[0][1]] = "test"

            if seed == seeds[0]:
                audit_logs[proto] = audit_cv_protocol(
                    folds,
                    subjects=ep_full.subjects,
                    labels=ep_full.labels,
                    sessions=ep_full.sessions,
                    blocks=ep_full.blocks,
                    starts=ep_full.starts,
                    ends=ep_full.ends,
                    groups=ep_full.recording_groups,
                )

            for m_name in model_names:
                t_m = time.perf_counter()
                stem = _model_checkpoint_stem(task_mode, proto, int(seed), m_name)
                res = (
                    _load_model_checkpoint(
                        active_cache,
                        stem,
                        n_samples=n_samples,
                        n_subjects=n_subjects,
                        seeds=seeds,
                    )
                    if active_cache is not None
                    else None
                )
                if res is not None:
                    _log_progress(
                        f"{cohort.dataset_id}/{cohort.task_mode} {proto} seed={seed} {m_name}"
                        f" [cached]: bal_acc={res['metrics']['balanced_accuracy']:.4f}",
                        t_m,
                    )
                else:
                    res = _evaluate_cv_model(
                        m_name,
                        folds,
                        ep_full,
                        feat_full,
                        n_classes=n_classes,
                        group_disjoint=group_disjoint,
                        seed=seed,
                        occlusion_h_freq=45.0,
                        occlusion_n_channels=19,
                        occlusion_include_aperiodic=True,
                        fold_workers=n_workers,
                    )
                    if active_cache is not None:
                        _save_model_checkpoint(
                            active_cache,
                            stem,
                            n_samples=n_samples,
                            n_subjects=n_subjects,
                            seeds=seeds,
                            res=res,
                        )
                    worker_tag = (
                        f" [workers={n_workers}]"
                        if m_name in TORCH_MODEL_NAMES and n_workers > 1
                        else ""
                    )
                    _log_progress(
                        f"{cohort.dataset_id}/{cohort.task_mode} {proto} seed={seed} {m_name}"
                        f"{worker_tag}: bal_acc={res['metrics']['balanced_accuracy']:.4f}",
                        t_m,
                    )
                oof_store[proto][m_name][0].append(res["_oof_preds"])
                oof_store[proto][m_name][1].append(res["_valid_mask"])
                per_model_seeds[m_name].append(res["metrics"])
                per_model_raw[m_name].append(_strip_private_keys(res))

        protocol_results[proto] = {
            m_name: {
                "summary": summarize_across_seeds(per_model_seeds[m_name]),
                "per_seed": per_model_raw[m_name],
            }
            for m_name in model_names
        }

    # Subject-cluster paired bootstrap leakage gap over N independent subjects.
    leakage_gaps: dict[str, Any] = {}
    for m_name in model_names:
        rand_preds_list, rand_vm_list = oof_store["random_epoch"][m_name]
        grp_preds_list, grp_vm_list = oof_store["groupkfold_5"][m_name]
        common_mask = np.ones(n_samples, dtype=bool)
        for vm in rand_vm_list + grp_vm_list:
            common_mask &= vm
        if np.any(common_mask):
            preds_a = np.stack([p[common_mask] for p in rand_preds_list], axis=0)
            preds_b = np.stack([p[common_mask] for p in grp_preds_list], axis=0)
            leakage_gaps[m_name] = subject_cluster_paired_bootstrap_ci(
                ep_full.labels[common_mask],
                ep_full.subjects[common_mask],
                preds_a,
                preds_b,
                n_boot=2000,
                seed=seeds[0],
            )
        else:
            leakage_gaps[m_name] = {"mean_diff": None, "ci_low": None, "ci_high": None}

    ablations: dict[str, Any] = {}
    if include_ablation:
        t_ab = time.perf_counter()
        ablations = _run_fixed_mask_ablations(
            cohort, ep_full, feat_full, n_classes=n_classes, seeds=seeds, include_log_cov=True
        )
        _log_progress(f"ds004504/{task_mode}: completed {len(ablations)} ablations", t_ab)

    task_result = {
        "task_mode": task_mode,
        "class_names": cohort.class_names,
        "provenance": _cohort_provenance(cohort),
        "qc_summary": ep_full.qc_summary,
        "leakguard_audits": audit_logs,
        "protocols": protocol_results,
        "leakage_gap_subject_cluster_ci": leakage_gaps,
        "ablations": ablations,
        "demographic_confound_check": run_demographic_confound_check(
            cohort, ep_full, feat_full, seeds=seeds
        ),
    }
    if active_cache is not None:
        _save_task_complete_checkpoint(
            active_cache,
            task_mode,
            n_samples=n_samples,
            n_subjects=n_subjects,
            seeds=seeds,
            include_dl=include_dl,
            include_ablation=include_ablation,
            model_names=model_names,
            task_result=task_result,
        )

    task_result["_cohort_ref"] = cohort
    task_result["_epoched_ref"] = ep_full
    task_result["_feat_ref"] = feat_full
    task_result["_fold0_split"] = fold0_split_arr
    return task_result


def run_ds004504_benchmark(
    data_root: str | Path,
    results_dir: str | Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_subjects: int | None = None,
    include_ablation: bool = True,
    include_dl: bool = True,
    task_modes: Sequence[str] = ("3class", "ad_vs_cn"),
    fold_workers: int | None = None,
    resume: bool = True,
    checkpoint_dir: str | Path | None = None,
    use_cache: bool | None = None,
) -> dict[str, Any]:
    """Run real ds004504 AD/FTD/CN and AD-vs-CN benchmark with leakage & shortcut audits."""
    valid_modes = ("3class", "ad_vs_cn")
    modes = tuple(task_modes)
    if not modes or any(m not in valid_modes for m in modes):
        raise ValueError(f"task_modes must be a non-empty subset of {valid_modes}, got {modes!r}.")

    out_dir = Path(results_dir)
    cache_enabled = resume if use_cache is None else bool(use_cache)
    cache_dir = (
        Path(checkpoint_dir) if checkpoint_dir is not None else out_dir / ".bench_cache"
    ) if cache_enabled else None

    tasks_out: dict[str, Any] = {}
    csv_meta: dict[str, Any] = {}
    dataset_doi = ""
    how_to_ack = ""
    preloaded_3class: tuple[LoadedCohort, EpochedCohort, dict[str, Any]] | None = None

    for task_mode in modes:
        preloaded_arg: tuple[LoadedCohort, EpochedCohort, dict[str, Any]] | None = None
        if task_mode == "ad_vs_cn" and preloaded_3class is not None:
            preloaded_arg = subset_ds004504_ad_vs_cn(*preloaded_3class)

        task_res = _run_ds004504_task(
            data_root,
            task_mode,
            seeds=seeds,
            max_subjects=max_subjects,
            include_ablation=include_ablation,
            include_dl=include_dl,
            fold_workers=fold_workers,
            preloaded=preloaded_arg,
            cache_dir=cache_dir,
            use_cache=cache_enabled,
        )
        cohort_ref = task_res.pop("_cohort_ref")
        ep_ref = task_res.pop("_epoched_ref")
        feat_ref = task_res.pop("_feat_ref")
        fold0_sp = task_res.pop("_fold0_split")
        if task_mode == "3class" and "ad_vs_cn" in modes:
            preloaded_3class = (cohort_ref, ep_ref, feat_ref)
        if not dataset_doi:
            dataset_doi = task_res["provenance"]["dataset_doi"]
            how_to_ack = task_res["provenance"]["how_to_acknowledge"]
        if task_mode == "3class":
            csv_meta = _write_epoch_metadata_csv(
                out_dir / "ds004504_epochs_meta.csv", ep_ref, split_fold0=fold0_sp
            )
        tasks_out[task_mode] = task_res

    payload = {
        "dataset_id": "ds004504",
        "dataset_doi": dataset_doi,
        "how_to_acknowledge": how_to_ack,
        "data_source": "REAL_OPENNEURO:ds004504",
        "eeg_leakguard_provenance": _eeg_leakguard_provenance(),
        "seeds": list(seeds),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "metadata_csv": csv_meta,
        "tasks": tasks_out,
    }
    out_name = (
        f"ds004504_{modes[0]}_benchmark.json" if len(modes) == 1 else "ds004504_benchmark.json"
    )
    _write_json(out_dir / out_name, payload)
    return payload


def run_ds003969_benchmark(
    data_root: str | Path,
    results_dir: str | Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_subjects: int | None = None,
    include_ablation: bool = True,
    include_dl: bool = True,
    fold_workers: int | None = None,
) -> dict[str, Any]:
    """Run real ds003969 Meditation vs Thinking benchmark with confounds & guard-band curve."""
    out_dir = Path(results_dir)
    t_load = time.perf_counter()
    cohort = load_bids_dataset(
        "ds003969", data_root, task_mode="med_vs_think", max_subjects=max_subjects
    )
    ep_full = assemble_epoched_cohort(cohort, l_freq=1.0, h_freq=45.0, apply_car=True)
    feat_full = _extract_feature_bundle(ep_full, h_freq=45.0, apply_car=True, include_dl=include_dl)
    _log_progress(
        f"ds003969/med_vs_think: loaded & extracted features "
        f"({len(cohort.recordings)} recs, {int(ep_full.labels.shape[0])} epochs)",
        t_load,
    )
    n_classes = 2
    n_workers = resolve_fold_workers(fold_workers)

    model_names = ["BandPowerLogReg", "LogCovTangentLogReg"]
    if include_dl:
        model_names.extend(["CompactEEGNet", "SpectrogramCNN"])

    protocol_results: dict[str, Any] = {}
    audit_logs: dict[str, Any] = {}
    oof_store: dict[str, dict[str, tuple[list[np.ndarray], list[np.ndarray]]]] = {
        proto: {m: ([], []) for m in model_names} for proto in ("random_epoch", "groupkfold_5")
    }

    for proto in ("random_epoch", "groupkfold_5"):
        per_model_seeds: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
        per_model_raw: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
        for seed in seeds:
            if proto == "random_epoch":
                folds = make_random_epoch_cv(
                    ep_full.labels.shape[0], ep_full.labels, n_splits=5, seed=seed
                )
                group_disjoint = False
            else:
                folds = make_subject_group_cv(
                    ep_full.subjects, ep_full.labels, n_splits=5, seed=seed
                )
                group_disjoint = True

            if seed == seeds[0]:
                audit_logs[proto] = audit_cv_protocol(
                    folds,
                    subjects=ep_full.subjects,
                    labels=ep_full.labels,
                    sessions=ep_full.sessions,
                    blocks=ep_full.blocks,
                    starts=ep_full.starts,
                    ends=ep_full.ends,
                    groups=ep_full.recording_groups,
                )

            for m_name in model_names:
                t_m = time.perf_counter()
                res = _evaluate_cv_model(
                    m_name,
                    folds,
                    ep_full,
                    feat_full,
                    n_classes=n_classes,
                    group_disjoint=group_disjoint,
                    seed=seed,
                    occlusion_h_freq=45.0,
                    occlusion_n_channels=19,
                    occlusion_include_aperiodic=True,
                    fold_workers=n_workers,
                )
                worker_tag = (
                    f" [workers={n_workers}]"
                    if m_name in TORCH_MODEL_NAMES and n_workers > 1
                    else ""
                )
                _log_progress(
                    f"{cohort.dataset_id}/{cohort.task_mode} {proto} seed={seed} {m_name}"
                    f"{worker_tag}: bal_acc={res['metrics']['balanced_accuracy']:.4f}",
                    t_m,
                )
                oof_store[proto][m_name][0].append(res["_oof_preds"])
                oof_store[proto][m_name][1].append(res["_valid_mask"])
                per_model_seeds[m_name].append(res["metrics"])
                per_model_raw[m_name].append(_strip_private_keys(res))

        protocol_results[proto] = {
            m_name: {
                "summary": summarize_across_seeds(per_model_seeds[m_name]),
                "per_seed": per_model_raw[m_name],
            }
            for m_name in model_names
        }

    # Subject-cluster paired bootstrap leakage gap over N independent subjects.
    leakage_gaps: dict[str, Any] = {}
    for m_name in model_names:
        rand_p, rand_vm = oof_store["random_epoch"][m_name]
        grp_p, grp_vm = oof_store["groupkfold_5"][m_name]
        common = np.ones(ep_full.labels.shape[0], dtype=bool)
        for vm in rand_vm + grp_vm:
            common &= vm
        if np.any(common):
            leakage_gaps[m_name] = subject_cluster_paired_bootstrap_ci(
                ep_full.labels[common],
                ep_full.subjects[common],
                np.stack([p[common] for p in rand_p], axis=0),
                np.stack([p[common] for p in grp_p], axis=0),
                n_boot=2000,
                seed=seeds[0],
            )

    # Order-effect confound (first_session) and htr vs ctr breakdown (groupkfold_5 BandPowerLogReg).
    bp_preds, bp_vms = oof_store["groupkfold_5"]["BandPowerLogReg"]
    first_ses_arr = ep_full.epoch_metadata.get("first_session", np.array([]))
    group_arr = ep_full.epoch_metadata.get("group", np.array([]))
    order_effect_control = (
        _stratified_accuracy_breakdown(
            ep_full.labels, ep_full.subjects, first_ses_arr, bp_preds, bp_vms
        )
        if first_ses_arr.size == ep_full.labels.size
        else {}
    )
    participant_group_breakdown = (
        _stratified_accuracy_breakdown(
            ep_full.labels, ep_full.subjects, group_arr, bp_preds, bp_vms
        )
        if group_arr.size == ep_full.labels.size
        else {}
    )

    # Within-subject temporal split: ceteris-paribus matched-window FIR comparison (3 seeds)
    # separated from the window-before-split 60/40 overlap check (31 pairs, exit=2).
    t_temp = time.perf_counter()
    ceteris_paribus = run_ceteris_paribus_temporal_ablation(
        cohort, seeds=seeds, train_frac=0.6, guard_bands=CETERIS_PARIBUS_GUARD_BANDS_SEC
    )
    _log_progress("ds003969: completed ceteris-paribus matched-window temporal ablation", t_temp)

    temp_splits = make_within_subject_temporal_split(
        ep_full.starts, ep_full.recording_groups, train_frac=0.6
    )
    tr_idx = np.flatnonzero(temp_splits == "train")
    te_idx = np.flatnonzero(temp_splits == "test")
    temp_out = fit_predict_logreg(
        feat_full["log_bp"][tr_idx],
        ep_full.labels[tr_idx],
        None,
        feat_full["log_bp"][te_idx],
        seed=seeds[0],
    )
    y_pred_all = ep_full.labels.copy()
    y_pred_all[te_idx] = temp_out["preds"]
    window_overlap_check = {
        "filtering_mode": "window_before_split_60_40",
        "metrics": compute_classification_metrics(
            ep_full.labels[te_idx],
            temp_out["probs"],
            temp_out["preds"],
            subjects=ep_full.subjects[te_idx],
        ),
        "audit": audit_temporal_protocol(
            ep_full.starts,
            ep_full.ends,
            temp_splits,
            ep_full.recording_groups,
            guard_bands=DEFAULT_GUARD_BANDS_SEC,
            y_true=ep_full.labels,
            y_pred=y_pred_all,
        ),
    }

    separate_temporal = dict(ceteris_paribus["separate_segment_filter"])
    separate_temporal["n_recordings_kept"] = ceteris_paribus["n_recordings_kept"]
    separate_temporal["n_recordings_dropped"] = ceteris_paribus["n_recordings_dropped"]

    ablations: dict[str, Any] = {}
    if include_ablation:
        t_ab = time.perf_counter()
        ablations = _run_fixed_mask_ablations(
            cohort, ep_full, feat_full, n_classes=2, seeds=seeds, include_log_cov=True
        )
        _log_progress(f"ds003969: completed {len(ablations)} ablations", t_ab)

    csv_meta = _write_epoch_metadata_csv(
        out_dir / "ds003969_epochs_meta.csv", ep_full, split_fold0=temp_splits
    )
    prov = _cohort_provenance(cohort)
    payload = {
        "dataset_id": "ds003969",
        "dataset_doi": prov["dataset_doi"],
        "how_to_acknowledge": prov["how_to_acknowledge"],
        "data_source": "REAL_OPENNEURO:ds003969",
        "eeg_leakguard_provenance": _eeg_leakguard_provenance(),
        "seeds": list(seeds),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": prov,
        "qc_summary": ep_full.qc_summary,
        "metadata_csv": csv_meta,
        "leakguard_audits": audit_logs,
        "protocols": protocol_results,
        "leakage_gap_subject_cluster_ci": leakage_gaps,
        "order_effect_control_first_session": order_effect_control,
        "participant_group_breakdown": participant_group_breakdown,
        "within_subject_temporal": separate_temporal,
        "within_subject_temporal_naive_comparison": window_overlap_check,
        "window_before_split_overlap_check": window_overlap_check,
        "within_subject_temporal_ceteris_paribus": ceteris_paribus,
        "ablations": ablations,
    }
    _write_json(out_dir / "ds003969_benchmark.json", payload)
    return payload


def _run_clinical_same_hw_ood(
    data_root: str | Path,
    *,
    seeds: Sequence[int],
    max_subjects: int | None,
    preloaded: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ] | None = None,
) -> dict[str, Any]:
    """Regime 1: Same-hardware clinical OOD (ds004504 AD+CN ID -> unseen FTD OOD)."""
    t0 = time.perf_counter()
    if preloaded is not None:
        (
            X_id_bp,
            X_id_cov,
            id_labels,
            id_subjects,
            X_ftd_bp,
            X_ftd_cov,
            ftd_subjects,
        ) = preloaded
        n_id_subjects = len(set(id_subjects.tolist()))
        n_ood_ftd_subjects = len(set(ftd_subjects.tolist()))
        n_id_epochs = int(id_labels.shape[0])
        n_ood_ftd_epochs = int(X_ftd_bp.shape[0])
        _log_progress(
            "OOD regime 1 (same_hw_clinical_ds004504): reused preloaded ds004504 arrays", t0
        )
    else:
        _log_progress("OOD regime 1 (same_hw_clinical_ds004504): loading AD+CN and FTD")
        cohort_id = load_bids_dataset(
            "ds004504", data_root, task_mode="ad_vs_cn", max_subjects=max_subjects
        )
        cohort_ftd = load_bids_dataset(
            "ds004504", data_root, task_mode="ftd_only", max_subjects=max_subjects
        )
        if not cohort_id.recordings or not cohort_ftd.recordings:
            _log_progress("OOD regime 1 (same_hw_clinical_ds004504): skipped (missing groups)", t0)
            return {"status": "skipped_missing_groups"}

        ep_id = assemble_epoched_cohort(cohort_id, l_freq=1.0, h_freq=45.0, apply_car=True)
        ep_ftd = assemble_epoched_cohort(cohort_ftd, l_freq=1.0, h_freq=45.0, apply_car=True)
        del cohort_id, cohort_ftd
        gc.collect()
        if len(set(ep_id.subjects.tolist())) < 2 or len(set(ep_id.labels.tolist())) < 2:
            _log_progress(
                "OOD regime 1 (same_hw_clinical_ds004504): skipped (insufficient subjects)", t0
            )
            return {"status": "skipped_insufficient_subjects"}

        X_id_bp = extract_log_bandpower(ep_id.data_v, sfreq=ep_id.sfreq, h_freq=45.0)
        X_ftd_bp = extract_log_bandpower(ep_ftd.data_v, sfreq=ep_ftd.sfreq, h_freq=45.0)
        X_id_cov = extract_log_cov_tangent(ep_id.data_v, apply_car=True)
        X_ftd_cov = extract_log_cov_tangent(ep_ftd.data_v, apply_car=True)
        id_subjects = ep_id.subjects
        id_labels = ep_id.labels
        ftd_subjects = ep_ftd.subjects
        n_id_subjects = len(set(id_subjects.tolist()))
        n_ood_ftd_subjects = len(set(ftd_subjects.tolist()))
        n_id_epochs = int(id_labels.shape[0])
        n_ood_ftd_epochs = int(ep_ftd.labels.shape[0])
        del ep_id, ep_ftd
        gc.collect()

    bp_suites: list[dict[str, Any]] = []
    cov_suites: list[dict[str, Any]] = []
    for seed in seeds:
        t_s = time.perf_counter()
        folds = make_subject_group_cv(id_subjects, id_labels, n_splits=5, seed=seed)
        for fold_i, (tr_idx, te_idx) in enumerate(folds):
            if len(set(id_labels[tr_idx].tolist())) < 2:
                continue
            n_te = int(te_idx.shape[0])
            lr_all = fit_predict_logreg(
                X_id_bp[tr_idx],
                id_labels[tr_idx],
                None,
                np.vstack([X_id_bp[te_idx], X_ftd_bp]),
                seed=seed + fold_i,
            )
            bp_suites.append(
                run_ood_audit_suite(
                    lr_all["train_embeddings"],
                    id_labels[tr_idx],
                    lr_all["test_embeddings"][:n_te],
                    lr_all["test_embeddings"][n_te:],
                    id_train_groups=id_subjects[tr_idx],
                    id_logits=lr_all["logits"][:n_te],
                    ood_logits=lr_all["logits"][n_te:],
                )
            )

            lc_all = fit_predict_logreg(
                X_id_cov[tr_idx],
                id_labels[tr_idx],
                None,
                np.vstack([X_id_cov[te_idx], X_ftd_cov]),
                seed=seed + fold_i,
            )
            cov_suites.append(
                run_ood_audit_suite(
                    lc_all["train_embeddings"],
                    id_labels[tr_idx],
                    lc_all["test_embeddings"][:n_te],
                    lc_all["test_embeddings"][n_te:],
                    id_train_groups=id_subjects[tr_idx],
                    id_logits=lc_all["logits"][:n_te],
                    ood_logits=lc_all["logits"][n_te:],
                )
            )
        _log_progress(f"OOD regime 1 (same_hw_clinical_ds004504): finished seed={seed}", t_s)

    subj_p_gt_n = run_subject_level_p_gt_n_ood(
        X_id_bp, id_labels, id_subjects, X_ftd_bp, ftd_subjects, seeds=seeds, k=5
    )
    _log_progress(
        f"OOD regime 1 (same_hw_clinical_ds004504): done ({len(bp_suites)} seed-folds)", t0
    )
    return {
        "regime": "same_hardware_clinical_ood_ds004504",
        "description": "Train on AD+CN (ds004504), score unseen FTD on same Nihon Kohden EEG.",
        "n_id_subjects": n_id_subjects,
        "n_ood_ftd_subjects": n_ood_ftd_subjects,
        "n_id_epochs": n_id_epochs,
        "n_ood_ftd_epochs": n_ood_ftd_epochs,
        "n_seed_folds": len(bp_suites),
        "log_bandpower": _aggregate_ood_suites(bp_suites),
        "log_cov_tangent": _aggregate_ood_suites(cov_suites),
        "subject_level_p_gt_n_ood": subj_p_gt_n,
    }


def _run_cognitive_context_same_hw_ood(
    ep_psi: EpochedCohort,
    X_psi_bp: np.ndarray,
    *,
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Regime 2: Same-hardware cognitive-context OOD on ds006110 (Resting_state ses-01 ID)."""
    t0 = time.perf_counter()
    _log_progress("OOD regime 2 (same_hw_cognitive_context_ds006110): starting")
    task_names = ep_psi.epoch_metadata.get("task_name", np.array([]))
    ses_labels = ep_psi.epoch_metadata.get("session_label", np.array([]))
    if task_names.size != ep_psi.labels.size or ses_labels.size != ep_psi.labels.size:
        _log_progress(
            "OOD regime 2 (same_hw_cognitive_context_ds006110): skipped (missing task metadata)",
            t0,
        )
        return {"status": "skipped_missing_task_metadata"}

    id_mask = (ses_labels == 0) & (task_names == "resting_state")
    targets = {
        "video_ses01_eyes_open": (ses_labels == 0) & (task_names == "video"),
        "first_music_ses01": (ses_labels == 0) & (task_names == "first_music"),
        "guided_meditation_ses01": (ses_labels == 0) & (task_names == "guided_meditation"),
        "resting_state_ses02_psilocybin": (ses_labels == 1) & (task_names == "resting_state"),
    }

    id_subjects = ep_psi.subjects[id_mask]
    n_id_subj = len(set(id_subjects.tolist()))
    if n_id_subj < 2:
        _log_progress(
            "OOD regime 2 (same_hw_cognitive_context_ds006110): skipped (insufficient ID subj)",
            t0,
        )
        return {"status": "skipped_insufficient_id_subjects", "n_id_subjects": n_id_subj}

    X_id = X_psi_bp[id_mask]
    y_id_dummy = np.zeros(X_id.shape[0], dtype=np.int64)

    target_results: dict[str, Any] = {}
    for tgt_name, t_mask in targets.items():
        t_tgt = time.perf_counter()
        if not np.any(t_mask):
            target_results[tgt_name] = {"status": "skipped_no_epochs"}
            _log_progress(
                f"OOD regime 2 (same_hw_cognitive_context_ds006110)/{tgt_name}: skipped", t_tgt
            )
            continue
        suites: list[dict[str, Any]] = []
        ood_subjects_evaluated: set[str] = set()
        for seed in seeds:
            folds = make_subject_group_cv(id_subjects, y_id_dummy, n_splits=5, seed=seed)
            for tr_idx, te_idx in folds:
                tr_subjects = set(id_subjects[tr_idx].tolist())
                te_subjects = set(id_subjects[te_idx].tolist())
                ood_fold_mask = t_mask & np.isin(ep_psi.subjects, list(te_subjects))
                if not np.any(ood_fold_mask):
                    continue
                ood_fold_subjects = set(ep_psi.subjects[ood_fold_mask].tolist())
                if ood_fold_subjects & tr_subjects:
                    raise RuntimeError(
                        "Subject leakage detected between OOD fold and ID training fold: "
                        f"{sorted(ood_fold_subjects & tr_subjects)}"
                    )
                ood_subjects_evaluated.update(ood_fold_subjects)
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_id[tr_idx])
                X_te_s = scaler.transform(X_id[te_idx])
                X_ood_s = scaler.transform(X_psi_bp[ood_fold_mask])
                suites.append(
                    run_ood_audit_suite(
                        X_tr_s,
                        y_id_dummy[tr_idx],
                        X_te_s,
                        X_ood_s,
                        id_train_groups=id_subjects[tr_idx],
                        id_logits=None,
                        ood_logits=None,
                    )
                )
        if not suites:
            target_results[tgt_name] = {"status": "skipped_no_held_out_ood_epochs"}
            _log_progress(
                f"OOD regime 2 (same_hw_cognitive_context_ds006110)/{tgt_name}: "
                "skipped (no held-out OOD epochs)",
                t_tgt,
            )
            continue
        eval_mask = t_mask & np.isin(ep_psi.subjects, list(ood_subjects_evaluated))
        target_results[tgt_name] = {
            "n_ood_subjects": len(ood_subjects_evaluated),
            "n_ood_epochs": int(np.count_nonzero(eval_mask)),
            "n_seed_folds": len(suites),
            "log_bandpower": _aggregate_ood_suites(suites),
        }
        _log_progress(
            f"OOD regime 2 (same_hw_cognitive_context_ds006110)/{tgt_name}: "
            f"done ({len(suites)} seed-folds)",
            t_tgt,
        )

    _log_progress("OOD regime 2 (same_hw_cognitive_context_ds006110): done", t0)
    return {
        "regime": "same_hardware_cognitive_context_ood_ds006110",
        "ood_subject_split": "held_out_test_subjects_only",
        "description": (
            "Train on ds006110 ses-01 Resting_state (eyes closed); score unseen tasks "
            "(Video, First_music, Guided_meditation) and ses-02 Resting_state (post-psilocybin) "
            "strictly on each fold's held-out test subjects on same BrainProducts actiCAP hardware."
        ),
        "n_id_subjects": n_id_subj,
        "n_id_epochs": int(X_id.shape[0]),
        "targets": target_results,
    }


def run_ds006110_ood_benchmark(
    data_root: str | Path,
    results_dir: str | Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_subjects: int | None = None,
) -> dict[str, Any]:
    """Run all 3 real-EEG OOD regimes plus ds006110 task-matched session & 4-class decoding."""
    out_dir = Path(results_dir)
    t_load = time.perf_counter()
    cohort_psi = load_bids_dataset(
        "ds006110", data_root, task_mode="task_4class", max_subjects=max_subjects
    )
    ep_psi = assemble_epoched_cohort(cohort_psi, l_freq=1.0, h_freq=45.0, apply_car=True)
    n_psi_recs = len(cohort_psi.recordings)
    n_task_classes = len(cohort_psi.class_names)
    prov = _cohort_provenance(cohort_psi)
    del cohort_psi
    gc.collect()
    X_psi_bp = extract_log_bandpower(ep_psi.data_v, sfreq=ep_psi.sfreq, h_freq=45.0)
    X_psi_cov = extract_log_cov_tangent(ep_psi.data_v, apply_car=True)
    X_psi_volt = extract_raw_volt_spatial_energies(ep_psi.data_v, sfreq=ep_psi.sfreq, h_freq=45.0)
    ep_psi.data_v = np.empty((0, 0, 0), dtype=np.float64)
    gc.collect()
    _log_progress(
        f"ds006110: loaded & extracted features "
        f"({n_psi_recs} recs, {int(ep_psi.labels.shape[0])} epochs)",
        t_load,
    )

    # Task-4class decoding within ds006110 under subject-grouped CV (with full calibration OOF).
    psi_task_bp_seeds: list[dict[str, Any]] = []
    psi_task_cov_seeds: list[dict[str, Any]] = []
    psi_task_bp_cal_seeds: list[dict[str, Any]] = []
    psi_task_cov_cal_seeds: list[dict[str, Any]] = []
    psi_task_audit: dict[str, Any] = {}
    if len(set(ep_psi.subjects.tolist())) >= 2 and len(set(ep_psi.labels.tolist())) >= 2:
        t_task = time.perf_counter()
        for seed in seeds:
            folds = make_subject_group_cv(ep_psi.subjects, ep_psi.labels, n_splits=5, seed=seed)
            if seed == seeds[0]:
                psi_task_audit = audit_cv_protocol(
                    folds,
                    subjects=ep_psi.subjects,
                    labels=ep_psi.labels,
                    starts=ep_psi.starts,
                    ends=ep_psi.ends,
                    groups=ep_psi.recording_groups,
                )
            r_bp = _evaluate_cv_model(
                "BandPowerLogReg",
                folds,
                ep_psi,
                {"log_bp": X_psi_bp},
                n_classes=n_task_classes,
                group_disjoint=True,
                seed=seed,
            )
            r_cov = _evaluate_cv_model(
                "LogCovTangentLogReg",
                folds,
                ep_psi,
                {"log_cov": X_psi_cov},
                n_classes=n_task_classes,
                group_disjoint=True,
                seed=seed,
            )
            psi_task_bp_seeds.append(r_bp["metrics"])
            psi_task_cov_seeds.append(r_cov["metrics"])
            psi_task_bp_cal_seeds.append(r_bp["calibration_oof"])
            psi_task_cov_cal_seeds.append(r_cov["calibration_oof"])
        _log_progress("ds006110/task_4class: finished decoding + calibration", t_task)

    # Task-matched resting_state session shift (ses-01 vs ses-02 psilocybin).
    task_names = ep_psi.epoch_metadata.get("task_name", np.array([]))
    ses_labels = ep_psi.epoch_metadata.get("session_label", np.array([]))
    rest_mask = task_names == "resting_state"
    session_shift_results: dict[str, Any] = {}
    session_shift_audit: dict[str, Any] = {}
    if (
        np.any(rest_mask)
        and len(set(ep_psi.subjects[rest_mask].tolist())) >= 2
        and len(set(ses_labels[rest_mask].tolist())) >= 2
    ):
        t_ss = time.perf_counter()
        ep_rest = EpochedCohort(
            dataset_id=ep_psi.dataset_id,
            task_mode="resting_state_ses01_vs_ses02",
            data_v=np.empty((0, 0, 0), dtype=np.float64),
            sfreq=ep_psi.sfreq,
            starts=ep_psi.starts[rest_mask],
            ends=ep_psi.ends[rest_mask],
            timestamps=ep_psi.timestamps[rest_mask],
            labels=ses_labels[rest_mask],
            subjects=ep_psi.subjects[rest_mask],
            sessions=ep_psi.sessions[rest_mask],
            blocks=ep_psi.blocks[rest_mask],
            recording_groups=ep_psi.recording_groups[rest_mask],
            class_names={0: "ses-01", 1: "ses-02"},
            qc_summary=ep_psi.qc_summary,
        )
        X_rest_bp = X_psi_bp[rest_mask]
        X_rest_cov = X_psi_cov[rest_mask]
        ss_bp, ss_cov = [], []
        for seed in seeds:
            folds = make_subject_group_cv(ep_rest.subjects, ep_rest.labels, n_splits=5, seed=seed)
            if seed == seeds[0]:
                session_shift_audit = audit_cv_protocol(
                    folds,
                    subjects=ep_rest.subjects,
                    labels=ep_rest.labels,
                    starts=ep_rest.starts,
                    ends=ep_rest.ends,
                    groups=ep_rest.recording_groups,
                )
            ss_bp.append(
                _evaluate_cv_model(
                    "BandPowerLogReg",
                    folds,
                    ep_rest,
                    {"log_bp": X_rest_bp},
                    n_classes=2,
                    group_disjoint=True,
                    seed=seed,
                )["metrics"]
            )
            ss_cov.append(
                _evaluate_cv_model(
                    "LogCovTangentLogReg",
                    folds,
                    ep_rest,
                    {"log_cov": X_rest_cov},
                    n_classes=2,
                    group_disjoint=True,
                    seed=seed,
                )["metrics"]
            )
        session_shift_results = {
            "task_matched": "resting_state",
            "BandPowerLogReg": summarize_across_seeds(ss_bp),
            "LogCovTangentLogReg": summarize_across_seeds(ss_cov),
        }
        _log_progress("ds006110/session_shift: finished resting_state ses-01 vs ses-02", t_ss)
    else:
        session_shift_results = {"status": "skipped_insufficient_matched_resting_state"}

    # Load ds004504 3-class once and share extracted arrays across Regimes 1 and 3.
    t_45 = time.perf_counter()
    _log_progress("OOD shared load: loading ds004504 (3class) once for Regimes 1 & 3")
    cohort_45 = load_bids_dataset(
        "ds004504", data_root, task_mode="3class", max_subjects=max_subjects
    )
    ep_45 = assemble_epoched_cohort(cohort_45, l_freq=1.0, h_freq=45.0, apply_car=True)
    del cohort_45
    gc.collect()
    X_id_bp = extract_log_bandpower(ep_45.data_v, sfreq=ep_45.sfreq, h_freq=45.0)
    X_id_cov = extract_log_cov_tangent(ep_45.data_v, apply_car=True)
    X_id_volt = extract_raw_volt_spatial_energies(ep_45.data_v, sfreq=ep_45.sfreq, h_freq=45.0)
    id_subjects_3c = ep_45.subjects
    id_labels_3c = ep_45.labels
    del ep_45
    gc.collect()
    _log_progress(
        f"OOD shared load: ds004504 ready ({len(set(id_subjects_3c.tolist()))} subj, "
        f"{int(id_labels_3c.shape[0])} epochs)",
        t_45,
    )

    # Regime 1: Same-hardware clinical OOD (ds004504 AD+CN -> FTD; 0=AD, 1=FTD, 2=CN).
    adcn_mask = id_labels_3c != 1
    ftd_mask = id_labels_3c == 1
    adcn_labels = np.where(id_labels_3c[adcn_mask] == 0, 1, 0).astype(np.int64)
    if (
        np.any(adcn_mask)
        and np.any(ftd_mask)
        and len(set(id_subjects_3c[adcn_mask].tolist())) >= 2
        and len(set(adcn_labels.tolist())) >= 2
    ):
        clinical_ood = _run_clinical_same_hw_ood(
            data_root,
            seeds=seeds,
            max_subjects=max_subjects,
            preloaded=(
                X_id_bp[adcn_mask],
                X_id_cov[adcn_mask],
                adcn_labels,
                id_subjects_3c[adcn_mask],
                X_id_bp[ftd_mask],
                X_id_cov[ftd_mask],
                id_subjects_3c[ftd_mask],
            ),
        )
    else:
        clinical_ood = {"status": "skipped_missing_groups"}
    del X_id_cov
    gc.collect()

    # Regime 2: Same-hardware cognitive-context OOD (ds006110 Resting_state ses-01 -> others).
    cognitive_ood = _run_cognitive_context_same_hw_ood(ep_psi, X_psi_bp, seeds=seeds)
    r2_subj_p_gt_n: dict[str, Any] = {}
    id_mask_r2 = (ses_labels == 0) & (task_names == "resting_state")
    if np.any(id_mask_r2):
        r2_targets = {
            "video_ses01_eyes_open": (ses_labels == 0) & (task_names == "video"),
            "first_music_ses01": (ses_labels == 0) & (task_names == "first_music"),
            "guided_meditation_ses01": (ses_labels == 0) & (task_names == "guided_meditation"),
            "resting_state_ses02_psilocybin": (ses_labels == 1) & (task_names == "resting_state"),
        }
        y_id_r2_dummy = np.zeros(int(np.count_nonzero(id_mask_r2)), dtype=np.int64)
        for tgt_name, t_mask in r2_targets.items():
            if np.any(t_mask):
                r2_subj_p_gt_n[tgt_name] = run_subject_level_p_gt_n_ood(
                    X_psi_bp[id_mask_r2],
                    y_id_r2_dummy,
                    ep_psi.subjects[id_mask_r2],
                    X_psi_bp[t_mask],
                    ep_psi.subjects[t_mask],
                    seeds=seeds,
                    k=5,
                    paired_id_ood_by_subject=True,
                )

    # Regime 3: Cross-dataset hardware-shift control (all 3 seeds x 5 folds).
    t_reg3 = time.perf_counter()
    _log_progress("OOD regime 3 (cross_dataset_hardware_shift_control): loading ds003969")
    cohort_med = load_bids_dataset(
        "ds003969", data_root, task_mode="med_vs_think", max_subjects=max_subjects
    )
    ep_med = assemble_epoched_cohort(cohort_med, l_freq=1.0, h_freq=45.0, apply_car=True)
    del cohort_med
    gc.collect()
    X_med_bp = extract_log_bandpower(ep_med.data_v, sfreq=ep_med.sfreq, h_freq=45.0)
    X_med_volt = extract_raw_volt_spatial_energies(ep_med.data_v, sfreq=ep_med.sfreq, h_freq=45.0)
    med_subjects = ep_med.subjects
    psi_subjects = ep_psi.subjects
    del ep_med
    gc.collect()

    med_bp_suites, med_volt_suites, med_volt_std_suites = [], [], []
    psi_bp_suites, psi_volt_suites, psi_volt_std_suites = [], [], []
    if len(set(id_subjects_3c.tolist())) >= 2 and len(set(id_labels_3c.tolist())) >= 2:
        n_med = int(X_med_bp.shape[0])
        for seed in seeds:
            t_s = time.perf_counter()
            id_folds = make_subject_group_cv(id_subjects_3c, id_labels_3c, n_splits=5, seed=seed)
            for fold_i, (id_tr, id_te) in enumerate(id_folds):
                if len(set(id_labels_3c[id_tr].tolist())) < 2:
                    continue
                n_te = int(id_te.shape[0])
                lr_all = fit_predict_logreg(
                    X_id_bp[id_tr],
                    id_labels_3c[id_tr],
                    None,
                    np.vstack([X_id_bp[id_te], X_med_bp, X_psi_bp]),
                    seed=seed + fold_i,
                )
                emb_te = lr_all["test_embeddings"][:n_te]
                emb_med = lr_all["test_embeddings"][n_te : n_te + n_med]
                emb_psi = lr_all["test_embeddings"][n_te + n_med :]
                lg_te = lr_all["logits"][:n_te]
                lg_med = lr_all["logits"][n_te : n_te + n_med]
                lg_psi = lr_all["logits"][n_te + n_med :]
                tr_grp = id_subjects_3c[id_tr]

                med_bp_suites.append(
                    run_ood_audit_suite(
                        lr_all["train_embeddings"],
                        id_labels_3c[id_tr],
                        emb_te,
                        emb_med,
                        id_train_groups=tr_grp,
                        id_logits=lg_te,
                        ood_logits=lg_med,
                    )
                )
                med_volt_suites.append(
                    run_ood_audit_suite(
                        X_id_volt[id_tr],
                        id_labels_3c[id_tr],
                        X_id_volt[id_te],
                        X_med_volt,
                        id_train_groups=tr_grp,
                        standardize=False,
                    )
                )
                med_volt_std_suites.append(
                    run_ood_audit_suite(
                        X_id_volt[id_tr],
                        id_labels_3c[id_tr],
                        X_id_volt[id_te],
                        X_med_volt,
                        id_train_groups=tr_grp,
                        standardize=True,
                    )
                )
                psi_bp_suites.append(
                    run_ood_audit_suite(
                        lr_all["train_embeddings"],
                        id_labels_3c[id_tr],
                        emb_te,
                        emb_psi,
                        id_train_groups=tr_grp,
                        id_logits=lg_te,
                        ood_logits=lg_psi,
                    )
                )
                psi_volt_suites.append(
                    run_ood_audit_suite(
                        X_id_volt[id_tr],
                        id_labels_3c[id_tr],
                        X_id_volt[id_te],
                        X_psi_volt,
                        id_train_groups=tr_grp,
                        standardize=False,
                    )
                )
                psi_volt_std_suites.append(
                    run_ood_audit_suite(
                        X_id_volt[id_tr],
                        id_labels_3c[id_tr],
                        X_id_volt[id_te],
                        X_psi_volt,
                        id_train_groups=tr_grp,
                        standardize=True,
                    )
                )
            _log_progress(
                f"OOD regime 3 (cross_dataset_hardware_shift_control): finished seed={seed}", t_s
            )

    r3_med_subj = run_subject_level_p_gt_n_ood(
        X_id_bp, id_labels_3c, id_subjects_3c, X_med_bp, med_subjects, seeds=seeds, k=5
    )
    r3_psi_subj = run_subject_level_p_gt_n_ood(
        X_id_bp, id_labels_3c, id_subjects_3c, X_psi_bp, psi_subjects, seeds=seeds, k=5
    )
    r3_psi_rest_subj: dict[str, Any] = {"status": "skipped_no_ses01_rest"}
    if np.any(id_mask_r2):
        r3_psi_rest_subj = run_subject_level_p_gt_n_ood(
            X_id_bp,
            id_labels_3c,
            id_subjects_3c,
            X_psi_bp[id_mask_r2],
            psi_subjects[id_mask_r2],
            seeds=seeds,
            k=5,
        )
    inter_session_day_gaps = extract_ds006110_inter_session_day_gaps(data_root)
    _log_progress(
        f"OOD regime 3 (cross_dataset_hardware_shift_control): done "
        f"({len(med_bp_suites)} seed-folds)",
        t_reg3,
    )

    cross_dataset_control = {
        "regime": "cross_dataset_hardware_shift_control",
        "n_seed_folds": len(med_bp_suites),
        "ds004504_id_vs_ds003969_ood": {
            "log_bandpower": _aggregate_ood_suites(med_bp_suites),
            "raw_volt_spatial_energies": _aggregate_ood_suites(med_volt_suites),
            "raw_volt_spatial_energies_standardized": _aggregate_ood_suites(med_volt_std_suites),
        },
        "ds004504_id_vs_ds006110_ood": {
            "log_bandpower": _aggregate_ood_suites(psi_bp_suites),
            "raw_volt_spatial_energies": _aggregate_ood_suites(psi_volt_suites),
            "raw_volt_spatial_energies_standardized": _aggregate_ood_suites(psi_volt_std_suites),
        },
    }

    subject_level_p_gt_n_ood = {
        "same_hardware_clinical_ood_ds004504": clinical_ood.get("subject_level_p_gt_n_ood"),
        "same_hardware_cognitive_context_ood_ds006110": r2_subj_p_gt_n,
        "cross_dataset_hardware_shift_control": {
            "ds004504_id_vs_ds003969_ood": r3_med_subj,
            "ds004504_id_vs_ds006110_ood": r3_psi_subj,
            "ds004504_id_vs_ds006110_ses01_rest_ood": r3_psi_rest_subj,
        },
    }

    csv_meta = _write_epoch_metadata_csv(out_dir / "ds006110_epochs_meta.csv", ep_psi)
    payload = {
        "dataset_id": "ds006110",
        "dataset_doi": prov["dataset_doi"],
        "how_to_acknowledge": prov["how_to_acknowledge"],
        "data_source": "REAL_OPENNEURO:ds004504+ds003969+ds006110",
        "eeg_leakguard_provenance": _eeg_leakguard_provenance(),
        "seeds": list(seeds),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": prov,
        "qc_summary": ep_psi.qc_summary,
        "inter_session_day_gaps": inter_session_day_gaps,
        "metadata_csv": csv_meta,
        "task_4class_audit": psi_task_audit,
        "task_4class_results": {
            "BandPowerLogReg": summarize_across_seeds(psi_task_bp_seeds),
            "LogCovTangentLogReg": summarize_across_seeds(psi_task_cov_seeds),
        },
        "task_4class_calibration_oof": {
            "BandPowerLogReg": psi_task_bp_cal_seeds,
            "LogCovTangentLogReg": psi_task_cov_cal_seeds,
        },
        "session_shift_audit": session_shift_audit,
        "session_shift_results": session_shift_results,
        "same_hardware_clinical_ood_ds004504": clinical_ood,
        "same_hardware_cognitive_context_ood_ds006110": cognitive_ood,
        "cross_dataset_hardware_shift_control": cross_dataset_control,
        "subject_level_p_gt_n_ood": subject_level_p_gt_n_ood,
    }
    _write_json(out_dir / "ds006110_ood_benchmark.json", payload)
    return payload


def run_all_benchmarks(
    data_root: str | Path,
    results_dir: str | Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_subjects: int | None = None,
    include_ablation: bool = True,
    include_dl: bool = True,
    fold_workers: int | None = None,
) -> dict[str, Any]:
    """Run all three real OpenNeuro benchmarks (ds004504, ds003969, ds006110)."""
    r1 = run_ds004504_benchmark(
        data_root,
        results_dir,
        seeds=seeds,
        max_subjects=max_subjects,
        include_ablation=include_ablation,
        include_dl=include_dl,
        fold_workers=fold_workers,
    )
    r2 = run_ds003969_benchmark(
        data_root,
        results_dir,
        seeds=seeds,
        max_subjects=max_subjects,
        include_ablation=include_ablation,
        include_dl=include_dl,
        fold_workers=fold_workers,
    )
    r3 = run_ds006110_ood_benchmark(
        data_root,
        results_dir,
        seeds=seeds,
        max_subjects=max_subjects,
    )
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "eeg_leakguard_provenance": _eeg_leakguard_provenance(),
        "seeds": list(seeds),
        "dataset_dois": {
            "ds004504": r1["dataset_doi"],
            "ds003969": r2["dataset_doi"],
            "ds006110": r3["dataset_doi"],
        },
        "ds004504": r1["tasks"],
        "ds003969": r2["protocols"],
        "ds006110_ood": {
            "same_hardware_clinical_ood_ds004504": r3["same_hardware_clinical_ood_ds004504"],
            "same_hardware_cognitive_context_ood_ds006110": r3[
                "same_hardware_cognitive_context_ood_ds006110"
            ],
            "cross_dataset_hardware_shift_control": r3["cross_dataset_hardware_shift_control"],
            "subject_level_p_gt_n_ood": r3.get("subject_level_p_gt_n_ood"),
            "inter_session_day_gaps": r3.get("inter_session_day_gaps"),
        },
    }
    _write_json(Path(results_dir) / "summary.json", summary)
    return summary
