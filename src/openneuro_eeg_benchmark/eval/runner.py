"""End-to-end real OpenNeuro benchmark runners with eeg-leakguard audits."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from openneuro_eeg_benchmark.data.bids_loader import load_bids_dataset
from openneuro_eeg_benchmark.eval.metrics import (
    compute_classification_metrics,
    paired_bootstrap_ci,
    run_calibration_audit,
    run_ood_audit_suite,
    summarize_across_seeds,
)
from openneuro_eeg_benchmark.features.preprocess import (
    EpochedCohort,
    assemble_epoched_cohort,
    extract_log_bandpower,
    extract_log_cov_tangent,
    extract_raw_volt_spatial_energies,
    extract_spectrograms,
)
from openneuro_eeg_benchmark.models.baselines import (
    fit_predict_eegnet_torch,
    fit_predict_logreg,
    fit_predict_spec_cnn_with_gradcam,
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
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_epoch_metadata_csv(
    path: Path,
    epoched: EpochedCohort,
    split_fold0: np.ndarray | None = None,
    max_rows: int = 8000,
) -> dict[str, Any]:
    """Write lightweight derived epoch metadata CSV (< 500 KB) for eeg-leakguard CLI reuse."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(epoched.labels.shape[0])
    step = max(1, int(np.ceil(n / max_rows)))
    indices = np.arange(0, n, step)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["subject", "session", "block", "start_sec", "end_sec", "label", "split"])
        for i in indices:
            sp = str(split_fold0[i]) if split_fold0 is not None else "all"
            writer.writerow(
                [
                    str(epoched.subjects[i]),
                    str(epoched.sessions[i]),
                    str(epoched.blocks[i]),
                    f"{float(epoched.starts[i]):.3f}",
                    f"{float(epoched.ends[i]):.3f}",
                    int(epoched.labels[i]),
                    sp,
                ]
            )
    return {"path": path.name, "n_rows": int(indices.size), "size_bytes": path.stat().st_size}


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


def _evaluate_cv_model(
    model_name: str,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    epoched: EpochedCohort,
    features: dict[str, Any],
    *,
    n_classes: int,
    group_disjoint: bool,
    seed: int,
) -> dict[str, Any]:
    y = epoched.labels
    subjects = epoched.subjects
    n_samples = int(y.shape[0])

    oof_logits = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_probs = np.zeros((n_samples, n_classes), dtype=np.float64)
    oof_preds = np.zeros(n_samples, dtype=np.int64)
    fold_metrics: list[dict[str, Any]] = []
    gradcam_records: list[dict[str, Any]] = []

    val_cal_logits: np.ndarray | None = None
    val_cal_y: np.ndarray | None = None
    val_cal_subj: np.ndarray | None = None
    fold0_test_mask = np.zeros(n_samples, dtype=bool)

    for fold_i, (tr_idx, te_idx) in enumerate(folds):
        fit_idx, val_idx = _split_train_val_indices(
            tr_idx, y, subjects, group_disjoint=group_disjoint, seed=seed + fold_i
        )
        # Skip degenerate fold if fit set lacks multiple classes.
        if len(set(y[fit_idx].tolist())) < 2:
            continue

        if model_name == "BandPowerLogReg":
            X = features["log_bp"]
            out = fit_predict_logreg(
                X[fit_idx], y[fit_idx], X[val_idx] if len(val_idx) else None, X[te_idx], seed=seed
            )
        elif model_name == "LogCovTangentLogReg":
            X = features["log_cov"]
            out = fit_predict_logreg(
                X[fit_idx], y[fit_idx], X[val_idx] if len(val_idx) else None, X[te_idx], seed=seed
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
            out = fit_predict_spec_cnn_with_gradcam(
                specs[fit_idx],
                y[fit_idx],
                specs[val_idx] if len(val_idx) else None,
                y[val_idx] if len(val_idx) else None,
                specs[te_idx],
                n_classes=n_classes,
                freqs_hz=freqs_hz,
                seed=seed + fold_i,
            )
            gradcam_records.append(out["gradcam"])
        else:
            raise ValueError(f"Unknown model_name: {model_name!r}")

        oof_logits[te_idx] = out["logits"]
        oof_probs[te_idx] = out["probs"]
        oof_preds[te_idx] = out["preds"]
        fold_metrics.append(
            compute_classification_metrics(
                y[te_idx], out["probs"], out["preds"], subjects=subjects[te_idx]
            )
        )
        if fold_i == 0:
            fold0_test_mask[te_idx] = True
            if out.get("val_logits") is not None and len(val_idx) > 0:
                val_cal_logits = out["val_logits"]
                val_cal_y = y[val_idx]
                val_cal_subj = subjects[val_idx]

    overall = compute_classification_metrics(y, oof_probs, oof_preds, subjects=subjects)
    calibration = run_calibration_audit(
        y[fold0_test_mask] if np.any(fold0_test_mask) else y,
        oof_logits[fold0_test_mask] if np.any(fold0_test_mask) else oof_logits,
        subjects[fold0_test_mask] if np.any(fold0_test_mask) else subjects,
        val_logits=val_cal_logits,
        val_y_true=val_cal_y,
        val_subjects=val_cal_subj,
    )

    gradcam_summary: dict[str, Any] | None = None
    if gradcam_records:
        gradcam_summary = summarize_across_seeds(
            [
                {
                    "physio_1_30hz_frac": g.get("physio_1_30hz_frac"),
                    "emg_30_45hz_frac": g.get("emg_30_45hz_frac"),
                    "other_frac": g.get("other_frac"),
                }
                for g in gradcam_records
            ]
        )

    return {
        "metrics": overall,
        "fold_balanced_accuracies": [float(m["balanced_accuracy"]) for m in fold_metrics],
        "calibration_fold0": calibration,
        "gradcam_summary": gradcam_summary,
    }


def _extract_feature_bundle(
    epoched: EpochedCohort,
    *,
    h_freq: float,
    include_dl: bool,
) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "log_bp": extract_log_bandpower(epoched.data_v, sfreq=epoched.sfreq, h_freq=h_freq),
        "log_cov": extract_log_cov_tangent(epoched.data_v),
    }
    if include_dl:
        specs, freqs_hz = extract_spectrograms(epoched.data_v, sfreq=epoched.sfreq, h_freq=h_freq)
        bundle["specs"] = specs
        bundle["freqs_hz"] = freqs_hz
    return bundle


def _run_ds004504_task(
    data_root: str | Path,
    task_mode: str,
    *,
    seeds: Sequence[int],
    max_subjects: int | None,
    include_ablation: bool,
    include_dl: bool,
) -> dict[str, Any]:
    cohort = load_bids_dataset(
        "ds004504", data_root, task_mode=task_mode, max_subjects=max_subjects
    )
    n_classes = len(cohort.class_names)
    ep_full = assemble_epoched_cohort(cohort, l_freq=1.0, h_freq=45.0, apply_car=True)
    feat_full = _extract_feature_bundle(ep_full, h_freq=45.0, include_dl=include_dl)

    model_names = ["BandPowerLogReg", "LogCovTangentLogReg"]
    if include_dl:
        model_names.extend(["CompactEEGNet", "SpectrogramCNN"])

    protocol_results: dict[str, Any] = {}
    audit_logs: dict[str, Any] = {}
    fold0_split_arr = np.full(ep_full.labels.shape[0], "train", dtype="<U5")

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
                res = _evaluate_cv_model(
                    m_name,
                    folds,
                    ep_full,
                    feat_full,
                    n_classes=n_classes,
                    group_disjoint=group_disjoint,
                    seed=seed,
                )
                per_model_seeds[m_name].append(res["metrics"])
                per_model_raw[m_name].append(res)

        protocol_results[proto] = {
            m_name: {
                "summary": summarize_across_seeds(per_model_seeds[m_name]),
                "per_seed": per_model_raw[m_name],
            }
            for m_name in model_names
        }

    # Paired bootstrap leakage gap: random_epoch - groupkfold_5 across folds x seeds.
    leakage_gaps: dict[str, Any] = {}
    for m_name in model_names:
        rand_vals = [
            v
            for rec in protocol_results["random_epoch"][m_name]["per_seed"]
            for v in rec["fold_balanced_accuracies"]
        ]
        grp_vals = [
            v
            for rec in protocol_results["groupkfold_5"][m_name]["per_seed"]
            for v in rec["fold_balanced_accuracies"]
        ]
        min_len = min(len(rand_vals), len(grp_vals))
        leakage_gaps[m_name] = paired_bootstrap_ci(rand_vals[:min_len], grp_vals[:min_len])

    ablations: dict[str, Any] = {}
    if include_ablation:
        for ab_name, h_freq, apply_car in (
            ("low_emg_1_30hz", 30.0, True),
            ("no_car_1_45hz", 45.0, False),
        ):
            ep_ab = assemble_epoched_cohort(cohort, l_freq=1.0, h_freq=h_freq, apply_car=apply_car)
            feat_ab = _extract_feature_bundle(ep_ab, h_freq=h_freq, include_dl=False)
            ab_metrics: dict[str, list[dict[str, Any]]] = {
                "BandPowerLogReg": [],
                "LogCovTangentLogReg": [],
            }
            for seed in seeds:
                folds = make_subject_group_cv(ep_ab.subjects, ep_ab.labels, n_splits=5, seed=seed)
                for m_name in ab_metrics:
                    res = _evaluate_cv_model(
                        m_name,
                        folds,
                        ep_ab,
                        feat_ab,
                        n_classes=n_classes,
                        group_disjoint=True,
                        seed=seed,
                    )
                    ab_metrics[m_name].append(res["metrics"])
            ablations[ab_name] = {
                "qc_summary": ep_ab.qc_summary,
                "results": {m: summarize_across_seeds(v) for m, v in ab_metrics.items()},
            }

    return {
        "task_mode": task_mode,
        "class_names": cohort.class_names,
        "qc_summary": ep_full.qc_summary,
        "qc_loader_records_count": len(cohort.qc_records),
        "leakguard_audits": audit_logs,
        "protocols": protocol_results,
        "leakage_gap_bal_acc": leakage_gaps,
        "ablations": ablations,
        "_epoched_ref": ep_full,
        "_fold0_split": fold0_split_arr,
    }


def run_ds004504_benchmark(
    data_root: str | Path,
    results_dir: str | Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_subjects: int | None = None,
    include_ablation: bool = True,
    include_dl: bool = True,
) -> dict[str, Any]:
    """Run real ds004504 AD/FTD/CN and AD-vs-CN benchmark with leakage & shortcut audits."""
    out_dir = Path(results_dir)
    tasks_out: dict[str, Any] = {}
    csv_meta: dict[str, Any] = {}

    for task_mode in ("3class", "ad_vs_cn"):
        task_res = _run_ds004504_task(
            data_root,
            task_mode,
            seeds=seeds,
            max_subjects=max_subjects,
            include_ablation=include_ablation,
            include_dl=include_dl,
        )
        ep_ref = task_res.pop("_epoched_ref")
        fold0_sp = task_res.pop("_fold0_split")
        if task_mode == "3class":
            csv_meta = _write_epoch_metadata_csv(
                out_dir / "ds004504_epochs_meta.csv", ep_ref, split_fold0=fold0_sp
            )
        tasks_out[task_mode] = task_res

    payload = {
        "dataset_id": "ds004504",
        "data_source": "REAL_OPENNEURO:ds004504",
        "seeds": list(seeds),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "metadata_csv": csv_meta,
        "tasks": tasks_out,
    }
    _write_json(out_dir / "ds004504_benchmark.json", payload)
    return payload


def run_ds003969_benchmark(
    data_root: str | Path,
    results_dir: str | Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_subjects: int | None = None,
    include_ablation: bool = True,
    include_dl: bool = True,
) -> dict[str, Any]:
    """Run real ds003969 Meditation vs Thinking benchmark with guard-band curve."""
    out_dir = Path(results_dir)
    cohort = load_bids_dataset(
        "ds003969", data_root, task_mode="med_vs_think", max_subjects=max_subjects
    )
    ep_full = assemble_epoched_cohort(cohort, l_freq=1.0, h_freq=45.0, apply_car=True)
    feat_full = _extract_feature_bundle(ep_full, h_freq=45.0, include_dl=include_dl)
    n_classes = 2

    model_names = ["BandPowerLogReg", "LogCovTangentLogReg"]
    if include_dl:
        model_names.extend(["CompactEEGNet", "SpectrogramCNN"])

    protocol_results: dict[str, Any] = {}
    audit_logs: dict[str, Any] = {}
    for proto in ("random_epoch", "groupkfold_5"):
        per_model_seeds: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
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
                res = _evaluate_cv_model(
                    m_name,
                    folds,
                    ep_full,
                    feat_full,
                    n_classes=n_classes,
                    group_disjoint=group_disjoint,
                    seed=seed,
                )
                per_model_seeds[m_name].append(res["metrics"])

        protocol_results[proto] = {
            m_name: summarize_across_seeds(per_model_seeds[m_name]) for m_name in model_names
        }

    # Within-subject contiguous temporal split + guard-band curve [0, 2, 5, 10, 20, 30] s.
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
    temporal_audit = audit_temporal_protocol(
        ep_full.starts,
        ep_full.ends,
        temp_splits,
        ep_full.recording_groups,
        guard_bands=DEFAULT_GUARD_BANDS_SEC,
        y_true=ep_full.labels,
        y_pred=y_pred_all,
    )
    temporal_metrics = compute_classification_metrics(
        ep_full.labels[te_idx],
        temp_out["probs"],
        temp_out["preds"],
        subjects=ep_full.subjects[te_idx],
    )

    ablations: dict[str, Any] = {}
    if include_ablation:
        ep_low = assemble_epoched_cohort(cohort, l_freq=1.0, h_freq=30.0, apply_car=True)
        feat_low = _extract_feature_bundle(ep_low, h_freq=30.0, include_dl=False)
        ab_seeds: list[dict[str, Any]] = []
        for seed in seeds:
            folds = make_subject_group_cv(ep_low.subjects, ep_low.labels, n_splits=5, seed=seed)
            res = _evaluate_cv_model(
                "BandPowerLogReg",
                folds,
                ep_low,
                feat_low,
                n_classes=2,
                group_disjoint=True,
                seed=seed,
            )
            ab_seeds.append(res["metrics"])
        ablations["low_emg_1_30hz"] = {
            "qc_summary": ep_low.qc_summary,
            "BandPowerLogReg": summarize_across_seeds(ab_seeds),
        }

    csv_meta = _write_epoch_metadata_csv(
        out_dir / "ds003969_epochs_meta.csv", ep_full, split_fold0=temp_splits
    )
    payload = {
        "dataset_id": "ds003969",
        "data_source": "REAL_OPENNEURO:ds003969",
        "seeds": list(seeds),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "qc_summary": ep_full.qc_summary,
        "metadata_csv": csv_meta,
        "leakguard_audits": audit_logs,
        "protocols": protocol_results,
        "within_subject_temporal": {
            "metrics": temporal_metrics,
            "audit": temporal_audit,
        },
        "ablations": ablations,
    }
    _write_json(out_dir / "ds003969_benchmark.json", payload)
    return payload


def run_ds006110_ood_benchmark(
    data_root: str | Path,
    results_dir: str | Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    max_subjects: int | None = None,
) -> dict[str, Any]:
    """Run ds006110 session-shift + cross-dataset OOD audit (ds004504 ID vs ds003969/ds006110)."""
    out_dir = Path(results_dir)
    cohort_psi = load_bids_dataset(
        "ds006110", data_root, task_mode="ses01_vs_ses02", max_subjects=max_subjects
    )
    ep_psi = assemble_epoched_cohort(cohort_psi, l_freq=1.0, h_freq=45.0, apply_car=True)
    X_psi_bp = extract_log_bandpower(ep_psi.data_v, sfreq=ep_psi.sfreq, h_freq=45.0)
    X_psi_cov = extract_log_cov_tangent(ep_psi.data_v)
    X_psi_volt = extract_raw_volt_spatial_energies(ep_psi.data_v, sfreq=ep_psi.sfreq, h_freq=45.0)

    # 1. Within-ds006110 session classification (ses-01 vs ses-02) under subject-group CV.
    psi_bp_seeds: list[dict[str, Any]] = []
    psi_cov_seeds: list[dict[str, Any]] = []
    psi_audit: dict[str, Any] = {}
    for seed in seeds:
        folds = make_subject_group_cv(ep_psi.subjects, ep_psi.labels, n_splits=5, seed=seed)
        if seed == seeds[0]:
            psi_audit = audit_cv_protocol(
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
            n_classes=2,
            group_disjoint=True,
            seed=seed,
        )
        r_cov = _evaluate_cv_model(
            "LogCovTangentLogReg",
            folds,
            ep_psi,
            {"log_cov": X_psi_cov},
            n_classes=2,
            group_disjoint=True,
            seed=seed,
        )
        psi_bp_seeds.append(r_bp["metrics"])
        psi_cov_seeds.append(r_cov["metrics"])

    # 2. Cross-dataset OOD: ds004504 (ID) vs ds003969 & ds006110 (OOD).
    cohort_id = load_bids_dataset(
        "ds004504", data_root, task_mode="3class", max_subjects=max_subjects
    )
    cohort_med = load_bids_dataset(
        "ds003969", data_root, task_mode="med_vs_think", max_subjects=max_subjects
    )
    ep_id = assemble_epoched_cohort(cohort_id, l_freq=1.0, h_freq=45.0, apply_car=True)
    ep_med = assemble_epoched_cohort(cohort_med, l_freq=1.0, h_freq=45.0, apply_car=True)

    X_id_bp = extract_log_bandpower(ep_id.data_v, sfreq=ep_id.sfreq, h_freq=45.0)
    X_med_bp = extract_log_bandpower(ep_med.data_v, sfreq=ep_med.sfreq, h_freq=45.0)
    X_id_volt = extract_raw_volt_spatial_energies(ep_id.data_v, sfreq=ep_id.sfreq, h_freq=45.0)
    X_med_volt = extract_raw_volt_spatial_energies(ep_med.data_v, sfreq=ep_med.sfreq, h_freq=45.0)

    id_folds = make_subject_group_cv(ep_id.subjects, ep_id.labels, n_splits=5, seed=seeds[0])
    id_tr, id_te = id_folds[0]

    # Fit LogReg strictly on ID training fold for MSP logits and train-scaled embeddings.
    lr_med = fit_predict_logreg(
        X_id_bp[id_tr], ep_id.labels[id_tr], None, X_id_bp[id_te], seed=seeds[0]
    )
    lr_ood_med = fit_predict_logreg(
        X_id_bp[id_tr], ep_id.labels[id_tr], None, X_med_bp, seed=seeds[0]
    )
    lr_ood_psi = fit_predict_logreg(
        X_id_bp[id_tr], ep_id.labels[id_tr], None, X_psi_bp, seed=seeds[0]
    )

    cross_ood = {
        "ds004504_id_vs_ds003969_ood": {
            "log_bandpower": run_ood_audit_suite(
                lr_med["train_embeddings"],
                ep_id.labels[id_tr],
                lr_med["test_embeddings"],
                lr_ood_med["test_embeddings"],
                id_logits=lr_med["logits"],
                ood_logits=lr_ood_med["logits"],
            ),
            "raw_volt_spatial_energies": run_ood_audit_suite(
                X_id_volt[id_tr],
                ep_id.labels[id_tr],
                X_id_volt[id_te],
                X_med_volt,
            ),
        },
        "ds004504_id_vs_ds006110_ood": {
            "log_bandpower": run_ood_audit_suite(
                lr_med["train_embeddings"],
                ep_id.labels[id_tr],
                lr_med["test_embeddings"],
                lr_ood_psi["test_embeddings"],
                id_logits=lr_med["logits"],
                ood_logits=lr_ood_psi["logits"],
            ),
            "raw_volt_spatial_energies": run_ood_audit_suite(
                X_id_volt[id_tr],
                ep_id.labels[id_tr],
                X_id_volt[id_te],
                X_psi_volt,
            ),
        },
    }

    csv_meta = _write_epoch_metadata_csv(out_dir / "ds006110_epochs_meta.csv", ep_psi)
    payload = {
        "dataset_id": "ds006110",
        "data_source": "REAL_OPENNEURO:ds004504+ds003969+ds006110",
        "seeds": list(seeds),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "qc_summary": ep_psi.qc_summary,
        "metadata_csv": csv_meta,
        "session_shift_audit": psi_audit,
        "session_shift_results": {
            "BandPowerLogReg": summarize_across_seeds(psi_bp_seeds),
            "LogCovTangentLogReg": summarize_across_seeds(psi_cov_seeds),
        },
        "cross_dataset_ood": cross_ood,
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
) -> dict[str, Any]:
    """Run all three real OpenNeuro benchmarks and write a combined summary JSON."""
    r1 = run_ds004504_benchmark(
        data_root,
        results_dir,
        seeds=seeds,
        max_subjects=max_subjects,
        include_ablation=include_ablation,
        include_dl=include_dl,
    )
    r2 = run_ds003969_benchmark(
        data_root,
        results_dir,
        seeds=seeds,
        max_subjects=max_subjects,
        include_ablation=include_ablation,
        include_dl=include_dl,
    )
    r3 = run_ds006110_ood_benchmark(
        data_root,
        results_dir,
        seeds=seeds,
        max_subjects=max_subjects,
    )
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(seeds),
        "ds004504": r1["tasks"],
        "ds003969": r2["protocols"],
        "ds006110_ood": r3["cross_dataset_ood"],
    }
    _write_json(Path(results_dir) / "summary.json", summary)
    return summary
