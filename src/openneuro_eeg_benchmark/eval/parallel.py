"""Process-parallel fold execution and cohort subsetting helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

from openneuro_eeg_benchmark.data.bids_loader import LoadedCohort
from openneuro_eeg_benchmark.features.preprocess import EpochedCohort
from openneuro_eeg_benchmark.models.baselines import (
    fit_predict_eegnet_torch,
    fit_predict_spec_cnn_with_occlusion,
)

TORCH_MODEL_NAMES: frozenset[str] = frozenset({"CompactEEGNet", "SpectrogramCNN"})


def resolve_fold_workers(fold_workers: int | None = None) -> int:
    """Resolve CV fold worker count from explicit arg, env var, or default (1)."""
    if fold_workers is not None:
        return max(1, int(fold_workers))
    env_val = os.environ.get("OPENNEURO_FOLD_WORKERS")
    if env_val and env_val.strip().isdigit():
        return max(1, int(env_val.strip()))
    return 1


def resolve_worker_torch_threads(
    fold_workers: int,
    torch_threads: int | None = None,
) -> int:
    """Choose per-worker PyTorch intra-op thread count without oversubscribing cores."""
    if torch_threads is not None:
        return max(1, int(torch_threads))
    env_val = os.environ.get("OPENNEURO_TORCH_THREADS")
    if env_val and env_val.strip().isdigit():
        return max(1, int(env_val.strip()))
    logical = os.cpu_count() or 4
    if fold_workers <= 1:
        return min(8, max(1, logical // 4))
    physical_est = max(1, logical // 2)
    return max(1, min(4, physical_est // max(1, fold_workers)))


def _init_torch_worker(torch_threads: int) -> None:
    """Pin BLAS/OpenMP/PyTorch thread counts inside each spawned fold worker."""
    nt = str(max(1, int(torch_threads)))
    os.environ["OPENNEURO_TORCH_THREADS"] = nt
    os.environ["OMP_NUM_THREADS"] = nt
    os.environ["MKL_NUM_THREADS"] = nt
    os.environ["OPENBLAS_NUM_THREADS"] = nt


def _run_eegnet_fold_worker(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Top-level picklable worker for a single ``CompactEEGNet`` CV fold."""
    fold_i = int(payload["fold_i"])
    if payload.get("torch_threads") is not None:
        os.environ["OPENNEURO_TORCH_THREADS"] = str(int(payload["torch_threads"]))
    out = fit_predict_eegnet_torch(
        payload["X_fit"],
        payload["y_fit"],
        payload["X_val"],
        payload["y_val"],
        payload["X_test"],
        n_classes=int(payload["n_classes"]),
        seed=int(payload["seed"]),
    )
    return fold_i, out


def _run_speccnn_fold_worker(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Top-level picklable worker for a single ``SpectrogramCNN`` CV fold."""
    fold_i = int(payload["fold_i"])
    if payload.get("torch_threads") is not None:
        os.environ["OPENNEURO_TORCH_THREADS"] = str(int(payload["torch_threads"]))
    out = fit_predict_spec_cnn_with_occlusion(
        payload["X_fit"],
        payload["y_fit"],
        payload["X_val"],
        payload["y_val"],
        payload["X_test"],
        payload["y_test"],
        n_classes=int(payload["n_classes"]),
        freqs_hz=payload["freqs_hz"],
        seed=int(payload["seed"]),
    )
    return fold_i, out


def _build_fold_payload(
    model_name: str,
    *,
    fold_i: int,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    te_idx: np.ndarray,
    epoched: EpochedCohort,
    features: Mapping[str, Any],
    n_classes: int,
    seed: int,
    torch_threads: int,
) -> dict[str, Any]:
    """Slice only this fold's float32 arrays to minimize spawn/IPC pickle overhead."""
    y = epoched.labels
    has_val = len(val_idx) > 0
    if model_name == "CompactEEGNet":
        src = epoched.data_v
        return {
            "fold_i": int(fold_i),
            "torch_threads": int(torch_threads),
            "n_classes": int(n_classes),
            "seed": int(seed + fold_i),
            "X_fit": np.ascontiguousarray(src[fit_idx], dtype=np.float32),
            "y_fit": np.ascontiguousarray(y[fit_idx], dtype=np.int64),
            "X_val": np.ascontiguousarray(src[val_idx], dtype=np.float32) if has_val else None,
            "y_val": np.ascontiguousarray(y[val_idx], dtype=np.int64) if has_val else None,
            "X_test": np.ascontiguousarray(src[te_idx], dtype=np.float32),
        }
    if model_name == "SpectrogramCNN":
        specs = features["specs"]
        return {
            "fold_i": int(fold_i),
            "torch_threads": int(torch_threads),
            "n_classes": int(n_classes),
            "seed": int(seed + fold_i),
            "X_fit": np.ascontiguousarray(specs[fit_idx], dtype=np.float32),
            "y_fit": np.ascontiguousarray(y[fit_idx], dtype=np.int64),
            "X_val": np.ascontiguousarray(specs[val_idx], dtype=np.float32) if has_val else None,
            "y_val": np.ascontiguousarray(y[val_idx], dtype=np.int64) if has_val else None,
            "X_test": np.ascontiguousarray(specs[te_idx], dtype=np.float32),
            "y_test": np.ascontiguousarray(y[te_idx], dtype=np.int64),
            "freqs_hz": np.ascontiguousarray(features["freqs_hz"], dtype=np.float64),
        }
    raise ValueError(f"Unsupported parallel torch model: {model_name!r}")


def run_torch_folds_parallel(
    model_name: str,
    runnable_folds: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    epoched: EpochedCohort,
    features: Mapping[str, Any],
    *,
    n_classes: int,
    seed: int,
    fold_workers: int,
    torch_threads: int | None = None,
) -> dict[int, dict[str, Any]]:
    """Run independent PyTorch CV folds concurrently with isolated per-fold RNG seeds."""
    if model_name not in TORCH_MODEL_NAMES:
        raise ValueError(f"Model {model_name!r} is not configured for process-parallel folds.")
    n_workers = max(1, min(int(fold_workers), len(runnable_folds)))
    per_worker_threads = resolve_worker_torch_threads(n_workers, torch_threads=torch_threads)
    worker_fn = (
        _run_eegnet_fold_worker if model_name == "CompactEEGNet" else _run_speccnn_fold_worker
    )

    results: dict[int, dict[str, Any]] = {}
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_torch_worker,
        initargs=(per_worker_threads,),
    ) as executor:
        futures = []
        for fold_i, fit_idx, val_idx, te_idx in runnable_folds:
            payload = _build_fold_payload(
                model_name,
                fold_i=fold_i,
                fit_idx=fit_idx,
                val_idx=val_idx,
                te_idx=te_idx,
                epoched=epoched,
                features=features,
                n_classes=n_classes,
                seed=seed,
                torch_threads=per_worker_threads,
            )
            futures.append(executor.submit(worker_fn, payload))
        for fut in futures:
            fold_i, out = fut.result()
            results[int(fold_i)] = out
    return results


def subset_ds004504_ad_vs_cn(
    cohort_3class: LoadedCohort,
    ep_3class: EpochedCohort,
    feat_3class: Mapping[str, Any],
) -> tuple[LoadedCohort, EpochedCohort, dict[str, Any]]:
    """Derive exact ``ad_vs_cn`` cohort, epochs, and features from loaded ``3class`` data.

    In ``ds004504`` ``3class``, labels are ``0: AD, 1: FTD, 2: CN``.
    In ``ad_vs_cn``, labels are remapped to ``0: CN, 1: AD``.
    """
    if cohort_3class.dataset_id != "ds004504" or cohort_3class.task_mode != "3class":
        raise ValueError(
            "subset_ds004504_ad_vs_cn requires ds004504 cohort with task_mode='3class'."
        )

    label_remap = {0: (1, "AD"), 2: (0, "CN")}
    new_recordings = []
    new_kept_masks: dict[str, np.ndarray] = {}
    new_rec_idx = 0

    for old_idx, rec in enumerate(cohort_3class.recordings):
        if rec.label not in label_remap:
            continue
        new_label, new_label_name = label_remap[rec.label]
        new_recordings.append(replace(rec, label=new_label, label_name=new_label_name))
        old_key = f"{old_idx}:{rec.subject}/{rec.session}/{rec.block}"
        new_key = f"{new_rec_idx}:{rec.subject}/{rec.session}/{rec.block}"
        if old_key in ep_3class.kept_masks:
            new_kept_masks[new_key] = ep_3class.kept_masks[old_key].copy()
        new_rec_idx += 1

    ftd_subjects = {rec.subject for rec in cohort_3class.recordings if rec.label == 1}
    new_qc_records: list[dict[str, Any]] = []
    for rec_qc in cohort_3class.qc_records:
        subj = rec_qc.get("subject")
        if subj is not None and subj in ftd_subjects:
            new_qc_records.append(
                {
                    "dataset_id": rec_qc.get("dataset_id", "ds004504"),
                    "subject": subj,
                    "session": rec_qc.get("session"),
                    "task": rec_qc.get("task"),
                    "path": rec_qc.get("path"),
                    "status": "skipped",
                    "reason": "excluded_group:F",
                }
            )
        else:
            new_qc_records.append(dict(rec_qc))

    cohort_sub = LoadedCohort(
        dataset_id="ds004504",
        task_mode="ad_vs_cn",
        recordings=new_recordings,
        qc_records=new_qc_records,
        channel_names=cohort_3class.channel_names,
        class_names={0: "CN", 1: "AD"},
        dataset_doi=cohort_3class.dataset_doi,
        how_to_acknowledge=cohort_3class.how_to_acknowledge,
        dataset_description=cohort_3class.dataset_description,
    )

    ep_mask = np.isin(ep_3class.labels, (0, 2))
    if not np.any(ep_mask):
        raise RuntimeError("No AD/CN epochs found when subsetting ds004504 3class cohort.")
    new_labels = np.where(ep_3class.labels[ep_mask] == 0, 1, 0).astype(np.int64)

    n_total_before = sum(int(m.shape[0]) for m in new_kept_masks.values())
    n_kept = int(np.count_nonzero(ep_mask))
    n_rec_kept = len(new_kept_masks)
    qc_summary = dict(ep_3class.qc_summary)
    qc_summary.update(
        {
            "n_recordings_input": len(new_recordings),
            "n_recordings_kept": n_rec_kept,
            "n_recordings_dropped": len(new_recordings) - n_rec_kept,
            "n_epochs_total_before_reject": n_total_before,
            "n_epochs_rejected_ptp": max(0, n_total_before - n_kept),
            "n_epochs_kept": n_kept,
        }
    )

    ep_sub = EpochedCohort(
        dataset_id="ds004504",
        task_mode="ad_vs_cn",
        data_v=np.ascontiguousarray(ep_3class.data_v[ep_mask]),
        sfreq=ep_3class.sfreq,
        starts=ep_3class.starts[ep_mask].copy(),
        ends=ep_3class.ends[ep_mask].copy(),
        timestamps=ep_3class.timestamps[ep_mask].copy(),
        labels=new_labels,
        subjects=ep_3class.subjects[ep_mask].copy(),
        sessions=ep_3class.sessions[ep_mask].copy(),
        blocks=ep_3class.blocks[ep_mask].copy(),
        recording_groups=ep_3class.recording_groups[ep_mask].copy(),
        class_names={0: "CN", 1: "AD"},
        qc_summary=qc_summary,
        kept_masks=new_kept_masks,
        epoch_metadata={k: v[ep_mask].copy() for k, v in ep_3class.epoch_metadata.items()},
    )

    feat_sub: dict[str, Any] = {
        "log_bp": np.ascontiguousarray(feat_3class["log_bp"][ep_mask]),
        "log_cov": np.ascontiguousarray(feat_3class["log_cov"][ep_mask]),
    }
    if "specs" in feat_3class:
        feat_sub["specs"] = np.ascontiguousarray(feat_3class["specs"][ep_mask])
    if "freqs_hz" in feat_3class:
        feat_sub["freqs_hz"] = feat_3class["freqs_hz"].copy()

    return cohort_sub, ep_sub, feat_sub
