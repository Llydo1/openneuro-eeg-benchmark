"""Process-parallel fold execution (SharedMemory zero-copy) and cohort subsetting helpers."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from dataclasses import replace
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np

from openneuro_eeg_benchmark.data.bids_loader import LoadedCohort
from openneuro_eeg_benchmark.features.preprocess import EpochedCohort
from openneuro_eeg_benchmark.models.baselines import (
    fit_predict_eegnet_torch,
    fit_predict_spec_cnn_with_occlusion,
)

TORCH_MODEL_NAMES: frozenset[str] = frozenset({"CompactEEGNet", "SpectrogramCNN"})
_COMPACT_OUT_KEYS: tuple[str, ...] = (
    "logits",
    "probs",
    "preds",
    "val_logits",
    "val_probs",
    "band_occlusion",
)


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


def _slice_from_shared_memory(
    payload: Mapping[str, Any],
    *,
    include_y_test: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
    np.ndarray | None,
]:
    """Attach read-only to shared ``X``/``y``, slice this fold, and close handles immediately."""
    shm_x = SharedMemory(name=str(payload["shm_x_name"]))
    shm_y = SharedMemory(name=str(payload["shm_y_name"]))
    x_arr: np.ndarray | None = None
    y_arr: np.ndarray | None = None
    try:
        x_arr = np.ndarray(payload["x_shape"], dtype=np.float32, buffer=shm_x.buf)
        x_arr.setflags(write=False)
        y_arr = np.ndarray(payload["y_shape"], dtype=np.int64, buffer=shm_y.buf)
        y_arr.setflags(write=False)

        fit_idx = payload["fit_idx"]
        val_idx = payload["val_idx"]
        te_idx = payload["te_idx"]
        has_val = len(val_idx) > 0

        X_fit = np.ascontiguousarray(x_arr[fit_idx], dtype=np.float32)
        y_fit = np.ascontiguousarray(y_arr[fit_idx], dtype=np.int64)
        X_val = np.ascontiguousarray(x_arr[val_idx], dtype=np.float32) if has_val else None
        y_val = np.ascontiguousarray(y_arr[val_idx], dtype=np.int64) if has_val else None
        X_test = np.ascontiguousarray(x_arr[te_idx], dtype=np.float32)
        y_test = (
            np.ascontiguousarray(y_arr[te_idx], dtype=np.int64) if include_y_test else None
        )
        return X_fit, y_fit, X_val, y_val, X_test, y_test
    finally:
        # Release ndarray buffer views before closing SharedMemory (avoids BufferError).
        del x_arr
        del y_arr
        with suppress(BufferError):
            shm_x.close()
        with suppress(BufferError):
            shm_y.close()


def _compact_output(out: Mapping[str, Any]) -> dict[str, Any]:
    """Strip unused large embeddings/train logits before returning over the IPC queue."""
    return {k: out[k] for k in _COMPACT_OUT_KEYS if k in out}


def _run_eegnet_fold_worker(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Top-level picklable worker for a single ``CompactEEGNet`` CV fold via SharedMemory."""
    fold_i = int(payload["fold_i"])
    if payload.get("torch_threads") is not None:
        os.environ["OPENNEURO_TORCH_THREADS"] = str(int(payload["torch_threads"]))
    X_fit, y_fit, X_val, y_val, X_test, _y_test = _slice_from_shared_memory(
        payload, include_y_test=False
    )
    kwargs: dict[str, Any] = {
        "n_classes": int(payload["n_classes"]),
        "seed": int(payload["seed"]),
        "inplace": True,
    }
    if payload.get("max_epochs") is not None:
        kwargs["max_epochs"] = int(payload["max_epochs"])
    out = fit_predict_eegnet_torch(X_fit, y_fit, X_val, y_val, X_test, **kwargs)
    return fold_i, _compact_output(out)


def _run_speccnn_fold_worker(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Top-level picklable worker for a single ``SpectrogramCNN`` CV fold via SharedMemory."""
    fold_i = int(payload["fold_i"])
    if payload.get("torch_threads") is not None:
        os.environ["OPENNEURO_TORCH_THREADS"] = str(int(payload["torch_threads"]))
    X_fit, y_fit, X_val, y_val, X_test, y_test = _slice_from_shared_memory(
        payload, include_y_test=True
    )
    kwargs: dict[str, Any] = {
        "n_classes": int(payload["n_classes"]),
        "freqs_hz": payload["freqs_hz"],
        "seed": int(payload["seed"]),
        "inplace": True,
    }
    if payload.get("max_epochs") is not None:
        kwargs["max_epochs"] = int(payload["max_epochs"])
    out = fit_predict_spec_cnn_with_occlusion(
        X_fit, y_fit, X_val, y_val, X_test, y_test, **kwargs
    )
    return fold_i, _compact_output(out)


def _create_shared_arrays(
    x_src: np.ndarray,
    y_src: np.ndarray,
) -> tuple[SharedMemory, tuple[int, ...], SharedMemory, tuple[int, ...]]:
    """Allocate one shared float32 ``X`` and one int64 ``y``, copying ``X`` in small chunks."""
    x_shape = tuple(int(d) for d in x_src.shape)
    y_shape = tuple(int(d) for d in y_src.shape)
    x_nbytes = int(np.prod(x_shape)) * np.dtype(np.float32).itemsize
    y_nbytes = int(np.prod(y_shape)) * np.dtype(np.int64).itemsize

    shm_x: SharedMemory | None = None
    shm_y: SharedMemory | None = None
    x_buf: np.ndarray | None = None
    y_buf: np.ndarray | None = None
    try:
        shm_x = SharedMemory(create=True, size=max(1, x_nbytes))
        x_buf = np.ndarray(x_shape, dtype=np.float32, buffer=shm_x.buf)
        chunk = 256
        for start in range(0, x_shape[0], chunk):
            x_buf[start : start + chunk] = x_src[start : start + chunk]
        del x_buf
        x_buf = None

        shm_y = SharedMemory(create=True, size=max(1, y_nbytes))
        y_buf = np.ndarray(y_shape, dtype=np.int64, buffer=shm_y.buf)
        y_buf[:] = y_src
        del y_buf
        y_buf = None
        return shm_x, x_shape, shm_y, y_shape
    except BaseException:
        del x_buf
        del y_buf
        for shm in (shm_x, shm_y):
            if shm is not None:
                _close_and_unlink(shm)
        raise


def _close_and_unlink(shm: SharedMemory) -> None:
    """Safely close and unlink a ``SharedMemory`` segment across Windows and POSIX."""
    try:
        shm.close()
    finally:
        with suppress(FileNotFoundError):
            shm.unlink()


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
    max_epochs: int | None = None,
    _shm_names_out: list[str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Run independent PyTorch CV folds concurrently using zero-copy ``SharedMemory``."""
    if model_name not in TORCH_MODEL_NAMES:
        raise ValueError(f"Model {model_name!r} is not configured for process-parallel folds.")
    n_workers = max(1, min(int(fold_workers), len(runnable_folds)))
    per_worker_threads = resolve_worker_torch_threads(n_workers, torch_threads=torch_threads)
    if model_name == "CompactEEGNet":
        x_src = epoched.data_v
        worker_fn = _run_eegnet_fold_worker
        freqs_hz = None
    else:
        x_src = features["specs"]
        worker_fn = _run_speccnn_fold_worker
        freqs_hz = np.ascontiguousarray(features["freqs_hz"], dtype=np.float64)

    shm_x, x_shape, shm_y, y_shape = _create_shared_arrays(x_src, epoched.labels)
    if _shm_names_out is not None:
        _shm_names_out.extend([shm_x.name, shm_y.name])

    results: dict[int, dict[str, Any]] = {}
    try:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_torch_worker,
            initargs=(per_worker_threads,),
        ) as executor:
            futures = []
            for fold_i, fit_idx, val_idx, te_idx in runnable_folds:
                payload: dict[str, Any] = {
                    "fold_i": int(fold_i),
                    "torch_threads": int(per_worker_threads),
                    "n_classes": int(n_classes),
                    "seed": int(seed + fold_i),
                    "max_epochs": int(max_epochs) if max_epochs is not None else None,
                    "shm_x_name": shm_x.name,
                    "x_shape": x_shape,
                    "shm_y_name": shm_y.name,
                    "y_shape": y_shape,
                    "fit_idx": np.ascontiguousarray(fit_idx, dtype=np.int64),
                    "val_idx": np.ascontiguousarray(val_idx, dtype=np.int64),
                    "te_idx": np.ascontiguousarray(te_idx, dtype=np.int64),
                }
                if freqs_hz is not None:
                    payload["freqs_hz"] = freqs_hz
                futures.append(executor.submit(worker_fn, payload))
            for fut in futures:
                fold_i, out = fut.result()
                results[int(fold_i)] = out
    finally:
        _close_and_unlink(shm_x)
        _close_and_unlink(shm_y)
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
