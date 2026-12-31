"""Split protocols and mandatory eeg-leakguard leakage & guard-band audits."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from eeg_leakguard import (
    AuditStatus,
    ExitCode,
    audit_cv_splits,
    audit_guard_band_curve,
    audit_overlap,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

DEFAULT_GUARD_BANDS_SEC: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0, 30.0)


def audit_result_exit_code(result: Any) -> int:
    """Map an ``eeg_leakguard`` audit result status to its canonical CLI exit code."""
    status = getattr(result, "status", None)
    if status == AuditStatus.FAIL:
        return int(ExitCode.LEAKAGE_DETECTED)
    return int(ExitCode.OK)


def make_random_epoch_cv(
    n_samples: int,
    labels: Sequence[int] | np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Intentionally leaky epoch-level stratified K-fold CV comparator."""
    y = np.asarray(labels, dtype=np.int64)
    if y.shape[0] != n_samples:
        raise ValueError(f"Expected {n_samples} labels, got {y.shape[0]}.")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    indices = np.arange(n_samples)
    return [(tr, te) for tr, te in skf.split(indices, y)]


def make_subject_group_cv(
    subjects: Sequence[str] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leak-free subject-grouped stratified K-fold CV using ``StratifiedGroupKFold``."""
    groups = np.asarray(subjects, dtype=str)
    y = np.asarray(labels, dtype=np.int64)
    if groups.shape[0] != y.shape[0]:
        raise ValueError(f"subjects ({groups.shape[0]}) and labels ({y.shape[0]}) length mismatch.")
    n_unique = len(set(groups.tolist()))
    eff_splits = min(n_splits, n_unique)
    if eff_splits < 2:
        raise ValueError(f"Need at least 2 unique subjects for grouped CV, got {n_unique}.")
    sgkf = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
    indices = np.arange(y.shape[0])
    return [(tr, te) for tr, te in sgkf.split(indices, y, groups)]


def make_within_subject_temporal_split(
    starts: Sequence[float] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    *,
    train_frac: float = 0.6,
) -> np.ndarray:
    """Create a contiguous chronological train/test split within each recording group."""
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}.")
    starts_arr = np.asarray(starts, dtype=np.float64)
    groups_arr = np.asarray(groups, dtype=str)
    if starts_arr.shape[0] != groups_arr.shape[0]:
        raise ValueError("starts and groups must have identical lengths.")

    splits = np.full(starts_arr.shape[0], "train", dtype="<U5")
    for grp in sorted(set(groups_arr.tolist())):
        idx = np.flatnonzero(groups_arr == grp)
        order = idx[np.argsort(starts_arr[idx], kind="mergesort")]
        if len(order) < 2:
            splits[order] = "train"
            continue
        n_train = max(1, min(len(order) - 1, int(np.floor(len(order) * train_frac))))
        splits[order[:n_train]] = "train"
        splits[order[n_train:]] = "test"
    return splits


def audit_cv_protocol(
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    subjects: Sequence[str] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    sessions: Sequence[str] | np.ndarray | None = None,
    blocks: Sequence[str] | np.ndarray | None = None,
    starts: Sequence[float] | np.ndarray | None = None,
    ends: Sequence[float] | np.ndarray | None = None,
    groups: Sequence[str] | np.ndarray | None = None,
    guard_band: float = 0.0,
) -> dict[str, Any]:
    """Audit CV folds using ``eeg_leakguard.audit_cv_splits`` and optional overlap audit."""
    subj_arr = np.asarray(subjects, dtype=str)
    y_arr = np.asarray(labels, dtype=np.int64)
    n_samples = int(y_arr.shape[0])

    # Scope session/block IDs by subject when passed (without double-prefixing)
    # so distinct subjects sharing "ses-01" are not flagged as cross-subject overlap.
    scoped_sessions = (
        np.asarray(
            [
                str(ses) if str(ses).startswith(f"{s}__") else f"{s}__{ses}"
                for s, ses in zip(subj_arr, sessions, strict=True)
            ],
            dtype=str,
        )
        if sessions is not None
        else None
    )
    scoped_blocks = (
        np.asarray(
            [
                str(blk) if str(blk).startswith(f"{s}__") else f"{s}__{blk}"
                for s, blk in zip(subj_arr, blocks, strict=True)
            ],
            dtype=str,
        )
        if blocks is not None
        else None
    )

    split_res = audit_cv_splits(
        folds,
        n_samples=n_samples,
        subjects=subj_arr,
        sessions=scoped_sessions,
        blocks=scoped_blocks,
        labels=y_arr,
        require_subject_disjoint=True,
        require_session_disjoint=scoped_sessions is not None,
        require_block_disjoint=scoped_blocks is not None,
    )

    overlap_summary: dict[str, Any] | None = None
    overlap_all_folds: dict[str, Any] | None = None
    overlap_exit = int(ExitCode.OK)
    if starts is not None and ends is not None and folds:
        starts_arr = np.asarray(starts, dtype=np.float64)
        ends_arr = np.asarray(ends, dtype=np.float64)
        groups_arr = np.asarray(groups, dtype=str) if groups is not None else subj_arr
        per_fold_ov: list[dict[str, Any]] = []
        for fi, (tr_idx, te_idx) in enumerate(folds):
            fold_splits = np.full(n_samples, "unused", dtype="<U6")
            fold_splits[np.asarray(tr_idx, dtype=np.int64)] = "train"
            fold_splits[np.asarray(te_idx, dtype=np.int64)] = "test"
            ov_res = audit_overlap(
                fold_splits,
                starts=starts_arr,
                ends=ends_arr,
                groups=groups_arr,
                guard_band=guard_band,
            )
            f_exit = audit_result_exit_code(ov_res)
            if f_exit == int(ExitCode.LEAKAGE_DETECTED):
                overlap_exit = int(ExitCode.LEAKAGE_DETECTED)
            per_fold_ov.append(
                {
                    "fold": int(fi),
                    "status": ov_res.status.value,
                    "exit_code": f_exit,
                    "cross_split_interval_overlaps": int(ov_res.cross_split_interval_overlaps),
                    "max_overlap_duration": float(ov_res.max_overlap_duration),
                    "guard_band_violations": int(ov_res.guard_band_violations),
                }
            )
        overlap_summary = {
            k: v for k, v in per_fold_ov[0].items() if k != "fold"
        }
        overlap_all_folds = {
            "status": (
                AuditStatus.FAIL.value
                if overlap_exit == int(ExitCode.LEAKAGE_DETECTED)
                else AuditStatus.PASS.value
            ),
            "exit_code": overlap_exit,
            "n_folds_audited": len(per_fold_ov),
            "n_folds_with_overlap": sum(
                1 for r in per_fold_ov if r["cross_split_interval_overlaps"] > 0
            ),
            "total_cross_split_interval_overlaps": sum(
                r["cross_split_interval_overlaps"] for r in per_fold_ov
            ),
            "max_cross_split_interval_overlaps": max(
                r["cross_split_interval_overlaps"] for r in per_fold_ov
            ),
            "max_overlap_duration": max(r["max_overlap_duration"] for r in per_fold_ov),
            "total_guard_band_violations": sum(r["guard_band_violations"] for r in per_fold_ov),
            "per_fold": per_fold_ov,
        }

    split_exit = audit_result_exit_code(split_res)
    overall_exit = (
        int(ExitCode.LEAKAGE_DETECTED)
        if (
            split_exit == int(ExitCode.LEAKAGE_DETECTED)
            or overlap_exit == int(ExitCode.LEAKAGE_DETECTED)
        )
        else int(ExitCode.OK)
    )
    overall_status = (
        AuditStatus.FAIL.value
        if overall_exit == int(ExitCode.LEAKAGE_DETECTED)
        else split_res.status.value
    )

    return {
        "status": overall_status,
        "exit_code": overall_exit,
        "split_exit_code": split_exit,
        "n_folds": int(split_res.n_folds),
        "subject_overlaps": dict(split_res.subject_overlaps),
        "session_overlaps": dict(split_res.session_overlaps),
        "block_overlaps": dict(split_res.block_overlaps),
        "single_class_splits": list(split_res.single_class_splits),
        "overlap_fold0": overlap_summary,
        "overlap_all_folds": overlap_all_folds,
    }


def audit_temporal_protocol(
    starts: Sequence[float] | np.ndarray,
    ends: Sequence[float] | np.ndarray,
    splits: Sequence[str] | np.ndarray,
    groups: Sequence[str] | np.ndarray,
    *,
    guard_bands: Sequence[float] = DEFAULT_GUARD_BANDS_SEC,
    y_true: Sequence[int] | np.ndarray | None = None,
    y_pred: Sequence[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit within-subject temporal split overlap and sweep guard-band curve."""
    starts_arr = np.asarray(starts, dtype=np.float64)
    ends_arr = np.asarray(ends, dtype=np.float64)
    splits_arr = np.asarray(splits, dtype=str)
    groups_arr = np.asarray(groups, dtype=str)

    ov_res = audit_overlap(
        splits_arr,
        starts=starts_arr,
        ends=ends_arr,
        groups=groups_arr,
        guard_band=0.0,
    )
    curve = audit_guard_band_curve(
        starts_arr,
        ends_arr,
        splits_arr,
        guard_bands,
        groups=groups_arr,
        eval_split="test",
        y_true=y_true,
        y_pred=y_pred,
    )
    return {
        "status": ov_res.status.value,
        "exit_code": audit_result_exit_code(ov_res),
        "cross_split_interval_overlaps": int(ov_res.cross_split_interval_overlaps),
        "max_overlap_duration": float(ov_res.max_overlap_duration),
        "guard_band_curve": curve,
    }
