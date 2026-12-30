"""Metrics, paired bootstrap CIs, and eeg-leakguard calibration / OOD audit helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from eeg_leakguard import audit_calibration, audit_ood
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    probs: np.ndarray,
    preds: Sequence[int] | np.ndarray,
    *,
    subjects: Sequence[str] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute balanced accuracy, macro-F1, ROC-AUC, and subject-level accuracy stats."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    yhat = np.asarray(preds, dtype=np.int64)

    bal_acc = float(balanced_accuracy_score(y, yhat))
    macro_f1 = float(f1_score(y, yhat, average="macro", zero_division=0))

    n_classes = int(p.shape[1]) if p.ndim == 2 else 2
    unique_classes = np.unique(y)
    roc_auc: float | None = None
    if unique_classes.size >= 2 and p.ndim == 2:
        try:
            if n_classes == 2:
                roc_auc = float(roc_auc_score(y, p[:, 1]))
            else:
                roc_auc = float(
                    roc_auc_score(
                        y,
                        p,
                        multi_class="ovr",
                        average="macro",
                        labels=list(range(n_classes)),
                    )
                )
        except ValueError:
            roc_auc = None

    subj_acc_mean: float | None = None
    subj_acc_std: float | None = None
    n_subjects = 0
    if subjects is not None:
        subj_arr = np.asarray(subjects, dtype=str)
        unique_subj = sorted(set(subj_arr.tolist()))
        n_subjects = len(unique_subj)
        per_subj = [
            float(np.mean(yhat[subj_arr == s] == y[subj_arr == s])) for s in unique_subj
        ]
        if per_subj:
            subj_acc_mean = float(np.mean(per_subj))
            subj_acc_std = float(np.std(per_subj, ddof=0))

    return {
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "subject_level_acc_mean": subj_acc_mean,
        "subject_level_acc_std": subj_acc_std,
        "n_samples": int(y.shape[0]),
        "n_subjects": n_subjects,
    }


def paired_bootstrap_ci(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | None]:
    """Compute paired bootstrap 95% confidence interval for ``mean(values_a - values_b)``."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape} and {b.shape}.")
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a[valid] - b[valid]
    if diff.size == 0:
        return {"mean_diff": None, "ci_low": None, "ci_high": None, "n_pairs": 0}
    point = float(np.mean(diff))
    if diff.size == 1:
        return {"mean_diff": point, "ci_low": point, "ci_high": point, "n_pairs": 1}

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, diff.size, size=(int(n_boot), diff.size))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {"mean_diff": point, "ci_low": lo, "ci_high": hi, "n_pairs": int(diff.size)}


def summarize_across_seeds(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate numeric metric values across seeds into ``mean``, ``std``, and ``n``."""
    if not records:
        return {}
    keys = sorted({k for rec in records for k in rec})
    summary: dict[str, dict[str, Any]] = {}
    for key in keys:
        vals: list[float] = []
        for rec in records:
            val = rec.get(key)
            if isinstance(val, bool) or val is None:
                continue
            if isinstance(val, (int, float)) and np.isfinite(val):
                vals.append(float(val))
        if vals:
            summary[key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "n": len(vals),
            }
    return summary


def run_calibration_audit(
    y_true: np.ndarray,
    logits: np.ndarray,
    subjects: np.ndarray,
    *,
    val_logits: np.ndarray | None = None,
    val_y_true: np.ndarray | None = None,
    val_subjects: np.ndarray | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Run ``eeg_leakguard.audit_calibration`` and extract subject-macro & scaling metrics."""
    use_val = (
        val_logits is not None
        and val_y_true is not None
        and val_subjects is not None
        and len(val_y_true) > 0
    )
    if use_val:
        # Ensure zero val-test subject overlap before calling temperature scaling audit.
        overlap = set(np.asarray(val_subjects, dtype=str).tolist()) & set(
            np.asarray(subjects, dtype=str).tolist()
        )
        if overlap:
            use_val = False

    res = audit_calibration(
        y_true=np.asarray(y_true, dtype=np.int64),
        logits=np.asarray(logits, dtype=np.float64),
        subjects=np.asarray(subjects, dtype=str),
        val_logits=np.asarray(val_logits, dtype=np.float64) if use_val else None,
        val_y_true=np.asarray(val_y_true, dtype=np.int64) if use_val else None,
        val_subjects=np.asarray(val_subjects, dtype=str) if use_val else None,
        n_bins=int(n_bins),
    )
    ts_dict = res.temperature_scaling.to_dict() if res.temperature_scaling is not None else None
    return {
        "status": res.status.value,
        "n_samples": int(res.n_samples),
        "n_subjects": int(res.n_subjects),
        "pooled_ece": float(res.pooled_ece),
        "subject_macro_ece": (
            float(res.subject_macro_ece) if res.subject_macro_ece is not None else None
        ),
        "subject_ece_std": float(res.subject_ece_std) if res.subject_ece_std is not None else None,
        "pooled_vs_macro_gap": (
            float(res.pooled_vs_macro_gap) if res.pooled_vs_macro_gap is not None else None
        ),
        "brier_score": float(res.brier_score) if res.brier_score is not None else None,
        "nll": float(res.nll) if res.nll is not None else None,
        "subject_macro_brier": res.summary.get("subject_macro_brier"),
        "subject_macro_nll": res.summary.get("subject_macro_nll"),
        "temperature_scaling": ts_dict,
    }


def _pack_ood_result(res: Any) -> dict[str, Any]:
    return {
        "status": res.status.value,
        "method": res.method,
        "covariance_method": res.covariance_method,
        "feature_dim": int(res.feature_dim),
        "n_train": int(res.n_train),
        "n_id_test": int(res.n_id_test),
        "n_ood_test": int(res.n_ood_test),
        "auroc": float(res.auroc),
        "auprc": float(res.auprc),
        "fpr_at_95_tpr": float(res.fpr_at_95_tpr),
        "shrinkage_alpha": float(res.shrinkage_alpha) if res.shrinkage_alpha is not None else None,
    }


def run_ood_audit_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_id_test: np.ndarray,
    X_ood_test: np.ndarray,
    *,
    id_logits: np.ndarray | None = None,
    ood_logits: np.ndarray | None = None,
    k: int = 10,
) -> dict[str, Any]:
    """Run Mahalanobis (Ledoit-Wolf), kNN-L2, kNN-cosine, and optional MSP via eeg-leakguard."""
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    X_id = np.asarray(X_id_test, dtype=np.float64)
    X_ood = np.asarray(X_ood_test, dtype=np.float64)
    eff_k = max(1, min(int(k), max(1, X_tr.shape[0] - 1)))

    results: dict[str, Any] = {}
    results["mahalanobis_ledoit_wolf"] = _pack_ood_result(
        audit_ood(
            method="mahalanobis",
            X_train=X_tr,
            y_train=y_tr,
            X_id_test=X_id,
            X_ood_test=X_ood,
            covariance_method="ledoit_wolf",
            class_conditional=True,
        )
    )
    results["knn_l2"] = _pack_ood_result(
        audit_ood(
            method="knn",
            X_train=X_tr,
            X_id_test=X_id,
            X_ood_test=X_ood,
            k=eff_k,
            knn_metric="l2",
            knn_normalize=True,
        )
    )
    results["knn_cosine"] = _pack_ood_result(
        audit_ood(
            method="knn",
            X_train=X_tr,
            X_id_test=X_id,
            X_ood_test=X_ood,
            k=eff_k,
            knn_metric="cosine",
            knn_normalize=True,
        )
    )
    if id_logits is not None and ood_logits is not None:
        results["msp"] = _pack_ood_result(
            audit_ood(
                method="msp",
                X_id_test=np.asarray(id_logits, dtype=np.float64),
                X_ood_test=np.asarray(ood_logits, dtype=np.float64),
                msp_input_type="logits",
            )
        )
    return results
