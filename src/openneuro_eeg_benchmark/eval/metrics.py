"""Metrics, subject-cluster paired bootstrap CIs, and eeg-leakguard calibration / OOD audits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from eeg_leakguard import audit_calibration, audit_ood
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def _sample_nll(y_true: np.ndarray, logits: np.ndarray) -> np.ndarray:
    log_probs = log_softmax(np.asarray(logits, dtype=np.float64), axis=1)
    y_idx = np.asarray(y_true, dtype=np.int64)
    return -log_probs[np.arange(y_idx.shape[0]), y_idx]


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
            subj_acc_std = float(np.std(per_subj, ddof=1)) if len(per_subj) > 1 else 0.0

    return {
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "subject_level_acc_mean": subj_acc_mean,
        "subject_level_acc_std": subj_acc_std,
        "n_samples": int(y.shape[0]),
        "n_subjects": n_subjects,
    }


def _per_subject_scores(
    y: np.ndarray,
    subjects: np.ndarray,
    preds_mat: np.ndarray,
    unique_subj: list[str],
) -> tuple[np.ndarray, int]:
    """Compute mean per-subject balanced accuracy (or accuracy if single-class) across seeds."""
    scores = np.empty(len(unique_subj), dtype=np.float64)
    n_single_class = 0
    for s_idx, s in enumerate(unique_subj):
        mask = subjects == s
        ys = y[mask]
        is_single = np.unique(ys).size < 2
        if is_single:
            n_single_class += 1
        seed_vals: list[float] = []
        for row in preds_mat:
            yhat_s = row[mask]
            if is_single:
                seed_vals.append(float(np.mean(yhat_s == ys)))
            else:
                seed_vals.append(float(balanced_accuracy_score(ys, yhat_s)))
        scores[s_idx] = float(np.mean(seed_vals))
    return scores, n_single_class


def subject_cluster_paired_bootstrap_ci(
    y_true: Sequence[int] | np.ndarray,
    subjects: Sequence[str] | np.ndarray,
    preds_a: Sequence[int] | np.ndarray,
    preds_b: Sequence[int] | np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Subject-cluster paired bootstrap 95% CI for ``mean_s(score_A(s) - score_B(s))``.

    Accepts 1D ``(N,)`` or 2D ``(n_seeds, N)`` prediction arrays. Computes per-subject
    balanced accuracy (or accuracy when a subject has a single class) averaged across
    seeds, then resamples the ``N`` independent subjects (zero fold pseudoreplication).
    """
    y = np.asarray(y_true, dtype=np.int64)
    subj_arr = np.asarray(subjects, dtype=str)
    a = np.asarray(preds_a, dtype=np.int64)
    b = np.asarray(preds_b, dtype=np.int64)
    if a.ndim == 1:
        a = a[None, :]
    if b.ndim == 1:
        b = b[None, :]
    if a.shape[1] != y.shape[0] or b.shape[1] != y.shape[0] or subj_arr.shape[0] != y.shape[0]:
        raise ValueError(
            f"Length mismatch: y={y.shape}, subjects={subj_arr.shape}, a={a.shape}, b={b.shape}."
        )

    unique_subj = sorted(set(subj_arr.tolist()))
    if not unique_subj:
        return {
            "mean_diff": None,
            "std_diff": None,
            "ci_low": None,
            "ci_high": None,
            "n_subjects": 0,
            "n_boot": int(n_boot),
            "metric_used": "per_subject_balanced_accuracy_or_accuracy",
        }

    scores_a, n_single = _per_subject_scores(y, subj_arr, a, unique_subj)
    scores_b, _ = _per_subject_scores(y, subj_arr, b, unique_subj)
    diff = scores_a - scores_b
    n_subj = int(diff.size)
    point = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n_subj > 1 else 0.0

    if n_subj == 1:
        lo, hi = point, point
    else:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, n_subj, size=(int(n_boot), n_subj))
        boot_means = diff[idx].mean(axis=1)
        lo = float(np.quantile(boot_means, alpha / 2.0))
        hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    metric_label = (
        "per_subject_accuracy"
        if n_single == n_subj
        else (
            "per_subject_balanced_accuracy"
            if n_single == 0
            else "per_subject_balanced_accuracy_or_accuracy"
        )
    )
    return {
        "mean_diff": point,
        "std_diff": std_diff,
        "ci_low": lo,
        "ci_high": hi,
        "mean_a": float(np.mean(scores_a)),
        "mean_b": float(np.mean(scores_b)),
        "n_subjects": n_subj,
        "n_single_class_subjects": int(n_single),
        "n_seeds_a": int(a.shape[0]),
        "n_seeds_b": int(b.shape[0]),
        "n_boot": int(n_boot),
        "metric_used": metric_label,
    }


def paired_bootstrap_ci(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Compute paired bootstrap 95% confidence interval for ``mean(values_a - values_b)``."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape} and {b.shape}.")
    valid = np.isfinite(a) & np.isfinite(b)
    diff = a[valid] - b[valid]
    if diff.size == 0:
        return {"mean_diff": None, "std_diff": None, "ci_low": None, "ci_high": None, "n_pairs": 0}
    point = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    if diff.size == 1:
        return {
            "mean_diff": point,
            "std_diff": std_diff,
            "ci_low": point,
            "ci_high": point,
            "n_pairs": 1,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, diff.size, size=(int(n_boot), diff.size))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean_diff": point,
        "std_diff": std_diff,
        "ci_low": lo,
        "ci_high": hi,
        "n_pairs": int(diff.size),
    }


def summarize_across_seeds(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate numeric values across seeds into ``mean``, sample ``std`` (ddof=1), and ``n``."""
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
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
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
    """Run ``eeg_leakguard.audit_calibration`` strictly verifying zero val-test subject overlap."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    lg_arr = np.asarray(logits, dtype=np.float64)
    subj_arr = np.asarray(subjects, dtype=str)

    use_val = (
        val_logits is not None
        and val_y_true is not None
        and val_subjects is not None
        and len(val_y_true) > 0
    )
    if use_val:
        val_subj_arr = np.asarray(val_subjects, dtype=str)
        overlap = sorted(set(val_subj_arr.tolist()) & set(subj_arr.tolist()))
        if overlap:
            raise ValueError(
                "Subject leakage detected between temperature-scaling val set and test set: "
                f"{overlap[:5]} (n_overlap={len(overlap)})."
            )

    res = audit_calibration(
        y_true=y_arr,
        logits=lg_arr,
        subjects=subj_arr,
        val_logits=np.asarray(val_logits, dtype=np.float64) if use_val else None,
        val_y_true=np.asarray(val_y_true, dtype=np.int64) if use_val else None,
        val_subjects=np.asarray(val_subjects, dtype=str) if use_val else None,
        n_bins=int(n_bins),
    )
    ts_dict = res.temperature_scaling.to_dict() if res.temperature_scaling is not None else None

    frac_worsened: float | None = None
    n_worsened: int | None = None
    nll_delta_mean: float | None = None
    if res.temperature_scaling is not None and res.temperature_scaling.temperature is not None:
        temp = float(res.temperature_scaling.temperature)
        if np.isfinite(temp) and temp > 0.0:
            nll_before = _sample_nll(y_arr, lg_arr)
            nll_after = _sample_nll(y_arr, lg_arr / temp)
            unique_subj = sorted(set(subj_arr.tolist()))
            deltas = np.array(
                [
                    float(np.mean(nll_after[subj_arr == s]) - np.mean(nll_before[subj_arr == s]))
                    for s in unique_subj
                ],
                dtype=np.float64,
            )
            n_worsened = int(np.sum(deltas > 1e-12))
            frac_worsened = float(n_worsened / max(len(unique_subj), 1))
            nll_delta_mean = float(np.mean(deltas)) if deltas.size else None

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
        "subject_level_summary": getattr(res, "subject_level_summary", None),
        "findings": [f.to_dict() for f in res.findings],
        "temperature_scaling": ts_dict,
        "n_subjects_worsened_by_global_T": n_worsened,
        "frac_subjects_worsened_by_global_T": frac_worsened,
        "per_subject_nll_delta_mean": nll_delta_mean,
    }


def _pack_ood_result(res: Any) -> dict[str, Any]:
    findings = [f.to_dict() for f in getattr(res, "findings", ())]
    summary = getattr(res, "summary", None) or {}
    eff_tpr = summary.get("effective_tpr_at_threshold")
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
        "effective_tpr_at_threshold": float(eff_tpr) if eff_tpr is not None else None,
        "shrinkage_alpha": float(res.shrinkage_alpha) if res.shrinkage_alpha is not None else None,
        "findings": findings,
        "finding_codes": sorted({str(f.get("code", "")) for f in findings if f.get("code")}),
    }


def run_ood_audit_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_id_test: np.ndarray,
    X_ood_test: np.ndarray,
    *,
    id_train_groups: np.ndarray | None = None,
    id_logits: np.ndarray | None = None,
    ood_logits: np.ndarray | None = None,
    standardize: bool = False,
    k: int = 10,
) -> dict[str, Any]:
    """Run 4 non-redundant OOD scorers via eeg-leakguard.

    Scorers:
    - ``mahalanobis_ledoit_wolf``: class-conditional Ledoit-Wolf Mahalanobis distance
    - ``knn_l2_norm``: kNN on unit-norm embeddings (L2/cosine rank-equivalent)
    - ``knn_l2_raw``: kNN on unnormalized embeddings (captures magnitude shifts)
    - ``msp``: Maximum Softmax Probability (when ID/OOD logits are supplied)
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    X_id = np.asarray(X_id_test, dtype=np.float64)
    X_ood = np.asarray(X_ood_test, dtype=np.float64)
    groups = np.asarray(id_train_groups, dtype=str) if id_train_groups is not None else None
    eff_k = max(1, min(int(k), max(1, X_tr.shape[0] - 1)))

    results: dict[str, Any] = {}
    results["mahalanobis_ledoit_wolf"] = _pack_ood_result(
        audit_ood(
            method="mahalanobis",
            X_train=X_tr,
            y_train=y_tr,
            id_train_groups=groups,
            X_id_test=X_id,
            X_ood_test=X_ood,
            covariance_method="ledoit_wolf",
            class_conditional=True,
            standardize=bool(standardize),
        )
    )
    results["knn_l2_norm"] = _pack_ood_result(
        audit_ood(
            method="knn",
            X_train=X_tr,
            id_train_groups=groups,
            X_id_test=X_id,
            X_ood_test=X_ood,
            k=eff_k,
            knn_metric="l2",
            knn_normalize=True,
            standardize=bool(standardize),
        )
    )
    results["knn_l2_raw"] = _pack_ood_result(
        audit_ood(
            method="knn",
            X_train=X_tr,
            id_train_groups=groups,
            X_id_test=X_id,
            X_ood_test=X_ood,
            k=eff_k,
            knn_metric="l2",
            knn_normalize=False,
            standardize=bool(standardize),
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
