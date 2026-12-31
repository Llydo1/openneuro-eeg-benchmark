"""Targeted statistical and ablation analyses for real OpenNeuro EEG benchmarks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import mne
import numpy as np
from eeg_leakguard.ood import KNNScorer, MahalanobisScorer, compute_ood_metrics
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from openneuro_eeg_benchmark.data.bids_loader import LoadedCohort
from openneuro_eeg_benchmark.eval.metrics import (
    compute_classification_metrics,
    run_ood_audit_suite,
    subject_cluster_paired_bootstrap_ci,
    summarize_across_seeds,
)
from openneuro_eeg_benchmark.features.preprocess import (
    EpochedCohort,
    _filter_and_resample_raw,
    extract_log_bandpower,
)
from openneuro_eeg_benchmark.models.baselines import fit_predict_logreg
from openneuro_eeg_benchmark.splits.protocols import (
    audit_temporal_protocol,
    make_subject_group_cv,
)

CETERIS_PARIBUS_GUARD_BANDS_SEC: tuple[float, ...] = (0.0, 2.0, 4.0, 10.0, 20.0, 30.0)


def compute_subject_majority_metrics(
    y_true: Sequence[int] | np.ndarray,
    subjects: Sequence[str] | np.ndarray,
    oof_preds: Sequence[int] | np.ndarray,
    valid_mask: Sequence[bool] | np.ndarray | None = None,
    *,
    n_classes: int | None = None,
) -> dict[str, Any]:
    """Compute subject-level majority-vote accuracy and balanced accuracy.

    Returns ``applicable=False`` with ``None`` scores when any subject carries
    two or more distinct true labels (e.g., within-subject multi-task or
    session-shift decoding).
    """
    y = np.asarray(y_true, dtype=np.int64)
    subj = np.asarray(subjects, dtype=str)
    preds = np.asarray(oof_preds, dtype=np.int64)
    mask = np.ones(y.shape[0], dtype=bool) if valid_mask is None else np.asarray(valid_mask, bool)
    mask = mask & (preds >= 0)

    uniq_subj = sorted(set(subj[mask].tolist()))
    if not uniq_subj:
        return {
            "subject_majority_accuracy": None,
            "subject_majority_balanced_accuracy": None,
            "applicable": False,
            "n_subjects": 0,
            "n_correct_subjects": 0,
        }

    if any(np.unique(y[mask & (subj == s)]).size >= 2 for s in uniq_subj):
        return {
            "subject_majority_accuracy": None,
            "subject_majority_balanced_accuracy": None,
            "applicable": False,
            "reason": "multi_label_subjects_present",
            "n_subjects": len(uniq_subj),
            "n_correct_subjects": None,
        }

    n_cls = int(n_classes) if n_classes is not None else int(np.max(y) + 1)
    y_subj: list[int] = []
    p_subj: list[int] = []
    for s in uniq_subj:
        sm = mask & (subj == s)
        ys = int(np.argmax(np.bincount(y[sm], minlength=n_cls)))
        ps = int(np.argmax(np.bincount(preds[sm], minlength=n_cls)))
        y_subj.append(ys)
        p_subj.append(ps)

    ya = np.asarray(y_subj, dtype=np.int64)
    pa = np.asarray(p_subj, dtype=np.int64)
    return {
        "subject_majority_accuracy": float(np.mean(ya == pa)),
        "subject_majority_balanced_accuracy": float(balanced_accuracy_score(ya, pa)),
        "applicable": True,
        "n_subjects": int(ya.size),
        "n_correct_subjects": int(np.sum(ya == pa)),
    }


def _aggregate_ood_dict(suites: Sequence[dict[str, Any]]) -> dict[str, Any]:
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
        if sc in suites[0]:
            packed["feature_dim"] = int(suites[0][sc]["feature_dim"])
        out[sc] = packed
    return out


def aggregate_features_by_group(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean-pool epoch features into one vector per unique subject or recording group."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    s_arr = np.asarray(subjects, dtype=str)
    g_arr = s_arr if groups is None else np.asarray(groups, dtype=str)

    uniq = sorted(set(g_arr.tolist()))
    X_out = np.empty((len(uniq), X_arr.shape[1]), dtype=np.float64)
    y_out = np.empty(len(uniq), dtype=np.int64)
    s_out: list[str] = []
    for idx, g in enumerate(uniq):
        m = g_arr == g
        X_out[idx] = np.mean(X_arr[m], axis=0)
        vals, counts = np.unique(y_arr[m], return_counts=True)
        y_out[idx] = int(vals[int(np.argmax(counts))])
        s_out.append(str(s_arr[m][0]))
    return X_out, y_out, np.asarray(s_out, dtype=str), np.asarray(uniq, dtype=str)


def run_subject_level_p_gt_n_ood(
    X_id_epochs: np.ndarray,
    y_id_epochs: np.ndarray,
    id_subjects_epochs: np.ndarray,
    X_ood_epochs: np.ndarray,
    ood_subjects_epochs: np.ndarray,
    *,
    seeds: Sequence[int],
    n_splits: int = 5,
    k: int = 5,
    paired_id_ood_by_subject: bool = False,
) -> dict[str, Any]:
    """Evaluate subject-mean OOD detection in the ``p > N_subjects`` regime."""
    X_id, y_id, s_id, _ = aggregate_features_by_group(
        X_id_epochs, y_id_epochs, id_subjects_epochs
    )
    y_ood_dummy = np.zeros(X_ood_epochs.shape[0], dtype=np.int64)
    X_ood, _y_ood, s_ood, _ = aggregate_features_by_group(
        X_ood_epochs, y_ood_dummy, ood_subjects_epochs
    )
    if X_id.shape[0] < 3 or X_ood.shape[0] < 1:
        return {"status": "skipped_insufficient_subjects"}

    eff_splits = min(int(n_splits), int(X_id.shape[0]))
    unique_cls, cls_counts = np.unique(y_id, return_counts=True)
    use_strat = unique_cls.size >= 2 and int(cls_counts.min()) >= eff_splits
    suites: list[dict[str, Any]] = []
    k_used_vals: list[int] = []
    ood_subj_seen: set[str] = set()

    for seed in seeds:
        if use_strat:
            skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=int(seed))
            folds = list(skf.split(X_id, y_id))
        else:
            # Dummy single-class ID set (e.g., ds006110 resting_state ses-01).
            rng = np.random.default_rng(int(seed))
            perm = rng.permutation(X_id.shape[0])
            chunks = np.array_split(perm, eff_splits)
            folds = [
                (
                    np.concatenate([c for j, c in enumerate(chunks) if j != fi]),
                    chunks[fi],
                )
                for fi in range(eff_splits)
            ]

        for fold_i, (tr_idx, te_idx) in enumerate(folds):
            if tr_idx.size < 3 or te_idx.size < 1:
                continue
            if paired_id_ood_by_subject:
                te_set = set(s_id[te_idx].tolist())
                ood_mask = np.isin(s_ood, list(te_set))
                if not np.any(ood_mask):
                    continue
                X_ood_fold = X_ood[ood_mask]
                ood_subj_seen.update(s_ood[ood_mask].tolist())
            else:
                X_ood_fold = X_ood
                ood_subj_seen.update(s_ood.tolist())

            eff_k = max(1, min(int(k), int(tr_idx.size) - 1))
            k_used_vals.append(eff_k)
            if use_strat and np.unique(y_id[tr_idx]).size >= 2:
                n_te = int(te_idx.size)
                lr_all = fit_predict_logreg(
                    X_id[tr_idx],
                    y_id[tr_idx],
                    None,
                    np.vstack([X_id[te_idx], X_ood_fold]),
                    seed=int(seed) + fold_i,
                )
                X_tr_s = lr_all["train_embeddings"]
                X_te_s = lr_all["test_embeddings"][:n_te]
                X_ood_s = lr_all["test_embeddings"][n_te:]
                id_lg = lr_all["logits"][:n_te]
                ood_lg = lr_all["logits"][n_te:]
            else:
                mean = np.mean(X_id[tr_idx], axis=0, keepdims=True)
                std = np.maximum(np.std(X_id[tr_idx], axis=0, keepdims=True), 1e-12)
                X_tr_s = (X_id[tr_idx] - mean) / std
                X_te_s = (X_id[te_idx] - mean) / std
                X_ood_s = (X_ood_fold - mean) / std
                id_lg = None
                ood_lg = None

            suites.append(
                run_ood_audit_suite(
                    X_tr_s,
                    y_id[tr_idx],
                    X_te_s,
                    X_ood_s,
                    id_train_groups=s_id[tr_idx],
                    id_logits=id_lg,
                    ood_logits=ood_lg,
                    k=eff_k,
                )
            )

    if not suites:
        return {"status": "skipped_no_valid_folds"}

    result: dict[str, Any] = {
        "aggregation": "one_mean_vector_per_subject",
        "feature_dim": int(X_id.shape[1]),
        "n_id_subjects": int(X_id.shape[0]),
        "n_ood_subjects": int(len(ood_subj_seen)),
        "p_gt_n_train_all_folds": all(
            s["mahalanobis_ledoit_wolf"]["feature_dim"] > s["mahalanobis_ledoit_wolf"]["n_train"]
            for s in suites
        ),
        "k_used_min": int(min(k_used_vals)),
        "k_used_max": int(max(k_used_vals)),
        "n_seed_folds": len(suites),
        "paired_id_ood_by_subject": bool(paired_id_ood_by_subject),
        "log_bandpower": _aggregate_ood_dict(suites),
    }

    if X_id.shape[0] <= 20:
        n_id_tot = int(X_id.shape[0])
        eff_k_loso = max(1, min(int(k), n_id_tot - 2))
        id_scores: dict[str, list[float]] = {
            "mahalanobis_ledoit_wolf": [],
            "knn_l2_norm": [],
            "knn_l2_raw": [],
        }
        ood_scores: dict[str, list[float]] = {
            "mahalanobis_ledoit_wolf": [],
            "knn_l2_norm": [],
            "knn_l2_raw": [],
        }
        ood_unpaired_accum: dict[str, list[np.ndarray]] = {
            "mahalanobis_ledoit_wolf": [],
            "knn_l2_norm": [],
            "knn_l2_raw": [],
        }
        shrink_vals: list[float] = []
        ood_loso_seen: set[str] = set()

        for i in range(n_id_tot):
            tr_mask = np.ones(n_id_tot, dtype=bool)
            tr_mask[i] = False
            X_tr_raw = X_id[tr_mask]
            y_tr_loso = y_id[tr_mask]
            mean = np.mean(X_tr_raw, axis=0, keepdims=True)
            std = np.maximum(np.std(X_tr_raw, axis=0, keepdims=True), 1e-12)
            X_tr_s = (X_tr_raw - mean) / std
            X_te_s = (X_id[i : i + 1] - mean) / std

            if paired_id_ood_by_subject:
                ood_mask = s_ood == s_id[i]
                X_ood_s = (X_ood[ood_mask] - mean) / std if np.any(ood_mask) else None
                if np.any(ood_mask):
                    ood_loso_seen.update(s_ood[ood_mask].tolist())
            else:
                X_ood_s = (X_ood - mean) / std
                ood_loso_seen.update(s_ood.tolist())

            use_cc = bool(use_strat and np.unique(y_tr_loso).size >= 2)
            maha = MahalanobisScorer(
                covariance_method="ledoit_wolf", class_conditional=use_cc
            )
            maha.fit(X_tr_s, y_tr_loso if use_cc else None)
            if maha.shrinkage_alpha_ is not None:
                shrink_vals.append(float(maha.shrinkage_alpha_))

            knn_norm = KNNScorer(k=eff_k_loso, metric="l2", normalize=True).fit(X_tr_s)
            knn_raw = KNNScorer(k=eff_k_loso, metric="l2", normalize=False).fit(X_tr_s)

            for sc_name, scorer in (
                ("mahalanobis_ledoit_wolf", maha),
                ("knn_l2_norm", knn_norm),
                ("knn_l2_raw", knn_raw),
            ):
                id_scores[sc_name].append(float(scorer.score(X_te_s)[0]))
                if X_ood_s is not None and X_ood_s.shape[0] > 0:
                    s_arr = np.asarray(scorer.score(X_ood_s), dtype=np.float64)
                    if paired_id_ood_by_subject:
                        ood_scores[sc_name].extend(s_arr.tolist())
                    else:
                        ood_unpaired_accum[sc_name].append(s_arr)

        if not paired_id_ood_by_subject:
            for sc_name, mats in ood_unpaired_accum.items():
                if mats:
                    ood_scores[sc_name] = np.mean(np.stack(mats, axis=0), axis=0).tolist()

        if all(len(id_scores[s]) >= 2 and len(ood_scores[s]) >= 1 for s in id_scores):
            loso_block: dict[str, Any] = {
                "scale_note": "cross_fold_loso_scores",
                "paired_id_ood_by_subject": bool(paired_id_ood_by_subject),
                "n_id_oof": int(len(id_scores["mahalanobis_ledoit_wolf"])),
                "n_ood_oof": int(len(ood_scores["mahalanobis_ledoit_wolf"])),
                "n_ood_subjects": int(len(ood_loso_seen)),
                "n_train_per_fold": int(n_id_tot - 1),
                "k_used": int(eff_k_loso),
                "shrinkage_alpha_mean": float(np.mean(shrink_vals)) if shrink_vals else None,
            }
            for sc_name in ("mahalanobis_ledoit_wolf", "knn_l2_norm", "knn_l2_raw"):
                m = compute_ood_metrics(id_scores[sc_name], ood_scores[sc_name])
                loso_block[sc_name] = {
                    "auroc": float(m["auroc"]),
                    "auprc": float(m["auprc"]),
                    "fpr_at_95_tpr": float(m["fpr_at_95_tpr"]),
                    "effective_tpr_at_threshold": float(m["effective_tpr_at_threshold"]),
                }
            result["loso_pooled_oof"] = loso_block

    return result


def _extract_ds004504_demo_map(cohort: LoadedCohort) -> dict[str, tuple[float, float]]:
    demo: dict[str, tuple[float, float]] = {}
    for rec in cohort.recordings:
        age_raw = str(rec.metadata.get("age", "")).strip()
        gender_raw = str(rec.metadata.get("gender", "")).strip().upper()
        if not age_raw or gender_raw not in ("F", "M"):
            continue
        demo[rec.subject] = (float(age_raw), 1.0 if gender_raw == "F" else 0.0)
    return demo


def _sex_stratified_metrics(
    y_true: np.ndarray,
    subjects: np.ndarray,
    is_female: np.ndarray,
    oof_preds_seeds: Sequence[np.ndarray],
    n_classes: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sex_label, target_val in (("female_only", 1.0), ("male_only", 0.0)):
        base_mask = is_female == target_val
        if not np.any(base_mask):
            continue
        rows = []
        valid_union = np.zeros(y_true.shape[0], dtype=bool)
        for preds in oof_preds_seeds:
            mask = (is_female == target_val) & (preds >= 0)
            if not np.any(mask):
                continue
            valid_union |= mask
            maj = compute_subject_majority_metrics(
                y_true[mask], subjects[mask], preds[mask], n_classes=n_classes
            )
            rows.append(
                {
                    "epoch_balanced_accuracy": float(
                        balanced_accuracy_score(y_true[mask], preds[mask])
                    ),
                    "subject_majority_accuracy": maj["subject_majority_accuracy"],
                    "subject_majority_balanced_accuracy": maj["subject_majority_balanced_accuracy"],
                }
            )
        if rows:
            out[sex_label] = {
                "n_subjects": len(set(subjects[valid_union].tolist())),
                "n_epochs": int(np.count_nonzero(valid_union)),
                **summarize_across_seeds(rows),
            }
    return out


def run_demographic_confound_check(
    cohort: LoadedCohort,
    ep_full: EpochedCohort,
    feat_full: dict[str, Any],
    *,
    seeds: Sequence[int],
    n_balanced_draws: int = 50,
) -> dict[str, Any]:
    """Compare Age+Sex, EEG-only, and EEG+Age+Sex under identical GroupKFold-5 splits."""
    demo_map = _extract_ds004504_demo_map(cohort)
    keep_mask = np.array([s in demo_map for s in ep_full.subjects.tolist()], dtype=bool)
    if not np.any(keep_mask):
        return {"status": "skipped_missing_demographics"}

    y = ep_full.labels[keep_mask]
    subj = ep_full.subjects[keep_mask]
    X_bp = feat_full["log_bp"][keep_mask]
    X_demo = np.array([demo_map[s] for s in subj.tolist()], dtype=np.float64)
    is_female = X_demo[:, 1]
    X_comb = np.hstack([X_bp, X_demo])
    n_classes = len(cohort.class_names)

    # Cohort demographic summary per class.
    by_class: dict[str, Any] = {}
    for cls_id, cls_name in sorted(cohort.class_names.items()):
        sub_list = sorted(set(subj[y == cls_id].tolist()))
        ages = np.array([demo_map[s][0] for s in sub_list], dtype=np.float64)
        nf = sum(demo_map[s][1] == 1.0 for s in sub_list)
        nm = len(sub_list) - nf
        by_class[str(cls_name)] = {
            "n_subjects": len(sub_list),
            "n_female": int(nf),
            "n_male": int(nm),
            "pct_female": float(100.0 * nf / max(len(sub_list), 1)),
            "age_mean": float(np.mean(ages)) if ages.size else None,
            "age_std": float(np.std(ages, ddof=1)) if ages.size > 1 else 0.0,
        }

    model_specs = {
        "DemographicsOnlyLogReg": X_demo,
        "BandPowerLogReg": X_bp,
        "BandPowerPlusDemographicsLogReg": X_comb,
    }
    models_out: dict[str, Any] = {}
    for m_name, X_mat in model_specs.items():
        seed_rows: list[dict[str, Any]] = []
        oof_preds_seeds: list[np.ndarray] = []
        for seed in seeds:
            folds = make_subject_group_cv(subj, y, n_splits=5, seed=int(seed))
            oof_probs = np.zeros((y.shape[0], n_classes), dtype=np.float64)
            oof_preds = np.full(y.shape[0], -1, dtype=np.int64)
            valid = np.zeros(y.shape[0], dtype=bool)
            for fold_i, (tr_idx, te_idx) in enumerate(folds):
                if np.unique(y[tr_idx]).size < n_classes:
                    continue
                out = fit_predict_logreg(
                    X_mat[tr_idx], y[tr_idx], None, X_mat[te_idx], seed=int(seed) + fold_i
                )
                oof_probs[te_idx] = out["probs"]
                oof_preds[te_idx] = out["preds"]
                valid[te_idx] = True
            met = compute_classification_metrics(
                y[valid], oof_probs[valid], oof_preds[valid], subjects=subj[valid]
            )
            maj = compute_subject_majority_metrics(
                y, subj, oof_preds, valid, n_classes=n_classes
            )
            seed_rows.append(
                {
                    "balanced_accuracy": met["balanced_accuracy"],
                    "macro_f1": met["macro_f1"],
                    "roc_auc": met["roc_auc"],
                    "subject_level_acc_mean": met["subject_level_acc_mean"],
                    "subject_majority_accuracy": maj["subject_majority_accuracy"],
                    "subject_majority_balanced_accuracy": maj["subject_majority_balanced_accuracy"],
                }
            )
            oof_preds_seeds.append(oof_preds)

        models_out[m_name] = {
            "summary": summarize_across_seeds(seed_rows),
            "sex_stratified": _sex_stratified_metrics(
                y, subj, is_female, oof_preds_seeds, n_classes
            ),
        }

    # Sex-balanced subject-level subsampling (even 50/50 F/M per class with joint (y, sex) 2-fold
    # stratification to eliminate modulo/anti-correlation bias across folds).
    X_sub, y_sub, s_sub, _ = aggregate_features_by_group(X_bp, y, subj)
    X_demo_sub = np.array([demo_map[s] for s in s_sub.tolist()], dtype=np.float64)
    f_sub = X_demo_sub[:, 1] == 1.0
    per_class_f = {c: np.flatnonzero((y_sub == c) & f_sub) for c in range(n_classes)}
    per_class_m = {c: np.flatnonzero((y_sub == c) & (~f_sub)) for c in range(n_classes)}
    n_splits_bal = 2
    per_class_k = {
        c: int((min(per_class_f[c].size, per_class_m[c].size) // n_splits_bal) * n_splits_bal)
        for c in range(n_classes)
    }

    balanced_out: dict[str, Any] = {
        "per_class_n_per_sex": per_class_k,
        "n_splits": n_splits_bal,
        "stratification": "joint_class_sex",
    }
    if all(v >= n_splits_bal for v in per_class_k.values()):
        rng = np.random.default_rng(int(seeds[0]))
        bal_bp_rows, bal_dm_rows = [], []
        for draw in range(int(n_balanced_draws)):
            idx_parts = []
            for c in range(n_classes):
                kc = per_class_k[c]
                idx_parts.append(rng.choice(per_class_f[c], size=kc, replace=False))
                idx_parts.append(rng.choice(per_class_m[c], size=kc, replace=False))
            sel = np.sort(np.concatenate(idx_parts))
            strata = y_sub[sel] * 2 + f_sub[sel].astype(np.int64)
            skf = StratifiedKFold(
                n_splits=n_splits_bal, shuffle=True, random_state=int(seeds[0]) + draw
            )
            p_bp = np.empty(sel.size, dtype=np.int64)
            p_dm = np.empty(sel.size, dtype=np.int64)
            for tr, te in skf.split(sel, strata):
                p_bp[te] = fit_predict_logreg(
                    X_sub[sel[tr]], y_sub[sel[tr]], None, X_sub[sel[te]], seed=draw
                )["preds"]
                p_dm[te] = fit_predict_logreg(
                    X_demo_sub[sel[tr]], y_sub[sel[tr]], None, X_demo_sub[sel[te]], seed=draw
                )["preds"]
            bal_bp_rows.append(
                {"balanced_accuracy": float(balanced_accuracy_score(y_sub[sel], p_bp))}
            )
            bal_dm_rows.append(
                {"balanced_accuracy": float(balanced_accuracy_score(y_sub[sel], p_dm))}
            )
        balanced_out.update(
            {
                "n_draws": int(n_balanced_draws),
                "n_subjects_per_draw": int(2 * sum(per_class_k.values())),
                "BandPowerLogReg_subject_mean": summarize_across_seeds(bal_bp_rows),
                "DemographicsOnlyLogReg_subject_mean": summarize_across_seeds(bal_dm_rows),
            }
        )

    return {
        "n_subjects": int(s_sub.size),
        "n_epochs": int(y.size),
        "demographics_by_class": by_class,
        "models_groupkfold_5": models_out,
        "sex_balanced_subject_subsample": balanced_out,
    }


def _make_fixed_epochs_no_reject(
    raw_work: mne.io.BaseRaw,
    *,
    epoch_sec: float,
    overlap_sec: float,
    epoch_offset_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sfreq = float(raw_work.info["sfreq"])
    if raw_work.n_times / sfreq < epoch_sec:
        return (
            np.empty((0, len(raw_work.ch_names), 0), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    epochs = mne.make_fixed_length_epochs(
        raw_work,
        duration=float(epoch_sec),
        overlap=float(overlap_sec),
        preload=True,
        verbose="ERROR",
    )
    data = np.ascontiguousarray(epochs.get_data(), dtype=np.float64)
    rel_samples = epochs.events[:, 0].astype(np.float64) - float(raw_work.first_samp)
    starts = rel_samples / sfreq + float(epochs.tmin) + float(epoch_offset_sec)
    ends = rel_samples / sfreq + float(epochs.tmax) + float(epoch_offset_sec)
    return data, starts, ends


def run_ceteris_paribus_temporal_ablation(
    cohort: LoadedCohort,
    *,
    seeds: Sequence[int],
    train_frac: float = 0.6,
    l_freq: float = 1.0,
    h_freq: float = 45.0,
    apply_car: bool = True,
    target_sfreq: float = 128.0,
    epoch_sec: float = 4.0,
    overlap_sec: float = 2.0,
    reject_ptp_uv: float = 250.0,
    guard_bands: Sequence[float] = CETERIS_PARIBUS_GUARD_BANDS_SEC,
) -> dict[str, Any]:
    """Matched-window ceteris-paribus comparison of full-recording vs separate-segment FIR."""
    step_sec = epoch_sec - overlap_sec
    thresh_v = float(reject_ptp_uv) * 1e-6

    full_tr_d, full_te_d = [], []
    sep_tr_d, sep_te_d = [], []
    y_tr_p, y_te_p = [], []
    s_tr_p, s_te_p = [], []
    st_tr_p, en_tr_p, st_te_p, en_te_p = [], [], [], []
    g_tr_p, g_te_p = [], []
    rec_qc: list[dict[str, Any]] = []

    for rec in cohort.recordings:
        raw_sfreq = float(rec.raw.info["sfreq"])
        dur_sec = float(rec.raw.n_times) / raw_sfreq
        cut_sec = math.floor((dur_sec * float(train_frac)) / step_sec) * step_sec
        if cut_sec < epoch_sec or (dur_sec - cut_sec) < epoch_sec:
            rec_qc.append(
                {
                    "subject": rec.subject,
                    "block": rec.block,
                    "status": "dropped_too_short",
                    "cut_sec": cut_sec,
                    "duration_sec": dur_sec,
                }
            )
            continue

        # Branch 1: Filter full recording first, then crop at exact aligned cut_sec.
        raw_full = _filter_and_resample_raw(
            rec.raw,
            l_freq=l_freq,
            h_freq=h_freq,
            notch_freq=rec.line_freq,
            apply_car=apply_car,
            target_sfreq=target_sfreq,
        )
        f_tr_d, f_tr_st, f_tr_en = _make_fixed_epochs_no_reject(
            raw_full.copy().crop(tmin=0.0, tmax=cut_sec, include_tmax=False),
            epoch_sec=epoch_sec,
            overlap_sec=overlap_sec,
            epoch_offset_sec=0.0,
        )
        f_te_d, f_te_st, f_te_en = _make_fixed_epochs_no_reject(
            raw_full.copy().crop(tmin=cut_sec, tmax=None),
            epoch_sec=epoch_sec,
            overlap_sec=overlap_sec,
            epoch_offset_sec=cut_sec,
        )

        # Branch 2: Crop raw at exact aligned cut_sec first, then filter independently.
        raw_sep_tr = _filter_and_resample_raw(
            rec.raw.copy().crop(tmin=0.0, tmax=cut_sec, include_tmax=False),
            l_freq=l_freq,
            h_freq=h_freq,
            notch_freq=rec.line_freq,
            apply_car=apply_car,
            target_sfreq=target_sfreq,
        )
        raw_sep_te = _filter_and_resample_raw(
            rec.raw.copy().crop(tmin=cut_sec, tmax=None),
            l_freq=l_freq,
            h_freq=h_freq,
            notch_freq=rec.line_freq,
            apply_car=apply_car,
            target_sfreq=target_sfreq,
        )
        s_tr_d, s_tr_st, _s_tr_en = _make_fixed_epochs_no_reject(
            raw_sep_tr,
            epoch_sec=epoch_sec,
            overlap_sec=overlap_sec,
            epoch_offset_sec=0.0,
        )
        s_te_d, s_te_st, _s_te_en = _make_fixed_epochs_no_reject(
            raw_sep_te,
            epoch_sec=epoch_sec,
            overlap_sec=overlap_sec,
            epoch_offset_sec=cut_sec,
        )

        n_tr = min(f_tr_d.shape[0], s_tr_d.shape[0])
        n_te = min(f_te_d.shape[0], s_te_d.shape[0])
        if n_tr == 0 or n_te == 0:
            rec_qc.append(
                {
                    "subject": rec.subject,
                    "block": rec.block,
                    "status": "dropped_empty_window_grid",
                    "cut_sec": cut_sec,
                    "n_tr_full": int(f_tr_d.shape[0]),
                    "n_tr_sep": int(s_tr_d.shape[0]),
                    "n_te_full": int(f_te_d.shape[0]),
                    "n_te_sep": int(s_te_d.shape[0]),
                }
            )
            continue

        f_tr_d, s_tr_d = f_tr_d[:n_tr], s_tr_d[:n_tr]
        f_te_d, s_te_d = f_te_d[:n_te], s_te_d[:n_te]
        tr_st, tr_en = f_tr_st[:n_tr], f_tr_en[:n_tr]
        te_st, te_en = f_te_st[:n_te], f_te_en[:n_te]

        ptp_tr_f = np.ptp(f_tr_d, axis=-1).max(axis=1) <= thresh_v
        ptp_tr_s = np.ptp(s_tr_d, axis=-1).max(axis=1) <= thresh_v
        ptp_te_f = np.ptp(f_te_d, axis=-1).max(axis=1) <= thresh_v
        ptp_te_s = np.ptp(s_te_d, axis=-1).max(axis=1) <= thresh_v
        keep_tr = ptp_tr_f & ptp_tr_s
        keep_te = ptp_te_f & ptp_te_s

        n_kept_tr = int(np.count_nonzero(keep_tr))
        n_kept_te = int(np.count_nonzero(keep_te))
        entry: dict[str, Any] = {
            "subject": rec.subject,
            "block": rec.block,
            "cut_sec": float(cut_sec),
            "duration_sec": float(dur_sec),
            "n_tr_aligned": int(n_tr),
            "n_te_aligned": int(n_te),
            "n_tr_full_only_kept": int(np.count_nonzero(ptp_tr_f)),
            "n_tr_sep_only_kept": int(np.count_nonzero(ptp_tr_s)),
            "n_te_full_only_kept": int(np.count_nonzero(ptp_te_f)),
            "n_te_sep_only_kept": int(np.count_nonzero(ptp_te_s)),
            "n_kept_tr": n_kept_tr,
            "n_kept_te": n_kept_te,
        }
        if n_kept_tr == 0 or n_kept_te == 0:
            entry["status"] = "dropped_empty_matched_split"
            rec_qc.append(entry)
            continue

        entry["status"] = "kept"
        rec_qc.append(entry)

        grp = f"{rec.subject}/{rec.session}/{rec.block}"
        full_tr_d.append(f_tr_d[keep_tr])
        full_te_d.append(f_te_d[keep_te])
        sep_tr_d.append(s_tr_d[keep_tr])
        sep_te_d.append(s_te_d[keep_te])
        y_tr_p.append(np.full(n_kept_tr, rec.label, dtype=np.int64))
        y_te_p.append(np.full(n_kept_te, rec.label, dtype=np.int64))
        s_tr_p.append(np.full(n_kept_tr, rec.subject, dtype=object).astype(str))
        s_te_p.append(np.full(n_kept_te, rec.subject, dtype=object).astype(str))
        st_tr_p.append(tr_st[keep_tr])
        en_tr_p.append(tr_en[keep_tr])
        st_te_p.append(te_st[keep_te])
        en_te_p.append(te_en[keep_te])
        g_tr_p.append(np.full(n_kept_tr, grp, dtype=object).astype(str))
        g_te_p.append(np.full(n_kept_te, grp, dtype=object).astype(str))

    if not full_tr_d or not full_te_d:
        return {"status": "skipped_empty_matched_cohort", "matched_recording_qc": rec_qc}

    X_full_tr = extract_log_bandpower(
        np.concatenate(full_tr_d, axis=0), sfreq=target_sfreq, h_freq=h_freq
    )
    X_full_te = extract_log_bandpower(
        np.concatenate(full_te_d, axis=0), sfreq=target_sfreq, h_freq=h_freq
    )
    X_sep_tr = extract_log_bandpower(
        np.concatenate(sep_tr_d, axis=0), sfreq=target_sfreq, h_freq=h_freq
    )
    X_sep_te = extract_log_bandpower(
        np.concatenate(sep_te_d, axis=0), sfreq=target_sfreq, h_freq=h_freq
    )
    y_tr = np.concatenate(y_tr_p, axis=0)
    y_te = np.concatenate(y_te_p, axis=0)
    s_te = np.concatenate(s_te_p, axis=0)
    starts_all = np.concatenate(st_tr_p + st_te_p, axis=0)
    ends_all = np.concatenate(en_tr_p + en_te_p, axis=0)
    groups_all = np.concatenate(g_tr_p + g_te_p, axis=0)
    splits_all = np.concatenate(
        [np.full(y_tr.size, "train", dtype="<U5"), np.full(y_te.size, "test", dtype="<U5")]
    )
    y_all = np.concatenate([y_tr, y_te], axis=0)

    def _run_branch(mode_name: str, X_tr: np.ndarray, X_te: np.ndarray):
        seed_metrics = []
        seed_audits = []
        preds_list = []
        for seed in seeds:
            out = fit_predict_logreg(X_tr, y_tr, None, X_te, seed=int(seed))
            met = compute_classification_metrics(y_te, out["probs"], out["preds"], subjects=s_te)
            y_pred_all = np.concatenate([y_tr, out["preds"]], axis=0)
            aud = audit_temporal_protocol(
                starts_all,
                ends_all,
                splits_all,
                groups_all,
                guard_bands=guard_bands,
                y_true=y_all,
                y_pred=y_pred_all,
            )
            seed_metrics.append(met)
            seed_audits.append(aud)
            preds_list.append(out["preds"])

        # Aggregate guard-band curve across seeds.
        agg_curve = []
        for gi in range(len(guard_bands)):
            pt0 = seed_audits[0]["guard_band_curve"][gi]
            accs = [float(a["guard_band_curve"][gi]["surviving_accuracy"]) for a in seed_audits]
            agg_curve.append(
                {
                    "guard_band": float(pt0["guard_band"]),
                    "n_violating_pairs": int(pt0["n_violating_pairs"]),
                    "n_affected_eval_windows": int(pt0["n_affected_eval_windows"]),
                    "fraction_affected_eval_windows": float(pt0["fraction_affected_eval_windows"]),
                    "n_surviving_eval_windows": int(pt0["n_surviving_eval_windows"]),
                    "surviving_accuracy_mean": float(np.mean(accs)),
                    "surviving_accuracy_std": (
                        float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
                    ),
                    "surviving_accuracy": float(accs[0]),
                }
            )
        return (
            {
                "filtering_mode": mode_name,
                "summary": summarize_across_seeds(seed_metrics),
                "metrics": seed_metrics[0],
                "per_seed_metrics": seed_metrics,
                "audit": {
                    **seed_audits[0],
                    "guard_band_curve": agg_curve,
                },
            },
            np.stack(preds_list, axis=0),
        )

    sep_res, sep_preds = _run_branch("separate_segment_matched_window", X_sep_tr, X_sep_te)
    full_res, full_preds = _run_branch("full_recording_matched_window", X_full_tr, X_full_te)
    diff_ci = subject_cluster_paired_bootstrap_ci(
        y_te, s_te, sep_preds, full_preds, n_boot=2000, seed=int(seeds[0])
    )

    n_kept_recs = sum(1 for r in rec_qc if r["status"] == "kept")
    dropped_recs = [r for r in rec_qc if r["status"] != "kept"]
    return {
        "cut_alignment": f"floor(duration * {train_frac} / {step_sec}) * {step_sec}s",
        "seeds": [int(s) for s in seeds],
        "guard_bands_sec": [float(g) for g in guard_bands],
        "n_train_windows": int(y_tr.size),
        "n_test_windows": int(y_te.size),
        "n_recordings_input": len(cohort.recordings),
        "n_recordings_kept": n_kept_recs,
        "n_recordings_dropped": len(dropped_recs),
        "dropped_recordings": dropped_recs,
        "matched_recording_qc": rec_qc,
        "separate_segment_filter": sep_res,
        "full_recording_filter": full_res,
        "difference_sep_minus_full_ci": diff_ci,
    }
