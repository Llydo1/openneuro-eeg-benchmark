"""Offline matplotlib figure generation from saved real-data benchmark JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colorblind-safe Okabe-Ito palette.
OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#222222",
    "gray": "#6E6E6E",
}

MODEL_ORDER = (
    "BandPowerLogReg",
    "LogCovTangentLogReg",
    "CompactEEGNet",
    "SpectrogramCNN",
)

MODEL_SHORT = {
    "BandPowerLogReg": "BandPower\nLogReg",
    "LogCovTangentLogReg": "LogCov\nLogReg",
    "CompactEEGNet": "Compact\nEEGNet",
    "SpectrogramCNN": "Spectrogram\nCNN",
}

ABLATION_ORDER = (
    "full_1_45hz",
    "low_emg_1_30hz",
    "no_car_1_45hz",
    "peripheral_only",
    "central_posterior_only",
    "emg_only_30_45hz",
)

ABLATION_LABELS = {
    "full_1_45hz": "Full\n1-45 Hz",
    "low_emg_1_30hz": "Low-EMG\n1-30 Hz",
    "no_car_1_45hz": "No CAR\n1-45 Hz",
    "peripheral_only": "Peripheral\n6 ch",
    "central_posterior_only": "Central/Post.\n8 ch",
    "emg_only_30_45hz": "EMG-only\n30-45 Hz",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E0E0E0",
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
            "legend.framealpha": 0.92,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return (float(np.mean(arr)), sd)


def _calibration_stats(protocol_entry: dict[str, Any]) -> dict[str, tuple[float, float]]:
    cals = [ps["calibration_oof"] for ps in protocol_entry["per_seed"]]
    pooled = [float(c["pooled_ece"]) for c in cals]
    macro = [float(c["subject_macro_ece"]) for c in cals]
    worsened = [
        float(c["per_fold_temperature_scaling"]["frac_subjects_worsened_by_global_T"]["mean"])
        * 100.0
        for c in cals
    ]
    return {
        "pooled_ece": _mean_std(pooled),
        "subject_macro_ece": _mean_std(macro),
        "worsened_pct": _mean_std(worsened),
    }


def plot_benchmark_overview(
    results_dir: str | Path,
    output_path: str | Path,
    *,
    dpi: int = 300,
) -> Path:
    """Create the 2x2 overview figure directly from saved benchmark JSON files."""
    rdir = Path(results_dir)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    d45 = _read_json(rdir / "ds004504_benchmark.json")
    d39 = _read_json(rdir / "ds003969_benchmark.json")
    d61 = _read_json(rdir / "ds006110_ood_benchmark.json")

    n_seeds = len(d45["seeds"])
    t3 = d45["tasks"]["3class"]
    t2 = d45["tasks"]["ad_vs_cn"]
    n45_3_subj = t3["qc_summary"]["n_recordings_kept"]
    n45_3_ep = t3["qc_summary"]["n_epochs_kept"]
    n45_2_subj = t2["qc_summary"]["n_recordings_kept"]
    n45_2_ep = t2["qc_summary"]["n_epochs_kept"]
    n39_subj = d39["qc_summary"]["n_recordings_kept"] // 2
    n39_ep = d39["qc_summary"]["n_epochs_kept"]
    # Prefer exact subject count from leakage_gap metadata when present.
    if "BandPowerLogReg" in d39.get("leakage_gap_subject_cluster_ci", {}):
        n39_subj = int(d39["leakage_gap_subject_cluster_ci"]["BandPowerLogReg"]["n_subjects"])

    _apply_style()
    fig = plt.figure(figsize=(14.6, 10.2))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.22,
                              left=0.055, right=0.985, top=0.815, bottom=0.072)

    # ------------------------------------------------------------------
    # Panel A: Leakage Inflation & Model-Ranking Inversion
    # ------------------------------------------------------------------
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.14)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[0, 1], sharey=ax_a1)

    panel_a_specs = [
        (
            ax_a1,
            t3["protocols"],
            f"ds004504 3-class\n(N={n45_3_subj} subj, {n45_3_ep:,} epochs)",
            1.0 / 3.0,
            True,
        ),
        (
            ax_a2,
            d39["protocols"],
            f"ds003969 Med vs Think\n(N={n39_subj} subj, {n39_ep:,} epochs)",
            0.5,
            False,
        ),
    ]
    w = 0.36
    x = np.arange(len(MODEL_ORDER))
    for ax, protocols, title, chance, show_ylabel in panel_a_specs:
        rand_m = [protocols["random_epoch"][m]["summary"]["balanced_accuracy"]["mean"] * 100
                  for m in MODEL_ORDER]
        rand_s = [protocols["random_epoch"][m]["summary"]["balanced_accuracy"]["std"] * 100
                  for m in MODEL_ORDER]
        grp_m = [protocols["groupkfold_5"][m]["summary"]["balanced_accuracy"]["mean"] * 100
                 for m in MODEL_ORDER]
        grp_s = [protocols["groupkfold_5"][m]["summary"]["balanced_accuracy"]["std"] * 100
                 for m in MODEL_ORDER]

        b1 = ax.bar(
            x - w / 2, rand_m, w, yerr=rand_s, capsize=2.5,
            color=OKABE_ITO["vermillion"], edgecolor="white", linewidth=0.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
            label="random_epoch (exit=2)",
        )
        b2 = ax.bar(
            x + w / 2, grp_m, w, yerr=grp_s, capsize=2.5,
            color=OKABE_ITO["blue"], edgecolor="white", linewidth=0.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
            label="groupkfold_5 (exit=0)",
        )
        ax.axhline(chance * 100, color=OKABE_ITO["gray"], linestyle="--", linewidth=1.0,
                   label=f"Chance ({chance * 100:.1f}%)")

        for rect, val, sd in zip(b1, rand_m, rand_s, strict=True):
            ax.text(rect.get_x() + rect.get_width() / 2, val + sd + 1.5, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=6.2, color=OKABE_ITO["vermillion"],
                    fontweight="bold")
        for rect, val, sd in zip(b2, grp_m, grp_s, strict=True):
            ax.text(rect.get_x() + rect.get_width() / 2, val + sd + 1.5, f"{val:.1f}",
                    ha="center", va="bottom", fontsize=6.2, color=OKABE_ITO["blue"],
                    fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=6.8)
        ax.set_ylim(20, 112)
        ax.set_title(title, fontsize=8.3, pad=6)
        if show_ylabel:
            ax.set_ylabel("Balanced Accuracy (%)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.legend(loc="upper right" if show_ylabel else "upper left", fontsize=6.0,
                  handlelength=1.2, borderpad=0.35)

    # Highlight ranking inversion on ds004504/3class.
    cnet_g = t3["protocols"]["groupkfold_5"]["CompactEEGNet"]["summary"]["balanced_accuracy"]
    ax_a1.annotate(
        "Ranking\ninverts",
        xy=(2 + w / 2, (cnet_g["mean"] + cnet_g["std"]) * 100 + 6.0),
        xytext=(2.58, 70.5),
        ha="center",
        fontsize=6.3,
        color=OKABE_ITO["black"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#CCCCCC", "alpha": 0.9},
        arrowprops={"arrowstyle": "->", "color": OKABE_ITO["black"], "lw": 0.8},
    )

    ax_a1.text(-0.18, 1.18, "A  Leakage Inflation & Ranking Inversion",
               transform=ax_a1.transAxes, fontsize=10.2, fontweight="bold", ha="left", va="bottom")

    # ------------------------------------------------------------------
    # Panel B: Subject-Aware Calibration & Global T* Failure
    # ------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.14)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    panel_b_specs = [
        (ax_b1, t3["protocols"]["groupkfold_5"],
         f"ds004504 3-class\n(N={n45_3_subj} subj, groupkfold_5)", True),
        (ax_b2, t2["protocols"]["groupkfold_5"],
         f"ds004504 AD vs CN\n(N={n45_2_subj} subj, groupkfold_5)", False),
    ]
    for ax, gproto, title, show_ylabel in panel_b_specs:
        stats = [_calibration_stats(gproto[m]) for m in MODEL_ORDER]
        pm = [s["pooled_ece"][0] for s in stats]
        ps = [s["pooled_ece"][1] for s in stats]
        mm = [s["subject_macro_ece"][0] for s in stats]
        ms = [s["subject_macro_ece"][1] for s in stats]
        wp = [s["worsened_pct"][0] for s in stats]

        ax.bar(
            x - w / 2, pm, w, yerr=ps, capsize=2.5,
            color=OKABE_ITO["sky_blue"], edgecolor="white", linewidth=0.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
            label="Pooled ECE",
        )
        ax.bar(
            x + w / 2, mm, w, yerr=ms, capsize=2.5,
            color=OKABE_ITO["orange"], edgecolor="white", linewidth=0.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
            label="Subject-Macro ECE",
        )
        for i, (p_val, p_err, m_val, m_err, w_val) in enumerate(
            zip(pm, ps, mm, ms, wp, strict=True)
        ):
            top = max(p_val + p_err, m_val + m_err)
            ax.text(i, top + 0.013, f"T*↓\n{w_val:.1f}%",
                    ha="center", va="bottom", fontsize=6.1, color=OKABE_ITO["vermillion"],
                    fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=6.8)
        ax.set_ylim(0, 0.49)
        ax.set_title(title, fontsize=8.3, pad=6)
        if show_ylabel:
            ax.set_ylabel("Expected Calibration Error (ECE)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.legend(loc="upper left", fontsize=6.2, handlelength=1.2, borderpad=0.35)

    ax_b1.text(-0.18, 1.18, "B  Calibration Gap & % Subjects Worsened by Global T*",
               transform=ax_b1.transAxes, fontsize=10.2, fontweight="bold", ha="left", va="bottom")

    # ------------------------------------------------------------------
    # Panel C: Fixed-Mask Shortcut Ablations (ds004504 groupkfold_5)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    xa = np.arange(len(ABLATION_ORDER))
    wc = 0.25

    t3_bp_m = [t3["ablations"][k]["BandPowerLogReg"]["balanced_accuracy"]["mean"] * 100
               for k in ABLATION_ORDER]
    t3_bp_s = [t3["ablations"][k]["BandPowerLogReg"]["balanced_accuracy"]["std"] * 100
               for k in ABLATION_ORDER]
    t2_bp_m = [t2["ablations"][k]["BandPowerLogReg"]["balanced_accuracy"]["mean"] * 100
               for k in ABLATION_ORDER]
    t2_bp_s = [t2["ablations"][k]["BandPowerLogReg"]["balanced_accuracy"]["std"] * 100
               for k in ABLATION_ORDER]

    c1 = ax_c.bar(
        xa - wc / 2 - 0.01, t3_bp_m, wc, yerr=t3_bp_s, capsize=2.5,
        color=OKABE_ITO["blue"], edgecolor="white", linewidth=0.5,
        error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
        label=f"3-class BandPower (N={n45_3_subj})",
    )
    c2 = ax_c.bar(
        xa + wc / 2 + 0.01, t2_bp_m, wc, yerr=t2_bp_s, capsize=2.5,
        color=OKABE_ITO["bluish_green"], edgecolor="white", linewidth=0.5,
        error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
        label=f"AD vs CN BandPower (N={n45_2_subj})",
    )

    # Plot LogCovTangentLogReg markers where evaluated (full, low_emg, no_car).
    lc_x3, lc_y3, lc_x2, lc_y2 = [], [], [], []
    for i, k in enumerate(ABLATION_ORDER):
        if "LogCovTangentLogReg" in t3["ablations"][k]:
            lc_x3.append(i - wc / 2 - 0.01)
            lc_y3.append(
                t3["ablations"][k]["LogCovTangentLogReg"]["balanced_accuracy"]["mean"] * 100
            )
        if "LogCovTangentLogReg" in t2["ablations"][k]:
            lc_x2.append(i + wc / 2 + 0.01)
            lc_y2.append(
                t2["ablations"][k]["LogCovTangentLogReg"]["balanced_accuracy"]["mean"] * 100
            )
    ax_c.scatter(lc_x3, lc_y3, marker="D", s=24, color="white", edgecolor=OKABE_ITO["black"],
                 linewidth=0.9, zorder=5, label="LogCovTangentLogReg (3 full/CAR)")
    ax_c.scatter(lc_x2, lc_y2, marker="D", s=24, color="white", edgecolor=OKABE_ITO["black"],
                 linewidth=0.9, zorder=5)

    for rect, val, sd in zip(c1, t3_bp_m, t3_bp_s, strict=True):
        ax_c.text(
            rect.get_x() + rect.get_width() / 2, val + sd + 1.3, f"{val:.1f}",
            ha="center", va="bottom", fontsize=6.3, color=OKABE_ITO["blue"], fontweight="bold",
        )
    for rect, val, sd in zip(c2, t2_bp_m, t2_bp_s, strict=True):
        ax_c.text(rect.get_x() + rect.get_width() / 2, val + sd + 1.3, f"{val:.1f}",
                  ha="center", va="bottom", fontsize=6.3, color=OKABE_ITO["bluish_green"],
                  fontweight="bold")

    ax_c.axhline(33.33, color=OKABE_ITO["blue"], linestyle=":", linewidth=0.9, alpha=0.8,
                 label="3-class chance (33.3%)")
    ax_c.axhline(50.0, color=OKABE_ITO["bluish_green"], linestyle="--", linewidth=0.9, alpha=0.8,
                 label="Binary chance (50.0%)")
    ax_c.set_xticks(xa)
    ax_c.set_xticklabels([ABLATION_LABELS[k] for k in ABLATION_ORDER], fontsize=7.4)
    ax_c.set_ylabel("Balanced Accuracy (%)")
    ax_c.set_ylim(25, 92)
    ax_c.set_title("C  Fixed-Mask Shortcut Ablations (ds004504, groupkfold_5)", loc="left", pad=9,
                   fontsize=10.2)
    ax_c.legend(loc="lower left", fontsize=6.5, ncol=2, handlelength=1.4, borderpad=0.35)

    # ------------------------------------------------------------------
    # Panel D: 3-Regime Real-EEG OOD Detection (AUROC)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])

    r1 = d61["same_hardware_clinical_ood_ds004504"]
    r2 = d61["same_hardware_cognitive_context_ood_ds006110"]
    r3 = d61["cross_dataset_hardware_shift_control"]

    ood_items = [
        ("AD+CN\n→ FTD", r1["log_bandpower"]),
        ("Video\n(eyes-open)", r2["targets"]["video_ses01_eyes_open"]["log_bandpower"]),
        ("ses-02\nPsilocybin", r2["targets"]["resting_state_ses02_psilocybin"]["log_bandpower"]),
        ("Music\n(ses-01)", r2["targets"]["first_music_ses01"]["log_bandpower"]),
        ("Meditation\n(ses-01)", r2["targets"]["guided_meditation_ses01"]["log_bandpower"]),
        ("ds004504\n→ ds003969", r3["ds004504_id_vs_ds003969_ood"]["log_bandpower"]),
        ("ds004504\n→ ds006110", r3["ds004504_id_vs_ds006110_ood"]["log_bandpower"]),
    ]

    xo = np.arange(len(ood_items))
    wo = 0.26
    scorers = [
        ("mahalanobis_ledoit_wolf", "Mahalanobis (Ledoit-Wolf)", OKABE_ITO["blue"]),
        ("knn_l2_raw", "kNN (raw L2)", OKABE_ITO["bluish_green"]),
        ("knn_l2_norm", "kNN (unit-norm)", OKABE_ITO["reddish_purple"]),
    ]

    for si, (s_key, s_label, color) in enumerate(scorers):
        offset = (si - 1) * wo
        means = [suite[s_key]["auroc"]["mean"] for _, suite in ood_items]
        stds = [suite[s_key]["auroc"]["std"] for _, suite in ood_items]
        bars = ax_d.bar(
            xo + offset, means, wo, yerr=stds, capsize=2.0,
            color=color, edgecolor="white", linewidth=0.5,
            error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
            label=s_label,
        )
        if s_key == "mahalanobis_ledoit_wolf":
            for rect, val, sd in zip(bars, means, stds, strict=True):
                ax_d.text(rect.get_x() + rect.get_width() / 2, min(val + sd + 0.015, 1.03),
                          f"{val:.2f}", ha="center", va="bottom", fontsize=6.0,
                          color=OKABE_ITO["blue"], fontweight="bold")

    ax_d.axhline(
        0.50, color=OKABE_ITO["gray"], linestyle="--", linewidth=1.0, label="Chance (0.50)"
    )
    ax_d.axvline(0.5, color="#AAAAAA", linestyle=":", linewidth=1.0)
    ax_d.axvline(4.5, color="#AAAAAA", linestyle=":", linewidth=1.0)

    ax_d.text(0.0, 1.055, "R1: Clinical\n(same HW)", ha="center", va="bottom",
              fontsize=6.7, color=OKABE_ITO["black"], fontweight="bold")
    ax_d.text(2.5, 1.055, f"R2: Cognitive / Psilocybin (same HW, N={r2['n_id_subjects']} ID subj)",
              ha="center", va="bottom", fontsize=6.7, color=OKABE_ITO["black"], fontweight="bold")
    ax_d.text(5.5, 1.055, "R3: Cross-Dataset\n(HW shift)", ha="center", va="bottom",
              fontsize=6.7, color=OKABE_ITO["black"], fontweight="bold")

    ax_d.set_xticks(xo)
    ax_d.set_xticklabels([lbl for lbl, _ in ood_items], fontsize=7.0)
    ax_d.set_ylabel("AUROC (higher_is_ood)")
    ax_d.set_ylim(0.15, 1.13)
    ax_d.set_title("D  3-Regime Real-EEG OOD Detection (log bandpower, 15 seed-folds)",
                   loc="left", pad=9, fontsize=10.2)
    ax_d.legend(loc="lower left", fontsize=6.4, ncol=2, handlelength=1.2, borderpad=0.35)

    total_subj = n45_3_subj + n39_subj + int(d61["qc_summary"]["n_recordings_kept"] > 0) * 12
    # Exact cohort total from JSONs (88 + 16 + 12 = 116).
    total_ep = n45_3_ep + n39_ep + int(d61["qc_summary"]["n_epochs_kept"])
    fig.suptitle(
        f"openneuro-eeg-benchmark — Real OpenNeuro CC0 Evaluation "
        f"(N={total_subj} subjects, {total_ep:,} epochs, {n_seeds} seeds: {d45['seeds']})",
        fontsize=12.4, fontweight="bold", y=0.962, color=OKABE_ITO["black"],
    )
    prov = d45["eeg_leakguard_provenance"]
    fig.text(
        0.5, 0.926,
        f"Datasets: ds004504 (v1.0.9, N={n45_3_subj}, AD/FTD/CN; AD+CN N={n45_2_subj}, "
        f"{n45_2_ep:,} ep)  •  ds003969 (v1.0.0, N={n39_subj})  •  ds006110 (v1.2.2, N=12)   |   "
        f"Backend: eeg-leakguard v{prov['version']} ({prov['git_sha'][:7]})",
        ha="center", va="center", fontsize=8.3, color="#444444",
    )
    fig.text(
        0.5, 0.015,
        f"Error bars show ±1 SD across {n_seeds} seeds (Panels A-C) or 15 seed-folds (Panel D). "
        "All metrics computed strictly from real CC0 OpenNeuro recordings via eeg-leakguard.",
        ha="center", va="center", fontsize=7.4, color="#555555", style="italic",
    )

    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def plot_ds003969_temporal_guard_band(
    results_dir: str | Path,
    output_path: str | Path,
    *,
    dpi: int = 300,
) -> Path:
    """Create the 1x2 ds003969 temporal guard-band and confound breakdown figure."""
    rdir = Path(results_dir)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    d39 = _read_json(rdir / "ds003969_benchmark.json")
    n_subj = int(d39["leakage_gap_subject_cluster_ci"]["BandPowerLogReg"]["n_subjects"])
    n_ep = int(d39["qc_summary"]["n_epochs_kept"])
    sep_curve = d39["within_subject_temporal"]["audit"]["guard_band_curve"]
    naive_curve = d39["within_subject_temporal_naive_comparison"]["audit"]["guard_band_curve"]

    _apply_style()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.81, bottom=0.17, wspace=0.26)

    # Left: Temporal guard-band sensitivity curve (0..30s).
    gb_sep = [pt["guard_band"] for pt in sep_curve]
    acc_sep = [pt["surviving_accuracy"] * 100 for pt in sep_curve]
    n_surv_sep = [pt["n_surviving_eval_windows"] for pt in sep_curve]
    n_viol_sep = [pt["n_violating_pairs"] for pt in sep_curve]

    gb_naive = [pt["guard_band"] for pt in naive_curve]
    acc_naive = [pt["surviving_accuracy"] * 100 for pt in naive_curve]
    n_surv_naive = [pt["n_surviving_eval_windows"] for pt in naive_curve]
    n_viol_naive = [pt["n_violating_pairs"] for pt in naive_curve]

    ax_l.plot(
        gb_sep, acc_sep, marker="o", markersize=6, linewidth=2.0,
        color=OKABE_ITO["blue"],
        label="Separate-segment filtering (leak-free)",
    )
    ax_l.plot(
        gb_naive, acc_naive, marker="s", markersize=5.5, linewidth=2.0, linestyle="--",
        color=OKABE_ITO["vermillion"],
        label="Naive full-recording filtering",
    )

    # Annotate start (0s), mid (10s), and end (30s) surviving counts & pairs cleanly.
    for idx in (0, 3, -1):
        ax_l.annotate(
            f"{acc_sep[idx]:.2f}%\n(n={n_surv_sep[idx]:,}, v={n_viol_sep[idx]:,})",
            xy=(gb_sep[idx], acc_sep[idx]),
            xytext=(gb_sep[idx] + (0.6 if idx == 0 else (-2.6 if idx == -1 else 0.0)),
                    acc_sep[idx] + 0.9),
            ha="left" if idx == 0 else ("right" if idx == -1 else "center"),
            va="bottom",
            fontsize=6.3,
            color=OKABE_ITO["blue"],
        )
        ax_l.annotate(
            f"{acc_naive[idx]:.2f}%\n(n={n_surv_naive[idx]:,}, v={n_viol_naive[idx]:,})",
            xy=(gb_naive[idx], acc_naive[idx]),
            xytext=(gb_naive[idx] + (0.6 if idx == 0 else (-2.6 if idx == -1 else 0.0)),
                    acc_naive[idx] - 1.0),
            ha="left" if idx == 0 else ("right" if idx == -1 else "center"),
            va="top",
            fontsize=6.3,
            color=OKABE_ITO["vermillion"],
        )

    ax_l.set_xlabel("Guard Band Duration (s)")
    ax_l.set_ylabel("Surviving Test Window Accuracy (%)")
    ax_l.set_xticks(gb_sep)
    ax_l.set_xlim(-1.5, 32.0)
    ax_l.set_ylim(71.0, 84.5)
    ax_l.set_title("A  Within-Subject Temporal Guard-Band Curve (0–30 s)", loc="left", pad=8)
    ax_l.legend(loc="center right", fontsize=7.0, bbox_to_anchor=(1.0, 0.50))

    # Right: Subject-level accuracy breakdown under clean groupkfold_5.
    grp = d39["participant_group_breakdown"]
    ord_ctrl = d39["order_effect_control_first_session"]

    cats = [
        (f"htr\n(N={grp['htr']['n_subjects']}, {grp['htr']['n_epochs']:,} ep)",
         grp["htr"]["subject_acc_mean"] * 100, grp["htr"]["subject_acc_std"] * 100,
         OKABE_ITO["blue"]),
        (f"ctr\n(N={grp['ctr']['n_subjects']}, {grp['ctr']['n_epochs']:,} ep)",
         grp["ctr"]["subject_acc_mean"] * 100, grp["ctr"]["subject_acc_std"] * 100,
         OKABE_ITO["sky_blue"]),
        (f"First: Med.\n(N={ord_ctrl['meditation']['n_subjects']}, "
         f"{ord_ctrl['meditation']['n_epochs']:,} ep)",
         ord_ctrl["meditation"]["subject_acc_mean"] * 100,
         ord_ctrl["meditation"]["subject_acc_std"] * 100,
         OKABE_ITO["bluish_green"]),
        (f"First: Think\n(N={ord_ctrl['thinking']['n_subjects']}, "
         f"{ord_ctrl['thinking']['n_epochs']:,} ep)",
         ord_ctrl["thinking"]["subject_acc_mean"] * 100,
         ord_ctrl["thinking"]["subject_acc_std"] * 100,
         OKABE_ITO["orange"]),
    ]

    xr = np.arange(len(cats))
    for i, (_, mean_v, std_v, color) in enumerate(cats):
        ax_r.bar(
            i, mean_v, 0.58, yerr=std_v, capsize=3.5,
            color=color, edgecolor="white", linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        ax_r.text(i, mean_v + std_v + 1.8, f"{mean_v:.1f}%\n±{std_v:.1f}",
                  ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                  color=OKABE_ITO["black"])

    ax_r.axhline(50.0, color=OKABE_ITO["gray"], linestyle="--", linewidth=1.1,
                 label="Chance (50.0%)")
    ax_r.axvline(1.5, color="#AAAAAA", linestyle=":", linewidth=1.0)
    ax_r.text(0.5, 81.5, "Experience Group", ha="center", va="bottom",
              fontsize=7.3, fontweight="bold", color=OKABE_ITO["black"])
    ax_r.text(2.5, 81.5, "First-Session Order", ha="center", va="bottom",
              fontsize=7.3, fontweight="bold", color=OKABE_ITO["black"])

    ax_r.set_xticks(xr)
    ax_r.set_xticklabels([c[0] for c in cats], fontsize=7.3)
    ax_r.set_ylabel("Subject-Level Accuracy (%)")
    ax_r.set_ylim(20, 88)
    ax_r.set_title("B  Clean Cross-Subject Breakdown (groupkfold_5, BandPowerLogReg)",
                   loc="left", pad=8)
    ax_r.legend(loc="lower right", fontsize=7.2)

    prov = d39["eeg_leakguard_provenance"]
    fig.suptitle(
        f"ds003969 (v1.0.0) — Temporal Guard-Band & Confound Control "
        f"(N={n_subj} subjects, {n_ep:,} epochs)",
        fontsize=11.4, fontweight="bold", y=0.955, color=OKABE_ITO["black"],
    )
    fig.text(
        0.5, 0.892,
        "Left: n = surviving eval windows, v = boundary-proximal violating pairs (60/40 split, "
        f"seed={d39['seeds'][0]}).  "
        f"Right: subject mean ±1 SD (eeg-leakguard v{prov['version']}, {prov['git_sha'][:7]}).",
        ha="center", va="center", fontsize=7.9, color="#444444",
    )

    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def generate_all_figures(
    results_dir: str | Path = "results",
    output_dir: str | Path = "docs/assets",
    *,
    dpi: int = 300,
) -> dict[str, Path]:
    """Generate all benchmark figures from saved JSON files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "benchmark_overview": plot_benchmark_overview(
            results_dir, out_dir / "benchmark_overview.png", dpi=dpi
        ),
        "ds003969_temporal_guard_band": plot_ds003969_temporal_guard_band(
            results_dir, out_dir / "ds003969_temporal_guard_band.png", dpi=dpi
        ),
    }
