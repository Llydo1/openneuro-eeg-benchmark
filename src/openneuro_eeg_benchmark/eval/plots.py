"""Offline matplotlib figure generation from saved real-data benchmark JSONs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colorblind-safe Okabe-Ito palette (aligned with eeg-leakguard).
OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "sep": "#CBD5E1",
}

MODEL_ORDER = (
    "BandPowerLogReg",
    "LogCovTangentLogReg",
    "CompactEEGNet",
    "SpectrogramCNN",
)

MODEL_SHORT = {
    "BandPowerLogReg": "BandPower\nLogReg",
    "LogCovTangentLogReg": "LogCov\nTangent",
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
    "full_1_45hz": "Full 1–45 Hz",
    "low_emg_1_30hz": "Low-EMG 1–30 Hz",
    "no_car_1_45hz": "No CAR 1–45 Hz",
    "peripheral_only": "Peripheral (6 ch)",
    "central_posterior_only": "Central/Post. (8 ch)",
    "emg_only_30_45hz": "EMG-only 30–45 Hz",
}

LABEL_BBOX = {
    "boxstyle": "square,pad=0.08",
    "facecolor": "white",
    "edgecolor": "none",
    "alpha": 0.90,
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.4,
            "axes.unicode_minus": False,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": OKABE_ITO["grid"],
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "xtick.color": OKABE_ITO["slate"],
            "ytick.color": OKABE_ITO["slate"],
            "legend.fontsize": 7.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.94,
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


def _extract_pfts_metric(
    protocol_entry: dict[str, Any], field: str
) -> tuple[float, float]:
    vals = [
        float(ps["calibration_oof"]["per_fold_temperature_scaling"][field]["mean"])
        for ps in protocol_entry["per_seed"]
    ]
    return _mean_std(vals)


def _resolve_ds006110_subjects(d61: dict[str, Any], rdir: Path) -> int:
    subj_ood = (
        d61.get("subject_level_p_gt_n_ood", {})
        .get("cross_dataset_hardware_shift_control", {})
        .get("ds004504_id_vs_ds006110_ood", {})
    )
    if isinstance(subj_ood, dict) and subj_ood.get("n_ood_subjects"):
        return int(subj_ood["n_ood_subjects"])
    meta_csv = rdir / "ds006110_epochs_meta.csv"
    if meta_csv.is_file():
        with meta_csv.open("r", encoding="utf-8", newline="") as fh:
            return len({row["subject"] for row in csv.DictReader(fh) if row.get("subject")})
    return int(d61["same_hardware_cognitive_context_ood_ds006110"]["n_id_subjects"])


def _plot_panel_a(
    fig: Any,
    spec: Any,
    t3_protocols: dict[str, Any],
    d39_protocols: dict[str, Any],
    *,
    n45_subj: int,
    n45_ep: int,
    n39_subj: int,
    n39_ep: int,
) -> None:
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=spec, wspace=0.14)
    ax1 = fig.add_subplot(gs_a[0, 0])
    ax2 = fig.add_subplot(gs_a[0, 1], sharey=ax1)
    y_pos = np.arange(len(MODEL_ORDER), dtype=float)

    configs = [
        (
            ax1,
            t3_protocols,
            f"ds004504 3-class\n(N={n45_subj} subj, {n45_ep:,} epochs)",
            100.0 / 3.0,
            "Chance (33.3%)",
            True,
        ),
        (
            ax2,
            d39_protocols,
            f"ds003969 Med vs Think\n(N={n39_subj} subj, {n39_ep:,} epochs)",
            50.0,
            "Chance (50.0%)",
            False,
        ),
    ]

    for ax, protocols, title, chance_pct, chance_lbl, show_y in configs:
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=OKABE_ITO["grid"], linewidth=0.7)
        grp_m = [
            protocols["groupkfold_5"][m]["summary"]["balanced_accuracy"]["mean"] * 100.0
            for m in MODEL_ORDER
        ]
        grp_s = [
            protocols["groupkfold_5"][m]["summary"]["balanced_accuracy"]["std"] * 100.0
            for m in MODEL_ORDER
        ]
        rnd_m = [
            protocols["random_epoch"][m]["summary"]["balanced_accuracy"]["mean"] * 100.0
            for m in MODEL_ORDER
        ]
        rnd_s = [
            protocols["random_epoch"][m]["summary"]["balanced_accuracy"]["std"] * 100.0
            for m in MODEL_ORDER
        ]

        ax.axvline(chance_pct, color=OKABE_ITO["muted"], linestyle="--", linewidth=1.0,
                   label=chance_lbl, zorder=1)
        for yi in range(len(MODEL_ORDER)):
            ax.plot([grp_m[yi], rnd_m[yi]], [yi, yi], color="#94A3B8", linewidth=1.9, zorder=2)

        ax.errorbar(
            grp_m, y_pos, xerr=grp_s, fmt="o", color=OKABE_ITO["blue"],
            markersize=6.4, elinewidth=1.3, capsize=2.6, zorder=4,
            label="Subject-grouped 5-fold",
        )
        ax.errorbar(
            rnd_m, y_pos, xerr=rnd_s, fmt="o", color=OKABE_ITO["vermillion"],
            markersize=6.4, elinewidth=1.3, capsize=2.6, zorder=4,
            label="Random epoch split (leaked)",
        )

        for yi in range(len(MODEL_ORDER)):
            ax.text(
                grp_m[yi] - grp_s[yi] - 1.5, yi, f"{grp_m[yi]:.1f}",
                ha="right", va="center", fontsize=6.5, fontweight="bold",
                color=OKABE_ITO["blue"], bbox=LABEL_BBOX,
            )
            ax.text(
                rnd_m[yi] + rnd_s[yi] + 1.5, yi, f"{rnd_m[yi]:.1f}",
                ha="left", va="center", fontsize=6.5, fontweight="bold",
                color=OKABE_ITO["vermillion"], bbox=LABEL_BBOX,
            )

        ax.set_yticks(y_pos)
        if show_y:
            ax.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=7.6)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_ylim(-0.55, len(MODEL_ORDER) - 0.45)
        ax.invert_yaxis()
        ax.set_xlim(22, 108)
        ax.set_xlabel("Balanced accuracy (%)")
        ax.set_title(title, fontsize=8.4, fontweight="bold", color=OKABE_ITO["black"], pad=7)
        ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1,
                  fontsize=6.6, frameon=False, handletextpad=0.4)

    ax1.text(
        -0.28, 1.19,
        "A  Leakage Inflation & Ranking Inversion (mean ± 1 SD, 3 seeds)",
        transform=ax1.transAxes, fontsize=10.0, fontweight="bold",
        color=OKABE_ITO["black"], ha="left", va="bottom",
    )


def _plot_panel_b(
    fig: Any,
    spec: Any,
    t3_grp: dict[str, Any],
    t2_grp: dict[str, Any],
    *,
    n45_3_subj: int,
    n45_2_subj: int,
) -> None:
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=spec, wspace=0.14)
    ax1 = fig.add_subplot(gs_b[0, 0])
    ax2 = fig.add_subplot(gs_b[0, 1], sharey=ax1)
    y_pos = np.arange(len(MODEL_ORDER), dtype=float)

    configs = [
        (
            ax1, t3_grp,
            f"ds004504 3-class\n(N={n45_3_subj} subj, subject-grouped)",
            float(np.log(3.0)), "ln 3 (1.10)", True,
        ),
        (
            ax2, t2_grp,
            f"ds004504 AD vs CN\n(N={n45_2_subj} subj, subject-grouped)",
            float(np.log(2.0)), "ln 2 (0.69)", False,
        ),
    ]

    for ax, gproto, title, ref_val, ref_lbl, show_y in configs:
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=OKABE_ITO["grid"], linewidth=0.7)
        bef_pairs = [_extract_pfts_metric(gproto[m], "test_nll_before") for m in MODEL_ORDER]
        aft_pairs = [_extract_pfts_metric(gproto[m], "test_nll_after") for m in MODEL_ORDER]
        bef_m, bef_s = zip(*bef_pairs, strict=True)
        aft_m, aft_s = zip(*aft_pairs, strict=True)

        ax.axvline(ref_val, color=OKABE_ITO["muted"], linestyle="--", linewidth=1.0,
                   label=f"Uniform baseline ({ref_lbl})", zorder=1)
        for yi in range(len(MODEL_ORDER)):
            ax.plot([aft_m[yi], bef_m[yi]], [yi, yi], color="#94A3B8", linewidth=1.9, zorder=2)

        ax.errorbar(
            bef_m, y_pos, xerr=bef_s, fmt="o", color=OKABE_ITO["vermillion"],
            markersize=6.4, elinewidth=1.3, capsize=2.6, zorder=4,
            label="Uncalibrated",
        )
        ax.errorbar(
            aft_m, y_pos, xerr=aft_s, fmt="o", color=OKABE_ITO["blue"],
            markersize=6.4, elinewidth=1.3, capsize=2.6, zorder=4,
            label="After validation-only T*",
        )

        for yi in range(len(MODEL_ORDER)):
            left_x = min(aft_m[yi] - aft_s[yi], bef_m[yi] - bef_s[yi])
            right_x = max(aft_m[yi] + aft_s[yi], bef_m[yi] + bef_s[yi])
            if aft_m[yi] <= bef_m[yi]:
                ax.text(left_x - 0.03, yi, f"{aft_m[yi]:.2f}", ha="right", va="center",
                        fontsize=6.5, fontweight="bold", color=OKABE_ITO["blue"], bbox=LABEL_BBOX)
                ax.text(right_x + 0.03, yi, f"{bef_m[yi]:.2f}", ha="left", va="center",
                        fontsize=6.5, fontweight="bold", color=OKABE_ITO["vermillion"],
                        bbox=LABEL_BBOX)
            else:
                ax.text(left_x - 0.03, yi, f"{bef_m[yi]:.2f}", ha="right", va="center",
                        fontsize=6.5, fontweight="bold", color=OKABE_ITO["vermillion"],
                        bbox=LABEL_BBOX)
                ax.text(right_x + 0.03, yi, f"{aft_m[yi]:.2f}", ha="left", va="center",
                        fontsize=6.5, fontweight="bold", color=OKABE_ITO["blue"], bbox=LABEL_BBOX)

        ax.set_yticks(y_pos)
        if show_y:
            ax.set_yticklabels([MODEL_SHORT[m] for m in MODEL_ORDER], fontsize=7.6)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_ylim(-0.55, len(MODEL_ORDER) - 0.45)
        ax.invert_yaxis()
        ax.set_xlim(0.22, 2.08)
        ax.set_xlabel("Held-out Test NLL (lower is better)")
        ax.set_title(title, fontsize=8.4, fontweight="bold", color=OKABE_ITO["black"], pad=7)
        ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1,
                  fontsize=6.6, frameon=False, handletextpad=0.4)

    ax1.text(
        -0.28, 1.19,
        "B  Held-Out Test NLL Before → After Validation-Only T*",
        transform=ax1.transAxes, fontsize=10.0, fontweight="bold",
        color=OKABE_ITO["black"], ha="left", va="bottom",
    )


def _plot_panel_c(
    ax: Any,
    t3_abl: dict[str, Any],
    t2_abl: dict[str, Any],
    *,
    n45_3_subj: int,
    n45_2_subj: int,
) -> None:
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=OKABE_ITO["grid"], linewidth=0.7)

    y_pos = np.arange(len(ABLATION_ORDER), dtype=float)
    off = 0.17

    t3_m = [t3_abl[k]["BandPowerLogReg"]["balanced_accuracy"]["mean"] * 100.0
            for k in ABLATION_ORDER]
    t3_s = [t3_abl[k]["BandPowerLogReg"]["balanced_accuracy"]["std"] * 100.0
            for k in ABLATION_ORDER]
    t2_m = [t2_abl[k]["BandPowerLogReg"]["balanced_accuracy"]["mean"] * 100.0
            for k in ABLATION_ORDER]
    t2_s = [t2_abl[k]["BandPowerLogReg"]["balanced_accuracy"]["std"] * 100.0
            for k in ABLATION_ORDER]

    ax.axvline(100.0 / 3.0, color=OKABE_ITO["blue"], linestyle=":", linewidth=1.0, alpha=0.8,
               label="3-class chance (33.3%)", zorder=1)
    ax.axvline(50.0, color=OKABE_ITO["bluish_green"], linestyle="--", linewidth=1.0, alpha=0.8,
               label="Binary chance (50.0%)", zorder=1)

    ax.errorbar(
        t3_m, y_pos - off, xerr=t3_s, fmt="o", color=OKABE_ITO["blue"],
        markersize=5.8, elinewidth=1.25, capsize=2.4, zorder=4,
        label=f"3-class BandPower (N={n45_3_subj})",
    )
    ax.errorbar(
        t2_m, y_pos + off, xerr=t2_s, fmt="s", color=OKABE_ITO["bluish_green"],
        markersize=5.5, elinewidth=1.25, capsize=2.4, zorder=4,
        label=f"AD vs CN BandPower (N={n45_2_subj})",
    )

    lc_lbl_done = False
    for yi, k in enumerate(ABLATION_ORDER):
        if "LogCovTangentLogReg" in t3_abl[k]:
            m3 = t3_abl[k]["LogCovTangentLogReg"]["balanced_accuracy"]["mean"] * 100.0
            s3 = t3_abl[k]["LogCovTangentLogReg"]["balanced_accuracy"]["std"] * 100.0
            ax.errorbar(
                m3, yi - off - 0.14, xerr=s3, fmt="D", color="white",
                markeredgecolor=OKABE_ITO["black"], markeredgewidth=0.9,
                markersize=4.1, ecolor=OKABE_ITO["slate"], elinewidth=1.0,
                capsize=2.0, zorder=5,
                label="LogCovTangent (3 full-montage rows, ±1 SD)" if not lc_lbl_done else None,
            )
            lc_lbl_done = True
        if "LogCovTangentLogReg" in t2_abl[k]:
            m2 = t2_abl[k]["LogCovTangentLogReg"]["balanced_accuracy"]["mean"] * 100.0
            s2 = t2_abl[k]["LogCovTangentLogReg"]["balanced_accuracy"]["std"] * 100.0
            ax.errorbar(
                m2, yi + off + 0.14, xerr=s2, fmt="D", color="white",
                markeredgecolor=OKABE_ITO["black"], markeredgewidth=0.9,
                markersize=4.1, ecolor=OKABE_ITO["slate"], elinewidth=1.0,
                capsize=2.0, zorder=5,
            )

    for yi in range(len(ABLATION_ORDER)):
        ax.text(
            t3_m[yi] + t3_s[yi] + 1.2, yi - off, f"{t3_m[yi]:.1f}",
            ha="left", va="center", fontsize=6.4, fontweight="bold",
            color=OKABE_ITO["blue"], bbox=LABEL_BBOX,
        )
        ax.text(
            t2_m[yi] + t2_s[yi] + 1.2, yi + off, f"{t2_m[yi]:.1f}",
            ha="left", va="center", fontsize=6.4, fontweight="bold",
            color=OKABE_ITO["bluish_green"], bbox=LABEL_BBOX,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([ABLATION_LABELS[k] for k in ABLATION_ORDER], fontsize=7.6)
    ax.set_ylim(-0.6, len(ABLATION_ORDER) - 0.4)
    ax.invert_yaxis()
    ax.set_xlim(25, 90)
    ax.set_xlabel("Balanced accuracy (%) — mean ± 1 SD across 3 seeds")
    ax.set_title(
        "C  Fixed-Mask Shortcut Ablations (ds004504, subject-grouped 5-fold)",
        loc="left", pad=10, fontsize=10.0, fontweight="bold", color=OKABE_ITO["black"],
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=3,
              fontsize=6.5, frameon=False, columnspacing=1.0, handletextpad=0.35)


def _plot_panel_d(ax: Any, d61: dict[str, Any]) -> None:
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=OKABE_ITO["grid"], linewidth=0.7)

    r1 = d61["same_hardware_clinical_ood_ds004504"]
    r2 = d61["same_hardware_cognitive_context_ood_ds006110"]
    r3 = d61["cross_dataset_hardware_shift_control"]

    ood_items = [
        ("R1  AD+CN → FTD", r1["log_bandpower"]),
        ("R2  Video (eyes open)", r2["targets"]["video_ses01_eyes_open"]["log_bandpower"]),
        ("R2  ses-02 post-psilocybin",
         r2["targets"]["resting_state_ses02_psilocybin"]["log_bandpower"]),
        ("R2  Music (ses-01)", r2["targets"]["first_music_ses01"]["log_bandpower"]),
        ("R2  Meditation (ses-01)", r2["targets"]["guided_meditation_ses01"]["log_bandpower"]),
        ("R3  ds004504 → ds003969", r3["ds004504_id_vs_ds003969_ood"]["log_bandpower"]),
        ("R3  ds004504 → ds006110", r3["ds004504_id_vs_ds006110_ood"]["log_bandpower"]),
    ]

    y_pos = np.arange(len(ood_items), dtype=float)
    off = 0.22
    scorers = [
        ("mahalanobis_ledoit_wolf", "Mahalanobis (Ledoit-Wolf)", OKABE_ITO["blue"], "o", -off),
        ("knn_l2_raw", "kNN (raw L2)", OKABE_ITO["bluish_green"], "s", 0.0),
        ("knn_l2_norm", "kNN (unit-norm)", OKABE_ITO["reddish_purple"], "D", off),
    ]

    ax.axvline(0.50, color=OKABE_ITO["muted"], linestyle="--", linewidth=1.0, zorder=1)
    ax.axhline(0.5, color=OKABE_ITO["sep"], linestyle="-", linewidth=0.8, zorder=1)
    ax.axhline(4.5, color=OKABE_ITO["sep"], linestyle="-", linewidth=0.8, zorder=1)

    for s_key, s_label, color, marker, dy in scorers:
        means = [suite[s_key]["auroc"]["mean"] for _, suite in ood_items]
        stds = [suite[s_key]["auroc"]["std"] for _, suite in ood_items]
        ax.errorbar(
            means, y_pos + dy, xerr=stds, fmt=marker, color=color,
            markersize=5.1 if marker != "D" else 4.4, elinewidth=1.2,
            capsize=2.1, label=s_label, zorder=4,
        )
        if s_key == "mahalanobis_ledoit_wolf":
            for yi, val in enumerate(means):
                ax.text(
                    1.07, yi, f"{val:.2f}", ha="center", va="center",
                    fontsize=6.6, fontweight="bold", color=OKABE_ITO["blue"],
                )

    ax.text(1.07, -0.58, "LW", ha="center", va="bottom",
            fontsize=6.6, fontweight="bold", color=OKABE_ITO["blue"])

    # Compact subject-level p > N summary directly below the title if present.
    subj_ood = d61.get("subject_level_p_gt_n_ood") or {}
    r1_sub = subj_ood.get("same_hardware_clinical_ood_ds004504", {})
    r2_sub = subj_ood.get("same_hardware_cognitive_context_ood_ds006110", {})
    r3_sub = subj_ood.get("cross_dataset_hardware_shift_control", {})
    sub_parts = []
    if r1_sub.get("log_bandpower"):
        sub_parts.append(
            f"FTD {r1_sub['log_bandpower']['mahalanobis_ledoit_wolf']['auroc']['mean']:.2f}"
        )
    if r2_sub.get("video_ses01_eyes_open", {}).get("log_bandpower"):
        v = r2_sub["video_ses01_eyes_open"]["log_bandpower"]["mahalanobis_ledoit_wolf"]["auroc"]
        sub_parts.append(f"Video {v['mean']:.2f}")
    if r2_sub.get("resting_state_ses02_psilocybin", {}).get("log_bandpower"):
        s2 = r2_sub["resting_state_ses02_psilocybin"]["log_bandpower"]["mahalanobis_ledoit_wolf"]
        sub_parts.append(f"ses-02 {s2['auroc']['mean']:.2f}")
    if r3_sub.get("ds004504_id_vs_ds003969_ood", {}).get("log_bandpower"):
        c3 = r3_sub["ds004504_id_vs_ds003969_ood"]["log_bandpower"]["mahalanobis_ledoit_wolf"]
        sub_parts.append(f"→3969 {c3['auroc']['mean']:.2f}")
    if r3_sub.get("ds004504_id_vs_ds006110_ood", {}).get("log_bandpower"):
        c6 = r3_sub["ds004504_id_vs_ds006110_ood"]["log_bandpower"]["mahalanobis_ledoit_wolf"]
        sub_parts.append(f"→6110 {c6['auroc']['mean']:.2f}")
    if r3_sub.get("ds004504_id_vs_ds006110_ses01_rest_ood", {}).get("log_bandpower"):
        cr = r3_sub["ds004504_id_vs_ds006110_ses01_rest_ood"]["log_bandpower"][
            "mahalanobis_ledoit_wolf"
        ]
        sub_parts.append(f"→6110r {cr['auroc']['mean']:.2f}")
    if sub_parts:
        ax.text(
            0.0, 1.006,
            "Subject p=133 > N LW AUROC: " + ", ".join(sub_parts),
            transform=ax.transAxes, fontsize=5.9, color=OKABE_ITO["muted"],
            ha="left", va="bottom",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for lbl, _ in ood_items], fontsize=7.4)
    ax.set_ylim(-0.65, len(ood_items) - 0.35)
    ax.invert_yaxis()
    ax.set_xlim(0.08, 1.13)
    ax.set_xticks([0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    ax.set_xlabel("AUROC (higher = more OOD; mean ± 1 SD, 15 seed-folds)")
    ax.set_title(
        "D  3-Regime Real-EEG OOD Detection (log bandpower)",
        loc="left", pad=16, fontsize=10.0, fontweight="bold", color=OKABE_ITO["black"],
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=3,
              fontsize=6.6, frameon=False, columnspacing=0.9, handletextpad=0.35)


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

    t3 = d45["tasks"]["3class"]
    t2 = d45["tasks"]["ad_vs_cn"]
    n45_3_subj = int(t3["qc_summary"]["n_recordings_kept"])
    n45_3_ep = int(t3["qc_summary"]["n_epochs_kept"])
    n45_2_subj = int(t2["qc_summary"]["n_recordings_kept"])
    n45_2_ep = int(t2["qc_summary"]["n_epochs_kept"])
    n39_subj = int(d39["leakage_gap_subject_cluster_ci"]["BandPowerLogReg"]["n_subjects"])
    n39_ep = int(d39["qc_summary"]["n_epochs_kept"])
    n61_subj = _resolve_ds006110_subjects(d61, rdir)
    n61_ep = int(d61["qc_summary"]["n_epochs_kept"])
    n_seeds = len(d45["seeds"])

    _apply_style()
    fig = plt.figure(figsize=(15.0, 10.6))
    outer = gridspec.GridSpec(
        2, 2, figure=fig, hspace=0.52, wspace=0.33,
        left=0.095, right=0.982, top=0.835, bottom=0.105,
    )

    _plot_panel_a(
        fig, outer[0, 0], t3["protocols"], d39["protocols"],
        n45_subj=n45_3_subj, n45_ep=n45_3_ep, n39_subj=n39_subj, n39_ep=n39_ep,
    )
    _plot_panel_b(
        fig, outer[0, 1], t3["protocols"]["groupkfold_5"], t2["protocols"]["groupkfold_5"],
        n45_3_subj=n45_3_subj, n45_2_subj=n45_2_subj,
    )
    _plot_panel_c(
        fig.add_subplot(outer[1, 0]), t3["ablations"], t2["ablations"],
        n45_3_subj=n45_3_subj, n45_2_subj=n45_2_subj,
    )
    _plot_panel_d(fig.add_subplot(outer[1, 1]), d61)

    total_subj = n45_3_subj + n39_subj + n61_subj
    total_ep = n45_3_ep + n39_ep + n61_ep
    prov = d45["eeg_leakguard_provenance"]
    sha_short = (prov.get("git_sha") or "unknown")[:7]

    fig.suptitle(
        f"openneuro-eeg-benchmark — OpenNeuro CC0 Summary "
        f"(N = {total_subj}, {total_ep:,} epochs)",
        fontsize=12.6, fontweight="bold", y=0.962, color=OKABE_ITO["black"],
    )
    fig.text(
        0.5, 0.927,
        f"ds004504 v1.0.9 (N={n45_3_subj}; AD+CN N={n45_2_subj}, {n45_2_ep:,} ep)  ·  "
        f"ds003969 v1.0.0 (N={n39_subj})  ·  ds006110 v1.2.2 (N={n61_subj}, {n61_ep:,} ep)   |   "
        f"eeg-leakguard v{prov['version']} ({sha_short})",
        ha="center", va="center", fontsize=8.3, color=OKABE_ITO["slate"],
    )
    fig.text(
        0.5, 0.018,
        f"Whiskers denote ±1 SD across {n_seeds} random seeds (Panels A–C) or 15 seed-folds "
        "(Panel D). Single-label patients on ds004504 use held-out Test NLL rather than "
        "per-subject ECE. All metrics come from public CC0 OpenNeuro recordings.",
        ha="center", va="center", fontsize=7.3, color=OKABE_ITO["muted"], style="italic",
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
    """Create the 1x2 ds003969 ceteris-paribus temporal guard-band and confound figure."""
    rdir = Path(results_dir)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    d39 = _read_json(rdir / "ds003969_benchmark.json")
    n_subj = int(d39["leakage_gap_subject_cluster_ci"]["BandPowerLogReg"]["n_subjects"])
    n_ep = int(d39["qc_summary"]["n_epochs_kept"])
    cp = d39["within_subject_temporal_ceteris_paribus"]
    sep_curve = cp["separate_segment_filter"]["audit"]["guard_band_curve"]
    full_curve = cp["full_recording_filter"]["audit"]["guard_band_curve"]
    n_seeds = len(cp.get("seeds", d39["seeds"]))
    n_kept_recs = int(cp["n_recordings_kept"])
    n_input_recs = int(cp["n_recordings_input"])

    _apply_style()
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.6, 5.1))
    fig.subplots_adjust(left=0.068, right=0.975, top=0.79, bottom=0.19, wspace=0.25)

    # Panel A: Matched-window FIR comparison (0..30 s).
    gb = [float(pt["guard_band"]) for pt in sep_curve]
    sep_m = np.array([float(pt.get("surviving_accuracy_mean", pt["surviving_accuracy"])) * 100.0
                      for pt in sep_curve])
    sep_s = np.array([float(pt.get("surviving_accuracy_std", 0.0)) * 100.0 for pt in sep_curve])
    full_m = np.array([float(pt.get("surviving_accuracy_mean", pt["surviving_accuracy"])) * 100.0
                       for pt in full_curve])
    full_s = np.array([float(pt.get("surviving_accuracy_std", 0.0)) * 100.0 for pt in full_curve])
    n_surv = [int(pt["n_surviving_eval_windows"]) for pt in sep_curve]
    n_pairs = [int(pt["n_violating_pairs"]) for pt in sep_curve]
    bal_acc_pct = (
        float(cp["separate_segment_filter"]["summary"]["balanced_accuracy"]["mean"]) * 100.0
        if cp.get("separate_segment_filter", {}).get("summary", {}).get("balanced_accuracy")
        else float(sep_m.mean())
    )

    ax_l.errorbar(
        gb, sep_m, yerr=sep_s, marker="o", markersize=8.6, linewidth=2.0, capsize=2.8,
        markerfacecolor="none", markeredgewidth=1.7, color=OKABE_ITO["blue"],
        label="Separate-segment FIR (matched windows)", zorder=5,
    )
    ax_l.errorbar(
        gb, full_m, yerr=full_s, marker="s", markersize=5.2, linewidth=1.5, linestyle="--",
        capsize=2.6, color=OKABE_ITO["orange"],
        label="Full-recording FIR (matched windows)", zorder=4,
    )
    ax_l.axhline(50.0, color=OKABE_ITO["muted"], linestyle=":", linewidth=1.1,
                 label="Cross-subject chance (50.0%)", zorder=1)

    # Stagger annotation boxes (0 s below, 10 s above, 30 s below) so none collide.
    ann_specs = [
        (0, "left", 0.4, -5.2, "top"),
        (3, "center", 0.0, 3.6, "bottom"),
        (-1, "right", -0.4, -5.2, "top"),
    ]
    for idx, ha, dx, dy, va in ann_specs:
        anchor_y = max(sep_m[idx] + sep_s[idx], full_m[idx] + full_s[idx]) if dy > 0 else min(
            sep_m[idx] - sep_s[idx], full_m[idx] - full_s[idx]
        )
        ax_l.annotate(
            f"sep {sep_m[idx]:.2f}% · full {full_m[idx]:.2f}%\n"
            f"n={n_surv[idx]:,}, {n_pairs[idx]:,} pairs < Δ",
            xy=(gb[idx], sep_m[idx]),
            xytext=(gb[idx] + dx, anchor_y + dy),
            ha=ha, va=va, fontsize=6.4, color=OKABE_ITO["slate"],
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#CBD5E1", "alpha": 0.94},
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.75},
        )

    ax_l.text(
        0.02, 0.22,
        "1 file per condition per subject:\n"
        f"raw surviving acc ~{float(sep_m.mean()):.1f}% (bal. acc {bal_acc_pct:.2f}%)\n"
        "vs ~50% cross-subject chance",
        transform=ax_l.transAxes, fontsize=6.5, color=OKABE_ITO["muted"],
        va="bottom", ha="left",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#F8FAFC", "ec": "#CBD5E1", "alpha": 0.95},
    )

    ax_l.set_xlabel("Guard band Δ (s)")
    ax_l.set_ylabel("Surviving test window accuracy (%)")
    ax_l.set_xticks(gb)
    ax_l.set_xlim(-1.8, 32.0)
    y_lo = min(46.0, float(min(sep_m.min(), full_m.min())) - 8.0)
    y_hi = max(86.0, float(max((sep_m + sep_s).max(), (full_m + full_s).max())) + 10.5)
    ax_l.set_ylim(y_lo, y_hi)
    ax_l.set_title(
        f"A  Matched-Window FIR Comparison ({n_kept_recs}/{n_input_recs} recordings)",
        loc="left", pad=8, fontsize=9.6, fontweight="bold", color=OKABE_ITO["black"],
    )
    ax_l.legend(loc="lower right", fontsize=6.8, frameon=True)

    # Panel B: Clean cross-subject breakdown with jittered individual subject dots.
    grp = d39["participant_group_breakdown"]
    ord_ctrl = d39["order_effect_control_first_session"]
    cats = [
        (
            f"Experienced\nmeditators (htr)\nN={grp['htr']['n_subjects']}, "
            f"{grp['htr']['n_epochs']:,} ep",
            grp["htr"]["subject_acc_mean"] * 100.0,
            grp["htr"]["subject_acc_std"] * 100.0,
            OKABE_ITO["blue"],
            grp["htr"].get("per_subject_accuracies", {}),
        ),
        (
            f"Controls (ctr)\nN={grp['ctr']['n_subjects']}, {grp['ctr']['n_epochs']:,} ep",
            grp["ctr"]["subject_acc_mean"] * 100.0,
            grp["ctr"]["subject_acc_std"] * 100.0,
            OKABE_ITO["sky_blue"],
            grp["ctr"].get("per_subject_accuracies", {}),
        ),
        (
            f"Started with\nmeditation\nN={ord_ctrl['meditation']['n_subjects']}, "
            f"{ord_ctrl['meditation']['n_epochs']:,} ep",
            ord_ctrl["meditation"]["subject_acc_mean"] * 100.0,
            ord_ctrl["meditation"]["subject_acc_std"] * 100.0,
            OKABE_ITO["bluish_green"],
            ord_ctrl["meditation"].get("per_subject_accuracies", {}),
        ),
        (
            f"Started with\nthinking\nN={ord_ctrl['thinking']['n_subjects']}, "
            f"{ord_ctrl['thinking']['n_epochs']:,} ep",
            ord_ctrl["thinking"]["subject_acc_mean"] * 100.0,
            ord_ctrl["thinking"]["subject_acc_std"] * 100.0,
            OKABE_ITO["orange"],
            ord_ctrl["thinking"].get("per_subject_accuracies", {}),
        ),
    ]

    xr = np.arange(len(cats))
    ax_r.grid(axis="x", visible=False)
    ax_r.grid(axis="y", color=OKABE_ITO["grid"], linewidth=0.7)
    ax_r.axhline(50.0, color=OKABE_ITO["muted"], linestyle="--", linewidth=1.1,
                 label="Chance (50.0%)", zorder=1)
    ax_r.axvline(1.5, color=OKABE_ITO["sep"], linestyle=":", linewidth=1.0, zorder=1)

    rng_jit = np.random.default_rng(42)
    all_pts_y: list[float] = []
    dot_lbl_done = False
    for i, (_, mean_v, std_v, color, subj_map) in enumerate(cats):
        if subj_map:
            pts = np.array([float(v) * 100.0 for _, v in sorted(subj_map.items())], dtype=float)
            all_pts_y.extend(pts.tolist())
            xs = i + rng_jit.uniform(-0.19, 0.19, size=pts.size)
            ax_r.scatter(
                xs, pts, s=26, color=color, alpha=0.45,
                edgecolor=OKABE_ITO["slate"], linewidth=0.55, zorder=2.5,
                label="Individual participants (N=16)" if not dot_lbl_done else None,
            )
            dot_lbl_done = True
        ax_r.errorbar(
            i, mean_v, yerr=std_v, fmt="o", markersize=8.0, color=color,
            markeredgecolor="white", markeredgewidth=1.0,
            ecolor=OKABE_ITO["slate"], elinewidth=1.7, capsize=4.2, zorder=4,
        )
        top_anchor = max(mean_v + std_v, max((float(v) * 100.0 for v in subj_map.values()),
                                              default=mean_v + std_v))
        ax_r.text(
            i, top_anchor + 2.5, f"{mean_v:.1f}%\n±{std_v:.1f}",
            ha="center", va="bottom", fontsize=6.9, fontweight="bold",
            color=OKABE_ITO["black"], bbox=LABEL_BBOX,
        )

    y_r_lo = min(14.0, (min(all_pts_y) - 10.0) if all_pts_y else 15.0)
    y_r_hi = max(92.0, (max(all_pts_y) + 17.0) if all_pts_y else 91.0)
    ax_r.text(0.5, y_r_hi - 5.2, "Experience Group", ha="center", va="bottom",
              fontsize=7.6, fontweight="bold", color=OKABE_ITO["black"])
    ax_r.text(2.5, y_r_hi - 5.2, "First-Session Order", ha="center", va="bottom",
              fontsize=7.6, fontweight="bold", color=OKABE_ITO["black"])

    ax_r.set_xticks(xr)
    ax_r.set_xticklabels([c[0] for c in cats], fontsize=7.2)
    ax_r.set_xlim(-0.55, 3.55)
    ax_r.set_ylim(y_r_lo, y_r_hi)
    ax_r.set_ylabel("Subject-level accuracy (%) — mean ± 1 SD")
    ax_r.set_title(
        "B  Cross-Subject Breakdown (BandPowerLogReg, 5-fold)",
        loc="left", pad=8, fontsize=9.6, fontweight="bold", color=OKABE_ITO["black"],
    )
    ax_r.legend(loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=2 if dot_lbl_done else 1,
                fontsize=6.7, frameon=True)

    prov = d39["eeg_leakguard_provenance"]
    sha_short = (prov.get("git_sha") or "unknown")[:7]
    fig.suptitle(
        f"ds003969 (v1.0.0) — Temporal Guard-Band & Confound Control "
        f"(N={n_subj} subjects, {n_ep:,} epochs)",
        fontsize=11.6, fontweight="bold", y=0.955, color=OKABE_ITO["black"],
    )
    fig.text(
        0.5, 0.892,
        f"Left: mean ± 1 SD across {n_seeds} seeds on identical PTP-matched windows "
        "(60/40 split aligned to 2.0 s step; pairs < Δ = cross-split pairs within guard band).  "
        f"Right: subject mean ± 1 SD (eeg-leakguard v{prov['version']}, {sha_short}).",
        ha="center", va="center", fontsize=7.6, color=OKABE_ITO["slate"],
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
