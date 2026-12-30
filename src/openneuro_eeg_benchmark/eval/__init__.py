"""Evaluation metrics, calibration/OOD auditing wrappers, and benchmark runners."""

from .metrics import (
    compute_classification_metrics,
    paired_bootstrap_ci,
    run_calibration_audit,
    run_ood_audit_suite,
    summarize_across_seeds,
)
from .plots import (
    generate_all_figures,
    plot_benchmark_overview,
    plot_ds003969_temporal_guard_band,
)
from .runner import (
    run_all_benchmarks,
    run_ds003969_benchmark,
    run_ds004504_benchmark,
    run_ds006110_ood_benchmark,
)

__all__ = [
    "compute_classification_metrics",
    "generate_all_figures",
    "paired_bootstrap_ci",
    "plot_benchmark_overview",
    "plot_ds003969_temporal_guard_band",
    "run_all_benchmarks",
    "run_calibration_audit",
    "run_ds003969_benchmark",
    "run_ds004504_benchmark",
    "run_ds006110_ood_benchmark",
    "run_ood_audit_suite",
    "summarize_across_seeds",
]
