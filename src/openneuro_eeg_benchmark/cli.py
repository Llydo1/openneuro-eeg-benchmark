"""Command-line interface for openneuro-eeg-benchmark."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from openneuro_eeg_benchmark.data.downloader import OPENNEURO_DATASETS, download_openneuro_dataset
from openneuro_eeg_benchmark.eval.plots import generate_all_figures
from openneuro_eeg_benchmark.eval.runner import (
    DEFAULT_SEEDS,
    run_all_benchmarks,
    run_ds003969_benchmark,
    run_ds004504_benchmark,
    run_ds006110_ood_benchmark,
)


def _add_common_bench_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", default="data", help="Root directory containing datasets.")
    parser.add_argument("--results-dir", default="results", help="Output directory for JSON/CSV.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds (default: 42 123 2026).",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Optional cap on subjects per dataset for smoke runs.",
    )
    parser.add_argument(
        "--fold-workers",
        type=int,
        default=None,
        help="Parallel workers for PyTorch CV folds (env: OPENNEURO_FOLD_WORKERS, default: 1).",
    )


def _print_summary(title: str, payload: dict) -> None:
    print(f"=== {title} ===")
    print(json.dumps(payload, indent=2)[:2000])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openneuro-eeg-benchmark",
        description="Cross-dataset real OpenNeuro EEG leakage, calibration, and OOD benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download an OpenNeuro CC0 dataset (EEG-only default).")
    p_dl.add_argument("--dataset-id", required=True, choices=sorted(OPENNEURO_DATASETS))
    p_dl.add_argument("--output-root", default="data")
    p_dl.add_argument("--max-subjects", type=int, default=None)
    p_dl.add_argument("--max-total-mb", type=float, default=None)
    p_dl.add_argument("--task-filter", nargs="*", default=None)
    p_dl.add_argument("--dry-run", action="store_true")
    p_dl.add_argument("--manifest-path", default=None)

    p_4504 = sub.add_parser("benchmark-ds004504", help="Run ds004504 AD/FTD/CN benchmark.")
    _add_common_bench_args(p_4504)
    p_4504.add_argument(
        "--task-modes",
        nargs="+",
        choices=("3class", "ad_vs_cn"),
        default=["3class", "ad_vs_cn"],
        help="Task modes to evaluate (default: 3class ad_vs_cn).",
    )
    p_4504.add_argument("--no-ablation", action="store_true")
    p_4504.add_argument("--no-dl", action="store_true")
    p_4504.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Checkpoint directory for resumable ds004504 runs (default: <results>/.bench_cache).",
    )
    p_4504.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable loading/saving ds004504 checkpoints.",
    )

    p_3969 = sub.add_parser("benchmark-ds003969", help="Run ds003969 Meditation vs Thinking.")
    _add_common_bench_args(p_3969)
    p_3969.add_argument("--no-ablation", action="store_true")
    p_3969.add_argument("--no-dl", action="store_true")

    p_6110 = sub.add_parser(
        "benchmark-ds006110-ood",
        help="Run ds006110 session shift and cross-dataset OOD audit.",
    )
    _add_common_bench_args(p_6110)

    p_all = sub.add_parser("run-all", help="Run all three real OpenNeuro benchmarks.")
    _add_common_bench_args(p_all)
    p_all.add_argument("--no-ablation", action="store_true")
    p_all.add_argument("--no-dl", action="store_true")

    p_plot = sub.add_parser(
        "plot-results",
        help="Generate publication figures from saved benchmark JSON files.",
    )
    p_plot.add_argument("--results-dir", default="results", help="Directory with benchmark JSONs.")
    p_plot.add_argument("--output-dir", default="docs/assets", help="Output directory for PNGs.")
    p_plot.add_argument("--dpi", type=int, default=300, help="Output DPI (default: 300).")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "download":
        manifest = download_openneuro_dataset(
            args.dataset_id,
            args.output_root,
            eeg_only=True,
            dry_run=bool(args.dry_run),
            max_subjects=args.max_subjects,
            max_total_mb=args.max_total_mb,
            task_filter=args.task_filter,
            manifest_path=args.manifest_path,
        )
        _print_summary(
            f"download:{args.dataset_id}",
            {
                "n_files": manifest["n_files"],
                "total_bytes": manifest["total_bytes"],
                "selected_subjects": manifest["selected_subjects"],
                "dry_run": manifest["dry_run"],
            },
        )
        return 0

    if args.command == "benchmark-ds004504":
        res = run_ds004504_benchmark(
            args.data_root,
            args.results_dir,
            seeds=args.seeds,
            max_subjects=args.max_subjects,
            include_ablation=not args.no_ablation,
            include_dl=not args.no_dl,
            task_modes=args.task_modes,
            fold_workers=args.fold_workers,
            resume=not args.no_resume,
            checkpoint_dir=args.checkpoint_dir,
        )
        summary_task = "3class" if "3class" in res["tasks"] else next(iter(res["tasks"]))
        _print_summary("ds004504", res["tasks"][summary_task]["leakage_gap_subject_cluster_ci"])
        return 0

    if args.command == "benchmark-ds003969":
        res = run_ds003969_benchmark(
            args.data_root,
            args.results_dir,
            seeds=args.seeds,
            max_subjects=args.max_subjects,
            include_ablation=not args.no_ablation,
            include_dl=not args.no_dl,
            fold_workers=args.fold_workers,
        )
        _print_summary("ds003969", res["within_subject_temporal"]["metrics"])
        return 0

    if args.command == "benchmark-ds006110-ood":
        res = run_ds006110_ood_benchmark(
            args.data_root,
            args.results_dir,
            seeds=args.seeds,
            max_subjects=args.max_subjects,
        )
        _print_summary("ds006110-ood", res["session_shift_results"])
        return 0

    if args.command == "run-all":
        res = run_all_benchmarks(
            args.data_root,
            args.results_dir,
            seeds=args.seeds,
            max_subjects=args.max_subjects,
            include_ablation=not args.no_ablation,
            include_dl=not args.no_dl,
            fold_workers=args.fold_workers,
        )
        _print_summary("run-all", {"completed_datasets": ["ds004504", "ds003969", "ds006110"]})
        return 0

    if args.command == "plot-results":
        paths = generate_all_figures(args.results_dir, args.output_dir, dpi=args.dpi)
        _print_summary("plot-results", {k: str(v) for k, v in paths.items()})
        return 0

    parser.error(f"Unhandled command: {args.command}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
