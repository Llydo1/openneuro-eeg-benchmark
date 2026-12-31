"""Verify eeg-leakguard CLI directly on exported real OpenNeuro epoch metadata CSVs."""

from __future__ import annotations

import csv
import gzip
import json
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from openneuro_eeg_benchmark.eval.runner import _eeg_leakguard_provenance, _write_json


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_cli_csv(
    path: Path,
    rows: list[dict[str, str]],
    splits: np.ndarray,
    *,
    group_by_recording: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        cols = ["split", "subject", "session", "block", "start", "end", "label"]
        if group_by_recording:
            cols.append("group")
        writer.writerow(cols)
        for row, sp in zip(rows, splits, strict=True):
            out = [
                str(sp),
                row["subject"],
                row["session"],
                row["block"],
                row["start"],
                row["end"],
                row["label"],
            ]
            if group_by_recording:
                out.append(f"{row['subject']}|{row['session']}|{row['block']}")
            writer.writerow(out)


def _collect_findings(rep: dict[str, Any]) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for item in rep.get("findings") or []:
        if isinstance(item, dict):
            collected.append(item)
    for mod in ("splits", "overlap", "calibration", "ood"):
        sub = rep.get(mod)
        if isinstance(sub, dict):
            for item in sub.get("findings") or []:
                if isinstance(item, dict):
                    collected.append(item)
    return collected


def _compact_overlap(overlap_obj: Any) -> dict[str, Any] | None:
    if not isinstance(overlap_obj, dict):
        return None
    return {k: v for k, v in overlap_obj.items() if k != "overlap_pairs"}


def _run_cli(args: list[str]) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            ["eeg-leakguard", *args, "--out", str(out_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
            timeout=60,
        )
        rep: dict[str, Any] = {}
        if out_path.is_file() and out_path.stat().st_size > 0:
            rep = json.loads(out_path.read_text(encoding="utf-8"))
        splits_obj = rep.get("splits")
        overlap_obj = _compact_overlap(rep.get("overlap"))
        findings = _collect_findings(rep)
        return {
            "exit_code": int(proc.returncode),
            "status": str(rep.get("status", "error")),
            "details": {
                "splits": (
                    {
                        "status": splits_obj.get("status"),
                        "n_samples": splits_obj.get("n_samples"),
                        "n_folds": splits_obj.get("n_folds"),
                        "min_temporal_gap_observed": splits_obj.get("min_temporal_gap_observed"),
                    }
                    if isinstance(splits_obj, dict)
                    else None
                ),
                "overlap": overlap_obj,
                "n_findings": len(findings),
                "finding_codes": sorted(
                    {str(f.get("code", "")) for f in findings if f.get("code")}
                ),
            },
            "stderr": proc.stderr.strip(),
        }
    finally:
        out_path.unlink(missing_ok=True)


def _fold0_split(labels: np.ndarray, subjects: np.ndarray, *, grouped: bool) -> np.ndarray:
    n = labels.shape[0]
    splits = np.full(n, "train", dtype="<U5")
    if grouped:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        _, te_idx = next(sgkf.split(np.arange(n), labels, subjects))
    else:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        _, te_idx = next(skf.split(np.arange(n), labels))
    splits[te_idx] = "test"
    return splits


def main() -> int:
    results_dir = Path("results")
    ver_proc = subprocess.run(
        ["eeg-leakguard", "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    cli_version = ver_proc.stdout.strip()
    prov = _eeg_leakguard_provenance()

    gz_path = results_dir / "ds004504_epochs_meta.csv.gz"
    raw_45_csv = results_dir / "ds004504_epochs_meta.csv"
    p39_csv = results_dir / "ds003969_epochs_meta.csv"
    p61_csv = results_dir / "ds006110_epochs_meta.csv"

    checks: dict[str, Any] = {}
    compression_info: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp_str:
        tdir = Path(tmp_str)

        # Prefer compressed ds004504 CSV; fall back to plain CSV if present.
        if gz_path.is_file():
            p45_csv = tdir / "ds004504_epochs_meta.csv"
            raw_bytes = gzip.decompress(gz_path.read_bytes())
            p45_csv.write_bytes(raw_bytes)
            compression_info["ds004504_epochs_meta"] = {
                "original_bytes": len(raw_bytes),
                "compressed_path": gz_path.name,
                "compressed_bytes": int(gz_path.stat().st_size),
            }
        elif raw_45_csv.is_file():
            p45_csv = raw_45_csv
            compression_info["ds004504_epochs_meta"] = {
                "original_bytes": int(raw_45_csv.stat().st_size),
                "compressed_path": None,
                "compressed_bytes": None,
            }
        else:
            raise FileNotFoundError(f"Neither {gz_path} nor {raw_45_csv} exists.")

        for ds_name, csv_path in (
            ("ds004504", p45_csv),
            ("ds003969", p39_csv),
            ("ds006110", p61_csv),
        ):
            rows = _read_rows(csv_path)
            labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
            subjects = np.array([r["subject"] for r in rows], dtype=str)

            sp_clean = _fold0_split(labels, subjects, grouped=True)
            sp_leaky = _fold0_split(labels, subjects, grouped=False)

            clean_csv = tdir / f"{ds_name}_clean.csv"
            leaky_csv = tdir / f"{ds_name}_leaky.csv"
            _write_cli_csv(clean_csv, rows, sp_clean, group_by_recording=True)
            _write_cli_csv(leaky_csv, rows, sp_leaky, group_by_recording=True)

            if ds_name == "ds003969":
                temp_splits = np.array([r["split"] for r in rows], dtype=str)
                temp_csv = tdir / "ds003969_temporal.csv"
                _write_cli_csv(temp_csv, rows, temp_splits, group_by_recording=True)
                checks["ds003969_temporal_as_cross_subject_audit_splits"] = _run_cli(
                    ["audit-splits", "--input", str(temp_csv)]
                )
                checks["ds003969_temporal_within_subject_audit_splits"] = _run_cli(
                    [
                        "audit-splits",
                        "--input",
                        str(temp_csv),
                        "--allow-subject-overlap",
                        "--allow-session-overlap",
                        "--allow-block-overlap",
                    ]
                )
                checks["ds003969_temporal_audit_overlap"] = _run_cli(
                    ["audit-overlap", "--metadata", str(temp_csv), "--group-col", "group"]
                )

            prefix_clean = (
                "ds004504_clean" if ds_name == "ds004504" else f"{ds_name}_subject_grouped_clean"
            )
            checks[f"{prefix_clean}_audit_splits"] = _run_cli(
                ["audit-splits", "--input", str(clean_csv)]
            )
            checks[f"{prefix_clean}_audit_overlap"] = _run_cli(
                ["audit-overlap", "--metadata", str(clean_csv), "--group-col", "group"]
            )
            checks[f"{ds_name}_leaked_random_epoch_audit_splits"] = _run_cli(
                ["audit-splits", "--input", str(leaky_csv)]
            )
            checks[f"{ds_name}_leaked_random_epoch_audit_overlap"] = _run_cli(
                ["audit-overlap", "--metadata", str(leaky_csv), "--group-col", "group"]
            )

    expected_exit_codes = {
        "ds004504_clean_audit_splits": 0,
        "ds004504_clean_audit_overlap": 0,
        "ds004504_leaked_random_epoch_audit_splits": 2,
        "ds004504_leaked_random_epoch_audit_overlap": 2,
        "ds003969_subject_grouped_clean_audit_splits": 0,
        "ds003969_subject_grouped_clean_audit_overlap": 0,
        "ds003969_leaked_random_epoch_audit_splits": 2,
        "ds003969_leaked_random_epoch_audit_overlap": 2,
        "ds003969_temporal_as_cross_subject_audit_splits": 2,
        "ds003969_temporal_within_subject_audit_splits": 0,
        "ds003969_temporal_audit_overlap": 2,
        "ds006110_subject_grouped_clean_audit_splits": 0,
        "ds006110_subject_grouped_clean_audit_overlap": 0,
        "ds006110_leaked_random_epoch_audit_splits": 2,
        "ds006110_leaked_random_epoch_audit_overlap": 2,
    }
    for key, exp_code in expected_exit_codes.items():
        got = checks[key]["exit_code"]
        assert got == exp_code, f"{key}: expected exit_code={exp_code}, got {got}"

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "eeg_leakguard_cli_version": cli_version,
        "eeg_leakguard_provenance": prov,
        "expected_contract": {
            "clean_subject_grouped_exit_code": 0,
            "leaked_random_epoch_exit_code": 2,
            "temporal_within_subject_allowed_exit_code": 0,
            "temporal_overlap_exit_code": 2,
        },
        "compression": compression_info,
        "note": (
            "Clean and leaked fold-0 splits are built with StratifiedGroupKFold and "
            "StratifiedKFold (n_splits=5, shuffle=True, random_state=42) matching the benchmark "
            "JSON audits. audit-overlap uses a per-recording group key (subject|session|block). "
            "Raw overlap_pairs arrays are omitted from the saved summary to keep the artifact "
            "compact. ds003969_epochs_meta.csv stores the window-before-split 60/40 temporal "
            "split (31 boundary-crossing overlaps, matching window_before_split_overlap_check)."
        ),
        "checks": checks,
    }
    _write_json(results_dir / "cli_audit_verification.json", payload)
    print(f"Wrote results/cli_audit_verification.json ({cli_version})")
    for k, v in checks.items():
        ov = (v["details"]["overlap"] or {}).get("cross_split_interval_overlaps")
        ov_str = f" overlaps={ov}" if ov is not None else ""
        print(f"  {k}: exit={v['exit_code']} status={v['status']}{ov_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
