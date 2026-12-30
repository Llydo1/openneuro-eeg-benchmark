"""Harmonized BIDS EEG loader for ds004504, ds003969, ds006110, and ds001787."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mne

CANONICAL_19_CHANNELS: tuple[str, ...] = (
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T7",
    "T8",
    "P7",
    "P8",
    "Fz",
    "Cz",
    "Pz",
)

LEGACY_CHANNEL_ALIASES: dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

_CANONICAL_LOWER_MAP: dict[str, str] = {ch.lower(): ch for ch in CANONICAL_19_CHANNELS}
_SUB_RE = re.compile(r"sub-([A-Za-z0-9]+)")
_SES_RE = re.compile(r"ses-([A-Za-z0-9]+)")
_TASK_RE = re.compile(r"task-([A-Za-z0-9]+)")
_RUN_RE = re.compile(r"run-([A-Za-z0-9]+)")

_SUPPORTED_EEG_SUFFIXES: tuple[str, ...] = (".set", ".bdf", ".vhdr")


@dataclass
class LoadedRecording:
    """Single loaded and channel-harmonized EEG recording."""

    dataset_id: str
    subject: str
    session: str
    task: str
    block: str
    label: int
    label_name: str
    raw: mne.io.BaseRaw
    sfreq: float
    line_freq: float | None
    source_path: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedCohort:
    """Collection of loaded recordings plus explicit QC skip/error records."""

    dataset_id: str
    task_mode: str
    recordings: list[LoadedRecording]
    qc_records: list[dict[str, Any]]
    channel_names: tuple[str, ...] = CANONICAL_19_CHANNELS
    class_names: dict[int, str] = field(default_factory=dict)


def normalize_channel_name(name: str) -> str:
    """Normalize EEG channel labels to canonical 10-20 casing and modern T7/T8/P7/P8 names."""
    cleaned = name.strip()
    upper = cleaned.upper()
    if upper.startswith("EEG ") or upper.startswith("EEG-"):
        cleaned = cleaned[4:].strip()
        upper = cleaned.upper()

    # Map legacy 10-20 names (case-insensitive) to modern equivalents.
    if upper in LEGACY_CHANNEL_ALIASES:
        return LEGACY_CHANNEL_ALIASES[upper]

    # Map canonical 10-20 names case-insensitively (e.g. FP1 -> Fp1, fz -> Fz).
    canonical = _CANONICAL_LOWER_MAP.get(cleaned.lower())
    if canonical is not None:
        return canonical

    return cleaned


def read_tsv_records(path: Path) -> list[dict[str, str]]:
    """Read a BIDS TSV file with UTF-8 BOM support (``utf-8-sig``)."""
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        records: list[dict[str, str]] = []
        for row in reader:
            cleaned = {
                str(k).strip(): (str(v).strip() if v is not None else "")
                for k, v in row.items()
                if k is not None
            }
            records.append(cleaned)
        return records


def read_eeg_json_metadata(eeg_path: Path, dataset_dir: Path) -> dict[str, Any]:
    """Read the closest matching BIDS ``*_eeg.json`` sidecar for a recording."""
    candidates: list[Path] = [eeg_path.with_suffix(".json")]
    task_match = _TASK_RE.search(eeg_path.name)
    if task_match:
        task_name = task_match.group(1)
        candidates.append(dataset_dir / f"task-{task_name}_eeg.json")
    candidates.extend(sorted(dataset_dir.glob("*_eeg.json")))

    for cand in candidates:
        if cand.exists():
            try:
                return json.loads(cand.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError):
                continue
    return {}


def _extract_entities(path: Path) -> tuple[str, str, str, str]:
    name = path.name
    full = path.as_posix()
    sub_m = _SUB_RE.search(full)
    ses_m = _SES_RE.search(full)
    task_m = _TASK_RE.search(name)
    run_m = _RUN_RE.search(name)
    subject = f"sub-{sub_m.group(1)}" if sub_m else path.stem
    session = f"ses-{ses_m.group(1)}" if ses_m else "ses-01"
    task = task_m.group(1) if task_m else "unknown"
    run = f"run-{run_m.group(1)}" if run_m else "run-01"
    block = f"{session}_{task}_{run}"
    return subject, session, task, block


def _read_raw_eeg(path: Path) -> mne.io.BaseRaw:
    suffix = path.suffix.lower()
    if suffix == ".set":
        return mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    if suffix == ".bdf":
        return mne.io.read_raw_bdf(str(path), preload=True, verbose="ERROR")
    if suffix == ".vhdr":
        return mne.io.read_raw_brainvision(str(path), preload=True, verbose="ERROR")
    raise ValueError(f"Unsupported EEG format: {path.suffix!r}")


def harmonize_raw_channels(
    raw: mne.io.BaseRaw,
    canonical_channels: Sequence[str] = CANONICAL_19_CHANNELS,
) -> mne.io.BaseRaw:
    """Rename legacy/uppercase 10-20 channels and pick canonical order strictly."""
    rename_map: dict[str, str] = {}
    used_targets: set[str] = set()
    existing_exact = set(raw.ch_names)

    for ch in raw.ch_names:
        norm = normalize_channel_name(ch)
        if norm == ch:
            used_targets.add(ch)
            continue
        if norm in used_targets or (norm in existing_exact and norm != ch):
            continue
        rename_map[ch] = norm
        used_targets.add(norm)

    if rename_map:
        raw.rename_channels(rename_map)

    missing = [ch for ch in canonical_channels if ch not in raw.ch_names]
    if missing:
        raise ValueError(
            f"Missing canonical channels after harmonization: {missing}. "
            f"Available sample: {raw.ch_names[:12]}"
        )

    raw.pick(list(canonical_channels))
    # Guarantee exact canonical channel order.
    if raw.ch_names != list(canonical_channels):
        raw.reorder_channels(list(canonical_channels))
    return raw


def _resolve_dataset_dir(dataset_id: str, data_root: str | Path) -> Path:
    root = Path(data_root)
    candidate = root / dataset_id
    if candidate.is_dir():
        return candidate
    if root.name == dataset_id and root.is_dir():
        return root
    return candidate


def _load_participants_map(dataset_dir: Path) -> dict[str, dict[str, str]]:
    part_path = dataset_dir / "participants.tsv"
    if not part_path.exists():
        return {}
    rows = read_tsv_records(part_path)
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        pid = row.get("participant_id", "").strip()
        if pid:
            out[pid] = row
    return out


def _read_events_markers(eeg_path: Path) -> list[str]:
    stem = eeg_path.stem
    events_name = stem[:-4] + "_events.tsv" if stem.endswith("_eeg") else f"{stem}_events.tsv"
    events_path = eeg_path.with_name(events_name)
    if not events_path.exists():
        return []
    try:
        rows = read_tsv_records(events_path)
    except OSError:
        return []
    markers: list[str] = []
    for row in rows:
        val = row.get("trial_type") or row.get("value") or ""
        if val and val not in markers:
            markers.append(val)
    return markers


def _resolve_label(
    dataset_id: str,
    task_mode: str,
    *,
    subject: str,
    session: str,
    task: str,
    participant_row: dict[str, str],
) -> tuple[int, str] | tuple[None, str]:
    if dataset_id == "ds004504":
        group = participant_row.get("Group", "").strip().upper()
        if task_mode == "ad_vs_cn":
            if group == "A":
                return 1, "AD"
            if group == "C":
                return 0, "CN"
            return None, f"excluded_group:{group or 'missing'}"
        # Default 3-class: A=AD (0), F=FTD (1), C=CN (2).
        mapping = {"A": (0, "AD"), "F": (1, "FTD"), "C": (2, "CN")}
        if group in mapping:
            return mapping[group]
        return None, f"invalid_group:{group or 'missing'}"

    if dataset_id == "ds003969":
        task_lower = task.lower()
        if task_lower == "med1breath":
            return 0, "meditation"
        if task_lower == "think1":
            return 1, "thinking"
        return None, f"excluded_task:{task}"

    if dataset_id == "ds006110":
        ses_lower = session.lower()
        if ses_lower == "ses-01":
            return 0, "ses-01"
        if ses_lower == "ses-02":
            return 1, "ses-02"
        return None, f"excluded_session:{session}"

    if dataset_id == "ds001787":
        return 0, task or "eeg"

    return None, f"unsupported_dataset:{dataset_id}"


def _class_names_for(dataset_id: str, task_mode: str) -> dict[int, str]:
    if dataset_id == "ds004504":
        if task_mode == "ad_vs_cn":
            return {0: "CN", 1: "AD"}
        return {0: "AD", 1: "FTD", 2: "CN"}
    if dataset_id == "ds003969":
        return {0: "meditation", 1: "thinking"}
    if dataset_id == "ds006110":
        return {0: "ses-01", 1: "ses-02"}
    return {0: "eeg"}


def load_bids_dataset(
    dataset_id: str,
    data_root: str | Path,
    *,
    task_mode: str | None = None,
    max_subjects: int | None = None,
    task_filter: Sequence[str] | None = None,
    default_line_freq: float = 50.0,
) -> LoadedCohort:
    """Load and harmonize a BIDS EEG dataset into canonical 19-channel MNE Raw objects."""
    dataset_dir = _resolve_dataset_dir(dataset_id, data_root)
    if task_mode is None:
        if dataset_id == "ds004504":
            task_mode = "3class"
        elif dataset_id == "ds003969":
            task_mode = "med_vs_think"
        elif dataset_id == "ds006110":
            task_mode = "ses01_vs_ses02"
        else:
            task_mode = "default"

    qc_records: list[dict[str, Any]] = []
    recordings: list[LoadedRecording] = []
    class_names = _class_names_for(dataset_id, task_mode)

    if not dataset_dir.is_dir():
        qc_records.append(
            {
                "dataset_id": dataset_id,
                "path": str(dataset_dir),
                "status": "error",
                "reason": "dataset_dir_not_found",
            }
        )
        return LoadedCohort(
            dataset_id=dataset_id,
            task_mode=task_mode,
            recordings=recordings,
            qc_records=qc_records,
            class_names=class_names,
        )

    participants = _load_participants_map(dataset_dir)
    allowed_tasks = {t.strip().lower() for t in task_filter} if task_filter else None

    eeg_files = sorted(
        p
        for p in dataset_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in _SUPPORTED_EEG_SUFFIXES
        and "/derivatives/" not in p.as_posix().lower()
    )

    if max_subjects is not None:
        subjects_seen = sorted({_extract_entities(p)[0] for p in eeg_files})
        allowed_subjects = set(subjects_seen[:max_subjects])
    else:
        allowed_subjects = None

    for eeg_path in eeg_files:
        subject, session, task, block = _extract_entities(eeg_path)
        if allowed_subjects is not None and subject not in allowed_subjects:
            continue
        if allowed_tasks is not None and task.lower() not in allowed_tasks:
            qc_records.append(
                {
                    "dataset_id": dataset_id,
                    "subject": subject,
                    "path": eeg_path.name,
                    "status": "skipped",
                    "reason": f"task_filtered:{task}",
                }
            )
            continue

        part_row = participants.get(subject, {})
        label, label_name = _resolve_label(
            dataset_id,
            task_mode,
            subject=subject,
            session=session,
            task=task,
            participant_row=part_row,
        )
        if label is None:
            qc_records.append(
                {
                    "dataset_id": dataset_id,
                    "subject": subject,
                    "session": session,
                    "task": task,
                    "path": eeg_path.name,
                    "status": "skipped",
                    "reason": label_name,
                }
            )
            continue

        try:
            raw = _read_raw_eeg(eeg_path)
            raw = harmonize_raw_channels(raw, CANONICAL_19_CHANNELS)
        except Exception as exc:
            qc_records.append(
                {
                    "dataset_id": dataset_id,
                    "subject": subject,
                    "session": session,
                    "task": task,
                    "path": eeg_path.name,
                    "status": "error",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        sidecar = read_eeg_json_metadata(eeg_path, dataset_dir)
        line_freq_raw = sidecar.get("PowerLineFrequency", raw.info.get("line_freq"))
        try:
            line_freq = float(line_freq_raw) if line_freq_raw not in (None, "", "n/a") else None
        except (TypeError, ValueError):
            line_freq = None
        if line_freq is None:
            line_freq = default_line_freq

        sfreq = float(raw.info["sfreq"])
        meta: dict[str, Any] = {
            "group": part_row.get("Group", ""),
            "age": part_row.get("Age", ""),
            "gender": part_row.get("Gender", ""),
            "mmse": part_row.get("MMSE", ""),
            "sidecar_sfreq": sidecar.get("SamplingFrequency"),
            "sidecar_power_line_freq": sidecar.get("PowerLineFrequency"),
        }
        if dataset_id == "ds006110":
            meta["event_markers"] = _read_events_markers(eeg_path)

        recordings.append(
            LoadedRecording(
                dataset_id=dataset_id,
                subject=subject,
                session=session,
                task=task,
                block=block,
                label=int(label),
                label_name=label_name,
                raw=raw,
                sfreq=sfreq,
                line_freq=line_freq,
                source_path=str(eeg_path.relative_to(dataset_dir)).replace("\\", "/"),
                metadata=meta,
            )
        )
        qc_records.append(
            {
                "dataset_id": dataset_id,
                "subject": subject,
                "session": session,
                "task": task,
                "path": eeg_path.name,
                "status": "loaded",
                "reason": "ok",
                "sfreq": sfreq,
                "line_freq": line_freq,
                "duration_sec": float(raw.n_times / sfreq) if sfreq > 0 else 0.0,
                "n_channels": len(raw.ch_names),
            }
        )

    return LoadedCohort(
        dataset_id=dataset_id,
        task_mode=task_mode,
        recordings=recordings,
        qc_records=qc_records,
        channel_names=CANONICAL_19_CHANNELS,
        class_names=class_names,
    )
