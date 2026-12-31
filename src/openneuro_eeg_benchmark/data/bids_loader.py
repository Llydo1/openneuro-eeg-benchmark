"""Harmonized BIDS EEG loader for ds004504, ds003969, and ds006110."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import mne
import numpy as np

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

DS006110_TASK_PREFIXES: tuple[tuple[str, str, int], ...] = (
    ("resting_state/", "resting_state", 0),
    ("guided_meditation/", "guided_meditation", 1),
    ("first_music/", "first_music", 2),
    ("video/", "video", 3),
)

DS006110_TASK_CLASS_NAMES: dict[int, str] = {
    0: "resting_state",
    1: "guided_meditation",
    2: "first_music",
    3: "video",
}

_CANONICAL_LOWER_MAP: dict[str, str] = {ch.lower(): ch for ch in CANONICAL_19_CHANNELS}
_SUB_RE = re.compile(r"sub-([A-Za-z0-9]+)")
_SES_RE = re.compile(r"ses-([A-Za-z0-9]+)")
_TASK_RE = re.compile(r"task-([A-Za-z0-9]+)")
_RUN_RE = re.compile(r"run-([A-Za-z0-9]+)")

_SUPPORTED_EEG_SUFFIXES: tuple[str, ...] = (".set", ".bdf", ".vhdr")


@dataclass
class LoadedRecording:
    """Single loaded and channel-harmonized EEG recording (or sliced task interval)."""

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
    dataset_doi: str = ""
    how_to_acknowledge: str = ""
    dataset_description: dict[str, Any] = field(default_factory=dict)


def normalize_channel_name(name: str) -> str:
    """Normalize EEG channel labels to canonical 10-20 casing and modern T7/T8/P7/P8 names."""
    cleaned = name.strip()
    upper = cleaned.upper()
    if upper.startswith(("EEG ", "EEG-")):
        cleaned = cleaned[4:].strip()
        upper = cleaned.upper()

    if upper in LEGACY_CHANNEL_ALIASES:
        return LEGACY_CHANNEL_ALIASES[upper]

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


def read_dataset_description(dataset_dir: Path) -> dict[str, Any]:
    """Read ``dataset_description.json`` dynamically (never hardcode stale DOIs)."""
    desc_path = dataset_dir / "dataset_description.json"
    if not desc_path.exists():
        return {}
    try:
        data = json.loads(desc_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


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


def _sibling_sidecar_path(eeg_path: Path, suffix: str) -> Path:
    stem = eeg_path.stem
    name = f"{stem[:-4]}_{suffix}" if stem.endswith("_eeg") else f"{stem}_{suffix}"
    return eeg_path.with_name(name)


def _read_bad_canonical_channels(
    eeg_path: Path,
    canonical_channels: Sequence[str] = CANONICAL_19_CHANNELS,
) -> list[str]:
    """Return canonical channels marked ``status == 'bad'`` in ``*_channels.tsv``."""
    ch_path = _sibling_sidecar_path(eeg_path, "channels.tsv")
    if not ch_path.exists():
        return []
    try:
        rows = read_tsv_records(ch_path)
    except OSError:
        return []
    canonical_set = set(canonical_channels)
    bad: list[str] = []
    for row in rows:
        status = row.get("status", "").strip().lower()
        if status == "bad":
            norm = normalize_channel_name(row.get("name", ""))
            if norm in canonical_set and norm not in bad:
                bad.append(norm)
    return bad


def _detect_flat_channels(raw: mne.io.BaseRaw, eps_v: float = 1e-12) -> list[str]:
    """Detect canonical channels that are flat / all-zero in raw Volt data."""
    data = raw.get_data()
    flat: list[str] = []
    for idx, ch_name in enumerate(raw.ch_names):
        if float(np.ptp(data[idx])) <= eps_v:
            flat.append(ch_name)
    return flat


def _read_events_rows(eeg_path: Path) -> list[dict[str, str]]:
    events_path = _sibling_sidecar_path(eeg_path, "events.tsv")
    if not events_path.exists():
        return []
    try:
        return read_tsv_records(events_path)
    except OSError:
        return []


def _match_ds006110_task(trial_type: str) -> tuple[str, int] | None:
    lower = trial_type.strip().lower()
    for prefix, task_name, task_id in DS006110_TASK_PREFIXES:
        if lower.startswith(prefix) or lower == task_name:
            return task_name, task_id
    return None


def _is_ds006110_interruption(trial_type: str) -> str | None:
    lower = trial_type.strip().lower()
    if "controlbox is not connected via usb" in lower:
        return "usb_disconnect"
    if lower.startswith("new segment/") or lower == "new segment":
        return "new_segment"
    return None


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if b > a)
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _subtract_intervals(
    start: float,
    end: float,
    exclusions: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    segments = [(float(start), float(end))]
    for ex_s, ex_e in _merge_intervals(exclusions):
        next_segs: list[tuple[float, float]] = []
        for s, e in segments:
            if ex_e <= s or ex_s >= e:
                next_segs.append((s, e))
                continue
            if ex_s > s:
                next_segs.append((s, ex_s))
            if ex_e < e:
                next_segs.append((ex_e, e))
        segments = next_segs
        if not segments:
            break
    return segments


def _has_interruption_in(t_lo: float, t_hi: float, intr_onsets: Sequence[float]) -> bool:
    return any(t_lo < onset < t_hi for onset in intr_onsets)


def parse_ds006110_task_intervals(
    rows: Sequence[dict[str, str]],
    *,
    recording_duration_sec: float | None = None,
    interruption_margin_sec: float = 5.0,
    min_task_sec: float = 20.0,
    max_task_sec: float = 600.0,
    min_segment_sec: float = 8.0,
    interleaved_transition_sec: float = 15.0,
    min_interleaved_task_sec: float = 180.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Slice ``ds006110`` ``events.tsv`` into clean, non-overlapping task intervals.

    Pairs chronological start/end markers with the same task prefix within
    ``[min_task_sec, max_task_sec]`` while skipping stray intervening markers,
    aborted restart lead-ins (when the candidate end marker itself opens a
    clean, uninterrupted adjacent block of the same task), and interleaved
    aborted transitions (when another task fires within
    ``interleaved_transition_sec`` of ``onset_a`` or the interleaved span is
    shorter than ``min_interleaved_task_sec``). Strips pre-task lead-in and
    excludes ``±interruption_margin_sec`` around
    ``ControlBox is not connected via USB`` and ``New Segment/`` interruptions.
    """
    task_markers: list[tuple[float, str, int]] = []
    interruptions: list[tuple[float, float, str]] = []
    intr_onsets: list[float] = []
    unique_markers: list[str] = []

    for row in rows:
        trial_type = (row.get("trial_type") or row.get("value") or "").strip()
        if trial_type and trial_type not in unique_markers:
            unique_markers.append(trial_type)
        try:
            onset = float(row.get("onset", ""))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(onset):
            continue

        intr_kind = _is_ds006110_interruption(trial_type)
        if intr_kind is not None:
            interruptions.append(
                (onset - interruption_margin_sec, onset + interruption_margin_sec, intr_kind)
            )
            intr_onsets.append(onset)
            continue

        task_match = _match_ds006110_task(trial_type)
        if task_match is not None:
            task_name, task_id = task_match
            task_markers.append((onset, task_name, task_id))

    task_markers.sort(key=lambda item: item[0])
    exclusions = [(s, e) for s, e, _ in interruptions]

    clean_intervals: list[dict[str, Any]] = []
    rejected_markers: list[dict[str, Any]] = []
    lead_in_sec = float(task_markers[0][0]) if task_markers else 0.0
    used: set[int] = set()

    def _find_next_match(start_idx: int, task_name: str, ref_onset: float) -> int | None:
        for idx in range(start_idx + 1, len(task_markers)):
            if idx in used:
                continue
            cand_onset, cand_task, _ = task_markers[idx]
            dt = cand_onset - ref_onset
            if dt > max_task_sec:
                break
            if cand_task == task_name and dt >= min_task_sec:
                return idx
        return None

    for i, (onset_a, task_a, id_a) in enumerate(task_markers):
        if i in used:
            continue
        j = _find_next_match(i, task_a, onset_a)
        if j is None:
            rejected_markers.append(
                {
                    "onset_sec": float(onset_a),
                    "task": task_a,
                    "reason": "unpaired_or_aborted_marker",
                }
            )
            continue

        onset_b = task_markers[j][0]
        k = _find_next_match(j, task_a, onset_b)
        pair_ij_dirty = _has_interruption_in(onset_a, onset_b, intr_onsets) or (j > i + 1)
        pair_jk_clean = (
            k is not None
            and k == j + 1
            and not _has_interruption_in(onset_b, task_markers[k][0], intr_onsets)
        )
        if pair_ij_dirty and pair_jk_clean:
            rejected_markers.append(
                {
                    "onset_sec": float(onset_a),
                    "task": task_a,
                    "reason": "aborted_restart_lead_in",
                }
            )
            continue

        if j > i + 1:
            span_sec = onset_b - onset_a
            early_other_marker = any(
                task_markers[m][1] != task_a
                and 0.0 < (task_markers[m][0] - onset_a) < interleaved_transition_sec
                for m in range(i + 1, j)
            )
            if early_other_marker or span_sec < min_interleaved_task_sec:
                rejected_markers.append(
                    {
                        "onset_sec": float(onset_a),
                        "task": task_a,
                        "reason": "interleaved_aborted_transition",
                    }
                )
                continue

        used.add(i)
        used.add(j)
        t_lo = max(0.0, onset_a)
        t_hi = (
            min(onset_b, float(recording_duration_sec))
            if recording_duration_sec is not None
            else onset_b
        )
        if t_hi > t_lo:
            sub_segs = _subtract_intervals(t_lo, t_hi, exclusions)
            kept_any = False
            for seg_idx, (s_lo, s_hi) in enumerate(sub_segs):
                if (s_hi - s_lo) >= min_segment_sec:
                    clean_intervals.append(
                        {
                            "task": task_a,
                            "task_id": int(id_a),
                            "start_sec": float(s_lo),
                            "end_sec": float(s_hi),
                            "duration_sec": float(s_hi - s_lo),
                            "segment_index": int(seg_idx),
                            "raw_pair_start_sec": float(onset_a),
                            "raw_pair_end_sec": float(onset_b),
                        }
                    )
                    kept_any = True
            if not kept_any:
                rejected_markers.append(
                    {
                        "onset_sec": float(onset_a),
                        "task": task_a,
                        "reason": "excluded_by_interruption_margin",
                    }
                )

    # Guarantee strictly non-overlapping chronological clean_intervals.
    clean_intervals.sort(key=lambda iv: (float(iv["start_sec"]), float(iv["end_sec"])))
    non_overlapping: list[dict[str, Any]] = []
    last_end_sec = 0.0
    for iv in clean_intervals:
        s_lo = max(float(iv["start_sec"]), last_end_sec)
        s_hi = float(iv["end_sec"])
        if (s_hi - s_lo) < min_segment_sec:
            continue
        if s_lo != float(iv["start_sec"]):
            iv = {**iv, "start_sec": s_lo, "duration_sec": float(s_hi - s_lo)}
        non_overlapping.append(iv)
        last_end_sec = s_hi
    clean_intervals = non_overlapping

    qc_info: dict[str, Any] = {
        "event_markers": unique_markers,
        "pre_task_lead_in_sec": lead_in_sec,
        "n_interruptions": len(interruptions),
        "n_usb_disconnects": sum(1 for _, _, kind in interruptions if kind == "usb_disconnect"),
        "n_new_segments": sum(1 for _, _, kind in interruptions if kind == "new_segment"),
        "n_clean_intervals": len(clean_intervals),
        "n_rejected_markers": len(rejected_markers),
        "rejected_markers": rejected_markers,
        "interruption_margin_sec": float(interruption_margin_sec),
    }
    return clean_intervals, qc_info


def extract_ds006110_inter_session_day_gaps(data_root: str | Path) -> dict[str, Any]:
    """Extract EEG acquisition day gaps (``ses-02 - ses-01``) from ``*_scans.tsv``."""
    dataset_dir = _resolve_dataset_dir("ds006110", data_root)
    if not dataset_dir.is_dir():
        return {"status": "dataset_dir_not_found", "n_subjects_with_both_eeg_timestamps": 0}

    eeg_times: dict[str, dict[str, datetime]] = {}
    subjects_scanned: set[str] = set()
    for scans_path in sorted(dataset_dir.glob("sub-*/ses-*/*_scans.tsv")):
        sub_m = _SUB_RE.search(scans_path.as_posix())
        ses_m = _SES_RE.search(scans_path.as_posix())
        if not sub_m or not ses_m:
            continue
        subject = f"sub-{sub_m.group(1)}"
        session = f"ses-{ses_m.group(1)}"
        subjects_scanned.add(subject)
        try:
            rows = read_tsv_records(scans_path)
        except OSError:
            continue
        for row in rows:
            fn = row.get("filename", "").strip().replace("\\", "/")
            acq = row.get("acq_time", "").strip()
            if not fn.startswith("eeg/") or not acq or acq.lower() == "n/a":
                continue
            try:
                ts = datetime.fromisoformat(acq.replace("Z", "+00:00"))
            except ValueError:
                continue
            eeg_times.setdefault(subject, {})[session] = ts
            break

    per_subject_days: dict[str, float] = {}
    missing_both: list[str] = []
    for sub in sorted(subjects_scanned):
        ses_map = eeg_times.get(sub, {})
        if "ses-01" in ses_map and "ses-02" in ses_map:
            gap_days = (ses_map["ses-02"] - ses_map["ses-01"]).total_seconds() / 86400.0
            per_subject_days[sub] = round(float(gap_days), 4)
        else:
            missing_both.append(sub)

    if not per_subject_days:
        return {
            "n_subjects_scanned": len(subjects_scanned),
            "n_subjects_with_both_eeg_timestamps": 0,
            "missing_both_eeg_timestamps": missing_both,
            "per_subject_days": {},
        }

    vals = np.array(list(per_subject_days.values()), dtype=np.float64)
    min_sub = min(per_subject_days, key=lambda s: per_subject_days[s])
    max_sub = max(per_subject_days, key=lambda s: per_subject_days[s])
    neg_subs = [s for s, d in per_subject_days.items() if d < 0.0]
    return {
        "n_subjects_scanned": len(subjects_scanned),
        "n_subjects_with_both_eeg_timestamps": len(per_subject_days),
        "missing_both_eeg_timestamps": missing_both,
        "median_days": round(float(np.median(vals)), 4),
        "min_days": round(float(per_subject_days[min_sub]), 4),
        "min_subject": min_sub,
        "max_days": round(float(per_subject_days[max_sub]), 4),
        "max_subject": max_sub,
        "negative_gap_subjects": neg_subs,
        "per_subject_days": per_subject_days,
    }


def _extract_participant_meta(
    dataset_id: str,
    part_row: dict[str, str],
) -> dict[str, Any]:
    if dataset_id == "ds003969":
        first_ses = part_row.get("first_session", "").strip().lower()
        if first_ses == "thought":
            first_ses = "thinking"
        return {
            "group": part_row.get("group", "").strip().lower(),
            "age": part_row.get("age", "").strip(),
            "gender": part_row.get("gender", "").strip().lower(),
            "first_session": first_ses,
            "years_of_practice": part_row.get("years_of_practice", "").strip(),
            "notes": part_row.get("notes", "").strip(),
        }
    if dataset_id == "ds006110":
        return {
            "age": part_row.get("age", "").strip(),
            "dose_mg_per_kg": part_row.get("dose_mg_per_kg", "").strip(),
        }
    return {
        "group": part_row.get("Group", part_row.get("group", "")).strip(),
        "age": part_row.get("Age", part_row.get("age", "")).strip(),
        "gender": part_row.get("Gender", part_row.get("gender", "")).strip(),
        "mmse": part_row.get("MMSE", part_row.get("mmse", "")).strip(),
    }


def _resolve_label(
    dataset_id: str,
    task_mode: str,
    *,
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
        if task_mode == "ftd_only":
            if group == "F":
                return 2, "FTD"
            return None, f"excluded_group:{group or 'missing'}"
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
        if ses_lower in ("ses-01", "ses-02"):
            return (0, "ses-01") if ses_lower == "ses-01" else (1, "ses-02")
        return None, f"excluded_session:{session}"

    if dataset_id == "ds001787":
        raise NotImplementedError(
            "ds001787 loader is not yet implemented; dummy label=0 stub was removed."
        )

    return None, f"unsupported_dataset:{dataset_id}"


def _class_names_for(dataset_id: str, task_mode: str) -> dict[int, str]:
    if dataset_id == "ds004504":
        if task_mode == "ad_vs_cn":
            return {0: "CN", 1: "AD"}
        if task_mode == "ftd_only":
            return {2: "FTD"}
        return {0: "AD", 1: "FTD", 2: "CN"}
    if dataset_id == "ds003969":
        return {0: "meditation", 1: "thinking"}
    if dataset_id == "ds006110":
        if task_mode == "ses01_vs_ses02":
            return {0: "ses-01", 1: "ses-02"}
        return dict(DS006110_TASK_CLASS_NAMES)
    return {}


def _resolve_line_freq(
    sidecar: dict[str, Any],
    raw: mne.io.BaseRaw,
    default_line_freq: float,
) -> tuple[float, bool]:
    line_freq_raw = sidecar.get("PowerLineFrequency", raw.info.get("line_freq"))
    try:
        line_freq = float(line_freq_raw) if line_freq_raw not in (None, "", "n/a") else None
    except (TypeError, ValueError):
        line_freq = None
    if line_freq is None or not np.isfinite(line_freq) or line_freq <= 0.0:
        return float(default_line_freq), True
    return float(line_freq), False


def load_bids_dataset(
    dataset_id: str,
    data_root: str | Path,
    *,
    task_mode: str | None = None,
    max_subjects: int | None = None,
    task_filter: Sequence[str] | None = None,
    default_line_freq: float = 50.0,
    interruption_margin_sec: float = 5.0,
    min_segment_sec: float = 8.0,
) -> LoadedCohort:
    """Load and harmonize a BIDS EEG dataset into canonical 19-channel MNE Raw objects."""
    if dataset_id == "ds001787":
        raise NotImplementedError(
            "ds001787 loader is not yet implemented; dummy label=0 stub was removed."
        )

    dataset_dir = _resolve_dataset_dir(dataset_id, data_root)
    if task_mode is None:
        if dataset_id == "ds004504":
            task_mode = "3class"
        elif dataset_id == "ds003969":
            task_mode = "med_vs_think"
        elif dataset_id == "ds006110":
            task_mode = "task_4class"
        else:
            task_mode = "default"

    qc_records: list[dict[str, Any]] = []
    recordings: list[LoadedRecording] = []
    class_names = _class_names_for(dataset_id, task_mode)
    desc = read_dataset_description(dataset_dir) if dataset_dir.is_dir() else {}
    dataset_doi = str(desc.get("DatasetDOI", "")).strip()
    how_to_ack = str(desc.get("HowToAcknowledge", "")).strip()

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
            dataset_doi=dataset_doi,
            how_to_acknowledge=how_to_ack,
            dataset_description=desc,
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
        if (
            dataset_id != "ds006110"
            and allowed_tasks is not None
            and task.lower() not in allowed_tasks
        ):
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
        line_freq, line_freq_inferred = _resolve_line_freq(sidecar, raw, default_line_freq)
        bad_status_channels = _read_bad_canonical_channels(eeg_path, CANONICAL_19_CHANNELS)
        flat_channels = _detect_flat_channels(raw)
        sfreq = float(raw.info["sfreq"])
        rel_src = str(eeg_path.relative_to(dataset_dir)).replace("\\", "/")

        base_meta = _extract_participant_meta(dataset_id, part_row)
        base_meta.update(
            {
                "sidecar_sfreq": sidecar.get("SamplingFrequency"),
                "sidecar_power_line_freq": sidecar.get("PowerLineFrequency"),
                "line_freq_inferred": line_freq_inferred,
                "bad_status_channels": bad_status_channels,
                "flat_channels": flat_channels,
                "dataset_doi": dataset_doi,
            }
        )

        if dataset_id == "ds006110":
            raw_dur = float(raw.n_times / sfreq) if sfreq > 0 else 0.0
            ev_rows = _read_events_rows(eeg_path)
            intervals, ev_qc = parse_ds006110_task_intervals(
                ev_rows,
                recording_duration_sec=raw_dur,
                interruption_margin_sec=interruption_margin_sec,
                min_segment_sec=min_segment_sec,
            )
            ses_label = 0 if session.lower() == "ses-01" else 1
            if not intervals:
                qc_records.append(
                    {
                        "dataset_id": dataset_id,
                        "subject": subject,
                        "session": session,
                        "task": task,
                        "path": eeg_path.name,
                        "status": "skipped",
                        "reason": "no_clean_event_intervals",
                        "line_freq": line_freq,
                        "line_freq_inferred": line_freq_inferred,
                        "bad_status_channels": bad_status_channels,
                        "flat_channels": flat_channels,
                        **ev_qc,
                    }
                )
                continue

            for iv in intervals:
                iv_task = str(iv["task"])
                iv_task_id = int(iv["task_id"])
                if allowed_tasks is not None and iv_task.lower() not in allowed_tasks:
                    continue
                s_lo = max(0.0, float(iv["start_sec"]))
                s_hi = min(raw_dur, float(iv["end_sec"]))
                if (s_hi - s_lo) < min_segment_sec:
                    continue
                cropped = raw.copy().crop(tmin=s_lo, tmax=s_hi, include_tmax=False)
                iv_block = f"{session}_{iv_task}"
                if task_mode == "ses01_vs_ses02":
                    iv_label = ses_label
                    iv_label_name = session
                else:
                    iv_label = iv_task_id
                    iv_label_name = iv_task

                iv_meta = dict(base_meta)
                iv_meta.update(
                    {
                        "session_label": ses_label,
                        "task_id": iv_task_id,
                        "task_name": iv_task,
                        "interval_start_sec": s_lo,
                        "interval_end_sec": s_hi,
                        "segment_index": int(iv["segment_index"]),
                        "pre_task_lead_in_sec": float(ev_qc["pre_task_lead_in_sec"]),
                        "event_markers": ev_qc["event_markers"],
                    }
                )
                recordings.append(
                    LoadedRecording(
                        dataset_id=dataset_id,
                        subject=subject,
                        session=session,
                        task=iv_task,
                        block=iv_block,
                        label=int(iv_label),
                        label_name=iv_label_name,
                        raw=cropped,
                        sfreq=sfreq,
                        line_freq=line_freq,
                        source_path=rel_src,
                        metadata=iv_meta,
                    )
                )
                qc_records.append(
                    {
                        "dataset_id": dataset_id,
                        "subject": subject,
                        "session": session,
                        "task": iv_task,
                        "block": iv_block,
                        "path": eeg_path.name,
                        "status": "loaded",
                        "reason": "ok",
                        "sfreq": sfreq,
                        "line_freq": line_freq,
                        "line_freq_inferred": line_freq_inferred,
                        "bad_status_channels": bad_status_channels,
                        "flat_channels": flat_channels,
                        "interval_start_sec": s_lo,
                        "interval_end_sec": s_hi,
                        "duration_sec": float(cropped.n_times / sfreq) if sfreq > 0 else 0.0,
                        "segment_index": int(iv["segment_index"]),
                        "pre_task_lead_in_sec": float(ev_qc["pre_task_lead_in_sec"]),
                        "n_usb_disconnects": int(ev_qc["n_usb_disconnects"]),
                        "n_new_segments": int(ev_qc["n_new_segments"]),
                        "n_rejected_markers": int(ev_qc["n_rejected_markers"]),
                        "n_channels": len(cropped.ch_names),
                    }
                )
            continue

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
                source_path=rel_src,
                metadata=base_meta,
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
                "line_freq_inferred": line_freq_inferred,
                "bad_status_channels": bad_status_channels,
                "flat_channels": flat_channels,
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
        dataset_doi=dataset_doi,
        how_to_acknowledge=how_to_ack,
        dataset_description=desc,
    )
