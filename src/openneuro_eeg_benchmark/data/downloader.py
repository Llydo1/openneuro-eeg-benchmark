"""OpenNeuro public S3 EEG-only downloader with MRI blocking and SHA-256 manifests."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

S3_BUCKET = "openneuro.org"
S3_BASE_URL = f"https://s3.amazonaws.com/{S3_BUCKET}"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

FORBIDDEN_MRI_SEGMENTS: tuple[str, ...] = (
    "/anat/",
    "/func/",
    "/dwi/",
    "/fmap/",
    "/perf/",
    "/meg/",
)

FORBIDDEN_NON_EEG_SUFFIXES: tuple[str, ...] = (
    ".nii",
    ".nii.gz",
    ".dcm",
    ".mgz",
    ".mgh",
)

ROOT_METADATA_NAMES: frozenset[str] = frozenset(
    {
        "dataset_description.json",
        "participants.tsv",
        "participants.json",
        "readme",
        "readme.md",
        "readme.txt",
        "changes",
    }
)

OPENNEURO_DATASETS: dict[str, dict[str, str]] = {
    "ds004504": {
        "license": "CC0",
        "doi": "10.18112/openneuro.ds004504.v1.0.9",
        "snapshot_url": "https://openneuro.org/datasets/ds004504/versions/1.0.9",
        "doi_note": (
            "DataCite DOI v1.0.9 currently returns HTTP 404; latest resolving DOI is v1.0.8."
        ),
        "description": "AD/FTD/Healthy resting-state EEG (EEGLAB .set, 88 subjects)",
    },
    "ds003969": {
        "license": "CC0",
        "doi": "10.18112/openneuro.ds003969.v1.0.0",
        "snapshot_url": "https://openneuro.org/datasets/ds003969/versions/1.0.0",
        "description": "Meditation vs thinking task EEG (BioSemi .bdf)",
    },
    "ds006110": {
        "license": "CC0",
        "doi": "10.18112/openneuro.ds006110.v1.2.2",
        "snapshot_url": "https://openneuro.org/datasets/ds006110/versions/1.2.2",
        "description": "PsiConnect psilocybin EEG-only subset (BrainVision .vhdr/.vmrk/.eeg)",
    },
}

_SUBJECT_RE = re.compile(r"(?:^|/)(sub-[A-Za-z0-9]+)(?:/|$)")
_TASK_RE = re.compile(r"_task-([A-Za-z0-9]+)")


def extract_subject_from_key(key: str) -> str | None:
    """Extract a BIDS subject identifier (e.g. ``sub-001``) from an S3 object key."""
    match = _SUBJECT_RE.search(key.replace("\\", "/"))
    return match.group(1) if match else None


def extract_task_from_key(key: str) -> str | None:
    """Extract a BIDS task label (e.g. ``med1breath``) from an S3 object key."""
    match = _TASK_RE.search(key.replace("\\", "/"))
    return match.group(1) if match else None


def is_allowed_eeg_key(
    key: str,
    *,
    eeg_only: bool = True,
    task_filter: Sequence[str] | None = None,
) -> bool:
    """Return ``True`` when an OpenNeuro S3 key passes EEG-only and task filters."""
    norm = key.replace("\\", "/")
    norm_lower = norm.lower()
    if norm.endswith("/"):
        return False

    if eeg_only:
        padded = f"/{norm_lower}"
        if any(seg in padded for seg in FORBIDDEN_MRI_SEGMENTS):
            return False
        if any(norm_lower.endswith(suffix) for suffix in FORBIDDEN_NON_EEG_SUFFIXES):
            return False

    basename_lower = norm_lower.rsplit("/", 1)[-1]
    is_root_metadata = basename_lower in ROOT_METADATA_NAMES
    subject = extract_subject_from_key(norm)

    if (
        eeg_only
        and subject is not None
        and "/eeg/" not in f"/{norm_lower}"
        and not (basename_lower.endswith(".tsv") or basename_lower.endswith(".json"))
    ):
        # Allow subject-level BIDS metadata TSV/JSON (e.g., scans.tsv, sessions.tsv).
        return False

    if task_filter:
        allowed = {t.strip().lower() for t in task_filter if t.strip()}
        task = extract_task_from_key(norm)
        if task is not None and not is_root_metadata and task.lower() not in allowed:
            return False

    return True


def list_s3_objects(
    prefix: str,
    *,
    base_url: str = S3_BASE_URL,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """List objects under an OpenNeuro public S3 prefix using ListObjectsV2."""
    objects: list[dict[str, Any]] = []
    token: str | None = None
    norm_prefix = prefix.lstrip("/")

    while True:
        params: dict[str, str] = {"list-type": "2", "prefix": norm_prefix}
        if token:
            params["continuation-token"] = token
        url = f"{base_url.rstrip('/')}/?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "openneuro-eeg-benchmark/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            xml_bytes = resp.read()

        root = ET.fromstring(xml_bytes)
        for item in root.findall("s3:Contents", S3_NS):
            key_el = item.find("s3:Key", S3_NS)
            size_el = item.find("s3:Size", S3_NS)
            if key_el is None or key_el.text is None:
                continue
            size = int(size_el.text) if size_el is not None and size_el.text else 0
            objects.append({"key": key_el.text, "size": size})

        trunc_el = root.find("s3:IsTruncated", S3_NS)
        is_truncated = trunc_el is not None and (trunc_el.text or "").lower() == "true"
        if not is_truncated:
            break
        next_el = root.find("s3:NextContinuationToken", S3_NS)
        if next_el is None or not next_el.text:
            break
        token = next_el.text

    return objects


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_fetch(
    key: str,
    dest: Path,
    *,
    base_url: str = S3_BASE_URL,
    timeout: float = 60.0,
) -> int:
    quoted = urllib.parse.quote(key, safe="/")
    url = f"{base_url.rstrip('/')}/{quoted}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_name(f"{dest.name}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "openneuro-eeg-benchmark/0.1.1"})
    bytes_written = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_dest.open("wb") as fh:
            for chunk in iter(lambda: resp.read(1024 * 1024), b""):
                fh.write(chunk)
                bytes_written += len(chunk)
        tmp_dest.replace(dest)
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        raise
    return bytes_written


def select_download_objects(
    objects: Sequence[dict[str, Any]],
    *,
    dataset_id: str,
    eeg_only: bool = True,
    max_subjects: int | None = None,
    max_total_mb: float | None = None,
    task_filter: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filter S3 object listings by EEG-only rules, task filter, subject cap, and byte budget."""
    prefix = f"{dataset_id.strip('/')}/"
    filtered: list[dict[str, Any]] = []
    for obj in objects:
        key = str(obj["key"])
        rel_key = key[len(prefix) :] if key.startswith(prefix) else key
        if not is_allowed_eeg_key(rel_key, eeg_only=eeg_only, task_filter=task_filter):
            continue
        filtered.append({"key": key, "rel_key": rel_key, "size": int(obj.get("size", 0))})

    all_subjects = sorted(
        {subj for item in filtered if (subj := extract_subject_from_key(item["rel_key"]))}
    )
    selected_subjects = all_subjects[:max_subjects] if max_subjects is not None else all_subjects
    selected_subject_set = set(selected_subjects)

    byte_cap = int(max_total_mb * 1024 * 1024) if max_total_mb is not None else None
    chosen: list[dict[str, Any]] = []
    total_bytes = 0

    for item in sorted(filtered, key=lambda x: x["rel_key"]):
        subj = extract_subject_from_key(item["rel_key"])
        if subj is not None and subj not in selected_subject_set:
            continue
        size = int(item["size"])
        if byte_cap is not None and total_bytes + size > byte_cap:
            continue
        chosen.append(item)
        total_bytes += size

    return chosen, selected_subjects


def download_openneuro_dataset(
    dataset_id: str,
    output_root: str | Path,
    *,
    eeg_only: bool = True,
    dry_run: bool = False,
    max_subjects: int | None = None,
    max_total_mb: float | None = None,
    task_filter: Sequence[str] | None = None,
    manifest_path: str | Path | None = None,
    timeout: float = 60.0,
    s3_lister: Callable[[str], list[dict[str, Any]]] | None = None,
    file_fetcher: Callable[[str, Path], int] | None = None,
) -> dict[str, Any]:
    """Download an OpenNeuro CC0 dataset (EEG-only by default) with a SHA-256 manifest."""
    if dataset_id not in OPENNEURO_DATASETS:
        known = ", ".join(sorted(OPENNEURO_DATASETS))
        raise ValueError(f"Unsupported dataset_id {dataset_id!r}. Supported: {known}.")
    if max_subjects is not None and max_subjects <= 0:
        raise ValueError(f"max_subjects must be positive, got {max_subjects}.")
    if max_total_mb is not None and max_total_mb <= 0:
        raise ValueError(f"max_total_mb must be positive, got {max_total_mb}.")

    lister = s3_lister or (lambda p: list_s3_objects(p, timeout=timeout))
    fetcher = file_fetcher or (lambda k, d: _default_fetch(k, d, timeout=timeout))

    objects = lister(f"{dataset_id}/")
    selected, selected_subjects = select_download_objects(
        objects,
        dataset_id=dataset_id,
        eeg_only=eeg_only,
        max_subjects=max_subjects,
        max_total_mb=max_total_mb,
        task_filter=task_filter,
    )

    out_dir = Path(output_root) / dataset_id
    files_manifest: list[dict[str, Any]] = []
    total_bytes = 0

    for item in selected:
        rel_key = item["rel_key"]
        dest = out_dir / rel_key
        entry: dict[str, Any] = {
            "key": item["key"],
            "rel_path": rel_key,
            "expected_bytes": int(item["size"]),
            "downloaded": False,
            "sha256": None,
        }
        if not dry_run:
            n_bytes = int(fetcher(item["key"], dest))
            entry["downloaded"] = True
            entry["actual_bytes"] = n_bytes
            if dest.exists():
                entry["sha256"] = _sha256_file(dest)
            total_bytes += n_bytes
        else:
            total_bytes += int(item["size"])
        files_manifest.append(entry)

    manifest: dict[str, Any] = {
        "dataset_id": dataset_id,
        "data_source": f"REAL_OPENNEURO:{dataset_id}",
        "license": OPENNEURO_DATASETS[dataset_id]["license"],
        "doi": OPENNEURO_DATASETS[dataset_id]["doi"],
        "eeg_only": bool(eeg_only),
        "dry_run": bool(dry_run),
        "task_filter": list(task_filter) if task_filter else None,
        "max_subjects": max_subjects,
        "max_total_mb": max_total_mb,
        "selected_subjects": selected_subjects,
        "n_files": len(files_manifest),
        "total_bytes": total_bytes,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files_manifest,
    }

    if manifest_path is not None:
        mpath = Path(manifest_path)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest
