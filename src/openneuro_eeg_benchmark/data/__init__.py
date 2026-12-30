"""Data download and harmonized BIDS EEG loading utilities."""

from .bids_loader import (
    CANONICAL_19_CHANNELS,
    LEGACY_CHANNEL_ALIASES,
    LoadedCohort,
    LoadedRecording,
    harmonize_raw_channels,
    load_bids_dataset,
    normalize_channel_name,
)
from .downloader import (
    FORBIDDEN_MRI_SEGMENTS,
    OPENNEURO_DATASETS,
    download_openneuro_dataset,
    is_allowed_eeg_key,
)

__all__ = [
    "CANONICAL_19_CHANNELS",
    "FORBIDDEN_MRI_SEGMENTS",
    "LEGACY_CHANNEL_ALIASES",
    "OPENNEURO_DATASETS",
    "LoadedCohort",
    "LoadedRecording",
    "download_openneuro_dataset",
    "harmonize_raw_channels",
    "is_allowed_eeg_key",
    "load_bids_dataset",
    "normalize_channel_name",
]
