"""Signal preprocessing, epoching, and strictly per-epoch feature extractors."""

from .preprocess import (
    CANONICAL_BANDS,
    EpochedCohort,
    EpochedRecording,
    assemble_epoched_cohort,
    extract_log_bandpower,
    extract_log_cov_tangent,
    extract_raw_volt_spatial_energies,
    extract_spectrograms,
    preprocess_and_epoch,
)

__all__ = [
    "CANONICAL_BANDS",
    "EpochedCohort",
    "EpochedRecording",
    "assemble_epoched_cohort",
    "extract_log_bandpower",
    "extract_log_cov_tangent",
    "extract_raw_volt_spatial_energies",
    "extract_spectrograms",
    "preprocess_and_epoch",
]
