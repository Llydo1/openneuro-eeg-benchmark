"""Deterministic split generators with mandatory eeg-leakguard auditing."""

from .protocols import (
    DEFAULT_GUARD_BANDS_SEC,
    audit_cv_protocol,
    audit_result_exit_code,
    audit_temporal_protocol,
    make_random_epoch_cv,
    make_subject_group_cv,
    make_within_subject_temporal_split,
)

__all__ = [
    "DEFAULT_GUARD_BANDS_SEC",
    "audit_cv_protocol",
    "audit_result_exit_code",
    "audit_temporal_protocol",
    "make_random_epoch_cv",
    "make_subject_group_cv",
    "make_within_subject_temporal_split",
]
