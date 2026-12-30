"""Zero-phase FIR preprocessing, MNE->eeg-leakguard epoching, and per-epoch features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import mne
import numpy as np
import pandas as pd
from eeg_leakguard import from_mne_epochs
from scipy.ndimage import zoom
from scipy.signal import stft, welch
from sklearn.covariance import ledoit_wolf

from openneuro_eeg_benchmark.data.bids_loader import CANONICAL_19_CHANNELS, LoadedCohort

# Half-open intervals [f_lo, f_hi) closing the 12-13 Hz gap cleanly.
CANONICAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("beta", 12.0, 30.0),
    ("gamma", 30.0, 45.0),
)

# Channel subset indices aligned strictly to CANONICAL_19_CHANNELS:
# 0:Fp1 1:Fp2 2:F3 3:F4 4:C3 5:C4 6:P3 7:P4 8:O1 9:O2
# 10:F7 11:F8 12:T7 13:T8 14:P7 15:P8 16:Fz 17:Cz 18:Pz
CHANNEL_SUBSET_NAMES: dict[str, tuple[str, ...]] = {
    "all_19": CANONICAL_19_CHANNELS,
    "peripheral_6": ("Fp1", "Fp2", "F7", "F8", "T7", "T8"),
    "central_posterior_8": ("C3", "C4", "Cz", "P3", "P4", "Pz", "O1", "O2"),
}

_CH_NAME_TO_IDX: dict[str, int] = {ch: i for i, ch in enumerate(CANONICAL_19_CHANNELS)}
CHANNEL_SUBSETS: dict[str, tuple[int, ...]] = {
    name: tuple(_CH_NAME_TO_IDX[ch] for ch in ch_names)
    for name, ch_names in CHANNEL_SUBSET_NAMES.items()
}

# Spatial regions aligned to CANONICAL_19_CHANNELS:
# Frontal: Fp1, Fp2, F3, F4, F7, F8, Fz
# Central-temporal: C3, C4, T7, T8, Cz
# Parieto-occipital: P3, P4, O1, O2, P7, P8, Pz
_CANONICAL_REGION_INDICES: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 10, 11, 16),
    (4, 5, 12, 13, 17),
    (6, 7, 8, 9, 14, 15, 18),
)

_EPS_POWER = 1e-24  # Safe below EEG Volt^2 scale (~1e-10 V^2) without distortion.


def _trapezoid(y: np.ndarray, x: np.ndarray, axis: int = -1) -> np.ndarray:
    trap_fn = getattr(np, "trapezoid", None)
    if trap_fn is not None:
        return trap_fn(y, x, axis=axis)
    return np.trapz(y, x, axis=axis)  # type: ignore[attr-defined]


@dataclass
class EpochedRecording:
    """Preprocessed MNE Epochs plus arrays extracted via ``eeg_leakguard.from_mne_epochs``."""

    epochs: mne.BaseEpochs
    data_v: np.ndarray
    sfreq: float
    starts: np.ndarray
    ends: np.ndarray
    timestamps: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    sessions: np.ndarray
    blocks: np.ndarray
    leakguard_payload: dict[str, Any]
    n_total_epochs: int
    n_rejected_ptp: int
    kept_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))


@dataclass
class EpochedCohort:
    """Concatenated multi-recording epoch arrays ready for CV and auditing."""

    dataset_id: str
    task_mode: str
    data_v: np.ndarray
    sfreq: float
    starts: np.ndarray
    ends: np.ndarray
    timestamps: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    sessions: np.ndarray
    blocks: np.ndarray
    recording_groups: np.ndarray
    class_names: dict[int, str]
    qc_summary: dict[str, Any]
    kept_masks: dict[str, np.ndarray] = field(default_factory=dict)
    epoch_metadata: dict[str, np.ndarray] = field(default_factory=dict)


def active_bands(h_freq: float) -> tuple[tuple[str, float, float], ...]:
    """Return canonical EEG bands strictly compatible with the low-pass cutoff ``h_freq``."""
    return tuple(
        (name, lo, hi)
        for name, lo, hi in CANONICAL_BANDS
        if name != "gamma" or h_freq > 32.0
    )


def resolve_channel_indices(n_channels: int, channel_subset: str = "all_19") -> np.ndarray:
    """Resolve a named canonical channel subset to integer channel indices."""
    if channel_subset == "all_19" or channel_subset == "all":
        return np.arange(n_channels, dtype=np.int64)
    if channel_subset not in CHANNEL_SUBSETS:
        raise ValueError(
            f"Unknown channel_subset {channel_subset!r}. "
            f"Available: {sorted(CHANNEL_SUBSETS)}."
        )
    if n_channels != len(CANONICAL_19_CHANNELS):
        raise ValueError(
            f"Channel subset {channel_subset!r} requires {len(CANONICAL_19_CHANNELS)} "
            f"canonical channels, got {n_channels}."
        )
    return np.asarray(CHANNEL_SUBSETS[channel_subset], dtype=np.int64)


def helmert_car_basis(n_channels: int) -> np.ndarray:
    """Construct exact orthonormal Helmert basis ``H`` of shape ``(C-1, C)``.

    Satisfies ``H @ ones(C) == 0`` and ``H @ H.T == I_{C-1}``, eliminating the
    rank-1 nullspace induced by Common Average Referencing (CAR).
    """
    c = int(n_channels)
    if c < 2:
        raise ValueError(f"Need at least 2 channels for Helmert CAR basis, got {c}.")
    h = np.zeros((c - 1, c), dtype=np.float64)
    for k in range(1, c):
        denom = np.sqrt(float(k * (k + 1)))
        h[k - 1, :k] = 1.0 / denom
        h[k - 1, k] = -float(k) / denom
    return h


def _filter_and_resample_raw(
    raw: mne.io.BaseRaw,
    *,
    l_freq: float,
    h_freq: float,
    notch_freq: float | None,
    apply_car: bool,
    target_sfreq: float,
) -> mne.io.BaseRaw:
    raw_work = raw.copy()
    if not raw_work.preload:
        raw_work.load_data()

    raw_sfreq = float(raw_work.info["sfreq"])
    if notch_freq is not None and 0.0 < notch_freq < 0.5 * raw_sfreq:
        raw_work.notch_filter(
            freqs=[float(notch_freq)],
            fir_design="firwin",
            phase="zero",
            verbose="ERROR",
        )

    filter_h = min(float(h_freq), 0.5 * raw_sfreq - 1e-3)
    raw_work.filter(
        l_freq=float(l_freq),
        h_freq=filter_h,
        fir_design="firwin",
        phase="zero",
        verbose="ERROR",
    )

    if apply_car:
        raw_work.set_eeg_reference("average", projection=False, verbose="ERROR")

    if abs(raw_sfreq - float(target_sfreq)) > 1e-6:
        raw_work.resample(float(target_sfreq), verbose="ERROR")
    return raw_work


def preprocess_and_epoch(
    raw: mne.io.BaseRaw,
    *,
    l_freq: float = 1.0,
    h_freq: float = 45.0,
    notch_freq: float | None = 50.0,
    apply_car: bool = True,
    target_sfreq: float = 128.0,
    epoch_sec: float = 4.0,
    overlap_sec: float = 2.0,
    reject_ptp_uv: float | None = 250.0,
    fixed_keep_mask: np.ndarray | None = None,
    max_epochs_per_recording: int | None = None,
    epoch_offset_sec: float = 0.0,
    metadata_base: Mapping[str, Any] | None = None,
) -> EpochedRecording | None:
    """Filter, optional notch & CAR, anti-aliased resample, epoch, and extract via leakguard."""
    if h_freq <= l_freq or l_freq <= 0.0:
        raise ValueError(f"Invalid bandpass range: l_freq={l_freq}, h_freq={h_freq}.")
    if h_freq >= 0.5 * target_sfreq:
        raise ValueError(
            f"h_freq ({h_freq} Hz) must be strictly below Nyquist ({0.5 * target_sfreq} Hz)."
        )
    if overlap_sec < 0.0 or overlap_sec >= epoch_sec:
        raise ValueError(
            f"overlap_sec ({overlap_sec}) must satisfy 0 <= overlap_sec < epoch_sec ({epoch_sec})."
        )

    raw_work = _filter_and_resample_raw(
        raw,
        l_freq=l_freq,
        h_freq=h_freq,
        notch_freq=notch_freq,
        apply_car=apply_car,
        target_sfreq=target_sfreq,
    )

    sfreq = float(raw_work.info["sfreq"])
    duration_sec = raw_work.n_times / sfreq
    if duration_sec < epoch_sec:
        return None

    meta_dict = dict(metadata_base) if metadata_base is not None else {}
    label_val = int(meta_dict.get("label", 0))

    epochs = mne.make_fixed_length_epochs(
        raw_work,
        duration=float(epoch_sec),
        overlap=float(overlap_sec),
        id=label_val,
        preload=True,
        verbose="ERROR",
    )
    n_total = len(epochs)
    if n_total == 0:
        return None

    n_rejected = 0
    if fixed_keep_mask is not None:
        mask_arr = np.asarray(fixed_keep_mask, dtype=bool)
        if mask_arr.shape[0] != n_total:
            # Guard against 1-sample rounding differences across resampling/cropping.
            min_len = min(mask_arr.shape[0], n_total)
            aligned = np.zeros(n_total, dtype=bool)
            aligned[:min_len] = mask_arr[:min_len]
            mask_arr = aligned
        kept_mask = mask_arr.copy()
        bad_idx = np.flatnonzero(~kept_mask).tolist()
        n_rejected = len(bad_idx)
        if n_rejected >= n_total:
            return None
        if bad_idx:
            epochs.drop(bad_idx, reason="FIXED_MASK", verbose="ERROR")
    else:
        kept_mask = np.ones(n_total, dtype=bool)
        if reject_ptp_uv is not None and reject_ptp_uv > 0.0:
            threshold_v = float(reject_ptp_uv) * 1e-6
            data_all = epochs.get_data()
            ptp_max = np.ptp(data_all, axis=-1).max(axis=1)
            bad_idx = np.flatnonzero(ptp_max > threshold_v).tolist()
            if bad_idx:
                kept_mask[bad_idx] = False
                n_rejected = len(bad_idx)
                if n_rejected >= n_total:
                    return None
                epochs.drop(bad_idx, reason="PTP", verbose="ERROR")

    if len(epochs) == 0:
        return None

    if max_epochs_per_recording is not None and len(epochs) > max_epochs_per_recording:
        epochs = epochs[: int(max_epochs_per_recording)]
        kept_true = np.flatnonzero(kept_mask)[: int(max_epochs_per_recording)]
        new_mask = np.zeros_like(kept_mask)
        new_mask[kept_true] = True
        kept_mask = new_mask

    n_kept = len(epochs)
    offset = float(epoch_offset_sec)
    # Subtract raw_work.first_samp because MNE crop() shifts first_samp to the crop start.
    rel_samples = epochs.events[:, 0].astype(np.float64) - float(raw_work.first_samp)
    event_starts = rel_samples / sfreq + float(epochs.tmin) + offset
    event_ends = rel_samples / sfreq + float(epochs.tmax) + offset

    subject_val = str(meta_dict.get("subject", "sub-unknown"))
    session_val = str(meta_dict.get("session", "ses-01"))
    block_val = str(meta_dict.get("block", "block-01"))

    epochs.metadata = pd.DataFrame(
        {
            "subject": [subject_val] * n_kept,
            "session": [session_val] * n_kept,
            "block": [block_val] * n_kept,
            "start_sec": event_starts,
            "end_sec": event_ends,
            "label": [label_val] * n_kept,
        }
    )

    payload = from_mne_epochs(
        epochs,
        subject_col="subject",
        session_col="session",
        block_col="block",
        extract_data=True,
    )
    data_v = np.ascontiguousarray(payload["windows"], dtype=np.float64)
    labels = np.ascontiguousarray(payload["labels"], dtype=np.int64)
    subjects = np.asarray(payload["subjects"], dtype=str)
    sessions = np.asarray(payload["sessions"], dtype=str)
    blocks = np.asarray(payload["blocks"], dtype=str)

    return EpochedRecording(
        epochs=epochs,
        data_v=data_v,
        sfreq=float(payload["sfreq"]),
        starts=event_starts,
        ends=event_ends,
        timestamps=event_starts,
        labels=labels,
        subjects=subjects,
        sessions=sessions,
        blocks=blocks,
        leakguard_payload=payload,
        n_total_epochs=n_total,
        n_rejected_ptp=n_rejected,
        kept_mask=kept_mask,
    )


def filter_and_epoch_temporal_split(
    raw: mne.io.BaseRaw,
    *,
    train_frac: float = 0.6,
    l_freq: float = 1.0,
    h_freq: float = 45.0,
    notch_freq: float | None = 50.0,
    apply_car: bool = True,
    target_sfreq: float = 128.0,
    epoch_sec: float = 4.0,
    overlap_sec: float = 2.0,
    reject_ptp_uv: float | None = 250.0,
    epoch_offset_sec: float = 0.0,
    metadata_base: Mapping[str, Any] | None = None,
) -> tuple[EpochedRecording | None, EpochedRecording | None]:
    """Cut raw continuous EEG at ``train_frac`` FIRST, then filter train & test independently.

    Eliminates zero-phase FIR/notch filter-boundary leakage across within-subject
    chronological train/test splits.
    """
    if not (0.0 < train_frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}.")
    raw_sfreq = float(raw.info["sfreq"])
    total_dur = float(raw.n_times) / raw_sfreq
    cut_sec = total_dur * float(train_frac)
    if cut_sec < epoch_sec or (total_dur - cut_sec) < epoch_sec:
        return None, None

    raw_train = raw.copy().crop(tmin=0.0, tmax=cut_sec, include_tmax=False)
    raw_test = raw.copy().crop(tmin=cut_sec, tmax=None)

    ep_train = preprocess_and_epoch(
        raw_train,
        l_freq=l_freq,
        h_freq=h_freq,
        notch_freq=notch_freq,
        apply_car=apply_car,
        target_sfreq=target_sfreq,
        epoch_sec=epoch_sec,
        overlap_sec=overlap_sec,
        reject_ptp_uv=reject_ptp_uv,
        epoch_offset_sec=epoch_offset_sec,
        metadata_base=metadata_base,
    )
    ep_test = preprocess_and_epoch(
        raw_test,
        l_freq=l_freq,
        h_freq=h_freq,
        notch_freq=notch_freq,
        apply_car=apply_car,
        target_sfreq=target_sfreq,
        epoch_sec=epoch_sec,
        overlap_sec=overlap_sec,
        reject_ptp_uv=reject_ptp_uv,
        epoch_offset_sec=epoch_offset_sec + cut_sec,
        metadata_base=metadata_base,
    )
    return ep_train, ep_test


def _recording_key(rec_idx: int, subject: str, session: str, block: str) -> str:
    return f"{rec_idx}:{subject}/{session}/{block}"


def assemble_epoched_cohort(
    cohort: LoadedCohort,
    *,
    l_freq: float = 1.0,
    h_freq: float = 45.0,
    apply_car: bool = True,
    target_sfreq: float = 128.0,
    epoch_sec: float = 4.0,
    overlap_sec: float = 2.0,
    reject_ptp_uv: float | None = 250.0,
    fixed_keep_masks: Mapping[str, np.ndarray] | None = None,
    max_epochs_per_recording: int | None = None,
) -> EpochedCohort:
    """Preprocess every recording in a ``LoadedCohort`` and concatenate epoched arrays."""
    data_parts: list[np.ndarray] = []
    starts_parts: list[np.ndarray] = []
    ends_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    subj_parts: list[np.ndarray] = []
    ses_parts: list[np.ndarray] = []
    block_parts: list[np.ndarray] = []
    group_parts: list[np.ndarray] = []
    kept_masks: dict[str, np.ndarray] = {}

    extra_keys = ("group", "first_session", "task_name", "session_label")
    extra_parts: dict[str, list[np.ndarray]] = {k: [] for k in extra_keys}

    n_total_epochs = 0
    n_rejected_ptp = 0
    n_recordings_kept = 0
    n_recordings_dropped = 0

    for rec_idx, rec in enumerate(cohort.recordings):
        rec_key = _recording_key(rec_idx, rec.subject, rec.session, rec.block)
        fixed_mask = fixed_keep_masks.get(rec_key) if fixed_keep_masks is not None else None
        offset_sec = float(rec.metadata.get("interval_start_sec", 0.0))

        ep = preprocess_and_epoch(
            rec.raw,
            l_freq=l_freq,
            h_freq=h_freq,
            notch_freq=rec.line_freq,
            apply_car=apply_car,
            target_sfreq=target_sfreq,
            epoch_sec=epoch_sec,
            overlap_sec=overlap_sec,
            reject_ptp_uv=reject_ptp_uv,
            fixed_keep_mask=fixed_mask,
            max_epochs_per_recording=max_epochs_per_recording,
            epoch_offset_sec=offset_sec,
            metadata_base={
                "subject": rec.subject,
                "session": rec.session,
                "block": rec.block,
                "label": rec.label,
            },
        )
        if ep is None:
            n_recordings_dropped += 1
            continue
        n_recordings_kept += 1
        n_total_epochs += ep.n_total_epochs
        n_rejected_ptp += ep.n_rejected_ptp
        kept_masks[rec_key] = ep.kept_mask

        n_ep = ep.data_v.shape[0]
        data_parts.append(ep.data_v)
        starts_parts.append(ep.starts)
        ends_parts.append(ep.ends)
        ts_parts.append(ep.timestamps)
        y_parts.append(ep.labels)
        subj_parts.append(ep.subjects)
        ses_parts.append(ep.sessions)
        block_parts.append(ep.blocks)
        # Canonical "/" delimiter matching eeg-leakguard convention.
        rec_group = np.full(n_ep, f"{rec.subject}/{rec.session}/{rec.block}", dtype=object)
        group_parts.append(rec_group.astype(str))

        for k in extra_keys:
            default_val: Any = rec.task if k == "task_name" else ""
            if k == "session_label":
                default_val = 0 if rec.session.lower() == "ses-01" else 1
            val = rec.metadata.get(k, default_val)
            dtype = np.int64 if k == "session_label" else object
            arr_k = np.full(n_ep, val, dtype=dtype)
            extra_parts[k].append(arr_k if k == "session_label" else arr_k.astype(str))

    if not data_parts:
        raise RuntimeError(f"No valid epochs extracted for dataset {cohort.dataset_id!r}.")

    epoch_metadata = {k: np.concatenate(v, axis=0) for k, v in extra_parts.items()}

    return EpochedCohort(
        dataset_id=cohort.dataset_id,
        task_mode=cohort.task_mode,
        data_v=np.concatenate(data_parts, axis=0),
        sfreq=float(target_sfreq),
        starts=np.concatenate(starts_parts, axis=0),
        ends=np.concatenate(ends_parts, axis=0),
        timestamps=np.concatenate(ts_parts, axis=0),
        labels=np.concatenate(y_parts, axis=0),
        subjects=np.concatenate(subj_parts, axis=0),
        sessions=np.concatenate(ses_parts, axis=0),
        blocks=np.concatenate(block_parts, axis=0),
        recording_groups=np.concatenate(group_parts, axis=0),
        class_names=dict(cohort.class_names),
        qc_summary={
            "n_recordings_input": len(cohort.recordings),
            "n_recordings_kept": n_recordings_kept,
            "n_recordings_dropped": n_recordings_dropped,
            "n_epochs_total_before_reject": n_total_epochs,
            "n_epochs_rejected_ptp": n_rejected_ptp,
            "n_epochs_kept": int(sum(arr.shape[0] for arr in data_parts)),
            "l_freq": float(l_freq),
            "h_freq": float(h_freq),
            "apply_car": bool(apply_car),
            "target_sfreq": float(target_sfreq),
            "epoch_sec": float(epoch_sec),
            "overlap_sec": float(overlap_sec),
            "reject_ptp_uv": reject_ptp_uv,
            "fixed_mask_reused": fixed_keep_masks is not None,
            "n_channels": len(CANONICAL_19_CHANNELS),
        },
        kept_masks=kept_masks,
        epoch_metadata=epoch_metadata,
    )


def _compute_aperiodic_1f_params(
    freqs: np.ndarray,
    psd: np.ndarray,
    *,
    f_lo: float = 2.0,
    f_hi: float = 30.0,
    exclude_lo: float = 8.0,
    exclude_hi: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy vectorized OLS fit of ``log10(P(f)) = offset + slope * log10(f)``.

    Fits over ``[f_lo, f_hi)`` excluding the alpha peak ``[exclude_lo, exclude_hi)``.
    Returns ``(slope, offset)``, each of shape ``(N, C)``.
    """
    mask = (freqs >= f_lo) & (freqs < f_hi) & ~((freqs >= exclude_lo) & (freqs < exclude_hi))
    if np.count_nonzero(mask) < 2:
        zeros = np.zeros(psd.shape[:2], dtype=np.float64)
        return zeros, zeros

    x = np.log10(freqs[mask])
    y = np.log10(np.maximum(psd[:, :, mask], 0.0) + _EPS_POWER)
    x_mean = float(np.mean(x))
    dx = x - x_mean
    denom = float(np.sum(dx * dx))
    if denom <= 0.0:
        zeros = np.zeros(psd.shape[:2], dtype=np.float64)
        return zeros, zeros
    y_mean = np.mean(y, axis=-1)
    slope = np.sum((y - y_mean[:, :, None]) * dx[None, None, :], axis=-1) / denom
    offset = y_mean - slope * x_mean
    return slope, offset


_DEFAULT_SPECTRAL_CHUNK_SIZE = 2048


def _integrate_band_psd(
    psd: np.ndarray, freqs: np.ndarray, f_lo: float, f_hi: float
) -> np.ndarray:
    mask = (freqs >= f_lo) & (freqs < f_hi)
    n_mask = int(np.count_nonzero(mask))
    if n_mask >= 2:
        return _trapezoid(psd[:, :, mask], freqs[mask], axis=-1)
    if n_mask == 1:
        return psd[:, :, mask][:, :, 0]
    idx = int(np.argmin(np.abs(freqs - 0.5 * (f_lo + f_hi))))
    return psd[:, :, idx]


def extract_log_bandpower(
    epochs_v: np.ndarray,
    sfreq: float = 128.0,
    h_freq: float = 45.0,
    *,
    channel_subset: str = "all_19",
    include_aperiodic: bool = True,
    include_relative: bool = False,
    chunk_size: int = _DEFAULT_SPECTRAL_CHUNK_SIZE,
) -> np.ndarray:
    """Extract non-redundant per-epoch log absolute bandpower + aperiodic 1/f slope/offset.

    Uses half-open frequency masks ``[f_lo, f_hi)`` covering ``[1, 4)``, ``[4, 8)``,
    ``[8, 12)``, ``[12, 30)``, and ``[30, 45)`` (when ``h_freq > 32.0``). Processes epochs
    in chunks along axis 0 to avoid multi-GiB ``complex128`` Welch temporaries.
    """
    arr = np.asarray(epochs_v, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected epochs shape (N, C, T), got {arr.shape}.")
    ch_idx = resolve_channel_indices(arr.shape[1], channel_subset)
    arr = arr[:, ch_idx, :]

    n_epochs, n_ch, n_samples = arr.shape
    bands = active_bands(h_freq)
    n_blocks = len(bands) * (2 if include_relative else 1) + (2 if include_aperiodic else 0)
    out = np.empty((n_epochs, n_blocks * n_ch), dtype=np.float64)
    if n_epochs == 0:
        return out

    nperseg = max(8, min(n_samples, int(round(sfreq * 2.0))))
    f_hi_total = min(float(h_freq), float(sfreq) * 0.5)
    step = max(1, int(chunk_size))

    for start in range(0, n_epochs, step):
        end = min(start + step, n_epochs)
        freqs, psd = welch(arr[start:end], fs=float(sfreq), nperseg=nperseg, axis=-1)
        total_mask = (freqs >= 1.0) & (freqs < f_hi_total)
        total_pow = (
            _trapezoid(psd[:, :, total_mask], freqs[total_mask], axis=-1)
            if np.any(total_mask)
            else np.zeros(psd.shape[:2], dtype=np.float64)
        )

        abs_feats: list[np.ndarray] = []
        rel_feats: list[np.ndarray] = []
        for _name, f_lo, f_hi in bands:
            hi = min(f_hi, f_hi_total)
            bp = _integrate_band_psd(psd, freqs, f_lo, hi)
            abs_feats.append(np.log(np.maximum(bp, 0.0) + _EPS_POWER))
            if include_relative:
                rel_feats.append(np.maximum(bp, 0.0) / (np.maximum(total_pow, 0.0) + _EPS_POWER))

        parts = list(abs_feats)
        if include_relative:
            parts.extend(rel_feats)
        if include_aperiodic:
            slope, offset = _compute_aperiodic_1f_params(
                freqs, psd, f_lo=2.0, f_hi=min(30.0, f_hi_total)
            )
            parts.extend([slope, offset])
        out[start:end] = np.concatenate(parts, axis=1)

    return np.ascontiguousarray(out, dtype=np.float64)


def extract_emg_only_bandpower(
    epochs_v: np.ndarray,
    sfreq: float = 128.0,
    f_lo: float = 30.0,
    f_hi: float = 45.0,
    *,
    channel_subset: str = "all_19",
    chunk_size: int = _DEFAULT_SPECTRAL_CHUNK_SIZE,
) -> np.ndarray:
    """Extract negative-control log absolute bandpower strictly in ``[30, 45)`` Hz."""
    arr = np.asarray(epochs_v, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected epochs shape (N, C, T), got {arr.shape}.")
    ch_idx = resolve_channel_indices(arr.shape[1], channel_subset)
    arr = arr[:, ch_idx, :]

    n_epochs, n_ch, n_samples = arr.shape
    out = np.empty((n_epochs, n_ch), dtype=np.float64)
    if n_epochs == 0:
        return out

    nperseg = max(8, min(n_samples, int(round(sfreq * 2.0))))
    hi = min(float(f_hi), float(sfreq) * 0.5)
    step = max(1, int(chunk_size))

    for start in range(0, n_epochs, step):
        end = min(start + step, n_epochs)
        freqs, psd = welch(arr[start:end], fs=float(sfreq), nperseg=nperseg, axis=-1)
        bp = _integrate_band_psd(psd, freqs, float(f_lo), hi)
        out[start:end] = np.log(np.maximum(bp, 0.0) + _EPS_POWER)

    return np.ascontiguousarray(out, dtype=np.float64)


def extract_raw_volt_spatial_energies(
    epochs_v: np.ndarray,
    sfreq: float = 128.0,
    h_freq: float = 45.0,
    *,
    chunk_size: int = _DEFAULT_SPECTRAL_CHUNK_SIZE,
) -> np.ndarray:
    """Extract unnormalized per-epoch band energies in Volt^2 for Volt-scale OOD audits."""
    arr = np.asarray(epochs_v, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected epochs shape (N, C, T), got {arr.shape}.")

    n_epochs, n_ch, n_samples = arr.shape
    bands = active_bands(h_freq)
    out = np.empty((n_epochs, len(bands) * n_ch), dtype=np.float64)
    if n_epochs == 0:
        return out

    nperseg = max(8, min(n_samples, int(round(sfreq * 2.0))))
    f_hi_total = min(float(h_freq), float(sfreq) * 0.5)
    step = max(1, int(chunk_size))

    for start in range(0, n_epochs, step):
        end = min(start + step, n_epochs)
        freqs, psd = welch(arr[start:end], fs=float(sfreq), nperseg=nperseg, axis=-1)
        band_feats = [
            np.maximum(_integrate_band_psd(psd, freqs, f_lo, min(f_hi, f_hi_total)), 0.0)
            for _name, f_lo, f_hi in bands
        ]
        out[start:end] = np.concatenate(band_feats, axis=1)

    return np.ascontiguousarray(out, dtype=np.float64)


def extract_log_cov_tangent(
    epochs_v: np.ndarray,
    reg_eps: float = 1e-5,
    *,
    apply_car: bool = True,
    shrinkage: str = "ledoit_wolf",
    channel_subset: str = "all_19",
) -> np.ndarray:
    """Compute full-rank SPD regularized log-covariance upper triangle features per epoch.

    When ``apply_car=True``, projects each epoch onto the exact orthonormal Helmert basis
    ``H`` of shape ``(C-1, C)`` (``H @ 1 = 0``, ``H H^T = I_{C-1}``) before covariance
    estimation, eliminating the CAR rank-1 nullspace eigenvalue spike.
    """
    arr = np.asarray(epochs_v, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected epochs shape (N, C, T), got {arr.shape}.")
    ch_idx = resolve_channel_indices(arr.shape[1], channel_subset)
    arr = arr[:, ch_idx, :]

    n_epochs, n_ch, n_time = arr.shape
    use_helmert = bool(apply_car) and n_ch >= 2
    basis = helmert_car_basis(n_ch) if use_helmert else None
    dim = n_ch - 1 if use_helmert else n_ch

    tri_idx = np.triu_indices(dim)
    n_feat = dim * (dim + 1) // 2
    out = np.empty((n_epochs, n_feat), dtype=np.float64)
    eye = np.eye(dim, dtype=np.float64)

    for i in range(n_epochs):
        x = arr[i]
        x = x - x.mean(axis=1, keepdims=True)
        if basis is not None:
            x = basis @ x
        cov = (x @ x.T) / max(n_time, 1)
        tr = float(np.trace(cov))
        if tr > 0.0 and np.isfinite(tr):
            x_norm = x / np.sqrt(tr)
            if shrinkage == "ledoit_wolf" and n_time >= 4:
                try:
                    cov_shrunk, _alpha = ledoit_wolf(x_norm.T, assume_centered=True)
                    cov_reg = np.asarray(cov_shrunk, dtype=np.float64) + (
                        float(reg_eps) / dim
                    ) * eye
                except Exception:
                    cov_reg = (cov / tr) + (float(reg_eps) / dim) * eye
            else:
                cov_reg = (cov / tr) + (float(reg_eps) / dim) * eye
        else:
            cov_reg = (1.0 / dim) * eye

        cov_reg = 0.5 * (cov_reg + cov_reg.T)
        eigvals, eigvecs = np.linalg.eigh(cov_reg)
        eigvals = np.maximum(eigvals, 1e-12)
        log_cov = (eigvecs * np.log(eigvals)) @ eigvecs.T
        out[i] = log_cov[tri_idx]

    return out


def _region_groups(n_channels: int) -> Sequence[tuple[int, ...]]:
    if n_channels == 19:
        return _CANONICAL_REGION_INDICES
    splits = np.array_split(np.arange(n_channels), 3)
    return tuple(tuple(int(i) for i in grp) for grp in splits if len(grp) > 0)


def extract_spectrograms(
    epochs_v: np.ndarray,
    sfreq: float = 128.0,
    h_freq: float = 45.0,
    out_shape: tuple[int, int] = (32, 32),
    *,
    chunk_size: int = _DEFAULT_SPECTRAL_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-epoch 3-region STFT dB spectrograms ``(N, 3, H, W)`` and Hz axis."""
    arr = np.asarray(epochs_v, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected epochs shape (N, C, T), got {arr.shape}.")
    n_epochs, n_ch, n_time = arr.shape
    regions = _region_groups(n_ch)
    if len(regions) != 3:
        raise ValueError(f"Expected at least 3 channels to build 3 regions, got {n_ch}.")

    nperseg = max(8, min(n_time, int(round(sfreq * 1.0))))
    noverlap = nperseg // 2
    f_lo = 1.0
    f_hi = min(float(h_freq), float(sfreq) * 0.5)

    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    specs = np.empty((n_epochs, 3, out_h, out_w), dtype=np.float32)
    if n_epochs == 0:
        return specs, np.linspace(f_lo, f_hi, out_h, dtype=np.float64)

    step = max(1, int(chunk_size))
    freqs_hz: np.ndarray | None = None

    for start in range(0, n_epochs, step):
        end = min(start + step, n_epochs)
        freqs, _times, zxx = stft(
            arr[start:end], fs=float(sfreq), nperseg=nperseg, noverlap=noverlap, axis=-1
        )
        freq_mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(freq_mask):
            freq_mask = np.ones_like(freqs, dtype=bool)
        if freqs_hz is None:
            f_sel = freqs[freq_mask]
            freqs_hz = np.linspace(float(f_sel[0]), float(f_sel[-1]), out_h, dtype=np.float64)

        power = (np.abs(zxx[:, :, freq_mask, :]) ** 2).astype(np.float64)
        zoom_h = out_h / max(power.shape[2], 1)
        zoom_w = out_w / max(power.shape[3], 1)

        for r_idx, ch_idxs in enumerate(regions):
            reg_pow = power[:, list(ch_idxs), :, :].mean(axis=1)
            reg_db = 10.0 * np.log10(np.maximum(reg_pow, 0.0) + _EPS_POWER)
            for local_i in range(end - start):
                resized = zoom(reg_db[local_i], (zoom_h, zoom_w), order=1)
                if resized.shape != (out_h, out_w):
                    canvas = np.empty((out_h, out_w), dtype=np.float32)
                    mh = min(out_h, resized.shape[0])
                    mw = min(out_w, resized.shape[1])
                    canvas[:mh, :mw] = resized[:mh, :mw]
                    if mh < out_h:
                        canvas[mh:, :] = canvas[mh - 1 : mh, :]
                    if mw < out_w:
                        canvas[:, mw:] = canvas[:, mw - 1 : mw]
                    specs[start + local_i, r_idx] = canvas
                else:
                    specs[start + local_i, r_idx] = resized.astype(np.float32)

    assert freqs_hz is not None
    return specs, freqs_hz
