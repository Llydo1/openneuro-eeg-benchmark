"""Zero-phase FIR preprocessing, MNE->eeg-leakguard epoching, and per-epoch features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mne
import numpy as np
import pandas as pd
from eeg_leakguard import from_mne_epochs
from scipy.ndimage import zoom
from scipy.signal import stft, welch

from openneuro_eeg_benchmark.data.bids_loader import CANONICAL_19_CHANNELS, LoadedCohort

CANONICAL_BANDS: tuple[tuple[str, float, float], ...] = (
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 45.0),
)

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


def active_bands(h_freq: float) -> tuple[tuple[str, float, float], ...]:
    """Return canonical EEG bands strictly compatible with the low-pass cutoff ``h_freq``."""
    return tuple(
        (name, lo, hi)
        for name, lo, hi in CANONICAL_BANDS
        if name != "gamma" or h_freq > 32.0
    )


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
    max_epochs_per_recording: int | None = None,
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

    sfreq = float(raw_work.info["sfreq"])
    duration_sec = raw_work.n_times / sfreq
    if duration_sec < epoch_sec:
        return None

    epochs = mne.make_fixed_length_epochs(
        raw_work,
        duration=float(epoch_sec),
        overlap=float(overlap_sec),
        preload=True,
        verbose="ERROR",
    )
    n_total = len(epochs)
    if n_total == 0:
        return None

    # Enforce integer label on epochs.events[:, 2] before metadata extraction.
    meta_dict = dict(metadata_base) if metadata_base is not None else {}
    label_val = int(meta_dict.get("label", 0))
    epochs.events[:, 2] = label_val

    n_rejected = 0
    if reject_ptp_uv is not None and reject_ptp_uv > 0.0:
        # MNE stores EEG signals internally in Volts -> convert uV threshold to V.
        threshold_v = float(reject_ptp_uv) * 1e-6
        data_all = epochs.get_data()
        ptp_max = np.ptp(data_all, axis=-1).max(axis=1)
        bad_idx = np.flatnonzero(ptp_max > threshold_v).tolist()
        if bad_idx:
            n_rejected = len(bad_idx)
            epochs.drop(bad_idx, reason="PTP", verbose="ERROR")

    if len(epochs) == 0:
        return None

    if max_epochs_per_recording is not None and len(epochs) > max_epochs_per_recording:
        epochs = epochs[: int(max_epochs_per_recording)]

    n_kept = len(epochs)
    event_starts = epochs.events[:, 0].astype(np.float64) / sfreq + float(epochs.tmin)
    event_ends = epochs.events[:, 0].astype(np.float64) / sfreq + float(epochs.tmax)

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
        starts=np.ascontiguousarray(payload["starts"], dtype=np.float64),
        ends=np.ascontiguousarray(payload["ends"], dtype=np.float64),
        timestamps=np.ascontiguousarray(payload["timestamps"], dtype=np.float64),
        labels=labels,
        subjects=subjects,
        sessions=sessions,
        blocks=blocks,
        leakguard_payload=payload,
        n_total_epochs=n_total,
        n_rejected_ptp=n_rejected,
    )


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

    n_total_epochs = 0
    n_rejected_ptp = 0
    n_recordings_kept = 0
    n_recordings_dropped = 0

    for rec in cohort.recordings:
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
            max_epochs_per_recording=max_epochs_per_recording,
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
        data_parts.append(ep.data_v)
        starts_parts.append(ep.starts)
        ends_parts.append(ep.ends)
        ts_parts.append(ep.timestamps)
        y_parts.append(ep.labels)
        subj_parts.append(ep.subjects)
        ses_parts.append(ep.sessions)
        block_parts.append(ep.blocks)
        rec_group = np.full(ep.data_v.shape[0], f"{rec.subject}__{rec.block}", dtype=object)
        group_parts.append(rec_group.astype(str))

    if not data_parts:
        raise RuntimeError(f"No valid epochs extracted for dataset {cohort.dataset_id!r}.")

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
            "n_channels": len(CANONICAL_19_CHANNELS),
        },
    )


def extract_log_bandpower(
    epochs_v: np.ndarray,
    sfreq: float = 128.0,
    h_freq: float = 45.0,
) -> np.ndarray:
    """Extract strictly per-epoch log absolute + relative Welch bandpower (float64)."""
    arr = np.asarray(epochs_v, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected epochs shape (N, C, T), got {arr.shape}.")
    n_samples = arr.shape[2]
    nperseg = max(8, min(n_samples, int(round(sfreq * 2.0))))
    freqs, psd = welch(arr, fs=float(sfreq), nperseg=nperseg, axis=-1)

    bands = active_bands(h_freq)
    f_hi_total = min(float(h_freq), float(sfreq) * 0.5)
    total_mask = (freqs >= 1.0) & (freqs <= f_hi_total)
    total_pow = _trapezoid(psd[:, :, total_mask], freqs[total_mask], axis=-1)

    abs_feats: list[np.ndarray] = []
    rel_feats: list[np.ndarray] = []
    for _name, f_lo, f_hi in bands:
        hi = min(f_hi, f_hi_total)
        mask = (freqs >= f_lo) & (freqs <= hi)
        if not np.any(mask):
            idx = int(np.argmin(np.abs(freqs - 0.5 * (f_lo + hi))))
            bp = psd[:, :, idx]
        else:
            bp = _trapezoid(psd[:, :, mask], freqs[mask], axis=-1)
        abs_feats.append(np.log(np.maximum(bp, 0.0) + _EPS_POWER))
        rel_feats.append(np.maximum(bp, 0.0) / (np.maximum(total_pow, 0.0) + _EPS_POWER))

    feats = np.concatenate(abs_feats + rel_feats, axis=1)
    return np.ascontiguousarray(feats, dtype=np.float64)


def extract_raw_volt_spatial_energies(
    epochs_v: np.ndarray,
    sfreq: float = 128.0,
    h_freq: float = 45.0,
) -> np.ndarray:
    """Extract unnormalized per-epoch band energies in Volt^2 for Volt-scale OOD audits."""
    arr = np.asarray(epochs_v, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected epochs shape (N, C, T), got {arr.shape}.")
    nperseg = max(8, min(arr.shape[2], int(round(sfreq * 2.0))))
    freqs, psd = welch(arr, fs=float(sfreq), nperseg=nperseg, axis=-1)
    f_hi_total = min(float(h_freq), float(sfreq) * 0.5)

    band_feats: list[np.ndarray] = []
    for _name, f_lo, f_hi in active_bands(h_freq):
        hi = min(f_hi, f_hi_total)
        mask = (freqs >= f_lo) & (freqs <= hi)
        if not np.any(mask):
            idx = int(np.argmin(np.abs(freqs - 0.5 * (f_lo + hi))))
            bp = psd[:, :, idx]
        else:
            bp = _trapezoid(psd[:, :, mask], freqs[mask], axis=-1)
        band_feats.append(np.maximum(bp, 0.0))

    return np.ascontiguousarray(np.concatenate(band_feats, axis=1), dtype=np.float64)


def extract_log_cov_tangent(
    epochs_v: np.ndarray,
    reg_eps: float = 1e-5,
) -> np.ndarray:
    """Compute scale-invariant regularized log-covariance upper triangle features per epoch.

    For each epoch ``X_i`` of shape ``(C, T)``, computes
    ``C_i = (1 / T) X_i X_i^T`` normalized by ``tr(C_i)`` plus
    ``(reg_eps / C) * I``, then returns the upper triangle of ``logm(C_i)``
    via symmetric eigendecomposition.
    """
    arr = np.asarray(epochs_v, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected epochs shape (N, C, T), got {arr.shape}.")
    n_epochs, n_ch, n_time = arr.shape
    tri_idx = np.triu_indices(n_ch)
    n_feat = n_ch * (n_ch + 1) // 2
    out = np.empty((n_epochs, n_feat), dtype=np.float64)
    eye = np.eye(n_ch, dtype=np.float64)

    for i in range(n_epochs):
        x = arr[i]
        x = x - x.mean(axis=1, keepdims=True)
        cov = (x @ x.T) / max(n_time, 1)
        tr = float(np.trace(cov))
        cov_norm = cov / tr if tr > 0.0 and np.isfinite(tr) else np.zeros_like(cov)
        cov_reg = cov_norm + (float(reg_eps) / n_ch) * eye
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

    freqs, _times, zxx = stft(arr, fs=float(sfreq), nperseg=nperseg, noverlap=noverlap, axis=-1)
    freq_mask = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(freq_mask):
        freq_mask = np.ones_like(freqs, dtype=bool)
    f_sel = freqs[freq_mask]
    power = (np.abs(zxx[:, :, freq_mask, :]) ** 2).astype(np.float64)

    out_h, out_w = int(out_shape[0]), int(out_shape[1])
    specs = np.empty((n_epochs, 3, out_h, out_w), dtype=np.float32)

    zoom_h = out_h / max(power.shape[2], 1)
    zoom_w = out_w / max(power.shape[3], 1)

    for r_idx, ch_idxs in enumerate(regions):
        reg_pow = power[:, list(ch_idxs), :, :].mean(axis=1)
        reg_db = 10.0 * np.log10(np.maximum(reg_pow, 0.0) + _EPS_POWER)
        for i in range(n_epochs):
            resized = zoom(reg_db[i], (zoom_h, zoom_w), order=1)
            # Guard against off-by-one rounding from zoom.
            if resized.shape != (out_h, out_w):
                canvas = np.empty((out_h, out_w), dtype=np.float32)
                mh = min(out_h, resized.shape[0])
                mw = min(out_w, resized.shape[1])
                canvas[:mh, :mw] = resized[:mh, :mw]
                if mh < out_h:
                    canvas[mh:, :] = canvas[mh - 1 : mh, :]
                if mw < out_w:
                    canvas[:, mw:] = canvas[:, mw - 1 : mw]
                specs[i, r_idx] = canvas
            else:
                specs[i, r_idx] = resized.astype(np.float32)

    freqs_hz = np.linspace(float(f_sel[0]), float(f_sel[-1]), out_h, dtype=np.float64)
    return specs, freqs_hz
