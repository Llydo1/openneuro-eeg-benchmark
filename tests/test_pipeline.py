"""Unit tests for openneuro-eeg-benchmark (synthetic data strictly confined to tests/)."""

from __future__ import annotations

import json
from pathlib import Path

import mne
import numpy as np
import pytest

from openneuro_eeg_benchmark.data.bids_loader import (
    CANONICAL_19_CHANNELS,
    harmonize_raw_channels,
    normalize_channel_name,
    read_tsv_records,
)
from openneuro_eeg_benchmark.data.downloader import (
    download_openneuro_dataset,
    is_allowed_eeg_key,
)
from openneuro_eeg_benchmark.eval.metrics import (
    paired_bootstrap_ci,
    run_calibration_audit,
    run_ood_audit_suite,
)
from openneuro_eeg_benchmark.features.preprocess import (
    extract_log_bandpower,
    extract_log_cov_tangent,
    extract_raw_volt_spatial_energies,
    extract_spectrograms,
    preprocess_and_epoch,
)
from openneuro_eeg_benchmark.models.baselines import (
    fit_predict_eegnet_torch,
    fit_predict_logreg,
    fit_predict_spec_cnn_with_gradcam,
)
from openneuro_eeg_benchmark.splits.protocols import (
    audit_cv_protocol,
    audit_temporal_protocol,
    make_random_epoch_cv,
    make_subject_group_cv,
    make_within_subject_temporal_split,
)


def _make_synthetic_raw(
    *,
    sfreq: float = 256.0,
    duration_sec: float = 20.0,
    ch_names: list[str] | None = None,
    seed: int = 0,
    alpha_amp_v: float = 20e-6,
    freq_hz: float = 10.0,
    add_artifact_sec: float | None = None,
) -> mne.io.RawArray:
    rng = np.random.default_rng(seed)
    names = ch_names if ch_names is not None else list(CANONICAL_19_CHANNELS)
    n_times = int(sfreq * duration_sec)
    t = np.arange(n_times, dtype=np.float64) / sfreq
    sig = alpha_amp_v * np.sin(2.0 * np.pi * freq_hz * t)[None, :]
    noise = 5e-6 * rng.standard_normal((len(names), n_times))
    data_v = sig + noise
    if add_artifact_sec is not None:
        idx = int(add_artifact_sec * sfreq)
        data_v[0, idx : idx + int(0.1 * sfreq)] = 600e-6  # > 250 uV peak-to-peak
    info = mne.create_info(ch_names=names, sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(data_v, info, verbose="ERROR")


def test_normalize_channel_name_and_harmonize() -> None:
    assert normalize_channel_name("FP1") == "Fp1"
    assert normalize_channel_name("fp2") == "Fp2"
    assert normalize_channel_name("fz") == "Fz"
    assert normalize_channel_name("T3") == "T7"
    assert normalize_channel_name("t4") == "T8"
    assert normalize_channel_name("T5") == "P7"
    assert normalize_channel_name("T6") == "P8"
    assert normalize_channel_name("EEG Fp1") == "Fp1"
    assert normalize_channel_name("Cz") == "Cz"

    # Build raw with legacy names, uppercase FP1, and extra non-canonical channel in shuffled order.
    shuffled = [
        "AF7",
        "FP1",
        "Fp2",
        "Pz",
        "T3",
        "T4",
        "T5",
        "T6",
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
        "Fz",
        "Cz",
    ]
    raw = _make_synthetic_raw(duration_sec=2.0, ch_names=shuffled)
    harmonized = harmonize_raw_channels(raw)
    assert harmonized.ch_names == list(CANONICAL_19_CHANNELS)


def test_downloader_blocks_mri_and_writes_manifest(tmp_path: Path) -> None:
    fake_keys = [
        {"key": "ds006110/dataset_description.json", "size": 100},
        {"key": "ds006110/participants.tsv", "size": 50},
        {"key": "ds006110/sub-01/ses-01/anat/sub-01_T1w.nii.gz", "size": 50_000_000},
        {"key": "ds006110/sub-01/ses-01/func/sub-01_bold.nii.gz", "size": 80_000_000},
        {"key": "ds006110/sub-01/ses-01/dwi/sub-01_dwi.nii.gz", "size": 40_000_000},
        {"key": "ds006110/sub-01/ses-01/fmap/sub-01_phasediff.nii.gz", "size": 5_000_000},
        {"key": "ds006110/sub-01/ses-01/perf/sub-01_asl.nii.gz", "size": 5_000_000},
        {"key": "ds006110/sub-01/ses-01/meg/sub-01_meg.fif", "size": 5_000_000},
        {"key": "ds006110/sub-01/ses-01/eeg/sub-01_ses-01_task-rest_eeg.vhdr", "size": 200},
        {"key": "ds006110/sub-01/ses-01/eeg/sub-01_ses-01_task-video_eeg.vhdr", "size": 200},
        {"key": "ds006110/sub-02/ses-01/eeg/sub-02_ses-01_task-rest_eeg.vhdr", "size": 200},
    ]

    assert not is_allowed_eeg_key("sub-01/ses-01/anat/sub-01_T1w.nii.gz", eeg_only=True)
    assert not is_allowed_eeg_key("sub-01/ses-01/func/sub-01_bold.nii.gz", eeg_only=True)
    assert not is_allowed_eeg_key("sub-01/ses-01/dwi/sub-01_dwi.nii.gz", eeg_only=True)
    assert not is_allowed_eeg_key("sub-01/ses-01/fmap/sub-01_fmap.nii.gz", eeg_only=True)
    assert not is_allowed_eeg_key("sub-01/ses-01/perf/sub-01_asl.nii.gz", eeg_only=True)
    assert not is_allowed_eeg_key("sub-01/ses-01/meg/sub-01_meg.fif", eeg_only=True)
    assert is_allowed_eeg_key("sub-01/ses-01/eeg/sub-01_task-rest_eeg.vhdr", eeg_only=True)

    def fake_fetch(_key: str, dest: Path) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = b"eeg-bytes"
        dest.write_bytes(payload)
        return len(payload)

    manifest_path = tmp_path / "manifest.json"
    manifest = download_openneuro_dataset(
        "ds006110",
        tmp_path / "out",
        eeg_only=True,
        max_subjects=1,
        task_filter=["rest"],
        manifest_path=manifest_path,
        s3_lister=lambda _prefix: fake_keys,
        file_fetcher=fake_fetch,
    )
    rel_paths = [f["rel_path"] for f in manifest["files"]]
    assert "sub-01/ses-01/eeg/sub-01_ses-01_task-rest_eeg.vhdr" in rel_paths
    assert all("/anat/" not in p and "/func/" not in p and "/dwi/" not in p for p in rel_paths)
    assert all("sub-02" not in p for p in rel_paths)
    assert all("task-video" not in p for p in rel_paths)
    assert manifest["files"][0]["sha256"] is not None
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["data_source"] == (
        "REAL_OPENNEURO:ds006110"
    )

    dry = download_openneuro_dataset(
        "ds006110",
        tmp_path / "dry",
        eeg_only=True,
        dry_run=True,
        s3_lister=lambda _prefix: fake_keys,
        file_fetcher=fake_fetch,
    )
    assert dry["dry_run"] is True
    assert not (tmp_path / "dry").exists()


def test_read_tsv_records_utf8_bom(tmp_path: Path) -> None:
    tsv = tmp_path / "events.tsv"
    tsv.write_text("onset\tduration\ttrial_type\n0.0\t1.0\tResting_state\n", encoding="utf-8-sig")
    rows = read_tsv_records(tsv)
    assert rows == [{"onset": "0.0", "duration": "1.0", "trial_type": "Resting_state"}]


def test_preprocess_mne_to_eeg_leakguard_and_ptp_reject() -> None:
    raw = _make_synthetic_raw(sfreq=256.0, duration_sec=20.0, add_artifact_sec=3.0)
    ep = preprocess_and_epoch(
        raw,
        l_freq=1.0,
        h_freq=45.0,
        notch_freq=50.0,
        apply_car=True,
        target_sfreq=128.0,
        epoch_sec=4.0,
        overlap_sec=2.0,
        reject_ptp_uv=250.0,
        metadata_base={
            "subject": "sub-01",
            "session": "ses-01",
            "block": "task-rest",
            "label": 1,
        },
    )
    assert ep is not None
    assert ep.sfreq == pytest.approx(128.0)
    assert ep.data_v.shape[1] == 19
    assert ep.data_v.shape[2] == 512
    assert ep.n_rejected_ptp >= 1
    assert ep.leakguard_payload["starts"].shape == ep.ends.shape
    assert np.all(ep.ends > ep.starts)
    assert np.all(ep.labels == 1)
    assert np.all(ep.subjects == "sub-01")
    assert np.all(np.isfinite(ep.data_v))


def test_feature_extractors_scale_invariance_and_bands() -> None:
    rng = np.random.default_rng(7)
    epochs_v = 15e-6 * rng.standard_normal((8, 19, 512))
    scale = 1e6  # Volts -> microvolts

    bp_45 = extract_log_bandpower(epochs_v, sfreq=128.0, h_freq=45.0)
    bp_30 = extract_log_bandpower(epochs_v, sfreq=128.0, h_freq=30.0)
    assert bp_45.shape == (8, 2 * 5 * 19)  # 5 bands x (abs + rel)
    assert bp_30.shape == (8, 2 * 4 * 19)  # 4 bands (no gamma) x (abs + rel)
    assert np.all(np.isfinite(bp_45))

    bp_uv = extract_log_bandpower(epochs_v * scale, sfreq=128.0, h_freq=45.0)
    n_half = bp_45.shape[1] // 2
    # Relative bandpower is strictly scale-invariant; log-abs shifts by 2*log(scale).
    np.testing.assert_allclose(bp_45[:, n_half:], bp_uv[:, n_half:], atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(
        bp_uv[:, :n_half] - bp_45[:, :n_half],
        2.0 * np.log(scale),
        atol=1e-5,
        rtol=1e-5,
    )

    # Log-covariance tangent space is strictly scale-invariant (Volt vs uV).
    cov_v = extract_log_cov_tangent(epochs_v)
    cov_uv = extract_log_cov_tangent(epochs_v * scale)
    assert cov_v.shape == (8, 19 * 20 // 2)
    assert np.all(np.isfinite(cov_v))
    np.testing.assert_allclose(cov_v, cov_uv, atol=1e-8, rtol=1e-6)

    raw_e = extract_raw_volt_spatial_energies(epochs_v, sfreq=128.0, h_freq=45.0)
    assert raw_e.shape == (8, 5 * 19)
    assert np.all(raw_e >= 0.0)

    specs, freqs_hz = extract_spectrograms(epochs_v, sfreq=128.0, h_freq=45.0, out_shape=(32, 32))
    assert specs.shape == (8, 3, 32, 32)
    assert specs.dtype == np.float32
    assert np.all(np.isfinite(specs))
    assert freqs_hz.shape == (32,)
    assert freqs_hz[0] >= 1.0
    assert freqs_hz[-1] <= 45.0


def test_split_protocols_and_eeg_leakguard_audits() -> None:
    subjects = np.array([f"sub-{i:02d}" for i in range(10) for _ in range(6)])
    labels = np.array([i % 2 for i in range(10) for _ in range(6)], dtype=np.int64)
    starts = np.tile(np.arange(6, dtype=np.float64) * 2.0, 10)
    ends = starts + 4.0

    rand_folds = make_random_epoch_cv(len(labels), labels, n_splits=5, seed=42)
    rand_audit = audit_cv_protocol(
        rand_folds, subjects=subjects, labels=labels, starts=starts, ends=ends, groups=subjects
    )
    assert rand_audit["exit_code"] == 2
    assert len(rand_audit["subject_overlaps"]) > 0

    grp_folds = make_subject_group_cv(subjects, labels, n_splits=5, seed=42)
    grp_audit = audit_cv_protocol(
        grp_folds, subjects=subjects, labels=labels, starts=starts, ends=ends, groups=subjects
    )
    assert grp_audit["exit_code"] == 0
    assert grp_audit["subject_overlaps"] == {}

    temp_splits = make_within_subject_temporal_split(starts, subjects, train_frac=0.6)
    temp_audit = audit_temporal_protocol(
        starts, ends, temp_splits, subjects, guard_bands=(0.0, 2.0, 5.0)
    )
    assert len(temp_audit["guard_band_curve"]) == 3
    assert temp_audit["cross_split_interval_overlaps"] > 0


def test_models_zero_scaler_leakage_and_gradcam_smoke() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.standard_normal((24, 10))
    y_tr = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    X_tr[y_tr == 1] += 2.0
    X_va = rng.standard_normal((8, 10))
    X_te_a = rng.standard_normal((8, 10))
    X_te_b = X_te_a + 1000.0  # Extreme distribution shift on test must NOT affect train scaler!

    out_a = fit_predict_logreg(X_tr, y_tr, X_va, X_te_a, seed=42)
    out_b = fit_predict_logreg(X_tr, y_tr, X_va, X_te_b, seed=42)
    np.testing.assert_allclose(out_a["scaler_mean"], out_b["scaler_mean"], atol=0.0)
    np.testing.assert_allclose(out_a["scaler_scale"], out_b["scaler_scale"], atol=0.0)
    np.testing.assert_allclose(out_a["train_embeddings"], out_b["train_embeddings"], atol=0.0)

    # CompactEEGNet smoke
    ep_tr = rng.standard_normal((16, 19, 128)) * 1e-5
    ep_tr[8:] += 2e-5
    ep_y = np.array([0] * 8 + [1] * 8, dtype=np.int64)
    ep_va = rng.standard_normal((4, 19, 128)) * 1e-5
    ep_yva = np.array([0, 0, 1, 1], dtype=np.int64)
    ep_te = rng.standard_normal((4, 19, 128)) * 1e-5
    eeg_out = fit_predict_eegnet_torch(
        ep_tr, ep_y, ep_va, ep_yva, ep_te, n_classes=2, seed=42, max_epochs=2, batch_size=8
    )
    assert eeg_out["logits"].shape == (4, 2)
    assert np.all(np.isfinite(eeg_out["probs"]))

    # SpectrogramCNN + Grad-CAM smoke
    sp_tr = rng.standard_normal((12, 3, 32, 32)).astype(np.float32)
    sp_tr[6:, :, :16, :] += 2.0
    sp_y = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    sp_va = rng.standard_normal((4, 3, 32, 32)).astype(np.float32)
    sp_yva = np.array([0, 0, 1, 1], dtype=np.int64)
    sp_te = rng.standard_normal((4, 3, 32, 32)).astype(np.float32)
    freqs_hz = np.linspace(1.0, 45.0, 32)
    spec_out = fit_predict_spec_cnn_with_gradcam(
        sp_tr, sp_y, sp_va, sp_yva, sp_te, 2, freqs_hz, seed=42, max_epochs=2, batch_size=6
    )
    assert spec_out["logits"].shape == (4, 2)
    gc = spec_out["gradcam"]
    assert gc["n_samples_evaluated"] == 4
    if gc["n_samples_with_salience"] > 0:
        total = gc["physio_1_30hz_frac"] + gc["emg_30_45hz_frac"] + gc["other_frac"]
        assert total == pytest.approx(1.0, abs=1e-5)


def test_metrics_calibration_and_ood_suite() -> None:
    ci = paired_bootstrap_ci([0.9, 0.85, 0.88], [0.7, 0.65, 0.68], n_boot=500, seed=42)
    assert ci["mean_diff"] == pytest.approx(0.2, abs=1e-6)
    assert ci["ci_low"] <= ci["mean_diff"] <= ci["ci_high"]

    rng = np.random.default_rng(123)
    y_val = np.array([0, 0, 1, 1, 0, 1])
    s_val = np.array(["v1", "v1", "v2", "v2", "v3", "v3"])
    l_val = np.column_stack([-2.0 * (y_val - 0.5), 2.0 * (y_val - 0.5)])
    y_te = np.array([0, 0, 1, 1, 0, 1])
    s_te = np.array(["t1", "t1", "t2", "t2", "t3", "t3"])
    l_te = np.column_stack([-2.0 * (y_te - 0.5), 2.0 * (y_te - 0.5)])
    cal = run_calibration_audit(
        y_te, l_te, s_te, val_logits=l_val, val_y_true=y_val, val_subjects=s_val
    )
    assert cal["pooled_ece"] >= 0.0
    assert cal["subject_macro_brier"] is not None
    assert cal["subject_macro_nll"] is not None

    X_tr = rng.standard_normal((40, 6))
    y_tr = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    X_id = rng.standard_normal((15, 6))
    X_ood = rng.standard_normal((15, 6)) + 5.0
    ood = run_ood_audit_suite(
        X_tr,
        y_tr,
        X_id,
        X_ood,
        id_logits=rng.standard_normal((15, 2)),
        ood_logits=rng.standard_normal((15, 2)),
    )
    assert set(ood.keys()) == {"mahalanobis_ledoit_wolf", "knn_l2", "knn_cosine", "msp"}
    assert ood["mahalanobis_ledoit_wolf"]["auroc"] > 0.9
