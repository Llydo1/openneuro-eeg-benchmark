"""Unit tests for openneuro-eeg-benchmark (synthetic data strictly confined to tests/)."""

from __future__ import annotations

import json
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import mne
import numpy as np
import pytest

from openneuro_eeg_benchmark.cli import build_parser
from openneuro_eeg_benchmark.data.bids_loader import (
    CANONICAL_19_CHANNELS,
    LoadedCohort,
    LoadedRecording,
    _extract_participant_meta,
    harmonize_raw_channels,
    load_bids_dataset,
    normalize_channel_name,
    parse_ds006110_task_intervals,
    read_dataset_description,
    read_tsv_records,
)
from openneuro_eeg_benchmark.data.downloader import (
    download_openneuro_dataset,
    is_allowed_eeg_key,
)
from openneuro_eeg_benchmark.eval import runner as runner_mod
from openneuro_eeg_benchmark.eval.metrics import (
    paired_bootstrap_ci,
    run_calibration_audit,
    run_ood_audit_suite,
    subject_cluster_paired_bootstrap_ci,
)
from openneuro_eeg_benchmark.eval.parallel import (
    resolve_fold_workers,
    run_torch_folds_parallel,
    subset_ds004504_ad_vs_cn,
)
from openneuro_eeg_benchmark.eval.runner import (
    _evaluate_cv_model,
    _run_cognitive_context_same_hw_ood,
    run_ds004504_benchmark,
)
from openneuro_eeg_benchmark.features.preprocess import (
    EpochedCohort,
    extract_emg_only_bandpower,
    extract_log_bandpower,
    extract_log_cov_tangent,
    extract_raw_volt_spatial_energies,
    extract_spectrograms,
    filter_and_epoch_temporal_split,
    helmert_car_basis,
    preprocess_and_epoch,
)
from openneuro_eeg_benchmark.models.baselines import (
    _chunked_channel_mean_std,
    _normalize_to_float32,
    fit_predict_eegnet_torch,
    fit_predict_logreg,
    fit_predict_spec_cnn_with_occlusion,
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


def test_ds001787_stub_removed_and_metadata_dynamic(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError):
        load_bids_dataset("ds001787", tmp_path)

    ds_dir = tmp_path / "ds004504"
    ds_dir.mkdir(parents=True)
    (ds_dir / "dataset_description.json").write_text(
        json.dumps(
            {
                "DatasetDOI": "doi:10.18112/openneuro.ds004504.v1.0.9",
                "HowToAcknowledge": "Cite 10.3390/data8060095",
            }
        ),
        encoding="utf-8",
    )
    desc = read_dataset_description(ds_dir)
    assert desc["DatasetDOI"] == "doi:10.18112/openneuro.ds004504.v1.0.9"
    assert desc["HowToAcknowledge"] == "Cite 10.3390/data8060095"

    meta = _extract_participant_meta(
        "ds003969",
        {
            "group": "htr",
            "age": "42",
            "gender": "F",
            "first_session": "thought",
            "years_of_practice": "12",
            "notes": "clean",
        },
    )
    assert meta["first_session"] == "thinking"
    assert meta["group"] == "htr"
    assert meta["years_of_practice"] == "12"


def test_ds006110_event_task_slicing_and_usb_exclusion() -> None:
    rows = [
        {"onset": "0.0", "trial_type": "New Segment/"},
        {"onset": "0.0", "trial_type": "Comment/actiCAP Data On"},
        # Aborted/stray markers before real task starts
        {"onset": "50.0", "trial_type": "Resting_state/R  1"},
        {"onset": "51.0", "trial_type": "Guided_meditation/G  1"},
        # Clean Video with USB disconnect inside (±5s -> exclude [175, 185])
        {"onset": "100.0", "trial_type": "Video/V  1"},
        {"onset": "180.0", "trial_type": "Comment/ControlBox is not connected via USB"},
        {"onset": "180.04", "trial_type": "Comment/actiCAP USB Power On"},
        {"onset": "400.0", "trial_type": "Video/V  1"},
        # Clean Resting_state preceded by New Segment/ margin [405, 415]
        {"onset": "410.0", "trial_type": "New Segment/"},
        {"onset": "412.0", "trial_type": "Resting_state/R  1"},
        {"onset": "712.0", "trial_type": "Resting_state/R  1"},
        # Clean First_music
        {"onset": "720.0", "trial_type": "First_music/F  1"},
        {"onset": "1052.0", "trial_type": "First_music/F  1"},
        # Unpaired trailing marker
        {"onset": "1100.0", "trial_type": "Guided_meditation/G  1"},
    ]
    intervals, qc = parse_ds006110_task_intervals(
        rows,
        recording_duration_sec=1200.0,
        interruption_margin_sec=5.0,
        min_segment_sec=8.0,
    )
    assert qc["pre_task_lead_in_sec"] == pytest.approx(50.0)
    assert qc["n_usb_disconnects"] == 1
    assert qc["n_new_segments"] == 2
    assert qc["n_rejected_markers"] == 3  # 2 aborted + 1 trailing unpaired

    video_segs = [iv for iv in intervals if iv["task"] == "video"]
    assert len(video_segs) == 2
    assert video_segs[0]["start_sec"] == pytest.approx(100.0)
    assert video_segs[0]["end_sec"] == pytest.approx(175.0)
    assert video_segs[1]["start_sec"] == pytest.approx(185.0)
    assert video_segs[1]["end_sec"] == pytest.approx(400.0)

    rest_segs = [iv for iv in intervals if iv["task"] == "resting_state"]
    assert len(rest_segs) == 1
    assert rest_segs[0]["start_sec"] == pytest.approx(415.0)  # Trimmed by New Segment + 5s!
    assert rest_segs[0]["end_sec"] == pytest.approx(712.0)

    music_segs = [iv for iv in intervals if iv["task"] == "first_music"]
    assert len(music_segs) == 1
    assert music_segs[0]["task_id"] == 2
    assert music_segs[0]["duration_sec"] == pytest.approx(332.0)


def test_ds006110_restart_lead_in_and_stray_marker_recovery() -> None:
    # Real pattern from sub-PC006_ses-01: aborted Video lead-in across USB disconnect
    # followed by the intact 300.054 s Video block.
    pc006_rows = [
        {"onset": "0.0", "trial_type": "New Segment/"},
        {"onset": "34.928", "trial_type": "Video/V  1"},
        {"onset": "88.48", "trial_type": "Comment/ControlBox is not connected via USB"},
        {"onset": "88.52", "trial_type": "Comment/actiCAP USB Power On"},
        {"onset": "213.446", "trial_type": "Video/V  1"},
        {"onset": "513.5", "trial_type": "Video/V  1"},
        {"onset": "597.652", "trial_type": "Resting_state/R  1"},
        {"onset": "897.638", "trial_type": "Resting_state/R  1"},
    ]
    ivs6, qc6 = parse_ds006110_task_intervals(pc006_rows, recording_duration_sec=1000.0)
    vid6 = [iv for iv in ivs6 if iv["task"] == "video"]
    assert len(vid6) == 1
    assert vid6[0]["start_sec"] == pytest.approx(213.446)
    assert vid6[0]["end_sec"] == pytest.approx(513.5)
    assert vid6[0]["duration_sec"] == pytest.approx(300.054)
    assert any(m["reason"] == "aborted_restart_lead_in" for m in qc6["rejected_markers"])

    # Real pattern from sub-PC001_ses-01: stray Guided_meditation marker 1.15 s after
    # Resting_state (aborted 69.14 s interleaved span -> MUST be rejected, never paired!).
    pc001_rows = [
        {"onset": "0.0", "trial_type": "New Segment/"},
        {"onset": "297.8", "trial_type": "Resting_state/R  1"},
        {"onset": "298.95", "trial_type": "Guided_meditation/G  1"},
        {"onset": "366.936", "trial_type": "Resting_state/R  1"},
        {"onset": "368.286", "trial_type": "Guided_meditation/G  1"},
        {"onset": "668.304", "trial_type": "Guided_meditation/G  1"},
    ]
    ivs1, qc1 = parse_ds006110_task_intervals(pc001_rows, recording_duration_sec=700.0)
    rest1 = [iv for iv in ivs1 if iv["task"] == "resting_state"]
    med1 = [iv for iv in ivs1 if iv["task"] == "guided_meditation"]
    assert len(rest1) == 0
    assert len(med1) == 1
    assert med1[0]["start_sec"] == pytest.approx(368.286)
    assert med1[0]["end_sec"] == pytest.approx(668.304)
    assert any(
        m["onset_sec"] == pytest.approx(297.8) and m["reason"] == "interleaved_aborted_transition"
        for m in qc1["rejected_markers"]
    )
    assert any(
        m["onset_sec"] == pytest.approx(298.95) and m["reason"] == "aborted_restart_lead_in"
        for m in qc1["rejected_markers"]
    )
    # Non-overlapping chronological invariant on all returned intervals.
    for iv_a, iv_b in zip(ivs1, ivs1[1:], strict=False):
        assert iv_b["start_sec"] >= iv_a["end_sec"]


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
    assert ep.kept_mask.dtype == bool
    assert int(np.count_nonzero(ep.kept_mask)) == ep.data_v.shape[0]
    assert np.all(ep.ends > ep.starts)
    assert np.all(ep.labels == 1)
    assert np.all(ep.subjects == "sub-01")
    assert np.all(np.isfinite(ep.data_v))


def test_separate_segment_temporal_filtering_zero_boundary_leakage() -> None:
    raw_a = _make_synthetic_raw(sfreq=128.0, duration_sec=24.0, seed=11)
    data_b = raw_a.get_data().copy()
    cut_sample = int(raw_a.n_times * 0.6)
    # Inject a huge non-common-mode impulse immediately AFTER the 60/40 cut boundary in raw_b.
    data_b[0, cut_sample + 2 : cut_sample + 20] += 500e-6
    raw_b = mne.io.RawArray(data_b, raw_a.info.copy(), verbose="ERROR")

    tr_a, te_a = filter_and_epoch_temporal_split(
        raw_a, train_frac=0.6, reject_ptp_uv=None, target_sfreq=128.0
    )
    tr_b, te_b = filter_and_epoch_temporal_split(
        raw_b, train_frac=0.6, reject_ptp_uv=None, target_sfreq=128.0
    )
    assert tr_a is not None and te_a is not None and tr_b is not None and te_b is not None
    # Train segment MUST be bit-for-bit identical despite massive change in future test segment!
    np.testing.assert_allclose(tr_a.data_v, tr_b.data_v, atol=0.0, rtol=0.0)
    assert np.max(np.abs(te_a.data_v - te_b.data_v)) > 1e-6
    cut_sec = float(raw_a.n_times / 128.0 * 0.6)
    assert float(te_a.starts[0]) == pytest.approx(cut_sec, abs=1e-6)
    gap_sec = float(te_a.starts.min() - tr_a.ends.max())
    assert 0.0 <= gap_sec < 4.0

    # Verify crop + resample (1024 Hz -> 128 Hz, matching ds003969) does not double-offset.
    raw_hi = _make_synthetic_raw(sfreq=1024.0, duration_sec=40.0, seed=19)
    tr_hi, te_hi = filter_and_epoch_temporal_split(
        raw_hi, train_frac=0.6, reject_ptp_uv=None, target_sfreq=128.0
    )
    assert tr_hi is not None and te_hi is not None
    cut_hi = 40.0 * 0.6
    assert float(te_hi.starts.min()) == pytest.approx(cut_hi, abs=1e-2)
    assert 0.0 <= float(te_hi.starts.min() - tr_hi.ends.max()) < 4.0

    # Verify cropped interval + epoch_offset_sec (matching ds006110) does not double-offset.
    raw_crop = raw_a.copy().crop(tmin=10.0, tmax=20.0, include_tmax=False)
    ep_crop = preprocess_and_epoch(
        raw_crop,
        reject_ptp_uv=None,
        target_sfreq=128.0,
        epoch_offset_sec=10.0,
    )
    assert ep_crop is not None
    assert float(ep_crop.starts[0]) == pytest.approx(10.0, abs=1e-6)


def test_helmert_log_cov_full_rank_spd_and_bandpower() -> None:
    h = helmert_car_basis(19)
    assert h.shape == (18, 19)
    np.testing.assert_allclose(h @ np.ones(19), np.zeros(18), atol=1e-12)
    np.testing.assert_allclose(h @ h.T, np.eye(18), atol=1e-12)

    rng = np.random.default_rng(7)
    epochs_raw = 15e-6 * rng.standard_normal((8, 19, 512))
    # Apply exact CAR to introduce rank-1 nullspace along ones(19).
    epochs_car = epochs_raw - epochs_raw.mean(axis=1, keepdims=True)
    scale = 1e6

    cov_car = extract_log_cov_tangent(epochs_car, apply_car=True, shrinkage="ledoit_wolf")
    cov_car_uv = extract_log_cov_tangent(
        epochs_car * scale, apply_car=True, shrinkage="ledoit_wolf"
    )
    assert cov_car.shape == (8, 18 * 19 // 2)  # 171 clean full-rank features
    assert np.all(np.isfinite(cov_car))
    np.testing.assert_allclose(cov_car, cov_car_uv, atol=1e-7, rtol=1e-5)

    # Reconstruct symmetric 18x18 log-covariance matrix and verify NO -14.46 CAR nullspace spike!
    tri = np.triu_indices(18)
    mat = np.zeros((18, 18), dtype=np.float64)
    mat[tri] = cov_car[0]
    mat = mat + mat.T - np.diag(np.diag(mat))
    min_log_eig = float(np.linalg.eigvalsh(mat).min())
    assert min_log_eig > -6.0  # Far above artificial -14.46 CAR nullspace floor!

    # Without CAR: full 19x19 -> 190 features.
    cov_nocar = extract_log_cov_tangent(epochs_raw, apply_car=False)
    assert cov_nocar.shape == (8, 19 * 20 // 2)

    # Bandpower: non-redundant log-abs + aperiodic 1/f slope/offset (no collinear rel by default).
    bp_45 = extract_log_bandpower(epochs_car, sfreq=128.0, h_freq=45.0)
    bp_30 = extract_log_bandpower(epochs_car, sfreq=128.0, h_freq=30.0)
    assert bp_45.shape == (8, 5 * 19 + 2 * 19)  # 5 bands + slope + offset
    assert bp_30.shape == (8, 4 * 19 + 2 * 19)  # 4 bands + slope + offset
    assert np.all(np.isfinite(bp_45))

    # Channel subsets & EMG-only negative control.
    bp_periph = extract_log_bandpower(
        epochs_car, sfreq=128.0, h_freq=45.0, channel_subset="peripheral_6"
    )
    bp_cp = extract_log_bandpower(
        epochs_car, sfreq=128.0, h_freq=45.0, channel_subset="central_posterior_8"
    )
    assert bp_periph.shape == (8, 5 * 6 + 2 * 6)
    assert bp_cp.shape == (8, 5 * 8 + 2 * 8)

    emg_only = extract_emg_only_bandpower(epochs_car, sfreq=128.0, f_lo=30.0, f_hi=45.0)
    assert emg_only.shape == (8, 19)
    assert np.all(np.isfinite(emg_only))

    # Relative bandpower opt-in stays scale-invariant.
    bp_rel_v = extract_log_bandpower(epochs_car, sfreq=128.0, h_freq=45.0, include_relative=True)
    bp_rel_uv = extract_log_bandpower(
        epochs_car * scale, sfreq=128.0, h_freq=45.0, include_relative=True
    )
    n_abs = 5 * 19
    n_rel = 5 * 19
    np.testing.assert_allclose(
        bp_rel_v[:, n_abs : n_abs + n_rel],
        bp_rel_uv[:, n_abs : n_abs + n_rel],
        atol=1e-6,
        rtol=1e-6,
    )

    raw_e = extract_raw_volt_spatial_energies(epochs_car, sfreq=128.0, h_freq=45.0)
    assert raw_e.shape == (8, 5 * 19)
    assert np.all(raw_e >= 0.0)

    specs, freqs_hz = extract_spectrograms(epochs_car, sfreq=128.0, h_freq=45.0, out_shape=(32, 32))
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
    assert rand_audit["status"] == "fail"
    assert len(rand_audit["subject_overlaps"]) > 0
    assert rand_audit["overlap_all_folds"]["n_folds_audited"] == 5
    assert rand_audit["overlap_all_folds"]["exit_code"] == 2

    # Ensure already subject-prefixed session/block IDs are not double-prefixed,
    # and interval overlap in a non-zero fold still sets status="fail" and exit_code=2.
    prefixed_ses = np.array([f"{s}__ses-01" for s in subjects])
    grp_folds = make_subject_group_cv(subjects, labels, n_splits=5, seed=42)
    grp_audit = audit_cv_protocol(
        grp_folds,
        subjects=subjects,
        labels=labels,
        sessions=prefixed_ses,
        starts=starts,
        ends=ends,
        groups=subjects,
    )
    assert grp_audit["exit_code"] == 0
    assert grp_audit["status"] == "pass"
    assert grp_audit["subject_overlaps"] == {}
    assert grp_audit["overlap_all_folds"]["total_cross_split_interval_overlaps"] == 0

    # Fold-1 overlap only: fold 0 is clean, fold 1 overlaps -> overall MUST fail.
    tr0 = np.array([0, 1, 2, 3])
    te0 = np.array([4, 5])
    tr1 = np.array([0, 2, 4, 5])
    te1 = np.array([1, 3])
    ov_audit = audit_cv_protocol(
        [(tr0, te0), (tr1, te1)],
        subjects=np.array(["a", "b", "c", "d", "e", "f"]),
        labels=np.array([0, 1, 0, 1, 0, 1]),
        starts=np.array([0.0, 2.0, 10.0, 12.0, 20.0, 22.0]),
        ends=np.array([4.0, 6.0, 14.0, 16.0, 24.0, 26.0]),
        groups=np.array(["g1", "g1", "g2", "g2", "g3", "g3"]),
    )
    assert ov_audit["overlap_fold0"]["exit_code"] == 0
    assert ov_audit["overlap_all_folds"]["n_folds_with_overlap"] == 1
    assert ov_audit["exit_code"] == 2
    assert ov_audit["status"] == "fail"

    temp_splits = make_within_subject_temporal_split(starts, subjects, train_frac=0.6)
    temp_audit = audit_temporal_protocol(
        starts, ends, temp_splits, subjects, guard_bands=(0.0, 2.0, 5.0)
    )
    assert len(temp_audit["guard_band_curve"]) == 3
    assert temp_audit["cross_split_interval_overlaps"] > 0


def test_models_zero_scaler_leakage_and_band_occlusion_smoke() -> None:
    rng = np.random.default_rng(42)
    # 5 bands * 19 + 2 * 19 aperiodic = 133 features.
    X_tr = rng.standard_normal((24, 133))
    y_tr = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    X_tr[y_tr == 1, 38:57] += 3.0  # Strong signal strictly in alpha band (8-12 Hz).
    X_va = rng.standard_normal((8, 133))
    X_te_a = rng.standard_normal((8, 133))
    y_te = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    X_te_a[y_te == 1, 38:57] += 3.0
    X_te_b = X_te_a + 1000.0  # Test shift must NOT affect train scaler!

    out_a = fit_predict_logreg(
        X_tr, y_tr, X_va, X_te_a, y_test=y_te, occlusion_h_freq=45.0, seed=42
    )
    out_b = fit_predict_logreg(X_tr, y_tr, X_va, X_te_b, seed=42)
    np.testing.assert_allclose(out_a["scaler_mean"], out_b["scaler_mean"], atol=0.0)
    np.testing.assert_allclose(out_a["scaler_scale"], out_b["scaler_scale"], atol=0.0)
    np.testing.assert_allclose(out_a["train_embeddings"], out_b["train_embeddings"], atol=0.0)

    bo = out_a["band_occlusion"]
    assert bo is not None and bo["status"] == "ok"
    assert set(bo["bands"].keys()) == {"delta", "theta", "alpha", "beta", "gamma", "aperiodic_1f"}
    assert bo["bands"]["alpha"]["delta_balanced_accuracy"] > 0.1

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

    # SpectrogramCNN + exact frequency-band occlusion smoke
    sp_tr = rng.standard_normal((12, 3, 32, 32)).astype(np.float32)
    sp_tr[6:, :, :16, :] += 2.0
    sp_y = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    sp_va = rng.standard_normal((4, 3, 32, 32)).astype(np.float32)
    sp_yva = np.array([0, 0, 1, 1], dtype=np.int64)
    sp_te = rng.standard_normal((4, 3, 32, 32)).astype(np.float32)
    sp_yte = np.array([0, 0, 1, 1], dtype=np.int64)
    freqs_hz = np.linspace(1.0, 45.0, 32)
    spec_out = fit_predict_spec_cnn_with_occlusion(
        sp_tr, sp_y, sp_va, sp_yva, sp_te, sp_yte, 2, freqs_hz, seed=42, max_epochs=2, batch_size=6
    )
    assert spec_out["logits"].shape == (4, 2)
    spec_occ = spec_out["band_occlusion"]
    assert spec_occ["status"] == "ok"
    assert set(spec_occ["bands"].keys()) == {"delta", "theta", "alpha", "beta", "gamma"}


def test_metrics_cluster_bootstrap_calibration_and_ood_suite() -> None:
    ci = paired_bootstrap_ci([0.9, 0.85, 0.88], [0.7, 0.65, 0.68], n_boot=500, seed=42)
    assert ci["mean_diff"] == pytest.approx(0.2, abs=1e-6)
    assert ci["ci_low"] <= ci["mean_diff"] <= ci["ci_high"]

    # Subject-cluster paired bootstrap CI (independent subjects, multi-seed).
    y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1], dtype=np.int64)
    subj = np.array(["s1", "s1", "s1", "s2", "s2", "s2", "s3", "s3", "s4", "s4", "s5", "s5"])
    preds_a = np.stack([y, y], axis=0)  # Perfect across 2 seeds
    preds_b = np.stack([1 - y, y], axis=0)  # 0.5 per subject on average across 2 seeds
    sc_ci = subject_cluster_paired_bootstrap_ci(y, subj, preds_a, preds_b, n_boot=500, seed=42)
    assert sc_ci["n_subjects"] == 5
    assert sc_ci["mean_diff"] == pytest.approx(0.5, abs=1e-6)
    assert sc_ci["std_diff"] == pytest.approx(0.0, abs=1e-6)

    # Calibration audit MUST raise ValueError on val-test subject overlap (never silent disable!).
    y_val = np.array([0, 0, 1, 1, 0, 1])
    s_val = np.array(["v1", "v1", "v2", "v2", "v3", "v3"])
    l_val = np.column_stack([-2.0 * (y_val - 0.5), 2.0 * (y_val - 0.5)])
    y_te = np.array([0, 0, 1, 1, 0, 1])
    s_te = np.array(["t1", "t1", "t2", "t2", "t3", "t3"])
    l_te = np.column_stack([-2.0 * (y_te - 0.5), 2.0 * (y_te - 0.5)])

    with pytest.raises(ValueError, match="Subject leakage"):
        run_calibration_audit(
            y_te, l_te, s_te, val_logits=l_val, val_y_true=y_val, val_subjects=s_te
        )

    cal = run_calibration_audit(
        y_te, l_te, s_te, val_logits=l_val, val_y_true=y_val, val_subjects=s_val
    )
    assert cal["pooled_ece"] >= 0.0
    assert cal["subject_macro_brier"] is not None
    assert cal["subject_macro_nll"] is not None
    assert "findings" in cal and isinstance(cal["findings"], list)
    assert "subject_level_summary" in cal
    if cal["temperature_scaling"] is not None:
        assert cal["frac_subjects_worsened_by_global_T"] is not None
        assert 0.0 <= cal["frac_subjects_worsened_by_global_T"] <= 1.0

    # Non-redundant 4-scorer OOD suite (no duplicate knn_cosine!).
    rng = np.random.default_rng(123)
    X_tr = rng.standard_normal((40, 6))
    y_tr = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    g_tr = np.array([f"s{i % 4}" for i in range(40)])
    X_id = rng.standard_normal((15, 6))
    X_ood = rng.standard_normal((15, 6)) + 5.0
    ood = run_ood_audit_suite(
        X_tr,
        y_tr,
        X_id,
        X_ood,
        id_train_groups=g_tr,
        id_logits=rng.standard_normal((15, 2)),
        ood_logits=rng.standard_normal((15, 2)),
        standardize=True,
    )
    assert set(ood.keys()) == {"mahalanobis_ledoit_wolf", "knn_l2_norm", "knn_l2_raw", "msp"}
    assert ood["mahalanobis_ledoit_wolf"]["auroc"] > 0.9
    assert "effective_tpr_at_threshold" in ood["mahalanobis_ledoit_wolf"]
    assert ood["mahalanobis_ledoit_wolf"]["effective_tpr_at_threshold"] == pytest.approx(1.0)
    assert (
        "OOD_PSEUDOREPLICATION_LOW_EFFECTIVE_N"
        in ood["mahalanobis_ledoit_wolf"]["finding_codes"]
    )

    # Subject-level majority vote (single-label vs multi-label) and p > N_subjects OOD + LOSO.
    from openneuro_eeg_benchmark.eval.analyses import (
        compute_subject_majority_metrics,
        run_subject_level_p_gt_n_ood,
    )

    maj = compute_subject_majority_metrics(
        np.array([0, 0, 0, 1, 1, 1]),
        np.array(["s0", "s0", "s0", "s1", "s1", "s1"]),
        np.array([0, 0, 1, 1, 1, 0]),
        n_classes=2,
    )
    assert maj["applicable"] is True
    assert maj["subject_majority_balanced_accuracy"] == pytest.approx(1.0)
    assert maj["n_correct_subjects"] == 2

    maj_multi = compute_subject_majority_metrics(
        np.array([0, 1, 0, 1]),
        np.array(["s0", "s0", "s1", "s1"]),
        np.array([0, 1, 0, 1]),
        n_classes=2,
    )
    assert maj_multi["applicable"] is False
    assert maj_multi["subject_majority_accuracy"] is None
    assert maj_multi["subject_majority_balanced_accuracy"] is None

    X_ep_id = rng.standard_normal((60, 20))
    y_ep_id = np.repeat([0, 1], 30)
    s_ep_id = np.repeat([f"id{i:02d}" for i in range(12)], 5)
    X_ep_ood = rng.standard_normal((30, 20)) + 2.5
    s_ep_ood = np.repeat([f"od{i:02d}" for i in range(6)], 5)
    p_gt_n = run_subject_level_p_gt_n_ood(
        X_ep_id, y_ep_id, s_ep_id, X_ep_ood, s_ep_ood, seeds=(42,), n_splits=3, k=3
    )
    assert p_gt_n["p_gt_n_train_all_folds"] is True
    assert p_gt_n["log_bandpower"]["mahalanobis_ledoit_wolf"]["auroc"]["mean"] > 0.8
    assert "loso_pooled_oof" in p_gt_n
    assert p_gt_n["loso_pooled_oof"]["scale_note"] == "cross_fold_loso_scores"
    assert p_gt_n["loso_pooled_oof"]["n_id_oof"] == 12
    assert p_gt_n["loso_pooled_oof"]["n_ood_oof"] == 6
    assert p_gt_n["loso_pooled_oof"]["mahalanobis_ledoit_wolf"]["auroc"] > 0.8


def test_fold_workers_determinism_eegnet_and_speccnn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENNEURO_TORCH_THREADS", "2")
    assert resolve_fold_workers(None) == 1
    assert resolve_fold_workers(4) == 4
    monkeypatch.setenv("OPENNEURO_FOLD_WORKERS", "3")
    assert resolve_fold_workers(None) == 3
    monkeypatch.delenv("OPENNEURO_FOLD_WORKERS")

    rng = np.random.default_rng(7)
    n_subj = 6
    ep_per_subj = 8
    n = n_subj * ep_per_subj
    subjects = np.array([f"sub-{i:02d}" for i in range(n_subj) for _ in range(ep_per_subj)])
    labels = np.array([i % 2 for i in range(n_subj) for _ in range(ep_per_subj)], dtype=np.int64)
    data_v = rng.standard_normal((n, 19, 128)).astype(np.float64) * 1e-5
    data_v[labels == 1] += 2.5e-5
    specs = rng.standard_normal((n, 3, 32, 32)).astype(np.float32)
    specs[labels == 1, :, :12, :] += 2.0
    freqs_hz = np.linspace(1.0, 45.0, 32)
    starts = np.tile(np.arange(ep_per_subj, dtype=np.float64) * 2.0, n_subj)

    epoched = EpochedCohort(
        dataset_id="ds004504",
        task_mode="ad_vs_cn",
        data_v=data_v,
        sfreq=128.0,
        starts=starts,
        ends=starts + 4.0,
        timestamps=starts,
        labels=labels,
        subjects=subjects,
        sessions=np.full(n, "ses-01"),
        blocks=np.full(n, "task-eyesclosed"),
        recording_groups=np.array([f"{s}/ses-01/task-eyesclosed" for s in subjects]),
        class_names={0: "CN", 1: "AD"},
        qc_summary={},
    )
    folds = make_subject_group_cv(subjects, labels, n_splits=3, seed=42)
    feats = {"specs": specs, "freqs_hz": freqs_hz}

    for model_name in ("CompactEEGNet", "SpectrogramCNN"):
        res_seq = _evaluate_cv_model(
            model_name,
            folds,
            epoched,
            feats,
            n_classes=2,
            group_disjoint=True,
            seed=42,
            fold_workers=1,
            torch_threads=2,
        )
        res_par = _evaluate_cv_model(
            model_name,
            folds,
            epoched,
            feats,
            n_classes=2,
            group_disjoint=True,
            seed=42,
            fold_workers=2,
            torch_threads=2,
        )
        np.testing.assert_array_equal(res_seq["_valid_mask"], res_par["_valid_mask"])
        np.testing.assert_array_equal(res_seq["_oof_preds"], res_par["_oof_preds"])
        assert res_seq["metrics"]["balanced_accuracy"] == pytest.approx(
            res_par["metrics"]["balanced_accuracy"], abs=1e-12
        )
        assert res_seq["fold_balanced_accuracies"] == pytest.approx(
            res_par["fold_balanced_accuracies"], abs=1e-12
        )
        # CompactEEGNet slices are cast to float32 before IPC pickling (~3e-4 logit drift);
        # SpectrogramCNN inputs are already float32 so sequential and parallel match bit-for-bit.
        tol = 5e-4 if model_name == "CompactEEGNet" else 1e-12
        assert res_seq["calibration_oof"]["nll"] == pytest.approx(
            res_par["calibration_oof"]["nll"], abs=tol
        )
        assert res_seq["calibration_oof"]["brier_score"] == pytest.approx(
            res_par["calibration_oof"]["brier_score"], abs=tol
        )


def test_subset_ds004504_ad_vs_cn_and_cli_args() -> None:
    raw = _make_synthetic_raw(sfreq=128.0, duration_sec=4.0)
    recs = [
        LoadedRecording(
            "ds004504", "sub-01", "ses-01", "eyesclosed", "b1", 0, "AD", raw, 128.0, 50.0, "a"
        ),
        LoadedRecording(
            "ds004504", "sub-02", "ses-01", "eyesclosed", "b1", 1, "FTD", raw, 128.0, 50.0, "b"
        ),
        LoadedRecording(
            "ds004504", "sub-03", "ses-01", "eyesclosed", "b1", 2, "CN", raw, 128.0, 50.0, "c"
        ),
    ]
    cohort = LoadedCohort(
        dataset_id="ds004504",
        task_mode="3class",
        recordings=recs,
        qc_records=[
            {
                "dataset_id": "ds004504",
                "subject": "sub-01",
                "status": "ok",
                "bad_status_channels": ["Fp1"],
            },
            {
                "dataset_id": "ds004504",
                "subject": "sub-02",
                "status": "ok",
                "bad_status_channels": ["O1"],
            },
            {
                "dataset_id": "ds004504",
                "subject": "sub-03",
                "status": "ok",
                "bad_status_channels": [],
            },
        ],
        class_names={0: "AD", 1: "FTD", 2: "CN"},
        dataset_doi="doi:10.18112/openneuro.ds004504.v1.0.9",
        how_to_acknowledge="ack",
    )
    rng = np.random.default_rng(0)
    ep = EpochedCohort(
        dataset_id="ds004504",
        task_mode="3class",
        data_v=rng.standard_normal((6, 19, 64)),
        sfreq=128.0,
        starts=np.arange(6, dtype=np.float64),
        ends=np.arange(6, dtype=np.float64) + 4.0,
        timestamps=np.arange(6, dtype=np.float64),
        labels=np.array([0, 0, 1, 1, 2, 2], dtype=np.int64),
        subjects=np.array(["sub-01", "sub-01", "sub-02", "sub-02", "sub-03", "sub-03"]),
        sessions=np.full(6, "ses-01"),
        blocks=np.full(6, "b1"),
        recording_groups=np.array([f"sub-0{i}/ses-01/b1" for i in (1, 1, 2, 2, 3, 3)]),
        class_names={0: "AD", 1: "FTD", 2: "CN"},
        qc_summary={"n_channels": 19},
        kept_masks={
            "0:sub-01/ses-01/b1": np.array([True, True, False]),
            "1:sub-02/ses-01/b1": np.array([True, True]),
            "2:sub-03/ses-01/b1": np.array([True, True, True]),
        },
        epoch_metadata={"group": np.array(["A", "A", "F", "F", "C", "C"])},
    )
    feats = {
        "log_bp": np.arange(12, dtype=np.float64).reshape(6, 2),
        "log_cov": np.arange(18, dtype=np.float64).reshape(6, 3),
        "specs": np.zeros((6, 3, 8, 8), dtype=np.float32),
        "freqs_hz": np.linspace(1.0, 45.0, 8),
    }

    c_sub, ep_sub, f_sub = subset_ds004504_ad_vs_cn(cohort, ep, feats)
    assert c_sub.task_mode == "ad_vs_cn"
    assert c_sub.class_names == {0: "CN", 1: "AD"}
    assert [r.subject for r in c_sub.recordings] == ["sub-01", "sub-03"]
    assert [r.label for r in c_sub.recordings] == [1, 0]
    assert set(ep_sub.kept_masks.keys()) == {"0:sub-01/ses-01/b1", "1:sub-03/ses-01/b1"}
    np.testing.assert_array_equal(ep_sub.labels, np.array([1, 1, 0, 0]))
    assert ep_sub.qc_summary["n_epochs_total_before_reject"] == 6
    assert ep_sub.qc_summary["n_epochs_kept"] == 4
    assert ep_sub.qc_summary["n_epochs_rejected_ptp"] == 2
    assert f_sub["log_bp"].shape == (4, 2)
    assert f_sub["specs"].shape == (4, 3, 8, 8)
    ftd_qc = [q for q in c_sub.qc_records if q["subject"] == "sub-02"]
    assert ftd_qc == [
        {
            "dataset_id": "ds004504",
            "subject": "sub-02",
            "session": None,
            "task": None,
            "path": None,
            "status": "skipped",
            "reason": "excluded_group:F",
        }
    ]

    args = build_parser().parse_args(
        ["benchmark-ds004504", "--fold-workers", "5", "--task-modes", "ad_vs_cn"]
    )
    assert args.fold_workers == 5
    assert args.task_modes == ["ad_vs_cn"]


def test_shared_memory_fold_workers_unlink_and_large_array(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENNEURO_TORCH_THREADS", "4")
    rng = np.random.default_rng(123)
    n, c, t = 4000, 19, 512
    n_subj = 20
    subjects = np.array([f"sub-{i:02d}" for i in range(n_subj) for _ in range(n // n_subj)])
    labels = np.array([i % 3 for i in range(n_subj) for _ in range(n // n_subj)], dtype=np.int64)
    data_v = (rng.standard_normal((n, c, t)) * 1e-5).astype(np.float32)
    starts = np.arange(n, dtype=np.float64) * 2.0

    epoched = EpochedCohort(
        dataset_id="ds004504",
        task_mode="3class",
        data_v=data_v,
        sfreq=128.0,
        starts=starts,
        ends=starts + 4.0,
        timestamps=starts,
        labels=labels,
        subjects=subjects,
        sessions=np.full(n, "ses-01"),
        blocks=np.full(n, "task-eyesclosed"),
        recording_groups=np.array([f"{s}/ses-01/task-eyesclosed" for s in subjects]),
        class_names={0: "AD", 1: "FTD", 2: "CN"},
        qc_summary={},
    )
    folds = make_subject_group_cv(subjects, labels, n_splits=5, seed=42)
    runnable = []
    for fi, (tr_idx, te_idx) in enumerate(folds):
        cut = int(len(tr_idx) * 0.8)
        runnable.append((fi, tr_idx[:cut], tr_idx[cut:], te_idx))

    shm_names: list[str] = []
    par_results = run_torch_folds_parallel(
        "CompactEEGNet",
        runnable,
        epoched,
        {},
        n_classes=3,
        seed=42,
        fold_workers=5,
        torch_threads=4,
        max_epochs=1,
        _shm_names_out=shm_names,
    )
    assert len(par_results) == 5
    assert len(shm_names) == 2
    for name in shm_names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)

    # Confirm compact output keys (no large embeddings/train_logits sent over IPC pipe).
    assert "train_embeddings" not in par_results[0]
    assert "train_logits" not in par_results[0]

    # Exact bit-for-bit match vs sequential fold 0 at identical thread count (threads=4).
    fi0, fit0, val0, te0 = runnable[0]
    seq0 = fit_predict_eegnet_torch(
        data_v[fit0],
        labels[fit0],
        data_v[val0],
        labels[val0],
        data_v[te0],
        n_classes=3,
        seed=42 + fi0,
        max_epochs=1,
    )
    np.testing.assert_array_equal(par_results[fi0]["preds"], seq0["preds"])
    np.testing.assert_allclose(par_results[fi0]["logits"], seq0["logits"], atol=0.0, rtol=0.0)


def test_chunked_spectral_features_match_unchunked() -> None:
    rng = np.random.default_rng(99)
    epochs = 15e-6 * rng.standard_normal((11, 19, 512))

    bp_full = extract_log_bandpower(
        epochs, sfreq=128.0, h_freq=45.0, include_aperiodic=True, include_relative=True,
        chunk_size=100,
    )
    bp_chunk = extract_log_bandpower(
        epochs, sfreq=128.0, h_freq=45.0, include_aperiodic=True, include_relative=True,
        chunk_size=3,
    )
    np.testing.assert_allclose(bp_chunk, bp_full, atol=1e-12, rtol=0.0)

    emg_full = extract_emg_only_bandpower(epochs, sfreq=128.0, chunk_size=100)
    emg_chunk = extract_emg_only_bandpower(epochs, sfreq=128.0, chunk_size=4)
    np.testing.assert_allclose(emg_chunk, emg_full, atol=1e-12, rtol=0.0)

    raw_full = extract_raw_volt_spatial_energies(epochs, sfreq=128.0, h_freq=45.0, chunk_size=100)
    raw_chunk = extract_raw_volt_spatial_energies(epochs, sfreq=128.0, h_freq=45.0, chunk_size=3)
    np.testing.assert_allclose(raw_chunk, raw_full, atol=1e-12, rtol=0.0)

    spec_full, f_full = extract_spectrograms(epochs, sfreq=128.0, h_freq=45.0, chunk_size=100)
    spec_chunk, f_chunk = extract_spectrograms(epochs, sfreq=128.0, h_freq=45.0, chunk_size=4)
    np.testing.assert_allclose(spec_chunk, spec_full, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(f_chunk, f_full, atol=1e-12, rtol=0.0)


def test_chunked_float32_channel_normalization() -> None:
    rng = np.random.default_rng(7)
    # Include a large DC offset to verify two-pass float64 precision.
    x3 = (rng.standard_normal((17, 19, 128)) + 1e3).astype(np.float32)
    x3_ref = x3.astype(np.float64)
    ref_mean = x3_ref.mean(axis=(0, 2), keepdims=True)
    ref_std = np.maximum(x3_ref.std(axis=(0, 2), keepdims=True), 1e-12)
    ref_norm = ((x3_ref - ref_mean) / ref_std)[:, None, :, :].astype(np.float32)

    mean, std = _chunked_channel_mean_std(x3, axes=(0, 2), chunk_size=5)
    np.testing.assert_allclose(mean, ref_mean, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(std, ref_std, atol=1e-12, rtol=1e-12)

    out_copy = _normalize_to_float32(x3, mean, std, add_singleton_axis=True, chunk_size=5)
    np.testing.assert_allclose(out_copy, ref_norm, atol=1e-6, rtol=0.0)
    assert out_copy.dtype == np.float32 and out_copy.flags.c_contiguous

    x3_owned = x3.copy()
    out_ip = _normalize_to_float32(
        x3_owned, mean, std, add_singleton_axis=True, inplace=True, chunk_size=5
    )
    np.testing.assert_array_equal(out_ip, out_copy)
    assert out_ip.dtype == np.float32 and out_ip.flags.c_contiguous

    x4 = rng.standard_normal((13, 3, 32, 32)).astype(np.float32)
    x4_ref = x4.astype(np.float64)
    ref4_mean = x4_ref.mean(axis=(0, 2, 3), keepdims=True)
    ref4_std = np.maximum(x4_ref.std(axis=(0, 2, 3), keepdims=True), 1e-12)
    ref4_norm = ((x4_ref - ref4_mean) / ref4_std).astype(np.float32)

    m4, s4 = _chunked_channel_mean_std(x4, axes=(0, 2, 3), chunk_size=4)
    out4 = _normalize_to_float32(x4.copy(), m4, s4, inplace=True, chunk_size=4)
    np.testing.assert_allclose(out4, ref4_norm, atol=1e-6, rtol=0.0)


def test_cognitive_context_ood_strictly_held_out_subjects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(314)
    n_subj = 10
    ep_per_task = 6
    n_feat = 8
    tasks = ("resting_state", "video")
    subj_offsets = rng.standard_normal((n_subj, n_feat)) * 20.0

    subjects_list, task_list, ses_list, labels_list, feats_list = [], [], [], [], []
    for s_i in range(n_subj):
        s_name = f"sub-PC{s_i + 1:03d}"
        for t_idx, t_name in enumerate(tasks):
            shift = 0.0 if t_name == "resting_state" else 3.0
            noise = rng.standard_normal((ep_per_task, n_feat)) * 0.5
            feats_list.append(subj_offsets[s_i][None, :] + shift + noise)
            subjects_list.extend([s_name] * ep_per_task)
            task_list.extend([t_name] * ep_per_task)
            ses_list.extend([0] * ep_per_task)
            labels_list.extend([t_idx] * ep_per_task)

    n = len(labels_list)
    ep_psi = EpochedCohort(
        dataset_id="ds006110",
        task_mode="task_4class",
        data_v=np.empty((0, 0, 0), dtype=np.float64),
        sfreq=128.0,
        starts=np.arange(n, dtype=np.float64) * 2.0,
        ends=np.arange(n, dtype=np.float64) * 2.0 + 4.0,
        timestamps=np.arange(n, dtype=np.float64) * 2.0,
        labels=np.array(labels_list, dtype=np.int64),
        subjects=np.array(subjects_list),
        sessions=np.full(n, "ses-01"),
        blocks=np.array(task_list),
        recording_groups=np.array(
            [f"{s}/ses-01/{t}" for s, t in zip(subjects_list, task_list, strict=True)]
        ),
        class_names={0: "resting_state", 1: "video"},
        qc_summary={},
        epoch_metadata={
            "task_name": np.array(task_list),
            "session_label": np.array(ses_list, dtype=np.int64),
        },
    )
    X_psi_bp = np.concatenate(feats_list, axis=0)

    # Verify every fold passed to run_ood_audit_suite has OOD epochs strictly matching te_subjects
    # and strictly disjoint from train subjects.
    id_mask = (ep_psi.epoch_metadata["session_label"] == 0) & (
        ep_psi.epoch_metadata["task_name"] == "resting_state"
    )
    vid_mask = (ep_psi.epoch_metadata["session_label"] == 0) & (
        ep_psi.epoch_metadata["task_name"] == "video"
    )
    id_subjects = ep_psi.subjects[id_mask]
    y_dummy = np.zeros(int(np.count_nonzero(id_mask)), dtype=np.int64)
    expected_folds = list(make_subject_group_cv(id_subjects, y_dummy, n_splits=5, seed=42))
    call_idx = 0
    real_audit = runner_mod.run_ood_audit_suite

    def _checking_audit(X_tr, y_tr, X_id_te, X_ood, **kwargs):
        nonlocal call_idx
        tr_idx, te_idx = expected_folds[call_idx]
        call_idx += 1
        tr_subj = set(id_subjects[tr_idx].tolist())
        te_subj = set(id_subjects[te_idx].tolist())
        assert tr_subj & te_subj == set()
        expected_mask = vid_mask & np.isin(ep_psi.subjects, list(te_subj))
        expected_n_ood = int(np.count_nonzero(expected_mask))
        assert X_ood.shape[0] == expected_n_ood
        assert X_ood.shape[0] < int(np.count_nonzero(vid_mask))
        # Exact identity check: scaled OOD rows must match held-out test subjects bit-for-bit.
        X_id_tr = X_psi_bp[id_mask][tr_idx]
        mean = X_id_tr.mean(axis=0)
        std = X_id_tr.std(axis=0)
        np.testing.assert_allclose(X_ood, (X_psi_bp[expected_mask] - mean) / std, atol=1e-12)
        return real_audit(X_tr, y_tr, X_id_te, X_ood, **kwargs)

    monkeypatch.setattr(runner_mod, "run_ood_audit_suite", _checking_audit)
    res = _run_cognitive_context_same_hw_ood(ep_psi, X_psi_bp, seeds=(42,))
    assert call_idx == 5
    assert res["ood_subject_split"] == "held_out_test_subjects_only"
    vid = res["targets"]["video_ses01_eyes_open"]
    assert vid["n_ood_subjects"] == n_subj
    assert vid["n_ood_epochs"] == n_subj * ep_per_task
    assert vid["n_seed_folds"] == 5
    assert vid["log_bandpower"]["mahalanobis_ledoit_wolf"]["auroc"]["mean"] > 0.5


def test_ds004504_checkpoint_save_reload_and_cli_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(2026)
    raw = _make_synthetic_raw(sfreq=128.0, duration_sec=4.0)
    subj_groups = [("AD", 0), ("FTD", 1), ("CN", 2)] * 5  # 15 subjects (5 per class)
    ep_per_subj = 4
    recs = [
        LoadedRecording(
            "ds004504",
            f"sub-{i + 1:03d}",
            "ses-01",
            "eyesclosed",
            "b1",
            lbl,
            grp,
            raw,
            128.0,
            50.0,
            f"p{i}",
        )
        for i, (grp, lbl) in enumerate(subj_groups)
    ]
    cohort = LoadedCohort(
        dataset_id="ds004504",
        task_mode="3class",
        recordings=recs,
        qc_records=[{"dataset_id": "ds004504", "subject": r.subject, "status": "ok"} for r in recs],
        class_names={0: "AD", 1: "FTD", 2: "CN"},
        dataset_doi="doi:10.18112/openneuro.ds004504.v1.0.9",
        how_to_acknowledge="ack",
    )
    n = len(recs) * ep_per_subj
    subjects = np.array([r.subject for r in recs for _ in range(ep_per_subj)])
    labels = np.array([r.label for r in recs for _ in range(ep_per_subj)], dtype=np.int64)
    starts = np.tile(np.arange(ep_per_subj, dtype=np.float64) * 2.0, len(recs))
    data_v = rng.standard_normal((n, 19, 128)) * 1e-5
    data_v[labels == 0] += 1.5e-5
    data_v[labels == 2] -= 1.5e-5
    ep = EpochedCohort(
        dataset_id="ds004504",
        task_mode="3class",
        data_v=data_v,
        sfreq=128.0,
        starts=starts,
        ends=starts + 4.0,
        timestamps=starts,
        labels=labels,
        subjects=subjects,
        sessions=np.full(n, "ses-01"),
        blocks=np.full(n, "b1"),
        recording_groups=np.array([f"{s}/ses-01/b1" for s in subjects]),
        class_names={0: "AD", 1: "FTD", 2: "CN"},
        qc_summary={"n_channels": 19, "n_epochs_kept": n},
        kept_masks={
            f"{i}:{r.subject}/ses-01/b1": np.ones(ep_per_subj, dtype=bool)
            for i, r in enumerate(recs)
        },
        epoch_metadata={
            "group": np.array(
                [r.label_name[0] for r in recs for _ in range(ep_per_subj)]
            )
        },
    )

    monkeypatch.setattr(runner_mod, "load_bids_dataset", lambda *args, **kwargs: cohort)
    monkeypatch.setattr(runner_mod, "assemble_epoched_cohort", lambda *args, **kwargs: ep)

    # Baseline without cache.
    res_nocache = run_ds004504_benchmark(
        tmp_path,
        tmp_path / "out_nocache",
        seeds=(42, 123),
        include_ablation=False,
        include_dl=False,
        use_cache=False,
    )

    # Full run with checkpointing enabled.
    ckpt_dir = tmp_path / "ckpt"
    res_cached = run_ds004504_benchmark(
        tmp_path,
        tmp_path / "out_cached",
        seeds=(42, 123),
        include_ablation=False,
        include_dl=False,
        resume=True,
        checkpoint_dir=ckpt_dir,
    )
    assert (ckpt_dir / "ds004504_3class_complete.json").is_file()
    assert (ckpt_dir / "ds004504_ad_vs_cn_complete.json").is_file()
    assert (ckpt_dir / "ds004504_3class_random_epoch_s42_BandPowerLogReg.json").is_file()
    assert (ckpt_dir / "ds004504_3class_random_epoch_s42_BandPowerLogReg.npz").is_file()

    # Simulate restart mid-ad_vs_cn: delete task complete file + 1 model checkpoint.
    (ckpt_dir / "ds004504_ad_vs_cn_complete.json").unlink()
    (ckpt_dir / "ds004504_ad_vs_cn_groupkfold_5_s123_LogCovTangentLogReg.json").unlink()

    eval_calls: list[tuple[str, int]] = []
    real_eval = runner_mod._evaluate_cv_model

    def _counting_eval(model_name, *args, **kwargs):
        eval_calls.append((model_name, int(kwargs["seed"])))
        return real_eval(model_name, *args, **kwargs)

    monkeypatch.setattr(runner_mod, "_evaluate_cv_model", _counting_eval)
    res_resumed = run_ds004504_benchmark(
        tmp_path,
        tmp_path / "out_resumed",
        seeds=(42, 123),
        include_ablation=False,
        include_dl=False,
        resume=True,
        checkpoint_dir=ckpt_dir,
    )
    # 3class loaded instantaneously from complete checkpoint; only 1 missing ad_vs_cn model ran.
    assert eval_calls == [("LogCovTangentLogReg", 123)]
    assert res_resumed["tasks"] == res_cached["tasks"]
    assert res_cached["tasks"] == res_nocache["tasks"]

    # Verify CLI flags for checkpointing.
    args = build_parser().parse_args(
        ["benchmark-ds004504", "--checkpoint-dir", "my_ckpt", "--no-resume"]
    )
    assert args.checkpoint_dir == "my_ckpt"
    assert args.no_resume is True


def test_plot_results_cli_and_generation(tmp_path: Path) -> None:
    from openneuro_eeg_benchmark.eval.plots import (
        ABLATION_ORDER,
        MODEL_ORDER,
        generate_all_figures,
    )

    def _model_entry(bal: float, pooled: float = 0.2, macro: float = 0.25, wors: float = 0.4):
        return {
            "summary": {"balanced_accuracy": {"mean": bal, "std": 0.01, "n": 3}},
            "per_seed": [
                {
                    "calibration_oof": {
                        "pooled_ece": pooled,
                        "subject_macro_ece": macro,
                        "per_fold_temperature_scaling": {
                            "frac_subjects_worsened_by_global_T": {"mean": wors},
                            "test_nll_before": {"mean": 1.2},
                            "test_nll_after": {"mean": 0.9},
                        },
                    }
                }
                for _ in range(3)
            ],
        }

    def _ablations(base: float):
        out = {}
        for k in ABLATION_ORDER:
            entry = {"BandPowerLogReg": {"balanced_accuracy": {"mean": base, "std": 0.01}}}
            if k in ("full_1_45hz", "low_emg_1_30hz", "no_car_1_45hz"):
                entry["LogCovTangentLogReg"] = {
                    "balanced_accuracy": {"mean": base - 0.01, "std": 0.01}
                }
            out[k] = entry
        return out

    def _ood_suite(m_auc: float):
        return {
            "mahalanobis_ledoit_wolf": {"auroc": {"mean": m_auc, "std": 0.05}},
            "knn_l2_raw": {"auroc": {"mean": m_auc - 0.03, "std": 0.05}},
            "knn_l2_norm": {"auroc": {"mean": 0.45, "std": 0.05}},
        }

    prov = {"version": "0.2.1", "git_sha": None}
    d45 = {
        "seeds": [42, 123, 2026],
        "eeg_leakguard_provenance": prov,
        "tasks": {
            "3class": {
                "qc_summary": {"n_recordings_kept": 88, "n_epochs_kept": 1000},
                "protocols": {
                    "random_epoch": {m: _model_entry(0.88) for m in MODEL_ORDER},
                    "groupkfold_5": {m: _model_entry(0.52) for m in MODEL_ORDER},
                },
                "ablations": _ablations(0.52),
            },
            "ad_vs_cn": {
                "qc_summary": {"n_recordings_kept": 65, "n_epochs_kept": 700},
                "protocols": {
                    "random_epoch": {m: _model_entry(0.94) for m in MODEL_ORDER},
                    "groupkfold_5": {m: _model_entry(0.76, 0.12, 0.16, 0.55) for m in MODEL_ORDER},
                },
                "ablations": _ablations(0.76),
            },
        },
    }
    curve = [
        {
            "guard_band": float(gb),
            "n_violating_pairs": gb * 10,
            "n_surviving_eval_windows": 500 - gb * 5,
            "surviving_accuracy": 0.80 - gb * 0.0002,
            "surviving_accuracy_mean": 0.80 - gb * 0.0002,
            "surviving_accuracy_std": 0.002,
        }
        for gb in (0, 2, 5, 10, 20, 30)
    ]
    d39 = {
        "seeds": [42, 123, 2026],
        "eeg_leakguard_provenance": prov,
        "qc_summary": {"n_recordings_kept": 32, "n_epochs_kept": 400},
        "leakage_gap_subject_cluster_ci": {"BandPowerLogReg": {"n_subjects": 16}},
        "protocols": {
            "random_epoch": {m: _model_entry(0.82) for m in MODEL_ORDER},
            "groupkfold_5": {m: _model_entry(0.50) for m in MODEL_ORDER},
        },
        "within_subject_temporal_ceteris_paribus": {
            "seeds": [42, 123, 2026],
            "n_recordings_kept": 31,
            "n_recordings_input": 32,
            "separate_segment_filter": {"audit": {"guard_band_curve": curve}},
            "full_recording_filter": {"audit": {"guard_band_curve": curve}},
        },
        "participant_group_breakdown": {
            "htr": {"n_subjects": 10, "n_epochs": 250, "subject_acc_mean": 0.48,
                    "subject_acc_std": 0.12},
            "ctr": {"n_subjects": 6, "n_epochs": 150, "subject_acc_mean": 0.54,
                    "subject_acc_std": 0.10},
        },
        "order_effect_control_first_session": {
            "meditation": {"n_subjects": 8, "n_epochs": 200, "subject_acc_mean": 0.52,
                           "subject_acc_std": 0.11},
            "thinking": {"n_subjects": 8, "n_epochs": 200, "subject_acc_mean": 0.46,
                         "subject_acc_std": 0.14},
        },
    }
    d61 = {
        "qc_summary": {"n_recordings_kept": 92, "n_epochs_kept": 600},
        "same_hardware_clinical_ood_ds004504": {"log_bandpower": _ood_suite(0.56)},
        "same_hardware_cognitive_context_ood_ds006110": {
            "n_id_subjects": 11,
            "targets": {
                "video_ses01_eyes_open": {"log_bandpower": _ood_suite(0.89)},
                "resting_state_ses02_psilocybin": {"log_bandpower": _ood_suite(0.80)},
                "first_music_ses01": {"log_bandpower": _ood_suite(0.50)},
                "guided_meditation_ses01": {"log_bandpower": _ood_suite(0.50)},
            },
        },
        "cross_dataset_hardware_shift_control": {
            "ds004504_id_vs_ds003969_ood": {"log_bandpower": _ood_suite(0.86)},
            "ds004504_id_vs_ds006110_ood": {"log_bandpower": _ood_suite(0.68)},
        },
        "subject_level_p_gt_n_ood": {
            "same_hardware_clinical_ood_ds004504": {"log_bandpower": _ood_suite(0.54)},
            "same_hardware_cognitive_context_ood_ds006110": {
                "video_ses01_eyes_open": {"log_bandpower": _ood_suite(0.95)},
                "resting_state_ses02_psilocybin": {"log_bandpower": _ood_suite(0.82)},
            },
            "cross_dataset_hardware_shift_control": {
                "ds004504_id_vs_ds003969_ood": {"log_bandpower": _ood_suite(0.91)},
                "ds004504_id_vs_ds006110_ood": {
                    "n_ood_subjects": 12,
                    "log_bandpower": _ood_suite(0.75),
                },
            },
        },
    }

    rdir = tmp_path / "results"
    odir = tmp_path / "assets"
    rdir.mkdir()
    (rdir / "ds004504_benchmark.json").write_text(json.dumps(d45), encoding="utf-8")
    (rdir / "ds003969_benchmark.json").write_text(json.dumps(d39), encoding="utf-8")
    (rdir / "ds006110_ood_benchmark.json").write_text(json.dumps(d61), encoding="utf-8")

    outputs = generate_all_figures(rdir, odir, dpi=100)
    for key in ("benchmark_overview", "ds003969_temporal_guard_band"):
        assert outputs[key].is_file()
        assert outputs[key].stat().st_size > 10_000

    args = build_parser().parse_args(
        ["plot-results", "--results-dir", str(rdir), "--output-dir", str(odir), "--dpi", "150"]
    )
    assert args.command == "plot-results"
    assert args.dpi == 150
