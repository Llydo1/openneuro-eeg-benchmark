"""Strictly fit-on-train-only baselines: LogReg, CompactEEGNet, and SpectrogramCNN.

Architectures reference:
- Lawhern et al. (2018), *EEGNet: a compact convolutional neural network for EEG-based
  brain-computer interfaces*, J. Neural Eng. 15(5), 056013 (compact variant without max-norm
  constraints, using ``F1=8, D=2, F2=16`` and fixed ``(1, 32)`` / ``(1, 16)`` temporal kernels).
- Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization*, ICCV 2017 (legacy coarse saliency reference; primary attribution now uses
  exact frequency-band occlusion with zero bilinear smearing).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

OCCLUSION_BANDS: tuple[tuple[str, float, float], ...] = (
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("beta", 12.0, 30.0),
    ("gamma", 30.0, 45.0),
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _balanced_class_weights(y_train: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    total = float(y_train.shape[0])
    weights = np.where(counts > 0.0, total / (n_classes * np.maximum(counts, 1.0)), 1.0)
    return weights.astype(np.float32)


def _safe_bal_acc_and_auc(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_classes: int,
) -> tuple[float, float | None]:
    preds = np.argmax(probs, axis=1).astype(np.int64)
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    auc: float | None = None
    if np.unique(y_true).size >= 2 and probs.ndim == 2:
        try:
            if n_classes == 2:
                auc = float(roc_auc_score(y_true, probs[:, 1]))
            else:
                auc = float(
                    roc_auc_score(
                        y_true,
                        probs,
                        multi_class="ovr",
                        average="macro",
                        labels=list(range(n_classes)),
                    )
                )
        except ValueError:
            auc = None
    return bal_acc, auc


def _logreg_logits_probs(
    clf: LogisticRegression, X_scaled: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    dec = np.asarray(clf.decision_function(X_scaled), dtype=np.float64)
    logits = np.column_stack([-0.5 * dec, 0.5 * dec]) if dec.ndim == 1 else dec
    return logits, _softmax(logits)


def compute_bandpower_occlusion(
    clf: LogisticRegression,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    *,
    n_channels: int = 19,
    h_freq: float = 45.0,
    include_aperiodic: bool = True,
    n_classes: int = 2,
) -> dict[str, Any]:
    """Exact per-band occlusion importance for ``BandPowerLogReg``.

    Replaces each exact frequency band's standardized feature block with ``0.0``
    (the training-fold mean) and reports ``delta_balanced_accuracy`` and
    ``delta_roc_auc`` (baseline minus occluded).
    """
    X_s = np.asarray(X_test_scaled, dtype=np.float64)
    y = np.asarray(y_test, dtype=np.int64)
    bands = [b for b in OCCLUSION_BANDS if b[0] != "gamma" or h_freq > 32.0]
    expected_dim = len(bands) * n_channels + (2 * n_channels if include_aperiodic else 0)
    if X_s.shape[1] != expected_dim:
        return {
            "method": "frequency_band_occlusion",
            "status": "skipped_dim_mismatch",
            "feature_dim": int(X_s.shape[1]),
            "expected_dim": int(expected_dim),
            "bands": {},
        }

    _, base_probs = _logreg_logits_probs(clf, X_s)
    base_bal, base_auc = _safe_bal_acc_and_auc(y, base_probs, n_classes)

    band_results: dict[str, dict[str, float | None]] = {}
    for b_idx, (b_name, f_lo, f_hi) in enumerate(bands):
        col_lo = b_idx * n_channels
        col_hi = col_lo + n_channels
        X_occ = X_s.copy()
        X_occ[:, col_lo:col_hi] = 0.0
        _, occ_probs = _logreg_logits_probs(clf, X_occ)
        occ_bal, occ_auc = _safe_bal_acc_and_auc(y, occ_probs, n_classes)
        band_results[b_name] = {
            "f_lo_hz": float(f_lo),
            "f_hi_hz": float(f_hi),
            "occluded_balanced_accuracy": occ_bal,
            "delta_balanced_accuracy": float(base_bal - occ_bal),
            "occluded_roc_auc": occ_auc,
            "delta_roc_auc": (
                float(base_auc - occ_auc)
                if (base_auc is not None and occ_auc is not None)
                else None
            ),
        }

    if include_aperiodic:
        col_lo = len(bands) * n_channels
        X_occ = X_s.copy()
        X_occ[:, col_lo:] = 0.0
        _, occ_probs = _logreg_logits_probs(clf, X_occ)
        occ_bal, occ_auc = _safe_bal_acc_and_auc(y, occ_probs, n_classes)
        band_results["aperiodic_1f"] = {
            "f_lo_hz": 2.0,
            "f_hi_hz": min(30.0, float(h_freq)),
            "occluded_balanced_accuracy": occ_bal,
            "delta_balanced_accuracy": float(base_bal - occ_bal),
            "occluded_roc_auc": occ_auc,
            "delta_roc_auc": (
                float(base_auc - occ_auc)
                if (base_auc is not None and occ_auc is not None)
                else None
            ),
        }

    return {
        "method": "frequency_band_occlusion",
        "status": "ok",
        "baseline_balanced_accuracy": base_bal,
        "baseline_roc_auc": base_auc,
        "bands": band_results,
    }


def fit_predict_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    X_test: np.ndarray,
    *,
    y_test: np.ndarray | None = None,
    occlusion_n_channels: int = 19,
    occlusion_h_freq: float | None = None,
    occlusion_include_aperiodic: bool = True,
    seed: int = 42,
    C: float = 1.0,
    max_iter: int = 1000,
) -> dict[str, Any]:
    """Fit ``StandardScaler`` + balanced ``LogisticRegression`` strictly on training data."""
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
    X_te = scaler.transform(np.asarray(X_test, dtype=np.float64))
    X_va = (
        scaler.transform(np.asarray(X_val, dtype=np.float64))
        if X_val is not None and len(X_val) > 0
        else None
    )

    y_tr = np.asarray(y_train, dtype=np.int64)
    clf = LogisticRegression(
        C=float(C),
        max_iter=int(max_iter),
        class_weight="balanced",
        random_state=int(seed),
    )
    clf.fit(X_tr, y_tr)

    test_logits, test_probs = _logreg_logits_probs(clf, X_te)
    val_logits: np.ndarray | None = None
    val_probs: np.ndarray | None = None
    if X_va is not None:
        val_logits, val_probs = _logreg_logits_probs(clf, X_va)

    band_occlusion: dict[str, Any] | None = None
    if y_test is not None and occlusion_h_freq is not None:
        band_occlusion = compute_bandpower_occlusion(
            clf,
            X_te,
            np.asarray(y_test, dtype=np.int64),
            n_channels=int(occlusion_n_channels),
            h_freq=float(occlusion_h_freq),
            include_aperiodic=bool(occlusion_include_aperiodic),
            n_classes=int(len(clf.classes_)),
        )

    return {
        "logits": test_logits,
        "probs": test_probs,
        "preds": np.argmax(test_probs, axis=1).astype(np.int64),
        "val_logits": val_logits,
        "val_probs": val_probs,
        "train_embeddings": X_tr,
        "val_embeddings": X_va,
        "test_embeddings": X_te,
        "scaler_mean": scaler.mean_.copy(),
        "scaler_scale": scaler.scale_.copy(),
        "classes": clf.classes_.copy(),
        "band_occlusion": band_occlusion,
    }


def _require_torch() -> tuple[Any, Any, Any, Any]:
    import os
    import tempfile

    if not os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        cache_dir = os.path.join(tempfile.gettempdir(), "torchinductor_cache")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    return torch, nn, F, (DataLoader, TensorDataset)


class CompactEEGNet:
    """Compact PyTorch depthwise-separable EEGNet variant following Lawhern et al. (2018).

    Adjustments relative to the reference EEGNet-8,2 architecture: omits max-norm weight
    renormalization and uses fixed ``(1, 32)`` / ``(1, 16)`` temporal kernels at 128 Hz.
    """

    def __new__(cls, n_channels: int, n_samples: int, n_classes: int, dropout: float = 0.25):
        _torch, nn, _F, _ = _require_torch()

        class _EEGNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                f1, d = 8, 2
                f2 = f1 * d
                self.temporal = nn.Sequential(
                    nn.Conv2d(1, f1, kernel_size=(1, 32), padding=(0, 16), bias=False),
                    nn.BatchNorm2d(f1),
                )
                self.spatial = nn.Sequential(
                    nn.Conv2d(f1, f2, kernel_size=(n_channels, 1), groups=f1, bias=False),
                    nn.BatchNorm2d(f2),
                    nn.ELU(),
                    nn.AvgPool2d(kernel_size=(1, 4)),
                    nn.Dropout(dropout),
                )
                self.separable = nn.Sequential(
                    nn.Conv2d(
                        f2, f2, kernel_size=(1, 16), padding=(0, 8), groups=f2, bias=False
                    ),
                    nn.Conv2d(f2, f2, kernel_size=(1, 1), bias=False),
                    nn.BatchNorm2d(f2),
                    nn.ELU(),
                    nn.AvgPool2d(kernel_size=(1, 8)),
                    nn.Dropout(dropout),
                )
                with _torch.no_grad():
                    dummy = _torch.zeros(1, 1, n_channels, n_samples)
                    feat = self._extract_features(dummy)
                    feat_dim = int(feat.shape[1])
                self.classifier = nn.Linear(feat_dim, n_classes)

            def _extract_features(self, x):
                x = self.temporal(x)
                x = self.spatial(x)
                x = self.separable(x)
                return x.flatten(start_dim=1)

            def forward(self, x, return_embedding: bool = False):
                emb = self._extract_features(x)
                logits = self.classifier(emb)
                if return_embedding:
                    return logits, emb
                return logits

        return _EEGNet()


class SpectrogramCNN:
    """Compact 2D CNN on 3-region STFT EEG spectrograms.

    Supports exact frequency-band occlusion importance (primary, zero smearing)
    and retains compatibility with Grad-CAM (Selvaraju et al., 2017).
    """

    def __new__(cls, in_channels: int = 3, n_classes: int = 2, dropout: float = 0.2):
        _torch, nn, _F, _ = _require_torch()

        class _SpecCNN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block1 = nn.Sequential(
                    nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(16),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                )
                self.block2 = nn.Sequential(
                    nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(32),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                )
                self.cam_layer = nn.Sequential(
                    nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(32),
                    nn.ReLU(),
                )
                self.pool = nn.AdaptiveAvgPool2d(1)
                self.dropout = nn.Dropout(dropout)
                self.classifier = nn.Linear(32, n_classes)

            def forward_features(self, x):
                x = self.block1(x)
                x = self.block2(x)
                return self.cam_layer(x)

            def forward(self, x, return_embedding: bool = False):
                fmap = self.forward_features(x)
                emb = self.pool(fmap).flatten(start_dim=1)
                logits = self.classifier(self.dropout(emb))
                if return_embedding:
                    return logits, emb
                return logits

        return _SpecCNN()


def _train_torch_classifier(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    X_test: np.ndarray,
    *,
    n_classes: int,
    seed: int,
    max_epochs: int,
    batch_size: int,
    lr: float,
    patience: int = 4,
    min_delta: float = 1e-3,
) -> dict[str, Any]:
    import os

    torch, nn, _F, (DataLoader, TensorDataset) = _require_torch()
    n_threads_env = os.environ.get("OPENNEURO_TORCH_THREADS")
    if n_threads_env and n_threads_env.isdigit():
        torch.set_num_threads(max(1, int(n_threads_env)))
    else:
        torch.set_num_threads(min(8, max(1, (os.cpu_count() or 4) // 4)))

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    device = torch.device("cpu")
    model = model.to(device)

    class_w = _balanced_class_weights(y_train, n_classes)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(class_w).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)

    train_ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64)),
    )
    gen = torch.Generator().manual_seed(int(seed))
    train_loader = DataLoader(train_ds, batch_size=int(batch_size), shuffle=True, generator=gen)

    has_val = X_val is not None and y_val is not None and len(X_val) > 0
    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale_epochs = 0

    val_x_np = np.ascontiguousarray(X_val, dtype=np.float32) if has_val else None
    val_y_np = np.ascontiguousarray(y_val, dtype=np.int64) if has_val else None
    eval_step = max(int(batch_size), 256)

    for _epoch in range(int(max_epochs)):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        if has_val and val_x_np is not None and val_y_np is not None:
            model.eval()
            val_loss_sum = 0.0
            val_n = 0
            with torch.no_grad():
                for start in range(0, len(val_x_np), eval_step):
                    xvb = torch.from_numpy(val_x_np[start : start + eval_step]).to(device)
                    yvb = torch.from_numpy(val_y_np[start : start + eval_step]).to(device)
                    bloss = float(criterion(model(xvb), yvb).item())
                    val_loss_sum += bloss * len(yvb)
                    val_n += len(yvb)
            val_loss = val_loss_sum / max(val_n, 1)
            if val_loss < best_val_loss - float(min_delta):
                best_val_loss = val_loss
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                stale_epochs = 0
            else:
                if val_loss <= best_val_loss:
                    best_val_loss = val_loss
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                stale_epochs += 1
                if patience > 0 and stale_epochs >= int(patience):
                    break
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def _infer(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits_parts: list[np.ndarray] = []
        emb_parts: list[np.ndarray] = []
        step = max(int(batch_size), 128)
        with torch.no_grad():
            for start in range(0, len(arr), step):
                xb = torch.from_numpy(
                    np.ascontiguousarray(arr[start : start + step], np.float32)
                ).to(device)
                lg, emb = model(xb, return_embedding=True)
                logits_parts.append(lg.cpu().numpy().astype(np.float64))
                emb_parts.append(emb.cpu().numpy().astype(np.float64))
        logits_np = np.concatenate(logits_parts, axis=0)
        emb_np = np.concatenate(emb_parts, axis=0)
        return logits_np, _softmax(logits_np), emb_np

    tr_logits, _tr_probs, tr_emb = _infer(X_train)
    te_logits, te_probs, te_emb = _infer(X_test)
    va_logits: np.ndarray | None = None
    va_probs: np.ndarray | None = None
    va_emb: np.ndarray | None = None
    if has_val and X_val is not None:
        va_logits, va_probs, va_emb = _infer(X_val)

    return {
        "model": model,
        "train_logits": tr_logits,
        "logits": te_logits,
        "probs": te_probs,
        "preds": np.argmax(te_probs, axis=1).astype(np.int64),
        "val_logits": va_logits,
        "val_probs": va_probs,
        "train_embeddings": tr_emb,
        "val_embeddings": va_emb,
        "test_embeddings": te_emb,
    }


_NORM_CHUNK_SIZE = 1024


def _chunked_channel_mean_std(
    arr: np.ndarray,
    axes: tuple[int, ...],
    *,
    chunk_size: int = _NORM_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-pass chunked per-channel mean/std in float64 without upcasting the full array."""
    n = int(arr.shape[0])
    step = max(1, int(chunk_size))
    out_shape = tuple(1 if i in axes else int(d) for i, d in enumerate(arr.shape))
    ch_sum = np.zeros(out_shape, dtype=np.float64)
    count = 0
    for start in range(0, n, step):
        chunk = np.asarray(arr[start : start + step], dtype=np.float64)
        ch_sum += chunk.sum(axis=axes, keepdims=True)
        count += int(chunk.shape[0])
    elems_per_channel = count * int(
        np.prod([arr.shape[ax] for ax in axes if ax != 0], dtype=np.int64)
    )
    mean = ch_sum / max(elems_per_channel, 1)

    ch_sq = np.zeros(out_shape, dtype=np.float64)
    for start in range(0, n, step):
        chunk = np.asarray(arr[start : start + step], dtype=np.float64)
        diff = chunk - mean
        ch_sq += np.square(diff).sum(axis=axes, keepdims=True)
    std = np.maximum(np.sqrt(ch_sq / max(elems_per_channel, 1)), 1e-12)
    return mean, std


def _normalize_to_float32(
    arr: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    add_singleton_axis: bool = False,
    inplace: bool = False,
    chunk_size: int = _NORM_CHUNK_SIZE,
) -> np.ndarray:
    """Normalize ``arr`` in float64 chunks into float32 (optionally in-place if owned)."""
    n = int(arr.shape[0])
    step = max(1, int(chunk_size))
    can_inplace = (
        inplace
        and arr.dtype == np.float32
        and arr.flags.writeable
        and arr.flags.c_contiguous
    )
    if can_inplace:
        for start in range(0, n, step):
            end = min(start + step, n)
            chunk = np.asarray(arr[start:end], dtype=np.float64)
            arr[start:end] = ((chunk - mean) / std).astype(np.float32)
        return arr[:, None, :, :] if add_singleton_axis else arr

    out_shape = (
        (n, 1, int(arr.shape[1]), int(arr.shape[2]))
        if add_singleton_axis
        else tuple(int(d) for d in arr.shape)
    )
    out = np.empty(out_shape, dtype=np.float32)
    for start in range(0, n, step):
        end = min(start + step, n)
        chunk = np.asarray(arr[start:end], dtype=np.float64)
        normed = ((chunk - mean) / std).astype(np.float32)
        if add_singleton_axis:
            out[start:end, 0] = normed
        else:
            out[start:end] = normed
    return out


def fit_predict_eegnet_torch(
    epochs_train: np.ndarray,
    y_train: np.ndarray,
    epochs_val: np.ndarray | None,
    y_val: np.ndarray | None,
    epochs_test: np.ndarray,
    n_classes: int,
    *,
    seed: int = 42,
    max_epochs: int = 15,
    batch_size: int = 256,
    lr: float = 2e-3,
    patience: int = 4,
    inplace: bool = False,
) -> dict[str, Any]:
    """Train compact PyTorch EEGNet (Lawhern et al., 2018) with train-fold normalization."""
    if epochs_train.ndim != 3 or epochs_test.ndim != 3:
        raise ValueError("Expected epochs arrays of shape (N, C, T).")

    mean, std = _chunked_channel_mean_std(epochs_train, axes=(0, 2))
    X_tr = _normalize_to_float32(
        epochs_train, mean, std, add_singleton_axis=True, inplace=inplace
    )
    X_te = _normalize_to_float32(
        epochs_test, mean, std, add_singleton_axis=True, inplace=inplace
    )
    X_va = (
        _normalize_to_float32(
            epochs_val, mean, std, add_singleton_axis=True, inplace=inplace
        )
        if epochs_val is not None and len(epochs_val) > 0
        else None
    )

    torch, _nn, _F, _ = _require_torch()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    n_channels, n_samples = int(epochs_train.shape[1]), int(epochs_train.shape[2])
    model = CompactEEGNet(n_channels=n_channels, n_samples=n_samples, n_classes=int(n_classes))
    out = _train_torch_classifier(
        model,
        X_tr,
        np.asarray(y_train, dtype=np.int64),
        X_va,
        np.asarray(y_val, dtype=np.int64) if y_val is not None and len(y_val) > 0 else None,
        X_te,
        n_classes=int(n_classes),
        seed=seed,
        max_epochs=max_epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
    )
    out.pop("model", None)
    return out


def compute_spectrogram_band_occlusion(
    model: Any,
    spec_test_norm: np.ndarray,
    y_test: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    n_classes: int = 2,
    bands: Sequence[tuple[str, float, float]] = OCCLUSION_BANDS,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compute exact Frequency-Band Occlusion Importance on ``SpectrogramCNN``.

    Replaces each exact Hz band ``[f_lo, f_hi)`` across all regions and time bins
    with ``0.0`` (the train-normalized mean) and reports ``delta_balanced_accuracy``
    and ``delta_roc_auc`` (baseline minus occluded) with zero spatial/bilinear smearing.
    """
    torch, _nn, _F, _ = _require_torch()
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    y = np.asarray(y_test, dtype=np.int64)
    X = np.ascontiguousarray(spec_test_norm, dtype=np.float32)
    if X.shape[0] == 0 or y.shape[0] == 0:
        return {
            "method": "frequency_band_occlusion",
            "status": "empty_eval",
            "n_samples_evaluated": 0,
            "bands": {},
        }

    model.eval()
    device = torch.device("cpu")

    def _predict_probs(arr: np.ndarray) -> np.ndarray:
        parts: list[np.ndarray] = []
        step = max(int(batch_size), 64)
        with torch.no_grad():
            for start in range(0, len(arr), step):
                xb = torch.from_numpy(
                    np.ascontiguousarray(arr[start : start + step], dtype=np.float32)
                ).to(device)
                lg = model(xb).cpu().numpy().astype(np.float64)
                parts.append(_softmax(lg))
        return np.concatenate(parts, axis=0)

    base_probs = _predict_probs(X)
    base_bal, base_auc = _safe_bal_acc_and_auc(y, base_probs, int(n_classes))

    band_results: dict[str, dict[str, float | int | None]] = {}
    for b_name, f_lo, f_hi in bands:
        mask = (freqs >= float(f_lo)) & (freqs < float(f_hi))
        if not np.any(mask) and b_name == "gamma" and float(freqs.max()) > 30.0:
            mask = (freqs >= float(f_lo)) & (freqs <= float(f_hi))
        if not np.any(mask):
            band_results[b_name] = {
                "f_lo_hz": float(f_lo),
                "f_hi_hz": float(f_hi),
                "n_freq_bins": 0,
                "occluded_balanced_accuracy": None,
                "delta_balanced_accuracy": None,
                "occluded_roc_auc": None,
                "delta_roc_auc": None,
            }
            continue
        X_occ = X.copy()
        X_occ[:, :, mask, :] = 0.0
        occ_probs = _predict_probs(X_occ)
        occ_bal, occ_auc = _safe_bal_acc_and_auc(y, occ_probs, int(n_classes))
        band_results[b_name] = {
            "f_lo_hz": float(f_lo),
            "f_hi_hz": float(f_hi),
            "n_freq_bins": int(np.count_nonzero(mask)),
            "occluded_balanced_accuracy": occ_bal,
            "delta_balanced_accuracy": float(base_bal - occ_bal),
            "occluded_roc_auc": occ_auc,
            "delta_roc_auc": (
                float(base_auc - occ_auc)
                if (base_auc is not None and occ_auc is not None)
                else None
            ),
        }

    return {
        "method": "frequency_band_occlusion",
        "status": "ok",
        "n_samples_evaluated": int(X.shape[0]),
        "baseline_balanced_accuracy": base_bal,
        "baseline_roc_auc": base_auc,
        "bands": band_results,
    }


def fit_predict_spec_cnn_with_occlusion(
    spec_train: np.ndarray,
    y_train: np.ndarray,
    spec_val: np.ndarray | None,
    y_val: np.ndarray | None,
    spec_test: np.ndarray,
    y_test: np.ndarray | None,
    n_classes: int,
    freqs_hz: np.ndarray,
    *,
    seed: int = 42,
    max_epochs: int = 12,
    batch_size: int = 256,
    lr: float = 2e-3,
    patience: int = 4,
    inplace: bool = False,
) -> dict[str, Any]:
    """Train compact 2D Spectrogram CNN (fit-on-train-only) + exact frequency-band occlusion."""
    if spec_train.ndim != 4 or spec_test.ndim != 4:
        raise ValueError("Expected spectrogram arrays of shape (N, C, H, W).")

    mean, std = _chunked_channel_mean_std(spec_train, axes=(0, 2, 3))
    X_tr = _normalize_to_float32(spec_train, mean, std, inplace=inplace)
    X_te = _normalize_to_float32(spec_test, mean, std, inplace=inplace)
    X_va = (
        _normalize_to_float32(spec_val, mean, std, inplace=inplace)
        if spec_val is not None and len(spec_val) > 0
        else None
    )

    torch, _nn, _F, _ = _require_torch()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    model = SpectrogramCNN(in_channels=int(spec_train.shape[1]), n_classes=int(n_classes))
    out = _train_torch_classifier(
        model,
        X_tr,
        np.asarray(y_train, dtype=np.int64),
        X_va,
        np.asarray(y_val, dtype=np.int64) if y_val is not None and len(y_val) > 0 else None,
        X_te,
        n_classes=int(n_classes),
        seed=seed,
        max_epochs=max_epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
    )
    trained_model = out.pop("model")
    if y_test is not None and len(y_test) > 0:
        out["band_occlusion"] = compute_spectrogram_band_occlusion(
            trained_model,
            X_te,
            np.asarray(y_test, dtype=np.int64),
            freqs_hz,
            n_classes=int(n_classes),
            batch_size=batch_size,
        )
    else:
        out["band_occlusion"] = {
            "method": "frequency_band_occlusion",
            "status": "skipped_no_y_test",
            "n_samples_evaluated": 0,
            "bands": {},
        }
    return out


def fit_predict_spec_cnn_with_gradcam(
    spec_train: np.ndarray,
    y_train: np.ndarray,
    spec_val: np.ndarray | None,
    y_val: np.ndarray | None,
    spec_test: np.ndarray,
    n_classes: int,
    freqs_hz: np.ndarray,
    *,
    y_test: np.ndarray | None = None,
    seed: int = 42,
    max_epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    gradcam_max_samples: int = 128,
) -> dict[str, Any]:
    """Compatibility wrapper calling ``fit_predict_spec_cnn_with_occlusion``."""
    del gradcam_max_samples
    return fit_predict_spec_cnn_with_occlusion(
        spec_train,
        y_train,
        spec_val,
        y_val,
        spec_test,
        y_test,
        n_classes,
        freqs_hz,
        seed=seed,
        max_epochs=max_epochs,
        batch_size=batch_size,
        lr=lr,
    )
