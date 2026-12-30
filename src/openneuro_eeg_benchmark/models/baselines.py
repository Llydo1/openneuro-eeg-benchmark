"""Strictly fit-on-train-only baselines: LogReg, CompactEEGNet, and SpectrogramCNN + Grad-CAM."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _balanced_class_weights(y_train: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    total = float(y_train.shape[0])
    weights = np.where(counts > 0.0, total / (n_classes * np.maximum(counts, 1.0)), 1.0)
    return weights.astype(np.float32)


def fit_predict_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None,
    X_test: np.ndarray,
    *,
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

    def _to_logits(X_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dec = np.asarray(clf.decision_function(X_scaled), dtype=np.float64)
        # Binary logits [-d/2, +d/2] so softmax matches sigmoid(d).
        logits = np.column_stack([-0.5 * dec, 0.5 * dec]) if dec.ndim == 1 else dec
        probs = _softmax(logits)
        return logits, probs

    test_logits, test_probs = _to_logits(X_te)
    val_logits: np.ndarray | None = None
    val_probs: np.ndarray | None = None
    if X_va is not None:
        val_logits, val_probs = _to_logits(X_va)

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
    }


def _require_torch() -> tuple[Any, Any, Any, Any]:
    import os
    import tempfile

    # Work around PyTorch 2.12 lazy dynamo import calling getpass.getuser()
    # when neither TORCHINDUCTOR_CACHE_DIR nor USERNAME is set in headless envs.
    if not os.environ.get("TORCHINDUCTOR_CACHE_DIR"):
        cache_dir = os.path.join(tempfile.gettempdir(), "torchinductor_cache")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    return torch, nn, F, (DataLoader, TensorDataset)


class CompactEEGNet:
    """Factory wrapper creating a compact PyTorch depthwise-separable EEGNet module."""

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
    """Factory wrapper creating a compact 2D CNN on 3-region EEG spectrograms with Grad-CAM."""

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
) -> dict[str, Any]:
    torch, nn, _F, (DataLoader, TensorDataset) = _require_torch()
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

    if has_val:
        X_va_t = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32)).to(device)
        y_va_t = torch.from_numpy(np.ascontiguousarray(y_val, dtype=np.int64)).to(device)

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

        if has_val:
            model.eval()
            with torch.no_grad():
                val_logits_t = model(X_va_t)
                val_loss = float(criterion(val_logits_t, y_va_t).item())
            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    def _infer(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        logits_parts: list[np.ndarray] = []
        emb_parts: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(arr), max(int(batch_size), 128)):
                xb = torch.from_numpy(
                    np.ascontiguousarray(arr[start : start + max(int(batch_size), 128)], np.float32)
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


def fit_predict_eegnet_torch(
    epochs_train: np.ndarray,
    y_train: np.ndarray,
    epochs_val: np.ndarray | None,
    y_val: np.ndarray | None,
    epochs_test: np.ndarray,
    n_classes: int,
    *,
    seed: int = 42,
    max_epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Train compact PyTorch EEGNet with strictly train-fold channel normalization."""
    tr = np.asarray(epochs_train, dtype=np.float64)
    te = np.asarray(epochs_test, dtype=np.float64)
    if tr.ndim != 3 or te.ndim != 3:
        raise ValueError("Expected epochs arrays of shape (N, C, T).")

    # Normalize strictly using training fold statistics only.
    mean = tr.mean(axis=(0, 2), keepdims=True)
    std = np.maximum(tr.std(axis=(0, 2), keepdims=True), 1e-12)

    X_tr = ((tr - mean) / std)[:, None, :, :].astype(np.float32)
    X_te = ((te - mean) / std)[:, None, :, :].astype(np.float32)
    X_va = (
        ((np.asarray(epochs_val, dtype=np.float64) - mean) / std)[:, None, :, :].astype(np.float32)
        if epochs_val is not None and len(epochs_val) > 0
        else None
    )

    n_channels, n_samples = tr.shape[1], tr.shape[2]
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
    )
    out.pop("model", None)
    return out


def compute_spectrogram_gradcam(
    model: Any,
    spec_test_norm: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    max_samples: int = 128,
) -> dict[str, Any]:
    """Compute positive Grad-CAM attribution fraction in 1-30 Hz vs 30-45 Hz bands."""
    torch, _nn, F, _ = _require_torch()
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    n_eval = min(len(spec_test_norm), int(max_samples))
    if n_eval == 0:
        return {
            "physio_1_30hz_frac": None,
            "emg_30_45hz_frac": None,
            "other_frac": None,
            "n_samples_evaluated": 0,
            "n_samples_with_salience": 0,
        }

    model.eval()
    target_h, target_w = int(spec_test_norm.shape[2]), int(spec_test_norm.shape[3])
    physio_mask = (freqs >= 1.0) & (freqs <= 30.0)
    emg_mask = (freqs > 30.0) & (freqs <= 45.0)

    physio_fracs: list[float] = []
    emg_fracs: list[float] = []
    other_fracs: list[float] = []
    freq_profile = np.zeros(target_h, dtype=np.float64)
    n_with_salience = 0

    for i in range(n_eval):
        x = torch.from_numpy(
            np.ascontiguousarray(spec_test_norm[i : i + 1], dtype=np.float32)
        ).requires_grad_(True)
        model.zero_grad(set_to_none=True)
        fmap = model.forward_features(x)
        fmap.retain_grad()
        emb = model.pool(fmap).flatten(start_dim=1)
        logits = model.classifier(emb)
        pred_cls = int(logits.argmax(dim=1).item())
        score = logits[0, pred_cls]
        score.backward()

        grads = fmap.grad
        if grads is None:
            continue
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * fmap).sum(dim=1, keepdim=True))
        cam_up = F.interpolate(
            cam, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        cam_np = cam_up.detach().cpu().numpy()[0, 0].astype(np.float64)
        freq_energy = cam_np.sum(axis=1)
        total = float(freq_energy.sum())
        if total > 0.0 and np.isfinite(total):
            n_with_salience += 1
            p_frac = float(freq_energy[physio_mask].sum() / total)
            e_frac = float(freq_energy[emg_mask].sum() / total) if np.any(emg_mask) else 0.0
            physio_fracs.append(p_frac)
            emg_fracs.append(e_frac)
            other_fracs.append(max(0.0, 1.0 - p_frac - e_frac))
            freq_profile += freq_energy / total

    if n_with_salience == 0:
        return {
            "physio_1_30hz_frac": None,
            "emg_30_45hz_frac": None,
            "other_frac": None,
            "n_samples_evaluated": n_eval,
            "n_samples_with_salience": 0,
            "band_profile_hz": [],
        }

    mean_profile = (freq_profile / n_with_salience).tolist()
    return {
        "physio_1_30hz_frac": float(np.mean(physio_fracs)),
        "emg_30_45hz_frac": float(np.mean(emg_fracs)),
        "other_frac": float(np.mean(other_fracs)),
        "n_samples_evaluated": n_eval,
        "n_samples_with_salience": n_with_salience,
        "band_profile_hz": [
            {"freq_hz": float(f), "salience_frac": float(s)}
            for f, s in zip(freqs, mean_profile, strict=True)
        ],
    }


def fit_predict_spec_cnn_with_gradcam(
    spec_train: np.ndarray,
    y_train: np.ndarray,
    spec_val: np.ndarray | None,
    y_val: np.ndarray | None,
    spec_test: np.ndarray,
    n_classes: int,
    freqs_hz: np.ndarray,
    *,
    seed: int = 42,
    max_epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    gradcam_max_samples: int = 128,
) -> dict[str, Any]:
    """Train compact 2D Spectrogram CNN (fit-on-train-only) and compute Grad-CAM band fractions."""
    tr = np.asarray(spec_train, dtype=np.float64)
    te = np.asarray(spec_test, dtype=np.float64)
    if tr.ndim != 4 or te.ndim != 4:
        raise ValueError("Expected spectrogram arrays of shape (N, C, H, W).")

    mean = tr.mean(axis=(0, 2, 3), keepdims=True)
    std = np.maximum(tr.std(axis=(0, 2, 3), keepdims=True), 1e-12)

    X_tr = ((tr - mean) / std).astype(np.float32)
    X_te = ((te - mean) / std).astype(np.float32)
    X_va = (
        ((np.asarray(spec_val, dtype=np.float64) - mean) / std).astype(np.float32)
        if spec_val is not None and len(spec_val) > 0
        else None
    )

    model = SpectrogramCNN(in_channels=int(tr.shape[1]), n_classes=int(n_classes))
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
    )
    trained_model = out.pop("model")
    out["gradcam"] = compute_spectrogram_gradcam(
        trained_model,
        X_te,
        freqs_hz,
        max_samples=gradcam_max_samples,
    )
    return out
