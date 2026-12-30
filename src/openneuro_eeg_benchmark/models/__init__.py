"""Fit-on-train-only classical and PyTorch EEG baseline models."""

from .baselines import (
    CompactEEGNet,
    SpectrogramCNN,
    fit_predict_eegnet_torch,
    fit_predict_logreg,
    fit_predict_spec_cnn_with_gradcam,
)

__all__ = [
    "CompactEEGNet",
    "SpectrogramCNN",
    "fit_predict_eegnet_torch",
    "fit_predict_logreg",
    "fit_predict_spec_cnn_with_gradcam",
]
