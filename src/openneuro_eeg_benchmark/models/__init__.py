"""Fit-on-train-only classical and PyTorch EEG baseline models."""

from .baselines import (
    CompactEEGNet,
    SpectrogramCNN,
    fit_predict_eegnet_torch,
    fit_predict_logreg,
)

__all__ = [
    "CompactEEGNet",
    "SpectrogramCNN",
    "fit_predict_eegnet_torch",
    "fit_predict_logreg",
]
