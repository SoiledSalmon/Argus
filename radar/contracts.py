"""Contract v2 between data types (radar/sar, radar/signal) and the platform (radar/core, app).

v2 (D12) adds experimental protocols (`split`), per-source Friend/Foe notes, feature groups for ablations,
training metadata and a source description. All additions have defaults, so v1 callers keep working.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import matplotlib.figure
import numpy as np
import torch


@dataclass
class DataBundle:
    X_train: np.ndarray          # raw samples, shape/dtype owned by the data type
    y_train: np.ndarray          # (N_train,) int64, values 0..n_classes-1
    X_test: np.ndarray
    y_test: np.ndarray           # (N_test,) int64
    class_names: list[str]       # index = label
    foe_classes: frozenset[str]  # subset of class_names (D6)
    X_test_clean: np.ndarray | None = None          # same shape as X_test; None for real data (D9)
    meta_test: dict[str, np.ndarray] = field(default_factory=dict)  # each (N_test,), numeric
    meta_train: dict[str, np.ndarray] = field(default_factory=dict)  # each (N_train,), numeric; informational
    source_note: str = ""        # what the data is and which protocol split it, for the app and report


class DataType(ABC):
    name: str                    # "sar" | "signal"
    perturbation: str            # axis label, e.g. "speckle strength", "SNR (dB)"
    levels: list[float]          # robustness sweep values, in plotting order
    splits: dict[str, list[str]]  # source -> protocols it supports; "standard" first
    foe_note: dict[str, str]     # source -> one line on its Friend/Foe grouping (arbitrary, D6)
    feature_groups: dict[str, slice]  # named column ranges of features(X), for ablations

    @abstractmethod
    def load(self, source: str = "synthetic", seed: int = 0, split: str = "standard") -> DataBundle:
        """Same seed -> same bundle. Unknown source or split -> ValueError.
        Known source whose files are missing -> FileNotFoundError naming the folder and how to get the data."""

    @abstractmethod
    def features(self, X: np.ndarray) -> np.ndarray:
        """Raw samples (N, ...) -> handcrafted features (N, F) float32."""

    @abstractmethod
    def to_cnn_input(self, X: np.ndarray) -> np.ndarray:
        """Raw samples (N, ...) -> normalised CNN input (N, C, H, W) float32 numpy."""

    @abstractmethod
    def build_cnn(self, n_classes: int) -> torch.nn.Module:
        """Fresh model mapping (N, C, H, W) -> logits (N, n_classes)."""

    @abstractmethod
    def perturb(self, X: np.ndarray, level: float, seed: int) -> np.ndarray:
        """Apply noise at absolute `level`; same shape/dtype as X; deterministic for a fixed seed."""

    @abstractmethod
    def render(self, x: np.ndarray) -> matplotlib.figure.Figure:
        """Figure of one raw sample (no batch dimension)."""
