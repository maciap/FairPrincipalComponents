"""Baselines for fair PCA."""

from .bicriteria import bicriteria
from .fair_pca_sdp import fair_pca_sdp

__all__ = ["bicriteria", "fair_pca_sdp"]
