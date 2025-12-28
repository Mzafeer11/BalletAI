"""
PyTorch Models for Ballet Motion Analysis.

This package contains:
- CTR-GCN: Channel-wise Topology Refinement GCN (from official ICCV2021 repo)
- BalletAnalyzer: Full model with analysis heads
"""

from .ballet_analyzer import BalletMotionAnalyzer
from .ctrgcn import CTRGCN

__all__ = ['BalletMotionAnalyzer', 'CTRGCN']
