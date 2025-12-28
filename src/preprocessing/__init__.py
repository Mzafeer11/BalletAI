"""
Preprocessing module for Ballet Motion Analysis System.

This module handles:
- Loading raw skeleton data from multiple datasets
- Mapping joints to unified 25-joint format
- Normalization (root centering, scaling, orientation)
- Temporal resampling to fixed frame count
"""

from .preprocess import preprocess_all
from .normalizers import (
    root_center,
    scale_normalize,
    orient_normalize,
    temporal_resample
)
from .joint_mapper import JointMapper, UNIFIED_SKELETON

__all__ = [
    'preprocess_all',
    'root_center',
    'scale_normalize', 
    'orient_normalize',
    'temporal_resample',
    'JointMapper',
    'UNIFIED_SKELETON'
]
