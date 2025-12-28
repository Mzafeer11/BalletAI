"""
CTR-GCN: Channel-wise Topology Refinement Graph Convolution.

Based on official ICCV2021 implementation:
https://github.com/Uason-Chen/CTR-GCN

Paper: "Channel-wise Topology Refinement Graph Convolution 
       for Skeleton-Based Action Recognition"
"""

from .ctrgcn import CTRGCN
from .graph import Graph

__all__ = ['CTRGCN', 'Graph']
