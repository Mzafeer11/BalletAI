"""
25-Joint Unified Skeleton Configuration for Ballet Motion Analysis.

This module defines the unified 25-joint skeleton format and provides
mapping functions to convert from various source formats (SMPL, COCO, etc.)
to our unified representation.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class JointInfo:
    """Information about a single joint."""
    index: int
    name: str
    parent: Optional[int]
    ballet_importance: int  # 1-3 stars


# ============================================
# Unified 25-Joint Ballet Skeleton
# ============================================

UNIFIED_SKELETON = {
    # Core/Spine
    0: JointInfo(0, "pelvis", None, 3),
    1: JointInfo(1, "spine_lower", 0, 2),
    2: JointInfo(2, "spine_middle", 1, 2),
    3: JointInfo(3, "spine_upper", 2, 3),
    4: JointInfo(4, "neck", 3, 2),
    5: JointInfo(5, "head", 4, 2),
    
    # Left Arm
    6: JointInfo(6, "left_shoulder", 3, 3),
    7: JointInfo(7, "left_elbow", 6, 2),
    8: JointInfo(8, "left_wrist", 7, 3),
    9: JointInfo(9, "left_hand", 8, 1),
    
    # Right Arm
    10: JointInfo(10, "right_shoulder", 3, 3),
    11: JointInfo(11, "right_elbow", 10, 2),
    12: JointInfo(12, "right_wrist", 11, 3),
    13: JointInfo(13, "right_hand", 12, 1),
    
    # Left Leg
    14: JointInfo(14, "left_hip", 0, 3),
    15: JointInfo(15, "left_knee", 14, 3),
    16: JointInfo(16, "left_ankle", 15, 3),
    17: JointInfo(17, "left_toe", 16, 3),
    
    # Right Leg
    18: JointInfo(18, "right_hip", 0, 3),
    19: JointInfo(19, "right_knee", 18, 3),
    20: JointInfo(20, "right_ankle", 19, 3),
    21: JointInfo(21, "right_toe", 20, 3),
    
    # Extras
    22: JointInfo(22, "left_collar", 3, 1),
    23: JointInfo(23, "right_collar", 3, 1),
    24: JointInfo(24, "nose", 5, 1),
}

# Skeleton edges for graph construction
SKELETON_EDGES = [
    # Spine chain
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 24),
    # Left arm
    (3, 22), (22, 6), (6, 7), (7, 8), (8, 9),
    # Right arm
    (3, 23), (23, 10), (10, 11), (11, 12), (12, 13),
    # Left leg
    (0, 14), (14, 15), (15, 16), (16, 17),
    # Right leg
    (0, 18), (18, 19), (19, 20), (20, 21),
]

# Joint names for feedback
JOINT_NAMES = {i: info.name for i, info in UNIFIED_SKELETON.items()}


# ============================================
# Source Format Definitions
# ============================================

# SMPL 24-joint format (used by AIST++, FineDance)
SMPL_JOINTS = {
    0: "pelvis",
    1: "left_hip",
    2: "right_hip",
    3: "spine1",
    4: "left_knee",
    5: "right_knee",
    6: "spine2",
    7: "left_ankle",
    8: "right_ankle",
    9: "spine3",
    10: "left_foot",
    11: "right_foot",
    12: "neck",
    13: "left_collar",
    14: "right_collar",
    15: "head",
    16: "left_shoulder",
    17: "right_shoulder",
    18: "left_elbow",
    19: "right_elbow",
    20: "left_wrist",
    21: "right_wrist",
    22: "left_hand",
    23: "right_hand",
}

# Mapping from SMPL to unified 25-joint format
SMPL_TO_UNIFIED = {
    0: 0,    # pelvis -> pelvis
    3: 1,    # spine1 -> spine_lower
    6: 2,    # spine2 -> spine_middle
    9: 3,    # spine3 -> spine_upper
    12: 4,   # neck -> neck
    15: 5,   # head -> head
    16: 6,   # left_shoulder -> left_shoulder
    18: 7,   # left_elbow -> left_elbow
    20: 8,   # left_wrist -> left_wrist
    22: 9,   # left_hand -> left_hand
    17: 10,  # right_shoulder -> right_shoulder
    19: 11,  # right_elbow -> right_elbow
    21: 12,  # right_wrist -> right_wrist
    23: 13,  # right_hand -> right_hand
    1: 14,   # left_hip -> left_hip
    4: 15,   # left_knee -> left_knee
    7: 16,   # left_ankle -> left_ankle
    10: 17,  # left_foot -> left_toe
    2: 18,   # right_hip -> right_hip
    5: 19,   # right_knee -> right_knee
    8: 20,   # right_ankle -> right_ankle
    11: 21,  # right_foot -> right_toe
    13: 22,  # left_collar -> left_collar
    14: 23,  # right_collar -> right_collar
}

# Imperial 21-joint format mapping
# Imperial joints: pelvis, spine, neck, head, l_shoulder, l_elbow, l_wrist,
#                  r_shoulder, r_elbow, r_wrist, l_hip, l_knee, l_ankle,
#                  r_hip, r_knee, r_ankle, l_toe, r_toe, l_hand, r_hand, nose
IMPERIAL_TO_UNIFIED = {
    0: 0,    # pelvis -> pelvis
    1: 2,    # spine -> spine_middle (single spine maps to middle)
    2: 4,    # neck -> neck
    3: 5,    # head -> head
    4: 6,    # left_shoulder -> left_shoulder
    5: 7,    # left_elbow -> left_elbow
    6: 8,    # left_wrist -> left_wrist
    7: 10,   # right_shoulder -> right_shoulder
    8: 11,   # right_elbow -> right_elbow
    9: 12,   # right_wrist -> right_wrist
    10: 14,  # left_hip -> left_hip
    11: 15,  # left_knee -> left_knee
    12: 16,  # left_ankle -> left_ankle
    13: 18,  # right_hip -> right_hip
    14: 19,  # right_knee -> right_knee
    15: 20,  # right_ankle -> right_ankle
    16: 17,  # left_toe -> left_toe
    17: 21,  # right_toe -> right_toe
    18: 9,   # left_hand -> left_hand
    19: 13,  # right_hand -> right_hand
    20: 24,  # nose -> nose
}


class JointMapper:
    """
    Maps joints from various source formats to the unified 25-joint format.
    """
    
    def __init__(self, source_format: str = "smpl"):
        """
        Initialize joint mapper.
        
        Args:
            source_format: Source skeleton format ("smpl", "coco", "imperial", "custom")
        """
        self.source_format = source_format
        self.mapping = self._get_mapping(source_format)
        
    def _get_mapping(self, source_format: str) -> Dict[int, int]:
        """Get mapping dictionary for source format."""
        if source_format == "smpl":
            return SMPL_TO_UNIFIED
        elif source_format == "imperial":
            return IMPERIAL_TO_UNIFIED
        elif source_format == "coco":
            return self._get_coco_mapping()
        elif source_format == "custom":
            return self._get_custom_mapping()
        else:
            raise ValueError(f"Unknown source format: {source_format}")
    
    def _get_coco_mapping(self) -> Dict[int, int]:
        """COCO 17-joint format mapping (incomplete, needs interpolation)."""
        return {
            0: 24,   # nose -> nose
            5: 6,    # left_shoulder -> left_shoulder
            6: 10,   # right_shoulder -> right_shoulder
            7: 7,    # left_elbow -> left_elbow
            8: 11,   # right_elbow -> right_elbow
            9: 8,    # left_wrist -> left_wrist
            10: 12,  # right_wrist -> right_wrist
            11: 14,  # left_hip -> left_hip
            12: 18,  # right_hip -> right_hip
            13: 15,  # left_knee -> left_knee
            14: 19,  # right_knee -> right_knee
            15: 16,  # left_ankle -> left_ankle
            16: 20,  # right_ankle -> right_ankle
        }
    
    def _get_custom_mapping(self) -> Dict[int, int]:
        """Custom format - identity mapping (assumes already 25 joints)."""
        return {i: i for i in range(25)}
    
    def map_joints(self, skeleton: np.ndarray) -> np.ndarray:
        """
        Map skeleton from source format to unified 25-joint format.
        
        Args:
            skeleton: Source skeleton array, shape (T, J_src, C) or (J_src, C)
            
        Returns:
            Mapped skeleton, shape (T, 25, C) or (25, C)
        """
        # Handle both single frame and sequence
        single_frame = skeleton.ndim == 2
        if single_frame:
            skeleton = skeleton[np.newaxis, ...]  # (1, J, C)
        
        T, J_src, C = skeleton.shape
        
        # Initialize output with zeros
        output = np.zeros((T, 25, C), dtype=skeleton.dtype)
        
        # Map available joints
        for src_idx, tgt_idx in self.mapping.items():
            if src_idx < J_src:
                output[:, tgt_idx] = skeleton[:, src_idx]
        
        # Interpolate missing joints
        output = self._interpolate_missing(output, skeleton)
        
        if single_frame:
            output = output[0]  # Remove batch dimension
        
        return output
    
    def _interpolate_missing(self, output: np.ndarray, source: np.ndarray) -> np.ndarray:
        """Interpolate missing joints from nearby joints."""
        T = output.shape[0]
        
        # Handle nose (24) if not mapped - use head position
        if not np.any(output[:, 24]):
            output[:, 24] = output[:, 5]  # Use head
        
        # Handle collar bones if not mapped
        if not np.any(output[:, 22]) and np.any(output[:, 6]):  # left_collar from shoulder
            output[:, 22] = 0.5 * (output[:, 3] + output[:, 6])
        if not np.any(output[:, 23]) and np.any(output[:, 10]):  # right_collar from shoulder
            output[:, 23] = 0.5 * (output[:, 3] + output[:, 10])
        
        # Handle toes if not mapped - offset from ankles
        if not np.any(output[:, 17]) and np.any(output[:, 16]):  # left_toe
            # Estimate toe position ahead of ankle
            ankle = output[:, 16]
            knee = output[:, 15]
            direction = ankle - knee
            direction = direction / (np.linalg.norm(direction, axis=-1, keepdims=True) + 1e-8)
            output[:, 17] = ankle + 0.1 * direction
        
        if not np.any(output[:, 21]) and np.any(output[:, 20]):  # right_toe
            ankle = output[:, 20]
            knee = output[:, 19]
            direction = ankle - knee
            direction = direction / (np.linalg.norm(direction, axis=-1, keepdims=True) + 1e-8)
            output[:, 21] = ankle + 0.1 * direction
        
        return output
    
    def get_adjacency_matrix(self) -> np.ndarray:
        """
        Get adjacency matrix for the unified skeleton graph.
        
        Returns:
            Adjacency matrix of shape (25, 25)
        """
        adj = np.zeros((25, 25), dtype=np.float32)
        
        for i, j in SKELETON_EDGES:
            adj[i, j] = 1
            adj[j, i] = 1  # Undirected graph
        
        # Add self-loops
        adj += np.eye(25, dtype=np.float32)
        
        return adj
    
    def get_normalized_adjacency(self) -> np.ndarray:
        """
        Get normalized adjacency matrix for GCN.
        
        Returns:
            Normalized adjacency matrix of shape (25, 25)
        """
        adj = self.get_adjacency_matrix()
        
        # Degree matrix
        d = np.sum(adj, axis=1)
        d_inv_sqrt = np.power(d, -0.5)
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0
        d_mat_inv_sqrt = np.diag(d_inv_sqrt)
        
        # Symmetric normalization: D^(-1/2) * A * D^(-1/2)
        norm_adj = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
        
        return norm_adj.astype(np.float32)


def get_joint_groups() -> Dict[str, List[int]]:
    """
    Get joint groups for analysis.
    
    Returns:
        Dictionary mapping group names to joint indices
    """
    return {
        "spine": [0, 1, 2, 3, 4, 5, 24],
        "left_arm": [22, 6, 7, 8, 9],
        "right_arm": [23, 10, 11, 12, 13],
        "left_leg": [14, 15, 16, 17],
        "right_leg": [18, 19, 20, 21],
        "upper_body": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 22, 23, 24],
        "lower_body": [0, 14, 15, 16, 17, 18, 19, 20, 21],
        "extremities": [8, 9, 12, 13, 16, 17, 20, 21],  # Wrists, hands, ankles, toes
    }


def get_mirror_mapping() -> Dict[int, int]:
    """
    Get mapping for mirroring skeleton (left <-> right).
    
    Returns:
        Dictionary mapping joint indices for mirroring
    """
    return {
        # Left arm <-> Right arm
        6: 10, 10: 6,
        7: 11, 11: 7,
        8: 12, 12: 8,
        9: 13, 13: 9,
        22: 23, 23: 22,
        # Left leg <-> Right leg
        14: 18, 18: 14,
        15: 19, 19: 15,
        16: 20, 20: 16,
        17: 21, 21: 17,
        # Symmetric joints stay same
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 24: 24,
    }
