"""
AIST++ Dataset Loader.

AIST++ is a large-scale dance motion dataset with:
- SMPL body model parameters
- 3D joint positions (computed from SMPL)
- Multiple dance genres
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class AISTLoader:
    """
    Loader for AIST++ dance motion dataset.
    
    AIST++ stores motion data as pickle files containing SMPL parameters.
    We compute 3D joint positions using simplified SMPL forward kinematics.
    """
    
    # SMPL joint indices (24 joints)
    SMPL_JOINT_NAMES = [
        "pelvis", "left_hip", "right_hip", "spine1", "left_knee",
        "right_knee", "spine2", "left_ankle", "right_ankle", "spine3",
        "left_foot", "right_foot", "neck", "left_collar", "right_collar",
        "head", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand"
    ]
    
    # Joint parent indices for SMPL skeleton
    SMPL_PARENTS = [
        -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21
    ]
    
    # Default bone lengths (approximate, in meters)
    DEFAULT_BONE_LENGTHS = {
        0: 0.0,      # pelvis (root)
        1: 0.1,      # left_hip
        2: 0.1,      # right_hip
        3: 0.15,     # spine1
        4: 0.4,      # left_knee
        5: 0.4,      # right_knee
        6: 0.15,     # spine2
        7: 0.4,      # left_ankle
        8: 0.4,      # right_ankle
        9: 0.15,     # spine3
        10: 0.1,     # left_foot
        11: 0.1,     # right_foot
        12: 0.15,    # neck
        13: 0.1,     # left_collar
        14: 0.1,     # right_collar
        15: 0.15,    # head
        16: 0.15,    # left_shoulder
        17: 0.15,    # right_shoulder
        18: 0.25,    # left_elbow
        19: 0.25,    # right_elbow
        20: 0.25,    # left_wrist
        21: 0.25,    # right_wrist
        22: 0.1,     # left_hand
        23: 0.1,     # right_hand
    }
    
    def __init__(self, data_dir: str, fps: int = 60):
        """
        Initialize AIST++ loader.
        
        Args:
            data_dir: Path to AIST++ data directory
            fps: Source FPS of AIST++ (default 60)
        """
        self.data_dir = Path(data_dir)
        self.fps = fps
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"AIST++ directory not found: {self.data_dir}")
    
    def list_files(self) -> List[Path]:
        """List all motion files in the dataset."""
        return sorted(self.data_dir.glob("*.pkl"))
    
    def load_file(self, filepath: Path) -> Optional[np.ndarray]:
        """
        Load a single motion file and extract 3D joint positions.
        
        Args:
            filepath: Path to .pkl file
            
        Returns:
            Motion array of shape (T, 24, 3) or None if loading fails
        """
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            if not isinstance(data, dict):
                logger.warning(f"Unexpected data type in {filepath}: {type(data)}")
                return None
            
            # AIST++ format: smpl_poses (T, 72), smpl_trans (T, 3)
            if 'smpl_poses' not in data:
                logger.warning(f"No smpl_poses in {filepath}")
                return None
            
            smpl_poses = np.array(data['smpl_poses'])  # (T, 72) - 24 joints * 3 axis-angle
            smpl_trans = np.array(data.get('smpl_trans', np.zeros((len(smpl_poses), 3))))  # (T, 3)
            
            # Convert axis-angle rotations to 3D joint positions
            joints = self._smpl_to_joints(smpl_poses, smpl_trans)
            
            logger.debug(f"Loaded {filepath.name}: shape {joints.shape}")
            return joints
            
        except Exception as e:
            logger.error(f"Error loading {filepath}: {e}")
            return None
    
    def _smpl_to_joints(self, poses: np.ndarray, trans: np.ndarray) -> np.ndarray:
        """
        Convert SMPL pose parameters to 3D joint positions.
        
        This is a simplified forward kinematics that uses local rotations
        to estimate joint positions. For production, use proper SMPL model.
        
        Args:
            poses: SMPL pose parameters, shape (T, 72)
            trans: Root translation, shape (T, 3)
            
        Returns:
            Joint positions, shape (T, 24, 3)
        """
        T = poses.shape[0]
        num_joints = 24
        
        # Reshape poses to (T, 24, 3) axis-angle
        poses = poses.reshape(T, num_joints, 3)
        
        # Initialize joint positions
        joints = np.zeros((T, num_joints, 3))
        
        # Apply forward kinematics
        for t in range(T):
            joints[t] = self._forward_kinematics(poses[t], trans[t])
        
        return joints
    
    def _forward_kinematics(self, pose: np.ndarray, trans: np.ndarray) -> np.ndarray:
        """
        Compute joint positions from pose using forward kinematics.
        
        Args:
            pose: Axis-angle rotations, shape (24, 3)
            trans: Root translation, shape (3,)
            
        Returns:
            Joint positions, shape (24, 3)
        """
        num_joints = 24
        joints = np.zeros((num_joints, 3))
        
        # Root position
        joints[0] = trans
        
        # Compute positions using kinematic chain
        for j in range(1, num_joints):
            parent = self.SMPL_PARENTS[j]
            
            # Get rotation matrix from axis-angle
            rot = self._axis_angle_to_rotation_matrix(pose[j])
            
            # Bone direction (initially pointing up in local frame)
            bone_length = self.DEFAULT_BONE_LENGTHS[j]
            local_offset = np.array([0, bone_length, 0])
            
            # Apply rotation and add to parent
            rotated_offset = rot @ local_offset
            joints[j] = joints[parent] + rotated_offset
        
        return joints
    
    def _axis_angle_to_rotation_matrix(self, axis_angle: np.ndarray) -> np.ndarray:
        """
        Convert axis-angle to rotation matrix using Rodrigues formula.
        
        Args:
            axis_angle: Axis-angle rotation vector, shape (3,)
            
        Returns:
            Rotation matrix, shape (3, 3)
        """
        angle = np.linalg.norm(axis_angle)
        
        if angle < 1e-6:
            return np.eye(3)
        
        axis = axis_angle / angle
        
        # Rodrigues formula
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        
        return R
    
    def load_all(self, max_files: Optional[int] = None) -> List[Tuple[str, np.ndarray]]:
        """
        Load all motion files.
        
        Args:
            max_files: Maximum number of files to load (None for all)
            
        Returns:
            List of (filename, motion_array) tuples
        """
        files = self.list_files()
        if max_files:
            files = files[:max_files]
        
        results = []
        for filepath in files:
            motion = self.load_file(filepath)
            if motion is not None:
                results.append((filepath.stem, motion))
        
        logger.info(f"Loaded {len(results)}/{len(files)} AIST++ files")
        return results
    
    def get_metadata(self, filename: str) -> Dict[str, Any]:
        """
        Extract metadata from AIST++ filename.
        
        AIST++ filename format: g{genre}_s{situation}_c{camera}_d{dancer}_m{music}_ch{choreography}.pkl
        """
        parts = filename.split('_')
        metadata = {}
        
        for part in parts:
            if part.startswith('g'):
                metadata['genre'] = part[1:]
            elif part.startswith('s'):
                metadata['situation'] = part[1:]
            elif part.startswith('c') and len(part) <= 5:
                metadata['camera'] = part[1:]
            elif part.startswith('d'):
                metadata['dancer'] = part[1:]
            elif part.startswith('m'):
                metadata['music'] = part[1:]
            elif part.startswith('ch'):
                metadata['choreography'] = part[2:]
        
        return metadata
    
    @property
    def num_joints(self) -> int:
        """Number of joints in AIST++ format."""
        return 24
    
    @property
    def joint_format(self) -> str:
        """Joint format identifier."""
        return "smpl"
