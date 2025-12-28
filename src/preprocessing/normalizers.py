"""
Normalization functions for skeleton motion data.

This module provides:
- Root centering (pelvis as origin)
- Scale normalization (by leg length)
- Orientation normalization (facing forward)
- Temporal resampling (to fixed frame count)
"""

import numpy as np
from scipy.interpolate import interp1d
from typing import Tuple, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


def root_center(skeleton: np.ndarray, root_joint: int = 0) -> np.ndarray:
    """
    Center skeleton by subtracting root joint position.
    
    Args:
        skeleton: Skeleton array of shape (T, J, C) or (J, C)
        root_joint: Index of root joint (default: 0 = pelvis)
        
    Returns:
        Centered skeleton with root at origin
    """
    single_frame = skeleton.ndim == 2
    if single_frame:
        skeleton = skeleton[np.newaxis, ...]
    
    # Get root position for each frame
    root_pos = skeleton[:, root_joint:root_joint+1, :]  # (T, 1, C)
    
    # Center skeleton
    centered = skeleton - root_pos
    
    if single_frame:
        centered = centered[0]
    
    return centered


def scale_normalize(
    skeleton: np.ndarray,
    hip_joint: int = 0,
    ankle_left: int = 16,
    ankle_right: int = 20,
    target_scale: float = 1.0
) -> Tuple[np.ndarray, float]:
    """
    Normalize skeleton scale by leg length.
    
    Args:
        skeleton: Skeleton array of shape (T, J, C)
        hip_joint: Index of hip/pelvis joint
        ankle_left: Index of left ankle
        ankle_right: Index of right ankle
        target_scale: Target scale for normalized skeleton
        
    Returns:
        Tuple of (normalized skeleton, scale factor)
    """
    single_frame = skeleton.ndim == 2
    if single_frame:
        skeleton = skeleton[np.newaxis, ...]
    
    # Compute leg lengths for each frame
    left_leg = np.linalg.norm(
        skeleton[:, ankle_left] - skeleton[:, hip_joint], 
        axis=-1
    )
    right_leg = np.linalg.norm(
        skeleton[:, ankle_right] - skeleton[:, hip_joint],
        axis=-1
    )
    
    # Average leg length across frames
    avg_leg_length = np.mean((left_leg + right_leg) / 2)
    
    # Avoid division by zero
    if avg_leg_length < 1e-6:
        logger.warning("Very small leg length detected, using default scale")
        avg_leg_length = 1.0
    
    # Compute scale factor
    scale_factor = target_scale / avg_leg_length
    
    # Scale skeleton
    normalized = skeleton * scale_factor
    
    if single_frame:
        normalized = normalized[0]
    
    return normalized, scale_factor


def orient_normalize(
    skeleton: np.ndarray,
    hip_joint: int = 0,
    spine_joint: int = 3,
    shoulder_left: int = 6,
    shoulder_right: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Normalize skeleton orientation so dancer faces forward (+Z axis).
    
    Args:
        skeleton: Skeleton array of shape (T, J, C) where C=3
        hip_joint: Index of hip/pelvis joint
        spine_joint: Index of spine joint
        shoulder_left: Index of left shoulder
        shoulder_right: Index of right shoulder
        
    Returns:
        Tuple of (rotated skeleton, rotation matrices per frame)
    """
    single_frame = skeleton.ndim == 2
    if single_frame:
        skeleton = skeleton[np.newaxis, ...]
    
    T, J, C = skeleton.shape
    assert C == 3, "Orientation normalization requires 3D coordinates"
    
    rotated = np.zeros_like(skeleton)
    rotation_matrices = np.zeros((T, 3, 3))
    
    for t in range(T):
        pose = skeleton[t]
        
        # Compute facing direction from shoulders
        left_shoulder = pose[shoulder_left]
        right_shoulder = pose[shoulder_right]
        
        # Shoulder vector (left to right)
        shoulder_vec = right_shoulder - left_shoulder
        shoulder_vec[2] = 0  # Project to XY plane
        
        # Normalize
        shoulder_norm = np.linalg.norm(shoulder_vec)
        if shoulder_norm < 1e-6:
            # Fallback to identity rotation
            rotation_matrices[t] = np.eye(3)
            rotated[t] = pose
            continue
        
        shoulder_vec = shoulder_vec / shoulder_norm
        
        # Facing direction is perpendicular to shoulder vector
        # We want facing direction to align with +Z
        facing = np.array([-shoulder_vec[1], shoulder_vec[0], 0])
        
        # Target facing direction
        target = np.array([0, 0, 1])
        
        # Compute rotation matrix (around Y axis primarily)
        rot_matrix = _rotation_matrix_from_vectors(facing, target)
        
        # Apply rotation
        rotated[t] = (rot_matrix @ pose.T).T
        rotation_matrices[t] = rot_matrix
    
    if single_frame:
        rotated = rotated[0]
        rotation_matrices = rotation_matrices[0]
    
    return rotated, rotation_matrices


def _rotation_matrix_from_vectors(vec1: np.ndarray, vec2: np.ndarray) -> np.ndarray:
    """
    Compute rotation matrix to align vec1 with vec2.
    
    Uses Rodrigues' rotation formula.
    """
    # Normalize vectors
    a = vec1 / (np.linalg.norm(vec1) + 1e-8)
    b = vec2 / (np.linalg.norm(vec2) + 1e-8)
    
    # Cross product (rotation axis)
    v = np.cross(a, b)
    
    # Dot product (cosine of angle)
    c = np.dot(a, b)
    
    # Handle parallel vectors
    if np.abs(c + 1) < 1e-6:  # Opposite directions
        # 180 degree rotation around any perpendicular axis
        return -np.eye(3)
    
    if np.abs(c - 1) < 1e-6:  # Same direction
        return np.eye(3)
    
    # Skew-symmetric cross-product matrix
    vx = np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])
    
    # Rodrigues' formula
    R = np.eye(3) + vx + (vx @ vx) * (1 / (1 + c))
    
    return R


def temporal_resample(
    skeleton: np.ndarray,
    target_frames: int = 90,
    method: str = "linear"
) -> np.ndarray:
    """
    Resample skeleton sequence to fixed number of frames.
    
    Args:
        skeleton: Skeleton array of shape (T, J, C)
        target_frames: Target number of frames
        method: Interpolation method ("linear", "cubic", "nearest")
        
    Returns:
        Resampled skeleton of shape (target_frames, J, C)
    """
    T, J, C = skeleton.shape
    
    if T == target_frames:
        return skeleton.copy()
    
    # Create interpolation function for each joint and coordinate
    source_times = np.linspace(0, 1, T)
    target_times = np.linspace(0, 1, target_frames)
    
    # Reshape to (T, J*C) for easier interpolation
    skeleton_flat = skeleton.reshape(T, -1)
    
    # Interpolate
    if method == "nearest":
        kind = "nearest"
    elif method == "cubic" and T >= 4:
        kind = "cubic"
    else:
        kind = "linear"
    
    interpolator = interp1d(
        source_times, 
        skeleton_flat, 
        axis=0, 
        kind=kind,
        fill_value="extrapolate"
    )
    
    resampled_flat = interpolator(target_times)
    
    # Reshape back to (target_frames, J, C)
    resampled = resampled_flat.reshape(target_frames, J, C)
    
    return resampled


def normalize_skeleton(
    skeleton: np.ndarray,
    target_frames: int = 90,
    config: Optional[Dict[str, Any]] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Apply full normalization pipeline to skeleton.
    
    Args:
        skeleton: Raw skeleton array of shape (T, J, C)
        target_frames: Target number of frames
        config: Optional configuration dictionary
        
    Returns:
        Tuple of (normalized skeleton, normalization stats)
    """
    if config is None:
        config = {}
    
    stats = {}
    
    # 1. Root centering
    if config.get("root_centering", True):
        root_joint = config.get("root_joint", 0)
        skeleton = root_center(skeleton, root_joint)
        stats["root_centered"] = True
    
    # 2. Scale normalization
    if config.get("scale_normalization", True):
        skeleton, scale_factor = scale_normalize(
            skeleton,
            hip_joint=config.get("hip_joint", 0),
            ankle_left=config.get("ankle_left", 16),
            ankle_right=config.get("ankle_right", 20),
            target_scale=config.get("target_scale", 1.0)
        )
        stats["scale_factor"] = scale_factor
    
    # 3. Orientation normalization
    if config.get("orientation_normalization", True):
        skeleton, rotation_matrices = orient_normalize(
            skeleton,
            hip_joint=config.get("hip_joint", 0),
            spine_joint=config.get("spine_joint", 3),
            shoulder_left=config.get("shoulder_left", 6),
            shoulder_right=config.get("shoulder_right", 10)
        )
        stats["orientation_normalized"] = True
    
    # 4. Temporal resampling
    skeleton = temporal_resample(
        skeleton,
        target_frames=target_frames,
        method=config.get("interpolation", "linear")
    )
    stats["original_frames"] = skeleton.shape[0]
    stats["resampled_frames"] = target_frames
    
    return skeleton, stats


def compute_velocity(skeleton: np.ndarray) -> np.ndarray:
    """
    Compute per-joint velocities.
    
    Args:
        skeleton: Skeleton array of shape (T, J, C)
        
    Returns:
        Velocity array of shape (T-1, J, C)
    """
    return np.diff(skeleton, axis=0)


def compute_acceleration(skeleton: np.ndarray) -> np.ndarray:
    """
    Compute per-joint accelerations.
    
    Args:
        skeleton: Skeleton array of shape (T, J, C)
        
    Returns:
        Acceleration array of shape (T-2, J, C)
    """
    velocity = compute_velocity(skeleton)
    return np.diff(velocity, axis=0)


def smooth_skeleton(
    skeleton: np.ndarray,
    window_size: int = 5,
    method: str = "gaussian"
) -> np.ndarray:
    """
    Apply temporal smoothing to skeleton.
    
    Args:
        skeleton: Skeleton array of shape (T, J, C)
        window_size: Smoothing window size (must be odd)
        method: Smoothing method ("gaussian", "moving_average")
        
    Returns:
        Smoothed skeleton
    """
    from scipy.ndimage import gaussian_filter1d
    
    if window_size % 2 == 0:
        window_size += 1
    
    if method == "gaussian":
        sigma = window_size / 6  # ~3 sigma covers window
        smoothed = gaussian_filter1d(skeleton, sigma=sigma, axis=0)
    else:
        # Moving average
        kernel = np.ones(window_size) / window_size
        T, J, C = skeleton.shape
        smoothed = np.zeros_like(skeleton)
        for j in range(J):
            for c in range(C):
                smoothed[:, j, c] = np.convolve(
                    skeleton[:, j, c], kernel, mode='same'
                )
    
    return smoothed
