"""
Data Augmentation for Skeleton Motion Data.

Augmentations:
1. Mirror Flip - Swap left/right joints
2. Random Rotation - Rotate around vertical axis
3. Gaussian Noise - Add small noise to joint positions
"""

import numpy as np
import torch
from typing import Tuple, Optional


# NTU joint indices for left/right swapping
LEFT_JOINTS = [4, 5, 6, 7, 12, 13, 14, 15, 21, 22]  # L_Shoulder, L_Elbow, L_Wrist, L_Hand, L_Hip, L_Knee, L_Ankle, L_Foot, L_Finger, L_Thumb
RIGHT_JOINTS = [8, 9, 10, 11, 16, 17, 18, 19, 23, 24]  # R_Shoulder, R_Elbow, R_Wrist, R_Hand, R_Hip, R_Knee, R_Ankle, R_Foot, R_Finger, R_Thumb


def mirror_flip(motion: np.ndarray, deviation: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Mirror skeleton by swapping left and right joints.
    Also flips x-coordinate.
    
    Args:
        motion: (T, J, 3) or (J, 3) skeleton sequence
        deviation: Optional (T, J, 3) or (J, 3) deviation labels
        
    Returns:
        Flipped motion and deviation
    """
    motion = motion.copy()
    
    # Swap left/right joints
    for l, r in zip(LEFT_JOINTS, RIGHT_JOINTS):
        if l < motion.shape[-2] and r < motion.shape[-2]:
            motion[..., l, :], motion[..., r, :] = motion[..., r, :].copy(), motion[..., l, :].copy()
    
    # Flip x-coordinate
    motion[..., 0] = -motion[..., 0]
    
    # Also flip deviation if provided
    if deviation is not None:
        deviation = deviation.copy()
        for l, r in zip(LEFT_JOINTS, RIGHT_JOINTS):
            if l < deviation.shape[-2] and r < deviation.shape[-2]:
                deviation[..., l, :], deviation[..., r, :] = deviation[..., r, :].copy(), deviation[..., l, :].copy()
        deviation[..., 0] = -deviation[..., 0]
    
    return motion, deviation


def random_rotation(motion: np.ndarray, angle_range: float = 15.0) -> np.ndarray:
    """
    Rotate skeleton around vertical (Y) axis.
    
    Args:
        motion: (T, J, 3) skeleton sequence
        angle_range: Max rotation in degrees
        
    Returns:
        Rotated motion
    """
    angle = np.random.uniform(-angle_range, angle_range)
    angle_rad = np.deg2rad(angle)
    
    # Rotation matrix around Y axis
    cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
    rotation_matrix = np.array([
        [cos_a, 0, sin_a],
        [0, 1, 0],
        [-sin_a, 0, cos_a]
    ])
    
    # Apply rotation
    motion = motion.copy()
    original_shape = motion.shape
    motion_flat = motion.reshape(-1, 3)
    motion_rotated = motion_flat @ rotation_matrix.T
    
    return motion_rotated.reshape(original_shape)


def add_noise(motion: np.ndarray, std: float = 0.01) -> np.ndarray:
    """
    Add Gaussian noise to joint positions.
    
    Args:
        motion: (T, J, 3) skeleton sequence  
        std: Noise standard deviation
        
    Returns:
        Noisy motion
    """
    noise = np.random.normal(0, std, motion.shape)
    return motion + noise


def temporal_crop(motion: np.ndarray, deviation: Optional[np.ndarray] = None, 
                  min_ratio: float = 0.8) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Randomly crop and resample temporal sequence.
    
    Args:
        motion: (T, J, 3) skeleton sequence
        deviation: Optional (T, J, 3) deviation labels
        min_ratio: Minimum ratio of frames to keep
        
    Returns:
        Cropped and resampled motion and deviation
    """
    T = motion.shape[0]
    target_T = T  # Keep same length
    
    # Random crop length
    crop_ratio = np.random.uniform(min_ratio, 1.0)
    crop_length = int(T * crop_ratio)
    
    # Random start position
    start = np.random.randint(0, T - crop_length + 1)
    end = start + crop_length
    
    # Crop
    motion_cropped = motion[start:end]
    
    # Resample to original length
    indices = np.linspace(0, crop_length - 1, target_T).astype(int)
    motion_resampled = motion_cropped[indices]
    
    if deviation is not None:
        deviation_cropped = deviation[start:end]
        deviation_resampled = deviation_cropped[indices]
        return motion_resampled, deviation_resampled
    
    return motion_resampled, None


class MotionAugmentor:
    """
    Applies random augmentations to skeleton motion data.
    """
    
    def __init__(
        self,
        mirror_prob: float = 0.5,
        rotation_prob: float = 0.5,
        rotation_range: float = 15.0,
        noise_prob: float = 0.3,
        noise_std: float = 0.01,
        temporal_crop_prob: float = 0.0,  # Disabled by default
        temporal_min_ratio: float = 0.8
    ):
        self.mirror_prob = mirror_prob
        self.rotation_prob = rotation_prob
        self.rotation_range = rotation_range
        self.noise_prob = noise_prob
        self.noise_std = noise_std
        self.temporal_crop_prob = temporal_crop_prob
        self.temporal_min_ratio = temporal_min_ratio
    
    def __call__(
        self, 
        motion: np.ndarray, 
        deviation: Optional[np.ndarray] = None,
        quality: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Apply random augmentations.
        
        Args:
            motion: (T, J, 3) skeleton
            deviation: Optional (T, J, 3) deviation labels
            quality: Optional (3,) quality scores (unchanged by augmentation)
            
        Returns:
            Augmented motion, deviation, and quality
        """
        # Mirror flip
        if np.random.random() < self.mirror_prob:
            motion, deviation = mirror_flip(motion, deviation)
        
        # Random rotation (motion only, deviation stays relative)
        if np.random.random() < self.rotation_prob:
            motion = random_rotation(motion, self.rotation_range)
        
        # Gaussian noise
        if np.random.random() < self.noise_prob:
            motion = add_noise(motion, self.noise_std)
        
        # Temporal crop
        if np.random.random() < self.temporal_crop_prob:
            motion, deviation = temporal_crop(motion, deviation, self.temporal_min_ratio)
        
        return motion, deviation, quality


# Convenience function
def create_augmentor(config: dict = None) -> MotionAugmentor:
    """Create augmentor from config dict."""
    if config is None:
        # Default settings
        return MotionAugmentor()
    
    return MotionAugmentor(
        mirror_prob=config.get('mirror', {}).get('probability', 0.5),
        rotation_prob=0.5 if config.get('random_rotation', {}).get('enabled', True) else 0.0,
        rotation_range=config.get('random_rotation', {}).get('range', 15.0),
        noise_prob=0.3 if config.get('noise', {}).get('enabled', True) else 0.0,
        noise_std=config.get('noise', {}).get('std', 0.01),
        temporal_crop_prob=0.3 if config.get('temporal_crop', {}).get('enabled', False) else 0.0,
        temporal_min_ratio=config.get('temporal_crop', {}).get('min_ratio', 0.8)
    )
