"""
I/O utilities for loading and saving data.
"""

import numpy as np
import json
import pickle
from pathlib import Path
from typing import Dict, Any, Optional, Union
import logging

logger = logging.getLogger(__name__)


def load_motion(filepath: str) -> np.ndarray:
    """
    Load motion data from file.
    
    Args:
        filepath: Path to motion file (.npy, .npz, or .pkl)
        
    Returns:
        Motion array
    """
    filepath = Path(filepath)
    
    if filepath.suffix == '.npy':
        return np.load(filepath)
    elif filepath.suffix == '.npz':
        data = np.load(filepath)
        # Return first array in npz
        return data[list(data.keys())[0]]
    elif filepath.suffix == '.pkl':
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, np.ndarray):
            return data
        elif isinstance(data, dict):
            # Try common keys
            for key in ['motion', 'joints', 'keypoints', 'poses']:
                if key in data:
                    return np.array(data[key])
        raise ValueError(f"Cannot extract motion from pickle: {filepath}")
    else:
        raise ValueError(f"Unsupported file format: {filepath.suffix}")


def save_motion(motion: np.ndarray, filepath: str, compress: bool = False):
    """
    Save motion data to file.
    
    Args:
        motion: Motion array to save
        filepath: Output file path
        compress: Whether to use compression (for .npz)
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    if filepath.suffix == '.npy':
        np.save(filepath, motion)
    elif filepath.suffix == '.npz':
        if compress:
            np.savez_compressed(filepath, motion=motion)
        else:
            np.savez(filepath, motion=motion)
    else:
        # Default to npy
        np.save(filepath.with_suffix('.npy'), motion)
    
    logger.debug(f"Saved motion to {filepath}")


def load_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    """
    Load model checkpoint (TensorFlow format).
    
    Args:
        checkpoint_path: Path to checkpoint file or directory
        
    Returns:
        Dictionary with checkpoint info
    """
    import tensorflow as tf
    
    checkpoint_path = Path(checkpoint_path)
    
    if checkpoint_path.is_dir():
        # SavedModel format
        return {'path': str(checkpoint_path), 'format': 'savedmodel'}
    elif checkpoint_path.suffix in ['.h5', '.weights.h5']:
        # Keras weights format
        return {'path': str(checkpoint_path), 'format': 'h5'}
    else:
        raise ValueError(f"Unknown checkpoint format: {checkpoint_path}")


def save_checkpoint(
    model,
    checkpoint_path: str,
    save_format: str = 'weights',
    **kwargs
):
    """
    Save model checkpoint.
    
    Args:
        model: TensorFlow/Keras model
        checkpoint_path: Output path
        save_format: 'weights', 'savedmodel', or 'h5'
        **kwargs: Additional arguments for save
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    if save_format == 'weights':
        model.save_weights(str(checkpoint_path))
    elif save_format == 'savedmodel':
        model.save(str(checkpoint_path))
    elif save_format == 'h5':
        model.save(str(checkpoint_path), save_format='h5')
    else:
        raise ValueError(f"Unknown save format: {save_format}")
    
    logger.info(f"Saved checkpoint to {checkpoint_path}")


def load_json(filepath: str) -> Dict:
    """Load JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_json(data: Dict, filepath: str, indent: int = 2):
    """Save data to JSON file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=indent)


def load_processed_data(data_dir: str, split: str = 'train') -> np.ndarray:
    """
    Load processed motion data for training.
    
    Args:
        data_dir: Path to processed data directory
        split: Data split ('train', 'val', 'test', 'all')
        
    Returns:
        Motion array of shape (N, T, J, C)
    """
    data_dir = Path(data_dir)
    
    # Try combined directory first
    combined_path = data_dir / 'combined' / f'{split}.npy'
    if combined_path.exists():
        return np.load(combined_path)
    
    # Try direct path
    direct_path = data_dir / f'{split}.npy'
    if direct_path.exists():
        return np.load(direct_path)
    
    raise FileNotFoundError(f"Cannot find {split} data in {data_dir}")


def get_data_stats(motion: np.ndarray) -> Dict[str, Any]:
    """
    Compute statistics of motion data.
    
    Args:
        motion: Motion array of shape (N, T, J, C) or (T, J, C)
        
    Returns:
        Dictionary of statistics
    """
    if motion.ndim == 3:
        motion = motion[np.newaxis, ...]
    
    N, T, J, C = motion.shape
    
    return {
        'num_samples': N,
        'num_frames': T,
        'num_joints': J,
        'num_coords': C,
        'shape': list(motion.shape),
        'mean': motion.mean(axis=(0, 1)).tolist(),
        'std': motion.std(axis=(0, 1)).tolist(),
        'min': motion.min(axis=(0, 1)).tolist(),
        'max': motion.max(axis=(0, 1)).tolist(),
        'dtype': str(motion.dtype)
    }
