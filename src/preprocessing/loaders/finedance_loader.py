"""
FineDance Dataset Loader.

FineDance is a fine-grained dance motion dataset with:
- High-quality motion capture data
- Multiple dance styles
- Paired audio data
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import json
import logging

logger = logging.getLogger(__name__)


class FineDanceLoader:
    """
    Loader for FineDance motion dataset.
    
    FineDance stores motion data as .npy files with accompanying
    label JSON files for metadata.
    """
    
    def __init__(self, data_dir: str, label_dir: Optional[str] = None, fps: int = 30):
        """
        Initialize FineDance loader.
        
        Args:
            data_dir: Path to FineDance motion directory
            label_dir: Path to label JSON directory (optional)
            fps: Source FPS of FineDance (default 30)
        """
        self.data_dir = Path(data_dir)
        self.label_dir = Path(label_dir) if label_dir else self.data_dir.parent / "label_json"
        self.fps = fps
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"FineDance directory not found: {self.data_dir}")
        
        self._load_labels()
    
    def _load_labels(self):
        """Load label metadata if available."""
        self.labels = {}
        
        if self.label_dir.exists():
            for label_file in self.label_dir.glob("*.json"):
                try:
                    with open(label_file, 'r') as f:
                        data = json.load(f)
                        # Index by motion ID
                        if isinstance(data, list):
                            for item in data:
                                if 'id' in item:
                                    self.labels[str(item['id'])] = item
                        elif isinstance(data, dict):
                            self.labels.update(data)
                except Exception as e:
                    logger.warning(f"Error loading label file {label_file}: {e}")
        
        logger.info(f"Loaded {len(self.labels)} labels from FineDance")
    
    def list_files(self) -> List[Path]:
        """List all motion files in the dataset."""
        return sorted(self.data_dir.glob("*.npy"))
    
    def load_file(self, filepath: Path) -> Optional[np.ndarray]:
        """
        Load a single motion file.
        
        Args:
            filepath: Path to .npy file
            
        Returns:
            Motion array of shape (T, J, 3) or None if loading fails
        """
        try:
            motion = np.load(filepath)
            
            # FineDance format varies - handle different shapes
            if motion.ndim == 2:
                # Might be (T, J*3) - reshape
                if motion.shape[1] % 3 == 0:
                    num_joints = motion.shape[1] // 3
                    motion = motion.reshape(-1, num_joints, 3)
                else:
                    logger.warning(f"Cannot reshape {filepath.name}: shape {motion.shape}")
                    return None
            elif motion.ndim == 3:
                # Check if (T, 3, J) instead of (T, J, 3)
                if motion.shape[1] == 3 and motion.shape[2] > 3:
                    motion = motion.transpose(0, 2, 1)
            else:
                logger.warning(f"Unexpected shape {motion.shape} in {filepath}")
                return None
            
            logger.debug(f"Loaded {filepath.name}: shape {motion.shape}")
            return motion
            
        except Exception as e:
            logger.error(f"Error loading {filepath}: {e}")
            return None
    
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
        
        logger.info(f"Loaded {len(results)}/{len(files)} FineDance files")
        return results
    
    def get_metadata(self, filename: str) -> Dict[str, Any]:
        """
        Get metadata for a motion file.
        
        Args:
            filename: Motion filename (without extension)
            
        Returns:
            Metadata dictionary
        """
        # Try to find label by ID
        motion_id = filename.lstrip('0')  # Remove leading zeros
        
        if motion_id in self.labels:
            return self.labels[motion_id]
        elif filename in self.labels:
            return self.labels[filename]
        
        return {"id": filename}
    
    @property
    def num_joints(self) -> int:
        """Number of joints in FineDance format (variable, typically 24 SMPL)."""
        return 24
    
    @property
    def joint_format(self) -> str:
        """Joint format identifier."""
        return "smpl"
