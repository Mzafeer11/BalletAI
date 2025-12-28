"""
ImperialDance Dataset Loader.

ImperialDance is a ballet-focused motion dataset with:
- Professional ballet performances
- Organized by choreographer and piece
- High-quality motion capture (21 joints)

Data format: (N_samples, 3_coords, T_frames, 21_joints)
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)


class ImperialLoader:
    """
    Loader for ImperialDance ballet dataset.
    
    ImperialDance organizes data in subdirectories by choreographer/piece,
    with motion stored as .npy files in shape (N, 3, T, J).
    
    Each file contains multiple samples of the same choreography performed
    by different dancers or at different skill levels.
    """
    
    # Imperial dance uses 21 joints
    IMPERIAL_JOINT_NAMES = [
        "pelvis", "spine", "neck", "head",
        "left_shoulder", "left_elbow", "left_wrist",
        "right_shoulder", "right_elbow", "right_wrist",
        "left_hip", "left_knee", "left_ankle",
        "right_hip", "right_knee", "right_ankle",
        "left_toe", "right_toe",
        "left_hand", "right_hand", "nose"
    ]
    
    def __init__(self, data_dir: str, fps: int = 30):
        """
        Initialize ImperialDance loader.
        
        Args:
            data_dir: Path to ImperialDance data directory
            fps: Source FPS (default 30)
        """
        self.data_dir = Path(data_dir)
        self.fps = fps
        
        if not self.data_dir.exists():
            raise FileNotFoundError(f"ImperialDance directory not found: {self.data_dir}")
    
    def list_files(self) -> List[Path]:
        """List all motion files in the dataset (recursive)."""
        return sorted(self.data_dir.glob("**/*.npy"))
    
    def list_subdirs(self) -> List[Path]:
        """List all subdirectories (choreographer/piece folders)."""
        return sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
    
    def load_file(self, filepath: Path) -> List[Tuple[str, np.ndarray]]:
        """
        Load a single motion file containing multiple samples.
        
        ImperialDance format: (N_samples, 3_coords, T_frames, 21_joints)
        We reshape to multiple (T, 21, 3) sequences.
        
        Args:
            filepath: Path to .npy file
            
        Returns:
            List of (sample_id, motion_array) tuples where each motion is (T, 21, 3)
        """
        try:
            data = np.load(filepath)
            
            # Expected shape: (N, 3, T, J) where J=21
            if data.ndim != 4:
                logger.warning(f"Unexpected ndim {data.ndim} in {filepath}")
                return []
            
            N, C, T, J = data.shape
            
            if C != 3:
                logger.warning(f"Unexpected coord dim {C} in {filepath}, expected 3")
                return []
            
            # Reshape from (N, 3, T, J) to list of (T, J, 3)
            results = []
            for i in range(N):
                # Extract sample: (3, T, J)
                sample = data[i]
                
                # Transpose to (T, J, 3)
                motion = sample.transpose(1, 2, 0)  # (T, J, 3)
                
                # Create sample ID
                sample_id = f"{filepath.stem}_sample{i:03d}"
                results.append((sample_id, motion))
            
            logger.debug(f"Loaded {filepath.name}: {N} samples, each shape {motion.shape}")
            return results
            
        except Exception as e:
            logger.error(f"Error loading {filepath}: {e}")
            return []
    
    def load_all(self, max_files: Optional[int] = None) -> List[Tuple[str, np.ndarray]]:
        """
        Load all motion files and flatten samples.
        
        Args:
            max_files: Maximum number of files to load (None for all)
            
        Returns:
            List of (identifier, motion_array) tuples
        """
        files = self.list_files()
        if max_files:
            files = files[:max_files]
        
        all_results = []
        total_samples = 0
        
        for filepath in files:
            samples = self.load_file(filepath)
            for sample_id, motion in samples:
                # Use relative path as prefix
                rel_path = filepath.relative_to(self.data_dir).parent
                identifier = f"{rel_path}/{sample_id}"
                all_results.append((identifier, motion))
                total_samples += 1
        
        logger.info(f"Loaded {total_samples} samples from {len(files)} ImperialDance files")
        return all_results
    
    def load_by_piece(self, piece_name: str) -> List[Tuple[str, np.ndarray]]:
        """
        Load all motions for a specific piece/choreography.
        
        Args:
            piece_name: Name of the piece subdirectory
            
        Returns:
            List of (sample_id, motion_array) tuples
        """
        piece_dir = self.data_dir / piece_name
        
        if not piece_dir.exists():
            logger.warning(f"Piece directory not found: {piece_dir}")
            return []
        
        results = []
        for filepath in sorted(piece_dir.glob("*.npy")):
            samples = self.load_file(filepath)
            results.extend(samples)
        
        logger.info(f"Loaded {len(results)} samples for piece '{piece_name}'")
        return results
    
    def get_metadata(self, identifier: str) -> Dict[str, Any]:
        """
        Extract metadata from file identifier.
        
        Args:
            identifier: Motion identifier (relative path with sample index)
            
        Returns:
            Metadata dictionary
        """
        parts = identifier.replace('\\', '/').split('/')
        metadata = {"id": identifier}
        
        if len(parts) >= 1:
            # First part is usually choreographer/piece code
            folder = parts[0]
            
            # Parse folder name (e.g., "b_ch1" = ballet_choreography_1)
            if '_' in folder:
                code_parts = folder.split('_')
                if len(code_parts) >= 2:
                    metadata['style'] = self._decode_style(code_parts[0])
                    metadata['choreography'] = code_parts[1]
        
        # Parse filename for skill level
        for part in parts:
            if 'level_b' in part:
                metadata['skill_level'] = 'beginner'
            elif 'level_e' in part:
                metadata['skill_level'] = 'expert'
            elif 'level_i' in part:
                metadata['skill_level'] = 'intermediate'
        
        return metadata
    
    def _decode_style(self, code: str) -> str:
        """Decode style code to full name."""
        styles = {
            'b': 'ballet',
            'h': 'hip_hop',
            'j': 'jazz',
            'k': 'korean',
            'u': 'unknown',
        }
        return styles.get(code, code)
    
    @property
    def num_joints(self) -> int:
        """Number of joints in ImperialDance format."""
        return 21
    
    @property
    def joint_format(self) -> str:
        """Joint format identifier."""
        return "imperial"
