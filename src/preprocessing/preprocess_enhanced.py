"""
Enhanced Preprocessing Pipeline with Dataset Separation.

Processes raw motion data and separates into:
- Per-dataset outputs (aist, finedance, imperial)
- Category separation (ballet vs mixed)
"""

import os
import sys
import numpy as np
import logging
from pathlib import Path
from tqdm import tqdm
import yaml
from typing import Dict, List, Tuple, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.joint_mapper import JointMapper
from preprocessing.normalizers import (
    root_center,
    scale_normalize,
    temporal_resample
)
from preprocessing.loaders.aist_loader import AISTLoader
from preprocessing.loaders.finedance_loader import FineDanceLoader
from preprocessing.loaders.imperial_loader import ImperialLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EnhancedPreprocessor:
    """
    Enhanced preprocessor with dataset and category separation.
    """
    
    def __init__(self, config_path: str = "configs/preprocessing.yaml"):
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.base_dir = Path(self.config.get('base_dir', '.'))
        self.output_dir = Path(self.config['output']['base_dir'])
        self.target_frames = self.config['temporal']['target_frames']
        self.target_joints = self.config['joints'].get('num_joints', 25)
        
        # Create joint mapper (source format set per dataset when mapping)
        self.joint_mapper = JointMapper()
    
    def process_aist(self) -> Tuple[np.ndarray, List[str]]:
        """Process AIST++ dataset."""
        logger.info("Processing AIST++...")
        
        source_dir = self.base_dir / "raw/AIST_plusplus"
        if not source_dir.exists():
            logger.warning(f"AIST++ not found at {source_dir}")
            return np.array([]), []
        
        loader = AISTLoader(str(source_dir))
        samples = loader.load_all()
        
        processed = []
        names = []
        
        for sample in tqdm(samples, desc="AIST++"):
            try:
                motion = sample['motion']  # (T, J, 3)
                
                # Map to unified skeleton
                motion = self.joint_mapper.map_joints(motion, 'smpl')
                
                # Normalize
                motion = root_center(motion)
                motion, _ = scale_normalize(motion)
                motion = temporal_resample(motion, self.target_frames)
                
                if motion.shape == (self.target_frames, self.target_joints, 3):
                    processed.append(motion)
                    names.append(sample.get('name', f'aist_{len(processed)}'))
            except Exception as e:
                logger.debug(f"Skipping sample: {e}")
                continue
        
        logger.info(f"AIST++: {len(processed)} samples processed")
        return np.array(processed, dtype=np.float32), names
    
    def process_finedance(self) -> Tuple[np.ndarray, List[str], List[str]]:
        """Process FineDance dataset with genre labels."""
        logger.info("Processing FineDance...")
        
        source_dir = self.base_dir / "raw/FineDance"
        if not source_dir.exists():
            logger.warning(f"FineDance not found at {source_dir}")
            return np.array([]), [], []
        
        loader = FineDanceLoader(str(source_dir))
        samples = loader.load_all()
        
        processed = []
        names = []
        genres = []
        
        for sample in tqdm(samples, desc="FineDance"):
            try:
                motion = sample['motion']
                
                # Map to unified skeleton
                motion = self.joint_mapper.map_joints(motion, 'smpl')
                
                # Normalize
                motion = root_center(motion)
                motion, _ = scale_normalize(motion)
                motion = temporal_resample(motion, self.target_frames)
                
                if motion.shape == (self.target_frames, self.target_joints, 3):
                    processed.append(motion)
                    names.append(sample.get('name', f'fd_{len(processed)}'))
                    genres.append(sample.get('genre', 'unknown'))
            except Exception as e:
                logger.debug(f"Skipping sample: {e}")
                continue
        
        logger.info(f"FineDance: {len(processed)} samples processed")
        return np.array(processed, dtype=np.float32), names, genres
    
    def process_imperial(self) -> Tuple[Dict[str, np.ndarray], Dict[str, List[str]]]:
        """
        Process ImperialDance dataset with genre separation.
        
        Returns:
            Tuple of (data_dict, names_dict) where keys are genres
        """
        logger.info("Processing ImperialDance...")
        
        source_dir = self.base_dir / "raw/ImperialDance"
        if not source_dir.exists():
            logger.warning(f"ImperialDance not found at {source_dir}")
            return {}, {}
        
        # Genre mapping based on folder prefix
        genre_map = {
            'b': 'ballet',
            'h': 'hiphop',
            'j': 'jazz',
            'k': 'kpop',
            'u': 'urban'
        }
        
        data_by_genre = {g: [] for g in genre_map.values()}
        names_by_genre = {g: [] for g in genre_map.values()}
        
        loader = ImperialLoader(str(source_dir))
        
        # Process each genre folder
        for folder in source_dir.iterdir():
            if not folder.is_dir():
                continue
            
            prefix = folder.name[0].lower()
            genre = genre_map.get(prefix, 'other')
            
            # Load files from this folder
            for npy_file in folder.glob("*.npy"):
                try:
                    data = np.load(npy_file)
                    
                    # Handle different shapes
                    if data.ndim == 4:  # (N, 3, T, J)
                        data = np.transpose(data, (0, 2, 3, 1))  # (N, T, J, 3)
                        for i in range(data.shape[0]):
                            motion = data[i]
                            motion = self._process_imperial_sample(motion)
                            if motion is not None:
                                data_by_genre[genre].append(motion)
                                names_by_genre[genre].append(f"{folder.name}_{npy_file.stem}_{i}")
                    elif data.ndim == 3:  # (T, J, 3) or (3, T, J)
                        if data.shape[0] == 3:
                            data = np.transpose(data, (1, 2, 0))
                        motion = self._process_imperial_sample(data)
                        if motion is not None:
                            data_by_genre[genre].append(motion)
                            names_by_genre[genre].append(f"{folder.name}_{npy_file.stem}")
                except Exception as e:
                    logger.debug(f"Error loading {npy_file}: {e}")
                    continue
        
        # Convert to arrays
        result_data = {}
        result_names = {}
        for genre, samples in data_by_genre.items():
            if samples:
                result_data[genre] = np.array(samples, dtype=np.float32)
                result_names[genre] = names_by_genre[genre]
                logger.info(f"Imperial {genre}: {len(samples)} samples")
        
        return result_data, result_names
    
    def _process_imperial_sample(self, motion: np.ndarray) -> Optional[np.ndarray]:
        """Process single Imperial sample."""
        try:
            # Map to unified skeleton
            motion = self.joint_mapper.map_joints(motion, 'imperial')
            
            # Normalize
            motion = root_center(motion)
            motion, _ = scale_normalize(motion)
            motion = temporal_resample(motion, self.target_frames)
            
            if motion.shape == (self.target_frames, self.target_joints, 3):
                return motion
        except:
            pass
        return None
    
    def run(self):
        """
        Run full preprocessing pipeline with separation.
        
        Creates:
        - data/processed/aist/
        - data/processed/finedance/
        - data/processed/imperial/ballet/
        - data/processed/imperial/mixed/
        - data/processed/combined/ballet/
        - data/processed/combined/mixed/
        """
        logger.info("Starting enhanced preprocessing...")
        
        # Process each dataset
        aist_data, aist_names = self.process_aist()
        fd_data, fd_names, fd_genres = self.process_finedance()
        imperial_data, imperial_names = self.process_imperial()
        
        # Create output directories
        out_base = self.output_dir
        out_base.mkdir(parents=True, exist_ok=True)
        
        # Save AIST++ (all is dance - goes to mixed)
        if len(aist_data) > 0:
            aist_dir = out_base / "aist"
            aist_dir.mkdir(exist_ok=True)
            np.save(aist_dir / "motions.npy", aist_data)
            logger.info(f"Saved AIST++: {aist_data.shape}")
        
        # Save FineDance (all is dance - goes to mixed)
        if len(fd_data) > 0:
            fd_dir = out_base / "finedance"
            fd_dir.mkdir(exist_ok=True)
            np.save(fd_dir / "motions.npy", fd_data)
            logger.info(f"Saved FineDance: {fd_data.shape}")
        
        # Save Imperial by genre
        if imperial_data:
            imp_dir = out_base / "imperial"
            imp_dir.mkdir(exist_ok=True)
            
            # Ballet separate
            if 'ballet' in imperial_data:
                ballet_dir = imp_dir / "ballet"
                ballet_dir.mkdir(exist_ok=True)
                np.save(ballet_dir / "motions.npy", imperial_data['ballet'])
                logger.info(f"Saved Imperial Ballet: {imperial_data['ballet'].shape}")
            
            # Other genres as mixed
            mixed_genres = ['hiphop', 'jazz', 'kpop', 'urban']
            mixed_data = []
            for genre in mixed_genres:
                if genre in imperial_data:
                    mixed_data.append(imperial_data[genre])
            
            if mixed_data:
                mixed_arr = np.concatenate(mixed_data, axis=0)
                mixed_dir = imp_dir / "mixed"
                mixed_dir.mkdir(exist_ok=True)
                np.save(mixed_dir / "motions.npy", mixed_arr)
                logger.info(f"Saved Imperial Mixed: {mixed_arr.shape}")
        
        # Create combined datasets
        self._create_combined(aist_data, fd_data, imperial_data)
        
        # Summary
        self._print_summary(aist_data, fd_data, imperial_data)
    
    def _create_combined(self, aist_data, fd_data, imperial_data):
        """Create combined train/val/test splits."""
        combined_dir = self.output_dir / "combined"
        
        # Ballet only (Imperial ballet)
        ballet_dir = combined_dir / "ballet"
        ballet_dir.mkdir(parents=True, exist_ok=True)
        
        if 'ballet' in imperial_data and len(imperial_data['ballet']) > 0:
            ballet_data = imperial_data['ballet']
            self._save_splits(ballet_data, ballet_dir)
            logger.info(f"Combined Ballet: {ballet_data.shape}")
        
        # Mixed (AIST++ + FineDance + Imperial non-ballet)
        mixed_dir = combined_dir / "mixed"
        mixed_dir.mkdir(parents=True, exist_ok=True)
        
        mixed_parts = []
        if len(aist_data) > 0:
            mixed_parts.append(aist_data)
        if len(fd_data) > 0:
            mixed_parts.append(fd_data)
        for genre in ['hiphop', 'jazz', 'kpop', 'urban']:
            if genre in imperial_data:
                mixed_parts.append(imperial_data[genre])
        
        if mixed_parts:
            mixed_data = np.concatenate(mixed_parts, axis=0)
            self._save_splits(mixed_data, mixed_dir)
            logger.info(f"Combined Mixed: {mixed_data.shape}")
        
        # All combined
        all_dir = combined_dir / "all"
        all_dir.mkdir(parents=True, exist_ok=True)
        
        all_parts = mixed_parts.copy()
        if 'ballet' in imperial_data:
            all_parts.append(imperial_data['ballet'])
        
        if all_parts:
            all_data = np.concatenate(all_parts, axis=0)
            self._save_splits(all_data, all_dir)
            logger.info(f"Combined All: {all_data.shape}")
    
    def _save_splits(self, data: np.ndarray, output_dir: Path):
        """Save train/val/test splits."""
        n = len(data)
        indices = np.random.RandomState(42).permutation(n)
        
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)
        
        train_idx = indices[:train_end]
        val_idx = indices[train_end:val_end]
        test_idx = indices[val_end:]
        
        np.save(output_dir / "train.npy", data[train_idx])
        np.save(output_dir / "val.npy", data[val_idx])
        np.save(output_dir / "test.npy", data[test_idx])
        
        # Also save full dataset
        np.save(output_dir / "all.npy", data)
    
    def _print_summary(self, aist_data, fd_data, imperial_data):
        """Print processing summary."""
        logger.info("\n" + "="*50)
        logger.info("PREPROCESSING COMPLETE")
        logger.info("="*50)
        
        total = 0
        
        if len(aist_data) > 0:
            logger.info(f"AIST++: {len(aist_data)} samples")
            total += len(aist_data)
        
        if len(fd_data) > 0:
            logger.info(f"FineDance: {len(fd_data)} samples")
            total += len(fd_data)
        
        for genre, data in imperial_data.items():
            logger.info(f"Imperial {genre}: {len(data)} samples")
            total += len(data)
        
        logger.info("-"*50)
        logger.info(f"TOTAL: {total} samples")
        logger.info("="*50)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/preprocessing.yaml')
    args = parser.parse_args()
    
    preprocessor = EnhancedPreprocessor(args.config)
    preprocessor.run()
