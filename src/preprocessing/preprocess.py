"""
Main Preprocessing Script for Ballet Motion Analysis.

This script processes raw skeleton motion data from multiple datasets
and outputs normalized, unified tensors with ballet/mixed separation.

Usage:
    python preprocess.py --config configs/preprocessing.yaml

Output Structure:
    data/processed/
    ├── aist/
    │   ├── motions.npy
    │   └── ids.json
    ├── finedance/
    │   ├── ballet/motions.npy     # Ballet/classical style
    │   ├── mixed/motions.npy      # Other styles
    │   └── all/motions.npy
    ├── imperial/
    │   ├── ballet/motions.npy     # b_* folders
    │   ├── mixed/motions.npy      # h_*, j_*, k_*, u_* folders
    │   └── all/motions.npy
    └── combined/
        ├── ballet/train.npy, val.npy, test.npy
        ├── mixed/train.npy, val.npy, test.npy
        └── all/train.npy, val.npy, test.npy
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import yaml
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.preprocessing.joint_mapper import JointMapper, UNIFIED_SKELETON, JOINT_NAMES
from src.preprocessing.normalizers import normalize_skeleton, root_center, scale_normalize
from src.preprocessing.loaders import AISTLoader, FineDanceLoader, ImperialLoader

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Ballet-related dance styles for FineDance
BALLET_STYLES = {
    'ballet', 'classical', 'contemporary', 'modern', 'lyrical', 
    'pointe', 'neoclassical'
}


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def is_ballet_style(style1: str, style2: str) -> bool:
    """
    Check if the dance style is ballet or ballet-adjacent.
    
    Args:
        style1: Primary style
        style2: Secondary style
        
    Returns:
        True if ballet or classical/ballet-adjacent
    """
    s1 = style1.lower() if style1 else ''
    s2 = style2.lower() if style2 else ''
    
    for style in BALLET_STYLES:
        if style in s1 or style in s2:
            return True
    return False


def process_motion(
    motion: np.ndarray,
    joint_mapper: JointMapper,
    config: Dict[str, Any]
) -> Optional[np.ndarray]:
    """
    Process a single motion sequence.
    
    Args:
        motion: Raw motion array from loader
        joint_mapper: JointMapper instance for format conversion
        config: Preprocessing configuration
        
    Returns:
        Normalized motion array of shape (T, 25, 3) or None if invalid
    """
    try:
        # Check minimum length
        min_frames = config.get('temporal', {}).get('target_frames', 90)
        if motion.shape[0] < min_frames // 2:
            return None
        
        # Map joints to unified format
        motion = joint_mapper.map_joints(motion)
        
        # Apply normalization pipeline
        norm_config = {
            'root_centering': config.get('normalization', {}).get('root_centering', True),
            'root_joint': config.get('normalization', {}).get('root_joint', 0),
            'scale_normalization': config.get('normalization', {}).get('scale_normalization', True),
            'hip_joint': 0,
            'ankle_left': 16,
            'ankle_right': 20,
            'orientation_normalization': config.get('normalization', {}).get('orientation_normalization', True),
            'interpolation': config.get('temporal', {}).get('interpolation', 'linear'),
        }
        
        target_frames = config.get('temporal', {}).get('target_frames', 90)
        
        motion, stats = normalize_skeleton(motion, target_frames=target_frames, config=norm_config)
        
        # Verify output shape
        expected_shape = (target_frames, 25, 3)
        if motion.shape != expected_shape:
            return None
        
        return motion.astype(np.float32)
        
    except Exception as e:
        logger.debug(f"Error processing motion: {e}")
        return None


def process_aist(config: Dict[str, Any], output_dir: Path) -> Tuple[List[np.ndarray], List[str]]:
    """
    Process AIST++ dataset.
    All AIST++ data goes to mixed (it's general dance, not ballet).
    """
    dataset_config = config.get('datasets', {}).get('aist', {})
    if not dataset_config.get('enabled', True):
        return [], []
    
    source_dir = dataset_config.get('source_dir', 'raw/AIST_plusplus')
    if not Path(source_dir).exists():
        logger.warning(f"AIST++ not found at {source_dir}")
        return [], []
    
    joint_format = dataset_config.get('joint_format', 'smpl')
    loader = AISTLoader(source_dir)
    joint_mapper = JointMapper(source_format=joint_format)
    
    logger.info(f"Processing AIST++ from {source_dir}")
    raw_motions = loader.load_all()
    
    processed = []
    ids = []
    
    for motion_id, motion in tqdm(raw_motions, desc="AIST++"):
        result = process_motion(motion, joint_mapper, config)
        if result is not None:
            processed.append(result)
            ids.append(f"aist/{motion_id}")
    
    logger.info(f"AIST++: {len(processed)} samples processed")
    
    # Save
    if processed:
        aist_dir = output_dir / "aist"
        aist_dir.mkdir(parents=True, exist_ok=True)
        np.save(aist_dir / "motions.npy", np.stack(processed))
        with open(aist_dir / "ids.json", 'w') as f:
            json.dump(ids, f, indent=2)
    
    return processed, ids


def process_finedance(config: Dict[str, Any], output_dir: Path) -> Dict[str, Tuple[List[np.ndarray], List[str]]]:
    """
    Process FineDance dataset with ballet/mixed separation.
    Uses label_json to determine style.
    
    Returns:
        Dict with 'ballet' and 'mixed' keys, each containing (motions, ids)
    """
    dataset_config = config.get('datasets', {}).get('finedance', {})
    if not dataset_config.get('enabled', True):
        return {'ballet': ([], []), 'mixed': ([], [])}
    
    source_dir = Path(dataset_config.get('source_dir', 'raw/FineDance'))
    if not source_dir.exists():
        logger.warning(f"FineDance not found at {source_dir}")
        return {'ballet': ([], []), 'mixed': ([], [])}
    
    joint_format = dataset_config.get('joint_format', 'smpl')
    joint_mapper = JointMapper(source_format=joint_format)
    
    # source_dir is already the motion folder (raw/FineDance/motion)
    motion_dir = source_dir
    # label_json is sibling to motion folder
    label_dir = source_dir.parent / "label_json"
    
    logger.info(f"Processing FineDance from {motion_dir}")
    logger.debug(f"Label JSON dir: {label_dir}")
    
    ballet_motions, ballet_ids = [], []
    mixed_motions, mixed_ids = [], []
    
    # Process each motion file
    motion_files = sorted(motion_dir.glob("*.npy")) if motion_dir.exists() else []
    logger.info(f"Found {len(motion_files)} motion files")
    
    for motion_file in tqdm(motion_files, desc="FineDance"):
        motion_id = motion_file.stem
        
        # Load motion
        try:
            motion = np.load(motion_file)
            
            # FineDance format: (T, 315) where 315 = 22 SMPL joints × 3 × some factor
            # Reshape to (T, J, 3)
            if motion.ndim == 2:
                T = motion.shape[0]
                # Try to reshape - 315 / 3 = 105 features per timestep
                # Could be 22 joints × 3 + extras, or root-relative format
                # Common SMPL: 22 body joints × 3D = 66, + global trans = 69
                # 315 might be full SMPL params including rotations
                if motion.shape[1] == 315:
                    # 315 = 22 * 3 rotation + 22 * 3 position + extras
                    # Take first 66 as joint positions (22 joints × 3)
                    motion = motion[:, :66].reshape(T, 22, 3)
                elif motion.shape[1] % 3 == 0:
                    num_joints = motion.shape[1] // 3
                    motion = motion.reshape(T, num_joints, 3)
                else:
                    logger.debug(f"Unexpected FineDance shape: {motion.shape}")
                    continue
            
            result = process_motion(motion, joint_mapper, config)
            if result is None:
                logger.debug(f"process_motion returned None for {motion_id}")
                continue
        except Exception as e:
            logger.debug(f"Error loading {motion_file}: {e}")
            continue
        
        # Check label JSON for style
        label_file = label_dir / f"{motion_id}.json"
        is_ballet = False
        
        if label_file.exists():
            try:
                with open(label_file, 'r') as f:
                    label = json.load(f)
                style1 = label.get('style1', '')
                style2 = label.get('style2', '')
                is_ballet = is_ballet_style(style1, style2)
            except Exception as e:
                logger.debug(f"Error reading label {label_file}: {e}")
        
        # Categorize
        if is_ballet:
            ballet_motions.append(result)
            ballet_ids.append(f"finedance/{motion_id}")
        else:
            mixed_motions.append(result)
            mixed_ids.append(f"finedance/{motion_id}")
    
    logger.info(f"FineDance: {len(ballet_motions)} ballet, {len(mixed_motions)} mixed")
    
    # Save
    fd_dir = output_dir / "finedance"
    
    if ballet_motions:
        ballet_dir = fd_dir / "ballet"
        ballet_dir.mkdir(parents=True, exist_ok=True)
        np.save(ballet_dir / "motions.npy", np.stack(ballet_motions))
        with open(ballet_dir / "ids.json", 'w') as f:
            json.dump(ballet_ids, f, indent=2)
    
    if mixed_motions:
        mixed_dir = fd_dir / "mixed"
        mixed_dir.mkdir(parents=True, exist_ok=True)
        np.save(mixed_dir / "motions.npy", np.stack(mixed_motions))
        with open(mixed_dir / "ids.json", 'w') as f:
            json.dump(mixed_ids, f, indent=2)
    
    # Save all combined
    all_motions = ballet_motions + mixed_motions
    all_ids = ballet_ids + mixed_ids
    if all_motions:
        all_dir = fd_dir / "all"
        all_dir.mkdir(parents=True, exist_ok=True)
        np.save(all_dir / "motions.npy", np.stack(all_motions))
        with open(all_dir / "ids.json", 'w') as f:
            json.dump(all_ids, f, indent=2)
    
    return {
        'ballet': (ballet_motions, ballet_ids),
        'mixed': (mixed_motions, mixed_ids)
    }


def process_imperial(config: Dict[str, Any], output_dir: Path) -> Dict[str, Tuple[List[np.ndarray], List[str]]]:
    """
    Process ImperialDance dataset with ballet/mixed separation.
    Ballet = folders starting with 'b_'
    Mixed = folders starting with 'h_', 'j_', 'k_', 'u_'
    
    Returns:
        Dict with 'ballet' and 'mixed' keys, each containing (motions, ids)
    """
    dataset_config = config.get('datasets', {}).get('imperial', {})
    if not dataset_config.get('enabled', True):
        return {'ballet': ([], []), 'mixed': ([], [])}
    
    source_dir = Path(dataset_config.get('source_dir', 'raw/ImperialDance'))
    if not source_dir.exists():
        logger.warning(f"ImperialDance not found at {source_dir}")
        return {'ballet': ([], []), 'mixed': ([], [])}
    
    joint_format = dataset_config.get('joint_format', 'imperial')
    joint_mapper = JointMapper(source_format=joint_format)
    
    logger.info(f"Processing ImperialDance from {source_dir}")
    
    ballet_motions, ballet_ids = [], []
    mixed_motions, mixed_ids = [], []
    
    # Genre mapping by folder prefix
    # b = ballet, h = hiphop, j = jazz, k = kpop, u = urban
    
    for folder in sorted(source_dir.iterdir()):
        if not folder.is_dir():
            continue
        
        prefix = folder.name[0].lower()
        is_ballet = (prefix == 'b')
        genre = {
            'b': 'ballet', 'h': 'hiphop', 'j': 'jazz', 'k': 'kpop', 'u': 'urban'
        }.get(prefix, 'other')
        
        logger.info(f"Processing {folder.name} ({genre})...")
        
        # Process all npy files in folder
        for npy_file in folder.glob("*.npy"):
            try:
                data = np.load(npy_file)
                logger.debug(f"Loaded {npy_file.name}: shape {data.shape}")
                
                # Handle Imperial format: (N, 3, T, J) = (100, 3, 1000, 21)
                samples = []
                
                if data.ndim == 4:  # (N, 3, T, J)
                    # Transpose to (N, T, J, 3)
                    data = np.transpose(data, (0, 2, 3, 1))
                    for i in range(data.shape[0]):
                        samples.append((data[i], f"{folder.name}/{npy_file.stem}_{i}"))
                elif data.ndim == 3:
                    if data.shape[0] == 3:  # (3, T, J)
                        data = np.transpose(data, (1, 2, 0))  # (T, J, 3)
                    samples.append((data, f"{folder.name}/{npy_file.stem}"))
                
                processed_count = 0
                for motion, motion_id in samples:
                    result = process_motion(motion, joint_mapper, config)
                    if result is not None:
                        processed_count += 1
                        if is_ballet:
                            ballet_motions.append(result)
                            ballet_ids.append(f"imperial/{motion_id}")
                        else:
                            mixed_motions.append(result)
                            mixed_ids.append(f"imperial/{motion_id}")
                
                logger.debug(f"  {npy_file.name}: {processed_count}/{len(samples)} samples processed")
                
            except Exception as e:
                logger.warning(f"Error loading {npy_file}: {e}")
                continue
    
    logger.info(f"ImperialDance: {len(ballet_motions)} ballet, {len(mixed_motions)} mixed")
    
    # Save
    imp_dir = output_dir / "imperial"
    
    if ballet_motions:
        ballet_dir = imp_dir / "ballet"
        ballet_dir.mkdir(parents=True, exist_ok=True)
        np.save(ballet_dir / "motions.npy", np.stack(ballet_motions))
        with open(ballet_dir / "ids.json", 'w') as f:
            json.dump(ballet_ids, f, indent=2)
    
    if mixed_motions:
        mixed_dir = imp_dir / "mixed"
        mixed_dir.mkdir(parents=True, exist_ok=True)
        np.save(mixed_dir / "motions.npy", np.stack(mixed_motions))
        with open(mixed_dir / "ids.json", 'w') as f:
            json.dump(mixed_ids, f, indent=2)
    
    # Save all combined
    all_motions = ballet_motions + mixed_motions
    all_ids = ballet_ids + mixed_ids
    if all_motions:
        all_dir = imp_dir / "all"
        all_dir.mkdir(parents=True, exist_ok=True)
        np.save(all_dir / "motions.npy", np.stack(all_motions))
        with open(all_dir / "ids.json", 'w') as f:
            json.dump(all_ids, f, indent=2)
    
    return {
        'ballet': (ballet_motions, ballet_ids),
        'mixed': (mixed_motions, mixed_ids)
    }


def create_splits(data: np.ndarray, ids: List[str], output_dir: Path, seed: int = 42):
    """Create train/val/test splits and save."""
    if len(data) == 0:
        return
    
    N = len(data)
    np.random.seed(seed)
    indices = np.random.permutation(N)
    
    train_end = int(N * 0.8)
    val_end = int(N * 0.9)
    
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for split_name, split_idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        if len(split_idx) > 0:
            np.save(output_dir / f"{split_name}.npy", data[split_idx])
            with open(output_dir / f"{split_name}_ids.json", 'w') as f:
                json.dump([ids[i] for i in split_idx], f, indent=2)
    
    # Save all
    np.save(output_dir / "all.npy", data)
    with open(output_dir / "all_ids.json", 'w') as f:
        json.dump(ids, f, indent=2)


def preprocess_all(config: Dict[str, Any]):
    """
    Run full preprocessing pipeline with ballet/mixed separation.
    """
    output_dir = Path(config.get('output', {}).get('base_dir', 'data/processed'))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each dataset
    aist_motions, aist_ids = process_aist(config, output_dir)
    finedance_data = process_finedance(config, output_dir)
    imperial_data = process_imperial(config, output_dir)
    
    # Combine ballet data (FineDance ballet + Imperial ballet)
    ballet_motions = []
    ballet_ids = []
    
    fd_ballet, fd_ballet_ids = finedance_data['ballet']
    imp_ballet, imp_ballet_ids = imperial_data['ballet']
    
    ballet_motions.extend(fd_ballet)
    ballet_ids.extend(fd_ballet_ids)
    ballet_motions.extend(imp_ballet)
    ballet_ids.extend(imp_ballet_ids)
    
    # Combine mixed data (AIST++ + FineDance mixed + Imperial mixed)
    mixed_motions = []
    mixed_ids = []
    
    mixed_motions.extend(aist_motions)
    mixed_ids.extend(aist_ids)
    
    fd_mixed, fd_mixed_ids = finedance_data['mixed']
    mixed_motions.extend(fd_mixed)
    mixed_ids.extend(fd_mixed_ids)
    
    imp_mixed, imp_mixed_ids = imperial_data['mixed']
    mixed_motions.extend(imp_mixed)
    mixed_ids.extend(imp_mixed_ids)
    
    # Create combined splits
    combined_dir = output_dir / "combined"
    
    if ballet_motions:
        ballet_array = np.stack(ballet_motions)
        create_splits(ballet_array, ballet_ids, combined_dir / "ballet")
        logger.info(f"Combined Ballet: {len(ballet_motions)} samples")
    
    if mixed_motions:
        mixed_array = np.stack(mixed_motions)
        create_splits(mixed_array, mixed_ids, combined_dir / "mixed")
        logger.info(f"Combined Mixed: {len(mixed_motions)} samples")
    
    # All combined
    all_motions = ballet_motions + mixed_motions
    all_ids = ballet_ids + mixed_ids
    
    if all_motions:
        all_array = np.stack(all_motions)
        create_splits(all_array, all_ids, combined_dir / "all")
        logger.info(f"Combined All: {len(all_motions)} samples")
    
    # Print summary
    logger.info("\n" + "="*50)
    logger.info("PREPROCESSING COMPLETE")
    logger.info("="*50)
    logger.info(f"AIST++: {len(aist_motions)} (all mixed)")
    logger.info(f"FineDance: {len(fd_ballet)} ballet, {len(fd_mixed)} mixed")
    logger.info(f"Imperial: {len(imp_ballet)} ballet, {len(imp_mixed)} mixed")
    logger.info("-"*50)
    logger.info(f"TOTAL Ballet: {len(ballet_motions)}")
    logger.info(f"TOTAL Mixed: {len(mixed_motions)}")
    logger.info(f"TOTAL All: {len(all_motions)}")
    logger.info("="*50)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Preprocess skeleton motion data for Ballet AI with ballet/mixed separation"
    )
    parser.add_argument(
        '--config', '-c',
        type=str,
        default='configs/preprocessing.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(config_path)
        logger.info(f"Loaded config from {config_path}")
    else:
        logger.warning(f"Config not found at {config_path}, using defaults")
        config = {}
    
    # Run preprocessing
    preprocess_all(config)


if __name__ == "__main__":
    main()
