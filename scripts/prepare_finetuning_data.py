"""
Prepare Supervised Fine-tuning Data.

Creates expert-student pairs from Imperial dataset for supervised training.
Computes deviation labels and quality scores automatically.

Output: data/processed/finetuning/
"""

import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def load_imperial_data(raw_dir: Path):
    """
    Load Imperial ballet data with expert/intermediate/beginner levels.
    
    Returns:
        dict: {choreography: {level: data}}
    """
    data = {}
    
    # Ballet choreographies (b_ch0 to b_ch4)
    ballet_folders = sorted([d for d in raw_dir.iterdir() if d.name.startswith('b_ch')])
    
    for folder in ballet_folders:
        choreo_name = folder.name
        data[choreo_name] = {}
        
        for level in ['e', 'i', 'b']:  # expert, intermediate, beginner
            pattern = f"dance_level_{level}_{choreo_name}.npy"
            npy_file = folder / pattern
            
            if npy_file.exists():
                arr = np.load(npy_file)
                # Imperial format: (N, 3, T, J) = (100, 3, 1000, 21)
                # Transpose to (N, T, J, 3)
                if arr.ndim == 4 and arr.shape[1] == 3:
                    arr = np.transpose(arr, (0, 2, 3, 1))
                data[choreo_name][level] = arr
                logger.info(f"  {choreo_name}/{level}: {arr.shape}")
    
    return data


def normalize_sequence_length(motion, target_length=90):
    """Normalize motion sequence to target length."""
    T = motion.shape[0]
    if T == target_length:
        return motion
    
    # Resample using linear interpolation
    indices = np.linspace(0, T - 1, target_length).astype(int)
    return motion[indices]


def pad_joints(motion, target_joints=25):
    """Pad joint count to match NTU format (21 -> 25)."""
    J = motion.shape[1]
    if J == target_joints:
        return motion
    
    if J < target_joints:
        # Pad with zeros
        padding = np.zeros((motion.shape[0], target_joints - J, motion.shape[2]))
        return np.concatenate([motion, padding], axis=1)
    else:
        return motion[:, :target_joints, :]


def compute_deviation(student: np.ndarray, expert: np.ndarray) -> np.ndarray:
    """Compute per-joint deviation from expert reference."""
    return student - expert


def compute_quality_score(deviation: np.ndarray) -> np.ndarray:
    """
    Compute quality scores from deviation.
    
    Returns:
        (3,) array: [smoothness, balance, symmetry] in 0-1 range
    """
    # Magnitude of deviation per joint
    joint_errors = np.linalg.norm(deviation, axis=-1)  # (T, J)
    avg_error = joint_errors.mean()
    
    # Normalize to 0-1 (lower error = higher score)
    # Assuming max error ~1.0 (normalized skeleton)
    base_score = max(0, 1 - avg_error)
    
    # Smoothness: temporal consistency of error
    temporal_diff = np.diff(joint_errors, axis=0)
    smoothness = 1 - np.clip(np.abs(temporal_diff).mean() * 2, 0, 1)
    
    # Balance: symmetry of left/right errors
    # Imperial uses 21 joints, approximate left/right
    left_joints = [4, 5, 6, 7]  # Approximate
    right_joints = [8, 9, 10, 11]
    
    try:
        left_err = joint_errors[:, left_joints].mean()
        right_err = joint_errors[:, right_joints].mean()
        balance = 1 - np.clip(np.abs(left_err - right_err) * 2, 0, 1)
    except:
        balance = base_score
    
    # Symmetry: overall pose symmetry
    symmetry = base_score * 0.8 + balance * 0.2
    
    return np.array([smoothness, balance, symmetry], dtype=np.float32)


def create_training_pairs(data: dict, output_dir: Path, target_length=90, target_joints=25):
    """
    Create expert-student training pairs.
    
    Args:
        data: Imperial data dict
        output_dir: Output directory
        target_length: Target sequence length
        target_joints: Target joint count
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_students = []
    all_experts = []
    all_deviations = []
    all_quality = []
    all_choreo_ids = []
    
    for choreo_name, levels in data.items():
        if 'e' not in levels:
            logger.warning(f"No expert data for {choreo_name}, skipping")
            continue
        
        expert_data = levels['e']
        choreo_id = int(choreo_name.split('ch')[1])
        
        logger.info(f"\nProcessing {choreo_name}...")
        
        # Process expert
        expert_processed = []
        for i in range(len(expert_data)):
            motion = expert_data[i]
            motion = normalize_sequence_length(motion, target_length)
            motion = pad_joints(motion, target_joints)
            expert_processed.append(motion)
        expert_processed = np.stack(expert_processed)
        
        # Use mean expert as reference for this choreography
        expert_reference = expert_processed.mean(axis=0)  # (T, J, 3)
        
        # Process beginner as students
        if 'b' in levels:
            beginner_data = levels['b']
            for i in range(len(beginner_data)):
                motion = beginner_data[i]
                motion = normalize_sequence_length(motion, target_length)
                motion = pad_joints(motion, target_joints)
                
                deviation = compute_deviation(motion, expert_reference)
                quality = compute_quality_score(deviation)
                
                # Beginner quality penalty
                quality = quality * 0.6  # Range: 0-0.6
                
                all_students.append(motion)
                all_experts.append(expert_reference)
                all_deviations.append(deviation)
                all_quality.append(quality)
                all_choreo_ids.append(choreo_id)
        
        # Process intermediate as students (50%)
        if 'i' in levels:
            intermediate_data = levels['i']
            n_samples = len(intermediate_data)
            n_student = n_samples // 2
            
            for i in range(n_student):
                motion = intermediate_data[i]
                motion = normalize_sequence_length(motion, target_length)
                motion = pad_joints(motion, target_joints)
                
                deviation = compute_deviation(motion, expert_reference)
                quality = compute_quality_score(deviation)
                
                # Intermediate quality: slightly better than beginner
                quality = quality * 0.7 + 0.15  # Range: 0.15-0.85
                
                all_students.append(motion)
                all_experts.append(expert_reference)
                all_deviations.append(deviation)
                all_quality.append(quality)
                all_choreo_ids.append(choreo_id)
            
            # Other 50% of intermediate used as validation
            for i in range(n_student, n_samples):
                motion = intermediate_data[i]
                motion = normalize_sequence_length(motion, target_length)
                motion = pad_joints(motion, target_joints)
                
                deviation = compute_deviation(motion, expert_reference)
                quality = compute_quality_score(deviation)
                quality = quality * 0.75 + 0.1
                
                all_students.append(motion)
                all_experts.append(expert_reference)
                all_deviations.append(deviation)
                all_quality.append(quality)
                all_choreo_ids.append(choreo_id + 100)  # Mark as validation
    
    # Convert to arrays
    students = np.stack(all_students).astype(np.float32)
    experts = np.stack(all_experts).astype(np.float32)
    deviations = np.stack(all_deviations).astype(np.float32)
    quality = np.stack(all_quality).astype(np.float32)
    choreo_ids = np.array(all_choreo_ids, dtype=np.int32)
    
    # Split train/val
    train_mask = choreo_ids < 100
    val_mask = choreo_ids >= 100
    
    # Save training data
    train_dir = output_dir / 'train'
    train_dir.mkdir(exist_ok=True)
    
    np.save(train_dir / 'students.npy', students[train_mask])
    np.save(train_dir / 'experts.npy', experts[train_mask])
    np.save(train_dir / 'deviations.npy', deviations[train_mask])
    np.save(train_dir / 'quality_scores.npy', quality[train_mask])
    
    logger.info(f"\nTraining data: {train_mask.sum()} samples")
    logger.info(f"  Students: {students[train_mask].shape}")
    logger.info(f"  Quality scores: {quality[train_mask].shape}")
    
    # Save validation data
    val_dir = output_dir / 'val'
    val_dir.mkdir(exist_ok=True)
    
    np.save(val_dir / 'students.npy', students[val_mask])
    np.save(val_dir / 'experts.npy', experts[val_mask])
    np.save(val_dir / 'deviations.npy', deviations[val_mask])
    np.save(val_dir / 'quality_scores.npy', quality[val_mask])
    
    logger.info(f"\nValidation data: {val_mask.sum()} samples")
    
    # Save expert references (one per choreography)
    ref_dir = output_dir / 'references'
    ref_dir.mkdir(exist_ok=True)
    
    unique_refs = {}
    for choreo_name, levels in data.items():
        if 'e' in levels:
            expert_data = levels['e']
            processed = []
            for motion in expert_data:
                motion = normalize_sequence_length(motion, target_length)
                motion = pad_joints(motion, target_joints)
                processed.append(motion)
            mean_ref = np.mean(processed, axis=0)
            unique_refs[choreo_name] = mean_ref
            np.save(ref_dir / f'{choreo_name}_expert.npy', mean_ref)
    
    logger.info(f"\nSaved {len(unique_refs)} expert references")
    
    return {
        'train_samples': train_mask.sum(),
        'val_samples': val_mask.sum(),
        'references': len(unique_refs)
    }


def main():
    """Main entry point."""
    raw_dir = Path('raw/ImperialDance')
    output_dir = Path('data/processed/finetuning')
    
    if not raw_dir.exists():
        logger.error(f"Raw data not found: {raw_dir}")
        return
    
    logger.info("="*50)
    logger.info("Preparing Supervised Fine-tuning Data")
    logger.info("="*50)
    
    # Load data
    logger.info("\nLoading Imperial ballet data...")
    data = load_imperial_data(raw_dir)
    
    # Create training pairs
    stats = create_training_pairs(data, output_dir)
    
    logger.info("\n" + "="*50)
    logger.info("DONE!")
    logger.info(f"  Training samples: {stats['train_samples']}")
    logger.info(f"  Validation samples: {stats['val_samples']}")
    logger.info(f"  Expert references: {stats['references']}")
    logger.info(f"  Output: {output_dir}")
    logger.info("="*50)


if __name__ == '__main__':
    main()
