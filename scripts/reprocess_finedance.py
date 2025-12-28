"""
Reprocess FineDance with correct style detection.
Fixes "Classic" style to be detected as ballet.

Run: python scripts/reprocess_finedance.py
"""

import json
import numpy as np
from pathlib import Path
import sys
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.joint_mapper import JointMapper
from src.preprocessing.normalizers import normalize_skeleton

# Ballet-related styles (case-insensitive)
BALLET_STYLES = {'classic', 'classical', 'ballet', 'contemporary', 'modern', 'lyrical'}

def is_ballet_style(style1: str, style2: str) -> bool:
    s1 = (style1 or '').lower()
    s2 = (style2 or '').lower()
    
    for style in BALLET_STYLES:
        if style in s1 or style in s2:
            return True
    return False

def main():
    base_dir = Path(".")
    motion_dir = base_dir / "raw/FineDance/motion"
    label_dir = base_dir / "raw/FineDance/label_json"
    output_dir = base_dir / "data/processed/finedance"
    
    # Clear existing
    if output_dir.exists():
        shutil.rmtree(output_dir)
    
    joint_mapper = JointMapper(source_format='smpl')
    
    ballet_motions, ballet_ids = [], []
    mixed_motions, mixed_ids = [], []
    
    motion_files = sorted(motion_dir.glob("*.npy"))
    print(f"Found {len(motion_files)} motion files")
    
    for motion_file in motion_files:
        motion_id = motion_file.stem
        
        try:
            motion = np.load(motion_file)
            
            # Reshape (T, 315) -> (T, 22, 3)
            if motion.ndim == 2 and motion.shape[1] == 315:
                T = motion.shape[0]
                motion = motion[:, :66].reshape(T, 22, 3)
            elif motion.ndim == 2 and motion.shape[1] % 3 == 0:
                T = motion.shape[0]
                num_joints = motion.shape[1] // 3
                motion = motion.reshape(T, num_joints, 3)
            
            # Map and normalize
            motion = joint_mapper.map_joints(motion)
            motion, _ = normalize_skeleton(motion, target_frames=90)
            
            if motion.shape != (90, 25, 3):
                continue
            
            motion = motion.astype(np.float32)
            
        except Exception as e:
            print(f"Error processing {motion_id}: {e}")
            continue
        
        # Check style
        label_file = label_dir / f"{motion_id}.json"
        is_ballet = False
        
        if label_file.exists():
            try:
                with open(label_file, 'r') as f:
                    label = json.load(f)
                style1 = label.get('style1', '')
                style2 = label.get('style2', '')
                is_ballet = is_ballet_style(style1, style2)
                
                if is_ballet:
                    print(f"  {motion_id}: {style1}/{style2} -> BALLET")
            except:
                pass
        
        if is_ballet:
            ballet_motions.append(motion)
            ballet_ids.append(f"finedance/{motion_id}")
        else:
            mixed_motions.append(motion)
            mixed_ids.append(f"finedance/{motion_id}")
    
    print(f"\nFineDance: {len(ballet_motions)} ballet, {len(mixed_motions)} mixed")
    
    # Save
    if ballet_motions:
        ballet_dir = output_dir / "ballet"
        ballet_dir.mkdir(parents=True, exist_ok=True)
        np.save(ballet_dir / "motions.npy", np.stack(ballet_motions))
        with open(ballet_dir / "ids.json", 'w') as f:
            json.dump(ballet_ids, f, indent=2)
        print(f"Saved ballet: {len(ballet_motions)}")
    
    if mixed_motions:
        mixed_dir = output_dir / "mixed"
        mixed_dir.mkdir(parents=True, exist_ok=True)
        np.save(mixed_dir / "motions.npy", np.stack(mixed_motions))
        with open(mixed_dir / "ids.json", 'w') as f:
            json.dump(mixed_ids, f, indent=2)
        print(f"Saved mixed: {len(mixed_motions)}")
    
    # Save all
    all_motions = ballet_motions + mixed_motions
    all_ids = ballet_ids + mixed_ids
    all_dir = output_dir / "all"
    all_dir.mkdir(parents=True, exist_ok=True)
    np.save(all_dir / "motions.npy", np.stack(all_motions))
    with open(all_dir / "ids.json", 'w') as f:
        json.dump(all_ids, f, indent=2)
    
    # Update combined/ballet
    combined_ballet_dir = base_dir / "data/processed/combined/ballet"
    
    if combined_ballet_dir.exists():
        # Load existing imperial ballet
        imperial_ballet_file = base_dir / "data/processed/imperial/ballet/motions.npy"
        imperial_ballet_ids_file = base_dir / "data/processed/imperial/ballet/ids.json"
        
        existing_motions = []
        existing_ids = []
        
        if imperial_ballet_file.exists():
            existing_motions.append(np.load(imperial_ballet_file))
            with open(imperial_ballet_ids_file, 'r') as f:
                existing_ids.extend(json.load(f))
        
        # Add FineDance ballet
        if ballet_motions:
            existing_motions.append(np.stack(ballet_motions))
            existing_ids.extend(ballet_ids)
        
        if existing_motions:
            all_ballet = np.concatenate(existing_motions, axis=0)
            
            # Create splits
            N = len(all_ballet)
            np.random.seed(42)
            indices = np.random.permutation(N)
            
            train_end = int(N * 0.8)
            val_end = int(N * 0.9)
            
            np.save(combined_ballet_dir / "train.npy", all_ballet[indices[:train_end]])
            np.save(combined_ballet_dir / "val.npy", all_ballet[indices[train_end:val_end]])
            np.save(combined_ballet_dir / "test.npy", all_ballet[indices[val_end:]])
            np.save(combined_ballet_dir / "all.npy", all_ballet)
            
            with open(combined_ballet_dir / "all_ids.json", 'w') as f:
                json.dump(existing_ids, f, indent=2)
            
            print(f"\nUpdated combined/ballet: {len(all_ballet)} total")
    
    print("\nDone!")

if __name__ == "__main__":
    main()
