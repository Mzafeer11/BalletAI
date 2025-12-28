"""
Ballet Motion Analyzer - Inference Pipeline

Loads trained model and generates feedback for ballet motion input.

Input Options:
1. Processed .npy file (ready to use)
2. Random sample from test data
3. Video file (requires pose extraction - future)

Output:
- Quality scores (smoothness, balance, symmetry)
- Joint-specific deviations
- Text feedback
"""

import torch
import numpy as np
from pathlib import Path
import json
import argparse
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from models.ballet_analyzer import BalletMotionAnalyzer


# Joint names for NTU-style skeleton (25 joints)
JOINT_NAMES = [
    'Pelvis', 'Spine', 'Neck', 'Head',
    'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand',
    'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand',
    'L_Hip', 'L_Knee', 'L_Ankle', 'L_Foot',
    'R_Hip', 'R_Knee', 'R_Ankle', 'R_Foot',
    'Spine1', 'L_Finger', 'L_Thumb', 'R_Finger', 'R_Thumb'
]

# Important joints for ballet feedback
BALLET_JOINTS = {
    'arms': [4, 5, 6, 8, 9, 10],
    'legs': [12, 13, 14, 16, 17, 18],
    'torso': [0, 1, 2, 20],
    'head': [3]
}


def load_model(checkpoint_path: str, device: str = 'cpu'):
    """Load trained model from checkpoint."""
    print(f"Loading model from: {checkpoint_path}")
    
    model = BalletMotionAnalyzer(
        num_joints=25,
        in_channels=3,
        num_poses=20
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"✓ Model loaded ({sum(p.numel() for p in model.parameters()):,} parameters)")
    
    return model


def load_input(input_path: str = None, test_dir: str = None, sample_idx: int = 0):
    """
    Load motion input from file or test data.
    
    Returns:
        motion: (90, 25, 3) numpy array
    """
    if input_path and Path(input_path).exists():
        motion = np.load(input_path)
        if motion.ndim == 3:
            return motion
        elif motion.ndim == 4:
            return motion[sample_idx]
    
    # Fallback to test data
    test_path = Path(test_dir) if test_dir else Path('data/processed/combined/ballet/test.npy')
    if test_path.exists():
        data = np.load(test_path)
        print(f"Loaded test data: {data.shape}")
        return data[sample_idx % len(data)]
    
    # Fallback to finetuning validation data
    val_path = Path('data/processed/finetuning/val/students.npy')
    if val_path.exists():
        data = np.load(val_path)
        print(f"Loaded validation data: {data.shape}")
        return data[sample_idx % len(data)]
    
    raise FileNotFoundError("No input data found!")


def load_expert_reference(choreo_idx: int = 0):
    """Load expert reference for comparison."""
    ref_dir = Path('data/processed/finetuning/references')
    if ref_dir.exists():
        refs = list(ref_dir.glob('*.npy'))
        if refs:
            ref = np.load(refs[choreo_idx % len(refs)])
            return ref
    return None


def analyze_deviations(deviations: np.ndarray) -> dict:
    """
    Analyze joint deviations and identify problems.
    
    Args:
        deviations: (25, 3) deviation vectors per joint
    
    Returns:
        Analysis dict with problem joints and severity
    """
    # Compute magnitude per joint
    magnitudes = np.linalg.norm(deviations, axis=-1)  # (25,)
    
    # Find problematic joints (above threshold)
    threshold = np.percentile(magnitudes, 75)  # Top 25% are problems
    
    problems = []
    for joint_idx, mag in enumerate(magnitudes):
        if mag > threshold:
            # Determine direction of deviation
            dev = deviations[joint_idx]
            direction = []
            if abs(dev[0]) > 0.1:
                direction.append('left' if dev[0] > 0 else 'right')
            if abs(dev[1]) > 0.1:
                direction.append('up' if dev[1] > 0 else 'down')
            if abs(dev[2]) > 0.1:
                direction.append('forward' if dev[2] > 0 else 'backward')
            
            problems.append({
                'joint': JOINT_NAMES[joint_idx] if joint_idx < len(JOINT_NAMES) else f'Joint_{joint_idx}',
                'joint_idx': joint_idx,
                'magnitude': float(mag),
                'direction': direction,
                'deviation': dev.tolist()
            })
    
    # Sort by severity
    problems.sort(key=lambda x: x['magnitude'], reverse=True)
    
    # Categorize by body part
    categories = {}
    for part, joints in BALLET_JOINTS.items():
        part_mags = magnitudes[joints]
        categories[part] = {
            'avg_deviation': float(part_mags.mean()),
            'max_deviation': float(part_mags.max()),
            'joint_count': len(joints)
        }
    
    return {
        'problems': problems[:5],  # Top 5 issues
        'categories': categories,
        'overall_deviation': float(magnitudes.mean())
    }


def generate_feedback(quality_scores: np.ndarray, deviation_analysis: dict) -> list:
    """Generate human-readable feedback text."""
    feedback = []
    
    # Quality assessment
    smoothness, balance, symmetry = quality_scores * 10  # Scale to 0-10
    
    avg_quality = (smoothness + balance + symmetry) / 3
    
    if avg_quality >= 8:
        feedback.append(f"✅ Excellent performance! Overall quality: {avg_quality:.1f}/10")
    elif avg_quality >= 6:
        feedback.append(f"👍 Good performance. Overall quality: {avg_quality:.1f}/10")
    else:
        feedback.append(f"⚠️ Needs improvement. Overall quality: {avg_quality:.1f}/10")
    
    # Quality breakdown
    feedback.append(f"\nQuality Breakdown:")
    feedback.append(f"  Smoothness: {smoothness:.1f}/10")
    feedback.append(f"  Balance: {balance:.1f}/10")
    feedback.append(f"  Symmetry: {symmetry:.1f}/10")
    
    # Specific corrections
    if deviation_analysis['problems']:
        feedback.append(f"\n🔧 Corrections Needed:")
        for prob in deviation_analysis['problems'][:3]:
            joint = prob['joint']
            mag = prob['magnitude']
            dirs = ', '.join(prob['direction']) if prob['direction'] else 'slightly off'
            
            severity = "Minor" if mag < 0.3 else "Notable" if mag < 0.6 else "Major"
            feedback.append(f"  • {joint}: {severity} deviation ({dirs})")
    
    # Body part summary
    feedback.append(f"\n📊 Body Part Analysis:")
    for part, stats in deviation_analysis['categories'].items():
        status = "✓" if stats['avg_deviation'] < 0.3 else "⚠"
        feedback.append(f"  {status} {part.capitalize()}: {stats['avg_deviation']:.2f} avg deviation")
    
    return feedback


def run_inference(
    model: torch.nn.Module,
    motion: np.ndarray,
    device: str = 'cpu',
    expert_ref: np.ndarray = None
):
    """
    Run inference on motion data.
    
    Returns:
        dict with predictions and analysis
    """
    # Prepare input
    motion_tensor = torch.from_numpy(motion).float().unsqueeze(0).to(device)
    
    # Run model
    with torch.no_grad():
        outputs = model(motion_tensor)
    
    # Extract predictions
    quality_scores = outputs['quality_scores'].cpu().numpy()[0]  # (3,)
    joint_deviations = outputs['joint_deviations'].cpu().numpy()[0]  # (25, 3)
    pose_logits = outputs['pose_logits'].cpu().numpy()[0]  # (20,)
    
    # Analyze deviations
    deviation_analysis = analyze_deviations(joint_deviations)
    
    # Generate feedback
    feedback = generate_feedback(quality_scores, deviation_analysis)
    
    return {
        'quality_scores': {
            'smoothness': float(quality_scores[0] * 10),
            'balance': float(quality_scores[1] * 10),
            'symmetry': float(quality_scores[2] * 10)
        },
        'deviation_analysis': deviation_analysis,
        'feedback': feedback,
        'pose_prediction': int(pose_logits.argmax())
    }


def main():
    parser = argparse.ArgumentParser(description='Ballet Motion Analyzer Inference')
    parser.add_argument('--checkpoint', type=str, 
                        default='checkpoints/stage3_ballet/best_finetuned.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--input', type=str, default=None,
                        help='Path to input .npy file')
    parser.add_argument('--sample', type=int, default=0,
                        help='Sample index from test data')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device (cpu or cuda)')
    parser.add_argument('--output', type=str, default=None,
                        help='Save results to JSON file')
    
    args = parser.parse_args()
    
    print("="*60)
    print("🩰 Ballet Motion Analyzer - Inference")
    print("="*60)
    
    # Load model
    model = load_model(args.checkpoint, args.device)
    
    # Load input
    print(f"\nLoading motion data (sample {args.sample})...")
    motion = load_input(args.input, sample_idx=args.sample)
    print(f"Motion shape: {motion.shape}")
    
    # Load reference (optional)
    expert_ref = load_expert_reference()
    if expert_ref is not None:
        print(f"Expert reference loaded: {expert_ref.shape}")
    
    # Run inference
    print("\nAnalyzing motion...")
    results = run_inference(model, motion, args.device, expert_ref)
    
    # Print feedback
    print("\n" + "="*60)
    print("📋 ANALYSIS RESULTS")
    print("="*60)
    for line in results['feedback']:
        print(line)
    print("="*60)
    
    # Save results
    if args.output:
        # Convert numpy types to Python types for JSON
        json_results = {
            'quality_scores': results['quality_scores'],
            'deviation_analysis': {
                'problems': results['deviation_analysis']['problems'],
                'categories': results['deviation_analysis']['categories'],
                'overall_deviation': results['deviation_analysis']['overall_deviation']
            },
            'feedback': results['feedback'],
            'pose_prediction': results['pose_prediction']
        }
        with open(args.output, 'w') as f:
            json.dump(json_results, f, indent=2)
        print(f"\n✓ Results saved to: {args.output}")


if __name__ == '__main__':
    main()
