"""
Video to Skeleton Converter for Ballet Analysis.

Downloads ballet videos and extracts skeleton data for model inference.

Usage:
    python video_to_skeleton.py --url "youtube_url" --output skeleton.npy
    python video_to_skeleton.py --file video.mp4 --output skeleton.npy
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
import subprocess
import sys

# Install dependencies if needed
def install_deps():
    deps = ['opencv-python', 'yt-dlp']
    for dep in deps:
        try:
            __import__(dep.replace('-', '_').replace('opencv-python', 'cv2'))
        except ImportError:
            print(f"Installing {dep}...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', dep, '-q'])
    
    # MediaPipe - use compatible version
    try:
        import mediapipe as mp
        _ = mp.solutions.pose
    except (ImportError, AttributeError):
        print("Installing mediapipe...")
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'mediapipe==0.10.14', '-q'])

install_deps()

import mediapipe as mp


# MediaPipe to NTU-25 joint mapping
# MediaPipe has 33 landmarks, NTU has 25 joints
MEDIAPIPE_TO_NTU = {
    0: 0,    # Nose -> Pelvis (approximate)
    11: 4,   # Left shoulder -> L_Shoulder
    12: 8,   # Right shoulder -> R_Shoulder
    13: 5,   # Left elbow -> L_Elbow
    14: 9,   # Right elbow -> R_Elbow
    15: 6,   # Left wrist -> L_Wrist
    16: 10,  # Right wrist -> R_Wrist
    23: 12,  # Left hip -> L_Hip
    24: 16,  # Right hip -> R_Hip
    25: 13,  # Left knee -> L_Knee
    26: 17,  # Right knee -> R_Knee
    27: 14,  # Left ankle -> L_Ankle
    28: 18,  # Right ankle -> R_Ankle
}


def download_video(url: str, output_path: str = "temp_video.mp4") -> str:
    """Download video from YouTube or other sources."""
    print(f"Downloading video from: {url}")
    
    try:
        import yt_dlp
        
        ydl_opts = {
            'format': 'best[ext=mp4][height<=720]',
            'outtmpl': output_path,
            'quiet': True,
            'no_warnings': True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        
        print(f"✓ Downloaded: {output_path}")
        return output_path
    
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return None


def extract_skeleton(video_path: str, target_frames: int = 90) -> np.ndarray:
    """
    Extract skeleton from video using MediaPipe.
    
    Returns:
        skeleton: (T, 25, 3) numpy array in NTU format
    """
    print(f"Extracting skeleton from: {video_path}")
    
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,  # Most accurate
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video: {total_frames} frames @ {fps:.1f} FPS")
    
    all_poses = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        results = pose.process(rgb)
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            
            # Initialize NTU skeleton with zeros
            ntu_joints = np.zeros((25, 3))
            
            # Map MediaPipe landmarks to NTU joints
            for mp_idx, ntu_idx in MEDIAPIPE_TO_NTU.items():
                lm = landmarks[mp_idx]
                ntu_joints[ntu_idx] = [lm.x, lm.y, lm.z]
            
            # Fill missing joints with interpolation
            # Spine joints (1, 2, 3, 20)
            if ntu_joints[4].any() and ntu_joints[12].any():
                spine_base = (ntu_joints[12] + ntu_joints[16]) / 2  # Hip center
                shoulder_center = (ntu_joints[4] + ntu_joints[8]) / 2
                ntu_joints[0] = spine_base  # Pelvis
                ntu_joints[1] = spine_base * 0.7 + shoulder_center * 0.3  # Spine
                ntu_joints[2] = spine_base * 0.4 + shoulder_center * 0.6  # Neck approx
                ntu_joints[20] = spine_base * 0.5 + shoulder_center * 0.5  # Spine middle
            
            # Head (3)
            if landmarks[0].x:  # Nose
                ntu_joints[3] = [landmarks[0].x, landmarks[0].y, landmarks[0].z]
            
            # Hands (7, 11) - use wrists for now
            ntu_joints[7] = ntu_joints[6]  # L_Hand = L_Wrist
            ntu_joints[11] = ntu_joints[10]  # R_Hand = R_Wrist
            
            # Feet (15, 19)
            ntu_joints[15] = ntu_joints[14]  # L_Foot = L_Ankle
            ntu_joints[19] = ntu_joints[18]  # R_Foot = R_Ankle
            
            all_poses.append(ntu_joints)
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"  Processed {frame_count}/{total_frames} frames...")
    
    cap.release()
    pose.close()
    
    if not all_poses:
        raise ValueError("No poses detected in video!")
    
    poses = np.array(all_poses)
    print(f"Extracted {len(poses)} poses")
    
    # Normalize coordinates (0-1 range)
    poses = normalize_skeleton(poses)
    
    # Resample to target frames
    if len(poses) != target_frames:
        indices = np.linspace(0, len(poses) - 1, target_frames).astype(int)
        poses = poses[indices]
    
    print(f"✓ Final skeleton: {poses.shape}")
    return poses.astype(np.float32)


def normalize_skeleton(poses: np.ndarray) -> np.ndarray:
    """Normalize skeleton to standard scale."""
    # Center around pelvis
    pelvis = poses[:, 0:1, :]
    poses = poses - pelvis
    
    # Scale by torso length
    spine_length = np.linalg.norm(poses[:, 2, :] - poses[:, 0, :], axis=-1, keepdims=True)
    spine_length = np.clip(spine_length, 0.01, None)
    poses = poses / spine_length[:, :, np.newaxis]
    
    return poses


def search_and_download(query: str = "ballet beginner tutorial") -> str:
    """Search YouTube and download first result."""
    print(f"Searching for: '{query}'...")
    
    try:
        import yt_dlp
        
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'extract_flat': True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            result = ydl.extract_info(f"ytsearch5:{query}", download=False)
        
        if result and 'entries' in result:
            entries = result['entries']
            print(f"Found {len(entries)} videos:")
            for i, entry in enumerate(entries[:5]):
                print(f"  {i+1}. {entry.get('title', 'Unknown')[:50]}...")
            
            # Download first result
            video_url = f"https://youtube.com/watch?v={entries[0]['id']}"
            return download_video(video_url)
    
    except Exception as e:
        print(f"Search failed: {e}")
    
    return None


def main():
    parser = argparse.ArgumentParser(description='Convert video to skeleton for ballet analysis')
    parser.add_argument('--url', type=str, help='YouTube/video URL')
    parser.add_argument('--file', type=str, help='Local video file path')
    parser.add_argument('--search', type=str, help='Search query for YouTube')
    parser.add_argument('--output', type=str, default='skeleton.npy', help='Output skeleton file')
    parser.add_argument('--frames', type=int, default=90, help='Target number of frames')
    
    args = parser.parse_args()
    
    video_path = None
    
    # Get video
    if args.file:
        video_path = args.file
    elif args.url:
        video_path = download_video(args.url)
    elif args.search:
        video_path = search_and_download(args.search)
    else:
        # Interactive mode
        print("="*50)
        print("🩰 Video to Skeleton Converter")
        print("="*50)
        print("\nOptions:")
        print("  1. Paste YouTube URL")
        print("  2. Search for ballet video")
        print("  3. Use local file")
        
        choice = input("\nChoice (1/2/3): ").strip()
        
        if choice == '1':
            url = input("YouTube URL: ").strip()
            video_path = download_video(url)
        elif choice == '2':
            query = input("Search query [ballet beginner]: ").strip() or "ballet beginner tutorial"
            video_path = search_and_download(query)
        elif choice == '3':
            video_path = input("Video file path: ").strip()
    
    if not video_path or not Path(video_path).exists():
        print("❌ No valid video source!")
        return
    
    # Extract skeleton
    try:
        skeleton = extract_skeleton(video_path, args.frames)
        
        # Save
        output_path = Path(args.output)
        np.save(output_path, skeleton)
        print(f"\n✓ Saved skeleton to: {output_path}")
        print(f"  Shape: {skeleton.shape}")
        print(f"\n📝 Use in inference:")
        print(f"  skeleton = np.load('{output_path}')")
        
        # Cleanup temp video
        if 'temp_video' in str(video_path):
            Path(video_path).unlink()
            print("  (Cleaned up temp video)")
        
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == '__main__':
    main()
