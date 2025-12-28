"""
Upload processed data to Kaggle as a dataset.

Usage:
    python scripts/upload_to_kaggle.py --dataset-name ballet-motion-processed
"""

import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_dataset_metadata(
    dataset_name: str,
    title: str,
    output_dir: Path
) -> Path:
    """Create Kaggle dataset metadata file."""
    # Get Kaggle username from environment or kaggle.json
    username = os.environ.get('KAGGLE_USERNAME', 'your-username')
    
    # Try to get from kaggle.json
    kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'
    if kaggle_json.exists():
        try:
            with open(kaggle_json) as f:
                creds = json.load(f)
                username = creds.get('username', username)
        except:
            pass
    
    metadata = {
        "title": title,
        "id": f"{username}/{dataset_name}",
        "licenses": [{"name": "CC0-1.0"}],
        "keywords": ["dance", "motion", "skeleton", "ballet", "ai"],
        "resources": []
    }
    
    metadata_path = output_dir / "dataset-metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Created metadata at {metadata_path}")
    return metadata_path


def prepare_upload_folder(
    source_dir: Path,
    upload_dir: Path,
    include_src: bool = True
):
    """Prepare folder for Kaggle upload."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy processed data
    processed_dir = source_dir / "data" / "processed"
    if processed_dir.exists():
        shutil.copytree(
            processed_dir, 
            upload_dir / "processed",
            dirs_exist_ok=True
        )
        logger.info(f"Copied processed data")
    
    # Copy metadata
    metadata_dir = source_dir / "data" / "metadata"
    if metadata_dir.exists():
        shutil.copytree(
            metadata_dir,
            upload_dir / "metadata",
            dirs_exist_ok=True
        )
        logger.info(f"Copied metadata")
    
    # Copy splits
    splits_dir = source_dir / "data" / "splits"
    if splits_dir.exists():
        shutil.copytree(
            splits_dir,
            upload_dir / "splits",
            dirs_exist_ok=True
        )
        logger.info(f"Copied splits")
    
    # Optionally copy source code
    if include_src:
        src_dir = source_dir / "src"
        if src_dir.exists():
            shutil.copytree(
                src_dir,
                upload_dir / "src",
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc')
            )
            logger.info(f"Copied source code")


def upload_to_kaggle(upload_dir: Path, new: bool = True):
    """Upload folder to Kaggle."""
    try:
        if new:
            cmd = ["kaggle", "datasets", "create", "-p", str(upload_dir)]
        else:
            cmd = ["kaggle", "datasets", "version", "-p", str(upload_dir), "-m", "Updated data"]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("Upload successful!")
            logger.info(result.stdout)
        else:
            logger.error(f"Upload failed: {result.stderr}")
            
    except FileNotFoundError:
        logger.error("Kaggle CLI not found. Install with: pip install kaggle")
        logger.info("Manual upload instructions:")
        logger.info(f"1. Go to https://www.kaggle.com/datasets")
        logger.info(f"2. Click 'New Dataset'")
        logger.info(f"3. Upload contents of: {upload_dir}")


def main():
    parser = argparse.ArgumentParser(description="Upload data to Kaggle")
    parser.add_argument(
        '--dataset-name', '-n',
        type=str,
        default='ballet-motion-processed',
        help='Kaggle dataset name'
    )
    parser.add_argument(
        '--title', '-t',
        type=str,
        default='Ballet Motion Analysis - Processed Data',
        help='Dataset title'
    )
    parser.add_argument(
        '--source-dir', '-s',
        type=str,
        default='.',
        help='Source project directory'
    )
    parser.add_argument(
        '--upload-dir', '-u',
        type=str,
        default='kaggle_upload',
        help='Temporary upload directory'
    )
    parser.add_argument(
        '--include-src',
        action='store_true',
        help='Include source code in upload'
    )
    parser.add_argument(
        '--update',
        action='store_true',
        help='Update existing dataset instead of creating new'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Prepare but do not upload'
    )
    
    args = parser.parse_args()
    
    source_dir = Path(args.source_dir).resolve()
    upload_dir = Path(args.upload_dir).resolve()
    
    logger.info(f"Source directory: {source_dir}")
    logger.info(f"Upload directory: {upload_dir}")
    
    # Prepare upload folder
    prepare_upload_folder(source_dir, upload_dir, args.include_src)
    
    # Create metadata
    create_dataset_metadata(args.dataset_name, args.title, upload_dir)
    
    if args.dry_run:
        logger.info(f"Dry run complete. Upload folder ready at: {upload_dir}")
    else:
        upload_to_kaggle(upload_dir, new=not args.update)


if __name__ == "__main__":
    main()
