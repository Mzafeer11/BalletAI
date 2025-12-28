"""
Download pretrained CTR-GCN weights.

This script downloads CTR-GCN pretrained weights from the original repository
and converts them for use with our TensorFlow implementation.

Usage:
    python scripts/download_pretrained.py
"""

import os
import urllib.request
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Pretrained model URLs (these are placeholders - actual URLs depend on availability)
PRETRAINED_URLS = {
    'ctrgcn_ntu60': 'https://github.com/Uason-Chen/CTR-GCN/releases/download/v1.0/ctrgcn_ntu60_xsub.pt',
    'ctrgcn_ntu120': 'https://github.com/Uason-Chen/CTR-GCN/releases/download/v1.0/ctrgcn_ntu120_xsub.pt',
}


def download_file(url: str, output_path: Path) -> bool:
    """Download file from URL."""
    try:
        logger.info(f"Downloading from {url}")
        urllib.request.urlretrieve(url, output_path)
        logger.info(f"Saved to {output_path}")
        return True
    except Exception as e:
        logger.error(f"Download failed: {e}")
        return False


def convert_pytorch_to_tensorflow(pytorch_path: Path, output_path: Path):
    """
    Convert PyTorch weights to TensorFlow format.
    
    Note: This is a placeholder. Actual conversion requires:
    1. Loading PyTorch weights
    2. Mapping layer names
    3. Transposing weight matrices as needed
    4. Saving in TensorFlow format
    """
    logger.warning("PyTorch to TensorFlow conversion not yet implemented")
    logger.info("You will need to:")
    logger.info("1. Download the PyTorch weights manually")
    logger.info("2. Use the conversion script (to be implemented)")
    logger.info("3. Or train from scratch with our TensorFlow implementation")


def main():
    output_dir = Path("pretrained")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 50)
    logger.info("CTR-GCN Pretrained Weights Downloader")
    logger.info("=" * 50)
    
    # Note about pretrained weights
    logger.info("")
    logger.info("IMPORTANT: CTR-GCN original weights are in PyTorch format.")
    logger.info("Since we're using TensorFlow, you have two options:")
    logger.info("")
    logger.info("Option 1: Convert PyTorch weights to TensorFlow")
    logger.info("  - Download PyTorch weights from CTR-GCN repository")
    logger.info("  - Use conversion script (implementation needed)")
    logger.info("")
    logger.info("Option 2: Train from scratch (Recommended)")
    logger.info("  - Our CTR-GCN TensorFlow implementation")
    logger.info("  - Train on NTU-RGB+D or directly on dance data")
    logger.info("")
    logger.info("For now, we'll create placeholder files...")
    
    # Create placeholder info file
    info_path = output_dir / "README.md"
    with open(info_path, 'w') as f:
        f.write("# Pretrained Models\n\n")
        f.write("Place pretrained model weights here.\n\n")
        f.write("## CTR-GCN Weights\n\n")
        f.write("The original CTR-GCN weights are in PyTorch format.\n")
        f.write("See: https://github.com/Uason-Chen/CTR-GCN\n\n")
        f.write("## Training Options\n\n")
        f.write("1. **From scratch**: Train our TensorFlow CTR-GCN on dance data\n")
        f.write("2. **Convert**: Convert PyTorch weights to TensorFlow\n")
        f.write("3. **Alternative**: Use a TensorFlow action recognition model\n\n")
        f.write("## Expected Files\n\n")
        f.write("- `ctrgcn_ntu120.weights.h5` - NTU-RGB+D 120 pretrained\n")
        f.write("- `ctrgcn_dance.weights.h5` - Dance fine-tuned (after Stage 2)\n")
        f.write("- `ctrgcn_ballet.weights.h5` - Ballet fine-tuned (after Stage 3)\n")
    
    logger.info(f"Created README at {info_path}")
    logger.info("")
    logger.info("Next steps:")
    logger.info("1. Run preprocessing: python src/preprocessing/preprocess.py")
    logger.info("2. Start training from scratch on your dance data")


if __name__ == "__main__":
    main()
