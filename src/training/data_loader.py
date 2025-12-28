"""
Data Loading Utilities for Ballet Training.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, Tuple, Dict


class BalletDataset(Dataset):
    """
    Dataset for ballet motion data.
    
    Loads preprocessed .npy files with shape (N, T, J, C).
    """
    
    def __init__(
        self,
        data_path: str,
        labels: Optional[Dict] = None,
        transform = None
    ):
        """
        Args:
            data_path: Path to .npy file with motions
            labels: Optional dict with 'quality', 'deviation', 'pose' labels
            transform: Optional transform function
        """
        self.data = np.load(data_path).astype(np.float32)
        self.labels = labels
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        motion = self.data[idx]  # (T, J, C)
        
        if self.transform:
            motion = self.transform(motion)
        
        sample = {'motion': torch.from_numpy(motion)}
        
        # Add labels if available
        if self.labels is not None:
            if 'quality' in self.labels:
                sample['quality'] = torch.tensor(self.labels['quality'][idx])
            if 'pose' in self.labels:
                sample['pose'] = torch.tensor(self.labels['pose'][idx])
        
        return sample


class MotionDataset(Dataset):
    """
    Simple dataset for motion sequences.
    
    Just returns motion tensors, useful for pretraining.
    """
    
    def __init__(self, data_path: str):
        self.data = np.load(data_path).astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.data[idx])


def create_dataloaders(
    train_path: str,
    val_path: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 4
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Create train and validation dataloaders.
    
    Args:
        train_path: Path to training .npy file
        val_path: Optional path to validation .npy file
        batch_size: Batch size
        num_workers: Number of data loading workers
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = MotionDataset(train_path)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = None
    if val_path and Path(val_path).exists():
        val_dataset = MotionDataset(val_path)
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return train_loader, val_loader


def load_processed_data(base_path: str, category: str = 'all') -> Dict[str, str]:
    """
    Get paths for processed data.
    
    Args:
        base_path: Base path to processed data (e.g., 'data/processed')
        category: 'all', 'ballet', or 'mixed'
        
    Returns:
        Dict with 'train', 'val', 'test' paths
    """
    base = Path(base_path) / 'combined' / category
    
    return {
        'train': str(base / 'train.npy'),
        'val': str(base / 'val.npy'),
        'test': str(base / 'test.npy'),
        'all': str(base / 'all.npy'),
    }
