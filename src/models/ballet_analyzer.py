"""
Ballet Motion Analyzer - PyTorch.

Combines CTR-GCN backbone with ballet-specific analysis heads:
- Quality Score (smoothness, balance, symmetry)
- Joint Deviations (per-joint deviation vectors)
- Pose Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from .ctrgcn import CTRGCN


class QualityHead(nn.Module):
    """Predicts quality scores (0-10 scale)."""
    
    def __init__(self, embed_dim: int, num_scores: int = 3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_scores),
            nn.Sigmoid()  # Output 0-1, scale to 0-10 later
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class DeviationHead(nn.Module):
    """Predicts per-joint deviation vectors."""
    
    def __init__(self, embed_dim: int, num_joints: int = 25):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_joints * 3)  # 25 joints × 3D
        )
        self.num_joints = num_joints
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fc(x)
        return out.view(-1, self.num_joints, 3)


class PoseHead(nn.Module):
    """Classifies ballet poses."""
    
    def __init__(self, embed_dim: int, num_poses: int = 20):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_poses)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class BalletMotionAnalyzer(nn.Module):
    """
    Full Ballet Motion Analyzer.
    
    Architecture:
        Input (B, T, V, C)
            ↓
        CTR-GCN Backbone → (B, embed_dim)
            ↓
        Analysis Heads:
            - Quality Score
            - Joint Deviations
            - Pose Classification
    
    Args:
        num_joints: Number of skeleton joints (default: 25)
        in_channels: Input channels (default: 3 for xyz)
        num_poses: Number of pose classes (default: 20)
        pretrained_path: Path to pretrained CTR-GCN weights
    """
    
    def __init__(
        self,
        num_joints: int = 25,
        in_channels: int = 3,
        num_poses: int = 20,
        pretrained_path: Optional[str] = None
    ):
        super().__init__()
        
        self.num_joints = num_joints
        
        # CTR-GCN backbone (using official parameter names)
        self.backbone = CTRGCN(
            num_class=60,  # Original NTU classes (not used)
            num_point=num_joints,  # 25 joints
            num_person=1,  # Single person (our data format)
            in_channels=in_channels
        )
        
        # Load pretrained backbone if provided
        if pretrained_path is not None:
            self._load_pretrained(pretrained_path)
        
        # Get embedding dimension from backbone
        backbone_dim = self.backbone.embed_dim  # 256
        
        # Transformer encoder for temporal modeling
        from .transformer import MotionTransformerEncoder
        self.use_transformer = True
        self.transformer = MotionTransformerEncoder(
            d_model=backbone_dim,
            nhead=8,
            num_layers=4,
            dim_feedforward=512,
            dropout=0.1
        )
        
        # Final embedding dimension
        self.embed_dim = backbone_dim
        
        # Analysis heads
        self.quality_head = QualityHead(self.embed_dim, num_scores=3)
        self.deviation_head = DeviationHead(self.embed_dim, num_joints)
        self.pose_head = PoseHead(self.embed_dim, num_poses)
    
    def _load_pretrained(self, weights_path: str):
        """Load pretrained backbone weights with shape adaptation."""
        print(f"Loading weights from: {weights_path}")
        
        checkpoint = torch.load(weights_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
        
        print(f"Checkpoint has {len(state_dict)} keys")
        
        # Get current model state
        model_state = self.backbone.state_dict()
        print(f"Model has {len(model_state)} keys")
        
        # Build compatible weights
        compatible_dict = {}
        adapted_count = 0
        skipped_count = 0
        
        for key, value in state_dict.items():
            # Skip classifier
            if key.startswith('fc.'):
                continue
            
            # Check if key exists in model
            if key not in model_state:
                skipped_count += 1
                continue
            
            target = model_state[key]
            
            # Exact match - use directly
            if value.shape == target.shape:
                compatible_dict[key] = value
            
            # Handle data_bn mismatch (150 -> 75 for single person)
            elif 'data_bn' in key:
                if value.shape[0] == 150 and target.shape[0] == 75:
                    # Slice first half (first person)
                    compatible_dict[key] = value[:75].clone()
                    adapted_count += 1
                elif value.shape[0] == target.shape[0]:
                    compatible_dict[key] = value
                else:
                    print(f"  Cannot adapt {key}: {value.shape} -> {target.shape}")
                    skipped_count += 1
            else:
                print(f"  Shape mismatch {key}: {value.shape} -> {target.shape}")
                skipped_count += 1
        
        # Load weights
        result = self.backbone.load_state_dict(compatible_dict, strict=False)
        
        print(f"✓ Loaded {len(compatible_dict)} layers")
        print(f"✓ Adapted {adapted_count} data_bn layers (150->75)")
        if result.missing_keys:
            print(f"⚠ Missing {len(result.missing_keys)} keys (random init)")
        if skipped_count:
            print(f"⚠ Skipped {skipped_count} incompatible layers")
    
    def forward(
        self, 
        x: torch.Tensor,
        return_embedding: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input skeleton (B, T, V, C) where V=25 joints, C=3 coords
            return_embedding: If True, include embedding in output
            
        Returns:
            Dictionary with:
                - quality_scores: (B, 3) smoothness, balance, symmetry (0-1)
                - joint_deviations: (B, 25, 3) per-joint deviation vectors
                - pose_logits: (B, num_poses) pose classification logits
                - embedding: (B, embed_dim) if return_embedding=True
        """
        # Get backbone embedding (note: backbone already pools temporally)
        backbone_embed = self.backbone.get_embedding(x)  # (B, 256)
        
        # Apply transformer on the embedding
        # Since backbone pools, we expand and apply transformer
        if self.use_transformer:
            # Expand to sequence for transformer: (B, 1, D)
            temporal_features = backbone_embed.unsqueeze(1)
            # Apply transformer (will still work with length 1)
            temporal_features = self.transformer(temporal_features)  # (B, 1, D)
            embedding = temporal_features.squeeze(1)  # (B, D)
        else:
            embedding = backbone_embed
        
        # Apply analysis heads
        outputs = {
            'quality_scores': self.quality_head(embedding),
            'joint_deviations': self.deviation_head(embedding),
            'pose_logits': self.pose_head(embedding),
        }
        
        if return_embedding:
            outputs['embedding'] = embedding
        
        return outputs
    
    def freeze_backbone(self):
        """Freeze backbone for initial fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen")
    
    def unfreeze_backbone(self):
        """Unfreeze backbone for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone unfrozen")
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get embedding from backbone."""
        return self.backbone.get_embedding(x)


def create_ballet_analyzer(
    pretrained_path: Optional[str] = None,
    num_poses: int = 20
) -> BalletMotionAnalyzer:
    """
    Factory function to create BalletMotionAnalyzer.
    
    Args:
        pretrained_path: Path to pretrained CTR-GCN weights
        num_poses: Number of pose classes
        
    Returns:
        BalletMotionAnalyzer model
    """
    return BalletMotionAnalyzer(
        num_joints=25,
        in_channels=3,
        num_poses=num_poses,
        pretrained_path=pretrained_path
    )
