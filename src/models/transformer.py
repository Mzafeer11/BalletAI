"""
Transformer modules for temporal modeling.
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequences."""
    
    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) input sequence
        Returns:
            (B, T, D) with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MotionTransformerEncoder(nn.Module):
    """
    Transformer encoder for temporal motion modeling.
    
    Processes skeleton sequences to capture temporal dependencies
    beyond what the CTR-GCN TCN layers capture.
    """
    
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Layer normalization
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) input sequence
        Returns:
            (B, T, D) encoded sequence
        """
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = self.norm(x)
        return x


class SpatialTemporalTransformer(nn.Module):
    """
    Full spatial-temporal transformer for skeleton sequences.
    
    1. Projects joint features to embedding space
    2. Applies transformer encoder
    3. Pools to sequence embedding
    """
    
    def __init__(
        self,
        num_joints: int = 25,
        in_channels: int = 3,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Project joint features: (B, T, J, C) -> (B, T, D)
        self.joint_proj = nn.Sequential(
            nn.Linear(num_joints * in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU()
        )
        
        # Transformer encoder
        self.transformer = MotionTransformerEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout
        )
        
        self.d_model = d_model
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, J, C) skeleton sequence
        Returns:
            (B, D) sequence embedding
        """
        B, T, J, C = x.shape
        
        # Flatten joint features: (B, T, J*C)
        x = x.view(B, T, J * C)
        
        # Project to embedding space
        x = self.joint_proj(x)  # (B, T, D)
        
        # Apply transformer
        x = self.transformer(x)  # (B, T, D)
        
        # Global average pooling over time
        x = x.mean(dim=1)  # (B, D)
        
        return x
