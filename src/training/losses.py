"""
Loss Functions for Ballet Training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BalletLoss(nn.Module):
    """
    Combined loss for ballet motion analysis.
    
    Includes:
    - Quality MSE loss
    - Deviation MSE loss
    - Pose classification loss
    """
    
    def __init__(
        self,
        quality_weight: float = 1.0,
        deviation_weight: float = 1.0,
        pose_weight: float = 1.0
    ):
        super().__init__()
        self.quality_weight = quality_weight
        self.deviation_weight = deviation_weight
        self.pose_weight = pose_weight
        
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()
    
    def forward(
        self,
        outputs: dict,
        targets: dict
    ) -> dict:
        """
        Compute losses.
        
        Args:
            outputs: Model outputs dict
            targets: Target dict with 'quality', 'deviation', 'pose'
            
        Returns:
            Dict with individual losses and total
        """
        losses = {}
        total = 0.0
        
        if 'quality' in targets and targets['quality'] is not None:
            quality_loss = self.mse(outputs['quality_scores'], targets['quality'])
            losses['quality'] = quality_loss
            total += self.quality_weight * quality_loss
        
        if 'deviation' in targets and targets['deviation'] is not None:
            deviation_loss = self.mse(outputs['joint_deviations'], targets['deviation'])
            losses['deviation'] = deviation_loss
            total += self.deviation_weight * deviation_loss
        
        if 'pose' in targets and targets['pose'] is not None:
            pose_loss = self.ce(outputs['pose_logits'], targets['pose'])
            losses['pose'] = pose_loss
            total += self.pose_weight * pose_loss
        
        losses['total'] = total
        return losses


class DistillationLoss(nn.Module):
    """
    Knowledge distillation loss.
    
    Combines:
    - Embedding similarity (cosine)
    - Task loss (optional)
    """
    
    def __init__(
        self,
        alpha: float = 0.7,
        temperature: float = 1.0
    ):
        super().__init__()
        self.alpha = alpha  # Weight for distillation vs task loss
        self.temperature = temperature
    
    def forward(
        self,
        student_embedding: torch.Tensor,
        teacher_embedding: torch.Tensor,
        task_loss: torch.Tensor = None
    ) -> dict:
        """
        Compute distillation loss.
        
        Args:
            student_embedding: (B, D) student embeddings
            teacher_embedding: (B, D) teacher embeddings
            task_loss: Optional task-specific loss
            
        Returns:
            Dict with losses
        """
        # Cosine similarity loss
        student_norm = F.normalize(student_embedding, dim=-1)
        teacher_norm = F.normalize(teacher_embedding, dim=-1)
        
        cosine_sim = (student_norm * teacher_norm).sum(dim=-1)
        distill_loss = 1.0 - cosine_sim.mean()
        
        losses = {'distill': distill_loss}
        
        if task_loss is not None:
            total = self.alpha * distill_loss + (1 - self.alpha) * task_loss
            losses['task'] = task_loss
            losses['total'] = total
        else:
            losses['total'] = distill_loss
        
        return losses


class MaskedJointLoss(nn.Module):
    """
    Loss for masked joint prediction (self-supervised).
    """
    
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss(reduction='none')
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute masked reconstruction loss.
        
        Args:
            predictions: (B, J, 3) predicted joint positions
            targets: (B, J, 3) target joint positions
            mask: (B, J) binary mask (1 = masked, 0 = visible)
            
        Returns:
            Scalar loss
        """
        # Expand mask: (B, J) -> (B, J, 3)
        mask = mask.unsqueeze(-1).expand_as(targets)
        
        # MSE only on masked joints
        error = self.mse(predictions, targets)
        masked_error = error * mask
        
        # Average over masked joints only
        loss = masked_error.sum() / (mask.sum() + 1e-8)
        
        return loss
