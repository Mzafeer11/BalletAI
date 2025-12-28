"""
Trainer Classes for Ballet Motion Analysis.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, List
from pathlib import Path
from tqdm import tqdm
import numpy as np


class FineTuneTrainer:
    """
    Trainer for fine-tuning pretrained CTR-GCN on ballet data.
    
    Two-stage training:
    1. Freeze backbone, train heads only
    2. Unfreeze and train full model
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss': [], 'val_loss': []}
    
    def train_stage1(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 10,
        lr: float = 1e-3
    ):
        """
        Stage 1: Train heads with frozen backbone.
        """
        print("=" * 50)
        print("Stage 1: Training heads (backbone frozen)")
        print("=" * 50)
        
        self.model.freeze_backbone()
        
        # Only optimize head parameters
        head_params = [
            p for n, p in self.model.named_parameters() 
            if 'backbone' not in n and p.requires_grad
        ]
        optimizer = optim.Adam(head_params, lr=lr)
        
        self._train_loop(train_loader, val_loader, optimizer, epochs, "Stage1")
    
    def train_stage2(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 30,
        lr: float = 1e-4
    ):
        """
        Stage 2: Full model fine-tuning.
        """
        print("=" * 50)
        print("Stage 2: Full model training")
        print("=" * 50)
        
        self.model.unfreeze_backbone()
        
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        self._train_loop(train_loader, val_loader, optimizer, epochs, "Stage2", scheduler)
    
    def _train_loop(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        optimizer: optim.Optimizer,
        epochs: int,
        stage_name: str,
        scheduler = None
    ):
        """Training loop."""
        for epoch in range(epochs):
            # Train
            self.model.train()
            train_losses = []
            
            pbar = tqdm(train_loader, desc=f"{stage_name} E{epoch+1}")
            for batch in pbar:
                if isinstance(batch, dict):
                    motion = batch['motion'].to(self.device)
                else:
                    motion = batch.to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(motion, return_embedding=True)
                
                # Self-supervised loss: predict last frame
                target = motion[:, -1, :, :]  # (B, J, 3)
                loss = nn.functional.mse_loss(outputs['joint_deviations'], target)
                
                loss.backward()
                optimizer.step()
                
                train_losses.append(loss.item())
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            avg_train = np.mean(train_losses)
            self.history['train_loss'].append(avg_train)
            
            # Validation
            if val_loader is not None:
                val_loss = self._validate(val_loader)
                self.history['val_loss'].append(val_loss)
                print(f"Epoch {epoch+1}/{epochs} - train: {avg_train:.4f}, val: {val_loss:.4f}")
            else:
                print(f"Epoch {epoch+1}/{epochs} - train: {avg_train:.4f}")
            
            if scheduler:
                scheduler.step()
    
    def _validate(self, val_loader: DataLoader) -> float:
        """Validation loop."""
        self.model.eval()
        val_losses = []
        
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, dict):
                    motion = batch['motion'].to(self.device)
                else:
                    motion = batch.to(self.device)
                
                outputs = self.model(motion)
                target = motion[:, -1, :, :]
                loss = nn.functional.mse_loss(outputs['joint_deviations'], target)
                val_losses.append(loss.item())
        
        return np.mean(val_losses)
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'history': self.history
        }, path)
        print(f"Saved checkpoint: {path}")


class DistillationTrainer:
    """
    Trainer for knowledge distillation.
    
    Teacher: Pretrained CTR-GCN (frozen)
    Student: New CTR-GCN + ballet heads (trainable)
    """
    
    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        device: str = 'cuda',
        alpha: float = 0.7
    ):
        self.teacher = teacher.to(device)
        self.student = student.to(device)
        self.device = device
        self.alpha = alpha
        
        # Freeze teacher
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        self.history = {'distill_loss': [], 'val_loss': []}
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 50,
        lr: float = 1e-4
    ):
        """
        Train student with knowledge distillation.
        """
        print("=" * 50)
        print("Knowledge Distillation Training")
        print(f"Alpha (distill weight): {self.alpha}")
        print("=" * 50)
        
        optimizer = optim.Adam(self.student.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        for epoch in range(epochs):
            self.student.train()
            losses = []
            
            pbar = tqdm(train_loader, desc=f"Distill E{epoch+1}")
            for batch in pbar:
                if isinstance(batch, dict):
                    motion = batch['motion'].to(self.device)
                else:
                    motion = batch.to(self.device)
                
                optimizer.zero_grad()
                
                # Get teacher embedding
                with torch.no_grad():
                    teacher_embed = self.teacher.get_embedding(motion)
                
                # Get student output
                student_out = self.student(motion, return_embedding=True)
                student_embed = student_out['embedding']
                
                # Distillation loss (cosine similarity)
                teacher_norm = nn.functional.normalize(teacher_embed, dim=-1)
                student_norm = nn.functional.normalize(student_embed, dim=-1)
                cosine_sim = (teacher_norm * student_norm).sum(dim=-1)
                distill_loss = 1.0 - cosine_sim.mean()
                
                # Task loss (predict last frame)
                target = motion[:, -1, :, :]
                task_loss = nn.functional.mse_loss(
                    student_out['joint_deviations'], target
                )
                
                # Combined loss
                loss = self.alpha * distill_loss + (1 - self.alpha) * task_loss
                
                loss.backward()
                optimizer.step()
                
                losses.append(loss.item())
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'distill': f'{distill_loss.item():.4f}'
                })
            
            avg_loss = np.mean(losses)
            self.history['distill_loss'].append(avg_loss)
            
            if val_loader:
                val_loss = self._validate(val_loader)
                self.history['val_loss'].append(val_loss)
                print(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f}, val: {val_loss:.4f}")
            else:
                print(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f}")
            
            scheduler.step()
    
    def _validate(self, val_loader: DataLoader) -> float:
        """Validation loop."""
        self.student.eval()
        losses = []
        
        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, dict):
                    motion = batch['motion'].to(self.device)
                else:
                    motion = batch.to(self.device)
                
                outputs = self.student(motion)
                target = motion[:, -1, :, :]
                loss = nn.functional.mse_loss(outputs['joint_deviations'], target)
                losses.append(loss.item())
        
        return np.mean(losses)
    
    def save_checkpoint(self, path: str):
        """Save student checkpoint."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.student.state_dict(),
            'history': self.history
        }, path)
        print(f"Saved checkpoint: {path}")
