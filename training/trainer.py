"""
Distillation Trainer
Handles the training loop for multi-teacher knowledge distillation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda import amp
import time
import os
import logging
from tqdm import tqdm

from models.student.efficientnet_v2 import StudentModel
from models.ensemble import TeacherEnsemble
from losses.distillation_loss import CombinedDistillationLoss
from losses.feature_alignment import DualTeacherFeatureAlignment
from losses.attention_loss import MultiScaleAttentionLoss
from .validator import ModelValidator
from utils.logging import TensorBoardLogger
from utils.metrics import AverageMeter
from utils.checkpoint import CheckpointManager


class DistillationTrainer:
    """
    Trainer for multi-teacher knowledge distillation.
    """
    
    def __init__(self, config, device='cuda'):
        self.config = config
        self.device = device
        self.logger = logging.getLogger('multi_teacher_distillation')
        
        # Initialize models
        self.logger.info("Initializing models...")
        self.student = StudentModel(
            num_classes=config['dataset']['num_classes'],
            pretrained=config['student']['pretrained']
        ).to(device)
        
        self.teacher_ensemble = TeacherEnsemble(
            num_classes=config['dataset']['num_classes'],
            device=device,
            config=config['teachers']
        ).to(device)
        
        # Initialize losses
        self.logger.info("Initializing loss functions...")
        self.criterion = CombinedDistillationLoss(
            temperature=config['distillation']['temperature'],
            alpha=config['distillation']['loss_weights']['soft_logit'],
            beta=config['distillation']['loss_weights']['hard_label']
        ).to(device)
        
        self.feature_loss = DualTeacherFeatureAlignment(
            loss_type=config['distillation']['feature_alignment']['loss_type'],
            normalize=config['distillation']['feature_alignment']['normalize']
        ).to(device)
        
        self.attention_loss = MultiScaleAttentionLoss(
            spatial_weight=config['distillation']['attention_distillation']['spatial_weight']
        ).to(device)
        
        # Optimizer and Scheduler
        self.optimizer = optim.AdamW(
            self.student.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['epochs'],
            eta_min=config['training']['scheduler']['min_lr']
        )
        
        # Training tools
        self.use_amp = config['training']['use_amp']
        # Use torch.amp.GradScaler instead of torch.cuda.amp.GradScaler if available, else fallback
        if self.use_amp:
            try:
                self.scaler = torch.amp.GradScaler('cuda')
            except:
                self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None
            
        self.validator = ModelValidator(self.student, device)
        self.tb_logger = TensorBoardLogger(config['logging']['log_dir'])
        self.checkpoint_manager = CheckpointManager(config['checkpoint']['save_dir'])
        
        # Feature layers configuration
        self.student_feature_layers = config['student']['feature_layers']
        
        # Weights
        self.loss_weights = config['distillation']['loss_weights']
        
    def train(self, train_loader, val_loader):
        """
        Main training loop.
        """
        epochs = self.config['training']['epochs']
        early_stopping = self.config['training']['early_stopping']
        best_acc = 0.0
        patience_counter = 0
        
        self.logger.info("Starting training...")
        self.logger.info(f"Epochs: {epochs}")
        self.logger.info(f"Learning Rate: {self.config['training']['learning_rate']}")
        self.logger.info(f"Mixed Precision: {self.use_amp}")
        self.logger.info(f"Early Stopping: {early_stopping['enabled']}")
        
        for epoch in range(1, epochs + 1):
            # Train epoch
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validation
            val_metrics = self.validator.validate(val_loader)
            val_acc = val_metrics['accuracy']
            
            # Update scheduler
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Logging
            self.logger.info(
                f"Epoch {epoch} [train] - loss: {train_metrics['loss']:.4f}, "
                f"accuracy: {train_metrics['accuracy']:.4f}, "
                f"top5_accuracy: {train_metrics['top5_accuracy']:.4f}"
            )
            self.logger.info(
                f"Epoch {epoch} [val] - loss: {val_metrics['loss']:.4f}, "
                f"accuracy: {val_metrics['accuracy']:.4f}, "
                f"top5_accuracy: {val_metrics['top5_accuracy']:.4f}"
            )
            self.logger.info(f"Learning Rate: {current_lr:.6f}")
            
            # TensorBoard logging
            self.tb_logger.log_metrics({
                'train/loss': train_metrics['loss'],
                'train/accuracy': train_metrics['accuracy'],
                'train/top5_accuracy': train_metrics['top5_accuracy'],
                'val/loss': val_metrics['loss'],
                'val/accuracy': val_metrics['accuracy'],
                'val/top5_accuracy': val_metrics['top5_accuracy'],
                'learning_rate': current_lr
            }, step=epoch)
            
            # Checkpointing
            is_best = val_acc > best_acc
            if is_best:
                best_acc = val_acc
                patience_counter = 0
                self.logger.info(f"Best validation accuracy: {best_acc:.2f}%")
            else:
                patience_counter += 1
            
            # Save checkpoint
            if epoch % self.config['checkpoint']['save_interval'] == 0 or is_best:
                checkpoint_state = {
                    'epoch': epoch,
                    'model_state_dict': self.student.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_metrics': val_metrics,
                    'config': self.config
                }
                
                self.checkpoint_manager.save_checkpoint(
                    checkpoint_state,
                    epoch,
                    is_best=is_best
                )
            
            # Early stopping
            if early_stopping['enabled'] and patience_counter >= early_stopping['patience']:
                self.logger.info(f"Early stopping triggered after {epoch} epochs")
                break
                
        self.logger.info("Training completed!")
        self.logger.info(f"Best validation accuracy: {best_acc:.2f}%")
        self.tb_logger.close()
        
    def train_epoch(self, dataloader, epoch):
        """
        Train for one epoch.
        """
        self.student.train()
        losses = AverageMeter()
        acc1 = AverageMeter()
        acc5 = AverageMeter()
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{self.config['training']['epochs']}")
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Normalize images if they aren't already (double check for safety)
            if images.max() > 1.0:
                images = images / 255.0
            
            batch_size = images.size(0)
            
            # Forward pass with mixed precision
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                # Student forward
                student_outputs = self.student(images)
                student_logits = student_outputs
                student_features = self.student.get_features(images)
                
                # Teacher forward (no grad)
                with torch.no_grad():
                    teacher_outputs = self.teacher_ensemble(images)
                
                # 1. Classification & Logit Loss
                ensemble_logits = teacher_outputs['ensemble_logits']
                cls_loss = self.criterion(student_logits, labels, ensemble_logits)
                
                # 2. Feature Alignment Loss
                # Extract features corresponding to config layers
                # EfficientNet has features like 'blocks.2', 'blocks.4', 'blocks.6'
                # We need to map them to layers expected by alignment loss
                
                # Student features are already in correct dictionary format from StudentModel
                # Keys: layer_0, layer_1, layer_2
                s_feats = student_features
                
                # Teacher features
                c_feats = teacher_outputs.get('convnext_features')
                swin_feats = teacher_outputs.get('swin_features')
                
                # Standardize keys to layer_0, layer_1, layer_2 for semantic alignment by sort order
                def standardize_keys(feat_dict):
                    if not feat_dict: return None
                    new_dict = {}
                    keys = sorted(feat_dict.keys())
                    for i, k in enumerate(keys):
                        # Map to layer_0, layer_1, layer_2 regardless of original name
                        new_dict[f"layer_{i}"] = feat_dict[k]
                    return new_dict
                
                # Re-map teacher features to ensure alignment with student keys
                c_feats = standardize_keys(c_feats)
                swin_feats = standardize_keys(swin_feats)
                
                # Compute feature alignment loss
                align_loss, _, _ = self.feature_loss(
                    s_feats,
                    c_feats,
                    swin_feats
                )
                
                # 3. Attention Loss (Spatial from YOLO)
                spatial_loss = torch.tensor(0.0, device=self.device)
                spatial_attention = teacher_outputs.get('spatial_attention')
                
                if spatial_attention is not None:
                    # Pass the full feature dictionary to MultiScaleAttentionLoss
                    # It will iterate through all scales and compute loss
                    spatial_loss = self.attention_loss(student_features, spatial_attention)
                
                # Total Loss
                loss = (
                    cls_loss +
                    self.loss_weights['feature_alignment'] * align_loss +
                    self.loss_weights['attention'] * spatial_loss
                )
            
            # Backward pass
            self.optimizer.zero_grad()
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
            
            # Metrics
            acc1_val, acc5_val = self.compute_accuracy(student_logits, labels, topk=(1, 5))
            losses.update(loss.item(), batch_size)
            acc1.update(acc1_val.item(), batch_size)
            acc5.update(acc5_val.item(), batch_size)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{losses.avg:.4f}",
                'acc': f"{acc1.avg:.2f}%"
            })
            
        return {
            'loss': losses.avg,
            'accuracy': acc1.avg,
            'top5_accuracy': acc5.avg
        }
        
    def compute_accuracy(self, output, target, topk=(1,)):
        """Computes the accuracy over the k top predictions"""
        with torch.no_grad():
            maxk = max(topk)
            batch_size = target.size(0)
    
            _, pred = output.topk(maxk, 1, True, True)
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))
    
            res = []
            for k in topk:
                correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
                res.append(correct_k.mul_(100.0 / batch_size))
            return res
