"""
Soft-Logit Distillation Loss
Temperature-scaled KL divergence for knowledge transfer from teacher ensemble.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitDistillationLoss(nn.Module):
    """
    Soft-logit distillation with temperature-scaled KL divergence.
    Transfers knowledge from teacher ensemble predictions to student.
    """
    
    def __init__(self, temperature=4.0):
        """
        Args:
            temperature: Temperature for softening probability distributions
        """
        super().__init__()
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits, teacher_logits):
        """
        Compute temperature-scaled KL divergence loss.
        
        Args:
            student_logits: Student model logits [B, num_classes]
            teacher_logits: Teacher ensemble logits [B, num_classes]
            
        Returns:
            KL divergence loss (scalar)
        """
        # Apply temperature scaling
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        
        # Compute KL divergence
        kl_loss = self.kl_div(student_soft, teacher_soft)
        
        # Scale loss by temperature squared (as per Hinton et al.)
        kl_loss = kl_loss * (self.temperature ** 2)
        
        return kl_loss


class CombinedDistillationLoss(nn.Module):
    """
    Combined distillation loss with hard labels and soft teacher predictions.
    """
    
    def __init__(self, temperature=4.0, alpha=0.5):
        """
        Args:
            temperature: Temperature for soft-logit distillation
            alpha: Weight for soft distillation (1-alpha for hard labels)
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.soft_loss = LogitDistillationLoss(temperature)
        self.hard_loss = nn.CrossEntropyLoss()
    
    def forward(self, student_logits, teacher_logits, labels):
        """
        Compute combined hard and soft distillation loss.
        
        Args:
            student_logits: Student model logits [B, num_classes]
            teacher_logits: Teacher ensemble logits [B, num_classes]
            labels: Ground truth labels [B]
            
        Returns:
            Combined loss (scalar)
        """
        # Soft distillation loss
        soft_loss = self.soft_loss(student_logits, teacher_logits)
        
        # Hard label loss
        hard_loss = self.hard_loss(student_logits, labels)
        
        # Combine losses
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        return total_loss, soft_loss, hard_loss
