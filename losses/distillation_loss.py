"""
Combined Distillation Loss
Combines hard label loss (CrossEntropy) and soft logit distillation (KL Divergence).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitDistillationLoss(nn.Module):
    """
    Logit-based knowledge distillation loss (KD).
    Computes KL divergence between student and teacher logits.
    """
    
    def __init__(self, temperature=4.0):
        super().__init__()
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits, teacher_logits):
        """
        Compute KD loss.
        
        Args:
            student_logits: Student model logits [B, C]
            teacher_logits: Teacher model logits [B, C]
            
        Returns:
            KL divergence loss
        """
        # Softmax with temperature
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        
        # Compute KL divergence
        # Multiply by T^2 to scale gradients properly
        loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)
        
        return loss


class CombinedDistillationLoss(nn.Module):
    """
    Combined loss for knowledge distillation.
    Loss = alpha * Soft_Label_Loss + beta * Hard_Label_Loss
    """
    
    def __init__(self, temperature=4.0, alpha=0.5, beta=0.5):
        """
        Args:
            temperature: Softmax temperature
            alpha: Weight for soft distillation loss
            beta: Weight for hard label (cross-entropy) loss
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        
        self.soft_loss = LogitDistillationLoss(temperature)
        self.hard_loss = nn.CrossEntropyLoss()
    
    def forward(self, student_logits, labels, teacher_logits):
        """
        Compute combined distillation loss.
        
        Args:
            student_logits: Student predictions [B, C]
            labels: Ground truth labels [B]
            teacher_logits: Teacher predictions [B, C]
            
        Returns:
            Weighted combination of soft and hard losses
        """
        loss = 0.0
        
        # Hard label loss (standard cross-entropy)
        if self.beta > 0:
            hard_loss = self.hard_loss(student_logits, labels)
            loss += self.beta * hard_loss
        
        # Soft logit distillation
        if self.alpha > 0 and teacher_logits is not None:
            soft_loss = self.soft_loss(student_logits, teacher_logits)
            loss += self.alpha * soft_loss
            
        return loss
