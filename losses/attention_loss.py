"""
Mask-Guided Attention Distillation Loss
Uses segmentation masks from YOLOv9-Seg to guide attention learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionDistillationLoss(nn.Module):
    """
    Mask-guided attention distillation loss.
    Uses segmentation masks to weight spatial attention learning.
    """
    
    def __init__(self, mask_threshold=0.5, spatial_weight=2.0):
        """
        Args:
            mask_threshold: Threshold for binarizing segmentation masks
            spatial_weight: Weight multiplier for object regions
        """
        super().__init__()
        self.mask_threshold = mask_threshold
        self.spatial_weight = spatial_weight
    
    def compute_spatial_attention(self, features):
        """
        Compute spatial attention maps from features.
        
        Args:
            features: Feature tensor [B, C, H, W]
            
        Returns:
            Attention maps [B, H, W]
        """
        # Compute channel-wise mean to get spatial attention
        attention = features.mean(dim=1)  # [B, H, W]
        
        # Normalize to [0, 1]
        B, H, W = attention.shape
        attention = attention.view(B, -1)
        attention = (attention - attention.min(dim=1, keepdim=True)[0]) / \
                   (attention.max(dim=1, keepdim=True)[0] - attention.min(dim=1, keepdim=True)[0] + 1e-8)
        attention = attention.view(B, H, W)
        
        return attention
    
    def forward(self, student_features, teacher_attention_maps):
        """
        Compute mask-guided attention distillation loss.
        
        Args:
            student_features: Student feature maps [B, C, H, W]
            teacher_attention_maps: Teacher attention maps from YOLOv9-Seg [B, H, W]
            
        Returns:
            Attention distillation loss (scalar)
        """
        # Compute student attention maps
        student_attention = self.compute_spatial_attention(student_features)
        
        # Resize student attention to match teacher attention if needed
        if student_attention.shape[-2:] != teacher_attention_maps.shape[-2:]:
            student_attention = F.interpolate(
                student_attention.unsqueeze(1),
                size=teacher_attention_maps.shape[-2:],
                mode='bilinear',
                align_corners=False
            ).squeeze(1)
        
        # Resize teacher attention to match student if needed
        if teacher_attention_maps.shape[-2:] != student_features.shape[-2:]:
            teacher_attention_maps = F.interpolate(
                teacher_attention_maps.unsqueeze(1),
                size=student_features.shape[-2:],
                mode='bilinear',
                align_corners=False
            ).squeeze(1)
            student_attention = self.compute_spatial_attention(student_features)
        
        # Create binary mask for object regions
        object_mask = (teacher_attention_maps > self.mask_threshold).float()
        
        # Compute weighted MSE loss
        # Higher weight for object regions, lower for background
        weights = object_mask * self.spatial_weight + (1 - object_mask)
        
        # MSE loss between student and teacher attention
        mse_loss = (student_attention - teacher_attention_maps) ** 2
        weighted_loss = (mse_loss * weights).mean()
        
        return weighted_loss


class MultiScaleAttentionLoss(nn.Module):
    """
    Multi-scale attention distillation across multiple feature levels.
    """
    
    def __init__(self, mask_threshold=0.5, spatial_weight=2.0):
        super().__init__()
        self.attention_loss = AttentionDistillationLoss(mask_threshold, spatial_weight)
    
    def forward(self, student_features_dict, teacher_attention_maps):
        """
        Compute attention loss across multiple scales.
        
        Args:
            student_features_dict: Dict of student features at different scales
            teacher_attention_maps: Teacher attention maps [B, H, W]
            
        Returns:
            Total attention distillation loss
        """
        total_loss = 0.0
        num_scales = 0
        
        for key, student_features in student_features_dict.items():
            if student_features is not None:
                loss = self.attention_loss(student_features, teacher_attention_maps)
                total_loss += loss
                num_scales += 1
        
        if num_scales > 0:
            total_loss = total_loss / num_scales
        
        return total_loss
