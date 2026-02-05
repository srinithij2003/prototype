"""
Multi-Layer Feature Alignment Loss
Aligns student features with teacher features across multiple layers.
Handles dimension mismatches with adaptive projection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveProjection(nn.Module):
    """
    Adaptive projection layer to match channel dimensions.
    Creates or retrieves projection on-the-fly based on input/output dims.
    """
    
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleDict()
    
    def get_projection(self, in_channels, out_channels, device):
        """Get or create projection layer"""
        key = f"{in_channels}_{out_channels}"
        
        if key not in self.projections:
            # Create 1x1 convolution for channel projection
            proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            proj = proj.to(device)
            self.projections[key] = proj
        
        return self.projections[key]
    
    def forward(self, x, target_channels):
        """Project x to target_channels"""
        if x.shape[1] == target_channels:
            return x
        
        proj = self.get_projection(x.shape[1], target_channels, x.device)
        return proj(x)


class FeatureAlignmentLoss(nn.Module):
    """
    Feature alignment loss for knowledge distillation.
    Aligns student features with teacher features using MSE or cosine similarity.
    Automatically handles channel dimension mismatches.
    """
    
    def __init__(self, loss_type='mse', normalize=True):
        """
        Args:
            loss_type: Type of loss ('mse', 'cosine', 'l1')
            normalize: Whether to normalize features before computing loss
        """
        super().__init__()
        self.loss_type = loss_type
        self.normalize = normalize
        self.projector = AdaptiveProjection()
    
    def normalize_features(self, features):
        """
        Normalize features across the channel dimension.
        
        Args:
            features: Feature tensor [B, C, H, W]
            
        Returns:
            Normalized features
        """
        B, C, H, W = features.shape
        features = features.view(B, C, -1)
        features = F.normalize(features, p=2, dim=1)
        features = features.view(B, C, H, W)
        return features
    
    def compute_mse_loss(self, student_features, teacher_features):
        """Compute MSE loss between student and teacher features"""
        return F.mse_loss(student_features, teacher_features)
    
    def compute_cosine_loss(self, student_features, teacher_features):
        """Compute cosine similarity loss"""
        # Flatten to [B, C, HW] then compute similarity
        B = student_features.shape[0]
        
        student_flat = student_features.view(B, -1)  # [B, C*H*W]
        teacher_flat = teacher_features.view(B, -1)  # [B, C*H*W]
        
        # Compute cosine similarity
        cos_sim = F.cosine_similarity(student_flat, teacher_flat, dim=1)  # [B]
        
        # Convert to loss (1 - similarity)
        loss = 1 - cos_sim.mean()
        return loss
    
    def compute_l1_loss(self, student_features, teacher_features):
        """Compute L1 loss between student and teacher features"""
        return F.l1_loss(student_features, teacher_features)
    
    def forward(self, student_features, teacher_features):
        """
        Compute feature alignment loss.
        
        Args:
            student_features: Student feature maps [B, C_s, H_s, W_s]
            teacher_features: Teacher feature maps [B, C_t, H_t, W_t]
            
        Returns:
            Feature alignment loss (scalar)
        """
        # Resize student features spatially to match teacher if needed
        if student_features.shape[-2:] != teacher_features.shape[-2:]:
            student_features = F.interpolate(
                student_features,
                size=teacher_features.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        
        # Project student channels to match teacher if needed
        if student_features.shape[1] != teacher_features.shape[1]:
            student_features = self.projector(
                student_features, 
                teacher_features.shape[1]
            )
        
        # Normalize features if required
        if self.normalize:
            student_features = self.normalize_features(student_features)
            teacher_features = self.normalize_features(teacher_features)
        
        # Compute loss based on type
        if self.loss_type == 'mse':
            loss = self.compute_mse_loss(student_features, teacher_features)
        elif self.loss_type == 'cosine':
            loss = self.compute_cosine_loss(student_features, teacher_features)
        elif self.loss_type == 'l1':
            loss = self.compute_l1_loss(student_features, teacher_features)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        return loss


class MultiLayerFeatureAlignmentLoss(nn.Module):
    """
    Multi-layer feature alignment across early, middle, and deep representations.
    """
    
    def __init__(self, loss_type='mse', normalize=True, layer_weights=None):
        """
        Args:
            loss_type: Type of loss ('mse', 'cosine', 'l1')
            normalize: Whether to normalize features
            layer_weights: Optional weights for different layers [early, middle, deep]
        """
        super().__init__()
        self.feature_loss = FeatureAlignmentLoss(loss_type, normalize)
        self.layer_weights = layer_weights or [1.0, 1.0, 1.0]
    
    def forward(self, student_features_dict, teacher_features_dict):
        """
        Compute feature alignment loss across multiple layers.
        
        Args:
            student_features_dict: Dict of student features {layer_name: features}
            teacher_features_dict: Dict of teacher features {layer_name: features}
            
        Returns:
            Total feature alignment loss
        """
        total_loss = 0.0
        num_layers = 0
        
        # Handle None inputs
        if student_features_dict is None or teacher_features_dict is None:
            return torch.tensor(0.0)
        
        # Get feature lists
        student_feats = []
        teacher_feats = []
        
        for key in sorted(student_features_dict.keys()):
            feat = student_features_dict[key]
            if feat is not None:
                student_feats.append(feat)
        
        for key in sorted(teacher_features_dict.keys()):
            feat = teacher_features_dict[key]
            if feat is not None:
                teacher_feats.append(feat)
        
        # Align features from corresponding layers
        for idx, (student_feat, teacher_feat) in enumerate(zip(student_feats, teacher_feats)):
            if student_feat is not None and teacher_feat is not None:
                # Get layer weight
                weight = self.layer_weights[idx] if idx < len(self.layer_weights) else 1.0
                
                # Compute alignment loss
                loss = self.feature_loss(student_feat, teacher_feat)
                total_loss += weight * loss
                num_layers += 1
        
        if num_layers > 0:
            total_loss = total_loss / num_layers
        
        return total_loss


class DualTeacherFeatureAlignment(nn.Module):
    """
    Feature alignment with both ConvNeXt (local) and Swin (global) teachers.
    """
    
    def __init__(self, loss_type='mse', normalize=True):
        super().__init__()
        self.convnext_alignment = MultiLayerFeatureAlignmentLoss(loss_type, normalize)
        self.swin_alignment = MultiLayerFeatureAlignmentLoss(loss_type, normalize)
    
    def forward(self, student_features, convnext_features, swin_features):
        """
        Compute feature alignment with both teachers.
        
        Args:
            student_features: Dict of student features
            convnext_features: Dict of ConvNeXt features
            swin_features: Dict of Swin features
            
        Returns:
            Combined feature alignment loss
        """
        convnext_loss = torch.tensor(0.0)
        swin_loss = torch.tensor(0.0)
        
        device = None
        if student_features:
            for v in student_features.values():
                if v is not None:
                    device = v.device
                    break
        
        if convnext_features is not None and student_features is not None:
            loss = self.convnext_alignment(student_features, convnext_features)
            if isinstance(loss, torch.Tensor):
                convnext_loss = loss
            else:
                convnext_loss = torch.tensor(loss, device=device)
        
        if swin_features is not None and student_features is not None:
            loss = self.swin_alignment(student_features, swin_features)
            if isinstance(loss, torch.Tensor):
                swin_loss = loss
            else:
                swin_loss = torch.tensor(loss, device=device)
        
        # Average losses from both teachers
        num_teachers = 0
        if convnext_features is not None:
            num_teachers += 1
        if swin_features is not None:
            num_teachers += 1
        
        if num_teachers > 0:
            total_loss = (convnext_loss + swin_loss) / num_teachers
        else:
            total_loss = torch.tensor(0.0, device=device)
        
        return total_loss, convnext_loss, swin_loss
