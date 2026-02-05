"""
Teacher Ensemble
Coordinates all teacher models and aggregates their predictions.
"""

import torch
import torch.nn as nn
from .teachers import YOLOv9SegTeacher, ConvNeXtTeacher, SwinTransformerTeacher


class TeacherEnsemble(nn.Module):
    """
    Ensemble of teacher models for multi-teacher knowledge distillation.
    Coordinates YOLOv9-Seg, ConvNeXt, and Swin Transformer teachers.
    
    NOTE: YOLOv9-Seg is handled specially since it's not a standard nn.Module.
    """
    
    def __init__(self, num_classes=17, device='cuda', config=None):
        super().__init__()
        
        self.device = device
        self.num_classes = num_classes
        self.config = config or {}
        
        # Initialize standard nn.Module teachers
        self.teachers = nn.ModuleDict()
        
        # YOLOv9-Seg is stored separately (not an nn.Module)
        self.yolo_teacher = None
        
        # YOLOv9-Seg for spatial supervision (special handling)
        if self.config.get('yolov9_seg', {}).get('enabled', True):
            print("Loading YOLOv9-Seg teacher...")
            self.yolo_teacher = YOLOv9SegTeacher(device=device)
            print("✓ Loaded YOLOv9-Seg teacher")
        
        # ConvNeXt for local feature learning
        if self.config.get('convnext', {}).get('enabled', True):
            print("Loading ConvNeXt-Small teacher...")
            self.teachers['convnext'] = ConvNeXtTeacher(
                model_name=self.config.get('convnext', {}).get('model_name', 'convnext_small'),
                pretrained=True,
                num_classes=num_classes
            )
            print("✓ Loaded ConvNeXt-Small teacher")
        
        # Swin Transformer for global context
        if self.config.get('swin_transformer', {}).get('enabled', True):
            print("Loading Swin-Transformer-Tiny teacher...")
            self.teachers['swin_transformer'] = SwinTransformerTeacher(
                model_name=self.config.get('swin_transformer', {}).get('model_name', 'swin_tiny_patch4_window7_224'),
                pretrained=True,
                num_classes=num_classes
            )
            print("✓ Loaded Swin-Transformer-Tiny teacher")
        
        # Freeze all nn.Module teacher parameters
        for teacher in self.teachers.values():
            teacher.eval()
            for param in teacher.parameters():
                param.requires_grad = False
    
    def train(self, mode=True):
        """Override train to prevent YOLO from starting training"""
        # Only set mode for standard nn.Module teachers
        for teacher in self.teachers.values():
            teacher.train(False)  # Always keep in eval mode
        return self
    
    def eval(self):
        """Override eval to prevent YOLO from being affected"""
        return self.train(False)
    
    @torch.no_grad()
    def forward(self, x):
        """
        Forward pass through all teachers.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            dict containing:
                - ensemble_logits: Averaged logits from classifier teachers
                - spatial_attention: Attention maps from YOLOv9-Seg
                - convnext_features: Features from ConvNeXt
                - swin_features: Features from Swin Transformer
                - individual_logits: Dict of logits from each teacher
        """
        outputs = {}
        
        # Get spatial attention from YOLOv9-Seg (special handling)
        if self.yolo_teacher is not None:
            yolo_outputs = self.yolo_teacher(x)
            outputs['spatial_attention'] = yolo_outputs['attention_maps']
        
        # Get features and logits from ConvNeXt
        if 'convnext' in self.teachers:
            convnext_outputs = self.teachers['convnext'](x)
            outputs['convnext_features'] = convnext_outputs['features']
            outputs['convnext_logits'] = convnext_outputs['logits']
        
        # Get features and logits from Swin Transformer
        if 'swin_transformer' in self.teachers:
            swin_outputs = self.teachers['swin_transformer'](x)
            outputs['swin_features'] = swin_outputs['features']
            outputs['swin_logits'] = swin_outputs['logits']
        
        # Ensemble logits from classifier teachers
        logits_list = []
        if 'convnext_logits' in outputs:
            logits_list.append(outputs['convnext_logits'])
        if 'swin_logits' in outputs:
            logits_list.append(outputs['swin_logits'])
        
        if logits_list:
            outputs['ensemble_logits'] = torch.stack(logits_list, dim=0).mean(dim=0)
        
        return outputs
    
    def get_ensemble_logits(self, x):
        """
        Get averaged logits from all classifier teachers.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            Ensemble logits [B, num_classes]
        """
        outputs = self.forward(x)
        return outputs.get('ensemble_logits', None)
    
    def get_spatial_attention(self, x):
        """
        Get spatial attention maps from YOLOv9-Seg.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            Spatial attention maps [B, H, W]
        """
        if self.yolo_teacher is not None:
            return self.yolo_teacher.get_spatial_attention(x)
        return None
    
    def get_teacher_features(self, x):
        """
        Get features from all teachers.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            Dict of features from each teacher
        """
        outputs = self.forward(x)
        return {
            'convnext': outputs.get('convnext_features', None),
            'swin': outputs.get('swin_features', None)
        }
