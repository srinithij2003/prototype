"""
YOLOv9-Seg Teacher Model
Provides spatial supervision through segmentation masks and ROI-based attention maps.

NOTE: This wrapper handles Ultralytics YOLO specially since it has non-standard
      .train() and .eval() methods that would start training.
"""

import torch
import torch.nn as nn
from ultralytics import YOLO
import numpy as np
from pathlib import Path


class YOLOv9SegTeacher:
    """
    YOLOv9-Seg teacher model for spatial knowledge distillation.
    Extracts segmentation masks and spatial attention maps.
    
    NOTE: This is NOT an nn.Module because Ultralytics YOLO has special
    .train() and .eval() methods that would trigger actual training.
    """
    
    def __init__(self, model_path=None, device='cuda'):
        self.device = device
        self._is_yolo_teacher = True  # Flag for special handling
        
        # Find the model path
        project_dir = Path(__file__).parent.parent.parent
        default_path = project_dir / 'yolov9c-seg.pt'
        
        if model_path:
            self.model = YOLO(model_path)
        elif default_path.exists():
            print(f"  Loading YOLOv9-Seg from: {default_path}")
            self.model = YOLO(str(default_path))
        else:
            # Download pretrained model
            print("  Downloading YOLOv9-Seg model...")
            self.model = YOLO('yolov9c-seg.pt')
        
        # Move to device - YOLO handles this internally
        # Do NOT call .eval() on YOLO - it will try to train!
        
    def __call__(self, x):
        """Forward pass"""
        return self.forward(x)
    
    def to(self, device):
        """Move to device"""
        self.device = device
        return self
    
    def parameters(self):
        """Return empty iterator - YOLO manages its own parameters"""
        return iter([])
    
    @torch.no_grad()
    def forward(self, x):
        """
        Forward pass to extract segmentation masks and features.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            dict containing:
                - masks: Segmentation masks [B, H, W]
                - attention_maps: Spatial attention maps [B, H, W]
        """
        batch_size = x.shape[0]
        h, w = x.shape[2:]
        
        # Run YOLO segmentation prediction (inference only)
        results = self.model.predict(x, verbose=False)
        
        # Extract segmentation masks and create attention maps
        attention_maps_list = []
        
        for result in results:
            if result.masks is not None and len(result.masks) > 0:
                # Get segmentation masks
                masks = result.masks.data  # [num_masks, H, W]
                
                # Create attention map by taking max across all object masks
                attention_map = masks.max(dim=0)[0]  # [H, W]
            else:
                attention_map = torch.zeros((h, w), device=self.device)
            
            attention_maps_list.append(attention_map)
        
        # Stack attention maps
        attention_maps = torch.stack(attention_maps_list, dim=0)  # [B, H, W]
        
        # Resize attention maps to match input size if needed
        if attention_maps.shape[1:] != (h, w):
            attention_maps = torch.nn.functional.interpolate(
                attention_maps.unsqueeze(1), 
                size=(h, w), 
                mode='bilinear', 
                align_corners=False
            ).squeeze(1)
        
        return {
            'attention_maps': attention_maps,
            'masks': attention_maps,
        }
    
    def get_spatial_attention(self, x):
        """
        Get spatial attention maps for mask-guided distillation.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            Spatial attention maps [B, H, W]
        """
        outputs = self.forward(x)
        return outputs['attention_maps']
