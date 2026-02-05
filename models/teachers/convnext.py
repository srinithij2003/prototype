"""
ConvNeXt-Small Teacher Model
Provides texture-rich local feature learning through CNN-based representations.
"""

import torch
import torch.nn as nn
import timm


class ConvNeXtTeacher(nn.Module):
    """
    ConvNeXt-Small teacher model for local feature distillation.
    Extracts multi-scale CNN features for texture-rich learning.
    """
    
    def __init__(self, model_name='convnext_small', pretrained=True, num_classes=17):
        super().__init__()
        
        # Load pretrained ConvNeXt model
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes
        )
        
        self.model.eval()
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Storage for intermediate features
        self.features = {}
        self.feature_layers = [1, 2, 3]  # Early, middle, deep stages
        
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward hooks to extract features from different stages"""
        
        def get_activation(name):
            def hook(model, input, output):
                self.features[name] = output
            return hook
        
        # ConvNeXt has 4 stages (0, 1, 2, 3)
        # We extract from stages 1, 2, 3 (early, middle, deep)
        if hasattr(self.model, 'stages'):
            for idx in self.feature_layers:
                if idx < len(self.model.stages):
                    self.model.stages[idx].register_forward_hook(
                        get_activation(f'stage_{idx}')
                    )
    
    @torch.no_grad()
    def forward(self, x):
        """
        Forward pass to extract features and predictions.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            dict containing:
                - logits: Classification logits [B, num_classes]
                - features: Dict of multi-scale features
        """
        self.features = {}
        
        # Forward pass
        logits = self.model(x)
        
        # Extract features
        features = {
            'stage_1': self.features.get('stage_1', None),
            'stage_2': self.features.get('stage_2', None),
            'stage_3': self.features.get('stage_3', None),
        }
        
        return {
            'logits': logits,
            'features': features
        }
    
    def get_features(self, x):
        """
        Get multi-scale features for distillation.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            Dict of features at different scales
        """
        outputs = self.forward(x)
        return outputs['features']
    
    def get_logits(self, x):
        """
        Get classification logits.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            Classification logits [B, num_classes]
        """
        outputs = self.forward(x)
        return outputs['logits']
