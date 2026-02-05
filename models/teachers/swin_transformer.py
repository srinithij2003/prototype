"""
Swin-Transformer-Tiny Teacher Model
Provides global contextual reasoning through transformer-based representations.
"""

import torch
import torch.nn as nn
import timm


class SwinTransformerTeacher(nn.Module):
    """
    Swin-Transformer-Tiny teacher model for global context distillation.
    Extracts hierarchical attention features for global reasoning.
    """
    
    def __init__(self, model_name='swin_tiny_patch4_window7_224', pretrained=True, num_classes=17):
        super().__init__()
        
        # Load pretrained Swin Transformer model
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
        self.feature_layers = [1, 2, 3]  # Hierarchical stages
        
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward hooks to extract features from different layers"""
        
        def get_activation(name):
            def hook(model, input, output):
                self.features[name] = output
            return hook
        
        # Swin Transformer has multiple layers organized in stages
        # We extract from layers 1, 2, 3 for hierarchical features
        if hasattr(self.model, 'layers'):
            for idx in self.feature_layers:
                if idx < len(self.model.layers):
                    self.model.layers[idx].register_forward_hook(
                        get_activation(f'layer_{idx}')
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
                - features: Dict of hierarchical features
        """
        self.features = {}
        
        # Forward pass
        logits = self.model(x)
        
        # Extract features
        features = {
            'layer_1': self.features.get('layer_1', None),
            'layer_2': self.features.get('layer_2', None),
            'layer_3': self.features.get('layer_3', None),
        }
        
        return {
            'logits': logits,
            'features': features
        }
    
    def get_features(self, x):
        """
        Get hierarchical features for distillation.
        
        Args:
            x: Input tensor [B, 3, H, W]
            
        Returns:
            Dict of features at different hierarchical levels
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
