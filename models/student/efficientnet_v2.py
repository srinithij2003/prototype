"""
EfficientNet-V2-S Student Model
Lightweight and deployable model optimized for edge and real-time systems.
"""

import torch
import torch.nn as nn
import timm


class ProjectionLayer(nn.Module):
    """Projection layer to align student features with teacher features"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.projection(x)


class StudentModel(nn.Module):
    """
    EfficientNet-V2-S student model for knowledge distillation.
    Extracts multi-scale features for alignment with teacher models.
    Uses 'features_only=True' for robust feature extraction and a custom head for classification.
    """
    
    def __init__(self, model_name='tf_efficientnetv2_s', num_classes=17, 
                 pretrained=True, dropout=0.2):
        super().__init__()
        
        # Load pretrained EfficientNet-V2-S backbone
        # features_only=True returns a list of feature maps from different stages
        # out_indices selects which stages: 
        # indices=(1, 2, 3, 4) typically corresponds to strides 4, 8, 16, 32
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4), 
            drop_rate=dropout
        )
        
        # Get feature channel info to build projection layers and head
        feature_info = self.backbone.feature_info
        self.feature_channels = feature_info.channels()
        
        # Custom Classification Head
        # Uses the last feature map (deepest)
        last_channels = self.feature_channels[-1]
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(last_channels, num_classes)
        
        # Projection layers will be added dynamically based on teacher dimensions
        self.projections = nn.ModuleDict()
        
        # Define keys for the features we want to expose (Early, Middle, Deep)
        # Mapping indices from our backbone output to these names
        # backbone outputs: [stride 4, stride 8, stride 16, stride 32]
        # We'll expose:
        # 'layer_0' (Early): Stride 8 (index 1)
        # 'layer_1' (Middle): Stride 16 (index 2)
        # 'layer_2' (Deep): Stride 32 (index 3)
        self.feature_map_indices = {
            'layer_0': 1,
            'layer_1': 2,
            'layer_2': 3
        }
    
    def add_projection_layer(self, name, in_channels, out_channels):
        """
        Add a projection layer for feature alignment.
        """
        self.projections[name] = ProjectionLayer(in_channels, out_channels)
    
    def forward(self, x, return_features=False):
        """
        Forward pass to extract features and predictions.
        
        Args:
            x: Input tensor [B, 3, H, W]
            return_features: Whether to return intermediate features
            
        Returns:
            If return_features=False: Classification logits [B, num_classes]
            If return_features=True: Dict containing logits and features
        """
        # Get features from backbone
        # Returns list of tensors
        features_list = self.backbone(x)
        
        # Classification Head (using the last feature map)
        x_cls = features_list[-1]
        x_cls = self.global_pool(x_cls)
        x_cls = self.flatten(x_cls)
        x_cls = self.dropout(x_cls)
        logits = self.fc(x_cls)
        
        if not return_features:
            return logits
        
        # Package features into dictionary
        features_dict = {}
        for name, idx in self.feature_map_indices.items():
            if idx < len(features_list):
                 features_dict[name] = features_list[idx]
        
        return {
            'logits': logits,
            'features': features_dict
        }
    
    def get_features(self, x):
        """
        Get multi-scale features for distillation.
        """
        outputs = self.forward(x, return_features=True)
        return outputs['features']
    
    def project_features(self, features, projection_name):
        """
        Project student features to match teacher feature dimensions.
        """
        if projection_name in self.projections:
            return self.projections[projection_name](features)
        return features
