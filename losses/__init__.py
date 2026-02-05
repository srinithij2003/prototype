"""Losses package"""

from .attention_loss import AttentionDistillationLoss, MultiScaleAttentionLoss
from .feature_alignment import (
    FeatureAlignmentLoss, 
    MultiLayerFeatureAlignmentLoss,
    DualTeacherFeatureAlignment
)
from .distillation_loss import LogitDistillationLoss, CombinedDistillationLoss

__all__ = [
    'AttentionDistillationLoss',
    'MultiScaleAttentionLoss',
    'FeatureAlignmentLoss',
    'MultiLayerFeatureAlignmentLoss',
    'DualTeacherFeatureAlignment',
    'LogitDistillationLoss',
    'CombinedDistillationLoss'
]
