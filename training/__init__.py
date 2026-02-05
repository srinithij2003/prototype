"""Training package"""

from .trainer import DistillationTrainer
from .validator import ModelValidator

__all__ = [
    'DistillationTrainer',
    'ModelValidator'
]
