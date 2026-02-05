"""Teacher models package"""

from .yolov9_seg import YOLOv9SegTeacher
from .convnext import ConvNeXtTeacher
from .swin_transformer import SwinTransformerTeacher

__all__ = [
    'YOLOv9SegTeacher',
    'ConvNeXtTeacher',
    'SwinTransformerTeacher'
]
