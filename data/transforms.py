"""
Data transformations and augmentations.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


class AlbumentationsTransform:
    """Wrapper for Albumentations transforms to work with PIL images"""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        img_np = np.array(img)
        augmented = self.transform(image=img_np)
        return augmented["image"]


def get_train_transforms(config):
    image_size = config["dataset"]["image_size"]
    aug_config = config["augmentation"]["train"]

    transform_list = [
        A.RandomResizedCrop(
            size=(image_size, image_size),
            scale=(0.8, 1.0)
        )
    ]

    if aug_config.get("horizontal_flip", 0) > 0:
        transform_list.append(
            A.HorizontalFlip(p=aug_config["horizontal_flip"])
        )

    if aug_config.get("vertical_flip", 0) > 0:
        transform_list.append(
            A.VerticalFlip(p=aug_config["vertical_flip"])
        )

    if "color_jitter" in aug_config:
        cj = aug_config["color_jitter"]
        transform_list.append(
            A.ColorJitter(
                brightness=cj.get("brightness", 0.2),
                contrast=cj.get("contrast", 0.2),
                saturation=cj.get("saturation", 0.2),
                hue=cj.get("hue", 0.1),
                p=0.8
            )
        )

    if aug_config.get("random_rotation", 0) > 0:
        transform_list.append(
            A.Rotate(limit=aug_config["random_rotation"], p=0.5)
        )

    transform_list.extend([
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])

    return AlbumentationsTransform(A.Compose(transform_list))


def get_val_transforms(config):
    image_size = config["dataset"]["image_size"]
    resize_size = config["augmentation"]["val"].get("resize", 256)

    transform_list = [
        A.Resize(resize_size, resize_size),
        A.CenterCrop(image_size, image_size),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ]

    return AlbumentationsTransform(A.Compose(transform_list))


def get_transforms(config, split="train"):
    if split == "train":
        return get_train_transforms(config)
    return get_val_transforms(config)
