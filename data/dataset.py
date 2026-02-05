"""
Dataset loader for multi-teacher knowledge distillation.
Supports COCO-format annotations and classification tasks.
"""

import torch
from torch.utils.data import Dataset
from PIL import Image
import json
import os
from pathlib import Path


class PlantClassificationDataset(Dataset):
    """
    Plant classification dataset with COCO annotations.
    """
    
    def __init__(self, root_dir, annotations_file=None, split='train', transform=None):
        """
        Args:
            root_dir: Root directory of the dataset
            annotations_file: Path to COCO annotations JSON
            split: 'train' or 'val'
            transform: Transformations to apply
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        
        # Load annotations if provided
        self.annotations = None
        if annotations_file and os.path.exists(annotations_file):
            with open(annotations_file, 'r') as f:
                self.annotations = json.load(f)
        
        # Get image directory
        self.image_dir = self.root_dir / 'images' / split
        
        # Get all image files
        self.image_files = sorted(list(self.image_dir.glob('*.jpg')) + 
                                 list(self.image_dir.glob('*.png')))
        
        # Class names (17 medicinal plants)
        self.class_names = [
            'ARISTOLOCHIA_INDICA',
            'CATHARANTHUS_ROSEUS',
            'CHAMAECOUSTUS_CUSPIDATUS',
            'CINNAMOMUM',
            'COLEUS_AMBOINICUS',
            'ELETTERIA_CARDAMOMUM',
            'ELEPHARIS_MADERAS_PATEUSIS',
            'FICUS_AURICULATA',
            'JUSTICIA_ADHATODA',
            'MIMOSA_PUDICA',
            'MYRISTICA_FRAGRANS',
            'ORTHOSIPHON_ARISTATUS',
            'PERSEA',
            'PIPER_BETLE',
            'PIPER_LONGUM',
            'SYZYGIUM_AROMATICUM',
            'TERMINALIA_BELLIRICA'
        ]
        
        self.num_classes = len(self.class_names)
        
        # Create class to index mapping
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        # Extract labels from filenames or annotations
        self.labels = self._extract_labels()
    
    def _extract_labels(self):
        """Extract labels from filenames or annotations"""
        import urllib.parse
        
        # Build mapping from base filename to category_id using annotations
        filename_to_label = {}
        if self.annotations:
            # Map image_id to filename (base)
            image_id_to_base = {}
            for img in self.annotations.get('images', []):
                raw_path = img['file_name']
                # Decode URL encoding (%5C -> \) and normalize slashes
                decoded_path = urllib.parse.unquote(raw_path)
                normalized_path = decoded_path.replace('\\', '/')
                # Get basename (e.g., ARINTN280001.jpg)
                base = os.path.basename(normalized_path)
                image_id_to_base[img['id']] = base
            
            # Map filename to category_id
            for ann in self.annotations.get('annotations', []):
                img_id = ann['image_id']
                cat_id = ann['category_id']
                if img_id in image_id_to_base:
                    base = image_id_to_base[img_id]
                    filename_to_label[base] = cat_id
        
        labels = []
        for img_path in self.image_files:
            filename = img_path.name
            
            # Try to get from annotations map
            if filename in filename_to_label:
                label = filename_to_label[filename]
            else:
                # Fallback: try to match class name in filename (old logic)
                label = -1
                for class_name in self.class_names:
                    if class_name in filename.upper():
                        label = self.class_to_idx[class_name]
                        break
                
                # If still nothing, default to 0
                if label == -1:
                    label = 0
            
            labels.append(label)
        
        return labels
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        Get a sample from the dataset.
        
        Returns:
            dict containing:
                - image: Transformed image tensor
                - label: Class label
                - image_path: Path to the image file
        """
        # Load image
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Get label
        label = self.labels[idx]
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'label': label,
            'image_path': str(img_path)
        }


def get_dataloader(config, split='train'):
    """
    Create a dataloader for the specified split.
    
    Args:
        config: Configuration dictionary
        split: 'train' or 'val'
        
    Returns:
        DataLoader instance
    """
    from torch.utils.data import DataLoader
    from .transforms import get_transforms
    
    # Get transforms
    transform = get_transforms(config, split)
    
    # Create dataset
    dataset = PlantClassificationDataset(
        root_dir=config['dataset']['root_dir'],
        annotations_file=config['dataset'].get('annotations_file'),
        split=split,
        transform=transform
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=(split == 'train'),
        num_workers=config['training']['num_workers'],
        pin_memory=config['hardware'].get('pin_memory', True),
        drop_last=(split == 'train')
    )
    
    return dataloader
