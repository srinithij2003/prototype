
import yaml
from data.dataset import PlantClassificationDataset
from data.transforms import get_transforms
from torch.utils.data import DataLoader
from collections import Counter

def verify_dataset():
    with open('config/default_config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    transform = get_transforms(config, split='train')
    dataset = PlantClassificationDataset(
        root_dir=config['dataset']['root_dir'],
        annotations_file=config['dataset']['annotations_file'],
        split='train',
        transform=transform
    )
    
    print(f"Dataset Size: {len(dataset)}")
    
    label_counts = Counter()
    for i in range(len(dataset)):
        # We don't need to load the image, just the label
        label = dataset.labels[i]
        label_counts[label] += 1
        if i % 500 == 0:
            print(f"Processed {i} samples...")
            
    print("\nVerified Label Distribution (In Dataset Object):")
    for label in sorted(label_counts.keys()):
        class_name = dataset.class_names[label] if label < len(dataset.class_names) else "Unknown"
        print(f"  Label {label} ({class_name}): {label_counts[label]}")

if __name__ == "__main__":
    verify_dataset()
