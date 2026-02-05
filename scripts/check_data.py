
import json
from pathlib import Path
import os
import urllib.parse
from collections import Counter

def check_annotations(annotations_file):
    with open(annotations_file, 'r') as f:
        data = json.load(f)
    
    # Map image_id to filename (base)
    image_id_to_base = {}
    for img in data['images']:
        # The filename in JSON is like images\\...%5C...%5CARINTN280001.jpg
        # We need the last part
        raw_path = img['file_name']
        # Decode URL encoding (%5C -> \)
        decoded_path = urllib.parse.unquote(raw_path)
        # Normalize slashes
        normalized_path = decoded_path.replace('\\', '/')
        # Get basename
        base = os.path.basename(normalized_path)
        image_id_to_base[img['id']] = base
    
    # Map category_id to name
    cat_id_to_name = {cat['id']: cat['name'] for cat in data['categories']}
    
    # Distribution of labels
    label_counts = Counter()
    filename_to_label = {}
    
    for ann in data['annotations']:
        img_id = ann['image_id']
        cat_id = ann['category_id']
        
        if img_id in image_id_to_base:
            base = image_id_to_base[img_id]
            filename_to_label[base] = cat_id
            label_counts[cat_id] += 1
    
    print(f"Total annotations: {len(data['annotations'])}")
    print(f"Distinct images with labels: {len(filename_to_label)}")
    print("\nClass Distribution (Category ID: Count):")
    for cat_id in sorted(label_counts.keys()):
        print(f"  {cat_id} ({cat_id_to_name[cat_id]}): {label_counts[cat_id]}")

    # Check a few mappings
    print("\nSample Mappings:")
    sample_bases = list(filename_to_label.keys())[:5]
    for b in sample_bases:
        print(f"  {b} -> {filename_to_label[b]} ({cat_id_to_name[filename_to_label[b]]})")

if __name__ == "__main__":
    check_annotations('dataset/annotations.json')
