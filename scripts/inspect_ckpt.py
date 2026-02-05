import torch

def inspect_checkpoint(path):
    print(f"Inspecting: {path}")
    checkpoint = torch.load(path, map_location='cpu')
    
    if isinstance(checkpoint, dict):
        print("Keys in checkpoint dictionary:")
        for k in checkpoint.keys():
            print(f"  - {k}")
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            print("\nKeys in model_state_dict (first 10):")
            keys = list(state_dict.keys())
            for k in keys[:10]:
                print(f"    - {k}")
            print(f"    ... total keys: {len(keys)}")
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print("\nKeys in state_dict (first 10):")
            keys = list(state_dict.keys())
            for k in keys[:10]:
                print(f"    - {k}")
            print(f"    ... total keys: {len(keys)}")
        else:
            # Assume it's the state_dict itself
            print("\nCheckpoint appears to be a direct state_dict.")
            keys = list(checkpoint.keys())
            for k in keys[:10]:
                print(f"    - {k}")
            print(f"    ... total keys: {len(keys)}")
    else:
        print("Checkpoint is not a dictionary.")

if __name__ == "__main__":
    inspect_checkpoint("plant-detection-prototype/checkpoints/best_model.pth")
