import torch
import os
import sys

# Add app directory to path
sys.path.append(os.path.join(os.getcwd(), 'plant-detection-prototype'))

from app.model import MedKDNetPredictor

def verify_prototype_model():
    checkpoint_path = "plant-detection-prototype/checkpoints/best_model.pth"
    print(f"Loading model from: {checkpoint_path}")
    
    try:
        predictor = MedKDNetPredictor(checkpoint_path)
        print("[SUCCESS] Model loaded successfully!")
        
        # Test with random noise
        from PIL import Image
        import numpy as np
        
        dummy_img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
        prediction, confidence, top3 = predictor.predict(dummy_img)
        
        print(f"[SUCCESS] Inference successful!")
        print(f"  Prediction: {prediction}")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Top-3: {top3}")
        
    except Exception as e:
        print(f"[ERROR] Failed to load or run model: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify_prototype_model()
