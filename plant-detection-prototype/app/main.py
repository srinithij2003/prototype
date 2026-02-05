from fastapi import FastAPI, HTTPException, Body
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import base64
import io
import time
import json
import os
from PIL import Image
from pydantic import BaseModel
from typing import List, Optional

from .model import MedKDNetPredictor

app = FastAPI(title="Medicinal Plant Detection Prototype")

# Enable CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Predictor and Metadata
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_model.pth")
predictor = MedKDNetPredictor(CHECKPOINT_PATH)

METADATA_PATH = os.path.join(os.path.dirname(__file__), "metadata.json")
with open(METADATA_PATH, "r") as f:
    plant_metadata = json.load(f)

# Request Models
class ImagePayload(BaseModel):
    image: str  # Base64 string

@app.get("/classes")
async def get_classes():
    """Return all 17 supported medicinal species"""
    return predictor.classes

@app.get("/metadata/{class_name}")
async def get_metadata(class_name: str):
    """Fetch botanical + medicinal metadata for a class"""
    metadata = plant_metadata.get(class_name.upper())
    if not metadata:
        raise HTTPException(status_code=404, detail="Plant metadata not found")
    return metadata

@app.post("/detect")
async def detect(payload: ImagePayload):
    """
    Post a base64 image and get predictions.
    """
    try:
        # Decode base64 image
        if payload.image.startswith("data:image"):
            # Remove header if present (e.g., data:image/jpeg;base64,)
            payload.image = payload.image.split(",")[1]
            
        img_data = base64.b64decode(payload.image)
        image = Image.open(io.BytesIO(img_data)).convert("RGB")
        
        # Measure latency
        start_time = time.time()
        prediction, confidence, top3 = predictor.predict(image)
        latency_ms = (time.time() - start_time) * 1000
        
        return {
            "predicted_class": prediction,
            "confidence": round(confidence, 4),
            "top_3_predictions": [
                {"class": item["class"], "prob": round(item["prob"], 4)} 
                for item in top3
            ],
            "inference_latency_ms": round(latency_ms, 2),
            "bounding_boxes": [
                {
                    "x": 0,
                    "y": 0,
                    "width": "full",
                    "height": "full"
                }
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Static Files - MUST BE LAST
app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True), name="static")
