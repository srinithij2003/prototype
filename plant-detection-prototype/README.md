# MedKD-Net: Medicinal Plant Detection Prototype

A standalone, real-time medicinal plant identification system using the **MedKD-Net** (EfficientNet-V2-S) classification model. This prototype is designed for research, drone experimentation, and edge deployment.

## 🚀 Features

- **Real-Time Detection**: Live webcam/camera feed processing at ~5-15ms latency.
- **Botanical Metadata**: Rich identification details including Scientific names, Tamil names, Leaf Morphology, and Medicinal Uses.
- **FastAPI Backend**: High-performance asynchronous API for inference and metadata serving.
- **Modern UI**: Responsive, forest-themed dashboard with confidence distributions and performance metrics.
- **Dockerized**: Ready for production and NVIDIA/CUDA environments.

## 🛠️ Local Setup

### 1. Prerequisites
- Python 3.10+
- (Optional) NVIDIA GPU with CUDA drivers for acceleration

### 2. Installation
```bash
git clone [your-repository-url]
cd plant-detection-prototype
pip install -r requirements.txt
```

### 3. Running the App
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open your browser at `http://localhost:8000`.

## 🐳 Docker Deployment

### 1. Build Image (GPU Support)
```bash
docker build -t plant-detection-proto .
```

### 2. Run Container
```bash
docker run --gpus all -p 8000:8000 plant-detection-proto
```
*Note: If no GPU is present, omit `--gpus all` and the system will fallback to CPU.*

## 🛰️ Drone & RTSP Experimentation

To connect an external RTSP stream (e.g., from a drone) to the UI:

1. Modify `app/static/app.js` to replace the `getUserMedia` logic with an MJPEG stream URL if your drone provides one.
2. Alternatively, use a tool like `ffmpeg` to pipe the RTSP stream into a virtual webcam device on the host machine.
3. The current frontend is optimized for low-latency browser-based inference.

## 📁 Project Structure

- `app/main.py`: FastAPI server logic.
- `app/model.py`: Model loading and PyTorch inference.
- `app/metadata.json`: Botanical database for 17 classes.
- `app/static/`: Frontend (HTML/CSS/JS).
- `checkpoints/best_model.pth`: Trained EfficientNet-V2-S weights.

## 🌿 Supported Species (17)

- Aristolochia Indica (Eswara Mooli)
- Catharanthus Roseus (Nithyakalyani)
- Chamaecostus Cuspidatus (Insulin Plant)
- ... and 14 other medicinal species.

---
**Disclaimer**: This prototype is a decision-support tool. It is not intended for self-diagnosis or medical treatment without professional consultation.
