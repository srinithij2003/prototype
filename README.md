# Multi-Teacher Knowledge Distillation Framework

A sophisticated PyTorch implementation of multi-teacher knowledge distillation for training high-performance yet deployable vision models. This framework distills knowledge from three complementary teachers (YOLOv9-Seg, ConvNeXt-Small, Swin-Transformer-Tiny) into an efficient EfficientNet-V2-S student model.

## 🎯 Overview

This framework implements a state-of-the-art knowledge distillation approach that combines:

- **YOLOv9-Seg** (Spatial Teacher): Provides object-level segmentation masks and ROI supervision
- **ConvNeXt-Small** (CNN Semantic Teacher): Offers texture-rich local feature learning
- **Swin-Transformer-Tiny** (Transformer Teacher): Delivers global contextual reasoning
- **EfficientNet-V2-S** (Student): Lightweight model optimized for deployment

### Key Features

✅ **Multi-Teacher Distillation**: Leverages complementary knowledge from three diverse architectures  
✅ **Mask-Guided Attention**: Uses segmentation masks to focus learning on important regions  
✅ **Multi-Layer Feature Alignment**: Aligns features across early, middle, and deep representations  
✅ **Soft-Logit Distillation**: Temperature-scaled KL divergence for knowledge transfer  
✅ **Mixed Precision Training**: Efficient training with automatic mixed precision  
✅ **Comprehensive Evaluation**: Accuracy, latency, FLOPs, and model size metrics  
✅ **ONNX Export**: Easy deployment to production environments  

## 📋 Requirements

```bash
pip install -r requirements.txt
```

**Key Dependencies:**
- PyTorch >= 2.0.0
- timm >= 0.9.0
- ultralytics >= 8.0.0
- albumentations >= 1.3.0

## 🚀 Quick Start

### 1. Prepare Your Dataset

Organize your dataset in the following structure:
```
dataset/
├── images/
│   ├── train/
│   └── val/
├── annotations.json (optional COCO format)
└── dataset.yaml
```

### 2. Configure Training

Edit `config/default_config.yaml` to customize:
- Dataset paths
- Model architectures
- Training hyperparameters
- Loss weights
- Data augmentation

### 3. Train the Model

```bash
python scripts/train.py --config config/default_config.yaml
```

**Training Options:**
```bash
# Custom epochs and batch size
python scripts/train.py --epochs 100 --batch_size 32

# Resume from checkpoint
python scripts/train.py --resume checkpoints/checkpoint_epoch_50.pth

# Train on CPU
python scripts/train.py --device cpu
```

### 4. Evaluate the Model

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth
```

**Evaluation Options:**
```bash
# Export to ONNX
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth --export_onnx

# Custom ONNX path
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth --export_onnx --onnx_path models/student.onnx
```

## 📁 Project Structure

```
multi_teacher_distillation/
├── config/
│   └── default_config.yaml          # Configuration file
├── models/
│   ├── teachers/
│   │   ├── yolov9_seg.py           # YOLOv9-Seg teacher
│   │   ├── convnext.py             # ConvNeXt teacher
│   │   └── swin_transformer.py     # Swin Transformer teacher
│   ├── student/
│   │   └── efficientnet_v2.py      # EfficientNet-V2-S student
│   └── ensemble.py                  # Teacher ensemble coordinator
├── losses/
│   ├── attention_distillation.py   # Mask-guided attention loss
│   ├── feature_alignment.py        # Multi-layer feature alignment
│   └── logit_distillation.py       # Soft-logit distillation
├── data/
│   ├── dataset.py                   # Dataset loader
│   └── transforms.py                # Data augmentation
├── training/
│   ├── trainer.py                   # Main training loop
│   └── validator.py                 # Validation utilities
├── utils/
│   ├── logger.py                    # Logging utilities
│   ├── metrics.py                   # Evaluation metrics
│   └── checkpoint.py                # Checkpoint management
├── scripts/
│   ├── train.py                     # Training script
│   └── evaluate.py                  # Evaluation script
└── requirements.txt                 # Dependencies
```

## 🔧 Configuration

### Dataset Configuration
```yaml
dataset:
  root_dir: "path/to/dataset"
  num_classes: 17
  image_size: 224
```

### Teacher Models
```yaml
teachers:
  yolov9_seg:
    enabled: true
    weight: 1.0
  convnext:
    enabled: true
    model_name: "convnext_small"
  swin_transformer:
    enabled: true
    model_name: "swin_tiny_patch4_window7_224"
```

### Distillation Loss Weights
```yaml
distillation:
  temperature: 4.0
  loss_weights:
    hard_label: 0.3
    soft_logit: 0.3
    attention: 0.2
    feature_alignment: 0.2
```

## 📊 Training Monitoring

### TensorBoard
```bash
tensorboard --logdir logs/tensorboard
```

View training metrics in real-time:
- Training/validation loss
- Accuracy curves
- Learning rate schedule
- Individual loss components

### Logs
Training logs are saved to `logs/` directory with:
- Console output
- Metrics history (JSON)
- Best model tracking

## 🎯 Performance Metrics

The framework evaluates models on:

| Metric | Description |
|--------|-------------|
| **Accuracy** | Top-1 classification accuracy |
| **Top-5 Accuracy** | Top-5 classification accuracy |
| **Latency** | Average inference time (ms) |
| **Throughput** | Frames per second (FPS) |
| **Model Size** | Model size in MB |
| **Parameters** | Total and trainable parameters |

## 🚢 Deployment

### ONNX Export
```python
from models import StudentModel
from scripts.evaluate import export_to_onnx

# Load trained model
student = StudentModel(num_classes=17)
student.load_state_dict(torch.load('checkpoints/best_model.pth')['model_state_dict'])

# Export to ONNX
export_to_onnx(student, 'student_model.onnx')
```

### Inference Example
```python
import torch
from models import StudentModel

# Load model
model = StudentModel(num_classes=17)
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Inference
with torch.no_grad():
    output = model(input_tensor)
    predictions = torch.argmax(output, dim=1)
```

## 🔬 Distillation Strategy

### 1. Mask-Guided Attention Distillation
- Uses YOLOv9-Seg segmentation masks
- Focuses learning on object regions
- Spatial weight multiplier for ROI

### 2. Multi-Layer Feature Alignment
- Aligns student features with both ConvNeXt (local) and Swin (global)
- Three alignment points: early, middle, deep
- MSE or cosine similarity loss

### 3. Soft-Logit Distillation
- Temperature-scaled KL divergence
- Ensemble averaging from ConvNeXt and Swin
- Balanced with hard label cross-entropy

## 📈 Expected Results

Typical performance improvements with multi-teacher distillation:

- **Accuracy**: 2-5% improvement over baseline student
- **Latency**: <50% of slowest teacher
- **Model Size**: <30MB for deployment
- **Efficiency**: Maintains student's computational efficiency

## 🛠️ Troubleshooting

### CUDA Out of Memory
- Reduce batch size in config
- Enable gradient accumulation
- Use smaller image size

### Slow Training
- Enable mixed precision training
- Increase num_workers for data loading
- Use smaller teacher models

### Poor Convergence
- Adjust loss weights
- Increase temperature for soft distillation
- Add warmup epochs

## 📝 Citation

If you use this framework in your research, please cite:

```bibtex
@software{multi_teacher_distillation,
  title={Multi-Teacher Knowledge Distillation Framework},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/multi-teacher-distillation}
}
```

## 📄 License

This project is licensed under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com].

---

**Built with ❤️ for efficient and deployable deep learning**
