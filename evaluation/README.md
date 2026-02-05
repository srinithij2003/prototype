# Evaluation Pipelines - Usage Guide

## Overview

Comprehensive evaluation pipelines for measuring model performance across:
- **Classification**: Accuracy, Macro F1, ROC-AUC, Calibration Error
- **Detection**: mAP (COCO-style), per-class AP, Precision, Recall
- **Segmentation**: IoU, Dice Score, Pixel Accuracy
- **Efficiency**: Latency, Throughput, FLOPs, Memory, Model Size
- **Student-Teacher Comparison**: Performance deltas and knowledge retention

## Quick Start

### 1. Comprehensive Evaluation

Evaluate a trained student model with all metrics:

```bash
python scripts/comprehensive_evaluate.py \
    --student_checkpoint checkpoints/best_model.pth \
    --config config/default_config.yaml \
    --output_dir evaluation_results
```

### 2. With Teacher Comparison

Compare student performance against teachers:

```bash
python scripts/comprehensive_evaluate.py \
    --student_checkpoint checkpoints/best_model.pth \
    --compare_teachers \
    --output_dir evaluation_results
```

## Evaluation Modules

### Classification Metrics

```python
from evaluation import ClassificationEvaluator

# Initialize
evaluator = ClassificationEvaluator(
    num_classes=17,
    class_names=['Class1', 'Class2', ...]
)

# Update with predictions
evaluator.update(predictions, labels, probabilities)

# Compute metrics
metrics = evaluator.compute_all_metrics()

# Generate report
report = evaluator.generate_report(save_path='classification_metrics.json')
print(report)
```

**Metrics Computed:**
- Overall accuracy
- Per-class accuracy
- Macro/Micro/Weighted F1
- Precision and Recall
- ROC-AUC (macro, weighted, per-class)
- Expected Calibration Error (ECE)
- Maximum Calibration Error (MCE)

### Segmentation Metrics

```python
from evaluation import SegmentationEvaluator

# Initialize
evaluator = SegmentationEvaluator(
    num_classes=17,
    class_names=['Class1', 'Class2', ...]
)

# Update with predictions
evaluator.update(pred_masks, gt_masks)

# Compute metrics
metrics = evaluator.compute_all_metrics()

# Generate report
report = evaluator.generate_report(save_path='segmentation_metrics.json')
```

**Metrics Computed:**
- Mean IoU (Intersection over Union)
- Per-class IoU
- Mean Dice Score
- Per-class Dice
- Pixel Accuracy
- Precision and Recall
- Boundary IoU

### Detection Metrics

```python
from evaluation import DetectionEvaluator

# Initialize
evaluator = DetectionEvaluator(
    num_classes=17,
    class_names=['Class1', 'Class2', ...],
    iou_thresholds=[0.5, 0.75, 0.95]
)

# Update with predictions
evaluator.update(
    pred_boxes, pred_scores, pred_labels,
    gt_boxes, gt_labels
)

# Compute metrics
metrics = evaluator.compute_all_metrics()

# Generate report
report = evaluator.generate_report(save_path='detection_metrics.json')
```

**Metrics Computed:**
- mAP (COCO-style, averaged over IoU thresholds)
- mAP@0.5, mAP@0.75
- Per-class Average Precision
- Precision, Recall, F1
- True Positives, False Positives, False Negatives

### Inference Efficiency

```python
from evaluation import InferenceEfficiencyEvaluator

# Initialize
evaluator = InferenceEfficiencyEvaluator(model, device='cuda')

# Compute all efficiency metrics
metrics = evaluator.compute_all_metrics(
    input_size=(1, 3, 224, 224),
    latency_iterations=100
)

# Generate report
report = evaluator.generate_report(
    input_size=(1, 3, 224, 224),
    save_path='efficiency_metrics.json'
)
```

**Metrics Computed:**
- Latency (mean, std, min, max, median, P95, P99)
- Throughput for different batch sizes
- GPU/CPU memory usage
- Model size (MB)
- Total and trainable parameters
- FLOPs and GFLOPs
- MACs (Multiply-Accumulate Operations)

### Student-Teacher Comparison

```python
from evaluation import StudentTeacherComparator

# Initialize
comparator = StudentTeacherComparator(
    student_model=student,
    teacher_models={'ConvNeXt': convnext, 'Swin': swin},
    num_classes=17,
    device='cuda'
)

# Evaluate on dataset
for batch in dataloader:
    comparator.update(images, labels)

# Compute all deltas
deltas = comparator.compute_all_deltas(input_size=(1, 3, 224, 224))

# Generate comparison report
report = comparator.generate_comparison_report(
    save_path='student_teacher_comparison.json'
)
```

**Metrics Computed:**
- Performance deltas (Student - Teacher)
- Accuracy, F1, ROC-AUC differences
- Efficiency gains (speedup, size reduction, FLOPs reduction)
- Knowledge retention ratios
- Per-teacher comparisons

## Output Files

After running comprehensive evaluation, you'll get:

```
evaluation_results/
├── student/
│   ├── evaluation_metrics.json          # All metrics in JSON
│   ├── classification_report.txt        # Human-readable report
│   ├── classification_metrics.json      # Detailed classification metrics
│   ├── confusion_matrix.png             # Confusion matrix plot
│   ├── efficiency_report.txt            # Efficiency report
│   └── efficiency_metrics.json          # Detailed efficiency metrics
└── student_teacher_comparison.json      # Comparison metrics
└── student_teacher_comparison_report.txt # Comparison report
```

## Example Output

### Classification Report
```
==============================================================
ADDITIONAL METRICS
==============================================================
Overall Accuracy: 0.8945
Mean Class Accuracy: 0.8823
Macro F1: 0.8876
ROC-AUC (Macro): 0.9512
Expected Calibration Error: 0.0234
Maximum Calibration Error: 0.0567
```

### Efficiency Report
```
==============================================================
INFERENCE EFFICIENCY EVALUATION REPORT
==============================================================

Model Size:
  Total Size: 24.53 MB
  Parameters: 20,187,456
  Trainable: 20,187,456

Computational Complexity:
  FLOPs: 3.82 G
  GFLOPs: 3.82
  MACs: 1.91 G

Latency (ms):
  Mean: 8.45
  Std: 0.23
  Min: 8.12
  Max: 9.87
  Median: 8.42
  P95: 8.89
  P99: 9.23

Throughput (FPS):
  Batch Size 1: 118.34
  Batch Size 8: 456.78
```

### Student-Teacher Comparison
```
================================================================================
STUDENT-TEACHER PERFORMANCE COMPARISON REPORT
================================================================================

CLASSIFICATION PERFORMANCE:
--------------------------------------------------------------------------------
Model                        Accuracy    F1 (Macro)      ROC-AUC
--------------------------------------------------------------------------------
Student                        0.8945        0.8876        0.9512
ConvNeXt-Small                 0.9123        0.9045        0.9634
Swin-Tiny                      0.9087        0.8998        0.9589

PERFORMANCE DELTAS (Student - Teacher):
--------------------------------------------------------------------------------
Teacher                     Δ Accuracy          Δ F1      Δ ROC-AUC
--------------------------------------------------------------------------------
ConvNeXt-Small                 -0.0178       -0.0169       -0.0122
Swin-Tiny                      -0.0142       -0.0122       -0.0077

EFFICIENCY GAINS:
--------------------------------------------------------------------------------
Teacher                      Speedup    Size ↓ (%)  FLOPs ↓ (%)  Params ↓ (%)
--------------------------------------------------------------------------------
ConvNeXt-Small                  3.45x        68.2%        72.5%        71.3%
Swin-Tiny                       2.89x        54.7%        61.2%        58.9%

KNOWLEDGE RETENTION (Student / Teacher):
--------------------------------------------------------------------------------
Teacher                      Accuracy           F1      ROC-AUC
--------------------------------------------------------------------------------
ConvNeXt-Small                 98.05%       98.13%       98.73%
Swin-Tiny                      98.44%       98.64%       99.20%

Average Retention              98.24%
```

## Advanced Usage

### Custom Evaluation Loop

```python
from evaluation.comprehensive_pipeline import ComprehensiveEvaluationPipeline

# Initialize pipeline
pipeline = ComprehensiveEvaluationPipeline(
    model=model,
    num_classes=17,
    class_names=class_names,
    device='cuda',
    task_type='classification'
)

# Run full evaluation
metrics = pipeline.run_full_evaluation(
    dataloader=val_loader,
    input_size=(1, 3, 224, 224),
    save_dir='custom_results'
)

# Access specific metrics
print(f"Accuracy: {metrics['overall_accuracy']:.4f}")
print(f"Latency: {metrics['latency_mean_ms']:.2f} ms")
```

### Reproducible Evaluation

All evaluation functions are:
- **Deterministic**: Same inputs produce same outputs
- **Stateless**: Can be reset and rerun
- **Serializable**: Results saved as JSON for reproducibility

```python
# Save all metrics
import json

with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

# Load and reproduce
with open('metrics.json', 'r') as f:
    loaded_metrics = json.load(f)
```

## Requirements

Install additional dependencies for full functionality:

```bash
pip install scikit-learn matplotlib seaborn thop opencv-python psutil
```

## Notes

- **GPU Memory**: Detection and segmentation evaluation may require more memory
- **Latency Measurement**: Run on dedicated GPU for accurate measurements
- **FLOPs Computation**: Requires `thop` library (`pip install thop`)
- **Calibration**: Requires probability outputs from model
