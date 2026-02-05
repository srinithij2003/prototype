"""
Evaluation script for trained student models.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pth --config config/default_config.yaml
"""

import argparse
import yaml
import torch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import get_dataloader
from models import StudentModel
from training import ModelValidator
from utils import load_student_model


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Evaluate Trained Student Model')
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to trained model checkpoint'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/default_config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to evaluate on'
    )
    
    parser.add_argument(
        '--export_onnx',
        action='store_true',
        help='Export model to ONNX format'
    )
    
    parser.add_argument(
        '--onnx_path',
        type=str,
        default='exports/student_model.onnx',
        help='Path to save ONNX model'
    )
    
    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def export_to_onnx(model, onnx_path, input_size=(1, 3, 224, 224), device='cuda'):
    """
    Export model to ONNX format.
    
    Args:
        model: PyTorch model
        onnx_path: Path to save ONNX model
        input_size: Input tensor size
        device: Device to use
    """
    import onnx
    
    model.eval()
    model.to(device)
    
    # Create dummy input
    dummy_input = torch.randn(input_size).to(device)
    
    # Export
    Path(onnx_path).parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    # Verify ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    
    print(f"\n✓ Model exported to ONNX: {onnx_path}")
    print(f"  Input shape: {input_size}")
    print(f"  Opset version: 11")


def main():
    """Main evaluation function"""
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    print(f"Loading configuration from: {args.config}")
    config = load_config(args.config)
    
    # Set device
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create validation data loader
    print("\nCreating validation data loader...")
    val_loader = get_dataloader(config, split='val')
    print(f"Validation samples: {len(val_loader.dataset)}")
    
    # Load student model
    print(f"\nLoading student model from: {args.checkpoint}")
    student = StudentModel(
        model_name=config['student']['model_name'],
        num_classes=config['dataset']['num_classes'],
        pretrained=False,
        dropout=config['student']['dropout']
    )
    
    student = load_student_model(student, args.checkpoint)
    student.to(device)
    
    # Create validator
    validator = ModelValidator(student, device=device)
    
    # Comprehensive evaluation
    print("\nPerforming comprehensive evaluation...")
    results = validator.comprehensive_evaluation(
        val_loader,
        input_size=(1, 3, config['dataset']['image_size'], config['dataset']['image_size'])
    )
    
    # Export to ONNX if requested
    if args.export_onnx:
        print("\nExporting model to ONNX...")
        export_to_onnx(
            student,
            args.onnx_path,
            input_size=(1, 3, config['dataset']['image_size'], config['dataset']['image_size']),
            device=device
        )
    
    print("\nEvaluation completed!")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Validation Accuracy: {results['accuracy']:.2f}%")
    print(f"Top-5 Accuracy: {results['top5_accuracy']:.2f}%")
    print(f"Model Size: {results['model_size_mb']:.2f} MB")
    print(f"Inference Latency: {results['latency_ms']:.2f} ms")
    print(f"Throughput: {results['throughput_fps']:.2f} FPS")
    print("="*60)


if __name__ == '__main__':
    main()
