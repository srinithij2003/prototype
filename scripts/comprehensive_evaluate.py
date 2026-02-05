"""
Comprehensive Evaluation Script
Evaluates models across all metrics with student-teacher comparison.

Usage:
    python scripts/comprehensive_evaluate.py --student_checkpoint checkpoints/best_model.pth
"""

import os
from pathlib import Path

# Configure environment to keep all downloads in project directory
PROJECT_DIR = Path(__file__).parent.parent
os.environ['TORCH_HOME'] = str(PROJECT_DIR / '.cache' / 'torch')
os.environ['TRANSFORMERS_CACHE'] = str(PROJECT_DIR / '.cache' / 'transformers')
os.environ['HF_HOME'] = str(PROJECT_DIR / '.cache' / 'huggingface')
os.environ['TIMM_CACHE_DIR'] = str(PROJECT_DIR / '.cache' / 'timm')

import argparse
import yaml
import torch
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data import get_dataloader
from models import StudentModel, TeacherEnsemble
from evaluation import StudentTeacherComparator
from evaluation.comprehensive_pipeline import ComprehensiveEvaluationPipeline
from utils import load_student_model


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Comprehensive Model Evaluation with Student-Teacher Comparison'
    )
    
    parser.add_argument(
        '--student_checkpoint',
        type=str,
        required=True,
        help='Path to trained student model checkpoint'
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
        '--output_dir',
        type=str,
        default='evaluation_results',
        help='Directory to save evaluation results'
    )
    
    parser.add_argument(
        '--compare_teachers',
        action='store_true',
        help='Compare student with teacher models'
    )
    
    parser.add_argument(
        '--task_type',
        type=str,
        default='classification',
        choices=['classification', 'detection', 'segmentation'],
        help='Type of task to evaluate'
    )
    
    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main evaluation function"""
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    print(f"Loading configuration from: {args.config}")
    config = load_config(args.config)
    
    # Set device
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create data loader
    print("Creating validation data loader...")
    val_loader = get_dataloader(config, split='val')
    print(f"Validation samples: {len(val_loader.dataset)}\n")
    
    # Load student model
    print(f"Loading student model from: {args.student_checkpoint}")
    student = StudentModel(
        model_name=config['student']['model_name'],
        num_classes=config['dataset']['num_classes'],
        pretrained=False,
        dropout=config['student']['dropout']
    )
    student = load_student_model(student, args.student_checkpoint)
    student.to(device)
    student.eval()
    print("✓ Student model loaded\n")
    
    # Get class names
    class_names = [
        'ARISTOLOCHIA_INDICA', 'CATHARANTHUS_ROSEUS', 'CHAMAECOUSTUS_CUSPIDATUS',
        'CINNAMOMUM', 'COLEUS_AMBOINICUS', 'ELETTERIA_CARDAMOMUM',
        'ELEPHARIS_MADERAS_PATEUSIS', 'FICUS_AURICULATA', 'JUSTICIA_ADHATODA',
        'MIMOSA_PUDICA', 'MYRISTICA_FRAGRANS', 'ORTHOSIPHON_ARISTATUS',
        'PERSEA', 'PIPER_BETLE', 'PIPER_LONGUM', 'SYZYGIUM_AROMATICUM',
        'TERMINALIA_BELLIRICA'
    ]
    
    # Evaluate student model
    print("="*80)
    print("STUDENT MODEL EVALUATION")
    print("="*80 + "\n")
    
    student_pipeline = ComprehensiveEvaluationPipeline(
        model=student,
        num_classes=config['dataset']['num_classes'],
        class_names=class_names,
        device=device,
        task_type=args.task_type
    )
    
    student_metrics = student_pipeline.run_full_evaluation(
        val_loader,
        input_size=(1, 3, config['dataset']['image_size'], config['dataset']['image_size']),
        save_dir=output_dir / 'student'
    )
    
    # Compare with teachers if requested
    if args.compare_teachers:
        print("\n" + "="*80)
        print("STUDENT-TEACHER COMPARISON")
        print("="*80 + "\n")
        
        # Load teacher models
        print("Loading teacher models...")
        teacher_ensemble = TeacherEnsemble(
            num_classes=config['dataset']['num_classes'],
            device=device,
            config=config['teachers']
        )
        
        # Extract individual teachers
        teacher_models = {}
        if 'convnext' in teacher_ensemble.teachers:
            teacher_models['ConvNeXt-Small'] = teacher_ensemble.teachers['convnext']
        if 'swin_transformer' in teacher_ensemble.teachers:
            teacher_models['Swin-Tiny'] = teacher_ensemble.teachers['swin_transformer']
        
        print(f"✓ Loaded {len(teacher_models)} teacher models\n")
        
        # Create comparator
        comparator = StudentTeacherComparator(
            student_model=student,
            teacher_models=teacher_models,
            num_classes=config['dataset']['num_classes'],
            class_names=class_names,
            device=device
        )
        
        # Evaluate on validation set
        print("Evaluating student and teachers on validation set...")
        comparator.reset()
        
        from tqdm import tqdm
        for batch in tqdm(val_loader, desc='Computing predictions'):
            images = batch['image']
            labels = batch['label']
            comparator.update(images, labels)
        
        print("\nGenerating comparison report...")
        
        # Generate comparison report
        comparison_report = comparator.generate_comparison_report(
            input_size=(1, 3, config['dataset']['image_size'], config['dataset']['image_size']),
            save_path=str(output_dir / 'student_teacher_comparison.json')
        )
        
        # Print report
        print("\n" + comparison_report)
        
        # Save report to file
        report_path = output_dir / 'student_teacher_comparison_report.txt'
        with open(report_path, 'w') as f:
            f.write(comparison_report)
        print(f"\nComparison report saved to: {report_path}")
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETED!")
    print("="*80)
    print(f"\nAll results saved to: {output_dir}")
    
    # Print summary
    print("\n" + "="*80)
    print("EVALUATION SUMMARY")
    print("="*80)
    
    if args.task_type == 'classification':
        print(f"\nClassification Performance:")
        print(f"  Accuracy: {student_metrics['overall_accuracy']:.4f}")
        print(f"  Macro F1: {student_metrics['f1_macro']:.4f}")
        print(f"  ROC-AUC: {student_metrics.get('roc_auc_macro', 0):.4f}")
        print(f"  Calibration Error: {student_metrics.get('ece', 0):.4f}")
    
    print(f"\nEfficiency Metrics:")
    print(f"  Latency: {student_metrics['latency_mean_ms']:.2f} ms")
    print(f"  Throughput: {student_metrics.get('throughput_bs1_fps', 0):.2f} FPS")
    print(f"  Model Size: {student_metrics['model_size_mb']:.2f} MB")
    print(f"  Parameters: {student_metrics['total_parameters']:,}")
    print(f"  GFLOPs: {student_metrics.get('gflops', 0):.2f}")
    
    print("\n" + "="*80)


if __name__ == '__main__':
    main()
