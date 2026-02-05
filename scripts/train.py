"""
Main training script for multi-teacher knowledge distillation.

Usage:
    python scripts/train.py --config config/default_config.yaml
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
from training import DistillationTrainer
from utils import count_parameters, model_size_mb


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Multi-Teacher Knowledge Distillation Training')
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/default_config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to train on'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of epochs (overrides config)'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=None,
        help='Batch size (overrides config)'
    )
    
    parser.add_argument(
        '--lr',
        type=float,
        default=None,
        help='Learning rate (overrides config)'
    )
    
    return parser.parse_args()


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """Main training function"""
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    print(f"Loading configuration from: {args.config}")
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.lr is not None:
        config['training']['learning_rate'] = args.lr
    
    # Set device
    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader = get_dataloader(config, split='train')
    val_loader = get_dataloader(config, split='val')
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Batch size: {config['training']['batch_size']}")
    print(f"Number of classes: {config['dataset']['num_classes']}")
    
    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = DistillationTrainer(config, device=device)
    
    # Print model information
    print("\n" + "="*60)
    print("STUDENT MODEL INFORMATION")
    print("="*60)
    total_params, trainable_params = count_parameters(trainer.student)
    size_mb = model_size_mb(trainer.student)
    print(f"Model: {config['student']['model_name']}")
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Model Size: {size_mb:.2f} MB")
    print("="*60)
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        checkpoint = trainer.checkpoint_manager.load_checkpoint(
            args.resume,
            trainer.student,
            trainer.optimizer
        )
        trainer.current_epoch = checkpoint['epoch']
        trainer.best_val_acc = checkpoint.get('best_val_acc', 0.0)
    
    # Start training
    print("\nStarting training...")
    print(f"Epochs: {config['training']['epochs']}")
    print(f"Learning Rate: {config['training']['learning_rate']}")
    print(f"Mixed Precision: {config['training']['use_amp']}")
    print(f"Early Stopping: {config['training']['early_stopping']['enabled']}")
    print()
    
    try:
        trainer.train(train_loader, val_loader)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
        print(f"Best validation accuracy so far: {trainer.best_val_acc:.2f}%")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
    
    print("\nTraining script completed!")


if __name__ == '__main__':
    main()
