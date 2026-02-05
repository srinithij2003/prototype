"""
Validation utilities for the trained model.
"""

import torch
from tqdm import tqdm
from utils import MetricsTracker, measure_latency, count_parameters, model_size_mb


class ModelValidator:
    """
    Validator for evaluating trained student models.
    """
    
    def __init__(self, model, device='cuda'):
        """
        Args:
            model: Student model to validate
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    @torch.no_grad()
    def validate(self, val_loader):
        """
        Validate model on validation set.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Dict of validation metrics
        """
        metrics_tracker = MetricsTracker()
        
        pbar = tqdm(val_loader, desc='Validating')
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            
            # Compute loss
            loss = torch.nn.CrossEntropyLoss()(outputs, labels)
            
            # Update metrics
            metrics_tracker.update(outputs, labels, loss)
            
            # Update progress bar
            pbar.set_postfix({
                'acc': f'{metrics_tracker.metrics["accuracy"].avg:.2f}%',
                'top5': f'{metrics_tracker.metrics["top5_accuracy"].avg:.2f}%'
            })
        
        return metrics_tracker.get_metrics()
    
    def benchmark_latency(self, input_size=(1, 3, 224, 224), iterations=100):
        """
        Benchmark model inference latency.
        
        Args:
            input_size: Input tensor size
            iterations: Number of iterations
            
        Returns:
            Average latency in milliseconds
        """
        latency = measure_latency(
            self.model,
            input_size=input_size,
            device=self.device,
            iterations=iterations
        )
        
        return latency
    
    def get_model_stats(self):
        """
        Get model statistics.
        
        Returns:
            Dict of model statistics
        """
        total_params, trainable_params = count_parameters(self.model)
        size_mb = model_size_mb(self.model)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': size_mb
        }
    
    def comprehensive_evaluation(self, val_loader, input_size=(1, 3, 224, 224)):
        """
        Perform comprehensive evaluation.
        
        Args:
            val_loader: Validation data loader
            input_size: Input size for latency benchmarking
            
        Returns:
            Dict of all evaluation metrics
        """
        print("=" * 60)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("=" * 60)
        
        # Validation metrics
        print("\n1. Validation Metrics:")
        val_metrics = self.validate(val_loader)
        for key, value in val_metrics.items():
            print(f"   {key}: {value:.4f}")
        
        # Model statistics
        print("\n2. Model Statistics:")
        stats = self.get_model_stats()
        print(f"   Total Parameters: {stats['total_parameters']:,}")
        print(f"   Trainable Parameters: {stats['trainable_parameters']:,}")
        print(f"   Model Size: {stats['model_size_mb']:.2f} MB")
        
        # Latency benchmarking
        print("\n3. Latency Benchmarking:")
        latency = self.benchmark_latency(input_size=input_size)
        print(f"   Average Latency: {latency:.2f} ms")
        print(f"   Throughput: {1000/latency:.2f} FPS")
        
        print("=" * 60)
        
        return {
            **val_metrics,
            **stats,
            'latency_ms': latency,
            'throughput_fps': 1000/latency
        }
