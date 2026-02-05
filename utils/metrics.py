"""
Evaluation metrics for knowledge distillation.
"""

import torch
import time
import numpy as np


def accuracy(output, target, topk=(1,)):
    """
    Compute top-k accuracy.
    
    Args:
        output: Model predictions [B, num_classes]
        target: Ground truth labels [B]
        topk: Tuple of k values
        
    Returns:
        List of top-k accuracies
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        
        return res


class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def measure_latency(model, input_size=(1, 3, 224, 224), device='cuda', iterations=100):
    """
    Measure model inference latency.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size
        device: Device to run on
        iterations: Number of iterations for averaging
        
    Returns:
        Average latency in milliseconds
    """
    model.eval()
    model.to(device)
    
    # Dummy input
    dummy_input = torch.randn(input_size).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    
    # Measure
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(dummy_input)
    
    torch.cuda.synchronize() if device == 'cuda' else None
    end_time = time.time()
    
    avg_latency = (end_time - start_time) / iterations * 1000  # Convert to ms
    
    return avg_latency


def count_parameters(model):
    """
    Count the number of parameters in a model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Total parameters, trainable parameters
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return total_params, trainable_params


def compute_flops(model, input_size=(1, 3, 224, 224)):
    """
    Compute FLOPs for a model.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size
        
    Returns:
        FLOPs count
    """
    try:
        from thop import profile
        
        dummy_input = torch.randn(input_size)
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        
        return flops
    except ImportError:
        print("thop not installed. Cannot compute FLOPs.")
        return None


def model_size_mb(model):
    """
    Compute model size in MB.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    
    return size_mb


class MetricsTracker:
    """
    Track and compute various metrics during training.
    """
    
    def __init__(self):
        self.metrics = {
            'loss': AverageMeter(),
            'accuracy': AverageMeter(),
            'top5_accuracy': AverageMeter(),
        }
    
    def update(self, outputs, targets, loss):
        """
        Update metrics with batch results.
        
        Args:
            outputs: Model predictions
            targets: Ground truth labels
            loss: Loss value
        """
        batch_size = targets.size(0)
        
        # Update loss
        self.metrics['loss'].update(loss.item(), batch_size)
        
        # Compute accuracies
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
        self.metrics['accuracy'].update(acc1.item(), batch_size)
        self.metrics['top5_accuracy'].update(acc5.item(), batch_size)
    
    def get_metrics(self):
        """Get current average metrics"""
        return {
            'loss': self.metrics['loss'].avg,
            'accuracy': self.metrics['accuracy'].avg,
            'top5_accuracy': self.metrics['top5_accuracy'].avg,
        }
    
    def reset(self):
        """Reset all metrics"""
        for meter in self.metrics.values():
            meter.reset()
