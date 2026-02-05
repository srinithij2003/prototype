"""
Inference Efficiency Metrics
Measures latency, throughput, FLOPs, memory usage, and model size.
"""

import torch
import time
import numpy as np
from typing import Dict, Optional, Tuple
import json
import psutil
import os


class InferenceEfficiencyEvaluator:
    """
    Comprehensive inference efficiency evaluator.
    Measures latency, throughput, FLOPs, memory, and model size.
    """
    
    def __init__(self, model: torch.nn.Module, device: str = 'cuda'):
        """
        Args:
            model: PyTorch model to evaluate
            device: Device to run on ('cuda' or 'cpu')
        """
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    def measure_latency(self, input_size: Tuple[int, ...] = (1, 3, 224, 224),
                       iterations: int = 100, warmup: int = 10) -> Dict[str, float]:
        """
        Measure inference latency with statistical analysis.
        
        Args:
            input_size: Input tensor size
            iterations: Number of iterations for measurement
            warmup: Number of warmup iterations
            
        Returns:
            Dict with latency statistics (mean, std, min, max, median)
        """
        # Create dummy input
        dummy_input = torch.randn(input_size).to(self.device)
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                _ = self.model(dummy_input)
        
        # Synchronize if using CUDA
        if self.device == 'cuda':
            torch.cuda.synchronize()
        
        # Measure latency
        latencies = []
        
        with torch.no_grad():
            for _ in range(iterations):
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                
                start_time = time.perf_counter()
                _ = self.model(dummy_input)
                
                if self.device == 'cuda':
                    torch.cuda.synchronize()
                
                end_time = time.perf_counter()
                latencies.append((end_time - start_time) * 1000)  # Convert to ms
        
        latencies = np.array(latencies)
        
        return {
            'latency_mean_ms': float(np.mean(latencies)),
            'latency_std_ms': float(np.std(latencies)),
            'latency_min_ms': float(np.min(latencies)),
            'latency_max_ms': float(np.max(latencies)),
            'latency_median_ms': float(np.median(latencies)),
            'latency_p95_ms': float(np.percentile(latencies, 95)),
            'latency_p99_ms': float(np.percentile(latencies, 99)),
        }
    
    def measure_throughput(self, input_size: Tuple[int, ...] = (1, 3, 224, 224),
                          batch_sizes: Optional[list] = None,
                          duration: float = 5.0) -> Dict[str, float]:
        """
        Measure throughput (samples/second) for different batch sizes.
        
        Args:
            input_size: Input tensor size (without batch dimension)
            batch_sizes: List of batch sizes to test
            duration: Duration to run each test (seconds)
            
        Returns:
            Dict with throughput for each batch size
        """
        if batch_sizes is None:
            batch_sizes = [1, 2, 4, 8, 16, 32]
        
        results = {}
        
        for batch_size in batch_sizes:
            # Create input
            input_tensor = torch.randn(batch_size, *input_size[1:]).to(self.device)
            
            # Warmup
            with torch.no_grad():
                for _ in range(10):
                    _ = self.model(input_tensor)
            
            if self.device == 'cuda':
                torch.cuda.synchronize()
            
            # Measure throughput
            num_iterations = 0
            start_time = time.perf_counter()
            
            with torch.no_grad():
                while (time.perf_counter() - start_time) < duration:
                    _ = self.model(input_tensor)
                    num_iterations += 1
                    
                    if self.device == 'cuda':
                        torch.cuda.synchronize()
            
            elapsed_time = time.perf_counter() - start_time
            throughput = (num_iterations * batch_size) / elapsed_time
            
            results[f'throughput_bs{batch_size}_fps'] = throughput
        
        return results
    
    def measure_memory_usage(self, input_size: Tuple[int, ...] = (1, 3, 224, 224)) -> Dict[str, float]:
        """
        Measure GPU/CPU memory usage.
        
        Args:
            input_size: Input tensor size
            
        Returns:
            Dict with memory usage statistics
        """
        results = {}
        
        if self.device == 'cuda':
            # Reset peak memory stats
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
            
            # Measure memory before inference
            mem_before = torch.cuda.memory_allocated() / 1024**2  # MB
            
            # Run inference
            dummy_input = torch.randn(input_size).to(self.device)
            with torch.no_grad():
                _ = self.model(dummy_input)
            
            # Measure memory after inference
            mem_after = torch.cuda.memory_allocated() / 1024**2  # MB
            mem_peak = torch.cuda.max_memory_allocated() / 1024**2  # MB
            
            results['gpu_memory_allocated_mb'] = mem_after
            results['gpu_memory_peak_mb'] = mem_peak
            results['gpu_memory_inference_mb'] = mem_after - mem_before
        
        else:
            # CPU memory
            process = psutil.Process(os.getpid())
            mem_before = process.memory_info().rss / 1024**2  # MB
            
            # Run inference
            dummy_input = torch.randn(input_size)
            with torch.no_grad():
                _ = self.model(dummy_input)
            
            mem_after = process.memory_info().rss / 1024**2  # MB
            
            results['cpu_memory_mb'] = mem_after
            results['cpu_memory_inference_mb'] = mem_after - mem_before
        
        return results
    
    def count_parameters(self) -> Dict[str, int]:
        """
        Count model parameters.
        
        Returns:
            Dict with parameter counts
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'non_trainable_parameters': total_params - trainable_params,
        }
    
    def compute_model_size(self) -> Dict[str, float]:
        """
        Compute model size in MB.
        
        Returns:
            Dict with model size metrics
        """
        # Parameter size
        param_size = 0
        for param in self.model.parameters():
            param_size += param.nelement() * param.element_size()
        
        # Buffer size
        buffer_size = 0
        for buffer in self.model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        total_size_mb = (param_size + buffer_size) / 1024**2
        
        return {
            'model_size_mb': total_size_mb,
            'parameters_size_mb': param_size / 1024**2,
            'buffers_size_mb': buffer_size / 1024**2,
        }
    
    def compute_flops(self, input_size: Tuple[int, ...] = (1, 3, 224, 224)) -> Dict[str, float]:
        """
        Compute FLOPs (Floating Point Operations).
        Requires thop or fvcore library.
        
        Args:
            input_size: Input tensor size
            
        Returns:
            Dict with FLOPs metrics
        """
        try:
            from thop import profile, clever_format
            
            dummy_input = torch.randn(input_size).to(self.device)
            flops, params = profile(self.model, inputs=(dummy_input,), verbose=False)
            
            # Convert to human-readable format
            flops_str, params_str = clever_format([flops, params], "%.3f")
            
            return {
                'flops': flops,
                'flops_human': flops_str,
                'gflops': flops / 1e9,
                'mflops': flops / 1e6,
            }
        
        except ImportError:
            return {
                'flops': 0,
                'error': 'thop library not installed. Install with: pip install thop'
            }
    
    def compute_mac(self, input_size: Tuple[int, ...] = (1, 3, 224, 224)) -> Dict[str, float]:
        """
        Compute MACs (Multiply-Accumulate Operations).
        
        Args:
            input_size: Input tensor size
            
        Returns:
            Dict with MACs metrics
        """
        try:
            from thop import profile
            
            dummy_input = torch.randn(input_size).to(self.device)
            macs, _ = profile(self.model, inputs=(dummy_input,), verbose=False)
            
            return {
                'macs': macs,
                'gmacs': macs / 1e9,
                'mmacs': macs / 1e6,
            }
        
        except ImportError:
            return {
                'macs': 0,
                'error': 'thop library not installed'
            }
    
    def compute_all_metrics(self, input_size: Tuple[int, ...] = (1, 3, 224, 224),
                           latency_iterations: int = 100) -> Dict[str, float]:
        """
        Compute all efficiency metrics.
        
        Args:
            input_size: Input tensor size
            latency_iterations: Number of iterations for latency measurement
            
        Returns:
            Dict with all efficiency metrics
        """
        metrics = {}
        
        print("Computing latency metrics...")
        metrics.update(self.measure_latency(input_size, latency_iterations))
        
        print("Computing throughput metrics...")
        metrics.update(self.measure_throughput(input_size))
        
        print("Computing memory usage...")
        metrics.update(self.measure_memory_usage(input_size))
        
        print("Counting parameters...")
        metrics.update(self.count_parameters())
        
        print("Computing model size...")
        metrics.update(self.compute_model_size())
        
        print("Computing FLOPs...")
        metrics.update(self.compute_flops(input_size))
        
        print("Computing MACs...")
        metrics.update(self.compute_mac(input_size))
        
        return metrics
    
    def generate_report(self, input_size: Tuple[int, ...] = (1, 3, 224, 224),
                       save_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive efficiency report.
        
        Args:
            input_size: Input tensor size
            save_path: Optional path to save report as JSON
            
        Returns:
            Report as string
        """
        metrics = self.compute_all_metrics(input_size)
        
        report = "="*60 + "\n"
        report += "INFERENCE EFFICIENCY EVALUATION REPORT\n"
        report += "="*60 + "\n\n"
        
        report += "Model Size:\n"
        report += f"  Total Size: {metrics['model_size_mb']:.2f} MB\n"
        report += f"  Parameters: {metrics['total_parameters']:,}\n"
        report += f"  Trainable: {metrics['trainable_parameters']:,}\n\n"
        
        report += "Computational Complexity:\n"
        report += f"  FLOPs: {metrics.get('flops_human', 'N/A')}\n"
        report += f"  GFLOPs: {metrics.get('gflops', 0):.2f}\n"
        report += f"  MACs: {metrics.get('gmacs', 0):.2f} G\n\n"
        
        report += "Latency (ms):\n"
        report += f"  Mean: {metrics['latency_mean_ms']:.2f}\n"
        report += f"  Std: {metrics['latency_std_ms']:.2f}\n"
        report += f"  Min: {metrics['latency_min_ms']:.2f}\n"
        report += f"  Max: {metrics['latency_max_ms']:.2f}\n"
        report += f"  Median: {metrics['latency_median_ms']:.2f}\n"
        report += f"  P95: {metrics['latency_p95_ms']:.2f}\n"
        report += f"  P99: {metrics['latency_p99_ms']:.2f}\n\n"
        
        report += "Throughput (FPS):\n"
        for key, value in metrics.items():
            if 'throughput' in key:
                batch_size = key.split('_')[1].replace('bs', '')
                report += f"  Batch Size {batch_size}: {value:.2f}\n"
        
        report += "\nMemory Usage:\n"
        if 'gpu_memory_allocated_mb' in metrics:
            report += f"  GPU Allocated: {metrics['gpu_memory_allocated_mb']:.2f} MB\n"
            report += f"  GPU Peak: {metrics['gpu_memory_peak_mb']:.2f} MB\n"
            report += f"  GPU Inference: {metrics['gpu_memory_inference_mb']:.2f} MB\n"
        else:
            report += f"  CPU Memory: {metrics.get('cpu_memory_mb', 0):.2f} MB\n"
        
        # Save to file if requested
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"\nMetrics saved to: {save_path}")
        
        return report
