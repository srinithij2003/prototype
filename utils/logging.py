"""
Utility functions for logging and experiment tracking.
"""

import os
import logging
from pathlib import Path
from datetime import datetime
import json


class Logger:
    """
    Logger for training experiments with console and file output.
    """
    
    def __init__(self, log_dir='logs', experiment_name=None):
        """
        Args:
            log_dir: Directory to save logs
            experiment_name: Name of the experiment
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create experiment name with timestamp
        if experiment_name is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            experiment_name = f'experiment_{timestamp}'
        
        self.experiment_name = experiment_name
        self.log_file = self.log_dir / f'{experiment_name}.log'
        
        # Set up logger
        self.logger = logging.getLogger(experiment_name)
        self.logger.setLevel(logging.INFO)
        
        # File handler
        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Add handlers
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        # Metrics history
        self.metrics_history = {
            'train': [],
            'val': []
        }
    
    def info(self, message):
        """Log info message"""
        self.logger.info(message)
    
    def warning(self, message):
        """Log warning message"""
        self.logger.warning(message)
    
    def error(self, message):
        """Log error message"""
        self.logger.error(message)
    
    def log_metrics(self, epoch, metrics, split='train'):
        """
        Log metrics for an epoch.
        
        Args:
            epoch: Epoch number
            metrics: Dict of metrics
            split: 'train' or 'val'
        """
        metrics_with_epoch = {'epoch': epoch, **metrics}
        self.metrics_history[split].append(metrics_with_epoch)
        
        # Log to console
        metrics_str = ', '.join([f'{k}: {v:.4f}' if isinstance(v, float) else f'{k}: {v}' 
                                for k, v in metrics.items()])
        self.info(f'Epoch {epoch} [{split}] - {metrics_str}')
    
    def save_metrics(self):
        """Save metrics history to JSON file"""
        metrics_file = self.log_dir / f'{self.experiment_name}_metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
    
    def get_best_metric(self, metric_name='val_accuracy'):
        """
        Get the best value of a metric.
        
        Args:
            metric_name: Name of the metric
            
        Returns:
            Best metric value and epoch
        """
        split = 'val' if 'val' in metric_name else 'train'
        metric_key = metric_name.replace('val_', '').replace('train_', '')
        
        if not self.metrics_history[split]:
            return None, None
        
        best_epoch = max(self.metrics_history[split], 
                        key=lambda x: x.get(metric_key, 0))
        
        return best_epoch.get(metric_key), best_epoch['epoch']


class TensorBoardLogger:
    """
    TensorBoard logger for visualization.
    """
    
    def __init__(self, log_dir='logs', experiment_name=None):
        """
        Args:
            log_dir: Directory to save logs
            experiment_name: Name of the experiment
        """
        try:
            from torch.utils.tensorboard import SummaryWriter
            
            self.log_dir = Path(log_dir) / 'tensorboard'
            self.log_dir.mkdir(parents=True, exist_ok=True)
            
            if experiment_name is None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                experiment_name = f'experiment_{timestamp}'
            
            self.writer = SummaryWriter(self.log_dir / experiment_name)
            self.enabled = True
        except ImportError:
            print("TensorBoard not available. Skipping TensorBoard logging.")
            self.enabled = False
    
    def log_scalar(self, tag, value, step):
        """Log a scalar value"""
        if self.enabled:
            self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag, tag_scalar_dict, step):
        """Log multiple scalars"""
        if self.enabled:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_metrics(self, metrics, step):
        """
        Log a dictionary of metrics.
        
        Args:
            metrics: Dictionary of metric names and values
            step: Global step (epoch or iteration)
        """
        if self.enabled:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(key, value, step)
    
    def close(self):
        """Close the writer"""
        if self.enabled:
            self.writer.close()
