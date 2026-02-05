"""
Comprehensive Evaluation Pipeline
Unified interface for all evaluation metrics.
"""

import torch
from torch.utils.data import DataLoader
from typing import Dict, Optional, List
from tqdm import tqdm
import json
from pathlib import Path

from evaluation import (
    ClassificationEvaluator,
    SegmentationEvaluator,
    DetectionEvaluator,
    InferenceEfficiencyEvaluator,
    StudentTeacherComparator
)


class ComprehensiveEvaluationPipeline:
    """
    Unified evaluation pipeline for all tasks and metrics.
    """
    
    def __init__(self, model: torch.nn.Module, num_classes: int,
                 class_names: Optional[list] = None, device: str = 'cuda',
                 task_type: str = 'classification'):
        """
        Args:
            model: Model to evaluate
            num_classes: Number of classes
            class_names: Optional list of class names
            device: Device to run on
            task_type: Type of task ('classification', 'detection', 'segmentation')
        """
        self.model = model
        self.num_classes = num_classes
        self.class_names = class_names
        self.device = device
        self.task_type = task_type
        
        self.model.to(device)
        self.model.eval()
        
        # Initialize evaluators based on task type
        if task_type == 'classification':
            self.evaluator = ClassificationEvaluator(num_classes, class_names)
        elif task_type == 'segmentation':
            self.evaluator = SegmentationEvaluator(num_classes, class_names)
        elif task_type == 'detection':
            self.evaluator = DetectionEvaluator(num_classes, class_names)
        else:
            raise ValueError(f"Unknown task type: {task_type}")
        
        # Efficiency evaluator
        self.efficiency_evaluator = InferenceEfficiencyEvaluator(model, device)
    
    @torch.no_grad()
    def evaluate_classification(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate classification model.
        
        Args:
            dataloader: DataLoader for evaluation
            
        Returns:
            Dict with all classification metrics
        """
        self.evaluator.reset()
        
        pbar = tqdm(dataloader, desc='Evaluating Classification')
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Forward pass
            logits = self.model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            # Update evaluator
            self.evaluator.update(preds, labels, probs)
            
            # Update progress bar
            current_acc = self.evaluator.compute_accuracy()['overall_accuracy']
            pbar.set_postfix({'accuracy': f'{current_acc:.4f}'})
        
        # Compute all metrics
        metrics = self.evaluator.compute_all_metrics()
        
        return metrics
    
    @torch.no_grad()
    def evaluate_segmentation(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate segmentation model.
        
        Args:
            dataloader: DataLoader for evaluation
            
        Returns:
            Dict with all segmentation metrics
        """
        self.evaluator.reset()
        
        pbar = tqdm(dataloader, desc='Evaluating Segmentation')
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward pass
            predictions = self.model(images)
            
            # Update evaluator
            self.evaluator.update(predictions, masks)
            
            # Update progress bar
            current_iou = self.evaluator.compute_iou()['mean_iou']
            pbar.set_postfix({'mean_iou': f'{current_iou:.4f}'})
        
        # Compute all metrics
        metrics = self.evaluator.compute_all_metrics()
        
        return metrics
    
    @torch.no_grad()
    def evaluate_detection(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate detection model.
        
        Args:
            dataloader: DataLoader for evaluation
            
        Returns:
            Dict with all detection metrics
        """
        self.evaluator.reset()
        
        pbar = tqdm(dataloader, desc='Evaluating Detection')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            
            # Forward pass (model should return predictions)
            outputs = self.model(images)
            
            # Extract predictions and ground truths
            pred_boxes = outputs['boxes']
            pred_scores = outputs['scores']
            pred_labels = outputs['labels']
            
            gt_boxes = batch['boxes']
            gt_labels = batch['labels']
            
            # Update evaluator
            self.evaluator.update(
                pred_boxes, pred_scores, pred_labels,
                gt_boxes, gt_labels
            )
        
        # Compute all metrics
        metrics = self.evaluator.compute_all_metrics()
        
        return metrics
    
    def evaluate_efficiency(self, input_size: tuple = (1, 3, 224, 224)) -> Dict[str, float]:
        """
        Evaluate inference efficiency.
        
        Args:
            input_size: Input tensor size
            
        Returns:
            Dict with all efficiency metrics
        """
        return self.efficiency_evaluator.compute_all_metrics(input_size)
    
    def run_full_evaluation(self, dataloader: DataLoader,
                           input_size: tuple = (1, 3, 224, 224),
                           save_dir: Optional[str] = None) -> Dict[str, float]:
        """
        Run complete evaluation pipeline.
        
        Args:
            dataloader: DataLoader for evaluation
            input_size: Input size for efficiency metrics
            save_dir: Optional directory to save results
            
        Returns:
            Dict with all metrics
        """
        print("\n" + "="*80)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("="*80 + "\n")
        
        all_metrics = {}
        
        # Task-specific evaluation
        print(f"1. {self.task_type.upper()} EVALUATION")
        print("-"*80)
        
        if self.task_type == 'classification':
            task_metrics = self.evaluate_classification(dataloader)
        elif self.task_type == 'segmentation':
            task_metrics = self.evaluate_segmentation(dataloader)
        elif self.task_type == 'detection':
            task_metrics = self.evaluate_detection(dataloader)
        
        all_metrics.update(task_metrics)
        
        # Print key metrics
        if self.task_type == 'classification':
            print(f"  Accuracy: {task_metrics['overall_accuracy']:.4f}")
            print(f"  Macro F1: {task_metrics['f1_macro']:.4f}")
            print(f"  ROC-AUC: {task_metrics.get('roc_auc_macro', 0):.4f}")
            print(f"  Calibration Error (ECE): {task_metrics.get('ece', 0):.4f}")
        elif self.task_type == 'segmentation':
            print(f"  Mean IoU: {task_metrics['mean_iou']:.4f}")
            print(f"  Mean Dice: {task_metrics['mean_dice']:.4f}")
            print(f"  Pixel Accuracy: {task_metrics['pixel_accuracy']:.4f}")
        elif self.task_type == 'detection':
            print(f"  mAP (COCO): {task_metrics['mAP_coco']:.4f}")
            print(f"  mAP@0.5: {task_metrics['mAP@0.5']:.4f}")
            print(f"  Precision: {task_metrics['precision']:.4f}")
            print(f"  Recall: {task_metrics['recall']:.4f}")
        
        # Efficiency evaluation
        print(f"\n2. EFFICIENCY EVALUATION")
        print("-"*80)
        
        efficiency_metrics = self.evaluate_efficiency(input_size)
        all_metrics.update(efficiency_metrics)
        
        print(f"  Latency (mean): {efficiency_metrics['latency_mean_ms']:.2f} ms")
        print(f"  Throughput (BS=1): {efficiency_metrics.get('throughput_bs1_fps', 0):.2f} FPS")
        print(f"  Model Size: {efficiency_metrics['model_size_mb']:.2f} MB")
        print(f"  Parameters: {efficiency_metrics['total_parameters']:,}")
        print(f"  GFLOPs: {efficiency_metrics.get('gflops', 0):.2f}")
        
        print("\n" + "="*80)
        
        # Save results
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # Save metrics as JSON
            metrics_path = save_dir / 'evaluation_metrics.json'
            with open(metrics_path, 'w') as f:
                json.dump(all_metrics, f, indent=2)
            print(f"\nMetrics saved to: {metrics_path}")
            
            # Generate and save reports
            if self.task_type == 'classification':
                report_path = save_dir / 'classification_report.txt'
                report = self.evaluator.generate_report(str(save_dir / 'classification_metrics.json'))
                with open(report_path, 'w') as f:
                    f.write(report)
                print(f"Classification report saved to: {report_path}")
                
                # Save confusion matrix
                self.evaluator.plot_confusion_matrix(
                    str(save_dir / 'confusion_matrix.png'),
                    normalize=True
                )
                
                # Save ROC and PR curves
                self.evaluator.plot_roc_curve(str(save_dir / 'roc_curve.png'))
                self.evaluator.plot_pr_curve(str(save_dir / 'pr_curve.png'))
            
            elif self.task_type == 'segmentation':
                report_path = save_dir / 'segmentation_report.txt'
                report = self.evaluator.generate_report(str(save_dir / 'segmentation_metrics.json'))
                with open(report_path, 'w') as f:
                    f.write(report)
                print(f"Segmentation report saved to: {report_path}")
            
            elif self.task_type == 'detection':
                report_path = save_dir / 'detection_report.txt'
                report = self.evaluator.generate_report(str(save_dir / 'detection_metrics.json'))
                with open(report_path, 'w') as f:
                    f.write(report)
                print(f"Detection report saved to: {report_path}")
            
            # Save efficiency report
            efficiency_report_path = save_dir / 'efficiency_report.txt'
            efficiency_report = self.efficiency_evaluator.generate_report(
                input_size,
                str(save_dir / 'efficiency_metrics.json')
            )
            with open(efficiency_report_path, 'w') as f:
                f.write(efficiency_report)
            print(f"Efficiency report saved to: {efficiency_report_path}")
        
        return all_metrics
