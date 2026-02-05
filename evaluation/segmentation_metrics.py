"""
Segmentation Metrics Evaluation
Implements IoU (Intersection over Union) and Dice Score metrics.
"""

import torch
import numpy as np
from typing import Dict, Optional, List
import json


class SegmentationEvaluator:
    """
    Comprehensive segmentation metrics evaluator.
    Computes IoU, Dice score, and related metrics.
    """
    
    def __init__(self, num_classes: int, class_names: Optional[list] = None,
                 ignore_index: int = -1):
        """
        Args:
            num_classes: Number of segmentation classes
            class_names: Optional list of class names
            ignore_index: Index to ignore in computation
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.ignore_index = ignore_index
        
        # Confusion matrix for IoU computation
        self.confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
        
        # Storage for batch-wise metrics
        self.iou_scores = []
        self.dice_scores = []
    
    def reset(self):
        """Reset accumulated metrics"""
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.iou_scores = []
        self.dice_scores = []
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        Update with batch predictions.
        
        Args:
            predictions: Predicted segmentation masks [B, H, W] or [B, C, H, W]
            targets: Ground truth masks [B, H, W]
        """
        # Handle multi-channel predictions
        if predictions.dim() == 4:
            predictions = torch.argmax(predictions, dim=1)
        
        predictions = predictions.cpu().numpy().flatten()
        targets = targets.cpu().numpy().flatten()
        
        # Remove ignore index
        mask = (targets != self.ignore_index)
        predictions = predictions[mask]
        targets = targets[mask]
        
        # Update confusion matrix
        for t, p in zip(targets, predictions):
            if 0 <= t < self.num_classes and 0 <= p < self.num_classes:
                self.confusion_matrix[t, p] += 1
    
    def compute_iou(self, per_class: bool = True) -> Dict[str, float]:
        """
        Compute Intersection over Union (IoU).
        
        Args:
            per_class: Whether to compute per-class IoU
            
        Returns:
            Dict with IoU metrics
        """
        # Intersection: diagonal elements
        intersection = np.diag(self.confusion_matrix)
        
        # Union: sum of row + sum of column - intersection
        union = (self.confusion_matrix.sum(axis=1) + 
                self.confusion_matrix.sum(axis=0) - 
                intersection)
        
        # Compute IoU per class
        iou_per_class = np.zeros(self.num_classes)
        for i in range(self.num_classes):
            if union[i] > 0:
                iou_per_class[i] = intersection[i] / union[i]
            else:
                iou_per_class[i] = 0.0
        
        results = {
            'mean_iou': np.mean(iou_per_class),
            'mean_iou_nonzero': np.mean(iou_per_class[iou_per_class > 0]) if np.any(iou_per_class > 0) else 0.0,
        }
        
        if per_class:
            for i, class_name in enumerate(self.class_names):
                results[f'iou_{class_name}'] = iou_per_class[i]
        
        return results
    
    def compute_dice(self, per_class: bool = True) -> Dict[str, float]:
        """
        Compute Dice Score (F1 score for segmentation).
        
        Args:
            per_class: Whether to compute per-class Dice
            
        Returns:
            Dict with Dice scores
        """
        # Intersection: diagonal elements
        intersection = np.diag(self.confusion_matrix)
        
        # Dice = 2 * intersection / (pred + target)
        dice_denominator = (self.confusion_matrix.sum(axis=1) + 
                           self.confusion_matrix.sum(axis=0))
        
        # Compute Dice per class
        dice_per_class = np.zeros(self.num_classes)
        for i in range(self.num_classes):
            if dice_denominator[i] > 0:
                dice_per_class[i] = 2 * intersection[i] / dice_denominator[i]
            else:
                dice_per_class[i] = 0.0
        
        results = {
            'mean_dice': np.mean(dice_per_class),
            'mean_dice_nonzero': np.mean(dice_per_class[dice_per_class > 0]) if np.any(dice_per_class > 0) else 0.0,
        }
        
        if per_class:
            for i, class_name in enumerate(self.class_names):
                results[f'dice_{class_name}'] = dice_per_class[i]
        
        return results
    
    def compute_pixel_accuracy(self) -> Dict[str, float]:
        """
        Compute pixel-wise accuracy.
        
        Returns:
            Dict with accuracy metrics
        """
        # Overall pixel accuracy
        correct = np.diag(self.confusion_matrix).sum()
        total = self.confusion_matrix.sum()
        
        pixel_acc = correct / total if total > 0 else 0.0
        
        # Per-class pixel accuracy
        per_class_acc = np.zeros(self.num_classes)
        for i in range(self.num_classes):
            class_total = self.confusion_matrix[i, :].sum()
            if class_total > 0:
                per_class_acc[i] = self.confusion_matrix[i, i] / class_total
            else:
                per_class_acc[i] = 0.0
        
        results = {
            'pixel_accuracy': pixel_acc,
            'mean_class_accuracy': np.mean(per_class_acc),
        }
        
        for i, class_name in enumerate(self.class_names):
            results[f'pixel_acc_{class_name}'] = per_class_acc[i]
        
        return results
    
    def compute_precision_recall(self) -> Dict[str, float]:
        """
        Compute precision and recall for segmentation.
        
        Returns:
            Dict with precision and recall metrics
        """
        precision_per_class = np.zeros(self.num_classes)
        recall_per_class = np.zeros(self.num_classes)
        
        for i in range(self.num_classes):
            # Precision: TP / (TP + FP)
            tp = self.confusion_matrix[i, i]
            fp = self.confusion_matrix[:, i].sum() - tp
            
            if (tp + fp) > 0:
                precision_per_class[i] = tp / (tp + fp)
            else:
                precision_per_class[i] = 0.0
            
            # Recall: TP / (TP + FN)
            fn = self.confusion_matrix[i, :].sum() - tp
            
            if (tp + fn) > 0:
                recall_per_class[i] = tp / (tp + fn)
            else:
                recall_per_class[i] = 0.0
        
        results = {
            'mean_precision': np.mean(precision_per_class),
            'mean_recall': np.mean(recall_per_class),
        }
        
        for i, class_name in enumerate(self.class_names):
            results[f'precision_{class_name}'] = precision_per_class[i]
            results[f'recall_{class_name}'] = recall_per_class[i]
        
        return results
    
    def compute_boundary_iou(self, predictions: torch.Tensor, 
                            targets: torch.Tensor, 
                            dilation: int = 1) -> float:
        """
        Compute boundary IoU (more sensitive to boundary accuracy).
        
        Args:
            predictions: Predicted masks [B, H, W]
            targets: Ground truth masks [B, H, W]
            dilation: Dilation factor for boundary extraction
            
        Returns:
            Boundary IoU score
        """
        import cv2
        
        predictions = predictions.cpu().numpy()
        targets = targets.cpu().numpy()
        
        boundary_ious = []
        
        for pred, target in zip(predictions, targets):
            # Extract boundaries using morphological operations
            kernel = np.ones((dilation*2+1, dilation*2+1), np.uint8)
            
            pred_dilated = cv2.dilate(pred.astype(np.uint8), kernel, iterations=1)
            pred_boundary = pred_dilated - pred
            
            target_dilated = cv2.dilate(target.astype(np.uint8), kernel, iterations=1)
            target_boundary = target_dilated - target
            
            # Compute IoU on boundaries
            intersection = np.logical_and(pred_boundary, target_boundary).sum()
            union = np.logical_or(pred_boundary, target_boundary).sum()
            
            if union > 0:
                boundary_ious.append(intersection / union)
        
        return np.mean(boundary_ious) if boundary_ious else 0.0
    
    def compute_all_metrics(self) -> Dict[str, float]:
        """
        Compute all segmentation metrics.
        
        Returns:
            Dict with all metrics
        """
        metrics = {}
        
        # IoU metrics
        metrics.update(self.compute_iou())
        
        # Dice scores
        metrics.update(self.compute_dice())
        
        # Pixel accuracy
        metrics.update(self.compute_pixel_accuracy())
        
        # Precision and recall
        metrics.update(self.compute_precision_recall())
        
        return metrics
    
    def generate_report(self, save_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive segmentation report.
        
        Args:
            save_path: Optional path to save report as JSON
            
        Returns:
            Report as string
        """
        metrics = self.compute_all_metrics()
        
        report = "="*60 + "\n"
        report += "SEGMENTATION EVALUATION REPORT\n"
        report += "="*60 + "\n\n"
        
        report += "Overall Metrics:\n"
        report += f"  Mean IoU: {metrics['mean_iou']:.4f}\n"
        report += f"  Mean Dice: {metrics['mean_dice']:.4f}\n"
        report += f"  Pixel Accuracy: {metrics['pixel_accuracy']:.4f}\n"
        report += f"  Mean Class Accuracy: {metrics['mean_class_accuracy']:.4f}\n"
        report += f"  Mean Precision: {metrics['mean_precision']:.4f}\n"
        report += f"  Mean Recall: {metrics['mean_recall']:.4f}\n\n"
        
        report += "Per-Class Metrics:\n"
        report += f"{'Class':<30} {'IoU':>8} {'Dice':>8} {'Precision':>10} {'Recall':>8}\n"
        report += "-"*60 + "\n"
        
        for i, class_name in enumerate(self.class_names):
            iou = metrics.get(f'iou_{class_name}', 0.0)
            dice = metrics.get(f'dice_{class_name}', 0.0)
            precision = metrics.get(f'precision_{class_name}', 0.0)
            recall = metrics.get(f'recall_{class_name}', 0.0)
            
            report += f"{class_name:<30} {iou:>8.4f} {dice:>8.4f} {precision:>10.4f} {recall:>8.4f}\n"
        
        # Save to file if requested
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"Metrics saved to: {save_path}")
        
        return report
