"""
Detection Metrics Evaluation
Implements mAP (mean Average Precision) and related detection metrics.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
from collections import defaultdict


class DetectionEvaluator:
    """
    Comprehensive object detection metrics evaluator.
    Computes mAP, AP per class, precision-recall curves.
    """
    
    def __init__(self, num_classes: int, class_names: Optional[list] = None,
                 iou_thresholds: Optional[List[float]] = None):
        """
        Args:
            num_classes: Number of detection classes
            class_names: Optional list of class names
            iou_thresholds: IoU thresholds for mAP computation (default: [0.5, 0.75, 0.95])
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.iou_thresholds = iou_thresholds or [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        
        # Storage for predictions and ground truths
        self.predictions = defaultdict(list)  # {class_id: [(confidence, bbox, image_id)]}
        self.ground_truths = defaultdict(list)  # {class_id: [(bbox, image_id)]}
        self.num_gt_per_class = defaultdict(int)
    
    def reset(self):
        """Reset accumulated predictions and ground truths"""
        self.predictions = defaultdict(list)
        self.ground_truths = defaultdict(list)
        self.num_gt_per_class = defaultdict(int)
    
    def update(self, pred_boxes: List[torch.Tensor], pred_scores: List[torch.Tensor],
               pred_labels: List[torch.Tensor], gt_boxes: List[torch.Tensor],
               gt_labels: List[torch.Tensor], image_ids: Optional[List[int]] = None):
        """
        Update with batch predictions and ground truths.
        
        Args:
            pred_boxes: List of predicted boxes [N, 4] for each image (x1, y1, x2, y2)
            pred_scores: List of confidence scores [N] for each image
            pred_labels: List of predicted labels [N] for each image
            gt_boxes: List of ground truth boxes [M, 4] for each image
            gt_labels: List of ground truth labels [M] for each image
            image_ids: Optional list of image IDs
        """
        batch_size = len(pred_boxes)
        
        if image_ids is None:
            image_ids = list(range(len(self.predictions[0]), len(self.predictions[0]) + batch_size))
        
        for i in range(batch_size):
            img_id = image_ids[i]
            
            # Add predictions
            for box, score, label in zip(pred_boxes[i], pred_scores[i], pred_labels[i]):
                class_id = int(label.item())
                self.predictions[class_id].append({
                    'confidence': float(score.item()),
                    'bbox': box.cpu().numpy(),
                    'image_id': img_id
                })
            
            # Add ground truths
            for box, label in zip(gt_boxes[i], gt_labels[i]):
                class_id = int(label.item())
                self.ground_truths[class_id].append({
                    'bbox': box.cpu().numpy(),
                    'image_id': img_id,
                    'detected': False
                })
                self.num_gt_per_class[class_id] += 1
    
    def compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """
        Compute IoU between two boxes.
        
        Args:
            box1: Box 1 [4] (x1, y1, x2, y2)
            box2: Box 2 [4] (x1, y1, x2, y2)
            
        Returns:
            IoU score
        """
        # Intersection
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        # Union
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def compute_ap(self, class_id: int, iou_threshold: float = 0.5) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Compute Average Precision for a single class.
        
        Args:
            class_id: Class ID
            iou_threshold: IoU threshold for positive detection
            
        Returns:
            Tuple of (AP, precision_curve, recall_curve)
        """
        # Get predictions and ground truths for this class
        preds = self.predictions[class_id]
        gts = self.ground_truths[class_id]
        
        if len(preds) == 0:
            return 0.0, np.array([]), np.array([])
        
        # Sort predictions by confidence (descending)
        preds = sorted(preds, key=lambda x: x['confidence'], reverse=True)
        
        # Initialize
        num_gts = self.num_gt_per_class[class_id]
        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))
        
        # Group ground truths by image
        gt_by_image = defaultdict(list)
        for idx, gt in enumerate(gts):
            gt_by_image[gt['image_id']].append(idx)
        
        # Match predictions to ground truths
        for pred_idx, pred in enumerate(preds):
            img_id = pred['image_id']
            pred_box = pred['bbox']
            
            # Get ground truths for this image
            gt_indices = gt_by_image.get(img_id, [])
            
            if len(gt_indices) == 0:
                fp[pred_idx] = 1
                continue
            
            # Find best matching ground truth
            max_iou = 0.0
            max_gt_idx = -1
            
            for gt_idx in gt_indices:
                gt = gts[gt_idx]
                if gt['detected']:
                    continue
                
                iou = self.compute_iou(pred_box, gt['bbox'])
                if iou > max_iou:
                    max_iou = iou
                    max_gt_idx = gt_idx
            
            # Check if detection is valid
            if max_iou >= iou_threshold:
                if not gts[max_gt_idx]['detected']:
                    tp[pred_idx] = 1
                    gts[max_gt_idx]['detected'] = True
                else:
                    fp[pred_idx] = 1
            else:
                fp[pred_idx] = 1
        
        # Compute precision and recall
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / num_gts if num_gts > 0 else np.zeros_like(tp_cumsum)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        # Compute AP using 11-point interpolation
        ap = 0.0
        for t in np.arange(0, 1.1, 0.1):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11.0
        
        # Reset detected flags for next threshold
        for gt in gts:
            gt['detected'] = False
        
        return ap, precisions, recalls
    
    def compute_map(self, iou_threshold: float = 0.5) -> Dict[str, float]:
        """
        Compute mean Average Precision across all classes.
        
        Args:
            iou_threshold: IoU threshold for positive detection
            
        Returns:
            Dict with mAP and per-class AP
        """
        aps = []
        results = {}
        
        for class_id in range(self.num_classes):
            ap, _, _ = self.compute_ap(class_id, iou_threshold)
            aps.append(ap)
            results[f'ap_{self.class_names[class_id]}'] = ap
        
        results['mAP'] = np.mean(aps)
        results['iou_threshold'] = iou_threshold
        
        return results
    
    def compute_map_coco(self) -> Dict[str, float]:
        """
        Compute COCO-style mAP (averaged over multiple IoU thresholds).
        
        Returns:
            Dict with COCO mAP metrics
        """
        maps = []
        
        for iou_threshold in self.iou_thresholds:
            map_result = self.compute_map(iou_threshold)
            maps.append(map_result['mAP'])
        
        results = {
            'mAP_coco': np.mean(maps),
            'mAP@0.5': self.compute_map(0.5)['mAP'],
            'mAP@0.75': self.compute_map(0.75)['mAP'],
        }
        
        # Add per-threshold mAP
        for threshold, map_val in zip(self.iou_thresholds, maps):
            results[f'mAP@{threshold:.2f}'] = map_val
        
        return results
    
    def compute_precision_recall_f1(self, iou_threshold: float = 0.5,
                                   confidence_threshold: float = 0.5) -> Dict[str, float]:
        """
        Compute precision, recall, and F1 at specific thresholds.
        
        Args:
            iou_threshold: IoU threshold for positive detection
            confidence_threshold: Confidence threshold for predictions
            
        Returns:
            Dict with precision, recall, F1
        """
        total_tp = 0
        total_fp = 0
        total_fn = 0
        
        for class_id in range(self.num_classes):
            preds = [p for p in self.predictions[class_id] 
                    if p['confidence'] >= confidence_threshold]
            gts = self.ground_truths[class_id].copy()
            
            # Match predictions to ground truths
            for pred in preds:
                matched = False
                for gt in gts:
                    if gt['image_id'] == pred['image_id'] and not gt.get('detected', False):
                        iou = self.compute_iou(pred['bbox'], gt['bbox'])
                        if iou >= iou_threshold:
                            total_tp += 1
                            gt['detected'] = True
                            matched = True
                            break
                
                if not matched:
                    total_fp += 1
            
            # Count false negatives
            total_fn += sum(1 for gt in gts if not gt.get('detected', False))
        
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': total_tp,
            'fp': total_fp,
            'fn': total_fn
        }
    
    def compute_all_metrics(self) -> Dict[str, float]:
        """
        Compute all detection metrics.
        
        Returns:
            Dict with all metrics
        """
        metrics = {}
        
        # COCO-style mAP
        metrics.update(self.compute_map_coco())
        
        # Standard mAP at different thresholds
        metrics.update(self.compute_map(0.5))
        
        # Precision, recall, F1
        metrics.update(self.compute_precision_recall_f1())
        
        return metrics
    
    def generate_report(self, save_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive detection report.
        
        Args:
            save_path: Optional path to save report as JSON
            
        Returns:
            Report as string
        """
        metrics = self.compute_all_metrics()
        
        report = "="*60 + "\n"
        report += "OBJECT DETECTION EVALUATION REPORT\n"
        report += "="*60 + "\n\n"
        
        report += "Overall Metrics:\n"
        report += f"  mAP (COCO): {metrics['mAP_coco']:.4f}\n"
        report += f"  mAP@0.5: {metrics['mAP@0.5']:.4f}\n"
        report += f"  mAP@0.75: {metrics['mAP@0.75']:.4f}\n"
        report += f"  Precision: {metrics['precision']:.4f}\n"
        report += f"  Recall: {metrics['recall']:.4f}\n"
        report += f"  F1 Score: {metrics['f1']:.4f}\n\n"
        
        report += "Per-Class Average Precision (IoU=0.5):\n"
        report += f"{'Class':<30} {'AP':>8}\n"
        report += "-"*40 + "\n"
        
        for class_name in self.class_names:
            ap = metrics.get(f'ap_{class_name}', 0.0)
            report += f"{class_name:<30} {ap:>8.4f}\n"
        
        # Save to file if requested
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"Metrics saved to: {save_path}")
        
        return report
