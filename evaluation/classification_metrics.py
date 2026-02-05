"""
Classification Metrics Evaluation
Implements accuracy, macro F1, ROC-AUC, and calibration metrics.
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, 
    f1_score, 
    roc_auc_score,
    confusion_matrix,
    classification_report,
    precision_recall_fscore_support,
    roc_curve,
    precision_recall_curve,
    auc
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional
import json


class ClassificationEvaluator:
    """
    Comprehensive classification metrics evaluator.
    """
    
    def __init__(self, num_classes: int, class_names: Optional[list] = None):
        """
        Args:
            num_classes: Number of classes
            class_names: Optional list of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        
        # Storage for predictions and labels
        self.all_predictions = []
        self.all_labels = []
        self.all_probabilities = []
    
    def reset(self):
        """Reset accumulated predictions and labels"""
        self.all_predictions = []
        self.all_labels = []
        self.all_probabilities = []
    
    def update(self, predictions: torch.Tensor, labels: torch.Tensor, 
               probabilities: Optional[torch.Tensor] = None):
        """
        Update with batch predictions.
        
        Args:
            predictions: Predicted class indices [B]
            labels: Ground truth labels [B]
            probabilities: Class probabilities [B, num_classes] (optional)
        """
        self.all_predictions.extend(predictions.cpu().numpy())
        self.all_labels.extend(labels.cpu().numpy())
        
        if probabilities is not None:
            self.all_probabilities.extend(probabilities.cpu().numpy())
    
    def compute_accuracy(self) -> Dict[str, float]:
        """
        Compute accuracy metrics.
        
        Returns:
            Dict with overall and per-class accuracy
        """
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        # Overall accuracy
        overall_acc = accuracy_score(y_true, y_pred)
        
        # Per-class accuracy
        cm = confusion_matrix(y_true, y_pred, labels=range(self.num_classes))
        with np.errstate(divide='ignore', invalid='ignore'):
            per_class_acc = cm.diagonal() / cm.sum(axis=1)
            per_class_acc = np.nan_to_num(per_class_acc) # Convert NaNs to 0
        
        results = {
            'overall_accuracy': overall_acc,
            'mean_class_accuracy': np.mean(per_class_acc),
        }
        
        # Add per-class accuracy
        for i, class_name in enumerate(self.class_names):
            results[f'accuracy_{class_name}'] = per_class_acc[i]
        
        return results
    
    def compute_f1_scores(self) -> Dict[str, float]:
        """
        Compute F1 scores (macro, micro, weighted, per-class).
        
        Returns:
            Dict with F1 scores
        """
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        # Macro, micro, weighted F1
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        f1_micro = f1_score(y_true, y_pred, average='micro', zero_division=0)
        f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class F1
        f1_per_class = f1_score(
            y_true, y_pred, 
            average=None, 
            labels=range(self.num_classes),
            zero_division=0
        )
        
        results = {
            'f1_macro': f1_macro,
            'f1_micro': f1_micro,
            'f1_weighted': f1_weighted,
        }
        
        # Add per-class F1
        for i, class_name in enumerate(self.class_names):
            results[f'f1_{class_name}'] = f1_per_class[i]
        
        return results
    
    def compute_precision_recall(self) -> Dict[str, float]:
        """
        Compute precision and recall metrics.
        
        Returns:
            Dict with precision and recall scores
        """
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        # Compute precision, recall, f1 per class
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, 
            average=None, 
            labels=range(self.num_classes),
            zero_division=0
        )
        
        results = {
            'precision_macro': np.mean(precision),
            'recall_macro': np.mean(recall),
        }
        
        # Add per-class metrics
        for i, class_name in enumerate(self.class_names):
            results[f'precision_{class_name}'] = precision[i]
            results[f'recall_{class_name}'] = recall[i]
            results[f'support_{class_name}'] = int(support[i])
        
        return results
    
    def compute_roc_auc(self) -> Dict[str, float]:
        """
        Compute ROC-AUC scores (macro, weighted, per-class).
        Requires probability predictions.
        
        Returns:
            Dict with ROC-AUC scores
        """
        if not self.all_probabilities:
            return {'roc_auc_macro': 0.0, 'error': 'No probabilities provided'}
        
        y_true = np.array(self.all_labels)
        y_prob = np.array(self.all_probabilities)
        
        # One-hot encode labels
        y_true_onehot = np.eye(self.num_classes)[y_true]
        
        try:
            # Macro ROC-AUC
            roc_auc_macro = roc_auc_score(
                y_true_onehot, y_prob, average='macro', multi_class='ovr'
            )
            
            # Weighted ROC-AUC
            roc_auc_weighted = roc_auc_score(
                y_true_onehot, y_prob, average='weighted', multi_class='ovr'
            )
            
            # Per-class ROC-AUC
            roc_auc_per_class = roc_auc_score(
                y_true_onehot, y_prob, average=None, multi_class='ovr'
            )
            
            results = {
                'roc_auc_macro': roc_auc_macro,
                'roc_auc_weighted': roc_auc_weighted,
            }
            
            # Add per-class ROC-AUC
            for i, class_name in enumerate(self.class_names):
                results[f'roc_auc_{class_name}'] = roc_auc_per_class[i]
            
            return results
        
        except Exception as e:
            return {'roc_auc_macro': 0.0, 'error': str(e)}
    
    def compute_calibration_error(self, n_bins: int = 10) -> Dict[str, float]:
        """
        Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).
        
        Args:
            n_bins: Number of bins for calibration
            
        Returns:
            Dict with calibration metrics
        """
        if not self.all_probabilities:
            return {'ece': 0.0, 'mce': 0.0, 'error': 'No probabilities provided'}
        
        y_true = np.array(self.all_labels)
        y_prob = np.array(self.all_probabilities)
        
        # Get predicted class probabilities
        y_pred_prob = np.max(y_prob, axis=1)
        y_pred = np.argmax(y_prob, axis=1)
        
        # Compute accuracy per bin
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0
        mce = 0.0
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find samples in this bin
            in_bin = (y_pred_prob > bin_lower) & (y_pred_prob <= bin_upper)
            prop_in_bin = np.mean(in_bin)
            
            if prop_in_bin > 0:
                accuracy_in_bin = np.mean(y_pred[in_bin] == y_true[in_bin])
                avg_confidence_in_bin = np.mean(y_pred_prob[in_bin])
                
                # Expected Calibration Error
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                
                # Maximum Calibration Error
                mce = max(mce, np.abs(avg_confidence_in_bin - accuracy_in_bin))
        
        return {
            'ece': ece,
            'mce': mce,
            'n_bins': n_bins
        }
    
    def get_confusion_matrix(self) -> np.ndarray:
        """
        Get confusion matrix.
        
        Returns:
            Confusion matrix [num_classes, num_classes]
        """
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        return confusion_matrix(y_true, y_pred, labels=range(self.num_classes))
    
    def compute_all_metrics(self) -> Dict[str, float]:
        """
        Compute all classification metrics.
        
        Returns:
            Dict with all metrics
        """
        metrics = {}
        
        # Accuracy metrics
        metrics.update(self.compute_accuracy())
        
        # F1 scores
        metrics.update(self.compute_f1_scores())
        
        # Precision and recall
        metrics.update(self.compute_precision_recall())
        
        # ROC-AUC
        metrics.update(self.compute_roc_auc())
        
        # Calibration error
        metrics.update(self.compute_calibration_error())
        
        return metrics
    
    def generate_report(self, save_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive classification report.
        
        Args:
            save_path: Optional path to save report as JSON
            
        Returns:
            Report as string
        """
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        # Get all metrics
        metrics = self.compute_all_metrics()
        
        # Generate sklearn classification report
        report = classification_report(
            y_true, y_pred, 
            labels=range(self.num_classes),
            target_names=self.class_names,
            digits=4,
            zero_division=0
        )
        
        # Add custom metrics to report
        report += "\n" + "="*60 + "\n"
        report += "ADDITIONAL METRICS\n"
        report += "="*60 + "\n"
        report += f"Overall Accuracy: {metrics['overall_accuracy']:.4f}\n"
        report += f"Mean Class Accuracy: {metrics['mean_class_accuracy']:.4f}\n"
        report += f"Macro F1: {metrics['f1_macro']:.4f}\n"
        report += f"ROC-AUC (Macro): {metrics.get('roc_auc_macro', 0.0):.4f}\n"
        report += f"Expected Calibration Error: {metrics.get('ece', 0.0):.4f}\n"
        report += f"Maximum Calibration Error: {metrics.get('mce', 0.0):.4f}\n"
        
        # Save to file if requested
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"Metrics saved to: {save_path}")
        
        return report
    
    def plot_confusion_matrix(self, save_path: Optional[str] = None, 
                             normalize: bool = False):
        """
        Plot confusion matrix.
        
        Args:
            save_path: Optional path to save plot
            normalize: Whether to normalize confusion matrix
        """
        cm = self.get_confusion_matrix()
        
        if normalize:
            cm_sum = cm.sum(axis=1)[:, np.newaxis]
            # Replace 0 sums with 1 to avoid division by zero (result will be 0/1 = 0)
            cm_sum[cm_sum == 0] = 1.0
            cm = cm.astype('float') / cm_sum
        
        plt.figure(figsize=(12, 10))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        
        tick_marks = np.arange(self.num_classes)
        plt.xticks(tick_marks, self.class_names, rotation=45, ha='right')
        plt.yticks(tick_marks, self.class_names)
        
        # Add text annotations
        fmt = '.2f' if normalize else 'd'
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, format(cm[i, j], fmt),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")
        
        plt.close()

    def plot_roc_curve(self, save_path: Optional[str] = None):
        """
        Plot ROC curve for each class.
        """
        if not self.all_probabilities:
            print("No probabilities found. Skipping ROC plot.")
            return

        y_true = np.array(self.all_labels)
        y_prob = np.array(self.all_probabilities)
        y_true_onehot = np.eye(self.num_classes)[y_true]

        plt.figure(figsize=(10, 8))
        
        # Plot for each class
        for i in range(self.num_classes):
            try:
                if np.sum(y_true_onehot[:, i]) == 0:
                    # Skip classes with no positive samples
                    continue
                    
                fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, label=f'{self.class_names[i]} (AUC = {roc_auc:.2f})')
            except Exception as e:
                print(f"Skipping ROC for class {self.class_names[i]}: {e}")

        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right", fontsize='small', ncol=2)
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to: {save_path}")
        
        plt.close()

    def plot_pr_curve(self, save_path: Optional[str] = None):
        """
        Plot Precision-Recall curve for each class.
        """
        if not self.all_probabilities:
            print("No probabilities found. Skipping PR plot.")
            return

        y_true = np.array(self.all_labels)
        y_prob = np.array(self.all_probabilities)
        y_true_onehot = np.eye(self.num_classes)[y_true]

        plt.figure(figsize=(10, 8))
        
        # Plot for each class
        for i in range(self.num_classes):
            try:
                if np.sum(y_true_onehot[:, i]) == 0:
                    # Skip classes with no positive samples
                    continue
                    
                precision, recall, _ = precision_recall_curve(y_true_onehot[:, i], y_prob[:, i])
                pr_auc = auc(recall, precision)
                plt.plot(recall, precision, lw=2, label=f'{self.class_names[i]} (AUC = {pr_auc:.2f})')
            except Exception as e:
                print(f"Skipping PR for class {self.class_names[i]}: {e}")

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left", fontsize='small', ncol=2)
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR curve saved to: {save_path}")
        
        plt.close()
