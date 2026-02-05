"""
Student-Teacher Performance Comparison
Compares student model performance against teacher models.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import json
from .classification_metrics import ClassificationEvaluator
from .efficiency_metrics import InferenceEfficiencyEvaluator


class StudentTeacherComparator:
    """
    Comprehensive student-teacher performance comparison.
    Computes performance deltas across all metrics.
    """
    
    def __init__(self, student_model: torch.nn.Module,
                 teacher_models: Dict[str, torch.nn.Module],
                 num_classes: int,
                 class_names: Optional[list] = None,
                 device: str = 'cuda'):
        """
        Args:
            student_model: Student model
            teacher_models: Dict of teacher models {name: model}
            num_classes: Number of classes
            class_names: Optional list of class names
            device: Device to run on
        """
        self.student_model = student_model
        self.teacher_models = teacher_models
        self.num_classes = num_classes
        self.class_names = class_names
        self.device = device
        
        # Initialize evaluators
        self.student_evaluator = ClassificationEvaluator(num_classes, class_names)
        self.teacher_evaluators = {
            name: ClassificationEvaluator(num_classes, class_names)
            for name in teacher_models.keys()
        }
        
        # Efficiency evaluators
        self.student_efficiency = InferenceEfficiencyEvaluator(student_model, device)
        self.teacher_efficiencies = {
            name: InferenceEfficiencyEvaluator(model, device)
            for name, model in teacher_models.items()
        }
    
    def reset(self):
        """Reset all evaluators"""
        self.student_evaluator.reset()
        for evaluator in self.teacher_evaluators.values():
            evaluator.reset()
    
    @torch.no_grad()
    def update(self, images: torch.Tensor, labels: torch.Tensor):
        """
        Update with batch predictions from student and teachers.
        
        Args:
            images: Input images [B, C, H, W]
            labels: Ground truth labels [B]
        """
        images = images.to(self.device)
        labels = labels.to(self.device)
        
        # Student predictions
        student_logits = self.student_model(images)
        student_probs = torch.softmax(student_logits, dim=1)
        student_preds = torch.argmax(student_logits, dim=1)
        
        self.student_evaluator.update(student_preds, labels, student_probs)
        
        # Teacher predictions
        for name, teacher_model in self.teacher_models.items():
            teacher_model.eval()
            teacher_logits = teacher_model(images)
            teacher_probs = torch.softmax(teacher_logits, dim=1)
            teacher_preds = torch.argmax(teacher_logits, dim=1)
            
            self.teacher_evaluators[name].update(teacher_preds, labels, teacher_probs)
    
    def compute_accuracy_delta(self) -> Dict[str, float]:
        """
        Compute accuracy difference between student and teachers.
        
        Returns:
            Dict with accuracy deltas
        """
        student_metrics = self.student_evaluator.compute_accuracy()
        student_acc = student_metrics['overall_accuracy']
        
        deltas = {
            'student_accuracy': student_acc
        }
        
        for name, evaluator in self.teacher_evaluators.items():
            teacher_metrics = evaluator.compute_accuracy()
            teacher_acc = teacher_metrics['overall_accuracy']
            
            deltas[f'{name}_accuracy'] = teacher_acc
            deltas[f'delta_{name}_accuracy'] = student_acc - teacher_acc
            deltas[f'delta_{name}_accuracy_pct'] = ((student_acc - teacher_acc) / teacher_acc * 100) if teacher_acc > 0 else 0
        
        return deltas
    
    def compute_f1_delta(self) -> Dict[str, float]:
        """
        Compute F1 score difference between student and teachers.
        
        Returns:
            Dict with F1 deltas
        """
        student_metrics = self.student_evaluator.compute_f1_scores()
        student_f1 = student_metrics['f1_macro']
        
        deltas = {
            'student_f1_macro': student_f1
        }
        
        for name, evaluator in self.teacher_evaluators.items():
            teacher_metrics = evaluator.compute_f1_scores()
            teacher_f1 = teacher_metrics['f1_macro']
            
            deltas[f'{name}_f1_macro'] = teacher_f1
            deltas[f'delta_{name}_f1'] = student_f1 - teacher_f1
            deltas[f'delta_{name}_f1_pct'] = ((student_f1 - teacher_f1) / teacher_f1 * 100) if teacher_f1 > 0 else 0
        
        return deltas
    
    def compute_roc_auc_delta(self) -> Dict[str, float]:
        """
        Compute ROC-AUC difference between student and teachers.
        
        Returns:
            Dict with ROC-AUC deltas
        """
        student_metrics = self.student_evaluator.compute_roc_auc()
        student_auc = student_metrics.get('roc_auc_macro', 0.0)
        
        deltas = {
            'student_roc_auc_macro': student_auc
        }
        
        for name, evaluator in self.teacher_evaluators.items():
            teacher_metrics = evaluator.compute_roc_auc()
            teacher_auc = teacher_metrics.get('roc_auc_macro', 0.0)
            
            deltas[f'{name}_roc_auc_macro'] = teacher_auc
            deltas[f'delta_{name}_roc_auc'] = student_auc - teacher_auc
            deltas[f'delta_{name}_roc_auc_pct'] = ((student_auc - teacher_auc) / teacher_auc * 100) if teacher_auc > 0 else 0
        
        return deltas
    
    def compute_efficiency_delta(self, input_size: Tuple[int, ...] = (1, 3, 224, 224)) -> Dict[str, float]:
        """
        Compute efficiency metrics difference between student and teachers.
        
        Args:
            input_size: Input tensor size
            
        Returns:
            Dict with efficiency deltas
        """
        # Student efficiency
        student_metrics = self.student_efficiency.compute_all_metrics(input_size, latency_iterations=50)
        
        deltas = {
            'student_latency_ms': student_metrics['latency_mean_ms'],
            'student_model_size_mb': student_metrics['model_size_mb'],
            'student_gflops': student_metrics.get('gflops', 0),
            'student_parameters': student_metrics['total_parameters'],
        }
        
        # Teacher efficiencies
        for name, efficiency_eval in self.teacher_efficiencies.items():
            teacher_metrics = efficiency_eval.compute_all_metrics(input_size, latency_iterations=50)
            
            # Latency delta
            teacher_latency = teacher_metrics['latency_mean_ms']
            deltas[f'{name}_latency_ms'] = teacher_latency
            deltas[f'speedup_{name}'] = teacher_latency / student_metrics['latency_mean_ms']
            
            # Model size delta
            teacher_size = teacher_metrics['model_size_mb']
            deltas[f'{name}_model_size_mb'] = teacher_size
            deltas[f'size_reduction_{name}'] = (teacher_size - student_metrics['model_size_mb']) / teacher_size * 100
            
            # FLOPs delta
            teacher_flops = teacher_metrics.get('gflops', 0)
            deltas[f'{name}_gflops'] = teacher_flops
            if teacher_flops > 0:
                deltas[f'flops_reduction_{name}'] = (teacher_flops - student_metrics.get('gflops', 0)) / teacher_flops * 100
            
            # Parameters delta
            teacher_params = teacher_metrics['total_parameters']
            deltas[f'{name}_parameters'] = teacher_params
            deltas[f'params_reduction_{name}'] = (teacher_params - student_metrics['total_parameters']) / teacher_params * 100
        
        return deltas
    
    def compute_knowledge_retention(self) -> Dict[str, float]:
        """
        Compute knowledge retention ratio (student performance / teacher performance).
        
        Returns:
            Dict with retention ratios
        """
        student_metrics = self.student_evaluator.compute_all_metrics()
        
        retention = {}
        
        for name, evaluator in self.teacher_evaluators.items():
            teacher_metrics = evaluator.compute_all_metrics()
            
            # Accuracy retention
            if teacher_metrics['overall_accuracy'] > 0:
                retention[f'accuracy_retention_{name}'] = (
                    student_metrics['overall_accuracy'] / teacher_metrics['overall_accuracy']
                )
            
            # F1 retention
            if teacher_metrics['f1_macro'] > 0:
                retention[f'f1_retention_{name}'] = (
                    student_metrics['f1_macro'] / teacher_metrics['f1_macro']
                )
            
            # ROC-AUC retention
            teacher_auc = teacher_metrics.get('roc_auc_macro', 0)
            student_auc = student_metrics.get('roc_auc_macro', 0)
            if teacher_auc > 0:
                retention[f'roc_auc_retention_{name}'] = student_auc / teacher_auc
        
        # Average retention across all teachers
        retention_values = [v for k, v in retention.items() if 'accuracy_retention' in k]
        if retention_values:
            retention['average_accuracy_retention'] = np.mean(retention_values)
        
        return retention
    
    def compute_all_deltas(self, input_size: Tuple[int, ...] = (1, 3, 224, 224)) -> Dict[str, float]:
        """
        Compute all performance deltas.
        
        Args:
            input_size: Input tensor size for efficiency metrics
            
        Returns:
            Dict with all deltas
        """
        deltas = {}
        
        print("Computing accuracy deltas...")
        deltas.update(self.compute_accuracy_delta())
        
        print("Computing F1 deltas...")
        deltas.update(self.compute_f1_delta())
        
        print("Computing ROC-AUC deltas...")
        deltas.update(self.compute_roc_auc_delta())
        
        print("Computing efficiency deltas...")
        deltas.update(self.compute_efficiency_delta(input_size))
        
        print("Computing knowledge retention...")
        deltas.update(self.compute_knowledge_retention())
        
        return deltas
    
    def generate_comparison_report(self, input_size: Tuple[int, ...] = (1, 3, 224, 224),
                                  save_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive student-teacher comparison report.
        
        Args:
            input_size: Input tensor size
            save_path: Optional path to save report as JSON
            
        Returns:
            Report as string
        """
        deltas = self.compute_all_deltas(input_size)
        
        report = "="*80 + "\n"
        report += "STUDENT-TEACHER PERFORMANCE COMPARISON REPORT\n"
        report += "="*80 + "\n\n"
        
        # Performance metrics
        report += "CLASSIFICATION PERFORMANCE:\n"
        report += "-"*80 + "\n"
        report += f"{'Model':<25} {'Accuracy':>12} {'F1 (Macro)':>12} {'ROC-AUC':>12}\n"
        report += "-"*80 + "\n"
        
        # Student
        report += f"{'Student':<25} {deltas['student_accuracy']:>12.4f} "
        report += f"{deltas['student_f1_macro']:>12.4f} {deltas['student_roc_auc_macro']:>12.4f}\n"
        
        # Teachers
        for name in self.teacher_models.keys():
            acc = deltas.get(f'{name}_accuracy', 0)
            f1 = deltas.get(f'{name}_f1_macro', 0)
            auc = deltas.get(f'{name}_roc_auc_macro', 0)
            report += f"{name:<25} {acc:>12.4f} {f1:>12.4f} {auc:>12.4f}\n"
        
        report += "\n"
        
        # Performance deltas
        report += "PERFORMANCE DELTAS (Student - Teacher):\n"
        report += "-"*80 + "\n"
        report += f"{'Teacher':<25} {'Δ Accuracy':>15} {'Δ F1':>15} {'Δ ROC-AUC':>15}\n"
        report += "-"*80 + "\n"
        
        for name in self.teacher_models.keys():
            delta_acc = deltas.get(f'delta_{name}_accuracy', 0)
            delta_f1 = deltas.get(f'delta_{name}_f1', 0)
            delta_auc = deltas.get(f'delta_{name}_roc_auc', 0)
            report += f"{name:<25} {delta_acc:>+15.4f} {delta_f1:>+15.4f} {delta_auc:>+15.4f}\n"
        
        report += "\n"
        
        # Efficiency comparison
        report += "EFFICIENCY COMPARISON:\n"
        report += "-"*80 + "\n"
        report += f"{'Model':<25} {'Latency (ms)':>15} {'Size (MB)':>12} {'GFLOPs':>12} {'Params (M)':>12}\n"
        report += "-"*80 + "\n"
        
        # Student
        report += f"{'Student':<25} {deltas['student_latency_ms']:>15.2f} "
        report += f"{deltas['student_model_size_mb']:>12.2f} {deltas['student_gflops']:>12.2f} "
        report += f"{deltas['student_parameters']/1e6:>12.2f}\n"
        
        # Teachers
        for name in self.teacher_models.keys():
            latency = deltas.get(f'{name}_latency_ms', 0)
            size = deltas.get(f'{name}_model_size_mb', 0)
            flops = deltas.get(f'{name}_gflops', 0)
            params = deltas.get(f'{name}_parameters', 0)
            report += f"{name:<25} {latency:>15.2f} {size:>12.2f} {flops:>12.2f} {params/1e6:>12.2f}\n"
        
        report += "\n"
        
        # Efficiency gains
        report += "EFFICIENCY GAINS:\n"
        report += "-"*80 + "\n"
        report += f"{'Teacher':<25} {'Speedup':>12} {'Size ↓ (%)':>12} {'FLOPs ↓ (%)':>12} {'Params ↓ (%)':>12}\n"
        report += "-"*80 + "\n"
        
        for name in self.teacher_models.keys():
            speedup = deltas.get(f'speedup_{name}', 0)
            size_red = deltas.get(f'size_reduction_{name}', 0)
            flops_red = deltas.get(f'flops_reduction_{name}', 0)
            params_red = deltas.get(f'params_reduction_{name}', 0)
            report += f"{name:<25} {speedup:>12.2f}x {size_red:>11.1f}% {flops_red:>11.1f}% {params_red:>11.1f}%\n"
        
        report += "\n"
        
        # Knowledge retention
        report += "KNOWLEDGE RETENTION (Student / Teacher):\n"
        report += "-"*80 + "\n"
        report += f"{'Teacher':<25} {'Accuracy':>15} {'F1':>15} {'ROC-AUC':>15}\n"
        report += "-"*80 + "\n"
        
        for name in self.teacher_models.keys():
            acc_ret = deltas.get(f'accuracy_retention_{name}', 0)
            f1_ret = deltas.get(f'f1_retention_{name}', 0)
            auc_ret = deltas.get(f'roc_auc_retention_{name}', 0)
            report += f"{name:<25} {acc_ret:>15.2%} {f1_ret:>15.2%} {auc_ret:>15.2%}\n"
        
        avg_retention = deltas.get('average_accuracy_retention', 0)
        report += f"\n{'Average Retention':<25} {avg_retention:>15.2%}\n"
        
        # Save to file if requested
        if save_path:
            with open(save_path, 'w') as f:
                json.dump(deltas, f, indent=2)
            print(f"\nMetrics saved to: {save_path}")
        
        return report
