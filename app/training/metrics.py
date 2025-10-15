"""Generate training metrics and visualizations."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

from ..core import LoggerMixin, get_class_names


class MetricsGenerator(LoggerMixin):
    """Generator for training metrics and visualizations."""
    
    def __init__(self, model_dir: str = "models", output_dir: str = "models/metrics"):
        """Initialize the metrics generator.
        
        Args:
            model_dir: Directory containing trained models
            output_dir: Directory to save metrics and plots
        """
        self.model_dir = Path(model_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.class_names = get_class_names()
        
        self.logger.info("Metrics generator initialized")
    
    def generate_metrics(self, model_path: Optional[str] = None) -> Dict:
        """Generate comprehensive metrics and visualizations.
        
        Args:
            model_path: Path to model file
            
        Returns:
            Dictionary with metrics information
        """
        if model_path is None:
            model_path = self.model_dir / "gesture_classifier.pkl"
        
        self.logger.info(f"Generating metrics for model: {model_path}")
        
        # Load training results
        results = self._load_training_results()
        if not results:
            self.logger.error("No training results found")
            return {}
        
        # Generate confusion matrix
        cm_path = self._generate_confusion_matrix(results)
        
        # Generate classification report
        report_path = self._generate_classification_report(results)
        
        # Generate performance plots
        plots_info = self._generate_performance_plots(results)
        
        # Create metrics summary
        metrics_summary = {
            "model_path": str(model_path),
            "confusion_matrix_path": str(cm_path),
            "classification_report_path": str(report_path),
            "plots": plots_info,
            "summary": {
                "test_accuracy": results.get("test_accuracy", 0),
                "train_accuracy": results.get("train_accuracy", 0),
                "macro_f1": results.get("metrics", {}).get("macro_f1", 0),
                "weighted_f1": results.get("metrics", {}).get("weighted_f1", 0),
                "training_time": results.get("training_time_seconds", 0)
            }
        }
        
        # Save metrics summary
        self._save_metrics_summary(metrics_summary)
        
        self.logger.info("Metrics generation completed")
        return metrics_summary
    
    def _load_training_results(self) -> Dict:
        """Load training results from file.
        
        Returns:
            Dictionary with training results
        """
        results_path = self.model_dir / "training_results.json"
        if not results_path.exists():
            self.logger.error(f"Training results not found: {results_path}")
            return {}
        
        import json
        with open(results_path, 'r') as f:
            return json.load(f)
    
    def _generate_confusion_matrix(self, results: Dict) -> Path:
        """Generate confusion matrix plot.
        
        Args:
            results: Training results dictionary
            
        Returns:
            Path to saved confusion matrix plot
        """
        cm = np.array(results.get("metrics", {}).get("confusion_matrix", []))
        if cm.size == 0:
            self.logger.warning("No confusion matrix data found")
            return None
        
        # Create plot
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        # Save plot
        cm_path = self.output_dir / "confusion_matrix.png"
        plt.savefig(cm_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Confusion matrix saved to {cm_path}")
        return cm_path
    
    def _generate_classification_report(self, results: Dict) -> Path:
        """Generate classification report text file.
        
        Args:
            results: Training results dictionary
            
        Returns:
            Path to saved classification report
        """
        report_data = results.get("metrics", {}).get("classification_report", {})
        if not report_data:
            self.logger.warning("No classification report data found")
            return None
        
        # Create report text
        report_lines = []
        report_lines.append("Classification Report")
        report_lines.append("=" * 50)
        report_lines.append("")
        
        # Overall metrics
        report_lines.append(f"Accuracy: {results.get('test_accuracy', 0):.4f}")
        report_lines.append(f"Macro F1: {report_data.get('macro avg', {}).get('f1-score', 0):.4f}")
        report_lines.append(f"Weighted F1: {report_data.get('weighted avg', {}).get('f1-score', 0):.4f}")
        report_lines.append("")
        
        # Per-class metrics
        report_lines.append("Per-Class Metrics:")
        report_lines.append("-" * 30)
        
        for class_name in self.class_names:
            if class_name in report_data:
                class_metrics = report_data[class_name]
                report_lines.append(f"{class_name}:")
                report_lines.append(f"  Precision: {class_metrics.get('precision', 0):.4f}")
                report_lines.append(f"  Recall: {class_metrics.get('recall', 0):.4f}")
                report_lines.append(f"  F1-Score: {class_metrics.get('f1-score', 0):.4f}")
                report_lines.append(f"  Support: {class_metrics.get('support', 0)}")
                report_lines.append("")
        
        # Save report
        report_path = self.output_dir / "classification_report.txt"
        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        self.logger.info(f"Classification report saved to {report_path}")
        return report_path
    
    def _generate_performance_plots(self, results: Dict) -> Dict:
        """Generate performance visualization plots.
        
        Args:
            results: Training results dictionary
            
        Returns:
            Dictionary with plot information
        """
        plots_info = {}
        
        # Generate per-class performance plot
        per_class_plot = self._generate_per_class_performance_plot(results)
        if per_class_plot:
            plots_info["per_class_performance"] = str(per_class_plot)
        
        # Generate metrics comparison plot
        metrics_plot = self._generate_metrics_comparison_plot(results)
        if metrics_plot:
            plots_info["metrics_comparison"] = str(metrics_plot)
        
        return plots_info
    
    def _generate_per_class_performance_plot(self, results: Dict) -> Optional[Path]:
        """Generate per-class performance plot.
        
        Args:
            results: Training results dictionary
            
        Returns:
            Path to saved plot
        """
        per_class_metrics = results.get("metrics", {}).get("per_class_metrics", {})
        if not per_class_metrics:
            return None
        
        # Extract metrics for each class
        classes = []
        precisions = []
        recalls = []
        f1_scores = []
        
        for class_name in self.class_names:
            if class_name in per_class_metrics:
                classes.append(class_name)
                metrics = per_class_metrics[class_name]
                precisions.append(metrics.get('precision', 0))
                recalls.append(metrics.get('recall', 0))
                f1_scores.append(metrics.get('f1-score', 0))
        
        if not classes:
            return None
        
        # Create plot
        x = np.arange(len(classes))
        width = 0.25
        
        plt.figure(figsize=(12, 6))
        plt.bar(x - width, precisions, width, label='Precision', alpha=0.8)
        plt.bar(x, recalls, width, label='Recall', alpha=0.8)
        plt.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8)
        
        plt.xlabel('Classes')
        plt.ylabel('Score')
        plt.title('Per-Class Performance Metrics')
        plt.xticks(x, classes, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / "per_class_performance.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return plot_path
    
    def _generate_metrics_comparison_plot(self, results: Dict) -> Optional[Path]:
        """Generate metrics comparison plot.
        
        Args:
            results: Training results dictionary
            
        Returns:
            Path to saved plot
        """
        metrics_data = results.get("metrics", {})
        if not metrics_data:
            return None
        
        # Extract key metrics
        metrics_names = ['Accuracy', 'Macro F1', 'Weighted F1']
        metrics_values = [
            results.get('test_accuracy', 0),
            metrics_data.get('macro_f1', 0),
            metrics_data.get('weighted_f1', 0)
        ]
        
        # Create plot
        plt.figure(figsize=(8, 6))
        bars = plt.bar(metrics_names, metrics_values, alpha=0.7, color=['skyblue', 'lightgreen', 'lightcoral'])
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom')
        
        plt.ylabel('Score')
        plt.title('Model Performance Metrics')
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        plot_path = self.output_dir / "metrics_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return plot_path
    
    def _save_metrics_summary(self, metrics_summary: Dict) -> None:
        """Save metrics summary to file.
        
        Args:
            metrics_summary: Metrics summary dictionary
        """
        import json
        summary_path = self.output_dir / "metrics_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(metrics_summary, f, indent=2)
        
        self.logger.info(f"Metrics summary saved to {summary_path}")


def main():
    """Main function for generating metrics."""
    parser = argparse.ArgumentParser(description="Generate training metrics and visualizations")
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory containing trained models"
    )
    parser.add_argument(
        "--output-dir",
        default="models/metrics",
        help="Directory to save metrics and plots"
    )
    parser.add_argument(
        "--model-path",
        help="Specific model file path"
    )
    
    args = parser.parse_args()
    
    # Initialize generator
    generator = MetricsGenerator(args.model_dir, args.output_dir)
    
    # Generate metrics
    try:
        metrics_info = generator.generate_metrics(args.model_path)
        
        print("\n=== Metrics Generated Successfully ===")
        print(f"Confusion Matrix: {metrics_info.get('confusion_matrix_path', 'N/A')}")
        print(f"Classification Report: {metrics_info.get('classification_report_path', 'N/A')}")
        print(f"Output Directory: {args.output_dir}")
        
        if metrics_info.get('summary'):
            summary = metrics_info['summary']
            print(f"\nPerformance Summary:")
            print(f"  Test Accuracy: {summary.get('test_accuracy', 0):.4f}")
            print(f"  Macro F1: {summary.get('macro_f1', 0):.4f}")
            print(f"  Training Time: {summary.get('training_time', 0):.2f} seconds")
        
    except Exception as e:
        print(f"Metrics generation failed: {e}")


if __name__ == "__main__":
    main()


