"""
SPEACER Model - Utilities Module
Utility functions for training, evaluation, and model management
"""
import os
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
from config import config

def calculate_ci(y_true, y_pred):
    try:
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        MAX_SAMPLES = 10000
        if len(y_true) > MAX_SAMPLES:
            np.random.seed(42)
            indices = np.random.choice(len(y_true), MAX_SAMPLES, replace=False)
            y_true = y_true[indices]
            y_pred = y_pred[indices]
        g = np.subtract.outer(y_true, y_true)
        p = np.subtract.outer(y_pred, y_pred)
        valid_matrix = g > 0
        concordant_matrix = (p > 0) & valid_matrix
        n_concordant = concordant_matrix.sum()
        tied_matrix = (p == 0) & valid_matrix
        n_tied = tied_matrix.sum()
        n_valid = valid_matrix.sum()
        if n_valid == 0:
            return 0.0
        return float((n_concordant + 0.5 * n_tied) / n_valid)
    except MemoryError:
        print('CI Calculation OOM, falling back to smaller sampling...')
        indices = np.random.choice(len(y_true), 2000, replace=False)
        return calculate_ci(y_true[indices], y_pred[indices])
    except Exception as e:
        print(f'CI Calculation Error: {e}')
        return 0.0

def calculate_comprehensive_metrics(y_true, y_pred):
    """Calculate MSE and CI over finite observations."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError('Targets and predictions must have the same shape.')
    if not len(y_true) or not np.isfinite(y_true).all() or (not np.isfinite(y_pred).all()):
        raise ValueError('Evaluation requires nonempty, finite targets and predictions.')
    return {'mse': float(np.mean((y_true - y_pred) ** 2)), 'ci': calculate_ci(y_true, y_pred)}

class TrainingLogger:
    """
    Experiment logs and metric history
    """

    def __init__(self, log_dir=None):
        if log_dir is None:
            log_dir = os.path.join(config.logging.LOG_SAVE_DIR, f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        print(f'Training logger initialized: {self.log_dir}')

    def log_test_results(self, test_metrics, predictions, targets):
        """
        Log test results
        
        Args:
            test_metrics: Test metrics dictionary
            predictions: Test predictions
            targets: Test targets
        """

        def convert_to_serializable(obj):
            if isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (list, tuple)):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, dict):
                return {key: convert_to_serializable(value) for key, value in obj.items()}
            elif hasattr(obj, 'item'):
                return obj.item()
            else:
                return obj
        test_results = {'timestamp': datetime.now().isoformat(), 'metrics': convert_to_serializable(test_metrics), 'predictions': convert_to_serializable(predictions), 'targets': convert_to_serializable(targets)}
        test_file = os.path.join(self.log_dir, 'test_results.json')
        with open(test_file, 'w') as f:
            json.dump(test_results, f, indent=2)

def plot_prediction_vs_actual(y_true, y_pred, save_path, title='Prediction vs Actual'):
    """
    Plot predictions vs actual values
    
    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        save_path: Path to save plot
        title: Plot title
    """
    try:
        plt.figure(figsize=(10, 8))
        plt.scatter(y_true, y_pred, alpha=0.6, s=20)
        min_val = min(min(y_true), min(y_pred))
        max_val = max(max(y_true), max(y_pred))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, linewidth=2)
        metrics = calculate_comprehensive_metrics(y_true, y_pred)
        textstr = '\n'.join([f"MSE: {metrics['mse']:.4f}", f"CI: {metrics['ci']:.4f}"])
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        plt.gca().text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10, verticalalignment='top', bbox=props)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=config.logging.PLOT_DPI, bbox_inches='tight')
        plt.close()
        print(f'Prediction plot saved: {save_path}')
    except Exception as e:
        print(f'Error plotting predictions: {e}')

def get_available_device():
    """
    Get available device (GPU if available, else CPU)
    
    Returns:
        device: torch device
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f'Using GPU: {torch.cuda.get_device_name()}')
    else:
        device = torch.device('cpu')
        print('Using CPU')
    return device

def to_device(batch, device):
    """
    Move batch to specified device
    
    Args:
        batch: Data batch (dict or tensor)
        device: Target device
        
    Returns:
        batch: Batch on target device
    """
    if hasattr(batch, 'to'):
        return batch.to(device)
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    elif isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, (list, tuple)):
        return type(batch)((to_device(x, device) for x in batch))
    else:
        return batch

def setup_seed(seed=None):
    """
    Setup random seed for reproducibility
    
    Args:
        seed: Random seed (uses config if None)
    """
    if seed is None:
        seed = config.device.SEED
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f'Random seed set to: {seed}')

def setup_experiment(experiment_name=None):
    """
    Setup experiment directory and logging
    
    Args:
        experiment_name: Name for experiment
        
    Returns:
        logger: TrainingLogger instance
        exp_dir: Experiment directory
    """
    if experiment_name is None:
        experiment_name = f"SPEACER_{config.data.DATASET}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_dir = os.path.join(config.logging.OUTPUT_ROOT, experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    config_path = os.path.join(exp_dir, 'config.json')
    config.save(config_path)
    logger = TrainingLogger(exp_dir)
    print(f'Experiment setup: {experiment_name}')
    print(f'Experiment directory: {exp_dir}')
    return (logger, exp_dir)
