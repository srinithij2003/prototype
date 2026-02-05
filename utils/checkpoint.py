"""
Checkpoint management utilities.
"""

import torch
from pathlib import Path
import shutil


class CheckpointManager:
    """
    Manage model checkpoints during training.
    """
    
    def __init__(self, save_dir='checkpoints', max_keep=5):
        """
        Args:
            save_dir: Directory to save checkpoints
            max_keep: Maximum number of checkpoints to keep
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.max_keep = max_keep
        
        self.best_metric = 0.0
        self.checkpoints = []
    
    def save_checkpoint(self, state, epoch, is_best=False, filename=None):
        """
        Save a checkpoint.
        
        Args:
            state: State dict to save
            epoch: Current epoch
            is_best: Whether this is the best model so far
            filename: Optional custom filename
        """
        if filename is None:
            filename = f'checkpoint_epoch_{epoch}.pth'
        
        filepath = self.save_dir / filename
        
        # Save checkpoint
        torch.save(state, filepath)
        print(f'Saved checkpoint: {filepath}')
        
        # Track checkpoint
        self.checkpoints.append(filepath)
        
        # Remove old checkpoints if exceeding max_keep
        if len(self.checkpoints) > self.max_keep:
            old_checkpoint = self.checkpoints.pop(0)
            if old_checkpoint.exists() and not old_checkpoint.name.startswith('best'):
                old_checkpoint.unlink()
        
        # Save best model
        if is_best:
            best_path = self.save_dir / 'best_model.pth'
            shutil.copyfile(filepath, best_path)
            print(f'Saved best model: {best_path}')
    
    def load_checkpoint(self, filepath, model, optimizer=None):
        """
        Load a checkpoint.
        
        Args:
            filepath: Path to checkpoint file
            model: Model to load weights into
            optimizer: Optional optimizer to load state
            
        Returns:
            Loaded state dict
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f'Checkpoint not found: {filepath}')
        
        print(f'Loading checkpoint: {filepath}')
        checkpoint = torch.load(filepath)
        
        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state if provided
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return checkpoint
    
    def get_latest_checkpoint(self):
        """Get path to the latest checkpoint"""
        if not self.checkpoints:
            return None
        return self.checkpoints[-1]
    
    def get_best_checkpoint(self):
        """Get path to the best checkpoint"""
        best_path = self.save_dir / 'best_model.pth'
        return best_path if best_path.exists() else None


def save_student_model(model, save_path, config=None):
    """
    Save student model for deployment.
    
    Args:
        model: Student model
        save_path: Path to save the model
        config: Optional configuration dict
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    state = {
        'model_state_dict': model.state_dict(),
        'config': config
    }
    
    torch.save(state, save_path)
    print(f'Saved student model: {save_path}')


def load_student_model(model, load_path):
    """
    Load student model from checkpoint.
    
    Args:
        model: Student model instance
        load_path: Path to checkpoint
        
    Returns:
        Loaded model
    """
    load_path = Path(load_path)
    
    if not load_path.exists():
        raise FileNotFoundError(f'Model not found: {load_path}')
    
    checkpoint = torch.load(load_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f'Loaded student model: {load_path}')
    
    return model
