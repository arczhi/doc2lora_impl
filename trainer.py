"""
Training utilities for LoRA and Doc-to-LoRA.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import AdamW, Adam, SGD
from typing import Dict, List, Optional, Tuple, Callable
from tqdm import tqdm
import time


class LoRATrainer:
    """
    Trainer for LoRA and Doc-to-LoRA models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        lora_type: str = "standard",
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        grad_clip: float = 1.0,
    ):
        """
        Initialize the trainer.
        
        Args:
            model: Model with LoRA adapters
            lora_type: "standard" or "doc2lora"
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
            grad_clip: Gradient clipping value
        """
        self.model = model
        self.lora_type = lora_type
        self.grad_clip = grad_clip
        
        # Get LoRA parameters only
        self.lora_params = self._get_lora_parameters(model)
        
        # Initialize optimizer
        self.optimizer = AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay
        )
        
        # Training state
        self.step = 0
        self.train_losses = []
        self.eval_losses = []
    
    def _get_lora_parameters(self, model: nn.Module) -> Dict:
        """Extract LoRA parameters from model."""
        lora_params = {}
        
        def extract_params(module: nn.Module, prefix: str = ""):
            for name in module.keys():
                child = module[name]
                full_name = f"{prefix}.{name}" if prefix else name
                if hasattr(child, 'lora'):
                    lora_params[full_name + ".lora"] = child.lora.parameters()
                elif isinstance(child, nn.Module):
                    extract_params(child, full_name)
        
        extract_params(model)
        return lora_params
    
    def loss_fn(
        self,
        logits: mx.array,
        targets: mx.array,
        ignore_index: int = -100
    ) -> mx.array:
        """
        Compute cross-entropy loss.
        
        Args:
            logits: Model logits
            targets: Target token ids
            ignore_index: Index to ignore in loss computation
        
        Returns:
            Scalar loss
        """
        # Flatten for token-level loss
        logits_flat = logits.reshape(-1, logits.shape[-1])
        targets_flat = targets.reshape(-1)
        
        # Cross-entropy loss
        loss = mx.mean(
            mx.where(
                targets_flat == ignore_index,
                mx.zeros_like(logits_flat[..., 0]),
                nn.losses.cross_entropy(logits_flat, targets_flat)
            )
        )
        
        return loss
    
    def train_step(
        self,
        input_ids: mx.array,
        attention_mask: mx.array,
        targets: mx.array,
        context_embeddings: Optional[mx.array] = None
    ) -> float:
        """
        Perform a single training step.
        
        Args:
            input_ids: Input token ids
            attention_mask: Attention mask
            targets: Target token ids
            context_embeddings: Context embeddings for D2L
        
        Returns:
            Loss value
        """
        def compute_loss():
            # Forward pass
            if self.lora_type == "doc2lora" and context_embeddings is not None:
                # For D2L, pass context embeddings
                outputs = self.model(
                    input_ids,
                    context_embeddings=context_embeddings
                )
            else:
                outputs = self.model(input_ids)
            
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            loss = self.loss_fn(logits, targets)
            return loss
        
        # Compute loss and gradients
        loss_and_grad_fn = nn.value_and_grad(self.model, compute_loss)
        loss, grads = loss_and_grad_fn()
        
        # Gradient clipping
        if self.grad_clip > 0:
            grads = self._clip_gradients(grads)
        
        # Update parameters
        self.optimizer.update(self.model, grads)
        
        self.step += 1
        self.train_losses.append(float(loss))
        
        return float(loss)
    
    def _clip_gradients(self, grads: Dict) -> Dict:
        """Clip gradients by norm."""
        def clip(grad):
            norm = mx.linalg.norm(grad)
            if norm > self.grad_clip:
                return grad * (self.grad_clip / norm)
            return grad
        
        # Apply clipping recursively
        def clip_dict(d):
            result = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    result[k] = clip_dict(v)
                else:
                    result[k] = clip(v)
            return result
        
        return clip_dict(grads)
    
    @mx.compile
    def eval_step(
        self,
        input_ids: mx.array,
        attention_mask: mx.array,
        targets: mx.array,
        context_embeddings: Optional[mx.array] = None
    ) -> float:
        """
        Perform a single evaluation step (no gradients).
        """
        if self.lora_type == "doc2lora" and context_embeddings is not None:
            outputs = self.model(
                input_ids,
                context_embeddings=context_embeddings
            )
        else:
            outputs = self.model(input_ids)
        
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs
        loss = self.loss_fn(logits, targets)
        
        return float(loss)
    
    def train_epoch(
        self,
        dataloader,
        context_embeddings_list: Optional[List[mx.array]] = None,
        verbose: bool = True
    ) -> float:
        """
        Train for one epoch.
        
        Args:
            dataloader: Data loader yielding batches
            context_embeddings_list: List of context embeddings for D2L
            verbose: Whether to show progress bar
        
        Returns:
            Average loss for the epoch
        """
        self.model.train()
        epoch_losses = []
        
        iterator = enumerate(dataloader)
        if verbose:
            iterator = tqdm(iterator, total=len(dataloader), desc="Training")
        
        for batch_idx, batch in iterator:
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            targets = batch["labels"]
            
            # Get context embeddings for this batch if using D2L
            context_embeddings = None
            if self.lora_type == "doc2lora" and context_embeddings_list is not None:
                start_idx = batch_idx * dataloader.batch_size
                end_idx = min(start_idx + dataloader.batch_size, len(context_embeddings_list))
                context_embeddings = mx.stack(context_embeddings_list[start_idx:end_idx])
            
            loss = self.train_step(input_ids, attention_mask, targets, context_embeddings)
            epoch_losses.append(loss)
            
            if verbose and batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}: loss = {loss:.4f}")
        
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        return avg_loss
    
    def evaluate(
        self,
        dataloader,
        context_embeddings_list: Optional[List[mx.array]] = None,
        verbose: bool = True
    ) -> float:
        """
        Evaluate the model.
        
        Args:
            dataloader: Data loader yielding batches
            context_embeddings_list: List of context embeddings for D2L
            verbose: Whether to show progress bar
        
        Returns:
            Average loss
        """
        self.model.eval()
        epoch_losses = []
        
        iterator = enumerate(dataloader)
        if verbose:
            iterator = tqdm(iterator, total=len(dataloader), desc="Evaluating")
        
        for batch_idx, batch in iterator:
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            targets = batch["labels"]
            
            context_embeddings = None
            if self.lora_type == "doc2lora" and context_embeddings_list is not None:
                start_idx = batch_idx * dataloader.batch_size
                end_idx = min(start_idx + dataloader.batch_size, len(context_embeddings_list))
                context_embeddings = mx.stack(context_embeddings_list[start_idx:end_idx])
            
            loss = self.eval_step(input_ids, attention_mask, targets, context_embeddings)
            epoch_losses.append(loss)
        
        avg_loss = sum(epoch_losses) / len(epoch_losses)
        self.eval_losses.append(avg_loss)
        return avg_loss
    
    def train(
        self,
        train_dataloader,
        eval_dataloader,
        num_epochs: int = 3,
        context_embeddings_list: Optional[List[mx.array]] = None,
        eval_context_embeddings: Optional[List[mx.array]] = None,
        save_best: bool = True,
        verbose: bool = True
    ) -> Dict:
        """
        Full training loop.
        
        Args:
            train_dataloader: Training data loader
            eval_dataloader: Evaluation data loader
            num_epochs: Number of epochs
            context_embeddings_list: Context embeddings for training
            eval_context_embeddings: Context embeddings for evaluation
            save_best: Whether to track and return best model
            verbose: Whether to show progress
        
        Returns:
            Training history
        """
        best_eval_loss = float('inf')
        best_params = None
        history = {"train_loss": [], "eval_loss": [], "best_eval_loss": float('inf')}
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            start_time = time.time()
            
            # Training
            train_loss = self.train_epoch(
                train_dataloader,
                context_embeddings_list,
                verbose=verbose
            )
            
            # Evaluation
            eval_loss = self.evaluate(
                eval_dataloader,
                eval_context_embeddings,
                verbose=verbose
            )
            
            epoch_time = time.time() - start_time
            
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Eval Loss: {eval_loss:.4f}")
            print(f"  Epoch Time: {epoch_time:.2f}s")
            
            history["train_loss"].append(train_loss)
            history["eval_loss"].append(eval_loss)
            
            # Save best model
            if save_best and eval_loss < best_eval_loss:
                best_eval_loss = eval_loss
                best_params = self.model.parameters()
                history["best_eval_loss"] = best_eval_loss
                print(f"  ✓ New best model (eval_loss = {eval_loss:.4f})")
        
        # Restore best parameters
        if best_params is not None:
            nn.utils.load_weights(self.model, best_params)
            print(f"\nRestored best model with eval_loss = {best_eval_loss:.4f}")
        
        return history


def create_dataloader(
    input_ids: mx.array,
    attention_mask: mx.array,
    labels: mx.array,
    batch_size: int = 4,
    shuffle: bool = True
):
    """
    Create a simple dataloader from arrays.
    
    Args:
        input_ids: Input token ids
        attention_mask: Attention mask
        labels: Target labels
        batch_size: Batch size
        shuffle: Whether to shuffle
    
    Returns:
        List of batches
    """
    dataset_size = input_ids.shape[0]
    indices = mx.arange(dataset_size)
    
    if shuffle:
        indices = mx.random.permutation(indices)
    
    batches = []
    for start_idx in range(0, dataset_size, batch_size):
        end_idx = min(start_idx + batch_size, dataset_size)
        batch_indices = indices[start_idx:end_idx]
        
        batch = {
            "input_ids": input_ids[batch_indices],
            "attention_mask": attention_mask[batch_indices],
            "labels": labels[batch_indices]
        }
        batches.append(batch)
    
    return batches
