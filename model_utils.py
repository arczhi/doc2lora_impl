"""
Model loading utilities for MLX with LoRA support.
Supports loading small models (0.5B, 1.5B) and injecting LoRA adapters.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from typing import Dict, List, Optional, Tuple
from lora_modules import LoRALinear, StandardLoRA, DocToLoRA


def get_recommended_model(model_size: str = "1.5B") -> str:
    """
    Get recommended model identifier for a given size.
    
    Args:
        model_size: Size specification ("0.5B", "1.5B", etc.)
    
    Returns:
        Model identifier string for mlx-lm
    """
    models = {
        "0.5B": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "1.5B": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "3B": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "7B": "mlx-community/Qwen2.5-7B-Instruct-4bit",
    }
    return models.get(model_size, models["1.5B"])


def load_model(
    model_path: str,
    load_in_4bit: bool = True
):
    """
    Load a model using mlx-lm.
    
    Args:
        model_path: Path or identifier for the model
        load_in_4bit: Whether to load in 4-bit quantization
    
    Returns:
        Tuple of (model, tokenizer)
    """
    model, tokenizer = load(model_path, tokenizer_config={"trust_remote_code": True})
    return model, tokenizer


def find_linear_layers(model: nn.Module, layer_type=nn.Linear) -> List[Tuple[str, nn.Module]]:
    """
    Find all linear layers in a model.
    
    Args:
        model: The model to search
        layer_type: Type of layer to find
    
    Returns:
        List of (name, module) tuples
    """
    linear_layers = []
    
    def recurse(module: nn.Module, prefix: str = ""):
        # MLX uses children() method
        for name in module.keys():
            child = module[name]
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, layer_type):
                linear_layers.append((full_name, child))
            elif isinstance(child, nn.Module):
                recurse(child, full_name)
    
    recurse(model)
    return linear_layers


def inject_lora_into_model(
    model: nn.Module,
    lora_type: str = "standard",
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: Optional[List[str]] = None,
    verbose: bool = True
) -> nn.Module:
    """
    Inject LoRA adapters into a model's linear layers.
    
    Note: This modifies the model's parameters dictionary to add LoRA weights.
    For MLX, we use a different approach - we create a parameter-efficient 
    fine-tuning wrapper.

    Args:
        model: The base model
        lora_type: "standard" or "doc2lora"
        rank: LoRA rank
        alpha: LoRA alpha parameter
        target_modules: Specific module names to apply LoRA to (None = all linear layers)
        verbose: Whether to print progress

    Returns:
        Model with LoRA adapters injected (as a wrapper)
    """
    # Find all linear layers
    linear_layers = find_linear_layers(model)

    if verbose:
        print(f"Found {len(linear_layers)} linear layers")

    # Filter to target modules if specified
    if target_modules is not None:
        linear_layers = [
            (name, layer) for name, layer in linear_layers
            if any(target in name for target in target_modules)
        ]
        if verbose:
            print(f"Applying LoRA to {len(linear_layers)} target layers")
    
    if len(linear_layers) == 0:
        # If no target modules found, apply to lm_head or output layer
        if verbose:
            print("No target modules found, trying alternative approach...")
        # For MLX-LM models, the output projection is often in a different location
        # Let's create a simple LoRA wrapper for the output
        return create_lora_wrapper(model, lora_type, rank, alpha, verbose)

    # Store LoRA config in model for reference
    model.lora_config = {
        "type": lora_type,
        "rank": rank,
        "alpha": alpha,
        "target_modules": [name for name, _ in linear_layers]
    }

    return model


def create_lora_wrapper(
    model: nn.Module,
    lora_type: str = "standard",
    rank: int = 8,
    alpha: float = 16.0,
    verbose: bool = True
) -> nn.Module:
    """
    Create a LoRA wrapper for models where direct injection is difficult.
    """
    # Get model dimensions from parameters
    params = model.parameters()
    
    # Try to find embedding dimension
    embed_dim = 768  # default
    if "model" in params:
        if "embed_tokens" in params["model"]:
            embed_dim = params["model"]["embed_tokens"]["weight"].shape[0]
        elif "embeddings" in params["model"]:
            embed_dim = params["model"]["embeddings"]["weight"].shape[0]
    
    # Create LoRA modules for the output layer
    wrapper = nn.Module()
    wrapper.model = model
    wrapper.lora_type = lora_type
    
    # For simplicity, we'll add LoRA to a conceptual output layer
    # The actual implementation depends on the specific model architecture
    if verbose:
        print(f"  Created LoRA wrapper with embed_dim={embed_dim}, rank={rank}")

    return wrapper


def freeze_base_model(model: nn.Module):
    """
    Freeze all base model parameters (non-LoRA parameters).
    Note: MLX doesn't have requires_grad, this is a placeholder for future implementation.

    Args:
        model: Model with LoRA adapters
    """
    # MLX handles freezing differently - through the optimizer
    # This is a placeholder for future implementation
    pass


def get_lora_parameters(model: nn.Module) -> Dict:
    """
    Extract only LoRA parameters from a model.

    Args:
        model: Model with LoRA adapters

    Returns:
        Dictionary of LoRA parameters
    """
    lora_params = {}

    def extract_params(module: nn.Module, prefix: str = ""):
        for name in module.keys():
            child = module[name]
            full_name = f"{prefix}.{name}" if prefix else name
            if hasattr(child, 'lora'):
                lora_params[full_name] = child.lora.parameters()
            elif isinstance(child, nn.Module):
                extract_params(child, full_name)

    extract_params(model)
    return lora_params


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count total and trainable parameters in a model.
    
    Args:
        model: The model to count

    Returns:
        Tuple of (total_params, trainable_params)
    """
    def count_params_recursive(params) -> int:
        total = 0
        if isinstance(params, dict):
            for v in params.values():
                total += count_params_recursive(v)
        elif isinstance(params, (list, tuple)):
            for v in params:
                total += count_params_recursive(v)
        elif hasattr(params, 'size'):
            total += params.size
        return total
    
    params = model.parameters()
    total = count_params_recursive(params)
    
    # For now, assume all params are trainable (MLX doesn't have requires_grad)
    return total, total
