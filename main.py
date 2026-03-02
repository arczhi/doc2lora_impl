#!/usr/bin/env python3
"""
Main script to compare Standard LoRA vs Doc-to-LoRA (D2L).

This script:
1. Loads a small model (0.5B or 1.5B)
2. Injects LoRA adapters (both standard and D2L)
3. Trains both methods on the same data
4. Compares their performance

Usage:
    python main.py --model-size 1.5B --lora-rank 8 --epochs 3
"""
import argparse
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
import json
from typing import Dict, List, Optional
from datetime import datetime

from lora_modules import StandardLoRA, DocToLoRA, LoRALinear
from model_utils import (
    load_model, 
    inject_lora_into_model, 
    get_recommended_model,
    count_parameters
)
from trainer import LoRATrainer, create_dataloader
from evaluator import LoRAEvaluator, save_comparison_results, print_comparison_summary


def prepare_training_data(
    tokenizer,
    samples: List[str],
    max_length: int = 256
) -> Dict:
    """
    Prepare training data from text samples.
    
    Args:
        tokenizer: Tokenizer
        samples: List of text samples
        max_length: Maximum sequence length
    
    Returns:
        Dictionary with input_ids, attention_mask, labels
    """
    all_input_ids = []
    
    # Tokenize each sample separately
    for sample in samples:
        encoded = tokenizer.encode(
            sample,
            return_tensors="mlx",
            truncation=True,
            max_length=max_length
        )
        input_ids = mx.array(encoded)
        
        # Pad or truncate to max_length
        if input_ids.shape[1] < max_length:
            pad_size = max_length - input_ids.shape[1]
            pad_ids = mx.zeros((1, pad_size), dtype=input_ids.dtype)
            input_ids = mx.concatenate([input_ids, pad_ids], axis=1)
        
        all_input_ids.append(input_ids)
    
    # Stack all samples
    input_ids = mx.concatenate(all_input_ids, axis=0)
    
    # Create attention mask and labels
    attention_mask = mx.where(input_ids != 0, 1, 0)
    labels = mx.array(input_ids.tolist())  # Language modeling: predict next token
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


def prepare_context_embeddings(
    context_text: str,
    tokenizer,
    embedding_dim: int = 768,
    num_tokens: int = 512
) -> mx.array:
    """
    Prepare context embeddings for D2L.
    
    Args:
        context_text: Context text
        tokenizer: Tokenizer
        embedding_dim: Embedding dimension
        num_tokens: Number of context tokens
    
    Returns:
        Context embeddings tensor
    """
    # Tokenize context
    encoded = tokenizer.encode(
        context_text,
        return_tensors="mlx",
        truncation=True,
        max_length=num_tokens
    )
    
    input_ids = mx.array(encoded)
    
    # Get embeddings from model (simplified: use one-hot encoding)
    # In practice, you'd use the model's embedding layer
    vocab_size = 32000  # Approximate vocab size
    input_ids_flat = input_ids.reshape(-1)
    
    # Create simple embeddings (in practice, use model.embed_tokens)
    embeddings = mx.random.normal((input_ids_flat.shape[0], embedding_dim))
    
    # Reshape to (batch=1, num_tokens, embedding_dim)
    num_actual_tokens = input_ids.shape[1]
    embeddings = embeddings.reshape(1, num_actual_tokens, embedding_dim)
    
    # Pad if necessary
    if embeddings.shape[1] < num_tokens:
        pad_size = num_tokens - embeddings.shape[1]
        pad_embeddings = mx.zeros((1, pad_size, embedding_dim))
        embeddings = mx.concatenate([embeddings, pad_embeddings], axis=1)
    
    return embeddings


def create_sample_data() -> List[str]:
    """Create sample training data."""
    # Sample QA-style data for demonstration
    samples = [
        "The capital of France is Paris. Paris is known for its museums, architecture, and culture.",
        "Water boils at 100 degrees Celsius at sea level. This is an important scientific fact.",
        "The human heart has four chambers: two atria and two ventricles. It pumps blood throughout the body.",
        "Photosynthesis is the process by which plants convert light energy into chemical energy.",
        "The speed of light is approximately 299,792,458 meters per second in a vacuum.",
        "William Shakespeare wrote many famous plays including Hamlet, Romeo and Juliet, and Macbeth.",
        "The Pythagorean theorem states that in a right triangle, a² + b² = c².",
        "DNA contains the genetic instructions for the development and function of living organisms.",
        "The Great Wall of China is one of the most impressive construction projects in history.",
        "Albert Einstein developed the theory of relativity, one of the pillars of modern physics.",
    ]
    
    # Repeat for more training data
    samples = samples * 10
    
    return samples


def main(args):
    """Main training and evaluation script."""
    print("="*60)
    print("Doc-to-LoRA vs Standard LoRA Comparison")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Model Size: {args.model_size}")
    print(f"  LoRA Rank: {args.lora_rank}")
    print(f"  LoRA Alpha: {args.lora_alpha}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Learning Rate: {args.lr}")
    
    # Load model
    print(f"\n📥 Loading model: {args.model_size}")
    model_path = get_recommended_model(args.model_size)
    
    if args.use_local_model:
        model, tokenizer = load(args.model_path)
    else:
        model, tokenizer = load(model_path)
    
    print(f"✓ Model loaded")
    
    # Count base parameters
    total_params, _ = count_parameters(model)
    print(f"  Base parameters: {total_params:,}")
    
    # Prepare data
    print(f"\n📊 Preparing training data...")
    samples = create_sample_data()
    data = prepare_training_data(tokenizer, samples, max_length=args.max_length)
    
    # Split train/eval
    split_idx = int(len(data["input_ids"]) * 0.8)
    train_data = {
        "input_ids": data["input_ids"][:split_idx],
        "attention_mask": data["attention_mask"][:split_idx],
        "labels": data["labels"][:split_idx]
    }
    eval_data = {
        "input_ids": data["input_ids"][split_idx:],
        "attention_mask": data["attention_mask"][split_idx:],
        "labels": data["labels"][split_idx:]
    }
    
    print(f"  Train samples: {len(train_data['input_ids'])}")
    print(f"  Eval samples: {len(eval_data['input_ids'])}")
    
    # Create dataloaders
    train_dataloader = create_dataloader(
        train_data["input_ids"],
        train_data["attention_mask"],
        train_data["labels"],
        batch_size=args.batch_size
    )
    
    eval_dataloader = create_dataloader(
        eval_data["input_ids"],
        eval_data["attention_mask"],
        eval_data["labels"],
        batch_size=args.batch_size
    )
    
    # Prepare context embeddings for D2L
    context_text = """
    This is the context document that contains important information.
    The Doc-to-LoRA method should learn to extract relevant information from this context
    and use it to adapt the model's behavior for answering questions.
    
    Key facts from the context:
    - Paris is the capital of France
    - Water boils at 100°C at sea level
    - The human heart has four chambers
    - Photosynthesis converts light to chemical energy
    - The speed of light is ~300,000 km/s
    - Shakespeare wrote famous plays
    - The Pythagorean theorem: a² + b² = c²
    - DNA contains genetic instructions
    - The Great Wall of China is historic
    - Einstein developed relativity theory
    """
    
    print(f"\n🔧 Preparing context embeddings for D2L...")
    context_embeddings = prepare_context_embeddings(
        context_text,
        tokenizer,
        embedding_dim=768,
        num_tokens=512
    )
    print(f"  Context embeddings shape: {context_embeddings.shape}")
    
    # =========================================
    # Train Standard LoRA
    # =========================================
    print("\n" + "="*60)
    print("Training Standard LoRA")
    print("="*60)
    
    # Reload fresh model for standard LoRA
    if args.use_local_model:
        model_standard, _ = load(args.model_path)
    else:
        model_standard, _ = load(model_path)
    
    # Inject standard LoRA
    model_standard = inject_lora_into_model(
        model_standard,
        lora_type="standard",
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        target_modules=["lm_head"]  # Only apply to lm_head for demo
    )
    
    # Count LoRA parameters
    _, lora_params = count_parameters(model_standard)
    print(f"  LoRA parameters: {lora_params:,}")
    
    # Train
    trainer_standard = LoRATrainer(
        model_standard,
        lora_type="standard",
        learning_rate=args.lr,
        weight_decay=args.weight_decay
    )
    
    history_standard = trainer_standard.train(
        train_dataloader,
        eval_dataloader,
        num_epochs=args.epochs,
        verbose=args.verbose
    )
    
    print(f"\n✓ Standard LoRA training complete")
    print(f"  Best eval loss: {history_standard['best_eval_loss']:.4f}")
    
    # =========================================
    # Train Doc-to-LoRA
    # =========================================
    print("\n" + "="*60)
    print("Training Doc-to-LoRA (D2L)")
    print("="*60)
    
    # Reload fresh model for D2L
    if args.use_local_model:
        model_d2l, _ = load(args.model_path)
    else:
        model_d2l, _ = load(model_path)
    
    # Inject D2L
    model_d2l = inject_lora_into_model(
        model_d2l,
        lora_type="doc2lora",
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        target_modules=["lm_head"],
        hidden_dim=256,
        num_context_tokens=512,
        embedding_dim=768
    )
    
    # Count D2L parameters
    _, d2l_params = count_parameters(model_d2l)
    print(f"  D2L parameters: {d2l_params:,}")
    
    # Train
    trainer_d2l = LoRATrainer(
        model_d2l,
        lora_type="doc2lora",
        learning_rate=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Prepare context embeddings list (one per sample for training)
    context_embeddings_list = [context_embeddings[0]] * len(train_data["input_ids"])
    eval_context_embeddings = [context_embeddings[0]] * len(eval_data["input_ids"])
    
    history_d2l = trainer_d2l.train(
        train_dataloader,
        eval_dataloader,
        num_epochs=args.epochs,
        context_embeddings_list=context_embeddings_list,
        eval_context_embeddings=eval_context_embeddings,
        verbose=args.verbose
    )
    
    print(f"\n✓ Doc-to-LoRA training complete")
    print(f"  Best eval loss: {history_d2l['best_eval_loss']:.4f}")
    
    # =========================================
    # Compare Results
    # =========================================
    print("\n" + "="*60)
    print("Comparison Results")
    print("="*60)
    
    print(f"\n📈 Training Loss:")
    print(f"   Standard LoRA: {history_standard['train_loss'][-1]:.4f}")
    print(f"   Doc-to-LoRA:   {history_d2l['train_loss'][-1]:.4f}")
    
    print(f"\n📊 Evaluation Loss:")
    print(f"   Standard LoRA: {history_standard['eval_loss'][-1]:.4f}")
    print(f"   Doc-to-LoRA:   {history_d2l['eval_loss'][-1]:.4f}")
    
    print(f"\n🏆 Best Evaluation Loss:")
    print(f"   Standard LoRA: {history_standard['best_eval_loss']:.4f}")
    print(f"   Doc-to-LoRA:   {history_d2l['best_eval_loss']:.4f}")
    
    improvement = history_standard['best_eval_loss'] - history_d2l['best_eval_loss']
    improvement_pct = (improvement / history_standard['best_eval_loss']) * 100
    
    print(f"\n📊 Improvement: {improvement:.4f} ({improvement_pct:+.2f}%)")
    
    if improvement > 0:
        print("✓ Doc-to-LoRA performs better!")
    else:
        print("✓ Standard LoRA performs better!")
    
    # Save results
    results = {
        "config": {
            "model_size": args.model_size,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "epochs": args.epochs,
            "learning_rate": args.lr
        },
        "standard_lora": {
            "train_loss": history_standard["train_loss"],
            "eval_loss": history_standard["eval_loss"],
            "best_eval_loss": history_standard["best_eval_loss"],
            "parameters": lora_params
        },
        "doc2lora": {
            "train_loss": history_d2l["train_loss"],
            "eval_loss": history_d2l["eval_loss"],
            "best_eval_loss": history_d2l["best_eval_loss"],
            "parameters": d2l_params
        },
        "improvement": {
            "absolute": improvement,
            "percentage": improvement_pct
        },
        "timestamp": datetime.now().isoformat()
    }
    
    output_path = f"results_{args.model_size}_rank{args.lora_rank}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    save_comparison_results(results, output_path)
    
    print(f"\n{'='*60}")
    print("Experiment Complete!")
    print(f"{'='*60}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare Standard LoRA vs Doc-to-LoRA")
    
    parser.add_argument(
        "--model-size",
        type=str,
        default="1.5B",
        choices=["0.5B", "1.5B", "3B", "7B"],
        help="Model size to use"
    )
    
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to local model (overrides --model-size)"
    )
    
    parser.add_argument(
        "--use-local-model",
        action="store_true",
        help="Use local model path"
    )
    
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=8,
        help="LoRA rank"
    )
    
    parser.add_argument(
        "--lora-alpha",
        type=float,
        default=16.0,
        help="LoRA alpha parameter"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Training batch size"
    )
    
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Weight decay"
    )
    
    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
        help="Maximum sequence length"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Show verbose output"
    )
    
    args = parser.parse_args()
    
    main(args)
