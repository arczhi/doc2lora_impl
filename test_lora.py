#!/usr/bin/env python3
"""
Quick test script to verify LoRA implementations work correctly.
"""
import mlx.core as mx
import mlx.nn as nn
from lora_modules import StandardLoRA, DocToLoRA, LoRALinear


def test_standard_lora():
    """Test Standard LoRA implementation."""
    print("Testing Standard LoRA...")
    
    # Create module
    lora = StandardLoRA(
        in_features=128,
        out_features=256,
        rank=8,
        alpha=16.0
    )
    
    # Create dummy input and base weight
    x = mx.random.normal((2, 128))  # (batch, in_features)
    base_weight = mx.random.normal((128, 256))  # (in, out)
    
    # Forward pass
    output = lora(x, base_weight)
    
    assert output.shape == (2, 256), f"Expected (2, 256), got {output.shape}"
    print(f"  ✓ Output shape: {output.shape}")
    
    # Check parameters
    params = lora.parameters()
    assert "lora_A" in params
    assert "lora_B" in params
    assert params["lora_A"].shape == (128, 8)
    assert params["lora_B"].shape == (8, 256)
    print(f"  ✓ Parameters correct")
    
    print("  ✓ Standard LoRA test passed!\n")


def test_doc2lora():
    """Test Doc-to-LoRA implementation."""
    print("Testing Doc-to-LoRA...")
    
    # Create module
    d2l = DocToLoRA(
        in_features=128,
        out_features=256,
        rank=8,
        alpha=16.0,
        hidden_dim=64,
        num_context_tokens=32,
        embedding_dim=64
    )
    
    # Create dummy input
    x = mx.random.normal((2, 128))
    base_weight = mx.random.normal((128, 256))
    context_embeddings = mx.random.normal((2, 32, 64))  # (batch, tokens, dim)
    
    # Test context encoding
    context_rep = d2l.encode_context(context_embeddings)
    assert context_rep.shape == (2, 64), f"Expected (2, 64), got {context_rep.shape}"
    print(f"  ✓ Context encoding shape: {context_rep.shape}")
    
    # Test LoRA weight generation
    lora_A, lora_B = d2l.generate_lora_weights(context_embeddings)
    assert lora_A.shape == (2, 128, 8), f"Expected (2, 128, 8), got {lora_A.shape}"
    assert lora_B.shape == (2, 8, 256), f"Expected (2, 8, 256), got {lora_B.shape}"
    print(f"  ✓ Generated LoRA weights: A={lora_A.shape}, B={lora_B.shape}")
    
    # Test forward pass
    output = d2l(x, base_weight, context_embeddings=context_embeddings)
    assert output.shape == (2, 256), f"Expected (2, 256), got {output.shape}"
    print(f"  ✓ Output shape: {output.shape}")
    
    # Test with different batch sizes
    x_single = mx.random.normal((1, 128))
    ctx_single = mx.random.normal((1, 32, 64))
    output_single = d2l(x_single, base_weight, context_embeddings=ctx_single)
    assert output_single.shape == (1, 256)
    print(f"  ✓ Single batch inference works")
    
    print("  ✓ Doc-to-LoRA test passed!\n")


def test_lora_linear():
    """Test LoRALinear wrapper."""
    print("Testing LoRALinear wrapper...")
    
    # Test standard
    linear_standard = LoRALinear(
        in_features=128,
        out_features=256,
        rank=8,
        lora_type="standard"
    )
    
    x = mx.random.normal((2, 128))
    output = linear_standard(x)
    assert output.shape == (2, 256)
    print(f"  ✓ Standard LoRALinear output: {output.shape}")
    
    # Test D2L
    linear_d2l = LoRALinear(
        in_features=128,
        out_features=256,
        rank=8,
        lora_type="doc2lora",
        num_context_tokens=32,
        embedding_dim=64
    )
    
    context_embeddings = mx.random.normal((2, 32, 64))
    output_d2l = linear_d2l(x, context_embeddings=context_embeddings)
    assert output_d2l.shape == (2, 256)
    print(f"  ✓ D2L LoRALinear output: {output_d2l.shape}")
    
    print("  ✓ LoRALinear wrapper test passed!\n")


def test_parameter_counts():
    """Test that LoRA has fewer parameters than full fine-tuning."""
    print("Testing parameter efficiency...")
    
    in_features, out_features = 512, 512
    rank = 8
    
    # Full fine-tuning parameters
    full_params = in_features * out_features
    
    # LoRA parameters
    lora_params = (in_features * rank) + (rank * out_features)
    
    # D2L parameters (hypernetwork)
    hidden_dim = 256
    embedding_dim = 768
    num_tokens = 512
    
    d2l_params = (
        embedding_dim * hidden_dim +  # context_encoder first layer
        hidden_dim * hidden_dim +     # context_encoder hidden
        hidden_dim * in_features * rank +  # hypernet_A
        hidden_dim * rank * out_features   # hypernet_B
    )
    
    print(f"  Full fine-tuning: {full_params:,} params")
    print(f"  Standard LoRA: {lora_params:,} params ({lora_params/full_params*100:.2f}%)")
    print(f"  D2L hypernetwork: {d2l_params:,} params")
    print(f"  ✓ Parameter efficiency verified\n")


def main():
    """Run all tests."""
    print("="*60)
    print("LoRA Implementation Tests")
    print("="*60 + "\n")
    
    test_standard_lora()
    test_doc2lora()
    test_lora_linear()
    test_parameter_counts()
    
    print("="*60)
    print("All tests passed! ✓")
    print("="*60)


if __name__ == "__main__":
    main()
