"""
LoRA modules for MLX - Standard LoRA and Doc-to-LoRA (D2L) implementations
"""
import mlx.core as mx
import mlx.nn as nn
from typing import Optional, Tuple


class StandardLoRA(nn.Module):
    """
    Standard LoRA implementation for MLX.
    
    LoRA adds low-rank adaptation matrices to frozen weight matrices:
    W' = W + α * B * A
    
    where A and B are trainable low-rank matrices.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        bias: bool = False
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        
        # LoRA matrices: A (in_features x rank), B (rank x out_features)
        scale = 1.0 / mx.sqrt(rank)
        self.lora_A = mx.random.normal((in_features, rank)) * scale
        self.lora_B = mx.zeros((rank, out_features))
        
        # Optional bias
        if bias:
            self.bias = mx.zeros((out_features,))
        else:
            self.bias = None
    
    def __call__(self, x: mx.array, base_weight: mx.array) -> mx.array:
        """
        Apply LoRA adaptation to the base weight.
        
        Args:
            x: Input tensor
            base_weight: Frozen base weight matrix (in_features x out_features)
        
        Returns:
            Output with LoRA adaptation applied
        """
        # Apply LoRA: output = x @ W + x @ (B @ A) * (alpha / rank)
        # First compute base output
        base_output = x @ base_weight
        
        # Compute LoRA branch: x @ A @ B
        # A: (in_features, rank), B: (rank, out_features)
        # x @ A: (batch, in_features) @ (in_features, rank) = (batch, rank)
        # (x @ A) @ B: (batch, rank) @ (rank, out_features) = (batch, out_features)
        lora_output = (x @ self.lora_A) @ self.lora_B
        
        # Scale and combine
        output = base_output + lora_output * (self.alpha / self.rank)
        
        if self.bias is not None:
            output = output + self.bias
        
        return output
    
    def parameters(self):
        """Return trainable parameters (LoRA matrices only)"""
        params = {"lora_A": self.lora_A, "lora_B": self.lora_B}
        if self.bias is not None:
            params["bias"] = self.bias
        return params


class DocToLoRA(nn.Module):
    """
    Doc-to-LoRA (D2L) - A hypernetwork that generates LoRA adapters from context.
    
    Given an input context/prompt, D2L generates LoRA weights in a single forward pass,
    enabling context distillation without re-consuming the original context.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        hidden_dim: int = 256,
        num_context_tokens: int = 512,
        embedding_dim: int = 768
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.num_context_tokens = num_context_tokens
        
        # Context encoder: processes input context tokens
        self.context_encoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        
        # Hypernetwork that generates LoRA A matrix
        self.hypernet_A = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_features * rank)
        )
        
        # Hypernetwork that generates LoRA B matrix
        self.hypernet_B = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, rank * out_features)
        )
        
        # Pooling layer to aggregate context token representations
        self.pooling = nn.Linear(num_context_tokens, 1)
    
    def encode_context(self, context_embeddings: mx.array) -> mx.array:
        """
        Encode context embeddings into a single representation.
        
        Args:
            context_embeddings: Tensor of shape (batch, num_tokens, embedding_dim)
        
        Returns:
            Context representation of shape (batch, hidden_dim)
        """
        # Encode each token
        encoded = self.context_encoder(context_embeddings)  # (batch, num_tokens, hidden_dim)
        
        # Pool across tokens
        pooled = mx.transpose(encoded, (0, 2, 1))  # (batch, hidden_dim, num_tokens)
        pooled = self.pooling(pooled)  # (batch, hidden_dim, 1)
        pooled = mx.squeeze(pooled, axis=-1)  # (batch, hidden_dim)
        
        return pooled
    
    def generate_lora_weights(self, context_embeddings: mx.array) -> Tuple[mx.array, mx.array]:
        """
        Generate LoRA weights from context embeddings.
        
        Args:
            context_embeddings: Tensor of shape (batch, num_tokens, embedding_dim)
        
        Returns:
            Tuple of (lora_A, lora_B) matrices
        """
        # Encode context
        context_rep = self.encode_context(context_embeddings)
        
        # Generate LoRA matrices
        lora_A_flat = self.hypernet_A(context_rep)  # (batch, in_features * rank)
        lora_B_flat = self.hypernet_B(context_rep)  # (batch, rank * out_features)
        
        # Reshape to matrix form
        lora_A = mx.reshape(lora_A_flat, (-1, self.in_features, self.rank))
        lora_B = mx.reshape(lora_B_flat, (-1, self.rank, self.out_features))
        
        # Scale initialization for B
        lora_B = lora_B * 0.0
        
        return lora_A, lora_B
    
    def __call__(
        self, 
        x: mx.array, 
        base_weight: mx.array,
        context_embeddings: Optional[mx.array] = None
    ) -> mx.array:
        """
        Apply Doc-to-LoRA adaptation.
        
        Args:
            x: Input tensor
            base_weight: Frozen base weight matrix
            context_embeddings: Optional context embeddings. If None, uses stored context.
        
        Returns:
            Output with D2L adaptation applied
        """
        if context_embeddings is None:
            raise ValueError("context_embeddings must be provided for D2L")
        
        # Generate LoRA weights from context
        lora_A, lora_B = self.generate_lora_weights(context_embeddings)
        
        # Handle batch dimension
        if x.ndim == 2:
            x = mx.expand_dims(x, axis=0)  # Add batch dim
            squeeze_output = True
        else:
            squeeze_output = False
        
        batch_size = x.shape[0]
        
        # Compute LoRA update for each sample in batch
        outputs = []
        for i in range(batch_size):
            # Apply LoRA: x @ W + x @ A @ B * (alpha / rank)
            base_output = x[i] @ base_weight
            lora_output = (x[i] @ lora_A[i]) @ lora_B[i]
            output = base_output + lora_output * (self.alpha / self.rank)
            outputs.append(output)
        
        output = mx.stack(outputs, axis=0)
        
        if squeeze_output and output.shape[0] == 1:
            output = mx.squeeze(output, axis=0)
        
        return output
    
    def parameters(self):
        """Return trainable parameters (hypernetwork weights)"""
        return {
            "context_encoder": self.context_encoder.parameters(),
            "hypernet_A": self.hypernet_A.parameters(),
            "hypernet_B": self.hypernet_B.parameters(),
            "pooling": self.pooling.parameters()
        }


class LoRALinear(nn.Module):
    """
    Linear layer with LoRA adaptation support.
    Wraps a base linear layer with LoRA capability.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 16.0,
        lora_type: str = "standard",
        **kwargs
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.lora_type = lora_type
        
        # Base linear layer (frozen during LoRA training)
        self.linear = nn.Linear(in_features, out_features)
        
        # LoRA adapter
        if lora_type == "standard":
            self.lora = StandardLoRA(in_features, out_features, rank, alpha, **kwargs)
        elif lora_type == "doc2lora":
            self.lora = DocToLoRA(in_features, out_features, rank, alpha, **kwargs)
        else:
            raise ValueError(f"Unknown lora_type: {lora_type}")
    
    def __call__(self, x: mx.array, **kwargs) -> mx.array:
        """Forward pass with LoRA adaptation"""
        # Get base weight (frozen)
        base_weight = self.linear.weight.T  # MLX uses (out, in), we need (in, out)
        
        # Apply LoRA
        if self.lora_type == "doc2lora":
            return self.lora(x, base_weight, **kwargs)
        else:
            return self.lora(x, base_weight)
    
    def parameters(self):
        """Return only LoRA parameters for training"""
        return self.lora.parameters()
