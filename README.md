# Doc-to-LoRA (D2L) Implementation in MLX

Implementation of **Doc-to-LoRA** (D2L) from [arXiv:2602.15902](https://arxiv.org/abs/2602.15902) using Apple's MLX framework, with comparison to standard LoRA.

## Overview

**Doc-to-LoRA** is a hypernetwork that generates LoRA adapters from input context in a single forward pass. Unlike standard LoRA which requires gradient-based fine-tuning, D2L performs approximate context distillation dynamically.

### Key Differences

| Standard LoRA | Doc-to-LoRA |
|--------------|-------------|
| Trained via gradient descent | Hypernetwork generates weights |
| Static after training | Dynamic adapter generation |
| Per-task fine-tuning | Meta-learned from contexts |
| No context awareness | Context-aware adaptation |

## Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run Tests

```bash
source venv/bin/activate
python test_interactive.py --data-file training_data/training_data.txt --model-size 0.5B --epochs 5 --lora-rank 16 --lora-alpha 16
```

## Project Structure

```
doc2lora/
├── lora_modules.py      # LoRA implementations (Standard & D2L)
├── model_utils.py       # Model loading utilities
├── trainer.py           # Training loop
├── evaluator.py         # Evaluation utilities
├── main_simple.py       # Main comparison script
├── test_lora.py         # Unit tests
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## API Usage

### Standard LoRA

```python
from lora_modules import StandardLoRA
import mlx.core as mx

# Create LoRA module
lora = StandardLoRA(
    in_features=768,
    out_features=768,
    rank=8,
    alpha=16.0
)

# Apply to base weight
output = lora(x, base_weight)
```

### Doc-to-LoRA

```python
from lora_modules import DocToLoRA
import mlx.core as mx

# Create D2L module
d2l = DocToLoRA(
    in_features=768,
    out_features=768,
    rank=8,
    alpha=16.0,
    hidden_dim=256,
    num_context_tokens=512,
    embedding_dim=768
)

# Generate LoRA weights from context
context_embeddings = mx.random.normal((1, 512, 768))  # (batch, tokens, dim)
lora_A, lora_B = d2l.generate_lora_weights(context_embeddings)

# Apply D2L adaptation
output = d2l(x, base_weight, context_embeddings=context_embeddings)
```

## Configuration Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--model-size` | 0.5B | Model size (0.5B, 1.5B) |
| `--lora-rank` | 8 | LoRA rank |
| `--epochs` | 3 | Training epochs |
| `--lr` | 1e-4 | Learning rate |

## Expected Results

Based on the paper, Doc-to-LoRA should show:
- **Faster adaptation** to new contexts (single forward pass)
- **Better performance** on long-context tasks
- **Reduced memory** consumption during inference
- **Comparable or better** accuracy vs standard LoRA with limited compute

## Requirements

- Python 3.10+
- macOS with Apple Silicon (for MLX)
- mlx >= 0.20.0
- mlx-lm >= 0.20.0

## References

- [Doc-to-LoRA Paper](https://arxiv.org/abs/2602.15902)
- [MLX Framework](https://ml-explore.github.io/mlx/)
- [MLX-LM](https://github.com/ml-explore/mlx-examples)

## License

MIT
