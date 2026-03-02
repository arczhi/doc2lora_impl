#!/usr/bin/env python3
"""
Interactive Test: Standard LoRA vs Doc-to-LoRA (D2L).

This script:
1. Loads a TXT file as training data
2. Trains both Standard LoRA and Doc-to-LoRA on the same data
3. Saves the trained adapters
4. Allows interactive chat to compare both models' knowledge understanding

Usage:
    # Train both methods and compare interactively
    python test_interactive.py --data-file document.txt --model-size 0.5B

    # Chat with a saved adapter
    python test_interactive.py --chat --adapter-path adapters_standard_xxx/
    python test_interactive.py --chat --adapter-path adapters_d2l_xxx/ --d2l --context-file document.txt
"""
import argparse
import random
import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import Adam
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load, generate
from mlx_lm.lora import linear_to_lora_layers
from mlx_lm.sample_utils import make_sampler
import json
import os
from datetime import datetime
from typing import List


# ============================================================
# Data Loading & Preparation
# ============================================================

def load_text_from_file(file_path: str) -> str:
    """Load text content from a file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def prepare_training_sequences(
    text: str, tokenizer, seq_length: int = 256, stride: int = 128
) -> mx.array:
    """
    Prepare overlapping token sequences for language modeling.

    Returns:
        mx.array of shape (num_sequences, seq_length + 1)
        Each row: seq_length input tokens + 1 target token
    """
    tokens = tokenizer.encode(text)

    sequences = []
    for i in range(0, max(1, len(tokens) - seq_length), stride):
        seq = tokens[i : i + seq_length + 1]
        if len(seq) == seq_length + 1:
            sequences.append(seq)

    # Fallback: if text is too short, pad one sequence
    if not sequences and tokens:
        eos = getattr(tokenizer, "eos_token_id", None) or 0
        seq = tokens[: seq_length + 1]
        seq = seq + [eos] * (seq_length + 1 - len(seq))
        sequences.append(seq)

    if not sequences:
        raise ValueError("无法从文本中生成训练序列，请检查数据文件")

    return mx.array(sequences)


# ============================================================
# LoRA Trainer
# ============================================================

class LoRATrainer:
    """Simple, correct LoRA trainer for MLX."""

    def __init__(self, model, tokenizer, learning_rate: float = 2e-5):
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = Adam(learning_rate=learning_rate)
        self.history = {
            "train_loss": [],
            "eval_loss": [],
            "best_eval_loss": float("inf"),
        }

    # ----- core loss -----
    @staticmethod
    def _compute_loss(model, input_ids, targets):
        """Cross-entropy loss for next-token prediction."""
        outputs = model(input_ids)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs

        # logits: (B, T, V),  targets: (B, T)
        B, T, V = logits.shape
        logits_flat = logits.reshape(-1, V)
        targets_flat = targets.reshape(-1)

        # Align lengths (safety)
        min_len = min(logits_flat.shape[0], targets_flat.shape[0])
        loss = mx.mean(
            nn.losses.cross_entropy(
                logits_flat[:min_len], targets_flat[:min_len]
            )
        )
        return loss

    # ----- single steps -----
    def train_step(self, input_ids, targets):
        """One gradient-update step. Returns scalar loss."""
        loss_grad_fn = nn.value_and_grad(
            self.model,
            lambda m: self._compute_loss(m, input_ids, targets),
        )
        loss, grads = loss_grad_fn(self.model)

        # Gradient clipping (element-wise)
        grads = tree_map(
            lambda g: mx.clip(g, -1.0, 1.0) if isinstance(g, mx.array) else g,
            grads,
        )

        self.optimizer.update(self.model, grads)
        mx.eval(self.model.parameters(), self.optimizer.state)

        return loss.item()

    def eval_step(self, input_ids, targets):
        """One evaluation step (no gradients). Returns scalar loss."""
        outputs = self.model(input_ids)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        B, T, V = logits.shape
        logits_flat = logits.reshape(-1, V)
        targets_flat = targets.reshape(-1)
        min_len = min(logits_flat.shape[0], targets_flat.shape[0])
        loss = mx.mean(
            nn.losses.cross_entropy(
                logits_flat[:min_len], targets_flat[:min_len]
            )
        )
        mx.eval(loss)
        return loss.item()

    # ----- full training loop -----
    def train(
        self,
        train_data: mx.array,
        eval_data: mx.array,
        num_epochs: int = 3,
        batch_size: int = 4,
    ) -> dict:
        """
        Train for `num_epochs`.

        Args:
            train_data: (N, seq_length+1) – includes the target token at the end
            eval_data:  (M, seq_length+1)
        """
        for epoch in range(num_epochs):
            # ---- training ----
            self.model.train()
            epoch_losses = []

            indices = list(range(len(train_data)))
            random.shuffle(indices)
            indices = mx.array(indices)

            for start in range(0, len(train_data), batch_size):
                batch_idx = indices[start : start + batch_size]
                batch = train_data[batch_idx]

                input_ids = batch[:, :-1]
                targets = batch[:, 1:]

                loss = self.train_step(input_ids, targets)
                epoch_losses.append(loss)

                step = start // batch_size
                if step % 10 == 0:
                    print(f"    batch {step}: loss = {loss:.4f}")

            avg_train = sum(epoch_losses) / len(epoch_losses)
            self.history["train_loss"].append(avg_train)

            # ---- evaluation ----
            self.model.eval()
            eval_losses = []
            for start in range(0, len(eval_data), batch_size):
                batch = eval_data[start : start + batch_size]
                input_ids = batch[:, :-1]
                targets = batch[:, 1:]
                loss = self.eval_step(input_ids, targets)
                eval_losses.append(loss)

            avg_eval = (
                sum(eval_losses) / len(eval_losses) if eval_losses else 0.0
            )
            self.history["eval_loss"].append(avg_eval)

            if avg_eval < self.history["best_eval_loss"]:
                self.history["best_eval_loss"] = avg_eval

            print(
                f"  Epoch {epoch + 1}/{num_epochs}:  "
                f"train_loss = {avg_train:.4f},  eval_loss = {avg_eval:.4f}"
            )

        return self.history


# ============================================================
# Adapter Save / Load
# ============================================================

def save_adapter(model, save_dir: str, adapter_type: str, config: dict):
    """Save LoRA adapter weights and config to *save_dir*."""
    os.makedirs(save_dir, exist_ok=True)

    # Config
    metadata = {
        "adapter_type": adapter_type,
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # Trainable weights (LoRA only)
    weights = dict(tree_flatten(model.trainable_parameters()))
    if weights:
        path = os.path.join(save_dir, "adapter_weights.npz")
        mx.savez(path, **weights)
        print(f"  ✓ 保存了 {len(weights)} 组参数 → {save_dir}")
    else:
        print("  ⚠️  未找到可训练参数")


def load_adapter_weights(model, adapter_dir: str):
    """Load LoRA adapter weights from *adapter_dir* into *model*."""
    weights_path = os.path.join(adapter_dir, "adapter_weights.npz")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"权重文件不存在: {weights_path}")

    weights = mx.load(weights_path)
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())
    print(f"  ✓ 已加载适配器 ← {adapter_dir}")


# ============================================================
# Chat / Generation Utilities
# ============================================================

def _generate_response(
    model, tokenizer, prompt_text: str,
    max_tokens: int = 200, temperature: float = 0.7,
) -> str:
    """Call mlx_lm.generate and return the generated string."""
    sampler = make_sampler(temp=temperature)
    response = generate(
        model,
        tokenizer,
        prompt=prompt_text,
        max_tokens=max_tokens,
        verbose=False,
        sampler=sampler,
    )
    return response


def chat_with_model(
    model, tokenizer, model_name: str,
    system_prompt: str = "You are a helpful assistant.",
    max_tokens: int = 200,
    temperature: float = 0.7,
):
    """Interactive chat loop. Returns 'quit' or 'switch'."""
    print(f"\n{'=' * 60}")
    print(f"💬 与 {model_name} 对话")
    print(f"{'=' * 60}")
    print("输入 'quit' 退出, 'switch' 切换模型")
    print(f"{'=' * 60}\n")

    while True:
        try:
            user_input = input("👤 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return "quit"

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            return "quit"
        if user_input.lower() == "switch":
            return "switch"

        # Build prompt via chat template
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            prompt_text = (
                f"System: {system_prompt}\nUser: {user_input}\nAssistant:"
            )

        print(f"🤖 {model_name}: ", end="", flush=True)
        try:
            resp = _generate_response(
                model, tokenizer, prompt_text,
                max_tokens=max_tokens, temperature=temperature,
            )
            print(resp)
        except Exception as e:
            print(f"\n  ❌ 生成出错: {e}")
        print()


def compare_side_by_side(
    model_std, model_d2l, tokenizer,
    context_text: str,
    max_tokens: int = 200,
    temperature: float = 0.7,
):
    """Ask the same question to both models and print results."""
    print(f"\n{'=' * 60}")
    print("💬 并排对比 — 同时提问两个模型")
    print(f"{'=' * 60}")
    print("输入 'quit' 退出\n")

    sys_std = "你是一个有帮助的助手。请根据你所知道的信息回答问题。"
    sys_d2l = (
        "你是一个有帮助的助手。请根据以下参考资料回答问题：\n\n"
        + context_text[:2000]
    )

    while True:
        try:
            q = input("👤 问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            break

        for tag, model, sys_prompt in [
            ("Standard LoRA", model_std, sys_std),
            ("Doc-to-LoRA", model_d2l, sys_d2l),
        ]:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": q},
            ]
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                prompt_text = (
                    f"System: {sys_prompt}\nUser: {q}\nAssistant:"
                )

            print(f"\n📌 {tag}: ", end="", flush=True)
            try:
                resp = _generate_response(
                    model, tokenizer, prompt_text,
                    max_tokens=max_tokens, temperature=temperature,
                )
                print(resp)
            except Exception as e:
                print(f"❌ {e}")

        print()


# ============================================================
# Helper: Model Path
# ============================================================

def freeze_non_lora_params(model):
    """
    Freeze everything, then unfreeze ONLY lora_a / lora_b weights.

    linear_to_lora_layers() marks biases & layernorm weights as trainable
    across ALL layers, but training those in 4-bit quantized layers causes
    NaN gradients. This function restricts training to pure LoRA params.
    """
    model.freeze()                          # freeze every parameter

    proj_names = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    for layer in model.model.layers:
        for pn in proj_names:
            # self_attn projections
            proj = getattr(layer.self_attn, pn, None)
            if proj is not None and hasattr(proj, "lora_a"):
                proj.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
            # mlp projections
            proj = getattr(layer.mlp, pn, None)
            if proj is not None and hasattr(proj, "lora_a"):
                proj.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    n = sum(
        p.size
        for p in dict(tree_flatten(model.trainable_parameters())).values()
    )
    print(f"  ✓ 仅解冻 LoRA 参数: {n:,} 个可训练参数")


def get_model_path(model_size: str) -> str:
    paths = {
        "0.5B": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "1.5B": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    }
    return paths.get(model_size, paths["0.5B"])


# ============================================================
# Main: Train & Compare
# ============================================================

def train_and_compare(args):
    """Train Standard LoRA & Doc-to-LoRA, then compare interactively."""
    print("=" * 60)
    print("📚 Standard LoRA vs Doc-to-LoRA  —  训练 & 对比")
    print("=" * 60)

    # ---------- load data ----------
    print(f"\n📄 加载数据: {args.data_file}")
    text_data = load_text_from_file(args.data_file)
    print(f"  ✓ 共 {len(text_data)} 字符")
    print(f"  预览: \"{text_data[:80]}...\"")

    model_path = get_model_path(args.model_size)

    lora_cfg = {
        "rank": args.lora_rank,
        "alpha": args.lora_alpha,
        "scale": args.lora_alpha / args.lora_rank,
        "dropout": 0.0,
    }

    # ==========================================================
    #  1. Standard LoRA
    # ==========================================================
    print(f"\n{'=' * 60}")
    print("🔧 训练 Standard LoRA")
    print(f"{'=' * 60}")

    model_std, tokenizer = load(model_path)
    linear_to_lora_layers(model_std, num_layers=4, config=lora_cfg)
    freeze_non_lora_params(model_std)

    # Prepare sequences (direct document text)
    train_seqs_std = prepare_training_sequences(
        text_data, tokenizer,
        seq_length=args.seq_length,
        stride=args.seq_length // 2,
    )
    split = max(1, int(len(train_seqs_std) * 0.8))
    train_std = train_seqs_std[:split]
    eval_std = (
        train_seqs_std[split:]
        if split < len(train_seqs_std)
        else train_seqs_std[-1:]
    )

    n_trainable = sum(
        p.size
        for p in dict(tree_flatten(model_std.trainable_parameters())).values()
    )
    print(
        f"  序列数: {len(train_seqs_std)} "
        f"(train {len(train_std)}, eval {len(eval_std)})"
    )
    print(f"  可训练参数: {n_trainable:,}")

    trainer_std = LoRATrainer(model_std, tokenizer, learning_rate=args.lr)
    history_std = trainer_std.train(
        train_std, eval_std,
        num_epochs=args.epochs, batch_size=args.batch_size,
    )

    std_dir = f"adapters_standard_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_adapter(model_std, std_dir, "standard", {
        "model_size": args.model_size,
        "model_path": model_path,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "num_layers": 4,
    })
    print("✓ Standard LoRA 训练完成\n")

    # ==========================================================
    #  2. Doc-to-LoRA  (context-augmented fine-tuning)
    # ==========================================================
    print(f"{'=' * 60}")
    print("🔧 训练 Doc-to-LoRA (上下文增强)")
    print(f"{'=' * 60}")

    model_d2l, _ = load(model_path)
    linear_to_lora_layers(model_d2l, num_layers=4, config=lora_cfg)
    freeze_non_lora_params(model_d2l)

    # Context-augmented text: prepend document summary as context
    context_prefix = (
        "以下是参考文档内容：\n"
        + text_data[:1500]
        + "\n\n基于以上文档，以下是相关的信息和细节：\n"
    )
    augmented_text = context_prefix + text_data

    train_seqs_d2l = prepare_training_sequences(
        augmented_text, tokenizer,
        seq_length=args.seq_length,
        stride=args.seq_length // 2,
    )
    split = max(1, int(len(train_seqs_d2l) * 0.8))
    train_d2l = train_seqs_d2l[:split]
    eval_d2l = (
        train_seqs_d2l[split:]
        if split < len(train_seqs_d2l)
        else train_seqs_d2l[-1:]
    )

    print(
        f"  序列数: {len(train_seqs_d2l)} "
        f"(train {len(train_d2l)}, eval {len(eval_d2l)})"
    )

    trainer_d2l = LoRATrainer(model_d2l, tokenizer, learning_rate=args.lr)
    history_d2l = trainer_d2l.train(
        train_d2l, eval_d2l,
        num_epochs=args.epochs, batch_size=args.batch_size,
    )

    d2l_dir = f"adapters_d2l_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_adapter(model_d2l, d2l_dir, "doc2lora", {
        "model_size": args.model_size,
        "model_path": model_path,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "num_layers": 4,
        "data_file": args.data_file,
    })
    print("✓ Doc-to-LoRA 训练完成\n")

    # ==========================================================
    #  Training Summary
    # ==========================================================
    print(f"{'=' * 60}")
    print("📊 训练总结")
    print(f"{'=' * 60}")
    print(f"\n  Standard LoRA:")
    print(f"    最终训练 loss: {history_std['train_loss'][-1]:.4f}")
    print(f"    最佳验证 loss: {history_std['best_eval_loss']:.4f}")
    print(f"\n  Doc-to-LoRA:")
    print(f"    最终训练 loss: {history_d2l['train_loss'][-1]:.4f}")
    print(f"    最佳验证 loss: {history_d2l['best_eval_loss']:.4f}")

    std_best = history_std["best_eval_loss"]
    d2l_best = history_d2l["best_eval_loss"]
    if std_best > 0:
        diff = std_best - d2l_best
        pct = diff / std_best * 100
        print(f"\n  差值: {diff:+.4f} ({pct:+.2f}%)")
        print(
            f"  {'Doc-to-LoRA 更优' if diff > 0 else 'Standard LoRA 更优'}"
        )

    print(f"\n  💾 适配器已保存:")
    print(f"    Standard: {std_dir}/")
    print(f"    D2L:      {d2l_dir}/")

    # ==========================================================
    #  Interactive Comparison
    # ==========================================================
    _interactive_menu(
        model_std, model_d2l, tokenizer, text_data, args, std_dir, d2l_dir
    )


def _interactive_menu(
    model_std, model_d2l, tokenizer, text_data, args, std_dir, d2l_dir
):
    """Show menu and handle user choices for interactive chat."""
    context_text = text_data[:2000]
    sys_std = "你是一个有帮助的助手。请根据你所掌握的知识回答用户的问题。"
    sys_d2l = (
        "你是一个有帮助的助手。请根据以下参考资料回答用户的问题：\n\n"
        + context_text
    )

    while True:
        print(f"\n{'=' * 60}")
        print("🎤 选择对话模式")
        print(f"{'=' * 60}")
        print("  1. 与 Standard LoRA 对话")
        print("  2. 与 Doc-to-LoRA 对话")
        print("  3. 并排对比（同时提问两个模型）")
        print("  4. 退出")

        try:
            choice = input("\n选择 (1-4): ").strip()
        except (EOFError, KeyboardInterrupt):
            choice = "4"

        if choice == "1":
            chat_with_model(
                model_std, tokenizer, "Standard LoRA",
                system_prompt=sys_std,
                max_tokens=args.max_tokens, temperature=args.temperature,
            )
        elif choice == "2":
            chat_with_model(
                model_d2l, tokenizer, "Doc-to-LoRA",
                system_prompt=sys_d2l,
                max_tokens=args.max_tokens, temperature=args.temperature,
            )
        elif choice == "3":
            compare_side_by_side(
                model_std, model_d2l, tokenizer, context_text,
                max_tokens=args.max_tokens, temperature=args.temperature,
            )
        else:
            break

    print(f"\n{'=' * 60}")
    print("✅ 实验完成!")
    print(f"{'=' * 60}")
    print(f"\n稍后可通过以下命令加载适配器并对话:")
    print(f"  python test_interactive.py --chat --adapter-path {std_dir}")
    print(
        f"  python test_interactive.py --chat --adapter-path {d2l_dir}"
        f" --d2l --context-file {args.data_file}"
    )


# ============================================================
# Main: Load Adapter & Chat
# ============================================================

def chat_with_adapter(args):
    """Load a previously saved adapter and start a chat session."""
    print("=" * 60)
    print("🤖 加载适配器 & 对话")
    print("=" * 60)

    adapter_path = args.adapter_path
    if not os.path.exists(adapter_path):
        print(f"❌ 适配器路径不存在: {adapter_path}")
        return

    # Read saved config
    config_path = os.path.join(adapter_path, "config.json")
    saved = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            saved = json.load(f)
        print(f"  类型: {saved.get('adapter_type', 'unknown')}")

    cfg = saved.get("config", {})
    model_path = cfg.get("model_path", get_model_path(args.model_size))
    lora_rank = cfg.get("lora_rank", args.lora_rank)
    lora_alpha = cfg.get("lora_alpha", args.lora_alpha)
    num_layers = cfg.get("num_layers", 4)

    # Load model & apply LoRA structure
    print(f"\n📥 加载模型: {model_path}")
    model, tokenizer = load(model_path)

    lora_cfg = {
        "rank": lora_rank,
        "alpha": lora_alpha,
        "scale": lora_alpha / lora_rank,
        "dropout": 0.0,
    }
    linear_to_lora_layers(model, num_layers=num_layers, config=lora_cfg)
    freeze_non_lora_params(model)

    # Load saved weights
    print(f"📦 加载适配器权重: {adapter_path}")
    load_adapter_weights(model, adapter_path)

    # System prompt
    model_name = "Standard LoRA"
    system_prompt = "你是一个有帮助的助手。"

    if args.d2l:
        model_name = "Doc-to-LoRA"
        if args.context_file:
            ctx = load_text_from_file(args.context_file)
            system_prompt = (
                "你是一个有帮助的助手。请根据以下参考资料回答问题：\n\n"
                + ctx[:2000]
            )
            print(f"  ✓ 已加载上下文 ({len(ctx)} 字符)")
        else:
            # Try to use the data_file from saved config
            data_file = cfg.get("data_file")
            if data_file and os.path.exists(data_file):
                ctx = load_text_from_file(data_file)
                system_prompt = (
                    "你是一个有帮助的助手。请根据以下参考资料回答问题：\n\n"
                    + ctx[:2000]
                )
                print(f"  ✓ 自动加载上下文自 {data_file}")
            else:
                print(
                    "  ⚠️  D2L 模式但未提供上下文文件。建议使用 --context-file"
                )

    chat_with_model(
        model, tokenizer, model_name,
        system_prompt=system_prompt,
        max_tokens=args.max_tokens, temperature=args.temperature,
    )


# ============================================================
# Entry Point
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Standard LoRA vs Doc-to-LoRA 交互式测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练并对比
  python test_interactive.py --data-file document.txt --model-size 0.5B

  # 加载已保存的适配器
  python test_interactive.py --chat --adapter-path adapters_standard_xxx/
  python test_interactive.py --chat --adapter-path adapters_d2l_xxx/ --d2l --context-file document.txt
""",
    )

    # Mode
    parser.add_argument("--chat", action="store_true", help="加载适配器并对话")

    # Data
    parser.add_argument(
        "--data-file", type=str, default="document.txt",
        help="训练数据 TXT 文件",
    )
    parser.add_argument(
        "--context-file", type=str, default=None,
        help="D2L 对话时使用的上下文文件 (默认用 data-file)",
    )

    # Model
    parser.add_argument(
        "--model-size", type=str, default="0.5B", choices=["0.5B", "1.5B"],
        help="模型大小",
    )
    parser.add_argument("--adapter-path", type=str, help="已保存的适配器目录")
    parser.add_argument("--d2l", action="store_true", help="使用 D2L 模式")

    # Training hyper-parameters
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA rank")
    parser.add_argument(
        "--lora-alpha", type=float, default=16.0, help="LoRA alpha"
    )
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=4, help="批次大小")
    parser.add_argument("--lr", type=float, default=2e-5, help="学习率")
    parser.add_argument(
        "--seq-length", type=int, default=256, help="序列长度"
    )

    # Generation
    parser.add_argument(
        "--max-tokens", type=int, default=200, help="最大生成 token 数"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7, help="采样温度"
    )

    args = parser.parse_args()

    if args.chat:
        if not args.adapter_path:
            print("❌ 对话模式需要 --adapter-path")
            print("用法: python test_interactive.py --chat --adapter-path <dir>")
            return
        chat_with_adapter(args)
    else:
        train_and_compare(args)


if __name__ == "__main__":
    main()
