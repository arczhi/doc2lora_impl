"""
Evaluation utilities to compare Standard LoRA vs Doc-to-LoRA.
"""
import mlx.core as mx
import mlx.nn as nn
from typing import Dict, List, Optional, Tuple
import json
from tqdm import tqdm


class LoRAEvaluator:
    """
    Evaluator for comparing Standard LoRA and Doc-to-LoRA.
    """
    
    def __init__(self, model: nn.Module, tokenizer, lora_type: str = "standard"):
        """
        Initialize evaluator.
        
        Args:
            model: Model with LoRA adapters
            tokenizer: Tokenizer
            lora_type: "standard" or "doc2lora"
        """
        self.model = model
        self.tokenizer = tokenizer
        self.lora_type = lora_type
    
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        max_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        context_embeddings: Optional[mx.array] = None
    ) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt
            context: Optional context for D2L
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            context_embeddings: Pre-computed context embeddings for D2L
        
        Returns:
            Generated text
        """
        # Tokenize prompt
        inputs = self.tokenizer.encode(prompt, return_tensors="mlx")
        input_ids = mx.array(inputs)
        
        generated_tokens = []
        
        for _ in range(max_tokens):
            # Forward pass
            if self.lora_type == "doc2lora" and context_embeddings is not None:
                # Expand context embeddings for batch
                batch_size = input_ids.shape[0] if input_ids.ndim > 1 else 1
                if context_embeddings.shape[0] != batch_size:
                    context_expanded = mx.expand_dims(context_embeddings[0], 0)
                    context_expanded = mx.repeat(context_expanded, batch_size, axis=0)
                else:
                    context_expanded = context_embeddings
                
                outputs = self.model(
                    input_ids,
                    context_embeddings=context_expanded
                )
            else:
                outputs = self.model(input_ids)
            
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            
            # Get last token logits
            next_token_logits = logits[:, -1, :]
            
            # Apply temperature
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
            
            # Top-p sampling
            if top_p < 1.0:
                sorted_logits, sorted_indices = mx.sort(next_token_logits, axis=-1, descending=True)
                cumulative_probs = mx.cumsum(mx.softmax(sorted_logits, axis=-1), axis=-1)
                
                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].copy()
                sorted_indices_to_remove[..., 0] = False
                
                # Scatter back
                indices_to_remove = mx.zeros_like(sorted_logits)
                # Simplified: just use argmax for now
                next_token_id = mx.argmax(next_token_logits, axis=-1)
            else:
                # Sample from softmax
                probs = mx.softmax(next_token_logits, axis=-1)
                next_token_id = mx.random.categorical(mx.log(probs))
            
            generated_tokens.append(int(next_token_id))
            
            # Append to input
            input_ids = mx.concatenate([input_ids, mx.expand_dims(next_token_id, -1)], axis=-1)
            
            # Check for EOS
            if int(next_token_id) == self.tokenizer.eos_token_id:
                break
        
        # Decode
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        return generated_text
    
    def evaluate_qa(
        self,
        qa_pairs: List[Dict],
        context: Optional[str] = None,
        context_embeddings: Optional[mx.array] = None,
        max_tokens: int = 50
    ) -> Dict:
        """
        Evaluate on QA pairs.
        
        Args:
            qa_pairs: List of {"question": str, "answer": str}
            context: Optional context for D2L
            context_embeddings: Pre-computed context embeddings
            max_tokens: Max generation tokens
        
        Returns:
            Evaluation metrics
        """
        correct = 0
        total = len(qa_pairs)
        predictions = []
        
        for qa in tqdm(qa_pairs, desc="Evaluating QA"):
            question = qa["question"]
            ground_truth = qa["answer"].lower()
            
            # Generate answer
            prompt = f"Question: {question}\nAnswer:"
            prediction = self.generate(
                prompt,
                context=context,
                context_embeddings=context_embeddings,
                max_tokens=max_tokens
            )
            prediction_lower = prediction.lower().strip()
            
            # Simple exact match / substring match
            is_correct = ground_truth in prediction_lower or prediction_lower in ground_truth
            
            if is_correct:
                correct += 1
            
            predictions.append({
                "question": question,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "correct": is_correct
            })
        
        accuracy = correct / total if total > 0 else 0
        
        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "predictions": predictions
        }
    
    def evaluate_perplexity(
        self,
        texts: List[str],
        context_embeddings: Optional[mx.array] = None,
        max_length: int = 512
    ) -> float:
        """
        Evaluate perplexity on texts.
        
        Args:
            texts: List of texts
            context_embeddings: Context embeddings for D2L
            max_length: Maximum sequence length
        
        Returns:
            Perplexity score
        """
        total_loss = 0
        total_tokens = 0
        
        for i, text in enumerate(tqdm(texts, desc="Evaluating perplexity")):
            # Tokenize
            inputs = self.tokenizer.encode(
                text,
                return_tensors="mlx",
                truncation=True,
                max_length=max_length
            )
            input_ids = mx.array(inputs)
            
            # Create targets (shifted input)
            targets = input_ids[:, 1:]
            input_ids = input_ids[:, :-1]
            
            # Forward pass
            if self.lora_type == "doc2lora" and context_embeddings is not None:
                if i < context_embeddings.shape[0]:
                    ctx_emb = context_embeddings[i:i+1]
                else:
                    ctx_emb = context_embeddings[0:1]
                
                outputs = self.model(input_ids, context_embeddings=ctx_emb)
            else:
                outputs = self.model(input_ids)
            
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            
            # Compute loss
            logits_flat = logits.reshape(-1, logits.shape[-1])
            targets_flat = targets.reshape(-1)
            
            loss = mx.mean(
                mx.where(
                    targets_flat == -100,
                    mx.zeros_like(logits_flat[..., 0]),
                    nn.losses.cross_entropy(logits_flat, targets_flat)
                )
            )
            
            total_loss += float(loss) * targets.shape[1]
            total_tokens += targets.shape[1]
        
        avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
        perplexity = mx.exp(mx.array(avg_loss)).item()
        
        return perplexity
    
    def compare_methods(
        self,
        standard_model: nn.Module,
        d2l_model: nn.Module,
        test_data: Dict,
        context_embeddings: Optional[mx.array] = None
    ) -> Dict:
        """
        Compare Standard LoRA and Doc-to-LoRA on the same test data.
        
        Args:
            standard_model: Model with standard LoRA
            d2l_model: Model with D2L
            test_data: Test data dictionary
            context_embeddings: Context embeddings for D2L
        
        Returns:
            Comparison results
        """
        # Evaluate standard LoRA
        standard_eval = LoRAEvaluator(standard_model, self.tokenizer, lora_type="standard")
        
        # Evaluate D2L
        d2l_eval = LoRAEvaluator(d2l_model, self.tokenizer, lora_type="doc2lora")
        
        results = {}
        
        # QA Evaluation
        if "qa_pairs" in test_data:
            print("\nEvaluating Standard LoRA on QA...")
            standard_qa = standard_eval.evaluate_qa(
                test_data["qa_pairs"],
                max_tokens=test_data.get("max_tokens", 50)
            )
            
            print("\nEvaluating Doc-to-LoRA on QA...")
            d2l_qa = d2l_eval.evaluate_qa(
                test_data["qa_pairs"],
                context_embeddings=context_embeddings,
                max_tokens=test_data.get("max_tokens", 50)
            )
            
            results["qa"] = {
                "standard": standard_qa,
                "doc2lora": d2l_qa,
                "improvement": d2l_qa["accuracy"] - standard_qa["accuracy"]
            }
        
        # Perplexity Evaluation
        if "texts" in test_data:
            print("\nEvaluating Standard LoRA perplexity...")
            standard_ppl = standard_eval.evaluate_perplexity(
                test_data["texts"]
            )
            
            print("\nEvaluating Doc-to-LoRA perplexity...")
            d2l_ppl = d2l_eval.evaluate_perplexity(
                test_data["texts"],
                context_embeddings=context_embeddings
            )
            
            results["perplexity"] = {
                "standard": standard_ppl,
                "doc2lora": d2l_ppl,
                "improvement": standard_ppl - d2l_ppl  # Lower is better
            }
        
        return results


def save_comparison_results(results: Dict, output_path: str):
    """Save comparison results to JSON."""
    # Convert arrays to floats for JSON serialization
    def convert(obj):
        if isinstance(obj, mx.array):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(x) for x in obj]
        else:
            return obj
    
    results_serializable = convert(results)
    
    with open(output_path, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


def print_comparison_summary(results: Dict):
    """Print a summary of comparison results."""
    print("\n" + "="*60)
    print("COMPARISON SUMMARY: Standard LoRA vs Doc-to-LoRA")
    print("="*60)
    
    if "qa" in results:
        qa = results["qa"]
        print(f"\n📝 QA Accuracy:")
        print(f"   Standard LoRA:  {qa['standard']['accuracy']:.2%}")
        print(f"   Doc-to-LoRA:    {qa['doc2lora']['accuracy']:.2%}")
        print(f"   Improvement:    {qa['improvement']:+.2%}")
    
    if "perplexity" in results:
        ppl = results["perplexity"]
        print(f"\n📊 Perplexity (lower is better):")
        print(f"   Standard LoRA:  {ppl['standard']:.2f}")
        print(f"   Doc-to-LoRA:    {ppl['doc2lora']:.2f}")
        print(f"   Improvement:    {ppl['improvement']:+.2f}")
    
    print("\n" + "="*60)
