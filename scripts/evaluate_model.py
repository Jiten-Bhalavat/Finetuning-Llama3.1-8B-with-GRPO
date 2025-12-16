#!/usr/bin/env python3
"""
GSM8K Model Evaluation Script
Evaluate a fine-tuned math reasoning model on the GSM8K test set.

Usage:
    python scripts/evaluate_model.py --model_path ./models/math_reasoning_llama --num_samples 100
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================
# SYSTEM PROMPT AND FORMATTING
# ============================================

SYSTEM_PROMPT = """
You are a math expert. Solve the following math problem step by step.
Think through each step carefully before giving your final answer.
After your reasoning, provide the final numerical answer in the format: #### [number]
""".strip()


def format_prompt(question: str) -> str:
    """Format a question into the Llama 3.1 chat format."""
    return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>

{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""


def extract_answer(text: str) -> Optional[str]:
    """Extract the numerical answer from model output."""
    # Try #### format first (preferred)
    match = re.search(r'####\s*(-?[\d,]+)', text)
    if match:
        return match.group(1).replace(',', '')
    
    # Try "answer is" format
    match = re.search(r'answer\s+is\s*:?\s*(-?[\d,]+)', text, re.IGNORECASE)
    if match:
        return match.group(1).replace(',', '')
    
    # Try to find the last number in the text
    numbers = re.findall(r'-?\d+', text)
    if numbers:
        return numbers[-1]
    
    return None


def extract_gsm8k_answer(answer_text: str) -> Optional[str]:
    """Extract the numerical answer from GSM8K answer format."""
    match = re.search(r'####\s*(-?[\d,]+)', answer_text)
    if match:
        return match.group(1).replace(',', '')
    return None


# ============================================
# MODEL LOADING
# ============================================

def load_model_and_tokenizer(model_path: str, device: str = "auto"):
    """Load the model and tokenizer."""
    print(f"Loading model from: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map=device,
    )
    
    # Set pad token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer


# ============================================
# EVALUATION FUNCTIONS
# ============================================

def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
) -> str:
    """Generate a response from the model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response[len(prompt):]


def evaluate_sample(
    model,
    tokenizer,
    question: str,
    expected_answer: str,
) -> Dict:
    """Evaluate a single sample."""
    prompt = format_prompt(question)
    response = generate_response(model, tokenizer, prompt)
    
    model_answer = extract_answer(response)
    
    is_correct = False
    if model_answer is not None and expected_answer is not None:
        try:
            is_correct = int(model_answer) == int(expected_answer)
        except ValueError:
            pass
    
    return {
        "question": question,
        "expected_answer": expected_answer,
        "model_answer": model_answer,
        "is_correct": is_correct,
        "response": response,
    }


def evaluate_dataset(
    model,
    tokenizer,
    dataset,
    num_samples: Optional[int] = None,
) -> Dict:
    """Evaluate the model on the dataset."""
    results = []
    correct = 0
    total = 0
    
    # Determine number of samples
    eval_samples = len(dataset)
    if num_samples is not None:
        eval_samples = min(num_samples, eval_samples)
    
    print(f"Evaluating on {eval_samples} samples...")
    
    for i in tqdm(range(eval_samples), desc="Evaluating"):
        sample = dataset[i]
        question = sample["question"]
        expected_answer = extract_gsm8k_answer(sample["answer"])
        
        result = evaluate_sample(model, tokenizer, question, expected_answer)
        results.append(result)
        
        if result["is_correct"]:
            correct += 1
        total += 1
    
    accuracy = (correct / total) * 100 if total > 0 else 0
    
    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "results": results,
    }


def calculate_reasoning_metrics(results: List[Dict]) -> Dict:
    """Calculate additional metrics about reasoning quality."""
    metrics = {
        "has_steps": 0,
        "has_equation": 0,
        "has_proper_format": 0,
        "avg_response_length": 0,
    }
    
    total = len(results)
    if total == 0:
        return metrics
    
    for result in results:
        response = result["response"].lower()
        
        # Check for step-by-step reasoning
        if any(p in response for p in ["step 1", "first,", "then,", "next,"]):
            metrics["has_steps"] += 1
        
        # Check for equations
        if re.search(r'\d+\s*[+\-*/=]\s*\d+', response):
            metrics["has_equation"] += 1
        
        # Check for proper format
        if "####" in response:
            metrics["has_proper_format"] += 1
        
        # Response length
        metrics["avg_response_length"] += len(result["response"])
    
    # Calculate percentages
    metrics["has_steps_pct"] = (metrics["has_steps"] / total) * 100
    metrics["has_equation_pct"] = (metrics["has_equation"] / total) * 100
    metrics["has_proper_format_pct"] = (metrics["has_proper_format"] / total) * 100
    metrics["avg_response_length"] = metrics["avg_response_length"] / total
    
    return metrics


# ============================================
# MAIN FUNCTION
# ============================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate math reasoning model on GSM8K")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the model directory",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to evaluate (default: 100)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="evaluation_results.json",
        help="Output file for results (default: evaluation_results.json)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (default: auto)",
    )
    
    args = parser.parse_args()
    
    # Load model
    model, tokenizer = load_model_and_tokenizer(args.model_path, args.device)
    
    # Load dataset
    print("Loading GSM8K dataset...")
    dataset = load_dataset("openai/gsm8k", "main")
    test_dataset = dataset["test"]
    
    # Run evaluation
    start_time = time.time()
    eval_results = evaluate_dataset(model, tokenizer, test_dataset, args.num_samples)
    end_time = time.time()
    
    # Calculate reasoning metrics
    reasoning_metrics = calculate_reasoning_metrics(eval_results["results"])
    
    # Print results
    print("\n" + "=" * 60)
    print("📊 EVALUATION RESULTS")
    print("=" * 60)
    print(f"Model: {args.model_path}")
    print(f"Samples evaluated: {eval_results['total']}")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    print()
    print(f"✅ Accuracy: {eval_results['accuracy']:.2f}%")
    print(f"   Correct: {eval_results['correct']} / {eval_results['total']}")
    print()
    print("📝 Reasoning Quality Metrics:")
    print(f"   Has step-by-step reasoning: {reasoning_metrics['has_steps_pct']:.1f}%")
    print(f"   Has equations: {reasoning_metrics['has_equation_pct']:.1f}%")
    print(f"   Uses #### format: {reasoning_metrics['has_proper_format_pct']:.1f}%")
    print(f"   Avg response length: {reasoning_metrics['avg_response_length']:.0f} chars")
    print("=" * 60)
    
    # Save results
    output_data = {
        "model_path": args.model_path,
        "num_samples": eval_results["total"],
        "accuracy": eval_results["accuracy"],
        "correct": eval_results["correct"],
        "reasoning_metrics": reasoning_metrics,
        "evaluation_time_seconds": end_time - start_time,
        "results": eval_results["results"],
    }
    
    output_path = Path(args.output_file)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")


if __name__ == "__main__":
    main()

