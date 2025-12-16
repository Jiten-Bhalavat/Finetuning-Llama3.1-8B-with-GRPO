"""
Data Utilities for GSM8K Dataset
This module contains utilities for loading and preprocessing the GSM8K dataset.
"""

import re
from typing import Dict, List, Optional

from datasets import load_dataset, Dataset


# ============================================
# SYSTEM PROMPT
# ============================================

SYSTEM_PROMPT = """You are a math expert. Solve the following math problem step by step.
Think through each step carefully before giving your final answer.
After your reasoning, provide the final numerical answer in the format: #### [number]""".strip()


# ============================================
# PROMPT FORMATTING
# ============================================

def format_prompt_llama(question: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Format a question into the Llama 3.1 chat format."""
    template = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    template += f"{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
    template += f"{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    return template


def format_prompt_generic(question: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Format a question into a generic chat format."""
    return f"System: {system_prompt}\n\nUser: {question}\n\nAssistant: "


# ============================================
# ANSWER EXTRACTION
# ============================================

def extract_gsm8k_answer(answer_text: str) -> Optional[str]:
    """
    Extract the numerical answer from GSM8K answer format.
    
    Args:
        answer_text: The answer text from GSM8K dataset
        
    Returns:
        Extracted numerical answer or None
    """
    match = re.search(r'####\s*(-?[\d,]+)', answer_text)
    if match:
        return match.group(1).replace(',', '')
    return None


# ============================================
# DATASET LOADING AND PREPROCESSING
# ============================================

def load_gsm8k_dataset(split: str = "main") -> Dict[str, Dataset]:
    """
    Load the GSM8K dataset from HuggingFace.
    
    Args:
        split: Dataset configuration (default: "main")
        
    Returns:
        Dictionary with 'train' and 'test' datasets
    """
    dataset = load_dataset("openai/gsm8k", split)
    return dataset


def prepare_grpo_dataset(
    dataset: Dataset,
    format_fn=format_prompt_llama,
) -> Dataset:
    """
    Prepare dataset for GRPO training.
    
    Args:
        dataset: HuggingFace dataset with 'question' and 'answer' columns
        format_fn: Function to format prompts
        
    Returns:
        Processed dataset with 'prompt', 'answer', and 'full_solution' columns
    """
    def process_examples(examples):
        prompts = []
        answers = []
        
        for question, answer in zip(examples['question'], examples['answer']):
            formatted_prompt = format_fn(question)
            prompts.append(formatted_prompt)
            
            final_answer = extract_gsm8k_answer(answer)
            answers.append(final_answer)
        
        return {
            'prompt': prompts,
            'answer': answers,
            'full_solution': examples['answer'],
        }
    
    return dataset.map(
        process_examples,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Processing dataset"
    )


def get_train_test_datasets(format_fn=format_prompt_llama):
    """
    Load and prepare both training and test datasets.
    
    Args:
        format_fn: Function to format prompts
        
    Returns:
        Tuple of (train_dataset, test_dataset)
    """
    dataset = load_gsm8k_dataset()
    
    train_dataset = prepare_grpo_dataset(dataset['train'], format_fn)
    test_dataset = prepare_grpo_dataset(dataset['test'], format_fn)
    
    return train_dataset, test_dataset


# ============================================
# DATA ANALYSIS UTILITIES
# ============================================

def analyze_dataset(dataset: Dataset) -> Dict:
    """
    Analyze the dataset and return statistics.
    
    Args:
        dataset: The dataset to analyze
        
    Returns:
        Dictionary with dataset statistics
    """
    stats = {
        "total_samples": len(dataset),
        "avg_prompt_length": 0,
        "max_prompt_length": 0,
        "min_prompt_length": float('inf'),
    }
    
    for sample in dataset:
        prompt_len = len(sample['prompt'])
        stats["avg_prompt_length"] += prompt_len
        stats["max_prompt_length"] = max(stats["max_prompt_length"], prompt_len)
        stats["min_prompt_length"] = min(stats["min_prompt_length"], prompt_len)
    
    stats["avg_prompt_length"] /= stats["total_samples"]
    
    return stats


def sample_dataset(dataset: Dataset, n: int = 5) -> List[Dict]:
    """
    Get a sample of the dataset.
    
    Args:
        dataset: The dataset to sample from
        n: Number of samples
        
    Returns:
        List of sample dictionaries
    """
    return [dataset[i] for i in range(min(n, len(dataset)))]
