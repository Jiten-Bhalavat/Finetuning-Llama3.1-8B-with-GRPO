"""
Reward Functions for GRPO Training
This module contains reward functions for training math reasoning models.
"""

import re
from typing import List, Optional, Any


def extract_model_answer(text: str) -> Optional[str]:
    """
    Extract the numerical answer from model output.
    
    Looks for patterns like:
    - #### 42
    - The answer is 42
    - = 42
    
    Args:
        text: Model output text
        
    Returns:
        Extracted numerical answer or None
    """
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


def normalize_completion(completion: Any) -> str:
    """Normalize completion to string format."""
    if isinstance(completion, list):
        completion = completion[0] if completion else ""
    if isinstance(completion, dict):
        completion = completion.get('content', '')
    return str(completion)


def reward_correctness(
    prompts: List[str],
    completions: List[Any],
    answers: List[str],
) -> List[float]:
    """
    Reward function for answer correctness.
    
    Args:
        prompts: List of prompts (not used, but required by GRPO interface)
        completions: List of model completions
        answers: List of expected answers
        
    Returns:
        List of rewards (1.0 if correct, 0.0 if incorrect)
    """
    rewards = []
    for completion, expected_answer in zip(completions, answers):
        completion = normalize_completion(completion)
        model_answer = extract_model_answer(completion)
        
        if model_answer is not None and expected_answer is not None:
            try:
                is_correct = int(model_answer) == int(expected_answer)
                rewards.append(1.0 if is_correct else 0.0)
            except ValueError:
                rewards.append(0.0)
        else:
            rewards.append(0.0)
    
    return rewards


def reward_format(
    prompts: List[str],
    completions: List[Any],
    **kwargs,
) -> List[float]:
    """
    Reward function for proper output format.
    
    Rewards the use of #### answer format.
    
    Args:
        prompts: List of prompts
        completions: List of model completions
        **kwargs: Additional arguments (ignored)
        
    Returns:
        List of rewards (0.0 - 0.5)
    """
    rewards = []
    for completion in completions:
        text = normalize_completion(completion)
        
        # Check for proper format
        has_hash_format = bool(re.search(r'####\s*-?\d+', text))
        
        if has_hash_format:
            rewards.append(0.5)  # Full format reward
        elif re.search(r'answer\s*(is|:)', text, re.IGNORECASE):
            rewards.append(0.2)  # Partial format reward
        else:
            rewards.append(0.0)
    
    return rewards


def reward_reasoning(
    prompts: List[str],
    completions: List[Any],
    **kwargs,
) -> List[float]:
    """
    Reward function for step-by-step reasoning.
    
    Rewards responses that show their work.
    
    Args:
        prompts: List of prompts
        completions: List of model completions
        **kwargs: Additional arguments (ignored)
        
    Returns:
        List of rewards (0.0 - 0.5)
    """
    rewards = []
    
    # Patterns indicating reasoning steps
    reasoning_patterns = [
        r'step\s*\d',  # "Step 1", "step 2"
        r'first[,\s]',  # "First,"
        r'then[,\s]',  # "Then,"
        r'next[,\s]',  # "Next,"
        r'finally[,\s]',  # "Finally,"
        r'therefore',  # "Therefore"
        r'so[,\s]',  # "So,"
        r'\d+\s*[+\-*/×÷]\s*\d+',  # Math operations
        r'=\s*\d+',  # Equations
    ]
    
    for completion in completions:
        text = normalize_completion(completion).lower()
        
        # Count reasoning indicators
        reasoning_score = 0
        for pattern in reasoning_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                reasoning_score += 1
        
        # Normalize score (max 0.5)
        reward = min(reasoning_score * 0.1, 0.5)
        rewards.append(reward)
    
    return rewards


def reward_length_penalty(
    prompts: List[str],
    completions: List[Any],
    min_length: int = 50,
    max_length: int = 1000,
    **kwargs,
) -> List[float]:
    """
    Reward function that penalizes very short or very long responses.
    
    Args:
        prompts: List of prompts
        completions: List of model completions
        min_length: Minimum desired response length
        max_length: Maximum desired response length
        **kwargs: Additional arguments (ignored)
        
    Returns:
        List of rewards (0.0 - 0.2)
    """
    rewards = []
    for completion in completions:
        text = normalize_completion(completion)
        length = len(text)
        
        if length < min_length:
            # Penalize very short responses
            reward = 0.0
        elif length > max_length:
            # Slight penalty for very long responses
            reward = 0.1
        else:
            # Good length
            reward = 0.2
        
        rewards.append(reward)
    
    return rewards


def combined_reward(
    prompts: List[str],
    completions: List[Any],
    answers: List[str],
    correctness_weight: float = 1.0,
    format_weight: float = 0.3,
    reasoning_weight: float = 0.2,
) -> List[float]:
    """
    Combined reward function that aggregates all reward signals.
    
    Args:
        prompts: List of prompts
        completions: List of model completions
        answers: List of expected answers
        correctness_weight: Weight for correctness reward
        format_weight: Weight for format reward
        reasoning_weight: Weight for reasoning reward
        
    Returns:
        List of combined rewards
    """
    correctness = reward_correctness(prompts, completions, answers)
    format_scores = reward_format(prompts, completions)
    reasoning_scores = reward_reasoning(prompts, completions)
    
    combined = []
    for c, f, r in zip(correctness, format_scores, reasoning_scores):
        total = (c * correctness_weight) + (f * format_weight) + (r * reasoning_weight)
        combined.append(total)
    
    return combined


# ============================================
# Factory functions for GRPO Trainer
# ============================================

def get_reward_functions(weights: dict = None):
    """
    Get a list of reward functions for GRPOTrainer.
    
    Args:
        weights: Optional dictionary with reward weights
        
    Returns:
        List of reward functions
    """
    if weights is None:
        weights = {
            "correctness": 1.0,
            "format": 0.3,
            "reasoning": 0.2,
        }
    
    return [
        lambda prompts, completions, answer: reward_correctness(prompts, completions, answer),
        lambda prompts, completions, **kwargs: reward_format(prompts, completions),
        lambda prompts, completions, **kwargs: reward_reasoning(prompts, completions),
    ]

