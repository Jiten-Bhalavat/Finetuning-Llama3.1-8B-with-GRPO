"""
Math Reasoning Model with GRPO
Source utilities package
"""

from .data_utils import (
    SYSTEM_PROMPT,
    format_prompt_llama,
    format_prompt_generic,
    extract_gsm8k_answer,
    load_gsm8k_dataset,
    prepare_grpo_dataset,
    get_train_test_datasets,
)

from .reward_functions import (
    extract_model_answer,
    reward_correctness,
    reward_format,
    reward_reasoning,
    combined_reward,
    get_reward_functions,
)

__all__ = [
    # Data utilities
    "SYSTEM_PROMPT",
    "format_prompt_llama",
    "format_prompt_generic",
    "extract_gsm8k_answer",
    "load_gsm8k_dataset",
    "prepare_grpo_dataset",
    "get_train_test_datasets",
    # Reward functions
    "extract_model_answer",
    "reward_correctness",
    "reward_format",
    "reward_reasoning",
    "combined_reward",
    "get_reward_functions",
]

