# 🧮 Math Reasoning Model with GRPO

Transform Llama 3.1 8B into a powerful math reasoning LLM using Group Relative Policy Optimization (GRPO).

## 📋 Project Overview

This project fine-tunes Llama 3.1 8B to solve grade school math problems with step-by-step reasoning using reinforcement learning (GRPO).

### Key Features

- **Model**: Llama 3.1 8B (4-bit quantized for efficiency)
- **Training Method**: GRPO (Group Relative Policy Optimization)
- **Dataset**: OpenAI GSM8K (7,473 training + 1,319 test problems)
- **Framework**: Unsloth (2x faster training, 70% less VRAM)
- **Expected Accuracy**: 70-85% on GSM8K test set

## 🚀 Quick Start

### Option 1: Google Colab (Recommended)

1. Open `notebooks/GRPO_Math_Reasoning_Training.ipynb` in Google Colab
2. Click **Runtime → Run All**
3. Wait 2-4 hours for training to complete

### Option 2: Local Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd math-reasoning-grpo

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## 📁 Project Structure

```
├── notebooks/
│   └── GRPO_Math_Reasoning_Training.ipynb  # Main training notebook
├── src/
│   ├── data_utils.py          # Dataset utilities
│   └── reward_functions.py    # GRPO reward functions
├── scripts/
│   └── evaluate_model.py      # Evaluation script
├── configs/
│   └── training_config.yaml   # Training configuration
├── models/                    # Saved models (after training)
├── outputs/                   # Training outputs
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🎯 Training Pipeline

### Step 1: Load Model
Load Llama 3.1 8B with 4-bit quantization using Unsloth.

### Step 2: Apply LoRA
Configure Low-Rank Adaptation for efficient fine-tuning (~30M trainable parameters).

### Step 3: Prepare Dataset
Load and format GSM8K dataset with chain-of-thought prompts.

### Step 4: Define Rewards
Implement reward functions for:
- **Correctness**: Answer matches expected (1.0 reward)
- **Format**: Uses #### answer format (0.5 reward)
- **Reasoning**: Shows step-by-step work (0.5 reward)

### Step 5: Train with GRPO
Run reinforcement learning training using Group Relative Policy Optimization.

### Step 6: Evaluate
Test on GSM8K test set and measure accuracy.

### Step 7: Export
Export to HuggingFace and GGUF formats for deployment.

## 📊 Expected Results

| Metric | Baseline | After GRPO |
|--------|----------|------------|
| GSM8K Accuracy | 40-60% | 70-85% |
| Reasoning Quality | Basic | Step-by-step |
| Answer Format | Inconsistent | #### format |

## 🔧 Configuration

Edit `configs/training_config.yaml` to customize:

```yaml
training:
  learning_rate: 5.0e-6
  max_steps: 500        # Increase for better results
  num_generations: 4    # Generations per GRPO step
  
rewards:
  correctness_weight: 1.0
  format_weight: 0.3
  reasoning_weight: 0.2
```

## 📦 Model Export

### HuggingFace Format
```python
model.save_pretrained_merged(
    "models/math_reasoning_hf",
    tokenizer,
    save_method="merged_16bit",
)
```

### GGUF Format (for Ollama)
```python
model.save_pretrained_gguf(
    "models/math_reasoning_gguf",
    tokenizer,
    quantization_method="q4_k_m",
)
```

## 🖥️ Local Deployment with Ollama

1. Install Ollama: https://ollama.ai

2. Create a Modelfile:
```
FROM ./models/math_reasoning_gguf/model.gguf
PARAMETER temperature 0.7
SYSTEM "You are a math expert. Solve problems step by step."
```

3. Create and run:
```bash
ollama create math-reasoning -f Modelfile
ollama run math-reasoning
```

## 📈 Evaluation

Run standalone evaluation:

```bash
python scripts/evaluate_model.py \
    --model_path ./models/math_reasoning_llama \
    --num_samples 100 \
    --output_file evaluation_results.json
```

## 🤖 Interactive Testing

```python
from src.data_utils import format_prompt_llama

question = "Sarah has 15 apples. She gives 3 to each of her 4 friends. How many left?"
prompt = format_prompt_llama(question)

# Generate with your model
response = model.generate(prompt)
print(response)
```

## 📚 Resources

- [Unsloth Documentation](https://docs.unsloth.ai/)
- [GRPO Tutorial](https://docs.unsloth.ai/basics/reasoning-grpo-and-rl/tutorial-train-your-own-reasoning-model-with-grpo)
- [GSM8K Dataset](https://huggingface.co/datasets/openai/gsm8k)
- [Llama 3.1](https://huggingface.co/meta-llama/Llama-3.1-8B)

## 🛠️ Troubleshooting

### Out of Memory
- Reduce `per_device_train_batch_size` to 1
- Enable gradient checkpointing (default in config)
- Use 4-bit quantization (default)

### Slow Training
- Use Unsloth's optimized kernels
- Enable `bf16` if GPU supports it
- Reduce `num_generations` in GRPO config

### Low Accuracy
- Increase `max_steps` (try 1000-2000)
- Adjust reward weights
- Check dataset formatting

## 📄 License

This project is for educational purposes. Please check individual model and dataset licenses:
- Llama 3.1: Meta AI License
- GSM8K: MIT License
- Unsloth: Apache 2.0 License

## 🙏 Acknowledgments

- [Unsloth](https://github.com/unslothai/unsloth) for efficient fine-tuning
- [OpenAI](https://openai.com/) for GSM8K dataset
- [Meta AI](https://ai.meta.com/) for Llama 3.1
- [DeepSeek](https://www.deepseek.com/) for GRPO algorithm

