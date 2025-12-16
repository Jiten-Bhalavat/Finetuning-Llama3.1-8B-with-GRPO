# 🚀 Quick Start Guide

## Fastest Way to Get Started

### Option A: Google Colab (Recommended for Beginners)

1. **Open the notebook**: 
   - Upload `notebooks/GRPO_Math_Reasoning_Training.ipynb` to Google Colab
   - Or click this badge if you've hosted it: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]()

2. **Enable GPU**:
   - Go to `Runtime → Change runtime type`
   - Select `T4 GPU`
   - Click `Save`

3. **Run everything**:
   - Click `Runtime → Run all`
   - Wait 2-4 hours for training

4. **Download your model**:
   - After training, download the model from `./models/`

### Option B: Kaggle

1. Upload the notebook to Kaggle
2. Enable GPU accelerator (P100 or T4)
3. Run all cells

### Option C: Local Machine (Requires 16GB+ VRAM)

```bash
# Clone and setup
git clone <your-repo>
cd math-reasoning-grpo

# Create environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or .\venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run training (in Python)
python -c "
from notebooks.GRPO_Math_Reasoning_Training import *
# Or open the notebook in Jupyter
"
```

## What Happens During Training?

1. **Model Loading** (~2 min): Loads Llama 3.1 8B with 4-bit quantization
2. **LoRA Setup** (~1 min): Configures efficient fine-tuning adapters
3. **Dataset Prep** (~2 min): Processes 7,473 GSM8K math problems
4. **GRPO Training** (~2-4 hours): Reinforcement learning with reward functions
5. **Evaluation** (~10 min): Tests on 100 problems
6. **Export** (~5 min): Saves in multiple formats

## After Training

### Test Your Model

```python
question = "If John has 5 apples and gives 2 to Mary, how many does he have left?"

solution = solve_math_problem(question, model, tokenizer)
print(solution)
```

### Expected Output

```
Let me solve this step by step.

Step 1: John starts with 5 apples.
Step 2: He gives 2 apples to Mary.
Step 3: 5 - 2 = 3

Therefore, John has 3 apples left.

#### 3
```

### Deploy with Ollama

```bash
# Install Ollama
curl https://ollama.ai/install.sh | sh

# Create model
ollama create math-reasoning -f models/Modelfile

# Run
ollama run math-reasoning "What is 15 + 27?"
```

## Troubleshooting

### "CUDA out of memory"
- Restart the runtime and run again
- Reduce batch size in the config

### "Module not found"
- Run the installation cell first
- Restart runtime after installing packages

### "Training is very slow"
- Make sure GPU is enabled
- Check GPU utilization with `nvidia-smi`

### "Low accuracy after training"
- Increase `max_steps` to 1000-2000
- Train for longer

## Next Steps

1. **Improve Accuracy**: Increase training steps
2. **Custom Dataset**: Add your own math problems
3. **Deploy**: Use Ollama for local inference
4. **Share**: Push to HuggingFace Hub

## Need Help?

- Check the [README.md](README.md) for detailed documentation
- Review the [Unsloth docs](https://docs.unsloth.ai/)
- Check the [GRPO tutorial](https://docs.unsloth.ai/basics/reasoning-grpo-and-rl/tutorial-train-your-own-reasoning-model-with-grpo)

