#!/usr/bin/env python3
"""
Model Export Script
Export the fine-tuned model to various formats.

Usage:
    python scripts/export_model.py --model_path ./models/math_reasoning_llama --format all
"""

import argparse
import os
from pathlib import Path


def export_to_huggingface(model, tokenizer, output_path: str):
    """Export model to HuggingFace format."""
    print(f"📦 Exporting to HuggingFace format: {output_path}")
    
    model.save_pretrained_merged(
        output_path,
        tokenizer,
        save_method="merged_16bit",
    )
    
    print(f"✅ HuggingFace export complete!")


def export_to_gguf(model, tokenizer, output_path: str, quantization: str = "q4_k_m"):
    """Export model to GGUF format for Ollama."""
    print(f"📦 Exporting to GGUF format: {output_path}")
    print(f"   Quantization: {quantization}")
    
    model.save_pretrained_gguf(
        output_path,
        tokenizer,
        quantization_method=quantization,
    )
    
    print(f"✅ GGUF export complete!")
    print(f"\n📝 To use with Ollama:")
    print(f"   1. Create a Modelfile pointing to the .gguf file")
    print(f"   2. Run: ollama create math-reasoning -f Modelfile")
    print(f"   3. Use: ollama run math-reasoning")


def push_to_hub(model, tokenizer, repo_name: str, token: str):
    """Push model to HuggingFace Hub."""
    print(f"📤 Pushing to HuggingFace Hub: {repo_name}")
    
    model.push_to_hub_merged(
        repo_name,
        tokenizer,
        save_method="merged_16bit",
        token=token,
    )
    
    print(f"✅ Model pushed to: https://huggingface.co/{repo_name}")


def main():
    parser = argparse.ArgumentParser(description="Export math reasoning model")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the trained model (LoRA weights)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["hf", "gguf", "all"],
        default="all",
        help="Export format (default: all)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./models",
        help="Output directory for exports",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default="q4_k_m",
        choices=["q4_k_m", "q5_k_m", "q8_0", "f16"],
        help="GGUF quantization method (default: q4_k_m)",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Push to HuggingFace Hub",
    )
    parser.add_argument(
        "--hub_repo",
        type=str,
        help="HuggingFace Hub repository name (required if --push_to_hub)",
    )
    parser.add_argument(
        "--hub_token",
        type=str,
        help="HuggingFace Hub token (or set HF_TOKEN env var)",
    )
    
    args = parser.parse_args()
    
    # Import here to avoid slow import if just checking help
    from unsloth import FastLanguageModel
    
    # Load model
    print(f"🚀 Loading model from: {args.model_path}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        args.model_path,
        dtype=None,
        load_in_4bit=True,
    )
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Export based on format
    if args.format in ["hf", "all"]:
        hf_path = output_dir / "math_reasoning_llama_hf"
        export_to_huggingface(model, tokenizer, str(hf_path))
    
    if args.format in ["gguf", "all"]:
        gguf_path = output_dir / "math_reasoning_llama_gguf"
        export_to_gguf(model, tokenizer, str(gguf_path), args.quantization)
    
    # Push to Hub if requested
    if args.push_to_hub:
        if not args.hub_repo:
            print("❌ Error: --hub_repo required when using --push_to_hub")
            return
        
        token = args.hub_token or os.environ.get("HF_TOKEN")
        if not token:
            print("❌ Error: HuggingFace token required (--hub_token or HF_TOKEN env var)")
            return
        
        push_to_hub(model, tokenizer, args.hub_repo, token)
    
    print("\n🎉 Export complete!")


if __name__ == "__main__":
    main()

