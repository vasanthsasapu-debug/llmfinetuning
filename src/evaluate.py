"""
Evaluation: Base vs Fine-tuned vs Few-shot on FinQA
====================================================
Three-way comparison with FinQA-appropriate metrics:
  - Exact match (normalized string comparison)
  - Token-level F1
  - Numerical accuracy (1% tolerance)
  - Error type classification
"""

import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict

import torch
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from utils import (
    load_config,
    logger,
    build_context,
    create_prompt,
    build_few_shot_prompt,
    get_few_shot_examples,
    compute_exact_match,
    compute_token_f1,
    compute_numerical_match,
    extract_numerical,
)

# ── Result Container ────────────────────────────────────────────────


@dataclass
class EvalResult:
    """Holds evaluation metrics for a single model type."""

    model_type: str
    num_samples: int = 0
    exact_match: float = 0.0
    token_f1: float = 0.0
    numerical_accuracy: float = 0.0
    numerical_evaluated: int = 0  # how many had extractable numbers
    predictions: List[Dict] = field(default_factory=list)


# ── Model Loading ───────────────────────────────────────────────────


def load_base_model(model_name: str, device: str = "auto"):
    """Load base Mistral model with 4-bit quantization."""
    logger.info(f"Loading base model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map=device,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    model.eval()
    return model, tokenizer


def load_finetuned_model(
    adapter_path: str,
    base_model_name: str,
    device: str = "auto",
):
    """Load fine-tuned model = base + LoRA adapter."""
    logger.info(f"Loading fine-tuned model: {adapter_path}")

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map=device,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return model, tokenizer


# ── Generation ──────────────────────────────────────────────────────


def generate_answer(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
) -> str:
    """Generate a single answer from a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.1,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # decode only newly generated tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ── Evaluation Loop ─────────────────────────────────────────────────


def evaluate_model(
    model,
    tokenizer,
    test_data: List[Dict],
    model_type: str,
    config: Dict,
    few_shot_examples: Optional[List[Dict]] = None,
) -> EvalResult:
    """
    Run evaluation on test data.

    For few-shot: prepend demonstration examples to each prompt.
    For base/finetuned: standard single-example prompts.
    """
    num_samples = min(config["evaluation"]["num_samples"], len(test_data))
    max_new_tokens = config["evaluation"]["max_new_tokens"]
    tolerance = config["evaluation"]["numerical_tolerance"]

    logger.info(f"Evaluating {model_type} on {num_samples} samples...")

    result = EvalResult(model_type=model_type, num_samples=num_samples)

    exact_matches = []
    f1_scores = []
    num_matches = []

    for sample in tqdm(test_data[:num_samples], desc=model_type):
        context = build_context(sample)
        question = sample.get("question", "")
        gold = str(sample.get("answer", ""))

        # Build prompt
        if few_shot_examples and model_type == "few_shot":
            prompt = build_few_shot_prompt(few_shot_examples, context, question)
        else:
            prompt = create_prompt(context, question, answer=None)

        # Generate
        pred = generate_answer(model, tokenizer, prompt, max_new_tokens)

        # Metrics
        em = compute_exact_match(pred, gold)
        f1 = compute_token_f1(pred, gold)
        nm = compute_numerical_match(pred, gold, tolerance)

        exact_matches.append(em)
        f1_scores.append(f1)
        if nm is not None:
            num_matches.append(nm)

        # Store individual predictions for analysis
        result.predictions.append(
            {
                "question": question,
                "gold": gold,
                "prediction": pred,
                "exact_match": em,
                "f1": f1,
                "numerical_match": nm,
            }
        )

    result.exact_match = float(np.mean(exact_matches))
    result.token_f1 = float(np.mean(f1_scores))
    result.numerical_accuracy = float(np.mean(num_matches)) if num_matches else 0.0
    result.numerical_evaluated = len(num_matches)

    return result


# ── 3-Way Comparison ────────────────────────────────────────────────


def run_comparison(config: Dict, finetuned_path: str) -> Dict[str, EvalResult]:
    """Run base vs fine-tuned vs few-shot comparison."""

    base_model_name = config["model"]["name"]

    # Load test data
    logger.info("Loading FinQA test data...")
    dataset = load_dataset(config["dataset"]["name"])
    test_split = config["dataset"].get("test_split", "test")
    test_data = list(dataset[test_split])
    logger.info(f"  Test set: {len(test_data)} examples")

    # Prepare few-shot examples from training set
    train_data = dataset[config["dataset"]["train_split"]]
    few_shot_examples = get_few_shot_examples(
        train_data,
        n_shots=config["evaluation"]["num_few_shot"],
    )
    logger.info(f"  Few-shot examples: {len(few_shot_examples)}")

    results = {}

    # ── 1. Base model ───────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATING: Base model (no fine-tuning)")
    logger.info("=" * 60)

    model, tokenizer = load_base_model(base_model_name)
    results["base"] = evaluate_model(
        model, tokenizer, test_data, "base", config
    )

    # ── 2. Few-shot (same base model, different prompting) ──────
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATING: Few-shot prompting (5 examples)")
    logger.info("=" * 60)

    results["few_shot"] = evaluate_model(
        model,
        tokenizer,
        test_data,
        "few_shot",
        config,
        few_shot_examples=few_shot_examples,
    )

    # Free base model memory before loading fine-tuned
    del model
    torch.cuda.empty_cache()

    # ── 3. Fine-tuned model ─────────────────────────────────────
    if Path(finetuned_path).exists():
        logger.info("\n" + "=" * 60)
        logger.info("EVALUATING: Fine-tuned model (QLoRA)")
        logger.info("=" * 60)

        model, tokenizer = load_finetuned_model(
            finetuned_path, base_model_name
        )
        results["finetuned"] = evaluate_model(
            model, tokenizer, test_data, "finetuned", config
        )
        del model
        torch.cuda.empty_cache()
    else:
        logger.warning(
            f"Fine-tuned model not found at {finetuned_path}. "
            "Skipping fine-tuned evaluation."
        )

    return results


# ── Reporting ───────────────────────────────────────────────────────


def print_results(results: Dict[str, EvalResult]):
    """Print formatted comparison table."""
    print("\n" + "=" * 75)
    print("  EVALUATION RESULTS — FinQA")
    print("=" * 75)
    print(
        f"  {'Model':<20} {'Exact Match':>12} {'Token F1':>10} "
        f"{'Num Accuracy':>13} {'Samples':>8}"
    )
    print("  " + "-" * 65)

    for name, r in results.items():
        print(
            f"  {name:<20} {r.exact_match:>12.4f} {r.token_f1:>10.4f} "
            f"{r.numerical_accuracy:>13.4f} {r.num_samples:>8}"
        )

    print("=" * 75)

    # Improvement summary
    if "base" in results and "finetuned" in results:
        base = results["base"]
        ft = results["finetuned"]
        print("\n  IMPROVEMENT (Fine-tuned vs Base):")
        print(f"    Exact Match:      +{(ft.exact_match - base.exact_match) * 100:.2f}%")
        print(f"    Token F1:         +{(ft.token_f1 - base.token_f1) * 100:.2f}%")
        print(f"    Num Accuracy:     +{(ft.numerical_accuracy - base.numerical_accuracy) * 100:.2f}%")

    if "base" in results and "few_shot" in results:
        base = results["base"]
        fs = results["few_shot"]
        print("\n  IMPROVEMENT (Few-shot vs Base):")
        print(f"    Exact Match:      +{(fs.exact_match - base.exact_match) * 100:.2f}%")
        print(f"    Token F1:         +{(fs.token_f1 - base.token_f1) * 100:.2f}%")
        print(f"    Num Accuracy:     +{(fs.numerical_accuracy - base.numerical_accuracy) * 100:.2f}%")

    print()


# ── Main ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Evaluate FinQA models")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument(
        "--finetuned",
        default="./results/finqa-mistral-qlora/final_model",
        help="Path to fine-tuned adapter",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override number of test samples",
    )
    parser.add_argument(
        "--output",
        default="./results/evaluation_results.json",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.samples:
        config["evaluation"]["num_samples"] = args.samples

    # Run comparison
    results = run_comparison(config, args.finetuned)

    # Print
    print_results(results)

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Serialize: convert predictions list but keep metrics
    serializable = {}
    for name, r in results.items():
        d = asdict(r)
        # Keep only first 20 predictions to limit file size
        d["predictions"] = d["predictions"][:20]
        serializable[name] = d

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)
    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
