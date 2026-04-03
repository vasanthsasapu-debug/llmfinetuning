"""
Data Preparation for FinQA Fine-Tuning
======================================
Loads FinQA from HuggingFace, formats prompts using shared utils,
tokenizes, and saves processed dataset to disk.

Dataset: dreamerdeo/finqa
Task:    Numerical reasoning over financial tables and text
Splits:  train (6251), validation (883), test (1147)
"""

import json
import logging
import argparse
from pathlib import Path
from typing import Dict

from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer

from utils import (
    load_config,
    logger,
    build_context,
    create_prompt,
    create_prompt_from_example,
)

# ── Dataset Loading ─────────────────────────────────────────────────


def load_finqa(dataset_name: str = "dreamerdeo/finqa") -> DatasetDict:
    """Load FinQA dataset with train/validation/test splits."""
    logger.info(f"Loading dataset: {dataset_name}")
    dataset = load_dataset(dataset_name)

    for split in dataset:
        logger.info(f"  {split}: {len(dataset[split])} examples")

    return dataset


# ── Dataset Analysis ────────────────────────────────────────────────


def analyze_dataset(dataset: DatasetDict) -> Dict:
    """Compute dataset statistics for logging and README."""
    stats = {}

    for split_name in dataset:
        split = dataset[split_name]
        answer_lengths = []
        context_lengths = []
        has_table = 0

        for ex in split:
            answer_lengths.append(len(str(ex.get("answer", ""))))
            context_lengths.append(len(build_context(ex)))
            if ex.get("table"):
                has_table += 1

        n = len(split)
        stats[split_name] = {
            "num_examples": n,
            "pct_with_table": round(100 * has_table / n, 1) if n else 0,
            "avg_context_chars": round(sum(context_lengths) / n) if n else 0,
            "avg_answer_chars": round(sum(answer_lengths) / n) if n else 0,
            "max_context_chars": max(context_lengths) if context_lengths else 0,
        }

    return stats


# ── Tokenization ────────────────────────────────────────────────────


def tokenize_dataset(
    dataset: DatasetDict,
    tokenizer,
    max_seq_length: int = 2048,
) -> DatasetDict:
    """Format prompts, tokenize, and prepare for SFTTrainer."""

    def process(example):
        prompt = create_prompt_from_example(example, for_training=True)

        tokenized = tokenizer(
            prompt,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        tokenized["text"] = prompt  # SFTTrainer uses this field

        return tokenized

    processed = {}
    for split_name, split_data in dataset.items():
        logger.info(
            f"Tokenizing {split_name} ({len(split_data)} examples)..."
        )
        processed[split_name] = split_data.map(
            process,
            remove_columns=split_data.column_names,
            desc=f"Tokenizing {split_name}",
            num_proc=4,
        )

    return DatasetDict(processed)


# ── Main ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Prepare FinQA dataset")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default="./data/processed")
    parser.add_argument("--analyze-only", action="store_true",
                        help="Print stats without tokenizing")
    args = parser.parse_args()

    config = load_config(args.config)

    # Load raw dataset
    dataset = load_finqa(config["dataset"]["name"])

    # Analyze
    stats = analyze_dataset(dataset)
    logger.info(f"Dataset statistics:\n{json.dumps(stats, indent=2)}")

    if args.analyze_only:
        return

    # Show a sample prompt
    sample = dataset["train"][0]
    sample_prompt = create_prompt_from_example(sample, for_training=True)
    logger.info(f"\n{'='*60}\nSample prompt (first 500 chars):\n{'='*60}")
    logger.info(sample_prompt[:500] + "...")

    # Load tokenizer
    logger.info(f"Loading tokenizer: {config['model']['name']}")
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["name"],
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token

    # Tokenize
    processed = tokenize_dataset(
        dataset,
        tokenizer,
        max_seq_length=config["dataset"]["max_seq_length"],
    )

    # Token length stats
    for split_name in processed:
        lengths = [len(x["input_ids"]) for x in processed[split_name]]
        avg_len = sum(lengths) / len(lengths)
        max_len = max(lengths)
        truncated = sum(1 for l in lengths if l >= config["dataset"]["max_seq_length"])
        logger.info(
            f"  {split_name}: avg_tokens={avg_len:.0f}, "
            f"max_tokens={max_len}, "
            f"truncated={truncated}/{len(lengths)}"
        )

    # Save
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    processed.save_to_disk(str(output_path))
    logger.info(f"Saved processed dataset to {output_path}")

    # Also save stats
    stats_path = output_path / "dataset_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved stats to {stats_path}")


if __name__ == "__main__":
    main()
