"""
QLoRA Fine-Tuning: Mistral 7B on FinQA
=======================================
4-bit quantized LoRA training optimized for T4 GPU (16GB VRAM).
Supports W&B logging with --no-wandb fallback.
"""

import os
import logging
import argparse
from pathlib import Path
from typing import Dict

import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from trl import SFTTrainer, SFTConfig

from utils import load_config, get_device_info, logger

# ── Setup Helpers ───────────────────────────────────────────────────


def setup_wandb(config: Dict):
    """Initialize W&B run."""
    import wandb

    wandb.init(
        project=config["wandb"]["project"],
        entity=config["wandb"].get("entity"),
        name=config["training"]["run_name"],
        tags=config["wandb"]["tags"],
        config={
            "model": config["model"]["name"],
            "lora_r": config["lora"]["r"],
            "lora_alpha": config["lora"]["lora_alpha"],
            "learning_rate": config["training"]["learning_rate"],
            "epochs": config["training"]["num_train_epochs"],
            "batch_size": config["training"]["per_device_train_batch_size"],
            "grad_accum": config["training"]["gradient_accumulation_steps"],
        },
    )


def build_bnb_config(config: Dict) -> BitsAndBytesConfig:
    """Build 4-bit quantization config."""
    q = config["quantization"]
    return BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"],
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
    )


def build_lora_config(config: Dict) -> LoraConfig:
    """Build LoRA adapter config."""
    l = config["lora"]
    return LoraConfig(
        r=l["r"],
        lora_alpha=l["lora_alpha"],
        lora_dropout=l["lora_dropout"],
        bias=l["bias"],
        task_type=TaskType.CAUSAL_LM,
        target_modules=l["target_modules"],
    )


def load_model_and_tokenizer(
    config: Dict,
    bnb_config: BitsAndBytesConfig,
):
    """Load Mistral 7B with 4-bit quantization."""
    name = config["model"]["name"]
    logger.info(f"Loading {name}...")

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        name,
        quantization_config=bnb_config,
        device_map=config["model"]["device_map"],
        trust_remote_code=config["model"]["trust_remote_code"],
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)

    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Model loaded: {total:,} parameters")

    return model, tokenizer


def build_training_args(config: Dict, use_wandb: bool) -> SFTConfig:
    """Build SFTConfig from config dict."""
    t = config["training"]
    return SFTConfig(
        output_dir=t["output_dir"],
        num_train_epochs=t["num_train_epochs"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        gradient_checkpointing=t["gradient_checkpointing"],
        optim=t["optim"],
        learning_rate=t["learning_rate"],
        weight_decay=t["weight_decay"],
        max_grad_norm=t["max_grad_norm"],
        warmup_ratio=t["warmup_ratio"],
        lr_scheduler_type=t["lr_scheduler_type"],
        logging_steps=t["logging_steps"],
        eval_strategy=t["eval_strategy"],
        eval_steps=t["eval_steps"],
        save_strategy=t["save_strategy"],
        save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"],
        fp16=t["fp16"],
        bf16=t["bf16"],
        dataloader_num_workers=t["dataloader_num_workers"],
        group_by_length=t["group_by_length"],
        report_to="wandb" if use_wandb else "none",
        run_name=t["run_name"],
        max_seq_length=config["dataset"]["max_seq_length"],
        dataset_text_field="text",
        packing=False,
    )


# ── Main Training Loop ──────────────────────────────────────────────


def train(config_path: str = "configs/config.yaml", use_wandb: bool = True):
    config = load_config(config_path)

    # Log environment
    device_info = get_device_info()
    logger.info(f"Environment: {device_info}")

    if not device_info["cuda_available"]:
        logger.warning("No GPU detected — training will be extremely slow.")

    # W&B
    if use_wandb:
        try:
            setup_wandb(config)
        except Exception as e:
            logger.warning(f"W&B init failed ({e}), continuing without it.")
            use_wandb = False

    # Build components
    bnb_config = build_bnb_config(config)
    lora_config = build_lora_config(config)

    model, tokenizer = load_model_and_tokenizer(config, bnb_config)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load processed dataset
    data_path = "./data/processed"
    logger.info(f"Loading processed dataset from {data_path}")
    dataset = load_from_disk(data_path)
    logger.info(f"  Train: {len(dataset['train'])}, Val: {len(dataset['validation'])}")

    # Trainer
    training_args = build_training_args(config, use_wandb)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        tokenizer=tokenizer,
    )

    # Train
    logger.info("Starting training...")
    logger.info(
        f"  Epochs: {config['training']['num_train_epochs']}, "
        f"Batch: {config['training']['per_device_train_batch_size']}, "
        f"Effective batch: {config['training']['per_device_train_batch_size'] * config['training']['gradient_accumulation_steps']}, "
        f"LR: {config['training']['learning_rate']}"
    )

    train_result = trainer.train()

    # Save final model
    out_path = Path(config["training"]["output_dir"]) / "final_model"
    out_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_path))
    tokenizer.save_pretrained(str(out_path))
    logger.info(f"Model saved to {out_path}")

    # Save training metrics
    metrics = train_result.metrics
    metrics_path = Path(config["training"]["output_dir"]) / "train_metrics.json"
    import json
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Training metrics saved to {metrics_path}")

    if use_wandb:
        import wandb
        wandb.finish()

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Mistral 7B on FinQA")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    args = parser.parse_args()

    train(args.config, use_wandb=not args.no_wandb)
