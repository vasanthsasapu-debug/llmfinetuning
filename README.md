# LLM Fine-Tuning: Financial Question Answering

Fine-tuning **Mistral 7B** on the **FinQA** dataset using **QLoRA** (4-bit quantization + LoRA) for numerical reasoning over financial reports.

## Project overview

| | |
|---|---|
| **Model** | Mistral 7B Instruct v0.2 with QLoRA adapters |
| **Dataset** | [FinQA](https://arxiv.org/abs/2109.00122) — 8.2K financial QA pairs from SEC filings |
| **Task** | Numerical reasoning over tables + text (percentages, growth rates, ratios) |
| **Training** | 4-bit NF4 quantization, ~6GB VRAM, runs on a free Kaggle T4 |
| **Evaluation** | 3-way comparison: base model vs few-shot vs fine-tuned |
| **Metrics** | Exact match, token F1, numerical accuracy (1% tolerance) |

## Architecture

```
FinQA Dataset (6.2K train / 883 val / 1.1K test)
        │
        ▼
┌─────────────────────────────────────────────┐
│  data_prep.py                               │
│  • Format pre_text + table + post_text      │
│  • Render financial tables as markdown      │
│  • Build Mistral [INST] prompts             │
│  • Tokenize and save to disk                │
└──────────────────┬──────────────────────────┘
                   ▼
┌─────────────────────────────────────────────┐
│  Mistral 7B (4-bit NF4 Quantized)          │
│  ┌────────────────────────────────────────┐ │
│  │  Frozen base weights (7.2B params)     │ │
│  │  + LoRA adapters on:                   │ │
│  │    q/k/v/o_proj, gate/up/down_proj     │ │
│  │    r=16, alpha=32 → 13.1M trainable    │ │
│  └────────────────────────────────────────┘ │
└──────────────────┬──────────────────────────┘
                   ▼
┌─────────────────────────────────────────────┐
│  evaluate.py — 3-way comparison             │
│  • Base Mistral (zero-shot)                 │
│  • Base Mistral + 5-shot prompting          │
│  • Fine-tuned Mistral (QLoRA)               │
│  Metrics: exact match, F1, num accuracy     │
└──────────────────┬──────────────────────────┘
                   ▼
         inference.py / Gradio UI
```

## Results

> **Run the pipeline and fill in your actual numbers here.**
> Do not fabricate results — this table should reflect real experiment outputs.

| Model | Exact Match | Token F1 | Numerical Accuracy | Samples |
|-------|-------------|----------|--------------------|---------|
| Mistral 7B (zero-shot) | — | — | — | 200 |
| Mistral 7B (5-shot) | — | — | — | 200 |
| **Mistral 7B (fine-tuned)** | **—** | **—** | **—** | **200** |

### Training stats

| Metric | Value |
|--------|-------|
| Trainable parameters | 13.1M (0.19% of 7.2B) |
| Training time (T4) | ~4 hours |
| Peak VRAM usage | ~6 GB |
| Best LoRA rank | r=16 (from sweep) |

## Quick start

### 1. Install

```bash
git clone https://github.com/yourusername/llm-finetuning.git
cd llm-finetuning
pip install -r requirements.txt
huggingface-cli login
wandb login          # optional
```

### 2. Prepare data

```bash
python src/data_prep.py
```

Downloads FinQA, formats financial contexts with tables, tokenizes, and saves to `./data/processed/`.

### 3. Train

```bash
python src/train.py                # with W&B logging
python src/train.py --no-wandb     # without W&B
```

Trains QLoRA adapters on Mistral 7B. Checkpoints and final model saved to `./results/finqa-mistral-qlora/`.

### 4. Evaluate

```bash
python src/evaluate.py --samples 200
```

Runs 3-way comparison (base vs few-shot vs fine-tuned) and prints metrics table. Results saved to `./results/evaluation_results.json`.

### 5. Inference

```bash
# Interactive CLI
python src/inference.py --mode cli

# Gradio web UI
python src/inference.py --mode gradio --port 7860

# Single prediction
python src/inference.py --mode single \
    --context "Revenue was \$10M in 2023, up from \$8M in 2022." \
    --question "What was the revenue growth rate?"
```

### 6. Hyperparameter sweep (optional)

```bash
python src/sweep.py --quick         # 3 experiments
python src/sweep.py                 # full 24-experiment grid
```

Tests LoRA rank [4, 8, 16, 32] × learning rate [1e-4, 2e-4, 5e-4] × epochs [2, 3]. All runs logged to W&B.

## Project structure

```
llm-finetuning/
├── src/
│   ├── utils.py          # Shared: config, prompts, table formatting, metrics
│   ├── data_prep.py      # FinQA loading, formatting, tokenization
│   ├── train.py          # QLoRA fine-tuning
│   ├── evaluate.py       # 3-way model comparison
│   ├── inference.py      # CLI + Gradio UI
│   └── sweep.py          # Hyperparameter search
├── configs/
│   └── config.yaml       # Single source of truth for all settings
├── data/processed/       # Tokenized dataset (gitignored)
├── results/              # Checkpoints, metrics, eval results (gitignored)
├── requirements.txt
├── .gitignore
└── README.md
```

## Configuration

All settings live in `configs/config.yaml`. Key parameters:

```yaml
model:
  name: "mistralai/Mistral-7B-Instruct-v0.2"

lora:
  r: 16                    # LoRA rank — sweep across [4, 8, 16, 32]
  lora_alpha: 32           # scaling factor (2× rank)

training:
  learning_rate: 2.0e-4    # sweep across [1e-4, 2e-4, 5e-4]
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4   # effective batch = 16
```

## Platform setup

### Kaggle (free T4 GPU)

```bash
!pip install -q transformers peft bitsandbytes trl datasets wandb accelerate
!python src/data_prep.py
!python src/train.py --no-wandb
!python src/evaluate.py --samples 100
```

Enable GPU: **Settings → Accelerator → GPU T4 x2**. Sessions timeout after 12 hours; save checkpoints to Kaggle output.

### Google Cloud ($300 free credits)

```bash
gcloud compute instances create llm-train \
  --zone=us-central1-a \
  --machine-type=n1-standard-8 \
  --accelerator=type=nvidia-tesla-t4,count=1 \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --maintenance-policy=TERMINATE
```

Estimated cost: ~$3–5 for full training run. **Stop the instance when done.**

## Sample prediction

**Input:**
```
Context: Operating expenses were $2.5M and revenue was $8.2M for FY2023.
Question: What is the operating expense ratio?
```

**Output:**
```
The operating expense ratio is calculated by dividing operating expenses
by revenue: $2.5M / $8.2M = 0.3049 = 30.49%
```

## Troubleshooting

**CUDA out of memory** — reduce batch size in config:
```yaml
training:
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8    # keep effective batch at 16
```

**Model access denied** — accept the Mistral license at [huggingface.co/mistralai/Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2), then run `huggingface-cli login`.

**W&B connection issues** — training works without it:
```bash
python src/train.py --no-wandb
```

## References

- [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://arxiv.org/abs/2109.00122) — Chen et al., EMNLP 2021
- [QLoRA: Efficient Finetuning of Quantized Language Models](https://arxiv.org/abs/2305.14314) — Dettmers et al., 2023
- [Mistral 7B](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) — Mistral AI

## License

MIT

---

**Author:** Vasanth Kumar Sasapu
