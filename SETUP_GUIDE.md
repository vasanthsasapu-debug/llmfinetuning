# Setup Guide: Fine-Tuning Mistral 7B on FinQA

Step-by-step instructions to set up and run the project on Kaggle, Google Cloud, or a local machine.

---

## 1. Prerequisites

### Hardware

| Platform | GPU | VRAM | Cost | Best for |
|----------|-----|------|------|----------|
| **Kaggle** | 2× T4 | 16GB each | Free (30 hrs/week) | Experimentation, quick runs |
| **Google Cloud** | T4 | 16GB | ~$0.35/hr ($300 free credits) | Full training, sweeps |
| **Local** | RTX 3090+ | 24GB+ | One-time | If you have it |

Minimum: 16GB VRAM. QLoRA keeps memory usage at ~6GB, so a single T4 works.

### Software

Python 3.10+, CUDA 11.8+, Git, ~20GB disk space (model weights + data).

### Accounts

**Hugging Face** (free) — for model and dataset access. Sign up at [huggingface.co/join](https://huggingface.co/join). Accept the Mistral license at [huggingface.co/mistralai/Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2).

**Weights & Biases** (free tier, optional) — for experiment tracking. Sign up at [wandb.ai](https://wandb.ai/site). The project works without it using the `--no-wandb` flag.

---

## 2. Environment setup

### Option A: Local or cloud VM

```bash
# Clone the project
git clone https://github.com/yourusername/llm-finetuning.git
cd llm-finetuning

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Linux/Mac
# venv\Scripts\activate       # Windows

# Install PyTorch with CUDA
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118

# Install project dependencies
pip install -r requirements.txt

# Authenticate
huggingface-cli login         # paste token from huggingface.co/settings/tokens
wandb login                   # paste API key from wandb.ai/authorize (optional)
```

### Option B: Kaggle notebook

```python
# Cell 1: Install
!pip install -q transformers>=4.38.0 peft>=0.8.0 bitsandbytes>=0.42.0 \
    trl>=0.7.10 datasets wandb accelerate scikit-learn

# Cell 2: Authenticate
from huggingface_hub import login
login(token="YOUR_HF_TOKEN")

import wandb
wandb.login(key="YOUR_WANDB_KEY")  # optional

# Cell 3: Clone project
!git clone https://github.com/yourusername/llm-finetuning.git
%cd llm-finetuning
```

Enable GPU: **Settings → Accelerator → GPU T4 x2**

### Option C: Google Cloud

```bash
# Create VM with T4
gcloud compute instances create llm-train \
  --zone=us-central1-a \
  --machine-type=n1-standard-8 \
  --accelerator=type=nvidia-tesla-t4,count=1 \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --maintenance-policy=TERMINATE

# SSH in
gcloud compute ssh llm-train --zone=us-central1-a

# Setup
git clone https://github.com/yourusername/llm-finetuning.git
cd llm-finetuning
pip install -r requirements.txt
huggingface-cli login
wandb login
```

**Important:** stop the instance when done to save credits.
```bash
gcloud compute instances stop llm-train --zone=us-central1-a
```

---

## 3. Running the pipeline

### Step 1: Prepare data (5–10 minutes)

```bash
python src/data_prep.py
```

This downloads FinQA from HuggingFace (~50MB), formats each example into Mistral instruction prompts with properly rendered financial tables, tokenizes with the Mistral tokenizer, and saves to `./data/processed/`.

You can inspect the dataset without tokenizing:
```bash
python src/data_prep.py --analyze-only
```

Expected output:
```
Loading dataset: dreamerdeo/finqa
  train: 6251 examples
  validation: 883 examples
  test: 1147 examples
Tokenizing train (6251 examples)...
Tokenizing validation (883 examples)...
Tokenizing test (1147 examples)...
Saved processed dataset to ./data/processed
```

### Step 2: Train (3–5 hours on T4)

```bash
python src/train.py                # with W&B tracking
python src/train.py --no-wandb     # without W&B
```

The script loads Mistral 7B in 4-bit, applies LoRA adapters, trains for 3 epochs, and saves the final adapter to `./results/finqa-mistral-qlora/final_model/`.

Expected output:
```
Loading mistralai/Mistral-7B-Instruct-v0.2...
Model loaded: 7,241,748,480 parameters
trainable params: 13,107,200 || all params: 7,241,748,480 || trainable%: 0.1810
  Train: 6251, Val: 883
Starting training...
{'loss': 1.234, 'learning_rate': 0.0002, 'epoch': 0.1}
...
Model saved to ./results/finqa-mistral-qlora/final_model
```

### Step 3: Evaluate (15–30 minutes)

```bash
python src/evaluate.py --samples 200
```

Runs three evaluations in sequence: base model (zero-shot), base model with 5-shot prompting, and the fine-tuned model. Prints a comparison table and saves detailed results including per-sample predictions to `./results/evaluation_results.json`.

### Step 4: Inference

```bash
# Interactive CLI
python src/inference.py --mode cli

# Gradio web UI (opens at localhost:7860)
python src/inference.py --mode gradio

# Single prediction
python src/inference.py --mode single \
    --context "Revenue was \$10M in 2023, up from \$8M in 2022." \
    --question "What was the revenue growth rate?"
```

### Step 5: Hyperparameter sweep (optional)

```bash
python src/sweep.py --quick         # 3 experiments, ~12 hours
python src/sweep.py                 # 24 experiments, use GCP
python src/sweep.py --no-wandb      # without W&B
```

The quick sweep tests three configurations: r=8/lr=2e-4, r=16/lr=2e-4, r=8/lr=1e-4. The full sweep runs all combinations of LoRA rank [4, 8, 16, 32] × learning rate [1e-4, 2e-4, 5e-4] × epochs [2, 3]. Results are saved to `./results/sweep_results.json`.

---

## 4. Configuration

Everything is controlled by `configs/config.yaml`. The key parameters to tune:

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| `lora.r` | 16 | 4–64 | Higher = more capacity, more memory |
| `training.learning_rate` | 2e-4 | 1e-4 to 5e-4 | Higher = faster but less stable |
| `training.num_train_epochs` | 3 | 2–5 | More = better fit, risk of overfit |
| `training.per_device_train_batch_size` | 4 | 2–8 | Higher = faster, more memory |

If you hit memory issues, reduce batch size and increase gradient accumulation to keep the effective batch size at 16:
```yaml
training:
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8
```

---

## 5. Troubleshooting

**CUDA out of memory** — reduce `per_device_train_batch_size` to 2 and increase `gradient_accumulation_steps` to 8.

**Model access denied (401)** — go to [huggingface.co/mistralai/Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2), click "Agree and access repository", then run `huggingface-cli login`.

**bitsandbytes CUDA error** — reinstall: `pip uninstall bitsandbytes && pip install bitsandbytes --no-cache-dir`

**W&B connection issues** — use `--no-wandb` flag. Training works identically without it.

**Disk space** — clear the HuggingFace cache: `rm -rf ~/.cache/huggingface/hub` or set `export HF_HOME=/path/with/space`

---

## 6. Expected timeline

| Step | Duration | Notes |
|------|----------|-------|
| Environment setup | 15–30 min | One-time |
| Data preparation | 5–10 min | Downloads ~50MB |
| Training | 3–5 hours | Single T4 GPU |
| Evaluation | 15–30 min | 200 test samples |
| Sweep (quick) | ~12 hours | 3 experiments |
| **Total (no sweep)** | **~4–6 hours** | First run |

---

## 7. After training

Push to GitHub:
```bash
git init
git add .
git commit -m "FinQA fine-tuning with QLoRA"
git remote add origin https://github.com/yourusername/llm-finetuning.git
git push -u origin main
```

Upload the trained adapter to HuggingFace Hub:
```python
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path="./results/finqa-mistral-qlora/final_model",
    repo_id="yourusername/finqa-mistral-qlora",
    repo_type="model",
)
```

Deploy the Gradio demo to HuggingFace Spaces for a live demo link in your README.
