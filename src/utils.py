"""
Shared Utilities for FinQA Fine-Tuning Pipeline
================================================
Single source of truth for: config loading, prompt formatting,
table rendering, metric computation, and answer extraction.
"""

import re
import yaml
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> Dict:
    """Load YAML config. Searches common locations if path not found."""
    candidates = [
        path,
        Path(__file__).resolve().parent.parent / path,
        Path(__file__).resolve().parent.parent / "configs" / "config.yaml",
    ]
    for p in candidates:
        p = Path(p)
        if p.exists():
            with open(p) as f:
                return yaml.safe_load(f)
    raise FileNotFoundError(f"Config not found. Tried: {candidates}")


# ── Table Formatting ────────────────────────────────────────────────

def format_table(table: List[List[str]]) -> str:
    """
    Render a FinQA table as aligned markdown.

    FinQA tables are list-of-lists where row[0] is the header.
    Empty first-column cells are common (row labels).
    """
    if not table:
        return ""

    # compute column widths
    col_widths = [0] * len(table[0])
    for row in table:
        for j, cell in enumerate(row):
            col_widths[j] = max(col_widths[j], len(str(cell).strip()))

    def _fmt_row(row: List[str]) -> str:
        parts = []
        for j, cell in enumerate(row):
            w = col_widths[j] if j < len(col_widths) else 10
            parts.append(str(cell).strip().ljust(w))
        return "| " + " | ".join(parts) + " |"

    lines = [_fmt_row(table[0])]
    lines.append(
        "| " + " | ".join("-" * w for w in col_widths) + " |"
    )
    for row in table[1:]:
        lines.append(_fmt_row(row))

    return "\n".join(lines)


# ── Prompt Construction ─────────────────────────────────────────────

SYSTEM_INSTRUCTION = (
    "You are a financial analyst. Using the provided context and table, "
    "answer the question with a precise numerical answer. Show your "
    "calculation steps."
)


def build_context(example: Dict) -> str:
    """Combine pre_text, table, and post_text into a single context string."""
    parts: List[str] = []

    pre = example.get("pre_text") or []
    if pre:
        text = " ".join(pre) if isinstance(pre, list) else str(pre)
        parts.append(text.strip())

    table = example.get("table")
    if table:
        parts.append("\nTable:\n" + format_table(table))

    post = example.get("post_text") or []
    if post:
        text = " ".join(post) if isinstance(post, list) else str(post)
        parts.append(text.strip())

    return "\n\n".join(parts)


def create_prompt(
    context: str,
    question: str,
    answer: Optional[str] = None,
) -> str:
    """
    Build a Mistral-format prompt.

    Training:  includes answer, ends with </s>
    Inference: no answer, model generates after [/INST]
    """
    base = (
        f"<s>[INST] {SYSTEM_INSTRUCTION}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question} [/INST]"
    )
    if answer is not None:
        return f"{base}\n{answer}</s>"
    return base


def create_prompt_from_example(
    example: Dict,
    for_training: bool = True,
) -> str:
    """Convenience: build prompt directly from a dataset example."""
    context = build_context(example)
    question = example.get("question", "")
    answer = example.get("answer") if for_training else None
    return create_prompt(context, question, answer)


# ── Answer Extraction & Metrics ─────────────────────────────────────

_NUMBER_RE = re.compile(
    r"-?\$?\s*[\d,]+\.?\d*\s*%?"      # e.g. $1,234.56  or  30.49%
    r"|"
    r"-?\d+\.?\d*\s*%?"               # plain numbers
)


def extract_numerical(text: str) -> Optional[float]:
    """
    Pull the first number from a string.

    Handles: $1,234.56  |  30.49%  |  -12.3  |  1234
    Returns the raw float (percentages are divided by 100).
    """
    if not text:
        return None
    match = _NUMBER_RE.search(text)
    if not match:
        return None
    raw = match.group().replace("$", "").replace(",", "").strip()
    is_pct = raw.endswith("%")
    raw = raw.rstrip("%").strip()
    try:
        val = float(raw)
        return val / 100.0 if is_pct else val
    except ValueError:
        return None


def normalize_answer(text: str) -> str:
    """Lowercase, strip whitespace and common punctuation for comparison."""
    text = text.lower().strip()
    # remove dollar signs, commas, trailing periods
    text = re.sub(r"[$,]", "", text)
    text = text.rstrip(".")
    return text.strip()


def compute_exact_match(pred: str, gold: str) -> float:
    """Binary exact match after normalization."""
    return 1.0 if normalize_answer(pred) == normalize_answer(gold) else 0.0


def compute_token_f1(pred: str, gold: str) -> float:
    """Token-level F1 between prediction and gold answer."""
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()

    if not gold_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0

    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_numerical_match(
    pred: str,
    gold: str,
    tolerance: float = 0.01,
) -> Optional[float]:
    """
    Compare extracted numbers with relative tolerance.

    Returns 1.0 (match), 0.0 (mismatch), or None if either side
    has no extractable number.
    """
    pred_num = extract_numerical(pred)
    gold_num = extract_numerical(gold)

    if pred_num is None or gold_num is None:
        return None

    if gold_num == 0:
        return 1.0 if abs(pred_num) < 1e-6 else 0.0

    return 1.0 if abs(pred_num - gold_num) / abs(gold_num) <= tolerance else 0.0


# ── Few-Shot Sampling ───────────────────────────────────────────────

def get_few_shot_examples(
    dataset,
    n_shots: int = 5,
    seed: int = 42,
    max_context_len: int = 800,
) -> List[Dict]:
    """
    Sample short, diverse examples for few-shot prompting baseline.

    Prefers examples with short contexts so the prompt fits in
    the context window alongside the actual question.
    """
    import random
    random.seed(seed)

    # filter to short examples
    candidates = []
    for ex in dataset:
        ctx_len = len(build_context(ex))
        if ctx_len <= max_context_len and ex.get("answer"):
            candidates.append(ex)

    if len(candidates) < n_shots:
        candidates = list(dataset)[:n_shots * 3]

    return random.sample(candidates, min(n_shots, len(candidates)))


def build_few_shot_prompt(
    examples: List[Dict],
    context: str,
    question: str,
) -> str:
    """Build a prompt with few-shot demonstrations prepended."""
    shots = []
    for ex in examples:
        ctx = build_context(ex)
        q = ex["question"]
        a = ex["answer"]
        shots.append(
            f"Context:\n{ctx}\n\nQuestion: {q}\n\nAnswer: {a}"
        )

    demos = "\n\n---\n\n".join(shots)

    return (
        f"<s>[INST] {SYSTEM_INSTRUCTION}\n\n"
        f"Here are some examples:\n\n{demos}\n\n---\n\n"
        f"Now answer the following:\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question} [/INST]"
    )


# ── Platform Detection ──────────────────────────────────────────────

def detect_platform() -> str:
    """Detect runtime: kaggle, colab, or local."""
    import os
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    try:
        import google.colab  # noqa
        return "colab"
    except ImportError:
        pass
    return "local"


def get_device_info() -> Dict[str, Any]:
    """Return GPU info for logging."""
    import torch
    info = {
        "platform": detect_platform(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if info["cuda_available"]:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_mem / 1e9, 1
        )
    return info
