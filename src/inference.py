"""
Inference: Fine-Tuned FinQA Model
=================================
Modes: CLI interactive, Gradio web UI, single prediction.
Uses shared prompt templates from utils.
"""

import logging
import argparse
from typing import Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from utils import load_config, create_prompt, format_table, logger

# ── Model Wrapper ───────────────────────────────────────────────────


class FinQAModel:
    """Inference wrapper for the fine-tuned FinQA model."""

    def __init__(
        self,
        adapter_path: str,
        base_model: str = "mistralai/Mistral-7B-Instruct-v0.2",
        load_in_4bit: bool = True,
    ):
        self.adapter_path = adapter_path
        self.base_model_name = base_model
        self._load(load_in_4bit)

    def _load(self, load_in_4bit: bool):
        logger.info(f"Loading model from {self.adapter_path}...")

        self.tokenizer = AutoTokenizer.from_pretrained(self.adapter_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = None
        if load_in_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        base = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )

        self.model = PeftModel.from_pretrained(base, self.adapter_path)
        self.model.eval()
        logger.info("Model loaded.")

    def predict(
        self,
        context: str,
        question: str,
        table_text: Optional[str] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.1,
    ) -> Dict[str, str]:
        """Generate prediction for a financial question."""
        full_context = context
        if table_text and table_text.strip():
            full_context += f"\n\nTable:\n{table_text}"

        prompt = create_prompt(full_context, question, answer=None)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 0.01),
                top_p=0.95,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1] :]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        return {
            "answer": answer,
            "tokens_generated": len(new_tokens),
        }


# ── Gradio UI ───────────────────────────────────────────────────────


def launch_gradio(model: FinQAModel, port: int = 7860):
    """Launch Gradio web interface."""
    import gradio as gr

    def predict_fn(context: str, table: str, question: str):
        result = model.predict(
            context=context,
            question=question,
            table_text=table if table.strip() else None,
        )
        return result["answer"]

    demo = gr.Interface(
        fn=predict_fn,
        inputs=[
            gr.Textbox(
                label="Financial Context",
                lines=6,
                placeholder="Paste financial report text here...",
            ),
            gr.Textbox(
                label="Table (optional, markdown format)",
                lines=4,
                placeholder="| Header1 | Header2 |\n| --- | --- |\n| val1 | val2 |",
            ),
            gr.Textbox(
                label="Question",
                lines=2,
                placeholder="What was the revenue growth rate?",
            ),
        ],
        outputs=gr.Textbox(label="Answer", lines=3),
        title="FinQA: Financial Question Answering",
        description=(
            "Fine-tuned Mistral 7B (QLoRA) for numerical reasoning "
            "over financial data. Ask questions about financial tables "
            "and reports."
        ),
        examples=[
            [
                "The company reported revenue of $10.5 billion in 2023, "
                "up from $8.2 billion in 2022. Operating expenses were "
                "$7.1 billion in 2023.",
                "",
                "What was the year-over-year revenue growth rate?",
            ],
            [
                "Operating expenses were $2.5M and revenue was $8.2M for FY2023.",
                "",
                "What is the operating expense ratio?",
            ],
            [
                "",
                "| Year | Revenue | Net Income |\n| --- | --- | --- |\n"
                "| 2022 | $4.2B | $890M |\n| 2023 | $5.1B | $1.05B |",
                "What was the net income margin in 2023?",
            ],
        ],
    )

    demo.launch(server_port=port, share=True)


# ── Interactive CLI ─────────────────────────────────────────────────


def interactive_cli(model: FinQAModel):
    """Interactive CLI for testing."""
    print("\n" + "=" * 60)
    print("  FinQA — Interactive Mode")
    print("  Type 'quit' to exit")
    print("=" * 60)

    while True:
        print("\n" + "-" * 40)
        context = input("Context: ").strip()
        if context.lower() == "quit":
            break

        table = input("Table (Enter to skip): ").strip()
        question = input("Question: ").strip()

        if not question:
            print("No question provided, skipping.")
            continue

        result = model.predict(
            context=context,
            question=question,
            table_text=table if table else None,
        )

        print(f"\n  Answer: {result['answer']}")
        print(f"  (Generated {result['tokens_generated']} tokens)")


# ── Main ────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="FinQA model inference")
    parser.add_argument(
        "--model",
        default="./results/finqa-mistral-qlora/final_model",
        help="Path to fine-tuned adapter",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help="Base model name (reads from config if not set)",
    )
    parser.add_argument(
        "--mode",
        choices=["cli", "gradio", "single"],
        default="cli",
    )
    parser.add_argument("--context", type=str, help="Context for single mode")
    parser.add_argument("--question", type=str, help="Question for single mode")
    parser.add_argument("--port", type=int, default=7860, help="Gradio port")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    base_model = args.base_model or config["model"]["name"]

    model = FinQAModel(adapter_path=args.model, base_model=base_model)

    if args.mode == "single" and args.context and args.question:
        result = model.predict(context=args.context, question=args.question)
        print(f"Answer: {result['answer']}")

    elif args.mode == "gradio":
        launch_gradio(model, port=args.port)

    else:
        interactive_cli(model)


if __name__ == "__main__":
    main()
