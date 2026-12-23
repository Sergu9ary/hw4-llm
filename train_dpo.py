import argparse
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from common import ALL_MODULES, MODEL_ID, read_jsonl, write_json


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs/dpo_pairs.jsonl")
    ap.add_argument("--output", default="adapters/dpo")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-length", type=int, default=768)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--metrics", default="")
    return ap.parse_args()


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_base_model():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    return model


def main():
    args = parse_args()
    rows = read_jsonl(args.pairs)
    if not rows:
        raise SystemExit("no DPO pairs")
    dataset = Dataset.from_list([
        {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
        for r in rows
    ])
    tokenizer = load_tokenizer()
    model = load_base_model()
    lora = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=ALL_MODULES,
    )
    cfg = DPOConfig(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        beta=args.beta,
        max_length=args.max_length,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        seed=args.seed,
        warmup_steps=0,
    )
    trainer = DPOTrainer(
        model=model,
        args=cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora,
    )
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    scaler = trainer.accelerator.scaler
    if scaler is not None:
        state = scaler.state_dict()
        state["scale"] = 1.0
        scaler.load_state_dict(state)
    trainer.train()
    print("LoRA B", sum(p.detach().float().abs().sum().item() for n,p in trainer.model.named_parameters() if "lora_B" in n), flush=True)
    minutes = (time.time() - t0) / 60.0
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    peak = 0.0
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    metrics = {
        "name": "dpo",
        "method": "dpo",
        "n_pairs": len(rows),
        "beta": args.beta,
        "train_minutes": minutes,
        "peak_memory_gb": peak,
        "log_history": trainer.state.log_history,
    }
    if args.metrics:
        write_json(args.metrics, metrics)
    print(metrics["train_minutes"], metrics["peak_memory_gb"], flush=True)


if __name__ == "__main__":
    main()

