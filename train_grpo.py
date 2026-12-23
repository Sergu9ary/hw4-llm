import argparse
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from common import (
    ALL_MODULES,
    MODEL_ID,
    apply_prompt,
    format_reward,
    math_reward,
    pick_train_subset,
    read_json,
    read_jsonl,
    write_json,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--output", default="adapters/grpo")
    ap.add_argument("--n-tasks", type=int, default=500)
    ap.add_argument("--generations", type=int, default=0)
    ap.add_argument("--meta", default="pairs/meta.json")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-completion-length", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--format-reward", action="store_true")
    ap.add_argument("--metrics", default="")
    ap.add_argument("--log-out", default="")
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
    tokenizer = load_tokenizer()
    rows = pick_train_subset(read_jsonl(args.train), args.n_tasks, args.seed)
    generations = args.generations
    if generations <= 0:
        try:
            generations = int(read_json(args.meta)["generations"])
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            generations = len(rows) * args.num_generations
    gens_per_step = args.batch_size * args.grad_accum
    if gens_per_step % args.num_generations != 0:
        raise SystemExit("batch size must be divisible by num_generations")
    max_steps = max(1, generations // gens_per_step)
    dataset = Dataset.from_list([
        {
            "prompt": apply_prompt(tokenizer, row["question"]),
            "answer": row["answer"],
            "question": row["question"],
        }
        for row in rows
    ])
    model = load_base_model()
    lora = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=ALL_MODULES,
    )
    reward_funcs = [math_reward]
    if args.format_reward:
        reward_funcs.append(format_reward)
    cfg = GRPOConfig(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=max_steps,
        learning_rate=args.lr,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        loss_type="grpo",
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        seed=args.seed,
        warmup_steps=0,
        log_completions=False,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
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
    history = trainer.state.log_history
    metrics = {
        "name": "grpo",
        "method": "grpo",
        "generations": generations,
        "num_generations": args.num_generations,
        "beta": args.beta,
        "max_steps": max_steps,
        "train_minutes": minutes,
        "peak_memory_gb": peak,
        "log_history": history,
    }
    if args.metrics:
        write_json(args.metrics, metrics)
    if args.log_out:
        write_json(args.log_out, history)
    print(metrics["train_minutes"], metrics["peak_memory_gb"], flush=True)


if __name__ == "__main__":
    main()

