import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (
    MODEL_ID,
    apply_prompt,
    build_pairs_from_samples,
    pick_train_subset,
    read_jsonl,
    write_json,
    write_jsonl,
)


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


def sample_batch(tokenizer, model, prompts, k, max_new_tokens, temperature, top_p):
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    )
    inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=k,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_len = inputs["input_ids"].shape[1]
    texts = []
    for seq in out:
        gen = seq[prompt_len:]
        texts.append(tokenizer.decode(gen, skip_special_tokens=True))
    grouped = []
    for i in range(len(prompts)):
        grouped.append(texts[i * k:(i + 1) * k])
    return grouped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--output", default="pairs/dpo_pairs.jsonl")
    ap.add_argument("--samples-out", default="pairs/samples.jsonl")
    ap.add_argument("--meta", default="pairs/meta.json")
    ap.add_argument("--n-tasks", type=int, default=500)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rows = pick_train_subset(read_jsonl(args.train), args.n_tasks, args.seed)
    tokenizer, model = load_model()

    pairs = []
    samples_rows = []
    n_all_good = 0
    n_all_bad = 0
    n_mixed = 0
    t0 = time.time()

    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        prompts = [apply_prompt(tokenizer, row["question"]) for row in batch]
        grouped = sample_batch(
            tokenizer,
            model,
            prompts,
            args.k,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
        )
        for row, prompt, samples in zip(batch, prompts, grouped):
            built, n_good, n_bad = build_pairs_from_samples(
                row["question"], row["answer"], samples, prompt
            )
            if n_good == args.k:
                n_all_good += 1
            elif n_bad == args.k:
                n_all_bad += 1
            else:
                n_mixed += 1
            pairs.extend(built)
            samples_rows.append({
                "id": row["id"],
                "question": row["question"],
                "answer": row["answer"],
                "samples": samples,
                "n_good": n_good,
                "n_bad": n_bad,
            })
        print(f"{min(start + args.batch_size, len(rows))}/{len(rows)} pairs={len(pairs)}", flush=True)

    generations = len(rows) * args.k
    meta = {
        "n_tasks": len(rows),
        "k": args.k,
        "generations": generations,
        "n_pairs": len(pairs),
        "n_mixed": n_mixed,
        "n_all_good": n_all_good,
        "n_all_bad": n_all_bad,
        "minutes": (time.time() - t0) / 60.0,
        "seed": args.seed,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
    }
    write_jsonl(args.output, pairs)
    write_jsonl(args.samples_out, samples_rows)
    write_json(args.meta, meta)
    print(meta, flush=True)


if __name__ == "__main__":
    main()

