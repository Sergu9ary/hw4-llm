import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_ID, apply_prompt, make_answer_row, read_jsonl, write_jsonl
from score import extract_answer


def load_model(adapter):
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
    if adapter and adapter != "none":
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    return tokenizer, model


def generate_batch(tokenizer, model, prompts, max_new_tokens):
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    texts = []
    prompt_len = inputs["input_ids"].shape[1]
    for seq in out:
        gen = seq[prompt_len:]
        texts.append(tokenizer.decode(gen, skip_special_tokens=True))
    return texts


def complete(tokenizer, model, batch, texts):
    pending = [i for i, t in enumerate(texts) if extract_answer(t) is None]
    if pending:
        prefix = [texts[i].rstrip() + '\nFinal answer:\n#### ' for i in pending]
        prompts = [apply_prompt(tokenizer, batch[i]["question"]) + p for i, p in zip(pending, prefix)]
        answers = generate_batch(tokenizer, model, prompts, 12)
        for i, p, a in zip(pending, prefix, answers):
            texts[i] = p + a
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    if args.batch_size is None:
        args.batch_size = 48 if args.adapter == "none" else 80
    rows = read_jsonl(args.input)
    tokenizer, model = load_model(args.adapter)
    answers = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        prompts = [apply_prompt(tokenizer, row["question"]) for row in batch]
        texts = generate_batch(tokenizer, model, prompts, args.max_new_tokens)
        texts = complete(tokenizer, model, batch, texts)
        for row, text in zip(batch, texts):
            answers.append(make_answer_row(row["id"], text))
        print(f"{min(start + args.batch_size, len(rows))}/{len(rows)}", flush=True)

    write_jsonl(args.output, answers)
    n_ans = sum(1 for row in answers if extract_answer(row["text"]) is not None)
    print(f"answers_with_number {n_ans}/{len(answers)}", flush=True)


if __name__ == "__main__":
    main()

