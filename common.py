import json
import os
import random
import re

from score import extract_answer, is_correct

MODEL_ID = "Qwen/Qwen3.5-0.8B"

SYSTEM_PROMPT = "Solve with equations only, at most 25 tokens. End on a new line with #### <number>."

ALL_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

CALC_RE = re.compile(r"<<[^>]*>>")


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def clean_solution(text):
    text = CALC_RE.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text.strip()


def apply_prompt(tokenizer, question):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def completion_text(item):
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item:
        first = item[0]
        if isinstance(first, dict):
            return first.get("content", "")
        return str(first)
    if isinstance(item, dict):
        return item.get("content", "")
    return str(item)


def make_answer_row(example_id, text):
    return {
        "id": example_id,
        "text": text,
        "answer": extract_answer(text),
    }


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def mean_answer_tokens(tokenizer, rows):
    if not rows:
        return 0.0
    total = 0
    for row in rows:
        total += count_tokens(tokenizer, row.get("text") or "")
    return total / len(rows)


def pick_train_subset(rows, n, seed):
    rows = list(rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    if n and n < len(rows):
        rows = rows[:n]
    return rows


def build_pairs_from_samples(question, gold, samples, prompt):
    good = []
    bad = []
    for text in samples:
        if is_correct(text, gold):
            good.append(text)
        else:
            bad.append(text)
    pairs = []
    n = min(len(good), len(bad))
    for i in range(n):
        pairs.append({
            "prompt": prompt,
            "chosen": good[i],
            "rejected": bad[i],
            "question": question,
            "answer": gold,
        })
    return pairs, len(good), len(bad)


def math_reward(completions, answer, **kwargs):
    rewards = []
    for item, gold in zip(completions, answer):
        text = completion_text(item)
        rewards.append(1.0 if is_correct(text, gold) else 0.0)
    return rewards


def format_reward(completions, **kwargs):
    rewards = []
    for item in completions:
        text = completion_text(item)
        rewards.append(0.1 if extract_answer(text) is not None else 0.0)
    return rewards


def looks_like_hack(text):
    if extract_answer(text) is None:
        return False
    body = text.split("####")[0].strip()
    if len(body) < 8:
        return True
    if not re.search(r"\d", body):
        return True
    return False

