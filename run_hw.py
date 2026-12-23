import argparse
import csv
import json
import os
import subprocess
import sys

from common import read_json, write_json


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def load_metrics(path):
    if os.path.exists(path):
        return read_json(path)
    return {}


def write_experiments(rows, path):
    fields = [
        "name",
        "method",
        "generations",
        "train_minutes",
        "dev_accuracy",
        "mean_answer_tokens",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def eval_one(pred, metrics_path, base=""):
    cmd = [sys.executable, "eval_dev.py", "--pred", pred, "--metrics", metrics_path]
    if base:
        cmd += ["--base", base]
    run(cmd)
    return load_metrics(metrics_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=24)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--skip-pairs", action="store_true")
    ap.add_argument("--skip-dpo", action="store_true")
    ap.add_argument("--skip-grpo", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()

    os.makedirs("logs", exist_ok=True)
    os.makedirs("adapters", exist_ok=True)
    os.makedirs("pairs", exist_ok=True)

    if not args.skip_base:
        run([
            sys.executable, "predict.py",
            "--adapter", "none",
            "--input", "data/dev.jsonl",
            "--output", "dev_answers_base.jsonl",
        ])
        eval_one("dev_answers_base.jsonl", "logs/dev_base.json")

    if not args.skip_pairs:
        run([
            sys.executable, "collect_pairs.py",
            "--n-tasks", str(args.n_tasks),
            "--k", str(args.k),
        ])

    meta = load_metrics("pairs/meta.json")
    generations = int(meta.get("generations") or (args.n_tasks * args.k))

    if not args.skip_dpo:
        run([
            sys.executable, "train_dpo.py",
            "--output", "adapters/dpo",
            "--metrics", "logs/train_dpo.json",
        ])
        run([
            sys.executable, "predict.py",
            "--adapter", "adapters/dpo",
            "--input", "data/dev.jsonl",
            "--output", "dev_answers_dpo.jsonl",
        ])
        eval_one("dev_answers_dpo.jsonl", "logs/dev_dpo.json", base="dev_answers_base.jsonl")

    if not args.skip_grpo:
        run([
            sys.executable, "train_grpo.py",
            "--output", "adapters/grpo",
            "--n-tasks", str(args.n_tasks),
            "--generations", str(generations),
            "--num-generations", "4",
            "--metrics", "logs/train_grpo.json",
            "--log-out", "logs/grpo_history.json",
        ])
        run([
            sys.executable, "predict.py",
            "--adapter", "adapters/grpo",
            "--input", "data/dev.jsonl",
            "--output", "dev_answers_grpo.jsonl",
        ])
        eval_one("dev_answers_grpo.jsonl", "logs/dev_grpo.json", base="dev_answers_base.jsonl")
        if os.path.exists("logs/grpo_history.json"):
            run([sys.executable, "plot_reward.py", "--log", "logs/grpo_history.json"])
        run([
            sys.executable, "analyze_errors.py",
            "--pred", "dev_answers_grpo.jsonl",
            "--output", "errors_grpo.jsonl",
            "--summary", "logs/errors_grpo.json",
        ])

    if not args.skip_ablation:
        run([sys.executable, "train_dpo.py", "--beta", "0.3", "--output", "adapters/dpo_b3", "--metrics", "logs/train_dpo_b3.json"])
        run([
            sys.executable, "predict.py",
            "--adapter", "adapters/dpo_b3",
            "--input", "data/dev.jsonl",
            "--output", "dev_answers_dpo_b3.jsonl",
        ])
        eval_one("dev_answers_dpo_b3.jsonl", "logs/dev_dpo_b3.json", base="dev_answers_base.jsonl")

    if os.path.exists("dev_answers_dpo.jsonl"):
        run([
            sys.executable, "analyze_errors.py",
            "--pred", "dev_answers_dpo.jsonl",
            "--output", "errors_dpo.jsonl",
            "--summary", "logs/errors_dpo.json",
        ])
    if os.path.exists("dev_answers_base.jsonl"):
        run([
            sys.executable, "analyze_errors.py",
            "--pred", "dev_answers_base.jsonl",
            "--output", "errors_base.jsonl",
            "--summary", "logs/errors_base.json",
        ])

    if not args.skip_test:
        run([
            sys.executable, "predict.py",
            "--adapter", "none",
            "--input", "data/test_inputs.jsonl",
            "--output", "test_answers_base.jsonl",
        ])
        if os.path.isdir("adapters/dpo"):
            run([
                sys.executable, "predict.py",
                "--adapter", "adapters/dpo",
                "--input", "data/test_inputs.jsonl",
                "--output", "test_answers_dpo.jsonl",
            ])
        if os.path.isdir("adapters/grpo"):
            run([
                sys.executable, "predict.py",
                "--adapter", "adapters/grpo",
                "--input", "data/test_inputs.jsonl",
                "--output", "test_answers_grpo.jsonl",
            ])

    base_dev = load_metrics("logs/dev_base.json")
    dpo_dev = load_metrics("logs/dev_dpo.json")
    grpo_dev = load_metrics("logs/dev_grpo.json")
    g2_dev = load_metrics("logs/dev_dpo_b3.json")
    dpo_train = load_metrics("logs/train_dpo.json")
    grpo_train = load_metrics("logs/train_grpo.json")
    g2_train = load_metrics("logs/train_dpo_b3.json")

    rows = [
        {
            "name": "base",
            "method": "base",
            "generations": 0,
            "train_minutes": 0,
            "dev_accuracy": base_dev.get("accuracy", ""),
            "mean_answer_tokens": base_dev.get("mean_answer_tokens", ""),
        },
        {
            "name": "dpo",
            "method": "dpo",
            "generations": generations,
            "train_minutes": dpo_train.get("train_minutes", ""),
            "dev_accuracy": dpo_dev.get("accuracy", ""),
            "mean_answer_tokens": dpo_dev.get("mean_answer_tokens", ""),
        },
        {
            "name": "grpo_g4",
            "method": "grpo",
            "generations": generations,
            "train_minutes": grpo_train.get("train_minutes", ""),
            "dev_accuracy": grpo_dev.get("accuracy", ""),
            "mean_answer_tokens": grpo_dev.get("mean_answer_tokens", ""),
        },
        {
            "name": "dpo_b3",
            "method": "dpo",
            "generations": generations,
            "train_minutes": g2_train.get("train_minutes", ""),
            "dev_accuracy": g2_dev.get("accuracy", ""),
            "mean_answer_tokens": g2_dev.get("mean_answer_tokens", ""),
        },
    ]
    write_experiments(rows, "experiments.csv")
    write_json("logs/summary.json", {
        "generations": generations,
        "pairs": meta,
        "rows": rows,
    })
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

