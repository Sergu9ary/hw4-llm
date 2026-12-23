import argparse
import json
import subprocess
import sys

from transformers import AutoTokenizer

from common import MODEL_ID, looks_like_hack, mean_answer_tokens, read_jsonl, write_json
from score import extract_answer, read_jsonl as score_read, score


def parse_score_output(text):
    acc = None
    share = None
    for line in text.splitlines():
        if line.strip().startswith("Точность:"):
            acc = float(line.split(":")[1].strip())
        if "Доля ответов" in line:
            share = float(line.split(":")[1].strip())
    return acc, share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", default="data/dev.jsonl")
    ap.add_argument("--base", default="")
    ap.add_argument("--metrics", default="")
    args = ap.parse_args()

    cmd = [sys.executable, "score.py", "--pred", args.pred, "--ref", args.ref]
    if args.base:
        cmd += ["--base", args.base]
    out = subprocess.check_output(cmd, text=True)
    print(out, flush=True)

    pred_rows = read_jsonl(args.pred)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    mean_tok = mean_answer_tokens(tokenizer, pred_rows)
    ref_rows, _ = score_read(args.ref)
    pred_parsed, _ = score_read(args.pred)
    res = score(pred_parsed, ref_rows)
    n_hack = 0
    for row in pred_rows:
        if looks_like_hack(row.get("text") or ""):
            n_hack += 1
    metrics = {
        "pred": args.pred,
        "accuracy": res["accuracy"],
        "answer_share": res["answer_share"],
        "mean_answer_tokens": mean_tok,
        "n_hack": n_hack,
        "n": res["n"],
    }
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    if args.metrics:
        write_json(args.metrics, metrics)


if __name__ == "__main__":
    main()

