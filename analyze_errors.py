import argparse
import re

from common import looks_like_hack, read_jsonl, write_json, write_jsonl
from score import extract_answer, is_correct


NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def classify(question, text, gold, solution):
    got = extract_answer(text)
    if got is None:
        return "no_answer"
    if is_correct(text, gold):
        return "ok"
    body = text.split("####")[0]
    gold_nums = set(NUM_RE.findall(solution or ""))
    body_nums = set(NUM_RE.findall(body))
    q_nums = set(NUM_RE.findall(question or ""))
    if looks_like_hack(text):
        return "hack"
    if q_nums and not (q_nums & body_nums) and len(body) < 40:
        return "misread"
    if gold_nums and (gold_nums & body_nums) and got != gold:
        return "arith"
    if got != gold:
        return "wrong"
    return "wrong"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", default="data/dev.jsonl")
    ap.add_argument("--output", default="errors.jsonl")
    ap.add_argument("--summary", default="errors_summary.json")
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()

    preds = {r["id"]: r for r in read_jsonl(args.pred)}
    refs = read_jsonl(args.ref)
    errors = []
    counts = {}
    n_hack = 0
    n_with = 0
    for ref in refs:
        pred = preds.get(ref["id"], {"text": "", "answer": None})
        text = pred.get("text") or ""
        if extract_answer(text) is not None:
            n_with += 1
        if looks_like_hack(text):
            n_hack += 1
        kind = classify(ref["question"], text, ref["answer"], ref.get("solution", ""))
        counts[kind] = counts.get(kind, 0) + 1
        if kind != "ok":
            errors.append({
                "id": ref["id"],
                "kind": kind,
                "question": ref["question"],
                "gold": ref["answer"],
                "pred": extract_answer(text),
                "text": text,
                "solution": ref.get("solution", ""),
            })
    write_jsonl(args.output, errors)
    picked = []
    for kind in ("arith", "misread", "wrong", "no_answer", "hack"):
        for row in errors:
            if row["kind"] == kind and row not in picked:
                picked.append(row)
            if len(picked) >= args.limit:
                break
        if len(picked) >= args.limit:
            break
    if len(picked) < args.limit:
        for row in errors:
            if row not in picked:
                picked.append(row)
            if len(picked) >= args.limit:
                break
    summary = {
        "n": len(refs),
        "n_errors": len(errors),
        "counts": counts,
        "answer_share": n_with / len(refs) if refs else 0.0,
        "n_hack": n_hack,
        "examples": picked[:args.limit],
    }
    write_json(args.summary, summary)
    print(summary["counts"], "hack", n_hack, flush=True)


if __name__ == "__main__":
    main()

