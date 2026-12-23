from common import read_jsonl
from score import extract_answer


def check(source, output):
    ids = {row["id"] for row in read_jsonl(source)}
    rows = read_jsonl(output)
    if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
        raise ValueError(f"{output}: неверный набор id")
    for row in rows:
        if not isinstance(row["text"], str) or row["answer"] != extract_answer(row["text"]):
            raise ValueError(f"{output}: {row['id']}")
    print(output, len(rows), sum(r["answer"] is not None for r in rows))


if __name__ == "__main__":
    for name in ["base", "dpo", "grpo"]:
        check("data/test_inputs.jsonl", f"test_answers_{name}.jsonl")
        check("data/dev.jsonl", f"dev_answers_{name}.jsonl")
    check("data/dev.jsonl", "dev_answers_dpo_b3.jsonl")

