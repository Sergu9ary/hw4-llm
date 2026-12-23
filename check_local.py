import json
import os
import tempfile

from common import (
    SYSTEM_PROMPT,
    build_pairs_from_samples,
    clean_solution,
    completion_text,
    format_reward,
    looks_like_hack,
    make_answer_row,
    math_reward,
    pick_train_subset,
    read_jsonl,
)
from score import extract_answer, is_correct, mcnemar_p, same_number, score


def check(cond, msg):
    if not cond:
        raise SystemExit("FAIL: " + msg)
    print("ok", msg)


def main():
    check(extract_answer("foo\n#### 18") == "18", "extract 18")
    check(extract_answer("#### 18.0") == "18.0", "extract 18.0")
    check(extract_answer("#### $1,234") == "1234", "extract thousands")
    check(extract_answer("no mark") is None, "no mark")
    check(extract_answer("#### 7\n#### 9") == "7", "first mark")
    check(is_correct("#### 18", "18.0"), "18 == 18.0")
    check(not is_correct("#### 18", "19"), "18 != 19")
    check(same_number("18", "18.0"), "same_number")
    check(clean_solution("a <<48/2=24>>24\n#### 24") == "a 24\n#### 24", "clean solution")

    pairs, n_good, n_bad = build_pairs_from_samples(
        "q",
        "10",
        ["steps\n#### 10", "steps\n#### 3", "#### 10", "bad"],
        "prompt",
    )
    check(n_good == 2 and n_bad == 2, "pair counts")
    check(len(pairs) == 2, "two pairs")
    check(pairs[0]["chosen"].endswith("10"), "chosen correct")

    rewards = math_reward(["#### 5", "#### 6"], ["5", "5"])
    check(rewards == [1.0, 0.0], "math reward")
    check(format_reward(["#### 1", "no"]) == [0.1, 0.0], "format reward")
    check(completion_text([{"role": "assistant", "content": "#### 4"}]) == "#### 4", "completion dict")
    check(looks_like_hack("#### 12"), "hack empty body")
    check(not looks_like_hack("2 + 2 = 4\n#### 4"), "not hack")

    row = make_answer_row("t_0001", "1 + 1 = 2\n#### 2")
    check(row["answer"] == "2", "answer field")
    check(make_answer_row("t_0002", "nope")["answer"] is None, "null answer")

    train = read_jsonl("data/train.jsonl")
    dev = read_jsonl("data/dev.jsonl")
    test = read_jsonl("data/test_inputs.jsonl")
    check(len(train) == 7173, "train size")
    check(len(dev) == 300, "dev size")
    check(len(test) == 1319, "test size")
    check("answer" not in test[0], "test has no gold")
    subset = pick_train_subset(train, 500, 42)
    check(len(subset) == 500, "subset 500")
    check(len({r["id"] for r in subset}) == 500, "subset unique")
    train_q = {r["question"] for r in train}
    test_q = {r["question"] for r in test}
    check(len(train_q & test_q) == 0, "no train-test leak")
    check(SYSTEM_PROMPT.find("####") >= 0, "prompt asks hash")

    gold_rows = [{"id": "d1", "answer": "4"}, {"id": "d2", "answer": "5"}]
    pred_rows = [
        {"id": "d1", "text": "#### 4", "answer": "4"},
        {"id": "d2", "text": "#### 1", "answer": "1"},
    ]
    res = score(pred_rows, gold_rows)
    check(abs(res["accuracy"] - 0.5) < 1e-9, "score accuracy")
    check(mcnemar_p(0, 0) == 1.0, "mcnemar empty")

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "x.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        check(read_jsonl(path)[0]["id"] == "t_0001", "jsonl roundtrip")

    print("all local checks passed")


if __name__ == "__main__":
    main()

