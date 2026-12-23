import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_history(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "log_history" in data:
        return data["log_history"]
    return data


def pick_reward(row):
    for key in ("reward", "rewards/mean", "train/reward", "reward_mean"):
        if key in row and row[key] is not None:
            return float(row[key])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/grpo_history.json")
    ap.add_argument("--output", default="reward_curve.png")
    args = ap.parse_args()

    history = load_history(args.log)
    xs = []
    ys = []
    for row in history:
        if "step" not in row:
            continue
        val = pick_reward(row)
        if val is None:
            continue
        xs.append(row["step"])
        ys.append(val)
    if not xs:
        raise SystemExit("no reward values in log")
    plt.figure(figsize=(8, 4.5))
    plt.plot(xs, ys, linewidth=1.5)
    plt.xlabel("step")
    plt.ylabel("reward")
    plt.title("GRPO reward")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    folder = os.path.dirname(args.output)
    if folder:
        os.makedirs(folder, exist_ok=True)
    plt.savefig(args.output, dpi=140)
    print(args.output, len(xs), flush=True)


if __name__ == "__main__":
    main()

