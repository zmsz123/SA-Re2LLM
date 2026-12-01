import argparse
import re
import numpy as np


def parse_ranked_items(output_text):
    """Extract ranked recommendation items from LLM numbered list output."""
    numbered_pattern = re.compile(r"^\s*(?:\*{1,2})?\d+[\.\)\:]\s*(?:\*{1,2})?(.*)$")
    numbered_items = []
    fallback_items = []

    for line in output_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        m = numbered_pattern.match(line)
        if m:
            cleaned = m.group(1).strip().strip("*").strip('"').strip("'")
            if cleaned:
                numbered_items.append(cleaned)
        else:
            cleaned = re.sub(r"^\s*[-*•]\s*", "", line).strip().strip("*").strip('"').strip("'")
            if cleaned:
                fallback_items.append(cleaned)

    return numbered_items if numbered_items else fallback_items


def find_rank(label, pred_list):
    """Return 1-based rank of label in pred_list, or None if not found."""
    target = label.strip().lower()
    for idx, item in enumerate(pred_list, start=1):
        cand = item.strip().lower()
        if cand == target or target in cand:
            return idx
    return None


def evaluate_output_file(filepath, ks=(1, 5, 10)):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        print(f"File {filepath} is empty.")
        return {}

    blocks = [b.strip() for b in content.split("\n\n\n\n") if b.strip()]
    hits = {k: [] for k in ks}
    ndcgs = {k: [] for k in ks}

    for block in blocks:
        if "\nOutput:" not in block:
            continue
        label_part, output_part = block.split("\nOutput:", 1)
        label = label_part.replace("Label:", "", 1).strip()
        preds = parse_ranked_items(output_part)
        rank = find_rank(label, preds)

        for k in ks:
            if rank is not None and rank <= k:
                hits[k].append(1.0)
                ndcgs[k].append(1.0 / np.log2(rank + 1))
            else:
                hits[k].append(0.0)
                ndcgs[k].append(0.0)

    total = len(hits[ks[0]])
    metrics = {"num_samples": total}
    print(f"\n=== Evaluation Results ({filepath}, N={total}) ===")
    for k in ks:
        hr = float(np.mean(hits[k])) if total > 0 else 0.0
        ndcg = float(np.mean(ndcgs[k])) if total > 0 else 0.0
        metrics[f"HR@{k}"] = hr
        metrics[f"NDCG@{k}"] = ndcg
        print(f"HR@{k}: {hr:.4f} | NDCG@{k}: {ndcg:.4f}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Evaluate Re2LLM output file")
    parser.add_argument("--input", type=str, required=True, help="Path to output .txt file")
    args = parser.parse_args()
    evaluate_output_file(args.input)
