"""Evaluate Random and All Hint on a fixed Movie split."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import random
from statistics import mean

from fresh_recommendations import Recommendations
from re2llm_data import MODEL, ROOT, load_assets


def write_json(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("random", "all", "both"), default="both")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--api-limit", type=int, default=0)
    parser.add_argument("--check", action="store_true", help="Show request plan without API calls")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    folder = ROOT / "artifacts" / "original_re2llm"
    split = json.loads((folder / "split.json").read_text(encoding="utf-8"))
    training_basic = json.loads((folder / "basic_train_final.json").read_text(encoding="utf-8"))
    if training_basic["split_asset_digest"] != split["asset_digest"]:
        raise ValueError("Dataset split and recommendation protocol differ")

    _, hints, data, _ = load_assets()
    ids = split[args.split]
    if not ids or len(set(ids)) != len(ids) or set(ids).intersection(split["train"]):
        raise ValueError("Evaluation IDs must be unique and disjoint from training")
    lookup = {sample.id: sample for sample in data["test" if args.split == "test" else "train"]}
    samples = [lookup[ident] for ident in ids]
    input_digest = hashlib.sha256(json.dumps(
        [(s.id, s.history, s.candidates, s.prompt, s.label) for s in samples],
        ensure_ascii=False,
    ).encode()).hexdigest()
    methods = ("random", "all") if args.method == "both" else (args.method,)
    rounds = []
    for seed in range(args.seed, args.seed + args.repeats):
        rng = random.Random(seed)
        actions = {"random": [rng.randrange(1, len(hints)) for _ in samples],
                   "all": [-1] * len(samples)}
        rounds.append({"seed": seed, "actions": {method: actions[method] for method in methods}})
    first_calls = len(samples) * len(methods) * args.repeats
    print(f"{args.split}: {len(samples)} sessions; methods: {', '.join(methods)}; "
          f"repeats: {args.repeats}; "
          f"first-pass requests: {first_calls}", flush=True)
    print(f"Input SHA-256: {input_digest}", flush=True)
    for plan in rounds:
        for method, actions in plan["actions"].items():
            print(f"seed {plan['seed']} {method} actions: {dict(sorted(Counter(actions).items()))}", flush=True)
    if args.check:
        return
    if args.api_limit < first_calls:
        parser.error(f"--api-limit must allow at least {first_calls} first-pass requests")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = folder / f"{args.split}_hint_baselines" / f"{args.method}_seed{args.seed}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {
        "split": args.split, "split_asset_digest": split["asset_digest"],
        "input_sha256": input_digest,
        "sample_ids": ids, "model": MODEL, "hints": hints, "seed": args.seed,
        "recommendation_protocol": training_basic["retry"],
        "rounds": rounds,
        "random_rule": "Uniformly draw one of the 20 non-empty hints per session",
        "all_rule": "Concatenate all 20 non-empty hints in bank order",
        "response_mode": "Fresh API requests; no cached responses",
    })
    print(f"Output: {output}", flush=True)
    metrics = ("HR@5", "HR@10", "NDCG@5", "NDCG@10")
    calls = 0
    summaries = {method: [] for method in methods}
    for number, plan in enumerate(rounds, start=1):
        round_dir = output / f"round_{number:02}" if args.repeats > 1 else output
        for method, actions in plan["actions"].items():
            method_dir = round_dir / method
            print(f"Requesting recommendations: round {number}/{args.repeats}, {method}", flush=True)
            api = Recommendations(hints, training_basic, args.api_limit - calls, method_dir)
            responses = api.get(list(zip(samples, actions)), {})
            calls += api.calls
            records = [dict(response, id=sample.id, target=sample.label, action=action)
                       for sample, action, response in zip(samples, actions, responses, strict=True)]
            summary = {metric: mean(record[metric] for record in records) for metric in metrics}
            result = {"summary": summary, "records": records, "new_calls": api.calls,
                      "action_counts": dict(sorted(Counter(actions).items()))}
            write_json(method_dir / "results.json", result)
            summaries[method].append(summary)
            print(f"{method}: {summary}; requests: {api.calls}", flush=True)

    averages = {method: {metric: mean(row[metric] for row in summaries[method])
                         for metric in metrics} for method in methods}
    write_json(output / "summary.json", {"averages": averages, "rounds": summaries, "new_calls": calls})
    lines = [f"# {args.split.title()} Hint baselines", "",
             f"Sessions per method and round: {len(samples)}. Rounds: {args.repeats}. API requests: {calls}.", "",
             "| Method | HR@5 | HR@10 | NDCG@5 | NDCG@10 |", "|---|---:|---:|---:|---:|"]
    for method, result in averages.items():
        values = " | ".join(f"{result[metric]:.4f}" for metric in metrics)
        lines.append(f"| {method} | {values} |")
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Results: {output / 'results.md'}", flush=True)


if __name__ == "__main__":
    main()
