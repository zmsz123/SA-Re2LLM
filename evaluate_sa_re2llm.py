"""在固定的 Movie 测试集上评估冻结的 SA-Re2LLM 检索器。"""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch

from sa_movie_data import DATA_DIR, METRICS, build_histories, load_movie_samples, read_json, save_json, summarize
from fresh_recommendations import Recommendations
from re2llm_data import MODEL
from sa_ppo import SequentialPPO


def freeze_predictions(agent, samples):
    plans = []
    for index, sample in enumerate(samples):
        action, probabilities, attention = agent.inspect_session(index)
        plans.append({
            "id": sample.id, "action": action, "probabilities": probabilities,
            "history_ids": list(sample.history), "attention": attention,
        })
    return plans


def evaluate_round(samples, plans, hints, protocol, limit, directory):
    api = Recommendations(hints, protocol, limit, directory)
    pairs = []
    for sample, plan in zip(samples, plans, strict=True):
        pairs.append((sample, plan["action"]))
    predictions = api.get(pairs, {})
    records = []
    for sample, plan, prediction in zip(samples, plans, predictions, strict=True):
        record = dict(prediction)
        record.update(plan)
        record["target"] = sample.label
        record["hint"] = hints[plan["action"]]
        records.append(record)
    report = {"summary": summarize(records), "records": records, "new_calls": api.calls}
    save_json(directory / "results.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_run = DATA_DIR / "sa_re2llm" / "seed2026_steps20000"
    parser.add_argument("--run-dir", type=Path, default=default_run)
    parser.add_argument("--checkpoint", default="best", metavar="best|latest|步数",
                        help="默认用验证集最优权重，也可填写 latest 或训练步数，例如 14000")
    parser.add_argument("--output-dir", type=Path, help="指定单独的测试结果目录")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--api-limit", type=int, default=0)
    parser.add_argument("--check", action="store_true", help="仅检查冻结模型和测试动作")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats 应为正整数。")

    torch.set_num_threads(4)
    name = args.checkpoint
    if name in ("best", "latest"):
        filename = f"{name}.pt"
    elif name.isascii() and name.isdecimal() and int(name) > 0:
        filename = f"checkpoint_{int(name)}.pt"
    else:
        parser.error("--checkpoint 应为 best、latest 或正整数步数。")
    checkpoint_path = args.run_dir.resolve() / filename
    if not checkpoint_path.is_file():
        parser.error(f"找不到检查点：{checkpoint_path}")
    checkpoint_bytes = checkpoint_path.read_bytes()
    # latest.pt 还包含本地训练恢复所需的优化器与缓冲区数据。
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu",
                            weights_only=(name != "latest"))
    protocol = checkpoint["protocol"]
    titles, hints, split_samples, split = load_movie_samples(("test",))
    if protocol["split_asset_digest"] != split["asset_digest"] or protocol["hints"] != hints:
        raise ValueError("测试数据或 Hint 库与训练记录不一致。")
    if protocol["model"] != MODEL:
        raise ValueError("测试所用推荐模型与训练记录不一致。")
    samples = split_samples["test"]
    histories, lengths = build_histories(titles, samples)
    agent = SequentialPPO(SimpleNamespace(**protocol["config"]), histories, lengths)
    agent.actor.load_state_dict(checkpoint["actor"])
    agent.encoder.load_state_dict(checkpoint["encoder"])
    agent.actor.eval()
    agent.encoder.eval()
    plans = freeze_predictions(agent, samples)
    action_counts = Counter(plan["action"] for plan in plans)
    print(f"{checkpoint_path.name}：{checkpoint['steps']} 步；测试 {len(samples)} 条，"
          f"Hint 分布 {dict(action_counts)}。", flush=True)
    leading_action, _ = action_counts.most_common(1)[0]
    probabilities = [plan["probabilities"][leading_action] for plan in plans]
    print(f"最常选动作 {leading_action} 的概率：均值 {mean(probabilities):.4%}，"
          f"范围 {min(probabilities):.4%}–{max(probabilities):.4%}。", flush=True)
    if args.check:
        return

    inputs = [(item.id, item.history, item.candidates, item.prompt, item.label) for item in samples]
    input_hash = hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).hexdigest()
    manifest = {
        "steps": checkpoint["steps"], "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "test_input_sha256": input_hash, "model": MODEL, "retry": protocol["retry"],
        "sample_ids": split["test"], "actions": [plan["action"] for plan in plans],
    }
    output = checkpoint_path.parent / "test_evaluation_fresh"
    if name == "latest":
        output = output.with_name(f"test_evaluation_latest_{checkpoint['steps']}")
    elif name != "best":
        output = output.with_name(f"test_evaluation_step_{checkpoint['steps']}")
    if args.output_dir is not None:
        output = args.output_dir.resolve()
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("这个测试目录已绑定其他模型或数据。")
    output.mkdir(parents=True, exist_ok=True)
    save_json(manifest_path, manifest)
    missing_rounds = 0
    for number in range(1, args.repeats + 1):
        if not (output / f"round_{number:02}" / "results.json").exists():
            missing_rounds += 1
    if args.api_limit < missing_rounds * len(samples):
        parser.error("API 额度不足以覆盖尚未完成轮次的首轮请求。")

    rounds = []
    calls = 0
    for number in range(1, args.repeats + 1):
        directory = output / f"round_{number:02}"
        path = directory / "results.json"
        if path.exists():
            result = read_json(path)
        else:
            print(f"重新请求第 {number}/{args.repeats} 轮推荐。", flush=True)
            result = evaluate_round(samples, plans, hints, protocol, args.api_limit - calls, directory)
            calls += result["new_calls"]
        rounds.append(result["summary"])
        print(f"第 {number} 轮：{result['summary']}", flush=True)

    averages = {metric: mean(row[metric] for row in rounds) for metric in METRICS}
    save_json(output / "summary.json", {
        "averages": averages, "rounds": rounds, "action_counts": dict(action_counts),
        "new_calls_this_invocation": calls,
    })
    values = " | ".join(f"{averages[metric]:.4f}" for metric in METRICS)
    lines = [
        "# SA-Re2LLM 测试结果", "",
        f"{len(samples)} 条会话，{len(rounds)} 轮平均，{checkpoint['steps']} 步检查点。", "",
        "| 方法 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |", "|---|---:|---:|---:|---:|",
        f"| SA-Re2LLM | {values} |", "", f"每轮 Hint 分布 {dict(action_counts)}。",
    ]
    (output / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"汇总：{output / 'results.md'}", flush=True)


if __name__ == "__main__":
    main()
