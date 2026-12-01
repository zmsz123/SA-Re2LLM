"""训练 SA-Re2LLM。均值版仍使用 PPO_discrete_main.py。"""

import argparse
from collections import Counter
import random
from types import SimpleNamespace

import torch

from sa_movie_data import DATA_DIR, METRICS, build_histories, file_hash, load_movie_samples, read_json, save_json
from fresh_recommendations import Recommendations
from re2llm_data import MODEL
from ppo_discrete import DEVICE
from replaybuffer import ReplayBuffer
from sa_ppo import SequentialPPO


def model_config(max_train_steps, sequence_hidden_size):
    # 普通 PPO 超参数与已完成的均值版 20,000 步实验一致。
    return {
        "state_dim": 768, "action_dim": 21, "hidden_width": 64,
        "sequence_hidden_size": sequence_hidden_size, "max_train_steps": max_train_steps,
        "batch_size": 32, "mini_batch_size": 32, "lr_a": 0.0003, "lr_c": 0.0003,
        "gamma": 0.999, "lamda": 0.95, "epsilon": 0.05, "K_epochs": 10,
        "entropy_coef": 0.01, "use_lr_decay": True, "use_grad_clip": True,
        "use_orthogonal_init": True, "set_adam_eps": True, "use_tanh": True,
        "savedir": "sa_re2llm",
    }


class MovieEnvironment:
    def __init__(self, samples, start_index, basic_records, api):
        self.samples = samples
        self.start_index = start_index
        self.basic = {record["id"]: record for record in basic_records}
        self.api = api
        self.order = list(range(len(samples)))
        self.position = len(samples)

    def reset(self):
        random.shuffle(self.order)
        self.position = 0

    def session_index(self):
        position = min(self.position, len(self.samples) - 1)
        return self.start_index + self.order[position]

    def step(self, action):
        sample = self.samples[self.order[self.position]]
        prediction = self.api.get([(sample, action)], self.basic)[0]
        reward = prediction["NDCG@10"] - self.basic[sample.id]["NDCG@10"]
        record = {"id": sample.id, "action": action, "reward": reward}
        record["metrics"] = {metric: prediction[metric] for metric in METRICS}
        self.position += 1
        done = self.position == len(self.samples)
        return self.session_index(), reward, done, record


def evaluate_policy(environment, agent):
    records = []
    episode_rewards = []
    for repeat in range(3):
        environment.reset()
        done = False
        episode_reward = 0.0
        while not done:
            index = environment.session_index()
            action, probabilities, attention = agent.inspect_session(index)
            _, reward, done, record = environment.step(action)
            record["probabilities"] = probabilities
            record["attention"] = attention
            records.append(record)
            episode_reward += reward
        episode_rewards.append(episode_reward)
    metrics = {}
    for metric in METRICS:
        metrics[metric] = sum(record["metrics"][metric] for record in records) / len(records)
    return metrics, records, sum(episode_rewards) / len(episode_rewards)


class TrainingRun:
    def __init__(self, directory, agent, environment, replay_buffer, protocol):
        self.directory = directory
        self.agent = agent
        self.environment = environment
        self.buffer = replay_buffer
        self.protocol = protocol
        self.steps = 0
        self.last_validation = 0
        self.best_score = -1.0
        self.logs = []
        self.pending = []

    def model_state(self):
        return {
            "steps": self.steps, "protocol": self.protocol,
            "actor": self.agent.actor.state_dict(), "critic": self.agent.critic.state_dict(),
            "encoder": self.agent.encoder.state_dict(),
        }

    def save_milestone(self):
        path = self.directory / f"checkpoint_{self.steps}.pt"
        if path.exists():
            return
        temporary = path.with_suffix(".tmp")
        torch.save(self.model_state(), temporary)
        temporary.replace(path)
        print(f"已保存第 {self.steps} 步权重：{path.name}", flush=True)

    def save(self):
        checkpoint = self.model_state()
        checkpoint.update({
            "actor_optimizer": self.agent.optimizer_actor.state_dict(),
            "critic_optimizer": self.agent.optimizer_critic.state_dict(),
            "encoder_optimizer": self.agent.optimizer_encoder.state_dict(),
            "buffer": vars(self.buffer), "order": self.environment.order,
            "position": self.environment.position, "logs": self.logs, "pending": self.pending,
            "last_validation": self.last_validation, "best_score": self.best_score,
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        })
        temporary = self.directory / "latest.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(self.directory / "latest.pt")
        save_json(self.directory / "training_log.json", self.logs)

    def restore(self):
        path = self.directory / "latest.pt"
        if not path.exists():
            return
        # 此处只加载本实验目录中自己保存的 PyTorch 检查点。
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint["protocol"] != self.protocol:
            raise ValueError("训练配置或数据已变更，请使用新的实验目录。")
        self.agent.actor.load_state_dict(checkpoint["actor"])
        self.agent.critic.load_state_dict(checkpoint["critic"])
        self.agent.encoder.load_state_dict(checkpoint["encoder"])
        self.agent.optimizer_actor.load_state_dict(checkpoint["actor_optimizer"])
        self.agent.optimizer_critic.load_state_dict(checkpoint["critic_optimizer"])
        self.agent.optimizer_encoder.load_state_dict(checkpoint["encoder_optimizer"])
        self.buffer.__dict__.update(checkpoint["buffer"])
        self.environment.order = checkpoint["order"]
        self.environment.position = checkpoint["position"]
        self.steps = checkpoint["steps"]
        self.logs = checkpoint["logs"]
        self.pending = checkpoint["pending"]
        self.last_validation = checkpoint["last_validation"]
        self.best_score = checkpoint["best_score"]
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if DEVICE.type == "cuda" and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        print(f"从第 {self.steps} 步继续。", flush=True)

    def validate(self, environment):
        self.save()
        metrics, records, mean_reward = evaluate_policy(environment, self.agent)
        actions = Counter(record["action"] for record in records)
        report = {"steps": self.steps, "metrics": metrics, "records": records,
                  "mean_episode_reward": mean_reward, "action_counts": dict(actions)}
        save_json(self.directory / f"validation_{self.steps}.json", report)
        if metrics["NDCG@10"] > self.best_score:
            self.best_score = metrics["NDCG@10"]
            checkpoint = self.model_state()
            checkpoint["metrics"] = metrics
            temporary = self.directory / "best.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(self.directory / "best.pt")
        self.last_validation = self.steps
        self.save()
        print(f"验证 {self.steps} 步：{metrics}，Hint 分布 {dict(actions)}", flush=True)


def train(run, validation, end_step, evaluation_frequency):
    environment = run.environment
    if run.steps > 0 and run.steps % 1000 == 0:
        run.save_milestone()
    if run.steps and run.steps % evaluation_frequency == 0 and run.steps != run.last_validation:
        run.validate(validation)

    while run.steps < end_step:
        if environment.position == len(environment.samples):
            environment.reset()
        session = environment.session_index()
        action, old_log_probability = run.agent.choose_action(session)
        next_session, reward, done, record = environment.step(action)

        # 一轮结束来自会话池用完，沿用均值版的时间上限处理。
        run.buffer.store(session, action, old_log_probability, reward, next_session, False, done)
        run.pending.append(record)
        run.steps += 1
        if run.buffer.count == run.agent.batch_size:
            run.agent.update(run.buffer, run.steps)
            rewards = [item["reward"] for item in run.pending]
            run.logs.append({
                "steps": run.steps, "sample_ids": [item["id"] for item in run.pending],
                "actions": [item["action"] for item in run.pending], "rewards": rewards,
                "requests_this_invocation": environment.api.calls, **run.agent.last_update,
            })
            run.pending = []
            run.buffer.count = 0
            run.save()
            print(f"PPO 更新 {run.steps}，平均奖励 {sum(rewards) / len(rewards):.4f}，"
                  f"本次请求 {environment.api.calls}", flush=True)
        # 即使验证的 API 请求失败，也保留触发验证时的模型权重。
        if run.steps % 1000 == 0:
            run.save_milestone()
        if run.steps % evaluation_frequency == 0:
            run.validate(validation)
    run.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train-steps", type=int, default=20000)
    parser.add_argument("--evaluate-freq", type=int, default=1000)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--api-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--check", action="store_true", help="检查数据、编码器和动作，不调用 API")
    args = parser.parse_args()
    if args.max_train_steps < 32 or args.max_train_steps % 32 or args.evaluate_freq < 1:
        parser.error("总步数应为 32 的正整数倍，验证间隔应为正整数。")
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after 应为正整数。")
    if not args.check and args.api_limit < 1:
        parser.error("正式训练需指定 --api-limit。")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    titles, hints, samples, split = load_movie_samples(("train", "validation"))
    train_basic = read_json(DATA_DIR / "basic_train_final.json")
    validation_basic = read_json(DATA_DIR / "basic_validation_final.json")
    for name, basic in (("train", train_basic), ("validation", validation_basic)):
        if basic["split_asset_digest"] != split["asset_digest"]:
            raise ValueError(f"{name} 的 Basic 与当前数据划分不一致。")
        if {item["id"] for item in basic["records"]} != set(split[name]):
            raise ValueError(f"{name} 的 Basic 未覆盖当前会话。")
    histories, lengths = build_histories(titles, samples["train"] + samples["validation"])
    config = model_config(args.max_train_steps, sequence_hidden_size=64)
    agent = SequentialPPO(SimpleNamespace(**config), histories, lengths)

    if args.check:
        action, probabilities, attention = agent.inspect_session(0)
        print(f"训练 {len(samples['train'])} 条，验证 {len(samples['validation'])} 条。")
        print(f"历史张量 {tuple(histories.shape)}，示例动作 {action}，"
              f"{len(probabilities)} 个动作概率，{len(attention)} 个有效位置权重。")
        return

    protocol = {
        "model": MODEL, "config": config, "seed": args.seed, "evaluate_freq": args.evaluate_freq,
        "hints": hints, "split_asset_digest": split["asset_digest"], "train_ids": split["train"],
        "validation_ids": split["validation"], "retry": train_basic["retry"],
        "basic_train_sha256": file_hash(DATA_DIR / "basic_train_final.json"),
        "basic_validation_sha256": file_hash(DATA_DIR / "basic_validation_final.json"),
    }
    directory = DATA_DIR / "sa_re2llm" / f"seed{args.seed}_steps{args.max_train_steps}"
    directory.mkdir(parents=True, exist_ok=True)
    api = Recommendations(hints, train_basic, args.api_limit, directory)
    training = MovieEnvironment(samples["train"], 0, train_basic["records"], api)
    validation = MovieEnvironment(samples["validation"], len(samples["train"]),
                                  validation_basic["records"], api)
    # 缓冲区每个状态只保存一个会话索引，原来的 ReplayBuffer 实现可以直接复用。
    replay_buffer = ReplayBuffer(SimpleNamespace(batch_size=config["batch_size"], state_dim=1))
    run = TrainingRun(directory, agent, training, replay_buffer, protocol)
    run.restore()
    save_json(directory / "protocol.json", protocol)
    end_step = args.max_train_steps
    if args.stop_after is not None:
        end_step = min(end_step, run.steps + args.stop_after)
    print(f"SA-Re2LLM 训练目录：{directory}", flush=True)
    train(run, validation, end_step, args.evaluate_freq)


if __name__ == "__main__":
    main()
