"""沿用 Re2LLM 的 PPO 损失，训练 Actor、Critic 和共享的会话编码器。"""

import torch
from torch.distributions import Categorical
from torch.nn.functional import mse_loss
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler

from ppo_discrete import DEVICE, PPO_discrete
from sa_session_encoder import SessionEncoder


class SequentialPPO(PPO_discrete):
    def __init__(self, args, histories, lengths):
        super().__init__(args)
        self.histories = histories.to(DEVICE)
        self.lengths = lengths.to(DEVICE)
        self.encoder = SessionEncoder(args.state_dim, args.sequence_hidden_size).to(DEVICE)
        self.optimizer_encoder = torch.optim.Adam(self.encoder.parameters(), lr=args.lr_a, eps=1e-5)

    def encode(self, session_indices):
        indices = torch.as_tensor(session_indices, dtype=torch.long, device=DEVICE).reshape(-1)
        return self.encoder(self.histories[indices], self.lengths[indices])

    def choose_action(self, session_index):
        with torch.no_grad():
            state, _ = self.encode(session_index)
            distribution = Categorical(probs=self.actor(state))
            action = distribution.sample()
            return action.item(), distribution.log_prob(action).item()

    def inspect_session(self, session_index):
        with torch.no_grad():
            state, weights = self.encode(session_index)
            probabilities = self.actor(state)[0]
            action = probabilities.argmax().item()
            length = self.lengths[int(session_index)].item()
            return action, probabilities.tolist(), weights[0, :length].tolist()

    def evaluate(self, session_index):
        action, _, _ = self.inspect_session(session_index)
        return action

    def update(self, replay_buffer, total_steps):
        sessions, actions, old_log_probs, rewards, next_sessions, terminal, done = (
            replay_buffer.numpy_to_tensor()
        )

        # 和均值版一样，先用旧价值估计计算固定的 GAE 和 Critic 目标。
        with torch.no_grad():
            states, _ = self.encode(sessions)
            next_states, _ = self.encode(next_sessions)
            values = self.critic(states).cpu()
            next_values = self.critic(next_states).cpu()
            deltas = rewards + self.gamma * (1.0 - terminal) * next_values - values
            advantages = torch.zeros_like(deltas)
            advantage = 0.0
            for index in reversed(range(len(deltas))):
                advantage = deltas[index] + self.gamma * self.lamda * advantage * (1.0 - done[index])
                advantages[index] = advantage
            value_targets = advantages + values

        for epoch in range(self.K_epochs):
            batches = BatchSampler(
                SubsetRandomSampler(range(len(sessions))), self.mini_batch_size, False
            )
            for indices in batches:
                # 缓冲区存的是会话索引。每次更新重新编码，梯度才能回到 GRU。
                states, _ = self.encode(sessions[indices])
                distribution = Categorical(probs=self.actor(states))
                log_probs = distribution.log_prob(actions[indices, 0].to(DEVICE)).unsqueeze(1)
                ratios = torch.exp(log_probs - old_log_probs[indices].to(DEVICE))
                batch_advantages = advantages[indices].to(DEVICE)
                clipped_ratios = torch.clamp(ratios, 1 - self.epsilon, 1 + self.epsilon)
                entropy = distribution.entropy().mean()
                actor_loss = -torch.min(ratios * batch_advantages, clipped_ratios * batch_advantages)
                actor_loss = actor_loss.mean() - self.entropy_coef * entropy
                critic_loss = mse_loss(self.critic(states), value_targets[indices].to(DEVICE))
                self.step_optimizers(actor_loss, critic_loss)

        self.last_update = {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": entropy.item(),
        }
        if self.use_lr_decay:
            self.lr_decay(total_steps)
            for group in self.optimizer_encoder.param_groups:
                group["lr"] = self.optimizer_actor.param_groups[0]["lr"]

    def step_optimizers(self, actor_loss, critic_loss):
        self.optimizer_actor.zero_grad()
        self.optimizer_critic.zero_grad()
        self.optimizer_encoder.zero_grad()
        # 两个损失都给共享编码器提供梯度，编码器只由一个优化器更新一次。
        (actor_loss + critic_loss).backward()
        if self.use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.encoder.parameters(), 0.5)
        self.optimizer_actor.step()
        self.optimizer_critic.step()
        self.optimizer_encoder.step()
