"""SA-Re2LLM：给原有均值状态加入观看顺序。"""

import torch
from torch import nn


class SessionEncoder(nn.Module):
    def __init__(self, embedding_size=768, hidden_size=64):
        super().__init__()
        self.gru = nn.GRU(embedding_size, hidden_size, batch_first=True)
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.projection = nn.Linear(hidden_size, embedding_size)

    def forward(self, movie_vectors, lengths):
        # movie_vectors：[会话数，补齐后的历史长度，768]。
        # GRU 从左到右读取历史。尾部补零不会影响前面的有效位置。
        hidden_states, _ = self.gru(movie_vectors)
        batch_rows = torch.arange(len(lengths), device=movie_vectors.device)
        last_hidden = hidden_states[batch_rows, lengths - 1]

        # 用最后一次观看的状态作为参考，为每个历史位置打分。
        repeated_last = last_hidden.unsqueeze(1).expand_as(hidden_states)
        attention_input = torch.cat((hidden_states, repeated_last), dim=-1)
        scores = self.attention(attention_input).squeeze(-1)
        positions = torch.arange(movie_vectors.shape[1], device=movie_vectors.device)
        valid_positions = positions.unsqueeze(0) < lengths.unsqueeze(1)
        scores = scores.masked_fill(~valid_positions, float("-inf"))
        weights = torch.softmax(scores, dim=1)

        ordered_state = (hidden_states * weights.unsqueeze(-1)).sum(dim=1)
        masked_vectors = movie_vectors * valid_positions.unsqueeze(-1)
        mean_state = masked_vectors.sum(dim=1) / lengths.unsqueeze(-1)
        return mean_state + self.projection(ordered_state), weights
