"""PyTorch models for sparse ad ranking experiments."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def make_mlp(input_dim: int, hidden_dims: Sequence[int], dropout: float = 0.1) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = input_dim
    for hidden in hidden_dims:
        layers.append(nn.Linear(prev, hidden))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        prev = hidden
    return nn.Sequential(*layers)


class LinearMTL(nn.Module):
    """Logistic-regression style baseline over hashed categorical fields."""

    def __init__(self, num_fields: int, hash_bins: int, dense_dim: int, num_tasks: int = 2):
        super().__init__()
        self.field_weights = nn.ModuleList([nn.Embedding(hash_bins, num_tasks) for _ in range(num_fields)])
        self.dense = nn.Linear(dense_dim, num_tasks)
        self.bias = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, cat: torch.Tensor, dense: torch.Tensor, history=None) -> torch.Tensor:
        logits = self.dense(dense) + self.bias
        for idx, emb in enumerate(self.field_weights):
            logits = logits + emb(cat[:, idx])
        return logits


class EmbeddingMLP(nn.Module):
    def __init__(
        self,
        num_fields: int,
        hash_bins: int,
        dense_dim: int,
        embed_dim: int,
        hidden_dims: Sequence[int],
        num_tasks: int = 2,
    ):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(hash_bins, embed_dim) for _ in range(num_fields)])
        input_dim = num_fields * embed_dim + dense_dim
        self.mlp = make_mlp(input_dim, hidden_dims)
        final_dim = hidden_dims[-1] if hidden_dims else input_dim
        self.head = nn.Linear(final_dim, num_tasks)

    def forward(self, cat: torch.Tensor, dense: torch.Tensor, history=None) -> torch.Tensor:
        embedded = [emb(cat[:, idx]) for idx, emb in enumerate(self.embeddings)]
        x = torch.cat(embedded + [dense], dim=1)
        return self.head(self.mlp(x))


class DeepFM(nn.Module):
    def __init__(
        self,
        num_fields: int,
        hash_bins: int,
        dense_dim: int,
        embed_dim: int,
        hidden_dims: Sequence[int],
        num_tasks: int = 2,
    ):
        super().__init__()
        self.first_order = nn.ModuleList([nn.Embedding(hash_bins, num_tasks) for _ in range(num_fields)])
        self.fm_embeddings = nn.ModuleList([nn.Embedding(hash_bins, embed_dim) for _ in range(num_fields)])
        self.dense_linear = nn.Linear(dense_dim, num_tasks)
        self.fm_head = nn.Linear(embed_dim, num_tasks)
        deep_input_dim = num_fields * embed_dim + dense_dim
        self.deep = make_mlp(deep_input_dim, hidden_dims)
        final_dim = hidden_dims[-1] if hidden_dims else deep_input_dim
        self.deep_head = nn.Linear(final_dim, num_tasks)
        self.bias = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, cat: torch.Tensor, dense: torch.Tensor, history=None) -> torch.Tensor:
        first = self.dense_linear(dense) + self.bias
        fm_vectors = []
        for idx, emb in enumerate(self.first_order):
            first = first + emb(cat[:, idx])
        for idx, emb in enumerate(self.fm_embeddings):
            fm_vectors.append(emb(cat[:, idx]))
        stacked = torch.stack(fm_vectors, dim=1)
        summed = stacked.sum(dim=1)
        fm = 0.5 * (summed * summed - (stacked * stacked).sum(dim=1))
        deep_input = torch.cat([stacked.flatten(start_dim=1), dense], dim=1)
        return first + self.fm_head(fm) + self.deep_head(self.deep(deep_input))


class GRUMTL(nn.Module):
    def __init__(
        self,
        num_fields: int,
        hash_bins: int,
        dense_dim: int,
        embed_dim: int,
        hidden_dims: Sequence[int],
        history_hidden_dim: int = 32,
        num_tasks: int = 2,
    ):
        super().__init__()
        self.current_embeddings = nn.ModuleList([nn.Embedding(hash_bins, embed_dim) for _ in range(num_fields)])
        self.history_campaign_embedding = nn.Embedding(hash_bins, embed_dim)
        self.gru = nn.GRU(input_size=embed_dim + 2, hidden_size=history_hidden_dim, batch_first=True)
        input_dim = num_fields * embed_dim + dense_dim + history_hidden_dim
        self.trunk = make_mlp(input_dim, hidden_dims)
        final_dim = hidden_dims[-1] if hidden_dims else input_dim
        self.head = nn.Linear(final_dim, num_tasks)

    def forward(self, cat: torch.Tensor, dense: torch.Tensor, history=None) -> torch.Tensor:
        if history is None:
            raise ValueError("GRUMTL requires history tensors.")
        hist_campaign, hist_click, hist_attr, hist_mask = history
        embedded_current = [emb(cat[:, idx]) for idx, emb in enumerate(self.current_embeddings)]
        hist_emb = self.history_campaign_embedding(hist_campaign)
        hist_events = torch.cat([hist_emb, hist_click.unsqueeze(-1), hist_attr.unsqueeze(-1)], dim=2)
        # The histories are short (K <= 30 in this project). Running the full
        # padded sequence is simpler and works consistently on CPU, CUDA, and MPS.
        _, hidden = self.gru(hist_events)
        hist_vec = hidden[-1]
        hist_vec = hist_vec * (hist_mask.sum(dim=1, keepdim=True) > 0).float()
        x = torch.cat(embedded_current + [dense, hist_vec], dim=1)
        return self.head(self.trunk(x))
