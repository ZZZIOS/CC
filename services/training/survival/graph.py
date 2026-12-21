"""Inductive kNN graphs and graph layers on pure PyTorch (no PyG/DGL).

Train rows connect only to train rows. Validation/test rows connect to train
(and, for test, train+val) rows and to themselves; they never create edges into
the training subgraph.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch import nn


@dataclass
class GraphBatch:
    neighbors: torch.Tensor  # (n, k+1) long, first column is self
    mask: torch.Tensor       # (n, k+1) bool
    weights: torch.Tensor    # (n, k+1) float, symmetric GCN weights

    def to(self, device):
        return GraphBatch(self.neighbors.to(device), self.mask.to(device),
                          self.weights.to(device))


def build_graph(context: np.ndarray, query: np.ndarray | None = None,
                k: int = 5, offset: int = 0, metric: str = "cosine") -> GraphBatch | None:
    if k <= 0:
        return None
    context = np.asarray(context, dtype=np.float32)
    is_train = query is None
    query = context if is_train else np.asarray(query, dtype=np.float32)
    n_ctx, n_q = len(context), len(query)
    k_eff = min(k, max(1, n_ctx))
    nn = NearestNeighbors(n_neighbors=min(k_eff + 1, n_ctx), metric=metric).fit(context)
    _, idx = nn.kneighbors(query, min(k_eff + 1, n_ctx))

    neighbors = np.zeros((n_q, k_eff + 1), dtype=np.int64)
    mask = np.zeros((n_q, k_eff + 1), dtype=bool)
    for i in range(n_q):
        self_idx = i if is_train else offset + i
        neighbors[i, 0] = self_idx
        mask[i, 0] = True
        write = 1
        for j in idx[i]:
            if is_train and int(j) == i:
                continue
            if write >= k_eff + 1:
                break
            neighbors[i, write] = int(j) if is_train else int(j)
            mask[i, write] = True
            write += 1
        for pos in range(write, k_eff + 1):
            neighbors[i, pos] = self_idx
            mask[i, pos] = False

    n_total = int(neighbors[mask].max()) + 1
    degree = np.bincount(neighbors[mask], minlength=n_total).astype(np.float32)
    deg_i = degree[neighbors]
    deg_j = degree[neighbors]
    weights = 1.0 / np.sqrt(np.maximum(deg_i, 1.0) * np.maximum(deg_j, 1.0))
    weights = weights * mask
    return GraphBatch(
        torch.as_tensor(neighbors, dtype=torch.long),
        torch.as_tensor(mask, dtype=torch.bool),
        torch.as_tensor(weights, dtype=torch.float32),
    )


class IdentityGraph(nn.Module):
    def forward(self, h, graph):
        return torch.zeros_like(h)


class GCN(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, h, graph):
        agg = (h[graph.neighbors] * graph.weights.unsqueeze(-1)).sum(dim=1)
        return self.lin(agg)


class SAGE(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(2 * d, d)

    def forward(self, h, graph):
        nb = h[graph.neighbors]
        mask = graph.mask.unsqueeze(-1).float()
        mean = (nb * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.lin(torch.cat([h, mean], dim=-1))


class GAT(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.wq = nn.Linear(d, d)
        self.wk = nn.Linear(d, d)
        self.wv = nn.Linear(d, d)
        self.a = nn.Linear(2 * d, 1)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, h, graph):
        q = self.wq(h)
        k = self.wk(h)[graph.neighbors]
        scores = self.leaky(self.a(torch.cat([
            q.unsqueeze(1).expand(-1, graph.neighbors.shape[1], -1), k], dim=-1))).squeeze(-1)
        scores = scores.masked_fill(~graph.mask, float("-inf"))
        attn = torch.softmax(scores, dim=1)
        v = self.wv(h)[graph.neighbors]
        return (attn.unsqueeze(-1) * v).sum(dim=1)


def make_graph_op(op: str, d: int) -> nn.Module:
    if op == "identity":
        return IdentityGraph()
    if op == "gcn":
        return GCN(d)
    if op == "sage":
        return SAGE(d)
    if op == "gat":
        return GAT(d)
    raise ValueError(f"unknown graph op {op}")


def concat_graphs(parts: list[GraphBatch]) -> GraphBatch | None:
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    return GraphBatch(
        torch.cat([p.neighbors for p in parts], dim=0),
        torch.cat([p.mask for p in parts], dim=0),
        torch.cat([p.weights for p in parts], dim=0),
    )
