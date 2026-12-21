"""Survival search space, models, losses, and training loop."""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .graph import make_graph_op

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WIDTHS = [32, 64, 128, 256]
OPS = ["mlp", "glu", "swiglu", "geglu", "film"]
NORMS = ["layer", "batch", "none"]
DROPOUTS = [0.2, 0.4, 0.5]
WEIGHT_DECAYS = [1e-5, 1e-4, 1e-3, 1e-2]
N_TOKENS = len(WIDTHS) * len(OPS) * len(NORMS) * len(DROPOUTS)  # 180
N_BINS = 15


def encode_token(width: int, op: str, norm: str, dropout: float) -> int:
    wi = WIDTHS.index(width)
    oi = OPS.index(op)
    ni = NORMS.index(norm)
    di = DROPOUTS.index(dropout)
    return ((wi * len(OPS) + oi) * len(NORMS) + ni) * len(DROPOUTS) + di


def decode_token(token: int):
    token = int(token) % N_TOKENS
    di = token % len(DROPOUTS)
    token //= len(DROPOUTS)
    ni = token % len(NORMS)
    token //= len(NORMS)
    oi = token % len(OPS)
    token //= len(OPS)
    wi = token % len(WIDTHS)
    return WIDTHS[wi], OPS[oi], NORMS[ni], DROPOUTS[di]


def head_name(token: int) -> str:
    return "cox_ph" if int(token) % 2 == 0 else "discrete_hazard"


def decode_weight_decay(token: int) -> float:
    return WEIGHT_DECAYS[int(token) % len(WEIGHT_DECAYS)]


def _norm(kind: str, dim: int) -> nn.Module:
    if kind == "layer":
        return nn.LayerNorm(dim)
    if kind == "batch":
        return nn.BatchNorm1d(dim)
    return nn.Identity()


class Block(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, op: str, norm: str, dropout: float):
        super().__init__()
        self.op = op
        if op == "film":
            self.lin = nn.Linear(in_dim, out_dim)
            self.film = nn.Linear(in_dim, 2 * out_dim)
        elif op == "mlp":
            self.lin = nn.Linear(in_dim, out_dim)
        else:
            self.lin = nn.Linear(in_dim, 2 * out_dim)
        self.norm = _norm(norm, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.op == "film":
            h = self.lin(x)
            gamma, beta = self.film(x).chunk(2, dim=-1)
            h = gamma * h + beta
        elif self.op == "mlp":
            h = torch.nn.functional.gelu(self.lin(x))
        else:
            a, b = self.lin(x).chunk(2, dim=-1)
            if self.op == "glu":
                h = a * torch.sigmoid(b)
            elif self.op == "swiglu":
                h = torch.nn.functional.silu(a) * b
            else:
                h = torch.nn.functional.gelu(a) * b
        return self.drop(self.norm(h))


class SurvivalMLP(nn.Module):
    """Architecture: [head_token, block_token, ...] with 1-3 blocks."""

    blocks_choices_large = [3, 4, 5]
    channel_choices_large = list(range(N_TOKENS))

    def __init__(self, d_in: int, arch: list[int], n_bins: int = N_BINS):
        super().__init__()
        if not 3 <= len(arch) <= 5:
            raise ValueError("architecture must contain head, weight-decay token, and 1-3 blocks")
        self.arch = [int(a) for a in arch]
        self.head_token = self.arch[0]
        self.head = head_name(self.head_token)
        self.weight_decay = decode_weight_decay(self.arch[1])
        self.n_bins = n_bins
        blocks = []
        in_dim = d_in
        for token in self.arch[2:]:
            width, op, norm, dropout = decode_token(token)
            blocks.append(Block(in_dim, width, op, norm, dropout))
            in_dim = width
        self.blocks = nn.ModuleList(blocks)
        self.head_cox = nn.Linear(in_dim, 1)
        self.head_hazard = nn.Linear(in_dim, n_bins)
        # Discrete hazard starts near a low event rate, not at 0.5 per bin.
        nn.init.constant_(self.head_hazard.bias, -2.0)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, x: torch.Tensor):
        z = self.embed(x)
        if self.head == "cox_ph":
            return torch.clamp(self.head_cox(z).squeeze(-1), -10.0, 10.0)
        return self.head_hazard(z)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def mutate_architecture(architecture: list[int], mutation_rate: float = 0.5) -> list[int]:
        arch = [int(a) for a in architecture]
        if random.random() >= mutation_rate:
            return arch
        kind = random.random()
        if kind < 0.15:
            arch[0] = random.randrange(N_TOKENS)
        elif kind < 0.30:
            arch[1] = random.randrange(len(WEIGHT_DECAYS))
        elif kind < 0.75 and len(arch) > 2:
            arch[random.randrange(2, len(arch))] = random.randrange(N_TOKENS)
        elif len(arch) < 5:
            arch.append(random.randrange(N_TOKENS))
        elif len(arch) > 3:
            arch.pop(random.randrange(2, len(arch)))
        return arch

    @staticmethod
    def crossover_architectures(parent1: list[int], parent2: list[int]):
        head = int(parent1[0])
        wd = int(random.choice([parent1[1], parent2[1]])) % len(WEIGHT_DECAYS)
        b1, b2 = parent1[2:], parent2[2:]
        cut1 = random.randrange(len(b1) + 1)
        cut2 = random.randrange(len(b2) + 1)
        child1 = [head, wd] + b1[:cut1] + b2[cut2:]
        child2 = [head, wd] + b2[:cut2] + b1[cut1:]
        out = []
        for child in (child1, child2):
            child = child[:5]
            while len(child) < 3:
                child.append(random.randrange(N_TOKENS))
            out.append(child)
        return out[0], out[1]


def cox_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(time, descending=True, stable=True)
    risk = risk[order]
    event = event[order].bool()
    logcum = torch.logcumsumexp(risk, dim=0)
    return -(risk - logcum)[event].mean()


def time_bins(time: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    interior = edges[1:-1]
    return torch.bucketize(time, interior, right=True).clamp(0, len(edges) - 2)


def hazard_loss(logits: torch.Tensor, time: torch.Tensor, event: torch.Tensor,
                edges: torch.Tensor) -> torch.Tensor:
    idx = time_bins(time, edges).unsqueeze(1)
    log_h = torch.nn.functional.logsigmoid(logits)
    log_1m = torch.nn.functional.logsigmoid(-logits)
    before = torch.cumsum(log_1m, dim=1) - log_1m
    event_term = -(log_h.gather(1, idx).squeeze(1) + before.gather(1, idx).squeeze(1))
    cens_term = -before.gather(1, idx).squeeze(1)
    return torch.where(event.bool(), event_term, cens_term).mean()


def loss_for(head: str, out: torch.Tensor, time: torch.Tensor, event: torch.Tensor,
             edges: torch.Tensor) -> torch.Tensor:
    if head == "cox_ph":
        return cox_loss(out, time, event)
    return hazard_loss(out, time, event, edges)


def train_model(model: SurvivalMLP, x: torch.Tensor, time: torch.Tensor, event: torch.Tensor,
                edges: torch.Tensor, *, epochs: int = 60, lr: float = 1e-3,
                batch_size: int = 128, seed: int = 0,
                val_x: torch.Tensor | None = None,
                val_time: torch.Tensor | None = None,
                val_event: torch.Tensor | None = None,
                patience: int = 5, min_delta: float = 1e-4) -> SurvivalMLP:
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=model.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2, min_lr=1e-5)
    g = torch.Generator().manual_seed(seed)
    n = len(x)
    best_state = None
    best_val = float("inf")
    bad = 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n, generator=g)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            opt.zero_grad()
            out = model(x[idx])
            loss = loss_for(model.head, out, time[idx], event[idx], edges)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if val_x is not None:
            model.eval()
            with torch.no_grad():
                val_loss = loss_for(model.head, model(val_x), val_time, val_event, edges)
            if torch.isfinite(val_loss):
                scheduler.step(float(val_loss))
                if float(val_loss) < best_val - min_delta:
                    best_val = float(val_loss)
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
            model.train()
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@dataclass
class CoxBaseline:
    times: np.ndarray
    cumulative: np.ndarray
    shift: float

    @classmethod
    def fit(cls, risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> "CoxBaseline":
        risk = np.asarray(risk, dtype=float)
        time = np.asarray(time, dtype=float)
        event = np.asarray(event, dtype=bool)
        uniq = np.unique(time[event])
        shift = float(risk.max()) if len(risk) else 0.0
        cumulative, total = [], 0.0
        for t in uniq:
            at_risk = time >= t
            deaths = int(np.sum(event & (time == t)))
            denom = np.exp(risk[at_risk] - shift).sum()
            total += deaths / max(denom, 1e-12)
            cumulative.append(total)
        return cls(uniq, np.asarray(cumulative, dtype=float), shift)

    def at(self, times: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.times, times, side="right") - 1
        out = np.zeros(len(times), dtype=float)
        valid = idx >= 0
        out[valid] = self.cumulative[idx[valid]]
        return out


def predict_survival(model: SurvivalMLP, x: torch.Tensor, grid: np.ndarray, *,
                     cox_baseline: CoxBaseline | None = None,
                     bin_edges: np.ndarray | None = None) -> np.ndarray:
    model = model.to(DEVICE)
    x = x.to(DEVICE)
    model.eval()
    with torch.no_grad():
        out = model(x)
    if model.head == "cox_ph":
        if cox_baseline is None:
            raise ValueError("Cox baseline is required")
        risk = out.detach().cpu().numpy()
        h0 = cox_baseline.at(np.asarray(grid, dtype=float))
        return np.exp(-np.exp(risk - cox_baseline.shift)[:, None] * h0[None, :])
    if bin_edges is None:
        raise ValueError("bin edges are required")
    h = torch.sigmoid(out).detach().cpu().numpy()
    surv = np.cumprod(1.0 - h, axis=1)
    interior = np.asarray(bin_edges, dtype=float)[1:-1]
    idx = np.searchsorted(interior, np.asarray(grid, dtype=float), side="right")
    idx = np.clip(idx, 0, len(bin_edges) - 2)
    return surv[:, idx]


class CoxSurvivalMLP(SurvivalMLP):
    """Cox-only variant used for the two-stage low-fidelity search."""

    def __init__(self, d_in: int, arch: list[int], n_bins: int = N_BINS):
        super().__init__(d_in, arch, n_bins)
        self.head = "cox_ph"
        self.head_token = 0


K_CHOICES = [0, 5, 10, 15]
GRAPH_OPS = ["identity", "gcn", "sage", "gat"]


class GraphCoxSurvivalMLP(SurvivalMLP):
    """Cox-only model with an optional inductive kNN graph block.

    Architecture layout: [head, weight_decay, k_token, graph_op_token, *blocks].
    """

    blocks_choices_large = [5, 6, 7]
    channel_choices_large = list(range(N_TOKENS))

    def __init__(self, d_in: int, arch: list[int], n_bins: int = N_BINS):
        if not 5 <= len(arch) <= 7:
            raise ValueError("graph architecture needs head, wd, k, op, 1-3 blocks")
        arch = [int(a) for a in arch]
        self.graph_k = K_CHOICES[arch[2] % len(K_CHOICES)]
        self.graph_op = GRAPH_OPS[arch[3] % len(GRAPH_OPS)]
        super().__init__(d_in, [0, arch[1], *arch[4:]], n_bins)
        self.arch = arch
        self.head = "cox_ph"
        self.head_token = 0
        d = self.head_cox.in_features
        self.graph_drop = nn.Dropout(0.1)
        self.graph_layer = make_graph_op(self.graph_op, d) if self.graph_k > 0 else None

    def forward(self, x: torch.Tensor, graph=None):
        h = self.embed(x)
        if graph is not None and self.graph_layer is not None:
            h = h + self.graph_drop(self.graph_layer(h, graph))
        return self.head_cox(h).squeeze(-1)

    @staticmethod
    def mutate_architecture(architecture: list[int], mutation_rate: float = 0.5) -> list[int]:
        import random
        arch = [int(a) for a in architecture]
        if random.random() >= mutation_rate:
            return arch
        kind = random.random()
        if kind < 0.15:
            arch[0] = random.randrange(N_TOKENS)
        elif kind < 0.30:
            arch[1] = random.randrange(len(WEIGHT_DECAYS))
        elif kind < 0.45:
            arch[2] = random.randrange(len(K_CHOICES))
        elif kind < 0.60:
            arch[3] = random.randrange(len(GRAPH_OPS))
        elif kind < 0.80 and len(arch) > 5:
            arch[random.randrange(4, len(arch))] = random.randrange(N_TOKENS)
        elif len(arch) < 7:
            arch.append(random.randrange(N_TOKENS))
        elif len(arch) > 5:
            arch.pop(random.randrange(4, len(arch)))
        return arch

    @staticmethod
    def crossover_architectures(parent1: list[int], parent2: list[int]):
        import random
        prefix = [int(parent1[0]), int(parent2[1]), int(parent1[2]), int(parent1[3])]
        b1, b2 = parent1[4:], parent2[4:]
        cut1 = random.randrange(len(b1) + 1)
        cut2 = random.randrange(len(b2) + 1)
        children = []
        for child in ([prefix[0], prefix[1], prefix[2], prefix[3]] + b1[:cut1] + b2[cut2:],
                      [prefix[0], prefix[1], prefix[2], prefix[3]] + b2[:cut2] + b1[cut1:]):
            child = child[:7]
            while len(child) < 5:
                child.append(random.randrange(N_TOKENS))
            children.append(child)
        return children[0], children[1]


def survival_from_risk(risk: np.ndarray, baseline: CoxBaseline, grid: np.ndarray) -> np.ndarray:
    risk = np.asarray(risk, dtype=float)
    h0 = baseline.at(np.asarray(grid, dtype=float))
    return np.exp(-np.exp(risk - baseline.shift)[:, None] * h0[None, :])


def train_graph_full(model: GraphCoxSurvivalMLP, x: torch.Tensor, time: torch.Tensor,
                     event: torch.Tensor, edges: torch.Tensor, train_graph,
                     val_x: torch.Tensor, val_time: torch.Tensor, val_event: torch.Tensor,
                     val_graph, *, epochs: int = 40, lr: float = 1e-3, seed: int = 0,
                     patience: int = 5, min_delta: float = 1e-4,
                     val_slice=None) -> GraphCoxSurvivalMLP:
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=model.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2, min_lr=1e-5)
    best_state, best_val, bad = None, float("inf"), 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(x, train_graph)
        loss = cox_loss(out, time, event)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vout = model(val_x, val_graph)
            if val_slice is not None:
                vout = vout[val_slice]
                vt, ve = val_time[val_slice], val_event[val_slice]
            else:
                vt, ve = val_time, val_event
            val_loss = cox_loss(vout, vt, ve)
        if torch.isfinite(val_loss):
            scheduler.step(float(val_loss))
            if float(val_loss) < best_val - min_delta:
                best_val = float(val_loss)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


class CoxOnlyMLP(SurvivalMLP):
    """Clean Cox-only genotype: [weight_decay, block1..blockD], D=1..3."""

    blocks_choices_large = [2, 3, 4]
    channel_choices_large = list(range(N_TOKENS))

    def __init__(self, d_in: int, arch: list[int], n_bins: int = N_BINS):
        if not 2 <= len(arch) <= 4:
            raise ValueError("Cox-only architecture needs weight_decay and 1-3 blocks")
        arch = [int(a) for a in arch]
        super().__init__(d_in, [0, arch[0], *arch[1:]], n_bins)
        self.arch = arch
        self.head = "cox_ph"
        self.head_token = 0

    @staticmethod
    def mutate_architecture(architecture: list[int], mutation_rate: float = 0.5) -> list[int]:
        import random
        arch = [int(a) for a in architecture]
        if random.random() >= mutation_rate:
            return arch
        kind = random.random()
        if kind < 0.2:
            arch[0] = random.randrange(len(WEIGHT_DECAYS))
        elif kind < 0.8 and len(arch) > 1:
            arch[random.randrange(1, len(arch))] = random.randrange(N_TOKENS)
        elif len(arch) < 4:
            arch.append(random.randrange(N_TOKENS))
        elif len(arch) > 2:
            arch.pop(random.randrange(1, len(arch)))
        return arch

    @staticmethod
    def crossover_architectures(parent1: list[int], parent2: list[int]):
        import random
        wd = int(random.choice([parent1[0], parent2[0]])) % len(WEIGHT_DECAYS)
        b1, b2 = parent1[1:], parent2[1:]
        c1 = random.randrange(len(b1) + 1)
        c2 = random.randrange(len(b2) + 1)
        children = []
        for child in ([wd] + b1[:c1] + b2[c2:], [wd] + b2[:c2] + b1[c1:]):
            child = child[:4]
            while len(child) < 2:
                child.append(random.randrange(N_TOKENS))
            children.append(child)
        return children[0], children[1]
