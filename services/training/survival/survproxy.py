"""SurvProxy: zero-cost proxy for censored tabular data (step 1)."""
from __future__ import annotations

import copy

import numpy as np
import torch

from .metrics import KaplanMeier
from .model import DEVICE, SurvivalMLP, loss_for


def stratified_batch(time: np.ndarray, event: np.ndarray, rng: np.random.Generator,
                     size: int = 256, min_event_fraction: float = 0.4):
    size = min(size, len(time))
    events = np.flatnonzero(event)
    censored = np.flatnonzero(~event)
    need_events = min(len(events), max(1, int(round(size * min_event_fraction))))
    need_censored = min(len(censored), size - need_events)
    chosen = np.concatenate([
        rng.choice(events, size=need_events, replace=False),
        rng.choice(censored, size=need_censored, replace=False),
    ])
    if len(chosen) < size:
        rest = np.setdiff1d(np.arange(len(time)), chosen)
        chosen = np.concatenate([chosen, rng.choice(rest, size=size - len(chosen), replace=False)])
    return np.sort(chosen)


def initial_concordance(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """Fraction of comparable pairs ranked correctly by risk (higher risk = earlier event)."""
    risk = np.asarray(risk, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    num = den = 0.0
    for i in np.flatnonzero(event):
        comparable = time > time[i]
        if time[i] < time.max():
            delta = risk[i] - risk[comparable]
            num += np.sum(delta > 1e-8) + 0.5 * np.sum(np.abs(delta) <= 1e-8)
            den += comparable.sum()
    return float(num / den) if den else 0.0


def survproxy_score(model: SurvivalMLP, x: torch.Tensor, time: torch.Tensor,
                    event: torch.Tensor, edges: torch.Tensor, *,
                    seed: int = 0, size: int = 256,
                    min_event_fraction: float = 0.4) -> tuple[float, dict]:
    """Compute a training-free score using censoring-aware loss and initial concordance.

    The proxy combines:
      - gradient norm of the censoring-aware loss (trainability),
      - activation spread (expressivity),
      - initial concordance on comparable pairs (survival ranking signal).
    Architectures whose risk output collapses to a constant receive score 0.
    """
    rng = np.random.default_rng(seed)
    idx_np = stratified_batch(time.detach().cpu().numpy(), event.detach().cpu().numpy().astype(bool), rng,
                              size=size, min_event_fraction=min_event_fraction)
    idx = torch.as_tensor(idx_np, dtype=torch.long, device=DEVICE)
    x, time, event, edges = x.to(DEVICE), time.to(DEVICE), event.to(DEVICE), edges.to(DEVICE)
    model = model.to(DEVICE)
    xb, tb, eb = x[idx], time[idx], event[idx]

    model.zero_grad(set_to_none=True)
    out = model(xb)
    loss = loss_for(model.head, out, tb, eb, edges)
    if not torch.isfinite(loss):
        return 0.0, {"reason": "non_finite_loss"}

    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=False)
    grad_norm = sum(float((g.detach() ** 2).sum()) for g in grads if g is not None) ** 0.5
    with torch.no_grad():
        z = model.embed(xb)
        activation_std = float(z.std(dim=0).mean())
        if model.head == "cox_ph":
            risk = out
        else:
            survival = torch.cumprod(1.0 - torch.sigmoid(out), dim=1)
            risk = 1.0 - survival[:, survival.shape[1] // 2]
    risk_std = float(risk.detach().std())
    if risk_std < 1e-8:
        return 0.0, {"reason": "collapsed_risk", "risk_std": risk_std, "loss": float(loss)}
    concordance = initial_concordance(risk.detach().cpu().numpy(),
                                      tb.detach().cpu().numpy(),
                                      eb.detach().cpu().numpy().astype(bool))
    score = (grad_norm + 1e-8) ** 0.5 * (activation_std + 1e-8) * (0.5 + concordance)
    return float(score), {
        "grad_norm": grad_norm,
        "activation_std": activation_std,
        "risk_std": risk_std,
        "initial_concordance": concordance,
        "loss": float(loss.detach()),
        "batch_events": int(eb.sum()),
        "batch_size": int(len(eb)),
    }


def survnaswot_score(model: SurvivalMLP, x: torch.Tensor, time: torch.Tensor,
                     event: torch.Tensor, *, seed: int = 0, size: int = 128,
                     min_event_fraction: float = 0.4) -> tuple[float, dict]:
    """NASWOT-style log-determinant of activation-code similarity on event patients."""
    rng = np.random.default_rng(seed)
    idx_np = stratified_batch(time.detach().cpu().numpy(), event.detach().cpu().numpy().astype(bool), rng,
                              size=size, min_event_fraction=min_event_fraction)
    idx = torch.as_tensor(idx_np, dtype=torch.long, device=DEVICE)
    model = model.to(DEVICE)
    x = x.to(DEVICE)
    with torch.no_grad():
        z = model.embed(x[idx]).detach().cpu().numpy()
    codes = (z > 0).astype(np.float32)
    ev = event[idx].detach().cpu().numpy().astype(bool)
    codes = codes[ev]
    if len(codes) < 2:
        return 0.0, {"reason": "too_few_events"}
    d = codes.shape[1]
    dist = np.abs(codes[:, None, :] - codes[None, :, :]).sum(axis=-1)
    kernel = (d - dist) / max(d, 1)
    kernel = kernel + np.eye(len(codes)) * 1e-6
    sign, logdet = np.linalg.slogdet(kernel)
    if sign <= 0 or not np.isfinite(logdet):
        return 0.0, {"reason": "singular_kernel", "sign": float(sign)}
    score = float(logdet / len(codes))
    return score, {"logdet": float(logdet), "events": int(len(codes)), "dim": int(d)}


def one_step_loss_drop_score(model: SurvivalMLP, x: torch.Tensor, time: torch.Tensor,
                             event: torch.Tensor, edges: torch.Tensor, *,
                             seed: int = 0, size: int = 96, steps: int = 3,
                             lr: float = 1e-3,
                             min_event_fraction: float = 0.4) -> tuple[float, dict]:
    """Relative validation-loss drop after a few AdamW steps on one train batch."""
    rng = np.random.default_rng(seed)
    idx_np = stratified_batch(time.detach().cpu().numpy(), event.detach().cpu().numpy().astype(bool), rng,
                              size=min(2 * size, len(time)),
                              min_event_fraction=min_event_fraction)
    half = len(idx_np) // 2
    tr = torch.as_tensor(idx_np[:half], dtype=torch.long, device=DEVICE)
    va = torch.as_tensor(idx_np[half:], dtype=torch.long, device=DEVICE)
    if len(tr) < 8 or len(va) < 8:
        return 0.0, {"reason": "too_few_rows"}
    x, time, event, edges = x.to(DEVICE), time.to(DEVICE), event.to(DEVICE), edges.to(DEVICE)
    model = model.to(DEVICE)
    clone = copy.deepcopy(model)
    clone.train()
    opt = torch.optim.AdamW(clone.parameters(), lr=lr, weight_decay=clone.weight_decay)

    def val_loss() -> float:
        clone.eval()
        with torch.no_grad():
            return float(loss_for(clone.head, clone(x[va]), time[va], event[va], edges))

    before = val_loss()
    for _ in range(steps):
        clone.train()
        opt.zero_grad()
        loss = loss_for(clone.head, clone(x[tr]), time[tr], event[tr], edges)
        if not torch.isfinite(loss):
            return 0.0, {"reason": "non_finite_train_loss"}
        loss.backward()
        torch.nn.utils.clip_grad_norm_(clone.parameters(), 5.0)
        opt.step()
    after = val_loss()
    if not np.isfinite(before) or not np.isfinite(after) or abs(before) < 1e-12:
        return 0.0, {"reason": "non_finite_val_loss"}
    score = float((before - after) / abs(before))
    return score, {"loss_before": before, "loss_after": after, "steps": steps}


def multi_step_loss_drop_score(model: SurvivalMLP, x: torch.Tensor, time: torch.Tensor,
                               event: torch.Tensor, edges: torch.Tensor,
                               val_x: torch.Tensor, val_time: torch.Tensor,
                               val_event: torch.Tensor, *, seed: int = 0,
                               size: int = 256, steps=(3, 5, 10), lr: float = 1e-3,
                               min_event_fraction: float = 0.4) -> tuple[float, dict]:
    """Multi-step AdamW probe on one train batch, scored on the full validation set.

    Returns the relative validation-loss drop and a fast validation concordance at
    each requested step. The clone is discarded; the input model is not modified.
    """
    rng = np.random.default_rng(seed)
    x, time, event, edges = x.to(DEVICE), time.to(DEVICE), event.to(DEVICE), edges.to(DEVICE)
    val_x, val_time, val_event = val_x.to(DEVICE), val_time.to(DEVICE), val_event.to(DEVICE)
    model = model.to(DEVICE)
    clone = copy.deepcopy(model)
    opt = torch.optim.AdamW(clone.parameters(), lr=lr, weight_decay=clone.weight_decay)

    def evaluate():
        clone.eval()
        with torch.no_grad():
            out = clone(val_x)
            loss = float(loss_for(clone.head, out, val_time, val_event, edges))
            if clone.head == "cox_ph":
                risk = out
            else:
                survival = torch.cumprod(1.0 - torch.sigmoid(out), dim=1)
                risk = 1.0 - survival[:, survival.shape[1] // 2]
        cindex = initial_concordance(risk.detach().cpu().numpy(),
                                     val_time.detach().cpu().numpy(),
                                     val_event.detach().cpu().numpy().astype(bool))
        return loss, cindex

    loss0, cindex0 = evaluate()
    details = {"loss_0": loss0, "cindex_0": cindex0, "steps": list(steps)}
    best = max(steps) if steps else 0
    for step in range(1, best + 1):
        idx_np = stratified_batch(time.detach().cpu().numpy(),
                                  event.detach().cpu().numpy().astype(bool), rng,
                                  size=min(size, len(time)),
                                  min_event_fraction=min_event_fraction)
        tr = torch.as_tensor(idx_np, dtype=torch.long, device=DEVICE)
        clone.train()
        opt.zero_grad()
        loss = loss_for(clone.head, clone(x[tr]), time[tr], event[tr], edges)
        if not torch.isfinite(loss):
            details["reason"] = "non_finite_train_loss"
            return 0.0, details
        loss.backward()
        torch.nn.utils.clip_grad_norm_(clone.parameters(), 5.0)
        opt.step()
        if step in steps:
            val_loss, val_c = evaluate()
            details[f"loss_{step}"] = val_loss
            details[f"cindex_{step}"] = val_c
            details[f"drop_{step}"] = float((loss0 - val_loss) / max(abs(loss0), 1e-12))
    score = details.get(f"drop_{best}", 0.0)
    return float(score), details


def pairwise_ranking_loss(risk: torch.Tensor, time: torch.Tensor,
                          event: torch.Tensor,
                          weights: torch.Tensor | None = None) -> torch.Tensor:
    """Censoring-aware pairwise ranking loss: comparable pairs only."""
    event = event.bool()
    comparable = event.unsqueeze(1) & (time.unsqueeze(1) < time.unsqueeze(0))
    if comparable.sum() == 0:
        return risk.sum() * 0.0
    diff = risk.unsqueeze(1) - risk.unsqueeze(0)
    losses = torch.nn.functional.softplus(-diff)
    if weights is not None:
        w = weights.unsqueeze(1).expand_as(losses)[comparable]
        return (losses[comparable] * w).sum() / w.sum().clamp_min(1e-12)
    return losses[comparable].mean()


def ipcw_weights(time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Inverse censoring-probability weights for event rows in a batch."""
    t = time.detach().cpu().numpy()
    e = event.detach().cpu().numpy().astype(bool)
    if e.sum() == 0 or (~e).sum() == 0:
        return torch.ones_like(time)
    km = KaplanMeier.fit(t, e, censoring=True)
    g = km.at(t)
    w = np.where(e, 1.0 / np.clip(g, 1e-3, 1.0), 1.0)
    w = np.clip(w, 1.0, 10.0)
    w = w / max(w[e].mean() if e.any() else 1.0, 1e-12)
    return torch.as_tensor(w, dtype=torch.float32, device=time.device)


def multi_step_ranking_score(model: SurvivalMLP, x: torch.Tensor, time: torch.Tensor,
                             event: torch.Tensor, val_x: torch.Tensor,
                             val_time: torch.Tensor, val_event: torch.Tensor, *,
                             seed: int = 0, size: int = 256,
                             steps=(3, 5, 10), lr: float = 1e-3,
                             min_event_fraction: float = 0.4,
                             ipcw: bool = False) -> tuple[float, dict]:
    """Train a clone with a pairwise ranking loss for a few steps; score val C-index."""
    rng = np.random.default_rng(seed)
    x, time, event = x.to(DEVICE), time.to(DEVICE), event.to(DEVICE)
    val_x, val_time, val_event = val_x.to(DEVICE), val_time.to(DEVICE), val_event.to(DEVICE)
    clone = copy.deepcopy(model).to(DEVICE)
    opt = torch.optim.AdamW(clone.parameters(), lr=lr, weight_decay=clone.weight_decay)
    details = {"steps": list(steps)}

    def risk_of(xb):
        out = clone(xb)
        if clone.head == "cox_ph":
            return out
        survival = torch.cumprod(1.0 - torch.sigmoid(out), dim=1)
        return 1.0 - survival[:, survival.shape[1] // 2]

    def val_c():
        clone.eval()
        with torch.no_grad():
            r = risk_of(val_x)
        return initial_concordance(r.detach().cpu().numpy(),
                                   val_time.detach().cpu().numpy(),
                                   val_event.detach().cpu().numpy().astype(bool))

    details["cindex_0"] = val_c()
    for step in range(1, max(steps) + 1):
        idx_np = stratified_batch(time.detach().cpu().numpy(),
                                  event.detach().cpu().numpy().astype(bool), rng,
                                  size=min(size, len(time)),
                                  min_event_fraction=min_event_fraction)
        idx = torch.as_tensor(idx_np, dtype=torch.long, device=DEVICE)
        clone.train()
        opt.zero_grad()
        w = ipcw_weights(time[idx], event[idx]) if ipcw else None
        loss = pairwise_ranking_loss(risk_of(x[idx]), time[idx], event[idx], weights=w)
        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clone.parameters(), 5.0)
            opt.step()
        if step in steps:
            details[f"cindex_{step}"] = val_c()
            details[f"rank_loss_{step}"] = float(loss.detach())
    score = details.get(f"cindex_{max(steps)}", 0.0)
    return float(score), details
