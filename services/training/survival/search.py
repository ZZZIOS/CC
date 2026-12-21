"""Steps 2-3: small survival search space, EA + refinement, C^td/IBS, 3-fold CV."""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from search_algorithm import evolutionary_algorithm

from .data import SurvivalData, load_default
from .metrics import KaplanMeier
from .pycox_eval import eval_survival
from .model import (DEVICE, N_BINS, CoxBaseline, CoxOnlyMLP, CoxSurvivalMLP,
                    SurvivalMLP, encode_token, head_name, predict_survival, train_model)
from .survproxy import survproxy_score


@dataclass
class SurvivalSearchConfig:
    population: int = 8
    generations: int = 4
    elite: int = 3
    top_k: int = 5
    epochs: int = 30
    lr: float = 1e-3
    batch_size: int = 128
    folds: int = 3
    seed: int = 42
    proxy_batch: int = 192
    min_event_fraction: float = 0.4
    p_max: int = 250_000
    patience: int = 5
    min_delta: float = 1e-4
    lf_epochs: int = 3
    keep_fraction: float = 0.5


def _t(x, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype, device=DEVICE)


def _clip_grid(data: SurvivalData, censor: KaplanMeier):
    grid = data.grid[(data.grid <= censor.times[-1]) & (censor.at(data.grid) > 0)]
    if len(grid) < 5:
        raise ValueError("not enough grid points within censoring support")
    horizons = np.array([grid[len(grid) // 4], grid[len(grid) // 2],
                         grid[(3 * len(grid)) // 4]])
    return grid, horizons


def _metrics_for(model: SurvivalMLP, x_tr, t_tr, e_tr, x_ev, t_ev, e_ev, data: SurvivalData):
    censor = KaplanMeier.fit(t_tr, e_tr, censoring=True)
    base = None
    if model.head == "cox_ph":
        with torch.no_grad():
            risk = model(_t(x_tr)).detach().cpu().numpy()
        base = CoxBaseline.fit(risk, t_tr, e_tr)
    grid, _ = _clip_grid(data, censor)
    surv = predict_survival(model, _t(x_ev), grid, cox_baseline=base, bin_edges=data.bin_edges)
    return eval_survival(surv, t_ev, e_ev, grid)


def _train(arch, x, t, e, data, cfg, seed, *, val=None, model_cls=SurvivalMLP):
    torch.manual_seed(seed)
    model = model_cls(data.d_in, arch, N_BINS).to(DEVICE)
    kwargs = {}
    if val is not None:
        vx, vt, ve = val
        kwargs = {"val_x": _t(vx), "val_time": _t(vt), "val_event": _t(ve),
                  "patience": cfg.patience, "min_delta": cfg.min_delta}
    train_model(model, _t(x), _t(t), _t(e), _t(data.bin_edges),
                epochs=cfg.epochs, lr=cfg.lr, batch_size=cfg.batch_size, seed=seed, **kwargs)
    return model


def _entry(arch, *, kind="nas", proxy=None, val=None, cv=None, eligible=False,
           reason=None):
    return {
        "kind": kind,
        "arch": [int(a) for a in arch],
        "head": head_name(arch[0]),
        "proxy": proxy,
        "val_cindex": None if val is None else val.get("uno_c"),
        "val_ibs": None if val is None else val.get("ibs"),
        "cv_cindex": None if cv is None else cv.get("uno_c"),
        "cv_ibs": None if cv is None else cv.get("ibs"),
        "eligible": eligible,
        "reason": reason,
    }


def _cv_eval(arch, data: SurvivalData, cfg: SurvivalSearchConfig, seed_base: int | None = None,
             model_cls=SurvivalMLP):
    base = cfg.seed if seed_base is None else int(seed_base)
    scores = []
    for fold, (x_tr, t_tr, e_tr, x_va, t_va, e_va) in enumerate(data.folds(cfg.folds)):
        model = _train(arch, x_tr, t_tr, e_tr, data, cfg, base,
                       val=(x_va, t_va, e_va), model_cls=model_cls)
        scores.append(_metrics_for(model, x_tr, t_tr, e_tr, x_va, t_va, e_va, data))
    return {
        "uno_c": float(np.mean([s["uno_c"] for s in scores])),
        "ibs": float(np.mean([s["ibs"] for s in scores])),
        "folds": scores,
    }


def run_search(data: SurvivalData, cfg: SurvivalSearchConfig = SurvivalSearchConfig(),
               out_dir: str | Path | None = None) -> dict:
    start = time.time()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    x_train = _t(data.x_train)
    t_train = _t(data.time_train)
    e_train = _t(data.event_train)
    edges = _t(data.bin_edges)
    proxy_cache: dict[tuple, dict] = {}

    def evaluate_arch(arch):
        key = tuple(arch)
        if key in proxy_cache:
            return proxy_cache[key]["score"]
        try:
            model = SurvivalMLP(data.d_in, list(arch), N_BINS)
            estimate = model.param_count()
            if estimate > cfg.p_max:
                proxy_cache[key] = {"score": 0.0, "reason": f"param budget {estimate}"}
                return 0.0
            score, details = survproxy_score(
                model, x_train, t_train, e_train, edges,
                seed=cfg.seed, size=cfg.proxy_batch,
                min_event_fraction=cfg.min_event_fraction,
            )
            details["score"] = score
            details["params"] = estimate
            proxy_cache[key] = details
            return score
        except Exception as exc:
            proxy_cache[key] = {"score": 0.0, "reason": f"{type(exc).__name__}: {exc}"}
            return 0.0

    print(f"SurvProxy: {cfg.population} x {cfg.generations} candidates on stratified batches")
    ea = evolutionary_algorithm(
        model_class=SurvivalMLP,
        evaluate_func=evaluate_arch,
        population_size=cfg.population,
        generations=cfg.generations,
        elite_size=min(cfg.elite, cfg.population),
        mutation_rate=0.5,
    )
    seen, candidates = set(), []
    for arch, score in ea:
        key = tuple(arch)
        if key in seen:
            continue
        seen.add(key)
        candidates.append((list(arch), score))
    top = candidates[: cfg.top_k]
    print(f"EA selected {len(top)} candidates; refining with training")

    ledger = []
    refined = []
    for arch, score in top:
        try:
            model = _train(arch, data.x_train, data.time_train, data.event_train, data, cfg,
                           cfg.seed, val=(data.x_val, data.time_val, data.event_val))
            val = _metrics_for(model, data.x_train, data.time_train, data.event_train,
                               data.x_val, data.time_val, data.event_val, data)
            entry = _entry(arch, proxy=score, val=val, eligible=False)
            refined.append((arch, val["uno_c"], val["ibs"], score))
        except Exception as exc:
            entry = _entry(arch, proxy=score, eligible=False,
                           reason=f"{type(exc).__name__}: {exc}")
        ledger.append(entry)
        print(f"  val C={entry['val_cindex']} IBS={entry['val_ibs']} arch={arch}")

    # Step 3: top-5 by validation C-index go to 3-fold CV.
    refined.sort(key=lambda x: (x[1], -x[2]), reverse=True)
    cv_candidates = refined[: min(5, len(refined))]
    for arch, _, _, score in cv_candidates:
        try:
            cv = _cv_eval(arch, data, cfg)
            ledger.append(_entry(arch, proxy=score, cv=cv, eligible=True))
            print(f"  CV C={cv['uno_c']:.4f} IBS={cv['ibs']:.4f} arch={arch}")
        except Exception as exc:
            ledger.append(_entry(arch, proxy=score, eligible=False,
                                 reason=f"CV {type(exc).__name__}: {exc}"))

    # Baseline: fixed 2-block MLP survival model, same CV protocol.
    baseline_arch = [
        0,
        1,
        encode_token(64, "mlp", "layer", 0.2),
        encode_token(64, "mlp", "layer", 0.2),
    ]
    try:
        baseline_cv = _cv_eval(baseline_arch, data, cfg)
        ledger.append(_entry(baseline_arch, kind="baseline", cv=baseline_cv, eligible=True))
    except Exception as exc:
        ledger.append(_entry(baseline_arch, kind="baseline", eligible=False,
                             reason=f"baseline {type(exc).__name__}: {exc}"))

    eligible = [e for e in ledger if e["eligible"] and e["cv_cindex"] is not None]
    if not eligible:
        raise RuntimeError("no eligible candidate with CV metrics")
    # Primary: C^td. If within 0.005, prefer lower IBS.
    best_c = max(e["cv_cindex"] for e in eligible)
    near = [e for e in eligible if best_c - e["cv_cindex"] < 0.005]
    winner = min(near, key=lambda e: e["cv_ibs"])

    # Holdout: train winner on train+val, evaluate test once.
    x, t, e = data.combined()
    final = _train(winner["arch"], x, t, e, data, cfg, cfg.seed)
    censor_test = KaplanMeier.fit(t, e, censoring=True)
    grid, horizons = _clip_grid(data, censor_test)
    base = None
    if final.head == "cox_ph":
        with torch.no_grad():
            risk = final(_t(x)).detach().cpu().numpy()
        base = CoxBaseline.fit(risk, t, e)
    test_surv = predict_survival(final, _t(data.x_test), grid, cox_baseline=base,
                                 bin_edges=data.bin_edges)
    holdout = eval_survival(test_surv, data.time_test, data.event_test, grid)

    result = {
        "search_space_version": "ptnas-survival-steps1-3",
        "config": asdict(cfg),
        "data": {"n_train": len(data.x_train), "n_val": len(data.x_val),
                 "n_test": len(data.x_test), "n_bins": data.n_bins},
        "proxy_cache_size": len(proxy_cache),
        "candidates": ledger,
        "winner": winner,
        "holdout": holdout,
        "elapsed_s": round(time.time() - start, 2),
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "survival-search-results.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False))
        torch.save({"arch": winner["arch"], "state_dict": final.state_dict()},
                   out / "winner.pt")
    return result


def _lf_eval(arch, data: SurvivalData, cfg: SurvivalSearchConfig, seed: int, fold):
    x_tr, t_tr, e_tr, x_va, t_va, e_va = fold
    torch.manual_seed(seed)
    model = CoxOnlyMLP(data.d_in, list(arch), N_BINS).to(DEVICE)
    if model.param_count() > cfg.p_max:
        return 0.0, float("inf")
    train_model(model, _t(x_tr), _t(t_tr), _t(e_tr), _t(data.bin_edges),
                epochs=cfg.lf_epochs, lr=cfg.lr, batch_size=cfg.batch_size, seed=seed)
    m = _metrics_for(model, x_tr, t_tr, e_tr, x_va, t_va, e_va, data)
    return m["uno_c"], m["ibs"]


def run_two_stage(data: SurvivalData, cfg: SurvivalSearchConfig = SurvivalSearchConfig(),
                  out_dir: str | Path | None = None) -> dict:
    """Cox-only low-fidelity filter: 3 epochs on fold 0, keep top 50%, full CV."""
    start = time.time()
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    fold0 = next(data.folds(cfg.folds))
    cache: dict[tuple, tuple[float, float]] = {}

    def evaluate(arch):
        key = tuple(int(a) for a in arch)
        if key in cache:
            return cache[key][0]
        seed = cfg.seed + len(cache)
        try:
            c, ibs = _lf_eval(key, data, cfg, seed, fold0)
        except Exception as exc:
            print(f"  LF failed: {type(exc).__name__}: {exc}")
            c, ibs = 0.0, float("inf")
        cache[key] = (float(c), float(ibs))
        return float(c)

    print(f"Two-stage Cox search: population={cfg.population}, generations={cfg.generations}, "
          f"LF epochs={cfg.lf_epochs}")
    ea = evolutionary_algorithm(
        model_class=CoxOnlyMLP,
        evaluate_func=evaluate,
        population_size=cfg.population,
        generations=cfg.generations,
        elite_size=max(1, cfg.population // 4),
        mutation_rate=0.5,
    )
    ranked = sorted(cache.items(), key=lambda kv: kv[1][0], reverse=True)
    keep = max(1, int(math.ceil(len(ranked) * cfg.keep_fraction)))
    selected = ranked[:keep]
    print(f"LF evaluated {len(ranked)} unique architectures; keeping {keep} "
          f"({cfg.keep_fraction:.0%}) for full CV")

    cv_cfg = replace(cfg, patience=10_000, min_delta=-1.0)
    ledger = []
    for i, (arch, (lf_c, lf_ibs)) in enumerate(selected):
        try:
            cv = _cv_eval(list(arch), data, cv_cfg, seed_base=cfg.seed + i,
                          model_cls=CoxOnlyMLP)
            entry = {"arch": list(arch), "head": "cox_ph", "lf_cindex": lf_c,
                     "lf_ibs": lf_ibs, "cv_cindex": cv["uno_c"], "cv_ibs": cv["ibs"],
                     "eligible": True}
        except Exception as exc:
            entry = {"arch": list(arch), "head": "cox_ph", "lf_cindex": lf_c,
                     "lf_ibs": lf_ibs, "cv_cindex": None, "cv_ibs": None,
                     "eligible": False, "reason": f"{type(exc).__name__}: {exc}"}
        ledger.append(entry)
        print(f"  [{i+1}/{keep}] LF C={lf_c:.4f} CV C={entry['cv_cindex']}")

    baseline_arch = [1, encode_token(64, "mlp", "layer", 0.2),
                     encode_token(64, "mlp", "layer", 0.2)]
    try:
        baseline_cv = _cv_eval(baseline_arch, data, cv_cfg, seed_base=cfg.seed,
                               model_cls=CoxOnlyMLP)
        ledger.append({"arch": baseline_arch, "head": "cox_ph", "lf_cindex": None,
                       "lf_ibs": None, "cv_cindex": baseline_cv["uno_c"],
                       "cv_ibs": baseline_cv["ibs"], "eligible": True, "kind": "baseline"})
    except Exception as exc:
        ledger.append({"arch": baseline_arch, "head": "cox_ph", "lf_cindex": None,
                       "lf_ibs": None, "cv_cindex": None, "cv_ibs": None,
                       "eligible": False, "kind": "baseline",
                       "reason": f"{type(exc).__name__}: {exc}"})

    eligible = [e for e in ledger if e["eligible"] and e["cv_cindex"] is not None]
    if not eligible:
        raise RuntimeError("no eligible candidate after two-stage selection")
    winner = max(eligible, key=lambda e: (e["cv_cindex"], -e["cv_ibs"]))

    x, t, e = data.combined()
    final = _train(winner["arch"], x, t, e, data, cv_cfg, cfg.seed, model_cls=CoxOnlyMLP)
    censor = KaplanMeier.fit(t, e, censoring=True)
    grid, _ = _clip_grid(data, censor)
    with torch.no_grad():
        risk = final(_t(x)).detach().cpu().numpy()
    base = CoxBaseline.fit(risk, t, e)
    surv = predict_survival(final, _t(data.x_test), grid, cox_baseline=base,
                            bin_edges=data.bin_edges)
    holdout = eval_survival(surv, data.time_test, data.event_test, grid)

    result = {
        "search_space_version": "ptnas-survival-two-stage",
        "config": asdict(cfg),
        "data": {"n_train": len(data.x_train), "n_val": len(data.x_val),
                 "n_test": len(data.x_test), "n_bins": data.n_bins},
        "lf_unique": len(cache),
        "lf_keep": keep,
        "candidates": ledger,
        "winner": winner,
        "holdout": holdout,
        "elapsed_s": round(time.time() - start, 2),
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "two-stage-results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        torch.save({"arch": winner["arch"], "state_dict": final.state_dict()},
                   out / "winner.pt")
    return result
