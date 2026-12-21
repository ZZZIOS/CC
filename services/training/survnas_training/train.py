"""Train the pTNAS survival adaptation and export an API-ready model bundle."""
from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from survival.data import FeatureEncoder, prepare
from survival.metrics import KaplanMeier
from survival.model import CoxBaseline, SurvivalMLP, predict_survival
from survival.search import SurvivalSearchConfig, _clip_grid, run_two_stage


def _t(x, dtype=torch.float32):
    from survival.model import DEVICE
    return torch.as_tensor(x, dtype=dtype, device=DEVICE)


def _encoder_for(frame: pd.DataFrame, seed: int) -> FeatureEncoder:
    """Rebuild the exact train-side encoder used by survival.data.prepare."""
    ev = pd.to_numeric(frame["event"], errors="raise").to_numpy(float)
    idx = np.arange(len(frame))
    train, _ = train_test_split(idx, test_size=0.2, stratify=ev, random_state=seed)
    train, _ = train_test_split(train, test_size=0.2, stratify=ev[train], random_state=seed)
    features = [c for c in frame.columns if c not in ("duration", "event")]
    enc = FeatureEncoder(frame.iloc[train], features)
    enc.fit_transform(frame.iloc[train])
    return enc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="data/gbsg2.csv")
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--keep-fraction", type=float, default=0.5)
    ap.add_argument("--top-k", type=int, default=None, help="accepted for compatibility; two-stage uses keep-fraction")
    ap.add_argument("--lf-epochs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bins", type=int, default=15)
    args = ap.parse_args(argv)

    frame = pd.read_csv(args.csv)
    data = prepare(frame, n_bins=args.n_bins, seed=args.seed)
    cfg = SurvivalSearchConfig(
        population=args.population, generations=args.generations,
        keep_fraction=args.keep_fraction, lf_epochs=args.lf_epochs,
        epochs=args.epochs, folds=args.folds, seed=args.seed,
    )
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    result = run_two_stage(data, cfg, out_dir=out)
    winner = result["winner"]
    # CoxOnlyMLP genotype is [weight_decay, block...]; convert to SurvivalMLP.
    arch = [0, int(winner["arch"][0]), *[int(a) for a in winner["arch"][1:]]]
    ckpt = torch.load(out / "winner.pt", map_location="cpu")
    model = SurvivalMLP(data.d_in, arch, data.n_bins)
    model.load_state_dict(ckpt["state_dict"])
    from survival.model import DEVICE
    model.to(DEVICE)
    model.eval()

    x, t, e = data.combined()
    with torch.no_grad():
        risk = model(_t(x)).detach().cpu().numpy()
    baseline = CoxBaseline.fit(risk, t, e)
    grid = _clip_grid(data, KaplanMeier.fit(t, e, censoring=True))[0]
    # holdout metrics are already in result; keep them as the bundle metrics
    bundle = {
        "arch": arch,
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "encoder": _encoder_for(frame, args.seed),
        "bin_edges": data.bin_edges,
        "grid": grid,
        "cox_baseline": baseline,
        "n_bins": data.n_bins,
        "d_in": data.d_in,
        "metrics": result["holdout"],
        "config": result["config"],
        "model_version": "ptnas-two-stage-" + hashlib.sha1(
            json.dumps(result["winner"], sort_keys=True).encode()).hexdigest()[:8],
    }
    (out / "search-results.json").write_text(json.dumps(result, indent=2))
    (out / "config.json").write_text(json.dumps(result["config"], indent=2))
    joblib.dump(bundle, out / "model.joblib")
    print(json.dumps({"winner": result["winner"], "holdout": result["holdout"],
                      "model": str(out / "model.joblib")}, indent=2))


if __name__ == "__main__":
    main()
