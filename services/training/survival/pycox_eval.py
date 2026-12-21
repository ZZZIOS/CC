"""pycox EvalSurv wrapper for C^td and IBS."""
from __future__ import annotations

import numpy as np
import pandas as pd

import scipy.integrate as _integrate
if not hasattr(_integrate, "simps"):
    _integrate.simps = _integrate.simpson  # SciPy >= 1.14 removed simps

from pycox.evaluation import EvalSurv


def eval_survival(surv: np.ndarray, time: np.ndarray, event: np.ndarray,
                  grid: np.ndarray) -> dict:
    """Evaluate a (n_patients, n_times) survival matrix with pycox."""
    surv = np.asarray(surv, dtype=float)
    if surv.shape[1] != len(grid):
        raise ValueError("survival matrix and grid size differ")
    if not np.isfinite(surv).all():
        raise ValueError("survival matrix contains non-finite values")
    surv = np.clip(surv, 0.0, 1.0)
    df = pd.DataFrame(surv.T, index=np.asarray(grid, dtype=float))
    ev = EvalSurv(df, np.asarray(time, dtype=float),
                  np.asarray(event, dtype=bool), censor_surv="km")
    return {
        "uno_c": float(ev.concordance_td("adj_antolini")),
        "ibs": float(ev.integrated_brier_score(np.asarray(grid, dtype=float))),
        "metric_backend": "pycox.EvalSurv",
    }
