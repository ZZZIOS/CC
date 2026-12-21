"""IPCW metrics for right censoring. See the conventions in README.md."""
from dataclasses import dataclass

import numpy as np


@dataclass
class KaplanMeier:
    times: np.ndarray
    values: np.ndarray

    @classmethod
    def fit(cls, time, event, *, censoring=False):
        times, inverse, counts = np.unique(time, return_inverse=True, return_counts=True)
        failures = np.bincount(inverse, weights=event, minlength=len(times))
        at_risk = np.cumsum(counts[::-1])[::-1]
        if censoring:
            # At tied times events precede censoring in the reverse KM estimator.
            at_risk = at_risk - failures
            failures = counts - failures
        jumps = np.divide(failures, at_risk, out=np.zeros(len(times)), where=at_risk > 0)
        return cls(times, np.cumprod(1.0 - jumps))

    def at(self, times):
        i = np.searchsorted(self.times, times, side="right")
        return np.r_[1.0, self.values][i]


def inverse_g(censor, times):
    if np.any(times > censor.times[-1]):
        raise ValueError("Горизонт за пределами наблюдения в обучающей выборке.")
    g = censor.at(times)
    if np.any(g <= 0):
        raise ValueError("Вероятность оставаться под наблюдением равна нулю.")
    return 1.0 / g


def evaluate(censor, time, event, surv, grid, horizons):
    """Columns of surv correspond to grid. Horizons must occur exactly on grid."""
    time, event, grid = np.asarray(time), np.asarray(event, dtype=bool), np.asarray(grid)
    surv, horizons = np.asarray(surv), np.asarray(horizons)
    if surv.shape != (len(time), len(grid)) or not np.isfinite(surv).all():
        raise ValueError("Неверная матрица вероятностей.")
    if np.any((surv < 0) | (surv > 1)) or np.any(np.diff(surv, axis=1) > 1e-10):
        raise ValueError("Кривая выживания должна убывать и лежать в [0, 1].")
    idx = np.searchsorted(grid, horizons)
    if np.any(idx >= len(grid)) or not np.allclose(grid[idx], horizons):
        raise ValueError("Горизонты должны входить в сетку IBS.")
    case_weight = np.zeros(len(time))
    eligible = event & (time <= grid[-1])
    case_weight[eligible] = inverse_g(censor, time[eligible])
    cases = event[:, None] & (time[:, None] <= grid)
    controls = time[:, None] > grid
    bs = (cases * case_weight[:, None] * surv**2
          + controls * inverse_g(censor, grid) * (1 - surv)**2).mean(axis=0)
    ibs = np.trapezoid(bs, grid) / (grid[-1] - grid[0])

    # Fixed scalar risk for concordance. All models in this search have fixed ranking.
    risk = 1 - surv[:, idx[len(idx) // 2]]
    comparable = ((time[:, None] < time) | ((time[:, None] == time) & ~event))
    comparable &= (event & (time < grid[-1]))[:, None]
    weights = comparable * case_weight[:, None]**2
    diff = risk[:, None] - risk
    tied = np.abs(diff) <= 1e-8
    concordance = ((diff > 1e-8) + .5 * tied) * weights
    if not weights.sum():
        raise ValueError("Нет сравнимых пар для Uno C-index.")
    result = {"ibs": float(ibs), "uno_c": float(concordance.sum() / weights.sum())}
    for pos, horizon in zip(idx, horizons):
        case = cases[:, pos]
        control = controls[:, pos]
        if not case.any() or not control.any():
            raise ValueError(f"На горизонте {horizon:g} недостаточно событий или контролей.")
        # S(control) > S(case) means the event case has the higher predicted risk.
        delta = surv[control, pos][None, :] - surv[case, pos][:, None]
        credit = (delta > 1e-8) + .5 * (np.abs(delta) <= 1e-8)
        auc = np.average(credit.mean(axis=1), weights=case_weight[case])
        result[f"auc_{horizon:g}"] = float(auc)
    return result
