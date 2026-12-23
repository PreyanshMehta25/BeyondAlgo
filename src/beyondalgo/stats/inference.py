
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats




def rank_biserial(diff: np.ndarray) -> float:
    d = np.asarray(diff, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    wp, wm = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((wp - wm) / (wp + wm))


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    out = {"n": int(d.size), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
           "n_positive": int((d > 0).sum()), "rank_biserial": rank_biserial(d)}
    if np.all(d == 0):
        out.update(statistic=float("nan"), p_value=1.0)
    else:
        res = stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
        out.update(statistic=float(res.statistic), p_value=float(res.pvalue))
    return out


def holm(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj.tolist()


def bootstrap_mean_ci(x: np.ndarray, n_boot: int, alpha: float, rng: np.random.Generator) -> tuple[float, float]:
    x = np.asarray(x, float)
    means = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))




def stationary_bootstrap_counts(T: int, mean_block: float, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / mean_block
    counts = np.zeros((n_boot, T), dtype=np.float64)
    for b in range(n_boot):
        idx = np.empty(T, dtype=np.int64)
        i = rng.integers(T)
        new_block = rng.random(T) < p
        starts = rng.integers(0, T, size=T)
        for t in range(T):
            if t > 0:
                i = starts[t] if new_block[t] else (i + 1) % T
            idx[t] = i
        counts[b] = np.bincount(idx, minlength=T)
    return counts


def sharpe_from_counts(counts: np.ndarray, R: np.ndarray, periods_per_year: float) -> np.ndarray:
    T = R.shape[1]
    m1 = counts @ R.T / T
    m2 = counts @ (R ** 2).T / T
    var = (m2 - m1 ** 2) * T / (T - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sr = np.where(var > 1e-30, m1 / np.sqrt(np.maximum(var, 1e-300)), 0.0)
    return sr * math.sqrt(periods_per_year)



EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    if n_trials < 2 or var_sharpe <= 0:
        return 0.0
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_sharpe) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def probabilistic_sharpe(sr: float, sr0: float, T: int, skew: float, kurt: float) -> float:
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0 or T < 2:
        return float("nan")
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(denom)))


def deflated_sharpe(returns: np.ndarray, trial_sharpes: np.ndarray) -> dict:
    r = np.asarray(returns, float)
    sr = r.mean() / r.std(ddof=1) if r.std(ddof=1) > 0 else 0.0
    sr0 = expected_max_sharpe(len(trial_sharpes), float(np.var(trial_sharpes, ddof=1)))
    sk = float(stats.skew(r)) if r.std() > 0 else 0.0
    ku = float(stats.kurtosis(r, fisher=False)) if r.std() > 0 else 3.0
    return {"sr": float(sr), "sr0": sr0, "skew": sk, "kurtosis": ku,
            "dsr": probabilistic_sharpe(float(sr), sr0, r.size, sk, ku)}




def pbo_cscv(M: np.ndarray, n_partitions: int = 16) -> dict:
    T, N = M.shape
    S = n_partitions
    if S % 2 or S < 2:
        raise ValueError("n_partitions must be an even number >= 2")
    blocks = np.array_split(np.arange(T), S)
    s1 = np.stack([M[b].sum(axis=0) for b in blocks])
    s2 = np.stack([(M[b] ** 2).sum(axis=0) for b in blocks])
    n = np.array([len(b) for b in blocks], dtype=float)

    def sharpe(sel: tuple[int, ...]) -> np.ndarray:
        k = n[list(sel)].sum()
        mu = s1[list(sel)].sum(axis=0) / k
        var = s2[list(sel)].sum(axis=0) / k - mu ** 2
        return np.where(var > 1e-30, mu / np.sqrt(np.maximum(var, 1e-300)), 0.0)

    logits, degradations = [], []
    for comb in itertools.combinations(range(S), S // 2):
        rest = tuple(i for i in range(S) if i not in comb)
        is_sr, oos_sr = sharpe(comb), sharpe(rest)
        best = int(np.argmax(is_sr))
        rank = stats.rankdata(oos_sr)[best] / (N + 1)
        logits.append(math.log(rank / (1 - rank)))
        degradations.append((is_sr[best], oos_sr[best]))
    logits = np.array(logits)
    deg = np.array(degradations)
    slope = float(np.polyfit(deg[:, 0], deg[:, 1], 1)[0]) if len(deg) > 2 else float("nan")
    return {"pbo": float(np.mean(logits <= 0)), "n_combinations": len(logits), "median_logit": float(np.median(logits)),
            "is_oos_slope": slope, "mean_is_sr_best": float(deg[:, 0].mean()), "mean_oos_sr_best": float(deg[:, 1].mean())}
