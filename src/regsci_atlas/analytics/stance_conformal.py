"""Split-conformal prediction sets for regulatory docket stance classification.

Score: LAC / "least ambiguous classifier" nonconformity s(x, y) = 1 - p(y|x).
For a calibration set of size n the finite-sample quantile is the
ceil((n+1)(1-alpha))-th smallest score; marginal coverage of the resulting
set C_alpha(x) = {y : 1 - p(y|x) <= q_hat} is >= 1 - alpha whenever the
calibration and test points are exchangeable (Vovk et al. 2005; Angelopoulos
& Bates 2023).  When ceil((n+1)(1-alpha)) > n the quantile is +inf and the set
is the full label space.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

ALPHAS = (0.05, 0.10, 0.20)


def calibrate_quantile(cal_probs: np.ndarray, cal_labels: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample split-conformal quantile q_hat on the calibration set."""
    cal_probs = np.asarray(cal_probs, dtype=float)
    cal_labels = np.asarray(cal_labels, dtype=int)
    n = len(cal_labels)
    scores = 1.0 - cal_probs[np.arange(n), cal_labels]
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


def predict_sets(test_probs: np.ndarray, q_hat: float) -> list[list[int]]:
    """Conformal prediction-set label indices for each test row."""
    return [np.where(1.0 - row <= q_hat + 1e-12)[0].tolist() for row in np.asarray(test_probs)]


def naive_cumulative_sets(test_probs: np.ndarray, alpha: float) -> list[list[int]]:
    """Uncalibrated baseline: add labels in descending p until mass >= 1-alpha."""
    out = []
    for row in np.asarray(test_probs):
        order = np.argsort(-row)
        cum = np.cumsum(row[order])
        k = int(np.searchsorted(cum, 1 - alpha - 1e-12) + 1)
        out.append(order[:k].tolist())
    return out


def _set_metrics(sets: list[list[int]], labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    covered = np.array([y in s for y, s in zip(labels, sets)])
    size = np.array([len(s) for s in sets])
    return covered, size


def resampled_coverage(probs: np.ndarray, labels: np.ndarray, groups: np.ndarray | None = None,
                       alphas=ALPHAS, n_splits: int = 200, n_cal: int | None = None,
                       seed: int = 2026) -> pd.DataFrame:
    """Repeat random calibration/test partitions and record per-split metrics.

    Returns one row per (split, alpha, method) with marginal coverage, mean
    set size, singleton/empty rates and, when ``groups`` is supplied, the
    per-group coverage in columns ``cov[<group>]``.
    """
    probs = np.asarray(probs, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n = len(labels)
    n_cal = n_cal or n // 2
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups) if groups is not None else None
    glevels = sorted(set(groups)) if groups is not None else []
    rows = []
    for b in range(n_splits):
        perm = rng.permutation(n)
        cal, test = perm[:n_cal], perm[n_cal:]
        for a in alphas:
            q = calibrate_quantile(probs[cal], labels[cal], a)
            candidates = {
                "split_conformal": predict_sets(probs[test], q),
                "naive_cumulative": naive_cumulative_sets(probs[test], a),
                "top1": [[int(np.argmax(r))] for r in probs[test]],
            }
            for m, sets in candidates.items():
                cov, size = _set_metrics(sets, labels[test])
                row = {"split": b, "alpha": a, "method": m, "q_hat": q if m == "split_conformal" else np.nan,
                       "coverage": cov.mean(), "set_size": size.mean(),
                       "singleton_rate": (size == 1).mean(), "empty_rate": (size == 0).mean()}
                for g in glevels:
                    mask = groups[test] == g
                    row[f"cov[{g}]"] = cov[mask].mean() if mask.any() else np.nan
                    row[f"n[{g}]"] = int(mask.sum())
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_coverage(res: pd.DataFrame, min_group_n: int = 5) -> pd.DataFrame:
    """Aggregate ``resampled_coverage`` output into the paper's Table 2.

    worst_group_gap = (1 - alpha) - min over groups of mean conditional
    coverage, restricted to groups with mean test count >= ``min_group_n``.
    Positive values = under-coverage in the worst sector.
    """
    gcols = [c for c in res.columns if c.startswith("cov[")]
    out = []
    for (a, m), d in res.groupby(["alpha", "method"], sort=True):
        row = {"alpha": a, "nominal": 1 - a, "method": m, "n_splits": len(d),
               "mean_coverage": d.coverage.mean(), "sd_coverage": d.coverage.std(ddof=1),
               "p05_coverage": d.coverage.quantile(0.05), "mean_set_size": d.set_size.mean(),
               "singleton_rate": d.singleton_rate.mean(), "empty_rate": d.empty_rate.mean(),
               "gate_pass": bool(d.coverage.mean() >= 1 - a)}
        worst, worst_g = np.inf, None
        for c in gcols:
            g = c[4:-1]
            if d[f"n[{g}]"].mean() >= min_group_n:
                v = d[c].mean()
                if v < worst:
                    worst, worst_g = v, g
        row["worst_group"] = worst_g
        row["worst_group_coverage"] = worst if worst_g else np.nan
        row["worst_group_gap"] = (1 - a) - worst if worst_g else np.nan
        out.append(row)
    return pd.DataFrame(out)


def sector_conditional_table(res: pd.DataFrame, method: str = "split_conformal") -> pd.DataFrame:
    gcols = [c for c in res.columns if c.startswith("cov[")]
    d = res[res.method == method]
    rows = []
    for a, da in d.groupby("alpha"):
        for c in gcols:
            g = c[4:-1]
            rows.append({"alpha": a, "sector": g, "mean_test_n": da[f"n[{g}]"].mean(),
                         "mean_coverage": da[c].mean(), "gap": (1 - a) - da[c].mean()})
    return pd.DataFrame(rows)


# ------------------------- base stance classifier --------------------------- #
def train_stance_classifier(texts, labels, seed: int = 0):
    """TF-IDF (word 1-2 grams) + class-balanced multinomial logistic regression."""
    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, strip_accents="unicode"),
        LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=seed),
    )
    clf.fit(list(texts), np.asarray(labels, dtype=int))
    return clf


def macro_f1(labels, probs) -> float:
    return float(f1_score(np.asarray(labels), np.argmax(np.asarray(probs), axis=1), average="macro"))
