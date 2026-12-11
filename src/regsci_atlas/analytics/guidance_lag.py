"""Survival / Kaplan-Meier analysis of workshop-to-draft-guidance translation lag.

Unit: one FDA public workshop/meeting announced in the Federal Register.
Origin: workshop-notice publication date.  Event: publication of the first
later FDA draft-guidance availability notice judged topically linked to the
workshop.  Censoring: data cutoff.  Time scale: months (days / 30.4375).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import median_survival_times

DAYS_PER_MONTH = 30.4375


def months_between(start, end) -> float:
    return (pd.Timestamp(end) - pd.Timestamp(start)).days / DAYS_PER_MONTH


def build_lag_table(workshops: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """``workshops`` needs columns workshop_date, track and (nullable) guidance_date."""
    d = workshops.copy()
    has = d["guidance_date"].notna()
    d["event"] = has
    end = d["guidance_date"].where(has, cutoff)
    d["duration_months"] = [months_between(s, e) for s, e in zip(d["workshop_date"], end)]
    if (d["duration_months"] < 0).any():
        raise ValueError("guidance precedes workshop - linkage error")
    return d


def km_by_group(df: pd.DataFrame, group_col: str = "track", duration_col: str = "duration_months",
                event_col: str = "event") -> tuple[pd.DataFrame, dict]:
    summ, fitters = [], {}
    for g, d in df.groupby(group_col, sort=True):
        kmf = KaplanMeierFitter(label=str(g)).fit(d[duration_col], d[event_col])
        ci = median_survival_times(kmf.confidence_interval_)
        lo, hi = (float(ci.iloc[0, 0]), float(ci.iloc[0, 1])) if ci.shape[0] else (np.nan, np.nan)
        def s_at(t):
            return float(kmf.survival_function_at_times(t).iloc[0])
        summ.append({"group": g, "n": len(d), "events": int(d[event_col].sum()),
                     "censored": int((~d[event_col].astype(bool)).sum()),
                     "median_months": float(kmf.median_survival_time_), "median_lo": lo, "median_hi": hi,
                     "p_translated_12m": 1 - s_at(12), "p_translated_24m": 1 - s_at(24),
                     "p_translated_36m": 1 - s_at(36)})
        fitters[g] = kmf
    return pd.DataFrame(summ), fitters


def compare_tracks(df: pd.DataFrame, a: str = "AI_ML", b: str = "NAMs", group_col: str = "track",
                   duration_col: str = "duration_months", event_col: str = "event") -> dict:
    da, db = df[df[group_col] == a], df[df[group_col] == b]
    res = logrank_test(da[duration_col], db[duration_col], event_observed_A=da[event_col],
                       event_observed_B=db[event_col])
    return {"groups": f"{a} vs {b}", "n_a": len(da), "n_b": len(db),
            "test_statistic": float(res.test_statistic), "p_value": float(res.p_value), "df": 1}
