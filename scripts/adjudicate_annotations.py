"""Dual-rater agreement + adjudication for data/gold_eval/annotation_sheet.csv.

Workflow
--------
1. Two raters independently fill ``rater1_stance`` / ``rater2_stance`` (one of
   Support, Conditional_Revision, Concern_Opposition, No_Stance) using
   docs/annotation_codebook.md.  Barrier columns are optional (';'-joined codes).
2. ``python scripts/adjudicate_annotations.py`` reports Cohen's kappa (target
   >= 0.80, evaluation protocol section 1) and writes the disagreements to
   ``data/gold_eval/disagreements.csv``.
3. An adjudicator fills ``gold_stance`` for disagreements (agreements are
   copied automatically) and the script writes
   ``data/gold_eval/annotation_sheet_adjudicated.csv``.  ``reproduce_paper``
   then switches from silver to gold labels automatically.
4. ``--vs-silver`` additionally reports agreement of the gold labels with the
   LLM silver labels (the paper's silver-label validity check).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
GE = ROOT / "data" / "gold_eval"
LABELS = ["Support", "Conditional_Revision", "Concern_Opposition", "No_Stance"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=str(GE / "annotation_sheet.csv"))
    ap.add_argument("--vs-silver", action="store_true")
    a = ap.parse_args()
    s = pd.read_csv(a.sheet, encoding="utf-8-sig", dtype=str).fillna("")
    both = s[(s.rater1_stance.isin(LABELS)) & (s.rater2_stance.isin(LABELS))]
    if both.empty:
        print("No completed dual ratings yet.")
        return
    k = cohen_kappa_score(both.rater1_stance, both.rater2_stance, labels=LABELS)
    agree = (both.rater1_stance == both.rater2_stance).mean()
    print(f"items double-rated: {len(both)}/{len(s)}  raw agreement: {agree:.3f}  Cohen's kappa: {k:.3f}"
          f"  ({'meets' if k >= 0.80 else 'BELOW'} 0.80 target)")
    print(pd.DataFrame(confusion_matrix(both.rater1_stance, both.rater2_stance, labels=LABELS),
                       index=[f"r1:{x}" for x in LABELS], columns=[f"r2:{x}" for x in LABELS]))
    s.loc[(s.gold_stance == "") & (s.rater1_stance == s.rater2_stance) & s.rater1_stance.isin(LABELS),
          "gold_stance"] = s.rater1_stance
    dis = s.loc[both.index[both.rater1_stance != both.rater2_stance]]
    dis.to_csv(GE / "disagreements.csv", index=False, encoding="utf-8-sig")
    print(f"disagreements: {len(dis)} -> {GE / 'disagreements.csv'}")
    done = s[s.gold_stance.isin(LABELS)]
    s.to_csv(GE / "annotation_sheet_adjudicated.csv", index=False, encoding="utf-8-sig")
    print(f"adjudicated gold labels: {len(done)}/{len(s)} -> annotation_sheet_adjudicated.csv")
    if a.vs_silver:
        key = pd.read_csv(ROOT / "data/processed/llm/annotation_sample_silver_key.csv")
        m = done.merge(key, on="excerpt_id")
        if len(m):
            print(f"gold vs LLM silver: agreement {(m.gold_stance == m.silver_stance).mean():.3f}, "
                  f"kappa {cohen_kappa_score(m.gold_stance, m.silver_stance, labels=LABELS):.3f} (n={len(m)})")


if __name__ == "__main__":
    main()
