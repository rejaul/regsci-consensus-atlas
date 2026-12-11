# Gold-Standard Evaluation Protocol — `regsci-consensus-atlas`

## 1. Gold Annotation Dataset (`data/gold_eval/`)
- Stratified sample of $N = 200$ docket comment excerpts across `FDA-2023-N-0743`, `FDA-2023-N-0487`, `FDA-2024-D-4689`, and `FDA-2026-N-5347`.
- Balanced across stakeholder sectors (`Industry_Trade`, `Academia`, `NGO_Patient`, `CRO_Vendor`) and technical themes (`COU_Credibility`, `Lifecycle_Model_Drift`, `Data_Governance`, `NAMs_IVIVE_Validation`, `Cross_Agency_Harmonization`).
- Dual-rater adjudication on 3-class regulatory stance (`Support`, `Conditional_Revision`, `Concern_Opposition`), target Cohen's $\kappa \ge 0.80$.
- Partition into Calibration ($n_{cal} = 100$) and Held-Out Test ($n_{test} = 100$).

## 2. Finite-Sample Conformal Risk Control Verification
- Nonconformity score: $s(x, y) = 1 - \hat{p}(y \mid x)$.
- Evaluate nominal levels $\alpha \in \{0.05, 0.10, 0.20\}$ across 200 random calibration/test splits.
- **Primary Gate**: Mean empirical coverage $\ge 1 - \alpha$; report mean prediction set size (efficiency) and worst-sector conditional coverage gap.

## 3. Network & Survival Validation
- **Cross-Agency Bridging**: 1,000 bootstrap edge resamples on FDA Center (NCTR, CDER, CDRH, CBER) – NIH/ICCVAM – EMA – ICH co-authorship graph to compute 95% CIs on betweenness centrality and Louvain modularity.
- **Workshop-to-Guidance Lag**: Kaplan-Meier median transition times (months from first Federal Register workshop notice to draft guidance release) compared via two-sided log-rank test (AI/ML vs. NAMs).

## 4. Workshop Brief Extraction Audit
- On 15 public FDA/GSRS workshop summaries, measure precision and recall of extracted consensus items and open scientific gaps against expert checklists.
