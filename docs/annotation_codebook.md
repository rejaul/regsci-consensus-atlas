# Annotation codebook — docket stance (gold standard)

Sheet: `data/gold_eval/annotation_sheet.csv` (200 items, one excerpt per comment, shuffled).
Raters work **independently** and must not consult the LLM silver labels
(`data/processed/llm/annotation_sample_silver_key.csv`) until adjudication is complete.

## Stance (column `raterN_stance`, exactly one)
| Code | Apply when the excerpt… |
|---|---|
| `Support` | endorses the FDA proposal/approach (or a specific element) as written, praises it, or urges finalisation/expansion, **without** making the endorsement contingent on changes. |
| `Conditional_Revision` | accepts the overall direction but requests clarification, modification, examples, added detail, or conditions ("we support X, provided…", "FDA should clarify…", "we recommend FDA revise…"). |
| `Concern_Opposition` | objects to the approach or an element of it, warns of harm/burden/infeasibility, or argues FDA should not proceed, **without** endorsing the direction. |
| `No_Stance` | descriptive, background, biographical, boilerplate, or off-topic text with no evaluative position. |

Decision rules: judge only the excerpt shown, not the commenter's likely overall view.
A recommendation phrased as "FDA should also…" without objection is `Conditional_Revision`.
Mixed praise + objection where the objection dominates → `Concern_Opposition`.

## Barrier themes (column `raterN_barriers`, optional, `;`-joined)
`COU_Credibility`, `Lifecycle_Model_Drift`, `Data_Governance`, `NAMs_IVIVE_Validation`,
`Cross_Agency_Harmonization`, `Transparency_Explainability`, `Resource_Burden` —
definitions identical to `src/regsci_atlas/llm_prompts.py::STANCE_CODEBOOK`.

## Procedure
1. Calibration round: both raters code items 1–20, discuss, refine notes (do not change codes after discussion — record them as the first-round codes).
2. Code all 200 items independently.
3. `python scripts/adjudicate_annotations.py` → Cohen's κ (target ≥ 0.80) and `disagreements.csv`.
4. A third person (or both raters jointly) adjudicates disagreements into `gold_stance`; rerun the script.
5. `python -m regsci_atlas.reproduce_paper` — tables switch to `label_source = gold`.

Items adjudicated `No_Stance` are dropped from the conformal analysis (the evaluation
set then contains < 200 items; this is reported automatically).
