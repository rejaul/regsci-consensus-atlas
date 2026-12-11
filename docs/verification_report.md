# Verification report — regsci-consensus-atlas

Data cutoff 2026-12-10. Stance labels: **silver** (claude-sonnet-5, prompt 2026-12-10.v1) on **all 6304 excerpts**; independent second coder claude-opus-4-6 on the 200-item evaluation sample.

## 1. Test gate
Local (Windows): **21 passed in 35.59s**
```
PASSED tests/test_brief_and_pipeline.py::test_split_sentences_protects_abbreviations
PASSED tests/test_brief_and_pipeline.py::test_brief_categories_and_themes
PASSED tests/test_brief_and_pipeline.py::test_audit_extraction
PASSED tests/test_brief_and_pipeline.py::test_reproduce_paper_demo
PASSED tests/test_conformal_coverage.py::test_split_conformal_empirical_coverage
PASSED tests/test_conformal_coverage.py::test_protocol_200_splits_meet_nominal[0.05]
PASSED tests/test_conformal_coverage.py::test_protocol_200_splits_meet_nominal[0.1]
PASSED tests/test_conformal_coverage.py::test_protocol_200_splits_meet_nominal[0.2]
PASSED tests/test_conformal_coverage.py::test_quantile_infinite_when_n_too_small
PASSED tests/test_conformal_coverage.py::test_sector_conditional_columns_and_gap
PASSED tests/test_conformal_coverage.py::test_naive_cumulative_reaches_mass
PASSED tests/test_ingestion_schemas.py::test_sample_gold_records_validate
PASSED tests/test_ingestion_schemas.py::test_bad_stance_and_barrier_rejected
PASSED tests/test_ingestion_schemas.py::test_raw_source_models
PASSED tests/test_ingestion_schemas.py::test_offline_demo_fixture
PASSED tests/test_ingestion_schemas.py::test_real_processed_excerpts_validate_if_present
PASSED tests/test_network_and_lag.py::test_path_graph_betweenness_deterministic
PASSED tests/test_network_and_lag.py::test_bootstrap_reproducible_and_bounds
PASSED tests/test_network_and_lag.py::test_assign_node_lineage
PASSED tests/test_network_and_lag.py::test_km_and_logrank_known_values
PASSED tests/test_network_and_lag.py::test_negative_lag_raises
```
Clean install on WSL (Ubuntu 24.04, Python 3.12.15, fresh venv; job e6d1cdd9), run on repo version 6d741e66, before the full-corpus relabelling:
- `python -m pip install -e ".[dev]"` succeeded, and `pip show regsci-consensus-atlas` reports 0.1.0.
- `pytest -q`: 21 passed.
- `python -m regsci_atlas.reproduce_paper` reproduced all 426 entries of `numbers.json` with **0 differences** from the Windows run; `--demo` also ran.
- Caveat: the out-of-tree import check in that script used a malformed path, so only the in-tree import was exercised.
- scikit-learn 1.10 warns that `LogisticRegression(C=)` will be removed in 1.14, so `pyproject.toml` now pins `scikit-learn<1.14`.

## 2. CLAUDE.md gates
| Gate | Status | Evidence |
|---|---|---|
| 1 Public data + offline parity | ✓ | Regulations.gov: 443 comments. Attachments: 229 files / 213 attachments, 211 with text (16 image-only files transcribed, 6 spreadsheets/slides parsed). Federal Register: 379 notices. OpenAlex: 827 works. Offline demo fixture present. |
| 2 Conformal, 3 α, 200 splits | ✓ (LLM labels) | Tables below. |
| 3 Network + KM/log-rank | ✓ | Modularity 0.025; lag p = 0.466 (reviewed links). |
| 4 Reproducible pipeline | ✓ | 0 unfilled manuscript placeholders; WSL reproduction byte-identical (see §1). |
| 5 Dashboard | ✓ | Streamlit AppTest: 3 tabs, 0 exceptions (previous round; dashboard code unchanged). |
| 6 Tests | ✓ | 21 passed in 35.59s |

### Conformal — primary coder (n_cal = 100, n_test = 100, 200 splits)
|   alpha |   mean_coverage |   p05_coverage |   mean_set_size | worst_group    |   worst_group_gap | gate_pass   |
|--------:|----------------:|---------------:|----------------:|:---------------|------------------:|:------------|
|   0.050 |           0.954 |          0.900 |           1.433 | CRO_Vendor     |             0.034 | True        |
|   0.100 |           0.907 |          0.830 |           1.096 | Industry_Trade |             0.049 | True        |
|   0.200 |           0.805 |          0.710 |           0.875 | Government     |             0.163 | True        |

Training pool: all coded excerpts from the 211 comments never drawn for annotation (1617 stance-bearing excerpts from 207 comments). Top-1 accuracy 0.88, macro-F1 0.83.
The α = 0.20 worst-group gap is for Government, with a mean of 6.5 test items per split (Table S1), so it is a small-cell estimate.

### Conformal — evaluated against independent coder 2 (n = 190)
|   alpha |   mean_coverage |   p05_coverage |   mean_set_size | worst_group    |   worst_group_gap | gate_pass   |
|--------:|----------------:|---------------:|----------------:|:---------------|------------------:|:------------|
|   0.050 |           0.957 |          0.915 |           1.417 | Industry_Trade |             0.025 | True        |
|   0.100 |           0.907 |          0.842 |           1.135 | Industry_Trade |             0.040 | True        |
|   0.200 |           0.807 |          0.705 |           0.882 | Government     |             0.162 | True        |

Inter-coder κ = **0.819** (raw agreement 0.89, n = 200).

### Lag — linkage sensitivity
| variant          | track   |   n |   events |   median_months |   median_lo |   median_hi |   logrank_chi2 |   logrank_p |
|:-----------------|:--------|----:|---------:|----------------:|------------:|------------:|---------------:|------------:|
| primary_reviewed | AI_ML   |   8 |        6 |          23.984 |       3.680 |      63.803 |          0.532 |       0.466 |
| primary_reviewed | NAMs    |  19 |       13 |          32.493 |      15.704 |      87.392 |          0.532 |       0.466 |
| direct_only      | AI_ML   |   8 |        4 |          57.955 |       3.680 |     inf     |          0.091 |       0.763 |
| direct_only      | NAMs    |  19 |       10 |          78.949 |      32.493 |     inf     |          0.091 |       0.763 |
| llm_unreviewed   | AI_ML   |   8 |        6 |          19.943 |       3.680 |      63.803 |          2.601 |       0.107 |
| llm_unreviewed   | NAMs    |  19 |       13 |          34.168 |      15.704 |     100.698 |          2.601 |       0.107 |

## 3. This round
| Item | Outcome |
|---|---|
| Install on a clean machine | **Done on WSL**, all steps passed (see §1). |
| Unread attachments | **Done.** 16 image-only files (scanned letters such as NFIB, Otsuka and Gritstone; screenshots; posters) were transcribed with `claude-sonnet-5` vision (201 OCR excerpts; transcripts in `data/processed/llm/ocr_transcripts.csv`). 5 spreadsheets and 1 slide deck were parsed directly. Remaining without text: 1 image with no text (FDA-2026-N-5347-0106) and 1 attachment on FDA-2023-N-0487-0020. |
| Short comments | **Fixed a coverage bias.** 44 comments under 150 characters (mostly one-line NAMs-docket statements) were dropped before; they now enter as whole-comment excerpts. Comments with no excerpt: 51 → 2. |
| Label the full corpus | **Done.** All 6304 excerpts are coded (was 1,059) with the same model, prompt and tool, via 6 parallel sub-agents, with no failures. Stance shares are now a census: support 12.2%, conditional 78.9%, concern 8.9%. |
| Effect on findings | Top barriers are now transparency/explainability (1990) and COU credibility (1975). The most critical cell is Government × Data governance (+0.35, n = 17); the strongest support is Government × Cross-agency harmonization (-0.82). Industry × NAMs validation stays strongly supportive (-0.62). Conformal gates still pass for both coders. |
| Expert check of links | **Open — needs a domain expert.** Agent review stands (7/27 changed); see the `review_*` columns. |
| Human gold labels / brief audit | **Open — need people.** |
