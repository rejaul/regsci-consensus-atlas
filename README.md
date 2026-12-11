# `regsci-consensus-atlas`

Computational regulatory-science intelligence platform that quantifies how FDA Centers, other agencies (NIH/ICCVAM, EPA, EMA) and stakeholder sectors converge on AI/ML and New Approach Methodologies (NAMs). Inputs are public workshops and dockets; there are three components:

- docket-comment stance analytics with split-conformal uncertainty;
- a cross-agency co-authorship network;
- workshop-to-guidance lag modelling.

## Quick start (offline: everything below runs without keys or network)
```bash
pip install -e ".[dev]"                           # or: set PYTHONPATH=src
python -m regsci_atlas.reproduce_paper            # all tables, figures, numbers.json, paper1_draft.md
pytest -q                                         # 21 tests
streamlit run src/regsci_atlas/app/dashboard.py   # 3-tab atlas
python -m regsci_atlas.reproduce_paper --demo     # synthetic fixture only (no data needed)
```

## Full rebuild from the public sources
```bash
set REGGOV_API_KEY=...      # free api.data.gov key (1,000 req/h)
set OPENALEX_API_KEY=...    # OpenAlex key
python scripts/fetch_project1_data.py             # Regulations.gov + Federal Register + OpenAlex
# downloads.regulations.gov may refuse automated clients; if attachments are missing:
#   powershell -ExecutionPolicy Bypass -File scripts/download_attachments.ps1   (uses scripts/attachment_manifest.csv)
python scripts/build_corpus.py --attachments-dir <folder>/regsci_attachments
python -m regsci_atlas.reproduce_paper
```
Text recovered from image-only attachments (vision-model transcripts) and from spreadsheets/slides lives in `data/raw/ocr/<comment>__<attachment>.txt`; `corpus.py` appends it after each comment's own text, so excerpt IDs stay stable. `build_corpus.py` reads the cached LLM outputs in `data/processed/llm/` (model id and prompt version are recorded there). The prompts live in `src/regsci_atlas/llm_prompts.py`.

## Gold-standard annotation (required before submission)
1. Two raters code `data/gold_eval/annotation_sheet.csv` independently, following `docs/annotation_codebook.md`.
2. Run `python scripts/adjudicate_annotations.py --vs-silver`. It reports Cohen's κ (target ≥ 0.80) and writes `disagreements.csv`.
3. Adjudicate the disagreements into `gold_stance`, then rerun step 2.
4. Run `python -m regsci_atlas.reproduce_paper`. Every table, figure and manuscript number switches to `label_source = gold`.

## Layout
| Path | Content |
|---|---|
| `src/regsci_atlas/schemas.py` | Pydantic models for raw API payloads and processed records |
| `src/regsci_atlas/corpus.py` | comment text extraction (inline + PDF/DOCX attachments), excerpt segmentation |
| `src/regsci_atlas/analytics/stance_conformal.py` | split-conformal (LAC) sets, 200-split resampling, sector-conditional audit, baselines |
| `src/regsci_atlas/analytics/collab_network.py` | actor mapping from OpenAlex lineage, weighted betweenness, Louvain, paper-level bootstrap |
| `src/regsci_atlas/analytics/guidance_lag.py` | Kaplan–Meier medians and two-sided log-rank test |
| `src/regsci_atlas/synthesis/meeting_brief_gen.py` | workshop/docket brief extractor → Markdown/DOCX; precision/recall audit |
| `src/regsci_atlas/app/dashboard.py` | Streamlit: network · friction & conformal stance · brief extractor |
| `src/regsci_atlas/reproduce_paper.py` | single-command reproduction (CSV + LaTeX tables, 300-dpi SVG/PDF figures, manuscript render) |
| `manuscript/paper1_template.md` → `paper1_draft.md` | manuscript; every statistic is a placeholder filled from `tables/numbers.json` |
| `docs/verification_report.md` | what was run, what passed, deviations, open items |

## Data and privacy
Docket comments are public records from Regulations.gov. Raw downloads (`data/raw/`) are not
redistributed; `scripts/fetch_project1_data.py` and `scripts/download_attachments.ps1` re-fetch them.
E-mail addresses that commenters wrote into their submissions are replaced with `[email redacted]`
in all shipped excerpts (`regsci_atlas.corpus.redact_emails`).

## Author
Rejaul Karim, Independent Researcher (karimrej@msu.edu)

## Citation
If you use this software, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

## License
MIT. See [`LICENSE`](LICENSE). Copyright (c) 2026 Rejaul Karim.
