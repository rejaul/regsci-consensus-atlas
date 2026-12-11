# Claude Science Sequential Execution Prompts — Project 1 (`regsci-consensus-atlas`)

Run these 3 prompts sequentially inside Claude Science after uploading/unzipping this workspace.

---
## Prompt 1 — Scaffold, Data Fetcher & Offline Fixtures
> Read `CLAUDE.md` and `docs/evaluation_protocol.md`. Verify the package layout, complete `scripts/fetch_project1_data.py` with clean rate-limiting and an `--offline-demo` mode that synthesizes a realistic 200-record cached dataset in `data/processed/` mirroring the exact Regulations.gov, Federal Register, and OpenAlex schemas. Implement Pydantic models in `src/regsci_atlas/schemas.py` and make `tests/test_ingestion_schemas.py` pass via `pytest -q`.

---
## Prompt 2 — Core Statistical Engine, Conformal Calibration & Reproducibility CLI
> Implement:
> 1. `src/regsci_atlas/analytics/collab_network.py` (cross-agency co-authorship & bridging centrality with 1,000 bootstrap edge resamples).
> 2. `src/regsci_atlas/analytics/stance_conformal.py` (split-conformal prediction sets $C_\alpha(x)$ at $\alpha \in \{0.05, 0.10, 0.20\}$ with 200 random cal/test splits and sector-conditional coverage audit).
> 3. `src/regsci_atlas/analytics/guidance_lag.py` (Kaplan-Meier median translation lag + log-rank test comparing AI/ML vs. NAMs workshop-to-guidance timelines).
> 4. `src/regsci_atlas/reproduce_paper.py` CLI to export all tables (CSV + LaTeX) into `manuscript/tables/` and 300-DPI vector figures into `manuscript/figures/`.
> Ensure all unit tests in `tests/` pass 100%.

---
## Prompt 3 — Interactive Dashboard, Workshop Brief Generator & Full Manuscript Draft
> Implement `src/regsci_atlas/synthesis/meeting_brief_gen.py` (structured workshop consensus & scientific gap extractor with DOCX/Markdown export) and the multi-tab Streamlit dashboard in `src/regsci_atlas/app/dashboard.py`. Then draft the complete manuscript in `manuscript/paper1_draft.md` following `manuscript/paper1_outline.md`, programmatically reading exact numbers from `manuscript/tables/` so zero statistics are hand-typed. Re-run `pytest -q` and provide a final verification report.
