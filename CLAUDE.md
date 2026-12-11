# Project: regsci-consensus-atlas (FDA NCTR/CDER Collaborative Regulatory Science)

## Mission
Build a reproducible regulatory-science intelligence pipeline, interactive dashboard, and submission-ready manuscript quantifying cross-agency (FDA Centers: NCTR, CDER, CDRH, CBER; NIH/ICCVAM; EMA; ICH) and stakeholder convergence on AI/ML and New Approach Methodologies (NAMs).

## Strategic Context
Part of a unified 5-repository FDA Regulatory Science portfolio alongside `rejaul/vetsignal`, `rejaul/meddev-el`, `pharmtox-km-copilot`, and `stfig-review-studio`. Directly aligned with FDA CDER/NCTR collaborative regulatory-science workshops (e.g., GSRS, AI4TOX, SafetAI).

## Non-Negotiable Engineering & Scientific Gates
1. **100% Public Data + Offline Parity**: Use Regulations.gov API v4 (`FDA-2023-N-0743`, `FDA-2023-N-0487`, `FDA-2024-D-4689`, `FDA-2026-N-5347`), Federal Register API, and OpenAlex API. Always support offline execution from `data/gold_eval/` and cached `data/processed/` fixtures so `pytest -q` and the dashboard run without API keys.
2. **Finite-Sample Statistical Rigor**: Implement split-conformal prediction sets $C_\alpha(x)$ over stakeholder stance classifications (`Support`, `Conditional_Revision`, `Concern_Opposition`) at $\alpha \in \{0.05, 0.10, 0.20\}$. Verify empirical coverage $\ge 1 - \alpha$ across 200 calibration/test resamples and report sector-stratified conditional coverage gaps.
3. **Network & Survival Analytics**:
   - Compute bipartite stakeholder-topic metrics and FDA-Center/international bridging centrality with 1,000 bootstrap edge resamples.
   - Model workshop-to-draft-guidance translation lag using Kaplan-Meier curves and log-rank tests comparing AI/ML vs. NAMs tracks.
4. **Reproducible Paper Pipeline**: Running `python -m regsci_atlas.reproduce_paper` must regenerate every table (CSV/LaTeX) and 300-DPI vector figure (SVG/PDF) in `manuscript/tables/` and `manuscript/figures/`.
5. **Interactive Dashboard (`src/regsci_atlas/app/dashboard.py`)**:
   - Tab 1: Cross-Agency Collaboration Network (interactive Plotly/NetworkX graph filtered by Center & topic).
   - Tab 2: Stakeholder Friction & Conformal Stance Heatmap across FDA AI/ML & NAMs dockets.
   - Tab 3: Workshop Agenda/Transcript Insight Extractor exporting Markdown/DOCX executive briefs.
6. **Automated Test Gate**: `pytest -q` must pass 100% including schema checks, conformal coverage bounds, and deterministic network metrics.
