# Quantifying Cross-Agency Convergence in AI/ML and New Approach Methodologies: A Conformal Evidence Synthesis and Workshop Intelligence Framework for Regulatory Science

*Target venue: Regulatory Toxicology and Pharmacology (alternative: Clinical Pharmacology & Therapeutics)*

> **Status of this draft.** All statistics below are rendered automatically from `manuscript/tables/numbers.json` by `python -m regsci_atlas.reproduce_paper` (data cutoff {{cutoff}}). Stance labels are currently **{{label_source}}** labels — provisional annotations produced by an LLM ({{label_model}}, codebook {{prompt_version}}). Before submission they must be replaced by the dual-rater adjudicated gold standard (`data/gold_eval/annotation_sheet.csv`); the pipeline then regenerates every table, figure and number in this text.

## Abstract

**Background.** FDA is building regulatory expectations for artificial intelligence/machine learning (AI/ML) and for new approach methodologies (NAMs) at the same time, through discussion papers, draft guidance, workshops and rulemaking. It is unclear where stakeholders converge or diverge, how FDA Centers connect scientifically with other agencies, and how quickly public engagement turns into guidance.
**Methods.** We assembled a public corpus of {{n_comments}} comments on four FDA dockets (three AI/ML, one nonclinical-testing/NAMs), {{n_openalex_analysed}} FDA-affiliated AI/ML and NAMs publications from OpenAlex, and {{n_events_classified}} Federal Register engagement notices. Comments were segmented into {{n_excerpts}} excerpts. All {{n_coded}} excerpts were coded for stance and barrier themes, and a text classifier with split-conformal prediction sets was evaluated on {{n_eval_excerpts}} held-out excerpts over {{n_splits}} random calibration/test splits. Collaboration was modelled as an actor co-authorship graph with {{n_boot}} bootstrap resamples, and translation lag from engagement event to linked draft guidance with Kaplan–Meier estimation.
**Results.** Of coded stance-bearing excerpts, {{pct_Conditional_Revision}}% requested conditional revision, {{pct_Support}}% supported and {{pct_Concern_Opposition}}% expressed concern. Stance differed sharply by docket: on the NAMs terminology docket, {{stance_FDA_2026_N_5347_Support}}% of stance-bearing excerpts were supportive, against {{stance_FDA_2024_D_4689_Support}}% on the 2025 AI draft guidance. Conformal sets met nominal coverage at all three levels (mean coverage {{cov_split_conformal_a05}}, {{cov_split_conformal_a10}} and {{cov_split_conformal_a20}} at α = 0.05, 0.10, 0.20) with mean set sizes of {{size_split_conformal_a05}}, {{size_split_conformal_a10}} and {{size_split_conformal_a20}}. Worst-sector conditional coverage fell short of nominal by {{worstgap_split_conformal_a05}}, {{worstgap_split_conformal_a10}} and {{worstgap_split_conformal_a20}} at the three levels. Within the co-authorship network, US academia was the dominant broker (weighted betweenness {{btw_Academia_US}}, 95% CI {{btwlo_Academia_US}}–{{btwhi_Academia_US}}). EMA or other international regulators co-authored only {{share_FDA_CDER_EMA_IntlRegulator}}% of CDER, {{share_FDA_NCTR_EMA_IntlRegulator}}% of NCTR and {{share_FDA_CDRH_EMA_IntlRegulator}}% of CDRH works. Median engagement-to-guidance lag was {{lag_median_AI_ML}} months for AI/ML (n = {{lag_n_AI_ML}}) and {{lag_median_NAMs}} months for NAMs (n = {{lag_n_NAMs}}); log-rank p = {{logrank_p}}.
**Conclusions.** Public comment on FDA's AI framework is mostly "yes, with revisions", and the most critical positions concern data governance and context-of-use credibility. Comment on NAMs terminology is largely supportive. FDA's AI/NAMs science connects to regulators abroad mainly indirectly, through academic co-authors. The open pipeline, conformal audit and dashboard provide a reusable template for planning cross-Center workshops.

## 1. Introduction

FDA's regulatory-science agenda now runs two technology tracks in parallel. On the AI/ML track, the agency moved from 2023 discussion papers on AI in drug development (docket FDA-2023-N-0743) and drug manufacturing (FDA-2023-N-0487) to a 2025 draft guidance proposing a risk-based, context-of-use (COU) credibility framework for AI used to support regulatory decisions (FDA-2024-D-4689). On the NAMs track, efforts to qualify in vitro, in silico and microphysiological methods culminated in 2026 rulemaking on nonclinical testing terminology (FDA-2026-N-5347). Both tracks depend on agreement across FDA Centers (CDER, CBER, CDRH, NCTR), with partner agencies (NIH/NIEHS–NTP, which hosts the ICCVAM secretariat; EPA) and with international regulators (EMA, ICH members).

Workshop and docket evidence is usually synthesised qualitatively. We ask three quantitative questions:

- **RQ1:** Where do stakeholder sectors converge or diverge across the two tracks, and on which technical barriers?
- **RQ2:** Can automated stance coding be given a finite-sample guarantee that is audited by sector?
- **RQ3:** How are FDA Centers positioned in the cross-agency scientific network, and how long does public engagement take to reach draft guidance?

## 2. Data sources and corpus architecture

**Regulations.gov (API v4).** We retrieved all {{n_comments}} public comments posted to the four dockets: FDA-2023-N-0743 (n = {{comments_FDA_2023_N_0743}}), FDA-2023-N-0487 (n = {{comments_FDA_2023_N_0487}}), FDA-2024-D-4689 (n = {{comments_FDA_2024_D_4689}}) and FDA-2026-N-5347 (n = {{comments_FDA_2026_N_5347}}). The retrieval included detail records and {{n_attachment_files}} attachment files ({{n_attachments}} distinct attachments). Text came from the PDF text layer or DOCX where available. Spreadsheets and slides ({{n_attachment_files_tabular}} files) were parsed directly, and {{n_attachment_files_ocr}} image-only files (scanned letters, screenshots) were transcribed verbatim with a vision-language model; the transcripts are released for checking. {{n_attachments_text}} of {{n_attachments}} attachments yielded text, and {{n_comments_no_text}} comments yielded no analysable text. Text was segmented into paragraph-level excerpts of at least 150 characters, after removing boilerplate, address blocks and table-like fragments, giving {{n_excerpts}} excerpts from {{n_comments_with_excerpts}} comments (Table 1). Comments too short to yield such an excerpt (e.g. one-line statements of support) contributed their whole text as a single excerpt (n = {{n_excerpts_short}}), so that brief comments are not excluded.

**Sector coding.** Submitter sector came from the Regulations.gov category field. Unambiguous categories were mapped by rule (n = {{sector_rule_coded}}); otherwise an LLM coded sector from category, title and the opening text (n = {{sector_llm_coded}}). Individuals ({{sector_pct_Individual}}%) and industry/trade ({{sector_pct_Industry_Trade}}%) dominated submissions, followed by CRO/technology vendors ({{sector_pct_CRO_Vendor}}%), government ({{sector_pct_Government}}%) and academia ({{sector_pct_Academia}}%).

**Federal Register.** We harvested {{n_fr_topic_notices}} FDA notices matching AI/ML or NAMs topic terms since 2012, plus all FDA workshop/meeting notices since 2016 ({{n_fr_workshop_notices}}) and all draft-guidance availability notices since 2012 ({{n_fr_draft_guidance_notices_2012}}). {{n_events_classified}} candidate engagement notices and {{n_guidance_classified}} keyword-prefiltered draft guidances were classified as AI/ML, NAMs or neither under a written codebook (`llm_prompts.TRACK_GUIDE`). This identified {{n_guidance_ai}} AI/ML and {{n_guidance_nams}} NAMs draft guidances.

**OpenAlex.** We retrieved {{n_openalex_records}} records ({{n_openalex_unique}} unique works, {{n_openalex_analysed}} after excluding editorials and datasets) with at least one author whose institution lineage includes FDA, published 2018–2026 and matching AI/ML or NAMs title/abstract queries. Each authorship institution was mapped to an actor node (FDA NCTR, CDER, CDRH, CBER, other FDA units, NIH/NIEHS–NTP, other NIH, EPA, EMA, other regulators, academia, industry and others). OpenAlex attaches the generic FDA parent record alongside specific Centers, so that record was dropped whenever a specific FDA unit was present.

## 3. Methods

### 3.1 Stance and barrier coding

Excerpts were coded into Support, Conditional_Revision or Concern_Opposition (plus No_Stance for non-evaluative text), with up to seven barrier themes (`docs/annotation_codebook.md`). The evaluation sample comprised {{n_eval_excerpts}} excerpts, one stance-bearing excerpt from each of {{n_eval_excerpts}} distinct comments, stratified by docket. It was drawn from {{n_annotation_comments_drawn}} sampled comments, of which {{n_annotation_stance_found}} contained a stance-bearing excerpt within three random draws. Every excerpt in the corpus was coded. The classifier's training pool comprises all excerpts from the {{n_train_pool_comments}} comments never drawn for annotation, so that no commenter contributes to both training and evaluation. In this draft, all codes are LLM silver labels ({{label_model}}). As an inter-coder robustness check, a second, independent LLM ({{coder2_model}}) coded the same {{intercoder_n}} evaluation items with the identical codebook, without access to the first labels. The identical sample is exported for independent human dual-rater annotation (target Cohen's κ ≥ 0.80) and adjudication.

### 3.2 Conformalized stance classification

The base classifier is TF-IDF (word 1–2-grams) with class-balanced multinomial logistic regression, trained on the {{n_train_excerpts}} stance-bearing excerpts (from {{n_train_comments}} comments) of the training pool ({{n_train_pool_comments}} comments). On the evaluation set it reached top-1 accuracy {{top1_accuracy}} and macro-F1 {{macro_f1}}. We used split-conformal prediction with the least-ambiguous-set score s(x, y) = 1 − p̂(y | x) (Sadinle et al., 2019). The finite-sample quantile q̂ is the ⌈(n_cal + 1)(1 − α)⌉-th smallest calibration score, and C_α(x) = {y : s(x, y) ≤ q̂}; exchangeability guarantees marginal coverage ≥ 1 − α (Vovk et al., 2005; Angelopoulos & Bates, 2023). We repeated random partitions into n_cal = {{n_cal}} and n_test = {{n_test}} {{n_splits}} times at α ∈ {0.05, 0.10, 0.20}. We report mean coverage (the protocol gate: mean ≥ 1 − α), the 5th-percentile split coverage, mean set size, and the worst sector's conditional-coverage gap among sectors with a mean of at least five test items. Baselines are the uncalibrated top-1 classifier and an uncalibrated cumulative-probability set (labels added until p̂ mass ≥ 1 − α).

### 3.3 Stakeholder friction

For each sector × barrier cell we computed a net friction index: the share of stance-bearing excerpts coded Concern_Opposition minus the share coded Support, ranging from −1 (uniform support) to +1 (uniform concern). Conditional_Revision is treated as neutral because it dominated every AI-docket sector. Cells with fewer than five excerpts are suppressed.

### 3.4 Cross-agency collaboration network

Each work contributes a clique over its distinct actors; edge weight is the number of co-authored works. We computed weighted betweenness centrality with distance = 1/weight (Brandes, 2001), weighted degree (strength), and Louvain modularity (Blondel et al., 2008). Uncertainty comes from {{n_boot}} bootstrap resamples of works (paper-level edge-set resampling, which respects within-paper dependence). For each FDA unit we also report the share of its works that involve each partner class.

### 3.5 Engagement-to-guidance lag

A unit is an FDA public engagement event announced in the Federal Register (workshop, public meeting, discussion paper/request for comment, or advisory committee meeting with a public docket), classified AI/ML or NAMs. Repeat notices of the same title within 180 days were collapsed. An LLM linkage step (`llm_prompts.link_prompt`) first proposed candidate links from same-track draft guidances. A second-pass review then checked every event against all {{n_fr_draft_guidance_notices_2012}} FDA draft-guidance notices since 2012, regardless of track. It coded links as *direct* (the guidance's principal subject is the event topic) or *plausible* (the guidance substantively applies it), and changed {{n_links_changed}} of {{lag_n_AI_ML}} + {{lag_n_NAMs}} first links. The event is publication of the earliest direct or plausible guidance. Sensitivity analyses use direct links only and the unreviewed LLM links. Units without a linked guidance were censored at {{cutoff}}. We estimated Kaplan–Meier curves (Kaplan & Meier, 1958) and compared tracks with a two-sided log-rank test (Mantel, 1966) using lifelines (Davidson-Pilon, 2019).

### 3.6 Software

`regsci-consensus-atlas` (Python) implements ingestion with Pydantic schemas, the analytics modules, a single-command reproduction CLI that exports CSV/LaTeX tables and 300-dpi SVG/PDF figures, a deterministic workshop-brief extractor (Markdown/DOCX export), and a three-tab Streamlit dashboard. An automated test suite covers schemas, conformal coverage bounds, deterministic network metrics and the survival utilities.

## 4. Results

### 4.1 Corpus and stance landscape (Table 1)

The corpus comprised {{n_comments}} comments and {{n_excerpts}} excerpts, of which {{n_coded}} were coded and {{n_stance_bearing}} were stance-bearing. The three AI dockets were dominated by conditional revision: {{stance_FDA_2023_N_0743_Conditional_Revision}}% (AI in development), {{stance_FDA_2023_N_0487_Conditional_Revision}}% (AI in manufacturing) and {{stance_FDA_2024_D_4689_Conditional_Revision}}% (2025 draft guidance), with concern at {{stance_FDA_2023_N_0743_Concern_Opposition}}%, {{stance_FDA_2023_N_0487_Concern_Opposition}}% and {{stance_FDA_2024_D_4689_Concern_Opposition}}%. The NAMs terminology docket was predominantly supportive ({{stance_FDA_2026_N_5347_Support}}% support, {{stance_FDA_2026_N_5347_Concern_Opposition}}% concern). By sector, individuals ({{stance_Individual_Support}}% support, n = {{stance_n_Individual}}) and government commenters ({{stance_Government_Support}}%, n = {{stance_n_Government}}) were the most supportive. Professional societies ({{stance_Professional_Society_Conditional_Revision}}% conditional, n = {{stance_n_Professional_Society}}) and academia ({{stance_Academia_Conditional_Revision}}% conditional, {{stance_Academia_Concern_Opposition}}% concern, n = {{stance_n_Academia}}) mostly sought revision.

### 4.2 Barrier-specific friction (Figure 2)

Transparency/explainability ({{barrier_n_Transparency_Explainability}} stance-bearing excerpt-theme pairs) and context-of-use credibility ({{barrier_n_COU_Credibility}}) were the most frequently coded barriers, followed by data governance ({{barrier_n_Data_Governance}}). The highest friction among cells with n ≥ 10 was {{max_friction_sector}} × {{max_friction_barrier}} (index {{max_friction_value}}, n = {{max_friction_n}}), and academia was also net-critical on COU credibility ({{fric_Academia_COU_Credibility}}). Industry/trade friction was close to neutral on COU credibility ({{fric_Industry_Trade_COU_Credibility}}), lifecycle/model drift ({{fric_Industry_Trade_Lifecycle_Model_Drift}}) and transparency ({{fric_Industry_Trade_Transparency_Explainability}}), but positive on resource burden ({{fric_Industry_Trade_Resource_Burden}}). Net support was strongest for cross-agency harmonization among government commenters ({{fric_Government_Cross_Agency_Harmonization}}, n = {{fricn_Government_Cross_Agency_Harmonization}}) and for NAMs validation among industry/trade ({{fric_Industry_Trade_NAMs_IVIVE_Validation}}, n = {{fricn_Industry_Trade_NAMs_IVIVE_Validation}}). Individuals were net-supportive on cross-agency harmonization ({{fric_Individual_Cross_Agency_Harmonization}}, n = {{fricn_Individual_Cross_Agency_Harmonization}}) and NAMs validation ({{fric_Individual_NAMs_IVIVE_Validation}}, n = {{fricn_Individual_NAMs_IVIVE_Validation}}).

### 4.3 Conformal stance coverage (Table 2, Figure S1)

Split-conformal sets met the protocol gate at all levels. At α = 0.05, mean coverage was {{cov_split_conformal_a05}} (5th percentile {{p05_split_conformal_a05}}) with mean set size {{size_split_conformal_a05}}. At α = 0.10 the figures were {{cov_split_conformal_a10}} ({{p05_split_conformal_a10}}) and {{size_split_conformal_a10}}, with {{singleton_split_conformal_a10}} singleton sets; at α = 0.20, {{cov_split_conformal_a20}} ({{p05_split_conformal_a20}}) and {{size_split_conformal_a20}}. Because top-1 accuracy ({{top1_accuracy}}) exceeds 0.80, the α = 0.20 calibration produced empty sets for {{empty_split_conformal_a20}} of test items; these should be read as "abstain". Top-1 prediction under-covered at the 0.90 and 0.95 targets (coverage {{cov_top1_a10}}). The uncalibrated cumulative-probability sets over-covered (coverage {{cov_naive_cumulative_a10}} at α = 0.10) at the cost of much larger sets ({{size_naive_cumulative_a10}} labels on average). Conditional coverage was lowest for {{worstgroup_split_conformal_a10}} at α = 0.10, with a gap of {{worstgap_split_conformal_a10}} (Table S1).

*Inter-coder robustness.* The two independent LLM coders agreed on {{intercoder_agreement}} of {{intercoder_n}} items (Cohen's κ = {{intercoder_kappa}}; Table S4); most disagreements involved Concern_Opposition. When the unchanged classifier's conformal sets were evaluated against the second coder's labels (n = {{coder2_eval_n}} stance-bearing items), mean coverage was {{cov_coder2_a05}}, {{cov_coder2_a10}} and {{cov_coder2_a20}} at α = 0.05, 0.10 and 0.20 (Table 2b). The guarantee is therefore not an artifact of a single labeler, although agreement between two LLMs is not a substitute for expert adjudication.

### 4.4 Cross-agency collaboration (Figure 1, Table 3)

Of {{n_works_total}} works, {{n_multi_actor_works}} involved two or more actors. The actor graph was dense, with weak community structure (Louvain modularity {{modularity}}, 95% CI {{modularity_lo}}–{{modularity_hi}}; {{n_communities}} communities). Brokerage was concentrated in US academia (betweenness {{btw_Academia_US}}, 95% CI {{btwlo_Academia_US}}–{{btwhi_Academia_US}}), and FDA units had betweenness near zero (e.g. NCTR {{btw_FDA_NCTR}}, CDER {{btw_FDA_CDER}}). Academic co-authors were present on {{share_FDA_NCTR_Academia}}% of NCTR works, {{share_FDA_CDER_Academia}}% of CDER works and {{share_FDA_CDRH_Academia}}% of CDRH works. Cross-Center FDA co-authorship ranged from {{share_FDA_CDRH_Other_FDA_unit}}% (CDRH) to {{share_FDA_CBER_Other_FDA_unit}}% (CBER). NIH/EPA partners appeared on {{share_FDA_NCTR_NIH_EPA}}% of NCTR and {{share_FDA_CDRH_NIH_EPA}}% of CDRH works. EMA or other international regulators appeared on {{share_FDA_NCTR_EMA_IntlRegulator}}% of NCTR, {{share_FDA_CDER_EMA_IntlRegulator}}% of CDER and {{share_FDA_CDRH_EMA_IntlRegulator}}% of CDRH works; EMA itself appeared on {{works_EMA}} works.

### 4.5 Engagement-to-guidance translation (Figure 3, Table 4)

{{lag_events_AI_ML}} of {{lag_n_AI_ML}} AI/ML engagement events and {{lag_events_NAMs}} of {{lag_n_NAMs}} NAMs events were followed by a linked draft guidance. Median lag was {{lag_median_AI_ML}} months (95% CI {{lag_medlo_AI_ML}}–{{lag_medhi_AI_ML}}) for AI/ML and {{lag_median_NAMs}} months ({{lag_medlo_NAMs}}–{{lag_medhi_NAMs}}) for NAMs. The cumulative probability of a linked guidance within 24 months was {{lag_p24_AI_ML}}% versus {{lag_p24_NAMs}}%. The difference was not statistically significant (log-rank χ² = {{logrank_chi2}}, p = {{logrank_p}}). With direct links only, medians were {{lagS_direct_only_median_AI_ML}} and {{lagS_direct_only_median_NAMs}} months (p = {{lagS_direct_only_p}}). The unreviewed LLM links had suggested faster AI/ML translation ({{lagS_llm_unreviewed_median_AI_ML}} vs {{lagS_llm_unreviewed_median_NAMs}} months, p = {{lagS_llm_unreviewed_p}}), but that apparent gap shrank after review (Table 4c). The small number of units makes this analysis exploratory.

## 5. Discussion and regulatory implications

**Agenda design.** The AI dockets show a constructive but conditional consensus. Commenters accept the COU/credibility architecture but ask for operational detail. Government and academic commenters are the most critical, notably on data governance, and academia also on credibility evidence, while industry friction is near zero everywhere except resource burden. Future cross-Center workshops can therefore spend less time on whether to adopt a risk-based COU framework and more on (i) worked credibility-assessment examples, (ii) data-provenance and representativeness expectations, and (iii) proportionality for smaller sponsors. NAMs commenters, by contrast, broadly support terminology standardisation, which suggests that NAMs workshops should prioritise validation and acceptance criteria rather than first principles.

**Cross-agency connectivity.** The co-authorship evidence suggests that FDA's AI and NAMs science reaches EMA and other regulators mainly indirectly, through academic intermediaries. Joint FDA–EMA scientific outputs are rare in this corpus. Formal mechanisms such as ICH working groups, parallel scientific advice and GSRS-type collaborations are therefore likely the main channels for international convergence, and are not visible in bibliometrics.

**Uncertainty quantification for regulatory text mining.** Conformal sets turn an imperfect stance classifier into an auditable instrument with a stated error rate. Sector-conditional auditing shows where the marginal guarantee is unevenly distributed across stakeholder groups, which matters if automated coding is used to summarise public input.

**Limitations.**
(1) Stance labels in this draft are LLM silver labels, and the classifier is trained against the primary labeler. Coverage held against an independent second LLM coder (κ = {{intercoder_kappa}}), but it certifies agreement with model coders, not with expert judgement, and must be re-run on adjudicated human gold labels.
(2) Docket comments are self-selected and over-represent organised interests on the AI dockets and individuals on the NAMs docket.
(3) Text from {{n_attachment_files_ocr}} image-only attachments relies on model transcription, and comments are weighted by their length: long organisational letters contribute many more excerpts than one-line comments.
(4) Stance prevalence is an excerpt-level census of the corpus, not a comment- or organisation-level estimate.
(5) The lag analysis is small and depends on Federal Register coverage, an LLM-assisted track classification and a single-reviewer (AI) link review that still needs domain-expert confirmation (all links and notes are released), and broadening the protocol's "workshop" unit to public engagement events.
(6) Network betweenness depends on the 1/weight distance convention, and OpenAlex affiliation parsing is imperfect.

## 6. Data and code availability

All inputs are public. Running `python scripts/fetch_project1_data.py` and then `python -m regsci_atlas.reproduce_paper` regenerates every table, figure and number in this manuscript. The cached LLM annotations, prompts (version {{prompt_version}}) and workshop–guidance links are released in `data/processed/`.

## Protocol deviations (vs. `docs/evaluation_protocol.md`)

- Gold labels: the human dual-rater gold standard is pending; all stance results use {{label_source}} labels, with an independent second LLM coder as a robustness check (κ = {{intercoder_kappa}}).
- Evaluation set: {{n_eval_excerpts}} items; n_cal = {{n_cal}}, n_test = {{n_test}}, as specified.
- Guidance links: second-pass review by the analysis agent, not a human expert; {{n_links_changed}} links changed.
- Lag unit broadened from Federal Register workshop notices to public engagement events, because workshops alone gave too few AI/ML units.
- Sector vocabulary extended with Government, Health_System, Professional_Society, Individual and Other. Barrier vocabulary extended with Transparency_Explainability and Resource_Burden.
- Network nodes are organisational actor classes rather than only the named agencies, because the named agencies alone were too sparse (EMA on {{works_EMA}} works).
- The workshop-brief precision/recall audit (protocol §4) requires 15 expert checklists and has not been run; the audit function is implemented (`meeting_brief_gen.audit_extraction`).

## References

- Angelopoulos AN, Bates S. Conformal prediction: a gentle introduction. *Found Trends Mach Learn.* 2023;16(4):494–591.
- Blondel VD, Guillaume J-L, Lambiotte R, Lefebvre E. Fast unfolding of communities in large networks. *J Stat Mech.* 2008;P10008.
- Brandes U. A faster algorithm for betweenness centrality. *J Math Sociol.* 2001;25(2):163–177.
- Davidson-Pilon C. lifelines: survival analysis in Python. *J Open Source Softw.* 2019;4(40):1317.
- Kaplan EL, Meier P. Nonparametric estimation from incomplete observations. *J Am Stat Assoc.* 1958;53(282):457–481.
- Mantel N. Evaluation of survival data and two new rank order statistics arising in its consideration. *Cancer Chemother Rep.* 1966;50(3):163–170.
- Priem J, Piwowar H, Orr R. OpenAlex: a fully-open index of scholarly works, authors, venues, institutions, and concepts. arXiv:2205.01833; 2022.
- Sadinle M, Lei J, Wasserman L. Least ambiguous set-valued classifiers with bounded error levels. *J Am Stat Assoc.* 2019;114(525):223–234.
- Vovk V, Gammerman A, Shafer G. *Algorithmic Learning in a Random World.* Springer; 2005.

## Tables and figures

- Table 1 — `tables/table1_corpus.csv`; Table 1b — `tables/table1b_sectors.csv`
- Table 2 — `tables/table2_conformal.csv`; Table 2b — `tables/table2b_conformal_coder2.csv`; Table S1 — `tables/tableS1_sector_conditional_coverage.csv`; Table S4 — `tables/tableS4_intercoder_confusion.csv`
- Table 3 — `tables/table3_network_centrality.csv`, `table3b_modularity.csv`, `table3c_center_profiles.csv`
- Table 4 — `tables/table4_guidance_lag.csv`, `table4b_logrank.csv`, `table4c_lag_sensitivity.csv`
- Figure 1 — `figures/fig1_collaboration_network.pdf`
- Figure 2 — `figures/fig2_friction_heatmap.pdf`
- Figure 3 — `figures/fig3_km_guidance_lag.pdf`
- Figure S1 — `figures/figS1_conformal_coverage.pdf`
