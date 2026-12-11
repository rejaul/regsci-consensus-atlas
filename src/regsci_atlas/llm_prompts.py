"""Versioned LLM annotation prompts and tool schemas.

The LLM is used only to produce *silver* (provisional) annotations that are
cached under ``data/processed/llm/`` together with prompt version, model id
and timestamp.  The paper's stance results must be re-run on human
dual-rater gold labels (``data/gold_eval/annotation_sheet.csv``) before
publication; ``reproduce_paper`` switches automatically when gold labels
are present.
"""
from __future__ import annotations

PROMPT_VERSION = "2026-12-10.v1"

STANCE_SYSTEM = (
    "You are a regulatory-science annotator coding public comments submitted to U.S. FDA dockets. "
    "Apply the codebook literally. Judge only the excerpt shown, not the commenter's likely overall view."
)

STANCE_CODEBOOK = """CODEBOOK - stance of the excerpt toward the FDA document under comment.
- Support: endorses the FDA proposal/approach (or a specific element of it) as written, praises it, or urges finalisation/expansion, without making that endorsement contingent on changes.
- Conditional_Revision: accepts the overall direction but requests clarification, modification, added detail, examples, or conditions ("we support X, provided/but FDA should ...", "FDA should clarify ...", "we recommend FDA revise ...").
- Concern_Opposition: objects to the approach or an element of it, warns of harm, burden, infeasibility, or argues FDA should not proceed / should withdraw, without endorsing the direction.
- No_Stance: purely descriptive, background, biographical, boilerplate, or off-topic text that expresses no evaluative position on the FDA document.

BARRIER THEMES (multi-label; choose all that the excerpt substantively discusses, or none):
- COU_Credibility: context of use, credibility assessment, model risk, fit-for-purpose evidence, qualification.
- Lifecycle_Model_Drift: lifecycle maintenance, model updates/retraining, drift, change control, post-deployment monitoring.
- Data_Governance: data quality, provenance, bias, representativeness, privacy, data sharing/access.
- NAMs_IVIVE_Validation: validation/acceptance of new approach methodologies, in vitro/in silico/organ-chip methods, IVIVE, animal-testing replacement.
- Cross_Agency_Harmonization: alignment across FDA Centers, with EMA/ICH/other regulators, international consistency, terminology harmonisation.
- Transparency_Explainability: transparency, explainability/interpretability, disclosure of AI use, documentation.
- Resource_Burden: cost, resourcing, timelines, small-company or submission burden."""

STANCE_TOOL = {
    "name": "code_excerpt",
    "description": "Record the codebook annotation for one docket-comment excerpt.",
    "input_schema": {
        "type": "object",
        "properties": {
            "stance": {"type": "string", "enum": ["Support", "Conditional_Revision", "Concern_Opposition", "No_Stance"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "barriers": {"type": "array", "items": {"type": "string", "enum": [
                "COU_Credibility", "Lifecycle_Model_Drift", "Data_Governance", "NAMs_IVIVE_Validation",
                "Cross_Agency_Harmonization", "Transparency_Explainability", "Resource_Burden"]}},
            "rationale": {"type": "string", "description": "<= 25 words"},
        },
        "required": ["stance", "confidence", "barriers", "rationale"],
    },
}


def stance_prompt(docket_title: str, excerpt: str) -> str:
    return (f"{STANCE_CODEBOOK}\n\nFDA DOCUMENT UNDER COMMENT: {docket_title}\n\n"
            f"EXCERPT:\n<<<\n{excerpt}\n>>>\n\nCode this excerpt with the code_excerpt tool.")


SECTOR_TOOL = {
    "name": "code_sector",
    "description": "Assign the submitter of a docket comment to one stakeholder sector.",
    "input_schema": {
        "type": "object",
        "properties": {"sector": {"type": "string", "enum": [
            "Industry_Trade", "Academia", "NGO_Patient", "CRO_Vendor", "Government", "Health_System",
            "Professional_Society", "Individual", "Other"]}},
        "required": ["sector"],
    },
}
SECTOR_GUIDE = """Sectors: Industry_Trade = drug/biologic/device manufacturers and their trade associations (PhRMA, BIO, AdvaMed...).
CRO_Vendor = contract research organisations, software/AI/data/technology vendors and consultancies.
Academia = universities and academic research centres or academics writing as such.
NGO_Patient = patient advocacy, animal-welfare/alternatives NGOs, public-interest groups, foundations.
Government = government bodies (non-US or US state/federal), regulators.
Health_System = hospitals, health systems, payers, pharmacies.
Professional_Society = scientific/medical/professional societies and standards bodies.
Individual = a private person with no stated affiliation, or anonymous.
Other = none of the above."""


def sector_prompt(category: str | None, organization: str | None, title: str | None, first_text: str) -> str:
    return (f"{SECTOR_GUIDE}\n\nRegulations.gov submitter category: {category or 'n/a'}\n"
            f"Organization field: {organization or 'n/a'}\nComment title: {title or 'n/a'}\n"
            f"Start of comment: {first_text[:600]}\n\nAssign one sector with code_sector.")


TRACK_TOOL = {
    "name": "code_notice",
    "description": "Classify an FDA Federal Register notice by regulatory-science track.",
    "input_schema": {
        "type": "object",
        "properties": {"track": {"type": "string", "enum": ["AI_ML", "NAMs", "Neither"]},
                       "rationale": {"type": "string"}},
        "required": ["track", "rationale"],
    },
}
TRACK_GUIDE = """AI_ML: the notice's PRIMARY subject is artificial intelligence, machine learning, AI-enabled software/devices, or digital-health algorithms.
NAMs: the PRIMARY subject is new approach methodologies used in place of / to reduce animal or clinical testing - in vitro, in chemico, in silico/computational toxicology or pharmacology (QSAR, PBPK, quantitative systems pharmacology, modeling & simulation as evidence), organ-on-chip/microphysiological systems, organoids, predictive toxicology, alternative nonclinical methods.
Neither: anything else, including in-vitro DIAGNOSTIC devices, laboratory test regulation, manufacturing or clinical topics that merely mention modeling or software in passing."""


def track_prompt(title: str, abstract: str | None) -> str:
    return f"{TRACK_GUIDE}\n\nTITLE: {title}\nABSTRACT: {abstract or 'n/a'}\n\nClassify with code_notice."


LINK_TOOL = {
    "name": "link_guidance",
    "description": "Identify draft guidances that substantively address the workshop topic.",
    "input_schema": {
        "type": "object",
        "properties": {"linked_ids": {"type": "array", "items": {"type": "string"}},
                       "rationale": {"type": "string"}},
        "required": ["linked_ids", "rationale"],
    },
}


def link_prompt(workshop_title: str, workshop_abstract: str | None, candidates: list[dict]) -> str:
    lines = "\n".join(f"[{c['document_number']}] {c['publication_date']} - {c['title']}" for c in candidates)
    return ("A public FDA workshop is followed by FDA draft guidances. List the IDs of candidate draft guidances "
            "whose subject matter substantively addresses the workshop's topic (the same scientific/regulatory "
            "question, product area, or methodology) such that the guidance could plausibly translate the "
            "workshop's discussion into recommendations. Generic or tangential overlap does not count. "
            "Return an empty list if none qualify.\n\n"
            f"WORKSHOP: {workshop_title}\nABSTRACT: {workshop_abstract or 'n/a'}\n\nCANDIDATES:\n{lines}\n\n"
            "Answer with link_guidance.")
