"""Extract structured consensus points, open gaps, and executive briefs from workshop documents.

Deterministic, dependency-light extractor (no LLM required, so it runs
offline and is auditable):

1. ``load_text``      - PDF (pypdf), DOCX (python-docx), HTML or plain text.
2. ``split_sentences``- sentence segmentation robust to abbreviations.
3. ``extract_items``  - cue-lexicon classification of each sentence into
                        CONSENSUS / GAP / ACTION; barrier-theme tagging.
4. ``build_brief``    - ranked, de-duplicated items -> ``WorkshopBrief``.
5. ``to_markdown`` / ``to_docx`` - export.
6. ``audit_extraction`` - precision/recall against an expert checklist
                        (evaluation protocol section 4).
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

CONSENSUS_CUES = [
    r"\bconsensus\b", r"\b(participants|panelists|speakers|stakeholders|commenters|we) (generally |broadly )?agreed\b",
    r"\b(general|broad|wide|strong) agreement\b", r"\bbroad(ly)? support", r"\bwe (strongly )?support\b", r"\bwelcome[sd]?\b", r"\bparticipants (noted|emphasi[sz]ed|recogni[sz]ed|highlighted|agreed)",
    r"\bpanel(ists)? (noted|agreed|emphasi[sz]ed)", r"\bthere (is|was) (general|broad|strong) ", r"\bwidely (accepted|recogni[sz]ed)",
    r"\bkey (takeaway|message)", r"\bconverg", r"\bshared (view|understanding)",
]
GAP_CUES = [
    r"\bgap(s)?\b", r"\black of\b", r"\bneed(s|ed)? (for|to)\b", r"\bchalleng", r"\bunclear\b", r"\buncertain",
    r"\bremain(s)? (to be|unresolved|open)", r"\bbarrier", r"\blimited (data|evidence|understanding)",
    r"\bnot yet\b", r"\bopen question", r"\bfurther (research|work|study|validation)", r"\binsufficient\b",
]
ACTION_CUES = [
    r"\brecommend", r"\bshould\b", r"\bnext steps?\b", r"\bplan(s|ned)? to\b", r"\bwill (develop|issue|publish|convene)",
    r"\bencourage", r"\bpropos(e|ed)\b", r"\bcall(ed)? for\b",
]
THEME_CUES = {
    "COU_Credibility": r"context of use|\bCOU\b|credibilit|fit[- ]for[- ]purpose|qualification",
    "Lifecycle_Model_Drift": r"lifecycle|life cycle|drift|retrain|change control|PCCP|post[- ]market monitoring",
    "Data_Governance": r"data (quality|provenance|governance|sharing|privacy)|dataset|bias|representativ",
    "NAMs_IVIVE_Validation": r"\bNAMs?\b|new approach|IVIVE|in vitro|organ[- ]on|microphysiolog|organoid|in silico|validation",
    "Cross_Agency_Harmonization": r"harmoni[sz]|\bICH\b|\bEMA\b|international|ICCVAM|cross[- ](center|agency)|global",
    "Transparency_Explainability": r"transparen|explainab|interpretab|black[- ]box|disclos",
    "Resource_Burden": r"burden|cost|resourc|small (business|compan)|timeline",
}
_ABBRS = ("e.g.", "i.e.", "U.S.", "Dr.", "vs.", "et al.", "No.", "Fig.", "Inc.", "Ltd.", "etc.")
_DOT = "\u2024"  # one-dot leader used as a protected period


@dataclass
class BriefItem:
    kind: str
    text: str
    themes: list[str]
    score: float
    source_index: int


@dataclass
class WorkshopBrief:
    title: str
    source: str
    n_sentences: int
    consensus: list[BriefItem] = field(default_factory=list)
    gaps: list[BriefItem] = field(default_factory=list)
    actions: list[BriefItem] = field(default_factory=list)
    theme_counts: dict[str, int] = field(default_factory=dict)


def load_text(path: str | Path) -> str:
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".pdf":
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    if suf == ".docx":
        import docx
        return "\n".join(par.text for par in docx.Document(str(p)).paragraphs)
    txt = p.read_text(encoding="utf-8", errors="replace")
    if suf in (".html", ".htm"):
        txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", txt, flags=re.S | re.I)
        txt = re.sub(r"<[^>]+>", " ", txt)
    return txt


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"-\n(?=[a-z])", "", text)           # de-hyphenate line breaks
    text = re.sub(r"(?<=[a-z])-\s*\d{1,4}\s+(?=[a-z])", "", text)  # word-hyphen + PDF line number ("guid-165 ance")
    text = re.sub(r"(?<![\w.,])\d{1,3}(?:\s+\d{1,3})+(?=\s)", " ", text)          # runs of PDF line numbers
    text = re.sub(r"(?<=[A-Za-z])\s+\d{3}\s+(?=[a-z])", " ", text)               # single line number mid-sentence
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    for ab in _ABBRS:
        text = text.replace(ab, ab.replace(".", _DOT))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"“])", text)
    parts = [p.replace(_DOT, ".").strip() for p in parts]
    return [p for p in parts if 40 <= len(p) <= 600]


def _hits(patterns, s):
    return sum(bool(re.search(p, s, re.I)) for p in patterns)


BOILERPLATE = re.compile(
    r"(sincerely|respectfully|kind regards|best regards|thank you for (the|this) opportunity|appreciates? the opportunity|"
    r"welcomes? the opportunity|on behalf of|dockets management|docket no|5630 fishers|please (contact|do not hesitate)|"
    r"\blines? \d+|^\s*[-–•]\s|@|https?://|executive (director|secretary)|president and ceo)", re.I)


def classify_sentence(s: str) -> tuple[str | None, float]:
    if BOILERPLATE.search(s):
        return None, 0.0
    c, g, a = _hits(CONSENSUS_CUES, s), _hits(GAP_CUES, s), _hits(ACTION_CUES, s)
    best = max((c, "CONSENSUS"), (g, "GAP"), (a, "ACTION"))
    if best[0] == 0:
        return None, 0.0
    # ties broken toward CONSENSUS > GAP > ACTION (order of specificity)
    for kind, v in (("CONSENSUS", c), ("GAP", g), ("ACTION", a)):
        if v == best[0]:
            return kind, float(v)
    return None, 0.0


def tag_themes(s: str) -> list[str]:
    return [t for t, p in THEME_CUES.items() if re.search(p, s, re.I)]


def _jaccard(a: str, b: str) -> float:
    A, B = set(re.findall(r"[a-z]{4,}", a.lower())), set(re.findall(r"[a-z]{4,}", b.lower()))
    return len(A & B) / max(1, len(A | B))


def build_brief(text: str, title: str = "Workshop", source: str = "", top_k: int = 8) -> WorkshopBrief:
    sents = split_sentences(text)
    items: list[BriefItem] = []
    for i, s in enumerate(sents):
        kind, sc = classify_sentence(s)
        if kind:
            th = tag_themes(s)
            items.append(BriefItem(kind, s, th, sc + 0.5 * len(th), i))
    brief = WorkshopBrief(title=title, source=source, n_sentences=len(sents))
    for kind, attr in (("CONSENSUS", "consensus"), ("GAP", "gaps"), ("ACTION", "actions")):
        chosen: list[BriefItem] = []
        for it in sorted((x for x in items if x.kind == kind), key=lambda x: (-x.score, x.source_index)):
            if all(_jaccard(it.text, c.text) < 0.6 for c in chosen):
                chosen.append(it)
            if len(chosen) >= top_k:
                break
        setattr(brief, attr, sorted(chosen, key=lambda x: x.source_index))
    for it in items:
        for t in it.themes:
            brief.theme_counts[t] = brief.theme_counts.get(t, 0) + 1
    return brief


def to_markdown(b: WorkshopBrief) -> str:
    out = [f"# Executive Brief: {b.title}", "", f"*Source*: {b.source or 'n/a'}  ",
           f"*Sentences analysed*: {b.n_sentences}  ",
           "*Method*: deterministic cue-lexicon extraction (regsci_atlas.synthesis.meeting_brief_gen); "
           "items are verbatim source sentences.", ""]
    for head, items in (("Points of consensus", b.consensus), ("Open scientific / regulatory gaps", b.gaps),
                        ("Recommended actions & next steps", b.actions)):
        out.append(f"## {head}")
        out += [f"- {it.text}" + (f"  _[{', '.join(it.themes)}]_" if it.themes else "") for it in items] or ["- (none extracted)"]
        out.append("")
    if b.theme_counts:
        out += ["## Theme frequency", "", "| Theme | Mentions |", "|---|---|"]
        out += [f"| {k} | {v} |" for k, v in sorted(b.theme_counts.items(), key=lambda x: -x[1])]
    return "\n".join(out) + "\n"


def to_docx(b: WorkshopBrief, path: str | Path) -> Path:
    import docx
    d = docx.Document()
    d.add_heading(f"Executive Brief: {b.title}", 0)
    d.add_paragraph(f"Source: {b.source or 'n/a'} | Sentences analysed: {b.n_sentences}")
    for head, items in (("Points of consensus", b.consensus), ("Open scientific / regulatory gaps", b.gaps),
                        ("Recommended actions & next steps", b.actions)):
        d.add_heading(head, 1)
        for it in items or []:
            d.add_paragraph(it.text + (f" [{', '.join(it.themes)}]" if it.themes else ""), style="List Bullet")
        if not items:
            d.add_paragraph("(none extracted)")
    if b.theme_counts:
        d.add_heading("Theme frequency", 1)
        t = d.add_table(rows=1, cols=2)
        t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Theme", "Mentions"
        for k, v in sorted(b.theme_counts.items(), key=lambda x: -x[1]):
            r = t.add_row().cells
            r[0].text, r[1].text = k, str(v)
    d.save(str(path) if isinstance(path, (str, Path)) else path)  # path or file-like
    return path


def audit_extraction(extracted: list[str], checklist: list[str], threshold: float = 0.35) -> dict:
    """Precision/recall of extracted items vs an expert checklist using token
    Jaccard matching (an item matches a checklist entry if J >= threshold)."""
    tp_items = sum(any(_jaccard(e, c) >= threshold for c in checklist) for e in extracted)
    hit_checks = sum(any(_jaccard(e, c) >= threshold for e in extracted) for c in checklist)
    p = tp_items / len(extracted) if extracted else 0.0
    r = hit_checks / len(checklist) if checklist else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "n_extracted": len(extracted), "n_checklist": len(checklist)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate an executive brief from a workshop document")
    ap.add_argument("path")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", default="brief")
    a = ap.parse_args()
    b = build_brief(load_text(a.path), title=a.title or Path(a.path).stem, source=str(a.path))
    Path(a.out + ".md").write_text(to_markdown(b), encoding="utf-8")
    to_docx(b, a.out + ".docx")
    print(f"wrote {a.out}.md and {a.out}.docx")


if __name__ == "__main__":
    main()
