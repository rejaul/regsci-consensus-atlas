"""Raw Regulations.gov records -> comment table -> candidate excerpts."""
from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

BOILERPLATE = re.compile(
    r"(dockets management|division of dockets|5630 fishers lane|rockville, md|re:\s*docket|docket no\.|"
    r"sincerely|respectfully submitted|^dear |thank you for the opportunity|appreciates? the opportunity to (comment|submit)|"
    r"please (do not hesitate|contact)|@\w+\.(com|org|edu)|www\.|https?://|^\s*page \d+|^table of contents|"
    r"^\d+\s*$|^references?$|copyright|all rights reserved)", re.I)
SEE_ATTACHED = re.compile(r"^\s*(please\s+)?(see|refer to)\s+(the\s+)?(attached|attachment)", re.I)


def clean_html(s: str | None) -> str:
    if not s:
        return ""
    s = re.sub(r"<br\s*/?>|</p>|</div>|</li>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return html.unescape(s).replace("\xa0", " ")


def attachment_text(path: Path) -> str:
    suf = path.suffix.lower()
    try:
        if suf == ".pdf":
            from pypdf import PdfReader
            return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
        if suf == ".docx":
            import docx
            return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
        if suf in (".txt", ".htm", ".html"):
            return clean_html(path.read_text(encoding="utf-8", errors="replace"))
    except Exception as e:  # corrupt / encrypted files are logged, not fatal
        return f"__EXTRACTION_FAILED__ {type(e).__name__}"
    return ""


def load_comments(raw_dir: Path = RAW / "reggov") -> pd.DataFrame:
    rows = []
    for ddir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for fp in sorted(ddir.glob("FDA-*.json")):
            j = json.loads(fp.read_text(encoding="utf-8"))
            a = j["data"]["attributes"]
            inline = clean_html(a.get("comment"))
            atts = sorted((ddir / "attachments").glob(f"{j['data']['id']}__*"))
            # prefer PDF > DOCX > others per attachment id
            by_id: dict[str, Path] = {}
            for p in atts:
                aid = p.name.split("__", 1)[1].rsplit("_", 1)[0]
                rank = {".pdf": 0, ".docx": 1}.get(p.suffix.lower(), 2)
                if aid not in by_id or rank < {".pdf": 0, ".docx": 1}.get(by_id[aid].suffix.lower(), 2):
                    by_id[aid] = p
            att_txt = "\n\n".join(attachment_text(p) for p in by_id.values())
            n_listed = sum(len(inc.get("attributes", {}).get("fileFormats") or [])
                           for inc in (j.get("included") or []))
            ocr_dir = raw_dir.parent / "ocr"
            ocr_txt = "\n\n".join(p.read_text(encoding="utf-8") for p in sorted(ocr_dir.glob(f"{j['data']['id']}__*.txt"))
                                   if not p.read_text(encoding="utf-8").strip().startswith("[NO TEXT]")) \
                if ocr_dir.exists() else ""
            rows.append({
                "comment_id": j["data"]["id"], "docket_id": a["docketId"], "ocr_text": ocr_txt,
                "posted_date": (a.get("postedDate") or "")[:10], "receive_date": (a.get("receiveDate") or "")[:10],
                "title": a.get("title"), "organization": a.get("organization"), "category": a.get("category"),
                "first_name_present": bool(a.get("firstName")), "inline_text": inline,
                "attachment_text": att_txt, "n_attachments_listed": n_listed, "n_attachments_parsed": len(by_id),
                "withdrawn": bool(a.get("withdrawn")),
            })
    df = pd.DataFrame(rows)
    df["inline_chars"] = df.inline_text.str.len()
    df["attachment_chars"] = df.attachment_text.str.len()
    return df


def _paragraphs(text: str) -> list[str]:
    text = re.sub(r"-\n(?=[a-z])", "", text)
    blocks = re.split(r"\n\s*\n|\n(?=\s*(?:\d+\.|[•▪●\-–]\s|[A-Z][A-Za-z ]{2,60}:\s))", text)
    out = []
    for b in blocks:
        b = re.sub(r"\s*\n\s*", " ", b).strip()
        b = re.sub(r"\s{2,}", " ", b)
        if b:
            out.append(b)
    # merge PDF line-fragment paragraphs that do not end a sentence
    merged: list[str] = []
    for b in out:
        if merged and not re.search(r"[.!?:;)\"”]$", merged[-1]) and len(merged[-1]) < 1500:
            merged[-1] = merged[-1] + " " + b
        else:
            merged.append(b)
    return merged


def _chunk(p: str, max_len: int = 1200) -> list[str]:
    if len(p) <= max_len:
        return [p]
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", p)
    chunks, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) > 900:
            chunks.append(cur.strip())
            cur = ""
        cur += " " + s
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def redact_emails(s: str) -> str:
    """Replace e-mail addresses that commenters wrote into public submissions; applied after the
    excerpt filters, so the excerpt set and excerpt IDs are unaffected."""
    return EMAIL_RE.sub("[email redacted]", s) if s else s


def segment_comment(row: pd.Series, min_len: int = 150) -> list[dict]:
    texts = []
    if row.inline_text and not (SEE_ATTACHED.search(row.inline_text) and len(row.inline_text) < 300):
        texts.append(("inline", row.inline_text))
    if row.attachment_text and not row.attachment_text.startswith("__EXTRACTION_FAILED__"):
        texts.append(("attachment", row.attachment_text))
    # text recovered from image-only / spreadsheet / slide attachments (data/raw/ocr), appended LAST so that
    # excerpt positions from inline + parsed-attachment text are unchanged
    if getattr(row, "ocr_text", ""):
        texts.append(("ocr", row.ocr_text))
    out, seen = [], set()
    for src, t in texts:
        for p in _paragraphs(t):
            for c in _chunk(p):
                if len(c) < min_len or BOILERPLATE.search(c[:200]):
                    continue
                if sum(ch.isalpha() for ch in c) / len(c) < 0.6:   # tables, numbers, references
                    continue
                h = hashlib.md5(re.sub(r"\W", "", c.lower()).encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                out.append({"comment_id": row.comment_id, "docket_id": row.docket_id, "source": src,
                            "position": len(out), "excerpt": c})
    if not out:   # short comments (e.g. one-line "I support this rule"): keep the whole text as one excerpt
        whole = re.sub(r"\s+", " ", row.inline_text or "").strip()
        if len(whole) >= 20 and not SEE_ATTACHED.search(whole):
            out.append({"comment_id": row.comment_id, "docket_id": row.docket_id, "source": "inline_short",
                        "position": 0, "excerpt": whole})
    for e in out:
        e["excerpt"] = redact_emails(e["excerpt"])
        e["excerpt_id"] = f"{e['comment_id']}#{e['position']:03d}"
        e["n_excerpts_in_comment"] = len(out)
    return out
