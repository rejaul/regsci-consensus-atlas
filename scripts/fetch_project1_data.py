"""Harvest the public corpus for regsci-consensus-atlas.

Sources
-------
1. Regulations.gov API v4 - every public comment (detail record + attachment
   files) on the four study dockets.
2. Federal Register API - every FDA notice 2016-01-01..cutoff that is a
   public workshop/meeting notice or a draft-guidance availability notice.
3. OpenAlex - FDA-affiliated (institution lineage I1320320070) works on
   AI/ML or NAMs topics, 2018-01-01..cutoff.

All network calls are resumable (one file per record under ``data/raw``) and
rate-limited.  ``--offline-demo`` instead writes a *synthetic* 200-record
fixture to ``data/processed/`` that mirrors the processed schemas, so the
test-suite and dashboard run with no keys and no network.  Synthetic records
are flagged ``synthetic=True`` and must never be reported as findings.

Environment variables
---------------------
REGGOV_API_KEY    api.data.gov key (1,000 req/h).  DEMO_KEY works but is ~10/h.
OPENALEX_API_KEY  OpenAlex API key (required by OpenAlex since 2026).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
CUTOFF = os.getenv("REGSCI_CUTOFF", "2026-12-10")

DOCKETS = {
    "FDA-2023-N-0743": "AI/ML in Drug & Biological Product Development (2023 discussion paper)",
    "FDA-2023-N-0487": "AI in Drug Manufacturing (2023 discussion paper)",
    "FDA-2024-D-4689": "AI to Support Regulatory Decision-Making (2025 draft guidance)",
    "FDA-2026-N-5347": "Nonclinical Testing Terminology (2026)",
}
REGGOV = "https://api.regulations.gov/v4"
FEDREG = "https://www.federalregister.gov/api/v1/documents.json"
OPENALEX = "https://api.openalex.org/works"
FDA_OPENALEX_ID = "I1320320070"

OA_QUERIES = {
    "AI_ML": '"artificial intelligence" OR "machine learning" OR "deep learning" '
             'OR "large language model" OR "neural network"',
    "NAMs": '"new approach methodologies" OR "new approach methods" OR "organ-on-a-chip" '
            'OR "microphysiological" OR "in silico toxicology" OR "alternatives to animal" '
            'OR "organoid" OR "QSAR" OR "adverse outcome pathway"',
}


# --------------------------------------------------------------------------- #
# HTTP helper with rate limiting
# --------------------------------------------------------------------------- #
class RateLimitedSession:
    """requests.Session wrapper: minimum spacing + 429/5xx exponential backoff
    + respect for X-RateLimit-Remaining."""

    def __init__(self, min_interval: float = 0.25, max_retries: int = 6):
        self.s = requests.Session()
        self.min_interval = min_interval
        self.max_retries = max_retries
        self._last = 0.0

    def get(self, url: str, **kw) -> requests.Response:
        kw.setdefault("timeout", 60)
        for attempt in range(self.max_retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.s.get(url, **kw)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = r.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after and retry_after.isdigit() else min(60, 5 * 2 ** attempt))
                continue
            rem = r.headers.get("X-RateLimit-Remaining")
            if rem is not None and rem.isdigit() and int(rem) < 5:
                time.sleep(60)
            return r
        r.raise_for_status()
        return r


# --------------------------------------------------------------------------- #
# Regulations.gov
# --------------------------------------------------------------------------- #
def list_comment_ids(sess: RateLimitedSession, key: str, docket_id: str) -> list[str]:
    ids, page = [], 1
    while True:
        r = sess.get(f"{REGGOV}/comments", params={
            "api_key": key, "filter[docketId]": docket_id, "page[size]": 250,
            "page[number]": page, "sort": "postedDate,documentId"})
        r.raise_for_status()
        j = r.json()
        ids += [d["id"] for d in j.get("data", [])]
        if not j.get("meta", {}).get("hasNextPage"):
            break
        page += 1
    return ids


def fetch_reggov_docket(docket_id: str, key: str, sess: RateLimitedSession | None = None,
                        attachments: bool = True) -> int:
    sess = sess or RateLimitedSession(min_interval=3.7)  # 1000/h ~ 1 per 3.6 s
    out = RAW_DIR / "reggov" / docket_id
    (out / "attachments").mkdir(parents=True, exist_ok=True)
    r = sess.get(f"{REGGOV}/dockets/{docket_id}", params={"api_key": key})
    r.raise_for_status()
    (out / "_docket.json").write_text(json.dumps(r.json(), indent=1), encoding="utf-8")
    ids = list_comment_ids(sess, key, docket_id)
    n_new = 0
    for cid in ids:
        fp = out / f"{cid}.json"
        if not fp.exists():
            r = sess.get(f"{REGGOV}/comments/{cid}", params={"api_key": key, "include": "attachments"})
            r.raise_for_status()
            fp.write_text(json.dumps(r.json(), indent=1), encoding="utf-8")
            n_new += 1
        if attachments:
            rec = json.loads(fp.read_text(encoding="utf-8"))
            for inc in rec.get("included", []) or []:
                for k, ff in enumerate(inc.get("attributes", {}).get("fileFormats") or []):
                    url = ff.get("fileUrl")
                    if not url:
                        continue
                    ext = (ff.get("format") or url.rsplit(".", 1)[-1]).lower()
                    af = out / "attachments" / f"{cid}__{inc['id']}_{k}.{ext}"
                    if af.exists():
                        continue
                    ra = sess.s.get(url, timeout=120)  # downloads host is not key-metered
                    if ra.ok:
                        af.write_bytes(ra.content)
                    time.sleep(0.3)
    print(f"{docket_id}: {len(ids)} comments listed, {n_new} newly fetched")
    return len(ids)


# --------------------------------------------------------------------------- #
# Federal Register
# --------------------------------------------------------------------------- #
FR_FIELDS = ["document_number", "title", "publication_date", "type", "action", "docket_ids",
             "abstract", "html_url", "agencies", "dates"]


def fetch_federal_register(term: str, start: str = "2016-01-01", end: str = CUTOFF,
                           sess: RateLimitedSession | None = None) -> list[dict]:
    sess = sess or RateLimitedSession(min_interval=0.5)
    out, page = [], 1
    while True:
        r = sess.get(FEDREG, params={
            "conditions[agencies][]": "food-and-drug-administration",
            "conditions[type][]": "NOTICE", "conditions[term]": term,
            "conditions[publication_date][gte]": start, "conditions[publication_date][lte]": end,
            "per_page": 1000, "page": page, "order": "oldest", "fields[]": FR_FIELDS})
        r.raise_for_status()
        j = r.json()
        out += j.get("results", [])
        if page >= j.get("total_pages", 1):
            break
        page += 1
    return out


# --------------------------------------------------------------------------- #
# OpenAlex
# --------------------------------------------------------------------------- #
def fetch_openalex(track: str, key: str, start: str = "2018-01-01", end: str = CUTOFF,
                   sess: RateLimitedSession | None = None) -> list[dict]:
    sess = sess or RateLimitedSession(min_interval=0.15)
    flt = (f"authorships.institutions.lineage:{FDA_OPENALEX_ID},from_publication_date:{start},"
           f"to_publication_date:{end},title_and_abstract.search:{OA_QUERIES[track]}")
    works, cursor = [], "*"
    while cursor:
        r = sess.get(OPENALEX, params={"filter": flt, "per-page": 200, "cursor": cursor, "api_key": key,
                                       "select": "id,doi,title,publication_year,publication_date,type,"
                                                 "authorships,primary_location,cited_by_count,concepts"})
        r.raise_for_status()
        j = r.json()
        works += j.get("results", [])
        cursor = j.get("meta", {}).get("next_cursor")
        if not j.get("results"):
            break
    for w in works:
        w["_track"] = track
    return works


# --------------------------------------------------------------------------- #
# Offline synthetic fixture
# --------------------------------------------------------------------------- #
def build_offline_demo_cache(n: int = 200, seed: int = 20261210) -> None:
    """Write a SYNTHETIC 200-record excerpt fixture mirroring the processed
    excerpt schema (``excerpts_demo.json``) plus synthetic network edges and
    lag events, so tests/dashboard run with no network.  Not research data."""
    import random
    rng = random.Random(seed)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    gold = json.loads((ROOT / "data/gold_eval/sample_docket_stance_gold.json").read_text(encoding="utf-8"))
    sectors = ["Industry_Trade", "Academia", "NGO_Patient", "CRO_Vendor", "Government"]
    barriers = ["COU_Credibility", "Lifecycle_Model_Drift", "Data_Governance",
                "NAMs_IVIVE_Validation", "Cross_Agency_Harmonization"]
    stances = ["Support", "Conditional_Revision", "Concern_Opposition"]
    templates = {
        "Support": "We support FDA's proposal on {b} and encourage timely finalization of this framework.",
        "Conditional_Revision": "We support the approach to {b}, provided FDA clarifies expectations and revises the scope.",
        "Concern_Opposition": "We are concerned that the current treatment of {b} imposes burdens without clear benefit.",
    }
    recs = []
    for i in range(n):
        dk = rng.choice(list(DOCKETS))
        st = rng.choices(stances, weights=[0.35, 0.45, 0.20])[0]
        bs = rng.sample(barriers, k=rng.choice([1, 1, 2]))
        recs.append({
            "excerpt_id": f"SYN-{i:04d}", "comment_id": f"{dk}-SYN{i:04d}", "docket_id": dk,
            "sector": rng.choice(sectors), "organization": f"Synthetic Org {i % 37}",
            "date": str(date(2023 + rng.randint(0, 3), rng.randint(1, 12), rng.randint(1, 28))),
            "excerpt": templates[st].format(b=bs[0].replace("_", " ")),
            "gold_stance": st, "barriers": bs, "synthetic": True,
        })
    for g in gold:  # keep the hand-written examples in the fixture
        recs.append({**g, "excerpt_id": g["comment_id"], "synthetic": True})
    (PROC_DIR / "excerpts_demo.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
    print(f"Offline SYNTHETIC demo cache written: {len(recs)} records -> {PROC_DIR / 'excerpts_demo.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline-demo", action="store_true", help="write synthetic fixture only (no network)")
    ap.add_argument("--skip-reggov", action="store_true")
    ap.add_argument("--skip-fr", action="store_true")
    ap.add_argument("--skip-openalex", action="store_true")
    ap.add_argument("--no-attachments", action="store_true")
    a = ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    if a.offline_demo:
        build_offline_demo_cache()
        return
    if not a.skip_reggov:
        key = os.getenv("REGGOV_API_KEY", "DEMO_KEY")
        sess = RateLimitedSession(min_interval=3.7 if key != "DEMO_KEY" else 360)
        for d in DOCKETS:
            fetch_reggov_docket(d, key, sess, attachments=not a.no_attachments)
    if not a.skip_fr:
        ws = fetch_federal_register('"public workshop" | "public meeting" | "workshop"')
        dg = fetch_federal_register('"draft guidance" availability')
        (RAW_DIR / "federal_register_fda.json").write_text(
            json.dumps({"cutoff": CUTOFF, "workshops": ws, "draft_guidance": dg}, indent=1), encoding="utf-8")
        print(f"Federal Register: {len(ws)} workshop/meeting notices, {len(dg)} draft-guidance notices")
    if not a.skip_openalex:
        key = os.getenv("OPENALEX_API_KEY")
        if not key:
            print("OPENALEX_API_KEY not set - skipping OpenAlex (keyless calls are refused).")
        else:
            works = fetch_openalex("AI_ML", key) + fetch_openalex("NAMs", key)
            (RAW_DIR / "openalex_fda_works.json").write_text(json.dumps(works), encoding="utf-8")
            print(f"OpenAlex: {len(works)} works (with duplicates across tracks)")


if __name__ == "__main__":
    main()
