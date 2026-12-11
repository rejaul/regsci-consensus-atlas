"""Rebuild every file in data/processed/ from data/raw/ + cached LLM outputs.

    python scripts/build_corpus.py [--attachments-dir PATH]

No network and no LLM calls: the LLM steps (sector coding for ambiguous
submitters, stance/barrier silver labels, Federal Register track
classification and workshop-guidance linkage) are read from
data/processed/llm/*, where they were cached together with model id and
prompt version (src/regsci_atlas/llm_prompts.py).  To re-run those steps
with a different model, regenerate the caches with the prompts in
llm_prompts.py and run this script again.

--attachments-dir: folder produced by download_attachments.ps1 (or any
folder containing files named <comment_id>__<attachment_id>_<k>.<ext>);
files are copied into data/raw/reggov/<docket>/attachments/.  Needed
because downloads.regulations.gov refuses some automated clients.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from regsci_atlas import corpus  # noqa: E402
from regsci_atlas.analytics import collab_network as cn  # noqa: E402
from regsci_atlas.schemas import ExcerptRecord  # noqa: E402

RAW, PROC, LLM = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/processed/llm"
STANCES = {"Support", "Conditional_Revision", "Concern_Opposition"}


def import_attachments(src: Path) -> int:
    n = 0
    for f in src.rglob("*__*"):
        if not f.is_file():
            continue
        cid = f.name.split("__", 1)[0]
        docket = "-".join(cid.split("-")[:4])
        dst = RAW / "reggov" / docket / "attachments" / f.name
        if (RAW / "reggov" / docket).exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            n += 1
    return n


def build_comments_and_excerpts() -> None:
    com = corpus.load_comments()
    sec = pd.read_csv(LLM / "sector_codes.csv")
    com = com.merge(sec, on="comment_id", how="left")
    com["org_from_title"] = com.title.str.replace(r"^Comment (from|submitted by)\s*", "", regex=True).str.strip()
    com.drop(columns=["inline_text", "attachment_text"]).to_csv(PROC / "comments.csv", index=False)
    ex = pd.DataFrame([e for _, r in com.iterrows() for e in corpus.segment_comment(r)])
    ex = ex.merge(com[["comment_id", "sector", "posted_date", "org_from_title"]], on="comment_id", how="left")
    lab = json.loads((LLM / "silver_labels.json").read_text())["labels"]
    design = json.loads((LLM / "sample_design.json").read_text())
    ann = set(design["annotation_excerpts"])
    drawn = set(design["annotation_comments_drawn"])
    # v2 design (full-corpus coding): training pool = every coded excerpt from comments that were
    # never drawn for annotation, so classifier and evaluation never share a commenter
    train = {e for e in ex.excerpt_id if e in lab and e.split("#")[0] not in drawn} \
        if design.get("version", 1) >= 2 else set(design["training_excerpts"])
    missing = (ann | set(design.get("training_excerpts", []))) - set(ex.excerpt_id)
    if missing:
        raise RuntimeError(f"{len(missing)} sampled excerpts not reproduced by segmentation - raw data or "
                           "segmentation rules changed; regenerate the LLM caches.")
    recs = []
    for r in ex.itertuples():
        L = lab.get(r.excerpt_id, {})
        st = L.get("silver_stance")
        recs.append({"excerpt_id": r.excerpt_id, "comment_id": r.comment_id, "docket_id": r.docket_id,
                     "sector": r.sector, "organization": r.org_from_title or "", "date": r.posted_date,
                     "excerpt": r.excerpt, "source": r.source, "gold_stance": None,
                     "silver_stance": st if st in STANCES else None, "silver_no_stance": st == "No_Stance",
                     "silver_coded": bool(L), "silver_confidence": L.get("silver_confidence"),
                     "barriers": L.get("barriers", []), "in_annotation_sample": r.excerpt_id in ann,
                     "in_training_pool": r.excerpt_id in train, "synthetic": False})
    for rec in recs:
        ExcerptRecord(**rec)
    (PROC / "excerpts.json").write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    print(f"comments: {len(com)}  excerpts: {len(recs)}  coded: {sum(r['silver_coded'] for r in recs)}")


def build_openalex() -> None:
    works = json.loads((RAW / "openalex_fda_works.json").read_text(encoding="utf-8"))
    byid: dict[str, dict] = {}
    for w in works:
        if w["id"] in byid:
            byid[w["id"]]["_track"] += "+" + w["_track"]
        else:
            byid[w["id"]] = dict(w)
    rows, sets = [], []
    for w in sorted(byid.values(), key=lambda x: x["id"]):
        if w.get("type") in cn.EXCLUDED_WORK_TYPES:
            continue
        s = cn.work_node_set(w)
        rows.append({"idx": len(rows), "id": w["id"], "doi": w.get("doi"), "title": w.get("title"),
                     "year": w.get("publication_year"), "type": w.get("type"), "track": w["_track"],
                     "n_actors": len(s), "actors": ";".join(sorted(s))})
        sets.append(sorted(s))
    pd.DataFrame(rows).to_csv(PROC / "openalex_works.csv", index=False)
    (PROC / "openalex_node_sets.json").write_text(json.dumps({
        "source": f"OpenAlex works with authorships.institutions.lineage:{cn.FDA}", "n_works": len(sets),
        "node_sets": sets}))
    print(f"OpenAlex works analysed: {len(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attachments-dir", default=None)
    a = ap.parse_args()
    if a.attachments_dir:
        print(f"imported {import_attachments(Path(a.attachments_dir))} attachment files")
    build_comments_and_excerpts()
    build_openalex()
    # Federal Register engagement events + linked guidances are cached directly
    # (data/processed/workshop_guidance_links.csv, llm/fr_*_tracks.csv).
    print("workshop_guidance_links.csv:", len(pd.read_csv(PROC / "workshop_guidance_links.csv")), "events")


if __name__ == "__main__":
    main()
