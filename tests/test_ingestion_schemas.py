import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from regsci_atlas.schemas import (DocketCommentRecord, ExcerptRecord, FederalRegisterDocument, OpenAlexWork,
                                  RegGovComment)

ROOT = Path(__file__).resolve().parents[1]


def test_sample_gold_records_validate():
    raw = json.loads((ROOT / "data/gold_eval/sample_docket_stance_gold.json").read_text())
    records = [DocketCommentRecord(**item) for item in raw]
    assert len(records) >= 4
    assert any(r.docket_id == "FDA-2024-D-4689" for r in records)


def test_bad_stance_and_barrier_rejected():
    base = dict(comment_id="x", docket_id="FDA-2024-D-4689", sector="Academia", organization="o",
                date="2025-01-01", excerpt="a long enough excerpt")
    with pytest.raises(ValidationError):
        DocketCommentRecord(**base, gold_stance="Neutral")
    with pytest.raises(ValidationError):
        DocketCommentRecord(**base, barriers=["Not_A_Barrier"])
    with pytest.raises(ValidationError):
        DocketCommentRecord(**{**base, "docket_id": "EMA-1"})


def test_raw_source_models():
    RegGovComment(id="FDA-2024-D-4689-0001", type="comments",
                  attributes={"docketId": "FDA-2024-D-4689", "postedDate": "2025-01-07T05:00:00Z"})
    FederalRegisterDocument(document_number="2025-00001", title="t", publication_date="2025-01-07", type="Notice")
    OpenAlexWork(id="https://openalex.org/W123", publication_year=2024, authorships=[{"institutions": []}])


def test_offline_demo_fixture(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/fetch_project1_data.py"), "--offline-demo"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    recs = json.loads((ROOT / "data/processed/excerpts_demo.json").read_text(encoding="utf-8"))
    assert len(recs) >= 200
    for rec in recs:
        e = ExcerptRecord(**rec)
        assert e.synthetic is True


def test_real_processed_excerpts_validate_if_present():
    fp = ROOT / "data/processed/excerpts.json"
    if not fp.exists():
        pytest.skip("real corpus not built (run scripts/build_corpus.py)")
    recs = json.loads(fp.read_text(encoding="utf-8"))
    for rec in recs:
        ExcerptRecord(**rec)
