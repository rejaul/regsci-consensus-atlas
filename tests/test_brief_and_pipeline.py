import io
import json

from regsci_atlas.synthesis import meeting_brief_gen as mb

TXT = ("Participants agreed that a risk-based context of use framework is the right foundation for AI credibility. "
       "There was broad support for harmonization with EMA and ICH terminology. "
       "A key gap is the lack of validation data for organ-on-a-chip IVIVE assays. "
       "Panelists noted challenges in monitoring model drift after deployment, e.g. under PCCPs. "
       "FDA should develop worked examples of credibility assessments for sponsors. "
       "The meeting was held in Silver Spring and lunch was served at noon to all attendees.")


def test_split_sentences_protects_abbreviations():
    s = mb.split_sentences(TXT)
    assert any("e.g. under PCCPs" in x for x in s)
    assert len(s) == 6


def test_brief_categories_and_themes():
    b = mb.build_brief(TXT, title="t")
    kinds = {"consensus": len(b.consensus), "gaps": len(b.gaps), "actions": len(b.actions)}
    assert kinds["consensus"] >= 2 and kinds["gaps"] >= 1 and kinds["actions"] >= 1
    assert not any("lunch" in i.text for i in b.consensus + b.gaps + b.actions)
    assert b.theme_counts.get("NAMs_IVIVE_Validation", 0) >= 1
    md = mb.to_markdown(b)
    assert "## Points of consensus" in md
    buf = io.BytesIO()
    mb.to_docx(b, buf)
    assert buf.getvalue()[:2] == b"PK"


def test_audit_extraction():
    r = mb.audit_extraction(["lack of validation data for organ chip assays"],
                            ["validation data for organ chip assays is lacking", "unrelated checklist entry"])
    assert r["precision"] == 1.0 and r["recall"] == 0.5


def test_reproduce_paper_demo(tmp_path):
    from regsci_atlas import reproduce_paper as rp
    nums = rp.main(["--demo", "--n-splits", "20", "--n-boot", "20", "--out", str(tmp_path)])
    for f in ["table1_corpus", "table2_conformal", "table3_network_centrality", "table4_guidance_lag"]:
        assert (tmp_path / "tables" / f"{f}.csv").exists() and (tmp_path / "tables" / f"{f}.tex").exists()
    for f in ["fig1_collaboration_network", "fig2_friction_heatmap", "fig3_km_guidance_lag"]:
        assert (tmp_path / "figures" / f"{f}.svg").exists() and (tmp_path / "figures" / f"{f}.pdf").exists()
    saved = json.loads((tmp_path / "tables" / "numbers.json").read_text())
    assert saved["data_mode"] == "demo" and nums["n_splits"] == 20
