"""Interactive Streamlit Regulatory Science Consensus Atlas.

    streamlit run src/regsci_atlas/app/dashboard.py

Reads the outputs of ``python -m regsci_atlas.reproduce_paper`` (real mode)
or, if absent, of ``--demo`` mode.  No API keys or network needed.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from regsci_atlas.analytics import collab_network as cn  # noqa: E402
from regsci_atlas.analytics import stance_conformal as sc  # noqa: E402
from regsci_atlas.schemas import BARRIERS, STANCES  # noqa: E402
from regsci_atlas.synthesis import meeting_brief_gen as mb  # noqa: E402

PROC = ROOT / "data" / "processed"


@st.cache_data
def load():
    real = (PROC / "excerpts.json").exists() and (ROOT / "manuscript/tables/numbers.json").exists()
    tables = ROOT / "manuscript" / ("tables" if real else "demo/tables")
    if real:
        exc = pd.DataFrame(json.loads((PROC / "excerpts.json").read_text(encoding="utf-8")))
        exc["stance"] = exc["silver_stance"]
        ns = json.loads((PROC / "openalex_node_sets.json").read_text())["node_sets"]
        works = pd.read_csv(PROC / "openalex_works.csv") if (PROC / "openalex_works.csv").exists() else None
    else:
        from regsci_atlas.reproduce_paper import _demo_inputs
        d = _demo_inputs()
        exc, ns, works = d["excerpts"], [sorted(s) for s in d["node_sets"]], None
        exc["stance"] = exc["silver_stance"]
    numbers = json.loads((tables / "numbers.json").read_text()) if (tables / "numbers.json").exists() else {}
    return real, exc, ns, works, numbers, tables


real, exc, node_sets, works, numbers, TABLES = load()
st.set_page_config(page_title="RegSci Consensus Atlas", layout="wide")
st.title("Regulatory Science Consensus Atlas")
st.caption(("Real public corpus" if real else "SYNTHETIC DEMO DATA - not research results")
           + f" · stance labels: {numbers.get('label_source', 'n/a')}"
           + (" (provisional LLM silver labels; replace with adjudicated gold before citing)"
              if numbers.get("label_source") == "silver" else ""))

tab1, tab2, tab3 = st.tabs(["Cross-agency network", "Stakeholder friction & conformal stance", "Workshop brief extractor"])

# ----------------------------------------------------------------- tab 1
with tab1:
    all_nodes = sorted(set().union(*map(set, node_sets))) if node_sets else []
    c1, c2, c3 = st.columns([2, 2, 1])
    centers = c1.multiselect("Must include actor(s)", all_nodes, default=[])
    track = c2.selectbox("Topic track", ["All", "AI_ML", "NAMs"]) if works is not None else "All"
    min_w = c3.slider("Min. edge weight", 1, 20, 1)
    sets = node_sets
    if works is not None and track != "All":
        keep = set(works.loc[works.track.str.contains(track), "idx"])
        sets = [s for i, s in enumerate(node_sets) if i in keep]
    if centers:
        sets = [s for s in sets if set(centers) & set(s)]
    g = cn.graph_from_node_sets([frozenset(s) for s in sets if len(s) >= 2])
    g.remove_edges_from([(u, v) for u, v, d in g.edges(data=True) if d["weight"] < min_w])
    g.remove_nodes_from([n for n in list(g) if g.degree(n) == 0])
    if g.number_of_nodes() == 0:
        st.info("No edges at this filter.")
    else:
        m = cn.graph_metrics(g)
        pos = nx.spring_layout(g, weight="weight", seed=1, k=1.2)
        ex, ey = [], []
        for u, v in g.edges():
            ex += [pos[u][0], pos[v][0], None]
            ey += [pos[u][1], pos[v][1], None]
        fig = go.Figure([go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.6, color="#aab"), hoverinfo="none")])
        nodes = list(g)
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text", text=nodes,
            textposition="top center",
            marker=dict(size=[10 + 60 * m["betweenness"][n] for n in nodes],
                        color=["#c0392b" if n.startswith("FDA_") else "#1b6ca8" for n in nodes]),
            hovertext=[f"{n}<br>betweenness={m['betweenness'][n]:.3f}<br>strength={m['strength'][n]:.0f}" for n in nodes],
            hoverinfo="text"))
        fig.update_layout(showlegend=False, height=600, xaxis=dict(visible=False), yaxis=dict(visible=False))
        st.plotly_chart(fig, width="stretch")
        st.write(f"Works: {len(sets):,} · Louvain modularity: {m['modularity']:.3f}")
        st.dataframe(pd.DataFrame({"betweenness": m["betweenness"], "strength": m["strength"]})
                     .sort_values("betweenness", ascending=False))
    ct = TABLES / "table3_network_centrality.csv"
    if ct.exists():
        st.subheader("Full-sample bootstrap CIs (paper Table 3)")
        st.dataframe(pd.read_csv(ct))

# ----------------------------------------------------------------- tab 2
with tab2:
    sb = exc[exc.stance.isin(STANCES)].copy()
    dockets = st.multiselect("Dockets", sorted(sb.docket_id.unique()), default=sorted(sb.docket_id.unique()))
    measure = st.radio("Cell value", ["friction (conditional + concern)", "concern only"], horizontal=True)
    d = sb[sb.docket_id.isin(dockets)].explode("barriers").dropna(subset=["barriers"])
    d["v"] = (d.stance.isin(["Concern_Opposition", "Conditional_Revision"]) if measure.startswith("friction")
              else d.stance.eq("Concern_Opposition")).astype(float)
    piv = d.pivot_table(index="sector", columns="barriers", values="v", aggfunc="mean").reindex(columns=list(BARRIERS))
    cnt = d.pivot_table(index="sector", columns="barriers", values="v", aggfunc="size").reindex(columns=list(BARRIERS))
    fig = px.imshow(piv.where(cnt >= 5), color_continuous_scale="OrRd", zmin=0, zmax=1, aspect="auto",
                    labels=dict(color="share"))
    fig.update_traces(text=cnt.fillna(0).astype(int).astype(str).radd("n="), texttemplate="%{z:.2f}<br>%{text}")
    st.plotly_chart(fig, width="stretch")
    st.caption("Cells with n < 5 excerpts are blank.")

    st.subheader("Split-conformal stance prediction sets")
    alpha = st.select_slider("α (miscoverage)", options=[0.05, 0.10, 0.20], value=0.10)
    t2 = TABLES / "table2_conformal.csv"
    if t2.exists():
        st.dataframe(pd.read_csv(t2).query("alpha == @alpha"))
    ann = sb[sb.in_annotation_sample]
    train = (sb[sb.in_training_pool] if "in_training_pool" in sb else sb[~sb.in_annotation_sample])
    train = train[~train.comment_id.isin(ann.comment_id)]
    if len(ann) >= 20 and train.stance.nunique() == 3:
        idx = {s: i for i, s in enumerate(STANCES)}
        clf = sc.train_stance_classifier(train.excerpt, train.stance.map(idx))
        probs = clf.predict_proba(ann.excerpt.tolist())
        y = ann.stance.map(idx).to_numpy()
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(ann))
        cal, test = perm[: len(ann) // 2], perm[len(ann) // 2:]
        q = sc.calibrate_quantile(probs[cal], y[cal], alpha)
        sets = sc.predict_sets(probs[test], q)
        show = ann.iloc[test][["excerpt_id", "sector", "stance", "excerpt"]].copy()
        show["prediction_set"] = [", ".join(STANCES[i] for i in s) for s in sets]
        show["covered"] = [yy in s for yy, s in zip(y[test], sets)]
        st.write(f"One illustrative split: q̂ = {q:.3f}, coverage = {show.covered.mean():.3f}, "
                 f"mean set size = {np.mean([len(s) for s in sets]):.2f}")
        st.dataframe(show, height=350)

# ----------------------------------------------------------------- tab 3
with tab3:
    st.write("Upload an FDA / GSRS workshop summary, agenda or transcript (PDF, DOCX, TXT, HTML).")
    up = st.file_uploader("Document", type=["pdf", "docx", "txt", "html", "htm"])
    text = st.text_area("...or paste text", height=150)
    if up is not None:
        tmp = PROC / f"_upload_{up.name}"
        tmp.write_bytes(up.getvalue())
        text = mb.load_text(tmp)
        tmp.unlink(missing_ok=True)
    if text and len(text) > 100:
        title = st.text_input("Brief title", value=(up.name if up else "Workshop"))
        b = mb.build_brief(text, title=title, source=up.name if up else "pasted text")
        md = mb.to_markdown(b)
        st.markdown(md)
        buf = io.BytesIO()
        mb.to_docx(b, buf)
        st.download_button("Download Markdown", md, file_name="executive_brief.md")
        st.download_button("Download DOCX", buf.getvalue(), file_name="executive_brief.docx")
