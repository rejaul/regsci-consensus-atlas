"""Single-command entry point to regenerate all Paper 1 tables and figures.

    python -m regsci_atlas.reproduce_paper            # real corpus in data/processed
    python -m regsci_atlas.reproduce_paper --demo     # synthetic fixture (tests / no network)

Outputs: manuscript/tables/*.csv + *.tex, manuscript/figures/*.svg + *.pdf
(300 dpi), manuscript/tables/numbers.json (every statistic quoted in the
manuscript) and, when a template exists, manuscript/paper1_draft.md.

Stance labels: if ``data/gold_eval/annotation_sheet_adjudicated.csv`` holds
adjudicated ``gold_stance`` values they are used ("gold"); otherwise the LLM
silver labels are used and every output is tagged ``label_source=silver``.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from regsci_atlas.analytics import collab_network as cn  # noqa: E402
from regsci_atlas.analytics import guidance_lag as gl  # noqa: E402
from regsci_atlas.analytics import stance_conformal as sc  # noqa: E402
from regsci_atlas.schemas import BARRIERS, STANCES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
GOLD = ROOT / "data" / "gold_eval"
SEED = 20261210
STANCE_IDX = {s: i for i, s in enumerate(STANCES)}
SECTOR_SHORT = {"Industry_Trade": "Industry/trade", "CRO_Vendor": "CRO/vendor", "Academia": "Academia",
                "NGO_Patient": "NGO/patient", "Government": "Government", "Health_System": "Health system",
                "Professional_Society": "Prof. society", "Individual": "Individual", "Other": "Other"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})


# ----------------------------------------------------------------------------- io
class Out:
    def __init__(self, base: Path):
        self.tables = base / "tables"
        self.figures = base / "figures"
        self.tables.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.numbers: dict = {}

    def table(self, df: pd.DataFrame, name: str, caption: str, float_fmt: str = "%.3f") -> None:
        df.to_csv(self.tables / f"{name}.csv", index=False)
        tex = df.to_latex(index=False, float_format=lambda x: float_fmt % x, caption=caption,
                          label=f"tab:{name}", escape=True, na_rep="--")
        (self.tables / f"{name}.tex").write_text(tex, encoding="utf-8")

    def figure(self, fig, name: str) -> None:
        for ext in ("svg", "pdf"):
            fig.savefig(self.figures / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        fig.savefig(self.figures / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def num(self, key: str, value) -> None:
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self.numbers[key] = value


# --------------------------------------------------------------------- loaders
def load_inputs(demo: bool) -> dict:
    if demo:
        return _demo_inputs()
    exc = pd.DataFrame(json.loads((PROC / "excerpts.json").read_text(encoding="utf-8")))
    comments = pd.read_csv(PROC / "comments.csv")
    lag = pd.read_csv(PROC / "workshop_guidance_links.csv")
    node_sets = [frozenset(s) for s in json.loads((PROC / "openalex_node_sets.json").read_text())["node_sets"]]
    meta = json.loads((PROC / "corpus_meta.json").read_text(encoding="utf-8"))
    return {"excerpts": exc, "comments": comments, "lag": lag, "node_sets": node_sets, "meta": meta, "demo": False}


def _demo_inputs() -> dict:
    fp = PROC / "excerpts_demo.json"
    if not fp.exists():
        import subprocess, sys
        subprocess.run([sys.executable, str(ROOT / "scripts/fetch_project1_data.py"), "--offline-demo"], check=True)
    exc = pd.DataFrame(json.loads(fp.read_text(encoding="utf-8")))
    rng = np.random.default_rng(SEED)
    exc["silver_stance"] = exc["gold_stance"]
    exc["gold_stance"] = None
    exc["in_annotation_sample"] = False
    exc.loc[rng.choice(len(exc), 100, replace=False), "in_annotation_sample"] = True
    comments = exc.groupby(["comment_id", "docket_id", "sector"], as_index=False).agg(posted_date=("date", "first"))
    nodes = ["FDA_NCTR", "FDA_CDER", "FDA_CDRH", "FDA_CBER", "NIH_NIEHS_NTP", "EMA", "Academia_US", "Industry"]
    node_sets = [frozenset(rng.choice(nodes, size=rng.integers(2, 4), replace=False)) for _ in range(150)]
    lag = pd.DataFrame({"workshop_doc": [f"W{i}" for i in range(20)], "track": ["AI_ML"] * 10 + ["NAMs"] * 10,
                        "workshop_date": "2018-01-01", "title": "synthetic"})
    gd = pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(60, 1800, 20), "D")
    lag["guidance_date"] = [str(d.date()) if rng.random() < 0.7 else None for d in gd]
    lag["guidance_doc"] = lag.guidance_date.map(lambda x: "G" if x else None)
    meta = {"cutoff": "2026-12-10", "label_model": "synthetic", "prompt_version": "n/a", "dockets": {}}
    return {"excerpts": exc, "comments": comments, "lag": lag, "node_sets": node_sets, "meta": meta, "demo": True}


def attach_labels(exc: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Return excerpts with a ``stance`` column and the label source."""
    adj = GOLD / "annotation_sheet_adjudicated.csv"
    exc = exc.copy()
    exc["stance"] = exc["silver_stance"]
    source = "silver"
    if adj.exists():
        g = pd.read_csv(adj).dropna(subset=["gold_stance"])
        g = g[g.gold_stance.isin(STANCES + ("No_Stance",))]
        if len(g) >= 0.9 * exc.in_annotation_sample.sum():
            m = dict(zip(g.excerpt_id, g.gold_stance))
            mask = exc.excerpt_id.isin(m)
            exc.loc[mask, "stance"] = exc.loc[mask, "excerpt_id"].map(m)
            source = "gold"
    return exc, source


# --------------------------------------------------------------------- tables
def table1_corpus(d: dict, o: Out) -> None:
    exc, com, meta = d["excerpts"], d["comments"], d["meta"]
    rows = []
    for dk, c in com.groupby("docket_id"):
        e = exc[exc.docket_id == dk]
        sb = e[e.stance.isin(STANCES)]
        dates = pd.to_datetime(c.posted_date, errors="coerce")
        rows.append({"Docket": dk, "Topic": meta.get("dockets", {}).get(dk, {}).get("short", ""),
                     "Comments": len(c), "First posted": str(dates.min().date()) if dates.notna().any() else "",
                     "Last posted": str(dates.max().date()) if dates.notna().any() else "",
                     "Excerpts": len(e), "Coded": int(e.get("silver_coded", pd.Series(True, index=e.index)).sum()),
                     "Stance-bearing": len(sb),
                     "Support %": 100 * (sb.stance == "Support").mean() if len(sb) else np.nan,
                     "Conditional %": 100 * (sb.stance == "Conditional_Revision").mean() if len(sb) else np.nan,
                     "Concern %": 100 * (sb.stance == "Concern_Opposition").mean() if len(sb) else np.nan})
    t = pd.DataFrame(rows)
    sb_all = exc[exc.stance.isin(STANCES)]
    t.loc[len(t)] = {"Docket": "Total", "Topic": "", "Comments": len(com), "First posted": "", "Last posted": "",
                     "Excerpts": len(exc), "Coded": int(exc.get("silver_coded", pd.Series(True, index=exc.index)).sum()),
                     "Stance-bearing": len(sb_all),
                     "Support %": 100 * (sb_all.stance == "Support").mean(),
                     "Conditional %": 100 * (sb_all.stance == "Conditional_Revision").mean(),
                     "Concern %": 100 * (sb_all.stance == "Concern_Opposition").mean()}
    o.table(t, "table1_corpus", "Corpus summary across AI/ML and NAMs dockets.", "%.1f")
    o.num("n_comments", int(len(com)))
    o.num("n_excerpts", int(len(exc)))
    o.num("n_stance_bearing", int(len(sb_all)))
    o.num("n_coded", int(t.Coded.iloc[-1]))
    for s in STANCES:
        o.num(f"pct_{s}", round(100 * float((sb_all.stance == s).mean()), 1))
    for _, r in t.iterrows():
        if r.Docket != "Total":
            k = r.Docket.replace("-", "_")
            o.num(f"comments_{k}", int(r.Comments))
            o.num(f"excerpts_{k}", int(r.Excerpts))
    sec = com.sector.value_counts().rename_axis("Sector").reset_index(name="Comments")
    sec["Share %"] = 100 * sec.Comments / sec.Comments.sum()
    o.table(sec, "table1b_sectors", "Submitting sectors (comment level).", "%.1f")
    for _, r in sec.iterrows():
        o.num(f"sector_n_{r.Sector}", int(r.Comments))
        o.num(f"sector_pct_{r.Sector}", round(float(r["Share %"]), 1))


def table2_conformal(d: dict, o: Out, n_splits: int) -> pd.DataFrame:
    exc = d["excerpts"]
    sb = exc[exc.stance.isin(STANCES)].copy()
    ann = sb[sb.in_annotation_sample]
    if "in_training_pool" in sb:   # real corpus: the declared training pool only (sample_design.json)
        train = sb[sb.in_training_pool & ~sb.comment_id.isin(ann.comment_id)]
    else:                          # demo fixture
        train = sb[~sb.in_annotation_sample & ~sb.comment_id.isin(ann.comment_id)]
    clf = sc.train_stance_classifier(train.excerpt, train.stance.map(STANCE_IDX), seed=0)
    probs = clf.predict_proba(ann.excerpt.tolist())
    y = ann.stance.map(STANCE_IDX).to_numpy()
    groups = ann.sector.to_numpy()
    n_cal = len(ann) // 2
    res = sc.resampled_coverage(probs, y, groups=groups, n_splits=n_splits, n_cal=n_cal, seed=SEED)
    summ = sc.summarize_coverage(res)
    f1 = sc.macro_f1(y, probs)
    acc = float((probs.argmax(1) == y).mean())
    t = summ[["alpha", "nominal", "method", "mean_coverage", "sd_coverage", "p05_coverage", "mean_set_size",
              "singleton_rate", "worst_group", "worst_group_coverage", "worst_group_gap", "gate_pass"]].copy()
    t["method"] = t.method.map({"split_conformal": "Split conformal (LAC)", "naive_cumulative": "Uncalibrated cumulative-p",
                                "top1": "Top-1 (uncalibrated)"})
    o.table(t, "table2_conformal", f"Conformal stance coverage over {n_splits} random calibration/test splits "
            f"(n_cal={n_cal}, n_test={len(ann) - n_cal}).")
    cond = sc.sector_conditional_table(res)
    o.table(cond, "tableS1_sector_conditional_coverage", "Sector-conditional coverage of split-conformal sets.")
    res.to_csv(o.tables / "conformal_split_level.csv", index=False)
    o.num("n_train_excerpts", int(len(train)))
    o.num("n_train_comments", int(train.comment_id.nunique()))
    o.num("n_eval_excerpts", int(len(ann)))
    o.num("n_cal", int(n_cal))
    o.num("n_test", int(len(ann) - n_cal))
    o.num("n_splits", int(n_splits))
    o.num("macro_f1", round(f1, 3))
    o.num("top1_accuracy", round(acc, 3))
    for _, r in summ.iterrows():
        k = f"{r.method}_a{int(round(r.alpha * 100)):02d}"
        o.num(f"cov_{k}", round(float(r.mean_coverage), 3))
        o.num(f"size_{k}", round(float(r.mean_set_size), 2))
        o.num(f"p05_{k}", round(float(r.p05_coverage), 3))
        if r.method == "split_conformal":
            o.num(f"worstgroup_{k}", r.worst_group)
            o.num(f"worstgap_{k}", round(float(r.worst_group_gap), 3) if pd.notna(r.worst_group_gap) else None)
            o.num(f"singleton_{k}", round(float(r.singleton_rate), 3))
            o.num(f"empty_{k}", round(float(r.empty_rate), 3))
    o.num("all_gates_pass", bool(summ[summ.method == "split_conformal"].gate_pass.all()))
    # figure S1: coverage distributions
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    meths = ["split_conformal", "naive_cumulative", "top1"]
    labels = {"split_conformal": "Split conformal", "naive_cumulative": "Uncalibrated cum.-p", "top1": "Top-1"}
    colors = {"split_conformal": "#1b6ca8", "naive_cumulative": "#e69f00", "top1": "#999999"}
    for j, a in enumerate(sc.ALPHAS):
        for k, m in enumerate(meths):
            v = res[(res.alpha == a) & (res.method == m)].coverage
            bp = ax.boxplot(v, positions=[j * 4 + k], widths=0.7, patch_artist=True, showfliers=False)
            for p in bp["boxes"]:
                p.set_facecolor(colors[m]); p.set_alpha(0.8)
        ax.hlines(1 - a, j * 4 - 0.5, j * 4 + 2.5, colors="k", linestyles="--", lw=0.8)
    ax.set_xticks([j * 4 + 1 for j in range(3)], [f"α = {a:.2f}" for a in sc.ALPHAS])
    ax.set_ylabel("Empirical test coverage")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=colors[m]) for m in meths], [labels[m] for m in meths],
              frameon=False, ncol=3, loc="lower left", fontsize=7)
    o.figure(fig, "figS1_conformal_coverage")
    return res


def table2b_intercoder(d: dict, o: Out, n_splits: int) -> None:
    """Inter-coder robustness: second independent LLM coder on the annotation sample."""
    fp2 = PROC / "llm" / "second_coder_labels.csv"
    if d["demo"] or not fp2.exists():
        return
    from sklearn.metrics import cohen_kappa_score
    c2 = pd.read_csv(fp2)
    exc = d["excerpts"]
    ann = exc[exc.in_annotation_sample].copy()
    first = ann.set_index("excerpt_id").stance.fillna("No_Stance")
    m = c2.set_index("excerpt_id").join(first.rename("coder1"), how="inner")
    labs = list(STANCES) + ["No_Stance"]
    kappa = cohen_kappa_score(m.coder1, m.coder2_stance, labels=labs)
    agree = float((m.coder1 == m.coder2_stance).mean())
    cm = pd.crosstab(m.coder1, m.coder2_stance).reindex(index=labs, columns=labs, fill_value=0)
    cm.insert(0, "coder1 \\ coder2", cm.index)
    o.table(cm, "tableS4_intercoder_confusion", "Stance confusion matrix, coder 1 (rows) vs independent coder 2 "
            "(columns), annotation sample.", "%d")
    o.num("coder2_model", str(c2.model.iloc[0]))
    o.num("intercoder_n", int(len(m)))
    o.num("intercoder_kappa", round(float(kappa), 3))
    o.num("intercoder_agreement", round(agree, 3))
    # conformal re-evaluation with coder-2 labels as the evaluation truth (classifier unchanged)
    sb = exc[exc.stance.isin(STANCES)]
    train = sb[sb.in_training_pool & ~sb.comment_id.isin(ann.comment_id)]
    clf = sc.train_stance_classifier(train.excerpt, train.stance.map(STANCE_IDX), seed=0)
    ev = ann.merge(c2[["excerpt_id", "coder2_stance"]], on="excerpt_id")
    ev = ev[ev.coder2_stance.isin(STANCES)]
    probs = clf.predict_proba(ev.excerpt.tolist())
    y = ev.coder2_stance.map(STANCE_IDX).to_numpy()
    res = sc.resampled_coverage(probs, y, groups=ev.sector.to_numpy(), n_splits=n_splits, n_cal=len(ev) // 2, seed=SEED)
    summ = sc.summarize_coverage(res)
    summ = summ[summ.method == "split_conformal"]
    o.table(summ[["alpha", "nominal", "n_splits", "mean_coverage", "p05_coverage", "mean_set_size", "worst_group",
                  "worst_group_gap", "gate_pass"]], "table2b_conformal_coder2",
            f"Split-conformal coverage evaluated against independent coder-2 labels (n = {len(ev)}).")
    o.num("coder2_eval_n", int(len(ev)))
    o.num("coder2_top1_accuracy", round(float((probs.argmax(1) == y).mean()), 3))
    for _, r in summ.iterrows():
        k = f"a{int(round(r.alpha * 100)):02d}"
        o.num(f"cov_coder2_{k}", round(float(r.mean_coverage), 3))
        o.num(f"size_coder2_{k}", round(float(r.mean_set_size), 2))
    o.num("coder2_all_gates_pass", bool(summ.gate_pass.all()))


def table3_network(d: dict, o: Out, n_boot: int) -> None:
    ns = [s for s in d["node_sets"] if len(s) >= 2]
    node_df, mod_df = cn.bootstrap_metrics(ns, n_boot=n_boot, seed=SEED)
    o.table(node_df, "table3_network_centrality", f"Actor betweenness and strength with 95% bootstrap CIs "
            f"(B={n_boot} paper-level resamples).")
    o.table(mod_df, "table3b_modularity", "Louvain modularity of the actor co-authorship graph.")
    o.num("n_works_total", int(len(d["node_sets"])))
    o.num("n_multi_actor_works", int(len(ns)))
    fda_any = sum(any(x.startswith("FDA_") for x in s) for s in d["node_sets"])
    o.num("n_works_fda", int(fda_any))
    o.num("n_boot", int(n_boot))
    o.num("modularity", round(float(mod_df.modularity.iloc[0]), 3))
    o.num("modularity_lo", round(float(mod_df.modularity_lo.iloc[0]), 3))
    o.num("modularity_hi", round(float(mod_df.modularity_hi.iloc[0]), 3))
    o.num("n_communities", int(mod_df.n_communities.iloc[0]))
    top = node_df.iloc[0]
    o.num("top_bridge", top.node)
    for _, r in node_df.iterrows():
        o.num(f"btw_{r.node}", round(float(r.betweenness), 3))
        o.num(f"btwlo_{r.node}", round(float(r.betweenness_lo), 3))
        o.num(f"btwhi_{r.node}", round(float(r.betweenness_hi), 3))
        o.num(f"works_{r.node}", int(r.n_works))
    fda_rows = node_df[node_df.node.str.startswith("FDA_")]
    if len(fda_rows):
        o.num("top_fda_bridge", fda_rows.iloc[0].node)
    prof = center_profile(d["node_sets"], n_boot=n_boot)
    o.table(prof, "table3c_center_profiles", "Collaboration profile of each FDA unit: share of its works co-authored "
            f"with each partner class (95% bootstrap CI, B={n_boot}).", "%.3f")
    for _, r in prof.iterrows():
        k = f"{r.fda_unit}_{r.partner}"
        o.num(f"share_{k}", round(100 * float(r.share), 1))
        o.num(f"sharelo_{k}", round(100 * float(r.share_lo), 1))
        o.num(f"sharehi_{k}", round(100 * float(r.share_hi), 1))
        o.num(f"nworks_{r.fda_unit}", int(r.n_works))
    # Figure 1
    g = cn.graph_from_node_sets(ns)
    pos = nx.spring_layout(g, weight="weight", seed=SEED, k=1.2)
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    btw = dict(zip(node_df.node, node_df.betweenness))
    wmax = max(dd["weight"] for *_, dd in g.edges(data=True))
    nx.draw_networkx_edges(g, pos, ax=ax, width=[0.3 + 5 * dd["weight"] / wmax for *_, dd in g.edges(data=True)],
                           edge_color="#9aa5b1", alpha=0.6)
    col = ["#c0392b" if n.startswith("FDA_") else "#1b6ca8" if n in ("NIH_NIEHS_NTP", "NIH_Other", "US_EPA",
           "Gov_Other_US") else "#27ae60" if n in ("EMA", "Intl_Regulator", "Gov_Other_Intl") else "#7f8c8d" for n in g]
    sizes = [150 + 3000 * btw.get(n, 0) for n in g]
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=col, node_size=sizes, edgecolors="white", linewidths=0.8)
    nx.draw_networkx_labels(g, pos, ax=ax, font_size=6.5)
    ax.set_axis_off()
    ax.legend([plt.Line2D([], [], marker="o", ls="", color=c, ms=7) for c in ("#c0392b", "#1b6ca8", "#27ae60", "#7f8c8d")],
              ["FDA Centers", "Other US government", "EMA / international regulators", "Academia / industry / other"],
              frameon=False, loc="lower left", fontsize=7)
    ax.set_title("Node size ∝ weighted betweenness; edge width ∝ co-authored works", fontsize=8)
    o.figure(fig, "fig1_collaboration_network")


PARTNERS = {"Other_FDA_unit": None, "NIH_EPA": {"NIH_NIEHS_NTP", "NIH_Other", "US_EPA"},
            "EMA_IntlRegulator": {"EMA", "Intl_Regulator"}, "Academia": {"Academia_US", "Academia_Intl"},
            "Industry": {"Industry"}}
FDA_UNITS = ("FDA_NCTR", "FDA_CDER", "FDA_CDRH", "FDA_CBER", "FDA_Other")


def center_profile(node_sets, n_boot: int = 1000, seed: int = SEED) -> pd.DataFrame:
    """For each FDA unit, share of its works that include each partner class."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in FDA_UNITS:
        sets = [s for s in node_sets if u in s]
        if not sets:
            continue
        for p, members in PARTNERS.items():
            if members is None:
                hit = np.array([any(x.startswith("FDA_") and x not in (u, "FDA_Unspecified") for x in s) for s in sets])
            else:
                hit = np.array([bool(members & set(s)) for s in sets])
            boots = [hit[rng.integers(0, len(hit), len(hit))].mean() for _ in range(n_boot)]
            rows.append({"fda_unit": u, "partner": p, "n_works": len(sets), "n_with_partner": int(hit.sum()),
                         "share": hit.mean(), "share_lo": np.quantile(boots, 0.025), "share_hi": np.quantile(boots, 0.975)})
    return pd.DataFrame(rows)


def figure2_friction(d: dict, o: Out) -> None:
    exc = d["excerpts"]
    sb = exc[exc.stance.isin(STANCES)].copy()
    sb = sb.explode("barriers").dropna(subset=["barriers"])
    sb["concern"] = (sb.stance == "Concern_Opposition").astype(float)
    sb["support"] = (sb.stance == "Support").astype(float)
    sb["conditional"] = (sb.stance == "Conditional_Revision").astype(float)
    sb["friction"] = sb.concern - sb.support          # net friction index in [-1, 1]
    sectors = [s for s in SECTOR_SHORT if s in set(sb.sector)]
    agg = sb.groupby(["sector", "barriers"]).agg(n=("friction", "size"), friction=("friction", "mean"),
                                                 support=("support", "mean"), conditional=("conditional", "mean"),
                                                 concern=("concern", "mean")).reset_index()
    agg.rename(columns={"barriers": "barrier"}, inplace=True)
    o.table(agg, "tableS2_friction_matrix", "Sector x barrier stance shares and net friction index "
            "(share Concern_Opposition minus share Support; Conditional_Revision neutral).")
    mat = agg.pivot(index="sector", columns="barrier", values="friction").reindex(index=sectors, columns=list(BARRIERS))
    nmat = agg.pivot(index="sector", columns="barrier", values="n").reindex(index=sectors, columns=list(BARRIERS))
    keep_rows = [i for i, sct in enumerate(sectors) if (nmat.iloc[i].fillna(0) >= 5).any()]
    mat, nmat = mat.iloc[keep_rows], nmat.iloc[keep_rows]
    sectors = [sectors[i] for i in keep_rows]
    fig, ax = plt.subplots(figsize=(6.8, 0.45 * len(sectors) + 1.4))
    masked = np.ma.masked_where((nmat.fillna(0) < 5).to_numpy(), mat.to_numpy())
    im = ax.imshow(masked, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(len(sectors)):
        for j in range(len(BARRIERS)):
            n = nmat.iat[i, j]
            if pd.notna(n) and n >= 5:
                ax.text(j, i, f"{mat.iat[i, j]:+.2f}\n(n={int(n)})", ha="center", va="center", fontsize=6,
                        color="white" if abs(mat.iat[i, j]) > 0.6 else "black")
            else:
                ax.text(j, i, "n<5", ha="center", va="center", fontsize=5.5, color="#999999")
    ax.set_xticks(range(len(BARRIERS)), [b.replace("_", " ") for b in BARRIERS], rotation=30, ha="right")
    ax.set_yticks(range(len(sectors)), [SECTOR_SHORT[s] for s in sectors])
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("Net friction (concern share - support share)")
    o.figure(fig, "fig2_friction_heatmap")
    # quote: highest-friction cell with n>=10
    big = agg[agg.n >= 10].sort_values("friction", ascending=False)
    if len(big):
        for tag, r in (("max", big.iloc[0]), ("min", big.iloc[-1])):
            o.num(f"{tag}_friction_sector", r.sector)
            o.num(f"{tag}_friction_barrier", r.barrier)
            o.num(f"{tag}_friction_value", round(float(r.friction), 2))
            o.num(f"{tag}_friction_n", int(r.n))
    for _, r in agg[agg.n >= 10].iterrows():
        o.num(f"fric_{r.sector}_{r.barrier}", round(float(r.friction), 2))
        o.num(f"fricn_{r.sector}_{r.barrier}", int(r.n))
    bshare = sb.groupby("barriers").size().sort_values(ascending=False)
    sbx = exc[exc.stance.isin(STANCES)]
    for sct, dd in sbx.groupby("sector"):
        for st_ in STANCES:
            o.num(f"stance_{sct}_{st_}", round(100 * float((dd.stance == st_).mean()), 1))
        o.num(f"stance_n_{sct}", int(len(dd)))
    for dk, dd in sbx.groupby("docket_id"):
        for st_ in STANCES:
            o.num(f"stance_{dk.replace('-', '_')}_{st_}", round(100 * float((dd.stance == st_).mean()), 1))
    for b_, n_ in bshare.items():
        o.num(f"barrier_n_{b_}", int(n_))
    o.num("top_barrier", bshare.index[0])
    o.num("top_barrier_n", int(bshare.iloc[0]))
    stance_by_sector = (exc[exc.stance.isin(STANCES)].groupby("sector").stance.value_counts(normalize=True)
                        .unstack(fill_value=0).reindex(columns=list(STANCES)).reset_index())
    o.table(stance_by_sector, "tableS3_stance_by_sector", "Stance distribution by sector (excerpt level).")


def figure3_lag(d: dict, o: Out) -> None:
    cutoff = d["meta"].get("cutoff", "2026-12-10")
    lag = gl.build_lag_table(d["lag"], cutoff=cutoff)
    summ, fitters = gl.km_by_group(lag)
    test = gl.compare_tracks(lag)
    o.table(summ, "table4_guidance_lag", "Kaplan-Meier workshop-to-draft-guidance translation lag (months).", "%.2f")
    o.table(pd.DataFrame([test]), "table4b_logrank", "Two-sided log-rank test, AI/ML vs NAMs.", "%.4f")
    lag.to_csv(o.tables / "lag_unit_level.csv", index=False)
    for _, r in summ.iterrows():
        g = r.group
        o.num(f"lag_n_{g}", int(r.n))
        o.num(f"lag_events_{g}", int(r.events))
        o.num(f"lag_median_{g}", None if np.isinf(r.median_months) else round(float(r.median_months), 1))
        o.num(f"lag_medlo_{g}", None if not np.isfinite(r.median_lo) else round(float(r.median_lo), 1))
        o.num(f"lag_medhi_{g}", None if not np.isfinite(r.median_hi) else round(float(r.median_hi), 1))
        o.num(f"lag_p24_{g}", round(100 * float(r.p_translated_24m), 1))
    # sensitivity analyses: direct-only links and the original (unreviewed) LLM links
    sens_rows = []
    for variant, col in (("primary_reviewed", "guidance_date"), ("direct_only", "direct_guidance_date"),
                         ("llm_unreviewed", "llm_guidance_date")):
        if col not in d["lag"]:
            continue
        dv = d["lag"].copy()
        dv["guidance_date"] = dv[col]
        lv = gl.build_lag_table(dv, cutoff=cutoff)
        sv, _ = gl.km_by_group(lv)
        tv = gl.compare_tracks(lv)
        for _, r in sv.iterrows():
            sens_rows.append({"variant": variant, "track": r.group, "n": r.n, "events": r.events,
                              "median_months": r.median_months, "median_lo": r.median_lo, "median_hi": r.median_hi,
                              "logrank_chi2": tv["test_statistic"], "logrank_p": tv["p_value"]})
            o.num(f"lagS_{variant}_events_{r.group}", int(r.events))
            o.num(f"lagS_{variant}_median_{r.group}", None if np.isinf(r.median_months) else round(float(r.median_months), 1))
        o.num(f"lagS_{variant}_p", round(tv["p_value"], 3))
    if sens_rows:
        o.table(pd.DataFrame(sens_rows), "table4c_lag_sensitivity", "Engagement-to-guidance lag under alternative "
                "linkage definitions.", "%.3f")
    if "llm_guidance_doc" in d["lag"]:
        o.num("n_links_changed", int((d["lag"].guidance_doc.fillna("") != d["lag"].llm_guidance_doc.fillna("")).sum()))
    o.num("logrank_chi2", round(test["test_statistic"], 2))
    o.num("logrank_p", round(test["p_value"], 3))
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    colors = {"AI_ML": "#1b6ca8", "NAMs": "#c0392b"}
    for g, kmf in fitters.items():
        sf = kmf.survival_function_
        ci = kmf.confidence_interval_survival_function_
        ax.step(sf.index, 1 - sf.iloc[:, 0], where="post", color=colors.get(g), label=f"{g.replace('_', '/')} (n={len(kmf.durations)})")
        ax.fill_between(ci.index, 1 - ci.iloc[:, 1], 1 - ci.iloc[:, 0], step="post", color=colors.get(g), alpha=0.15)
        cens = lag[(lag.track == g) & (~lag.event)]
        ax.plot(cens.duration_months, 1 - kmf.survival_function_at_times(cens.duration_months).values, "|",
                color=colors.get(g), ms=6)
    ax.set_xlabel("Months from workshop notice")
    ax.set_ylabel("Cumulative probability of linked draft guidance")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.text(0.98, 0.04, f"log-rank p = {test['p_value']:.3f}", transform=ax.transAxes, ha="right", fontsize=7)
    o.figure(fig, "fig3_km_guidance_lag")


# --------------------------------------------------------------------- render
def render_manuscript(numbers: dict, template: Path, out: Path) -> None:
    txt = template.read_text(encoding="utf-8")
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", txt)) - set(numbers))
    if missing:
        raise KeyError(f"manuscript template references unknown numbers: {missing}")

    def fmt(v):
        if v is None:
            return "not reached"
        if isinstance(v, float):
            return f"{v:,.3f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:,.1f}"
        if isinstance(v, int):
            return f"{v:,}"
        return str(v).replace("_", " ") if isinstance(v, str) and v.count("_") and " " not in v else str(v)
    out.write_text(re.sub(r"\{\{(\w+)\}\}", lambda m: fmt(numbers[m.group(1)]), txt), encoding="utf-8")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="use the synthetic offline fixture")
    ap.add_argument("--n-splits", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=None, help="output base dir (default manuscript/ or manuscript/demo/)")
    a = ap.parse_args(argv)
    base = Path(a.out) if a.out else ROOT / "manuscript" / ("demo" if a.demo else "")
    o = Out(base)
    d = load_inputs(a.demo)
    d["excerpts"], source = attach_labels(d["excerpts"])
    if a.demo:
        source = "synthetic"
    o.num("label_source", source)
    o.num("data_mode", "demo" if a.demo else "real")
    o.num("cutoff", d["meta"].get("cutoff"))
    o.num("label_model", d["meta"].get("label_model"))
    o.num("prompt_version", d["meta"].get("prompt_version"))
    for k, v in d["meta"].items():
        if isinstance(v, (int, float, str)) and k not in o.numbers:
            o.num(k, v)
    table1_corpus(d, o)
    table2_conformal(d, o, a.n_splits)
    table2b_intercoder(d, o, a.n_splits)
    table3_network(d, o, a.n_boot)
    figure2_friction(d, o)
    figure3_lag(d, o)
    (o.tables / "numbers.json").write_text(json.dumps(o.numbers, indent=1, default=str), encoding="utf-8")
    tpl = ROOT / "manuscript" / "paper1_template.md"
    if tpl.exists() and not a.demo:
        render_manuscript(o.numbers, tpl, ROOT / "manuscript" / "paper1_draft.md")
    print(f"[reproduce_paper] mode={'demo' if a.demo else 'real'} labels={source} -> {base}")
    return o.numbers


if __name__ == "__main__":
    main()
