"""Cross-agency collaboration graph & bootstrap bridging centrality.

Nodes are *organisational actors* (FDA Centers, NIH, EPA, EMA, other
regulators, academia, industry, ...).  Each OpenAlex work contributes a clique
on the distinct actors among its authorships; edge weight = number of
co-authored works.  Weighted betweenness uses distance = 1 / weight (strong
ties are short paths).  Uncertainty: non-parametric bootstrap over *works*
(each resample redraws the paper-level edge sets with replacement, i.e. an
edge-set resample that respects within-paper dependence), B = 1000.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

FDA = "I1320320070"
NIH = "I1299303238"
LINEAGE_NODES = {  # checked against OpenAlex institutions endpoint, 2026-12
    "I1304557061": "FDA_NCTR",
    "I1333606569": "FDA_CDER",
    "I1335686170": "FDA_CDRH",
    "I1318287680": "FDA_CBER",
    "I4210095140": "NIH_NIEHS_NTP",   # home of NICEATM, ICCVAM secretariat
    "I1297934274": "EMA",
}
FDA_CENTERS = ("FDA_NCTR", "FDA_CDER", "FDA_CDRH", "FDA_CBER", "FDA_Other", "FDA_Unspecified")
OTHER_REGULATOR_TERMS = ("health canada", "pharmaceuticals and medical devices agency", "medicines and healthcare",
                         "therapeutic goods", "swissmedic", "national medical products", "anvisa",
                         "paul-ehrlich", "bfarm", "agence nationale de sécurité", "danish medicines",
                         "medicines evaluation board", "european food safety", "ich ")


def assign_node(inst: dict) -> str:
    """Map one OpenAlex authorship institution to an actor node."""
    iid = (inst.get("id") or "").rsplit("/", 1)[-1]
    lineage = [x.rsplit("/", 1)[-1] for x in (inst.get("lineage") or [])] or [iid]
    for lid, node in LINEAGE_NODES.items():
        if lid in lineage:
            return node
    name = (inst.get("display_name") or "").lower()
    if FDA in lineage:
        # the bare parent record carries no sub-unit information
        return "FDA_Unspecified" if lineage == [FDA] or iid == FDA else "FDA_Other"
    if NIH in lineage:
        return "NIH_Other"
    if "environmental protection agency" in name:
        return "US_EPA"
    if any(t in name for t in OTHER_REGULATOR_TERMS):
        return "Intl_Regulator"
    typ = inst.get("type") or ""
    country = inst.get("country_code") or ""
    if typ == "education":
        return "Academia_US" if country == "US" else "Academia_Intl"
    if typ == "company":
        return "Industry"
    if typ == "healthcare":
        return "Health_System"
    if typ == "government":
        return "Gov_Other_US" if country == "US" else "Gov_Other_Intl"
    if typ in ("nonprofit", "facility", "archive", "funder", "other"):
        return "Nonprofit_Other"
    return "Unknown"


EXCLUDED_WORK_TYPES = {"editorial", "dataset", "erratum", "paratext", "letter", "retraction"}


def work_node_set(work: dict) -> frozenset[str]:
    """Distinct actors on a work.  Within one authorship, the generic FDA
    parent record is dropped when a specific FDA unit is also listed (OpenAlex
    routinely attaches both); across the work, ``FDA_Unspecified`` is dropped
    when any specific FDA unit is present."""
    nodes = set()
    for au in work.get("authorships") or []:
        an = {assign_node(inst) for inst in au.get("institutions") or []} - {"Unknown"}
        if "FDA_Unspecified" in an and any(n.startswith("FDA_") and n != "FDA_Unspecified" for n in an):
            an.discard("FDA_Unspecified")
        nodes |= an
    if "FDA_Unspecified" in nodes and any(n.startswith("FDA_") and n != "FDA_Unspecified" for n in nodes):
        nodes.discard("FDA_Unspecified")
    return frozenset(nodes)


def build_agency_graph(edges: list[tuple[str, str, float]]) -> nx.Graph:
    g = nx.Graph()
    for u, v, w in edges:
        if g.has_edge(u, v):
            g[u][v]["weight"] += w
        else:
            g.add_edge(u, v, weight=w)
    return g


def graph_from_node_sets(node_sets, all_nodes=None) -> nx.Graph:
    c = Counter()
    for s in node_sets:
        for u, v in combinations(sorted(s), 2):
            c[(u, v)] += 1
    g = build_agency_graph([(u, v, float(w)) for (u, v), w in c.items()])
    for n in all_nodes or []:
        g.add_node(n)
    for u, v, d in g.edges(data=True):
        d["distance"] = 1.0 / d["weight"]
    return g


def graph_metrics(g: nx.Graph, seed: int = 0) -> dict:
    """Weighted betweenness (normalised), weighted degree and Louvain modularity."""
    if g.number_of_edges() == 0:
        return {"betweenness": {n: 0.0 for n in g}, "strength": {n: 0.0 for n in g},
                "modularity": np.nan, "communities": []}
    bc = nx.betweenness_centrality(g, weight="distance", normalized=True)
    strength = dict(g.degree(weight="weight"))
    comms = nx.community.louvain_communities(g, weight="weight", seed=seed)
    mod = nx.community.modularity(g, comms, weight="weight")
    return {"betweenness": bc, "strength": strength, "modularity": float(mod),
            "communities": [sorted(c) for c in comms]}


def bootstrap_metrics(node_sets, n_boot: int = 1000, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paper-level bootstrap.  Returns (per-node betweenness/strength CIs,
    modularity distribution summary)."""
    node_sets = [s for s in node_sets if len(s) >= 2]
    all_nodes = sorted(set().union(*node_sets)) if node_sets else []
    rng = np.random.default_rng(seed)
    point = graph_metrics(graph_from_node_sets(node_sets, all_nodes), seed=seed)
    bc_draws = {n: [] for n in all_nodes}
    st_draws = {n: [] for n in all_nodes}
    mods = []
    m = len(node_sets)
    for b in range(n_boot):
        idx = rng.integers(0, m, size=m)
        g = graph_from_node_sets([node_sets[i] for i in idx], all_nodes)
        met = graph_metrics(g, seed=seed + b + 1)
        for n in all_nodes:
            bc_draws[n].append(met["betweenness"].get(n, 0.0))
            st_draws[n].append(met["strength"].get(n, 0.0))
        mods.append(met["modularity"])
    rows = []
    for n in all_nodes:
        bd, sd = np.array(bc_draws[n]), np.array(st_draws[n])
        rows.append({"node": n, "betweenness": point["betweenness"].get(n, 0.0),
                     "betweenness_lo": np.quantile(bd, 0.025), "betweenness_hi": np.quantile(bd, 0.975),
                     "strength": point["strength"].get(n, 0.0),
                     "strength_lo": np.quantile(sd, 0.025), "strength_hi": np.quantile(sd, 0.975),
                     "n_works": sum(n in s for s in node_sets)})
    node_df = pd.DataFrame(rows).sort_values("betweenness", ascending=False).reset_index(drop=True)
    mods = np.array(mods, dtype=float)
    mod_df = pd.DataFrame([{"modularity": point["modularity"], "modularity_lo": np.nanquantile(mods, 0.025),
                            "modularity_hi": np.nanquantile(mods, 0.975), "n_boot": n_boot,
                            "n_multi_actor_works": m, "n_communities": len(point["communities"]),
                            "communities": " | ".join(",".join(c) for c in point["communities"])}])
    return node_df, mod_df


def stakeholder_topic_bipartite(excerpts: pd.DataFrame, sector_col: str = "sector",
                                barrier_col: str = "barriers") -> nx.Graph:
    """Bipartite sector-barrier graph; edge weight = number of excerpts."""
    g = nx.Graph()
    for _, r in excerpts.iterrows():
        for b in r[barrier_col] or []:
            s = f"sector:{r[sector_col]}"
            t = f"topic:{b}"
            g.add_node(s, bipartite=0)
            g.add_node(t, bipartite=1)
            g.add_edge(s, t, weight=g[s][t]["weight"] + 1 if g.has_edge(s, t) else 1)
    return g
