import numpy as np
import pandas as pd
import pytest

from regsci_atlas.analytics.collab_network import (
    assign_node, bootstrap_metrics, graph_from_node_sets, graph_metrics, work_node_set)
from regsci_atlas.analytics.guidance_lag import build_lag_table, compare_tracks, km_by_group

PATH = [frozenset({"A", "B"}), frozenset({"B", "C"}), frozenset({"C", "D"})]


def test_path_graph_betweenness_deterministic():
    m = graph_metrics(graph_from_node_sets(PATH))
    # path A-B-C-D: normalised betweenness of B and C = 2/3, endpoints 0
    assert m["betweenness"]["B"] == pytest.approx(2 / 3)
    assert m["betweenness"]["C"] == pytest.approx(2 / 3)
    assert m["betweenness"]["A"] == 0.0


def test_bootstrap_reproducible_and_bounds():
    sets = PATH * 5 + [frozenset({"A", "B", "C"})]
    a1, m1 = bootstrap_metrics(sets, n_boot=50, seed=11)
    a2, m2 = bootstrap_metrics(sets, n_boot=50, seed=11)
    pd.testing.assert_frame_equal(a1, a2)
    assert (a1.betweenness_lo <= a1.betweenness_hi).all()
    assert m1.modularity_lo.iloc[0] <= m1.modularity_hi.iloc[0]


def test_assign_node_lineage():
    nctr = {"id": "https://openalex.org/I1304557061",
            "lineage": ["https://openalex.org/I1299022934", "https://openalex.org/I1304557061",
                        "https://openalex.org/I1320320070"]}
    assert assign_node(nctr) == "FDA_NCTR"
    assert assign_node({"id": "x", "type": "education", "country_code": "DE"}) == "Academia_Intl"
    w = {"authorships": [{"institutions": [nctr]}, {"institutions": [{"id": "y", "type": "company"}]}]}
    assert work_node_set(w) == frozenset({"FDA_NCTR", "Industry"})


def test_km_and_logrank_known_values():
    df = pd.DataFrame({
        "workshop_date": ["2020-01-01"] * 6,
        "guidance_date": ["2020-07-01", "2021-01-01", None, "2020-04-01", "2020-05-01", None],
        "track": ["AI_ML"] * 3 + ["NAMs"] * 3})
    lag = build_lag_table(df, cutoff="2022-01-01")
    assert lag.event.sum() == 4
    summ, _ = km_by_group(lag)
    nams = summ.set_index("group").loc["NAMs"]
    assert nams.median_months == pytest.approx(lag.duration_months.iloc[4])
    t = compare_tracks(lag)
    assert 0 <= t["p_value"] <= 1


def test_negative_lag_raises():
    df = pd.DataFrame({"workshop_date": ["2021-01-01"], "guidance_date": ["2020-01-01"], "track": ["AI_ML"]})
    with pytest.raises(ValueError):
        build_lag_table(df, cutoff="2022-01-01")
