"""Results that a server cuts short, or that come from the wrong place."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

import connecto as co
from connecto.backends.cave import query as q
from connecto.backends.cave.dataset import CAVEDataset
from connecto.core.spec import AnnotationSource
from connecto.servers import upstream_errors
from connecto.sources.clio import fetch_clio

CAP = 100


class Materialize:
    """Like the real one: at most CAP rows, in any order, and a header if cut short."""

    def __init__(self, table, *, has_ids=True, moved=(), own_cap=CAP):
        self.table, self.has_ids, self.own_cap = table, has_ids, own_cap
        self.moved = moved  # rows that are another neuron's by now, in a live query
        self.session = requests.Session()
        self.rng = np.random.default_rng(0)
        self.n_queries = 0

    def query_table(self, name, *, log_warning=True, **kwargs):
        return self.query_view(name, **kwargs)

    def query_view(
        self, name, *, filter_in_dict=None, filter_greater_equal_dict=None,
        filter_less_dict=None, limit=None, metadata=True, select_columns=None,
        materialization_version=None,
    ):
        self.n_queries += 1
        df = self.table
        if not self.has_ids and filter_greater_equal_dict:
            response = SimpleNamespace(status_code=500)
            raise requests.HTTPError("no such column: id", response=response)
        for col, values in (filter_in_dict or {}).items():
            df = df[df[col].isin(values)]
        for col, value in (filter_greater_equal_dict or {}).items():
            df = df[df[col] >= value]
        for col, value in (filter_less_dict or {}).items():
            df = df[df[col] < value]
        df = df.sample(frac=1, random_state=self.rng)

        cap = min(self.own_cap, limit or self.own_cap)
        headers = {}
        if len(df) >= cap:
            headers["Warning"] = f'201 - "Limited query to {cap} rows'
        for hook in self.session.hooks["response"]:
            hook(SimpleNamespace(headers=headers))
        df = df.head(cap)
        if select_columns:
            df = df[select_columns]
        if len(self.moved):
            # As caveclient does: filter again what came back, with the same filters
            df = df[~df["id"].isin(self.moved)]
        return df.reset_index(drop=True)


def synapses(n=2_000, neurons=40):
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        # With gaps, and far from 0, as in a real table
        "id": np.sort(rng.choice(np.arange(10**6, 3 * 10**6), n, replace=False)),
        "pre": rng.integers(0, neurons, n) + 720575940600000000,
        "post": rng.integers(0, neurons, n) + 720575940600000000,
    })


def assert_same_rows(got, want):
    got, want = (d.sort_values("id", ignore_index=True) for d in (got, want))
    pd.testing.assert_frame_equal(got, want)


@pytest.mark.parametrize("is_view", [False, True])
def test_many_neurons_are_split(is_view):
    table = synapses()
    mat = Materialize(table)
    ids = table["pre"].unique()[:30]
    got = q.query(mat, "syn", is_view=is_view, filter_in_dict={"pre": ids})
    assert_same_rows(got, table[table["pre"].isin(ids)])


def test_ids_given_twice_do_not_return_rows_twice():
    table = synapses()
    ids = table["pre"].unique()
    got = q.query(Materialize(table), "syn", filter_in_dict={"pre": [*ids, *ids[::-1]]})
    assert_same_rows(got, table)


def test_a_single_neuron_over_the_cap_is_split_by_row_id():
    table = synapses(neurons=2)
    one = table["pre"].iloc[0]
    got = q.query(Materialize(table), "syn", filter_in_dict={"pre": [one]})
    assert_same_rows(got, table[table["pre"] == one])


@pytest.mark.parametrize("n", [101, 150, 250, 390, 1_000])
def test_a_single_neuron_just_over_the_cap(n):
    """Whether or not the first range of IDs is cut short too."""
    rng = np.random.default_rng(0)
    table = pd.DataFrame({
        "id": np.sort(rng.choice(200_000, n, replace=False)), "pre": 7, "post": 8,
    })
    got = q.query(Materialize(table), "syn", filter_in_dict={"pre": [7]})
    assert_same_rows(got, table)


def test_live_queries_that_lose_rows_after_the_cap():
    """caveclient asks for a neuron as it was, and drops what was split off since. A
    range without any rows left does not mean that there are none after it."""
    table = synapses(neurons=1)
    # All but the first and the last few
    moved = table["id"].iloc[100:-3].to_numpy()
    mat = Materialize(table, moved=moved)
    columns = ["pre", "post"]
    one = table["pre"].iloc[:1]
    got = q.query(mat, "syn", filter_in_dict={"pre": one})
    assert_same_rows(got, table[~table["id"].isin(moved)])

    # Also without the row IDs, which are needed on the way but were not asked for
    got = q.query(
        Materialize(table), "syn", filter_in_dict={"pre": one}, select_columns=columns
    )
    assert len(got) == len(table) and list(got.columns) == columns


def test_views_can_call_their_row_ids_something_else():
    table = synapses(neurons=1).rename(columns={"id": "synapse_id"})
    got = q.query(
        Materialize(table), "nt", is_view=True, row_id="synapse_id",
        filter_in_dict={"pre": table["pre"].iloc[:1]},
    )
    assert len(got) == got["synapse_id"].nunique() == len(table)


def test_the_longer_of_two_filters_is_split():
    table = synapses(neurons=6)
    pre, post = table["pre"].unique()[:1], table["post"].unique()
    got = q.query(Materialize(table), "syn", filter_in_dict={"pre": pre, "post": post})
    assert_same_rows(got, table[table["pre"].isin(pre)])


def test_no_filter():
    table = synapses()
    assert_same_rows(q.query(Materialize(table), "syn"), table)


def test_a_result_that_fits_takes_one_query():
    table = synapses(n=50)
    mat = Materialize(table)
    assert_same_rows(q.query(mat, "syn"), table)
    assert mat.n_queries == 1


def test_no_rows_at_all():
    got = q.query(Materialize(synapses()), "syn", filter_in_dict={"pre": [1, 2]})
    assert got.empty and list(got.columns) == ["id", "pre", "post"]


def test_what_cannot_be_split_raises():
    """An edge view has no row IDs. Part of the edges must not pass for all of them."""
    table = synapses(neurons=2)
    mat = Materialize(table, has_ids=False)
    with pytest.raises(co.IncompleteResultError, match="over that limit"):
        q.query(mat, "edges", is_view=True, filter_in_dict={"pre": table["pre"].iloc[:1]})


def test_what_cannot_be_split_may_still_fit_the_services_own_limit(monkeypatch):
    monkeypatch.setattr(q._ask, "__kwdefaults__", {"limit": 50})
    table = synapses(n=80, neurons=1)
    mat = Materialize(table, has_ids=False)
    got = q.query(mat, "edges", is_view=True, filter_in_dict={"pre": table["pre"].iloc[:1]})
    assert_same_rows(got, table)


def test_parts_that_would_be_cut_short_are_not_asked_for():
    """Once some parts are in, it is clear how many rows to expect of the others."""
    table = synapses(n=4_000, neurons=64)
    mat = Materialize(table)
    assert_same_rows(q.query(mat, "syn", filter_in_dict={"pre": table["pre"].unique()}), table)
    # 64 parts of one neuron each, and 3 queries to find out: 64, 16 and 4 neurons
    assert mat.n_queries == 64 + 3


def test_nothing_in_connecto_asks_cave_directly():
    """Results can only be relied on if they come through `query`."""
    root = Path(co.__file__).parent
    calls = re.compile(r"\.(query_table|query_view|synapse_query|live_live_query|live_query)\(")
    found = [p.name for p in root.rglob("*.py") if calls.search(p.read_text("utf-8"))]
    assert found == ["query.py"]


def test_edges_are_complete():
    """The whole way through the backend, and counted correctly."""
    table = synapses().rename(columns={"pre": "pre_pt_root_id", "post": "post_pt_root_id"})
    ids = table["pre_pt_root_id"].unique()

    class Client:
        materialize = Materialize(table)
        materialize.get_tables = lambda version: ["syn"]

    class DS(CAVEDataset):
        client = Client()
        _backend = SimpleNamespace(
            edge_view=None, synapse_table="syn", live_synapse_table=None
        )

        def __init__(self):
            pass

    ds = DS()
    version = co.Version(1, "cave")

    edges = ds._fetch_edges(ids, None, version, by_roi=False, min_weight=1, rois=None)
    want = table.groupby(["pre_pt_root_id", "post_pt_root_id"]).size()
    got = edges.set_index(["pre_pt_root_id", "post_pt_root_id"])["n_syn"].sort_index()
    pd.testing.assert_series_equal(got, want, check_names=False)


# ------------------------------------------------------------------------- clio


@pytest.fixture
def clio(monkeypatch):
    """clio-py, as far as it matters: the dataset belongs to the client, and other
    arguments of `fetch_annotations` are filters."""
    tables = {"CNS": pd.DataFrame({
        "bodyid": [1, 2], "type": ["A", None], "flywire_type": ["X", "Y"],
        "soma_side": ["L", None], "root_side": [None, "R"], "consensus_nt": ["gaba", None],
    })}

    client = ModuleType("clio.client")
    client.DEFAULT_CLIO_CLIENT, client.CLIO_CLIENTS = None, {}

    class Client:
        def __init__(self, dataset=None, token=None):
            if dataset not in tables:
                raise RuntimeError(f"Dataset {dataset!r} does not exist")
            self.dataset = dataset
            if client.DEFAULT_CLIO_CLIENT is None:
                client.DEFAULT_CLIO_CLIENT = client.CLIO_CLIENTS["thread"] = self

    client.Client = Client

    def fetch_annotations(bodyid=None, *, client=None, **filters):
        df = tables[client.dataset]
        for col, value in filters.items():
            df = df[df[col] == value] if col in df else df.iloc[:0]
        return df

    module = ModuleType("clio")
    module.client, module.tables = client, tables
    module.fetch_annotations = fetch_annotations
    monkeypatch.setitem(sys.modules, "clio.client", client)
    monkeypatch.setitem(sys.modules, "clio", module)
    return module


def test_clio_annotations(clio):
    from connecto.core.schemas import normalize_annotations

    ds = co.MaleCNS(annotations="clio")
    src = ds._annotation_source
    raw = fetch_clio(src, ds, None)
    assert len(raw) == 2

    ann = normalize_annotations(
        raw, ds, id_column=src.id_column, fields=ds._annotation_fields(src), version="v1"
    )
    assert ann["type"].tolist() == ["A", "Y"]
    assert ann["side"].tolist() == ["left", "right"]
    assert ann["nt"].iloc[0] == "gaba"


def test_the_users_default_clio_client_is_left_alone(clio):
    src = co.get_spec("malecns").annotation_source("clio")
    fetch_clio(src, SimpleNamespace(label="x"), None)
    assert clio.client.DEFAULT_CLIO_CLIENT is None and not clio.client.CLIO_CLIENTS

    theirs = clio.client.Client("CNS")
    fetch_clio(src, SimpleNamespace(label="x"), None)
    assert clio.client.DEFAULT_CLIO_CLIENT is theirs


def test_clio_without_annotations_raises(clio):
    clio.tables["CNS"] = clio.tables["CNS"].iloc[:0]
    src = co.get_spec("malecns").annotation_source("clio")
    with pytest.raises(co.IncompleteResultError, match="no annotations"):
        fetch_clio(src, SimpleNamespace(label="x"), None)


def test_a_rejected_clio_token_is_not_blamed_on_neuprint(clio):
    def refuse(**kwargs):
        raise requests.HTTPError(response=SimpleNamespace(status_code=401, url="x"))

    clio.client.Client = refuse
    ds = co.MaleCNS(annotations="clio")
    # The outer one is what `annotations.get` puts around every call
    with pytest.raises(co.ConnectoAuthError) as e, upstream_errors("neuprint"):
        fetch_clio(ds._annotation_source, ds, None)
    assert e.value.service == "clio" and "neuprint" not in str(e.value).lower()


def test_live_edges_cannot_be_cached(monkeypatch):
    ds = co.MICrONS()
    live = SimpleNamespace(is_live=True)
    monkeypatch.setattr(type(ds), "_resolve_version_arg", lambda self, v: live)
    monkeypatch.setattr(type(ds), "ids", lambda self, x, version=None: np.array([1]))
    with pytest.raises(co.CapabilityError, match="not cached"):
        ds.connectivity.edges(1, cache=True)


def test_cave_table_is_read_at_the_version_asked_for(monkeypatch):
    from connecto.sources.cave_table import fetch_cave_table

    ds = co.MICrONS()
    asked = []
    monkeypatch.setattr(type(ds), "_query", lambda self, name, **kw: asked.append(kw))
    version = SimpleNamespace(is_live=False, value=943)
    fetch_cave_table(AnnotationSource("x", "cave_table", "t"), ds, version)
    assert asked == [{"materialization_version": 943}]
