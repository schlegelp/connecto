"""Results that a server cuts short, or that come from the wrong place."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import requests

import connecto as co
from connecto import cache as _cache
from connecto.backends.cave import query as q
from connecto.backends.cave.dataset import CAVEDataset
from connecto.core.spec import AnnotationSource
from connecto.sources.clio import fetch_clio

CAP = 100


class Materialize:
    """Like the real one: at most CAP rows, in any order, and a header if cut short."""

    def __init__(self, table, *, has_ids=True):
        self.table, self.has_ids = table, has_ids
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

        cap = min(CAP, limit or CAP)
        headers = {}
        if len(df) >= cap:
            headers["Warning"] = f'201 - "Limited query to {cap} rows'
        for hook in self.session.hooks["response"]:
            hook(SimpleNamespace(headers=headers))
        return df.head(cap).reset_index(drop=True)


def synapses(n=2_000, neurons=40, seed=1):
    rng = np.random.default_rng(seed)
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

    class DS(CAVEDataset):
        client = Client()
        _backend = SimpleNamespace(edge_view=None, synapse_table="syn")

        def __init__(self):
            pass

    ds = DS()
    version = SimpleNamespace(is_live=False, value=1)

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

    class Client:
        def __init__(self, dataset=None, token=None):
            if dataset not in tables:
                raise RuntimeError(f"Dataset {dataset!r} does not exist")
            self.dataset = dataset

    def fetch_annotations(bodyid=None, *, client=None, **filters):
        df = tables[client.dataset]
        for col, value in filters.items():
            df = df[df[col] == value] if col in df else df.iloc[:0]
        return df

    module = SimpleNamespace(Client=Client, fetch_annotations=fetch_annotations, tables=tables)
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


def test_clio_without_annotations_raises(clio):
    clio.tables["CNS"] = clio.tables["CNS"].iloc[:0]
    src = co.get_spec("malecns").annotation_source("clio")
    with pytest.raises(co.IncompleteResultError, match="no annotations"):
        fetch_clio(src, SimpleNamespace(label="x"), None)


def test_clio_is_read_again_by_every_handle(tmp_path, monkeypatch):
    """It is edited all the time, and does not say when it last was."""
    from connecto.core.namespaces import Annotations

    monkeypatch.setattr(_cache, "CACHE_ROOT", tmp_path)
    fetched = []

    class DS:
        name = label = "malecns"

        def _fetch_annotations(self, source, version):
            fetched.append(source.name)
            return pd.DataFrame({"bodyid": [1]})

    src = AnnotationSource("clio", "clio", "CNS", id_column="bodyid")
    for _ in range(2):
        handle = Annotations(DS())
        handle._table(src, "v1")
        handle._table(src, "v1")  # but only once by the same one
    assert len(fetched) == 2


def test_cave_tables_cached_before_the_fix_are_not_used(tmp_path, monkeypatch):
    from connecto.core.namespaces import Annotations

    monkeypatch.setattr(_cache, "CACHE_ROOT", tmp_path)
    src = AnnotationSource("cave", "cave_table", "codex_annotations")
    old = _cache.CacheEntry("banc", "v1", "annotations_cave", src.location, None)
    old.write(pd.DataFrame({"root_id": [1, 1]}))

    class DS:
        name = label = "banc"

        def _fetch_annotations(self, source, version):
            return pd.DataFrame({"root_id": [1, 2]})

    assert Annotations(DS())._table(src, "v1")["root_id"].tolist() == [1, 2]
    assert not old.exists()


@pytest.mark.parametrize("kind", ["clio", "cave_table"])
def test_live_annotations_are_not_stored(kind, tmp_path, monkeypatch):
    from connecto.sources import is_cacheable

    live, frozen = SimpleNamespace(is_live=True), SimpleNamespace(is_live=False)
    src = AnnotationSource("x", kind, "table")
    assert not is_cacheable(src, live)
    assert is_cacheable(src, frozen) == (kind == "cave_table")


def test_cave_table_is_read_at_the_version_asked_for(monkeypatch):
    from connecto.sources.cave_table import fetch_cave_table

    ds = co.MICrONS()
    asked = []
    monkeypatch.setattr(type(ds), "_query", lambda self, name, **kw: asked.append(kw))
    version = SimpleNamespace(is_live=False, value=943)
    fetch_cave_table(AnnotationSource("x", "cave_table", "t"), ds, version)
    assert asked == [{"materialization_version": 943}]
