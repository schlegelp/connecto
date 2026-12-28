"""FlyWire has two sets of synapses, and mixing them up goes unnoticed."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pandas as pd
import pytest

import connecto as co
from connecto.core.spec import Cap

OLD = 'cn.get_dataset("flywire", synapses="buhmann"'


def _offline(ds):
    ds._resolve_version_arg = lambda version: "v1"
    ds.ids = lambda x, version=None: [1]
    return ds


def test_both_backends_use_the_same_synapses_by_default():
    """neuPrint has the newer ones, and so does the view in the public datastack."""
    assert co.FlyWire(backend="cave")._backend.synapse_table.startswith("synapses_v3")
    assert co.FlyWire("production")._backend.synapse_table.startswith("synapses_v3")
    urls = {
        next(iter(co.FlyWire(backend=b)._backend.edge_files.values())).url
        for b in ("neuprint", "cave")
    }
    assert len(urls) == 1 and "princeton" in urls.pop()


@pytest.mark.parametrize("name", ["flywire", "flywire-production"])
def test_the_older_synapses(name):
    new, old = co.get_dataset(name), co.get_dataset(name, synapses="buhmann")
    assert old.backend_kind == "cave" and "Buhmann" in old.label
    assert "_nt_" in old._backend.synapse_table
    assert old.supports(Cap.NT_PER_SYNAPSE) and old.supports(Cap.SYNAPSE_SCORES)
    # The same dataset otherwise, down to the cache
    assert old.name == new.name
    assert old.spec.annotation_sources == new.spec.annotation_sources


def test_the_two_are_told_apart():
    new, old = co.FlyWire(backend="cave"), co.FlyWire(synapses="buhmann")
    for ds in (new, old):
        ds._resolved_version = co.Version(783, "cave")
    assert new != old and len({new, old}) == 2
    assert new._edge_cache_revision != old._edge_cache_revision


@pytest.mark.parametrize("option", [{"transmitters": True}, {"min_score": 50}])
@pytest.mark.parametrize("release, backend", [
    ("public", "neuprint"), ("public", "cave"), ("production", "cave"),
])
def test_what_only_the_older_ones_have(release, backend, option):
    """neuPrint gives every synapse a score of 0, so filtering by it left nothing."""
    fw = _offline(co.FlyWire(release, backend=backend))
    call = f'cn.get_dataset("{fw.name}", synapses="buhmann", backend="cave")'
    with pytest.raises(co.CapabilityError, match=re.escape(call)):
        fw.connectivity.synapses(1, **option)


def test_advice_does_not_change_the_synapses():
    """`get_dataset("flywire", backend="cave")` would give the newer ones."""
    fw = _offline(co.FlyWire(synapses="buhmann", backend="neuprint"))
    with pytest.raises(co.CapabilityError, match=re.escape(f'{OLD}, backend="cave")')):
        fw.connectivity.edges(1)


def test_wrong_name():
    with pytest.raises(ValueError, match="'princeton', 'buhmann'"):
        co.FlyWire(synapses="v3")
    with pytest.raises(ValueError, match="only has one set"):
        co.get_dataset("hemibrain", synapses="buhmann")


@pytest.fixture
def cave(monkeypatch):
    """FlyWire through a server that has the newer synapses only at 783."""
    fw = co.FlyWire("production")

    class Materialize:
        def get_views(self, version):
            return [fw._backend.synapse_table] if version == 783 else []

        def get_tables(self, version):
            return ["synapses_nt_v1"]

    class Client:
        materialize = Materialize()

    monkeypatch.setattr(type(fw), "client", Client())
    return fw


def test_versions_without_the_synapses(cave):
    """The public release has a version 630, from before the newer ones."""
    assert cave._synapse_source(co.Version(783, "cave")) == (cave._backend.synapse_table, True)
    with pytest.raises(co.CapabilityError, match='version 630.*synapses="buhmann"'):
        cave._synapse_source(co.Version(630, "cave"))


def test_live_synapses_have_no_neuropils(cave):
    """A view only exists for versions, and only the view has the neuropils."""
    live = co.Version("live", "cave")
    assert cave._synapse_source(live) == ("synapses_v3", False)
    for option in ({"rois": ["LH_R"]}, {"by_roi": True}):
        kwargs = {"by_roi": False, "rois": None, "min_weight": 1} | option
        with pytest.raises(co.CapabilityError, match="no neuropils"):
            cave._fetch_edges([1], None, live, **kwargs)


@pytest.mark.parametrize("option", [{"rois": ["LH_R"]}, {"by_roi": True}])
def test_a_table_without_neuropils(option):
    """Production has the older synapses only as a table, which does not have them."""
    fw = _offline(co.FlyWire("production", synapses="buhmann"))
    with pytest.raises(co.CapabilityError, match=str(Cap.ROI_CONN)):
        fw.connectivity.edges(1, **option)


def test_neuropils_are_never_ignored(monkeypatch):
    fw = co.FlyWire(backend="cave")
    monkeypatch.setattr(type(fw), "_synapse_source", lambda self, version: ("table", False))
    monkeypatch.setattr(
        type(fw), "_query", lambda self, name, **k: pd.DataFrame({"pre_pt_root_id": [1]})
    )
    with pytest.raises(co.CapabilityError, match="'table' have no neuropils"):
        fw._fetch_synapses([1], None, co.Version(783, "cave"), rois=["LH_R"])


def test_a_failed_request_is_not_taken_for_an_answer(cave, monkeypatch):
    """One timeout, and the synapses did not exist until Python was restarted."""
    views, version = cave.client.materialize.get_views, co.Version(783, "cave")

    def fail(version):
        raise ConnectionError

    monkeypatch.setattr(cave.client.materialize, "get_views", fail, raising=False)
    with pytest.raises(ConnectionError):
        cave._synapse_source(version)
    monkeypatch.setattr(cave.client.materialize, "get_views", views)
    assert cave._synapse_source(version) == (cave._backend.synapse_table, True)


def test_changes_to_a_dataset_apply_to_all_its_synapses():
    mine = co.get_spec("flywire").evolve(label="Mine", fields={"type": ("my_type",)})
    old = mine.with_synapses("buhmann")
    assert old.fields == mine.fields and old.label.startswith("Mine")


NEUROPILS = {  # by partner: neuropil -> number of synapses
    2: {"LH_R": 2, "AL_R": 50},
    3: {"AL_R": 7},
    4: {"LH_R": 1, "PB": 1},
}


@pytest.fixture(params=["cave", "neuprint"])
def with_neuropils(request, monkeypatch):
    """The same few connections of neuron 1, as either backend gives them."""
    fw = _offline(co.FlyWire(backend=request.param))
    if request.param == "cave":
        rows = [(1, post, roi) for post, n in NEUROPILS.items() for roi in n for _ in range(n[roi])]
        table = pd.DataFrame(rows, columns=["pre_pt_root_id", "post_pt_root_id", "neuropil"])
        monkeypatch.setattr(type(fw), "_synapse_source", lambda self, version: ("view", True))
        monkeypatch.setattr(type(fw), "_mat_kwargs", lambda self, version: {})
        monkeypatch.setattr(type(fw), "_query", lambda self, name, **k: table)
    else:
        import neuprint

        def fetch(*, rois, min_weight, **kwargs):
            info = [{r: {"post": n[r]} for r in n} for n in NEUROPILS.values()]
            df = pd.DataFrame({
                "bodyId_pre": 1, "bodyId_post": list(NEUROPILS),
                "weight": [sum(n.values()) for n in NEUROPILS.values()], "conn_roiInfo": info,
            })
            return df[[bool(i.keys() & set(rois)) for i in info]]

        monkeypatch.setattr(neuprint, "fetch_simple_connections", fetch)
        client = SimpleNamespace(primary_rois=["LH_R", "AL_R", "PB"])
        monkeypatch.setattr(type(fw), "client", client)
        monkeypatch.setattr(type(fw), "_criteria", lambda self, ids=None: ids)
    return fw


def _weights(edges):
    return dict(zip(edges["post"].tolist(), edges["weight"].tolist()))


def test_only_synapses_in_the_neuropils_are_counted(with_neuropils):
    """neuPrint gives the weight in all of them, and so did connecto."""
    def ask(rois, **kwargs):
        return _weights(with_neuropils.connectivity.edges(1, upstream=False, rois=rois, **kwargs))

    for one in ("LH_R", ["LH_R"], {"LH_R"}, pd.Series(["LH_R"])):
        assert ask(one) == {2: 2, 4: 1}
    assert ask(["LH_R", "PB"]) == {2: 2, 4: 2}
    assert ask("LH_R", min_weight=2) == {2: 2}
    with pytest.raises(ValueError, match="empty"):
        ask([])


@pytest.mark.parametrize("with_neuropils", ["neuprint"], indirect=True)
def test_overlapping_neuropils_are_not_added_up(with_neuropils, monkeypatch):
    """The two weights could include the same synapses, so it has to look at those."""
    table = pd.DataFrame({"bodyId_pre": 1, "bodyId_post": [2, 2, 3]})
    monkeypatch.setattr(type(with_neuropils), "_fetch_synapses", lambda self, *a, **k: table)
    edges = with_neuropils.connectivity.edges(1, upstream=False, rois=["column", "layer"])
    assert _weights(edges) == {2: 2, 3: 1}


@pytest.mark.parametrize("with_neuropils", ["cave"], indirect=True)
def test_a_neuropil_that_none_are_in(with_neuropils):
    """Which may well be a spelling mistake."""
    with pytest.warns(UserWarning, match="None .* in LH. They are in: AL_R, LH_R, PB"):
        assert with_neuropils.connectivity.edges(1, upstream=False, rois="LH").empty


def test_synapses_between_the_neurons_are_given_once(monkeypatch):
    """neuPrint has no IDs of synapses, by which the second copy could be found."""
    fw = _offline(co.FlyWire())
    fw.ids = lambda x, version=None: [1, 2]
    table = pd.DataFrame({"bodyId_pre": [1, 1, 3], "bodyId_post": [2, 3, 1]})
    for c in ("x_pre", "y_pre", "z_pre", "x_post", "y_post", "z_post"):
        table[c] = 1.0

    def fetch(self, pre, post, version, **kwargs):
        return table[table["bodyId_pre"].isin(pre) if pre else table["bodyId_post"].isin(post)]

    monkeypatch.setattr(type(fw), "_fetch_synapses", fetch)
    syn = fw.connectivity.synapses([1, 2])
    assert sorted(zip(syn["pre"], syn["post"])) == [(1, 2), (1, 3), (3, 1)]


@pytest.mark.parametrize("synapses", ["princeton", "buhmann"])
def test_edges_in_some_neuropils(synapses, monkeypatch):
    """They used to be ignored, which gave the edges in all of them."""
    fw = co.FlyWire(backend="cave", synapses=synapses)
    table = pd.DataFrame({
        "pre_pt_root_id": 1, "post_pt_root_id": [2, 2, 3], "neuropil": ["LH_R", "AL_R", "AL_R"],
    })
    monkeypatch.setattr(type(fw), "_synapse_source", lambda self, version: ("view", True))
    monkeypatch.setattr(
        type(fw), "_query", lambda self, name, *, select_columns, **k: table[select_columns]
    )
    edges = fw._fetch_edges(
        [1], None, co.Version(783, "cave"), by_roi=False, min_weight=1, rois=["LH_R"]
    )
    assert edges[["post_pt_root_id", "n_syn"]].to_numpy().tolist() == [[2, 1]]


@pytest.mark.parametrize("rois", ["LH_R", ["column", "layer"], None])
def test_neurons_that_are_not_in_the_neuropils(rois, monkeypatch):
    """neuprint raises, but there simply are no synapses. Unknown neurons are an error."""
    import neuprint

    def fail(*args, **kwargs):
        raise RuntimeError("No neurons match your source criteria")

    fw = _offline(co.FlyWire())
    client = SimpleNamespace(primary_rois=["LH_R"], all_rois=["LH_R"], meta={})
    monkeypatch.setattr(type(fw), "client", client)
    monkeypatch.setattr(type(fw), "_criteria", lambda self, ids=None: ids)
    monkeypatch.setattr(neuprint, "SynapseCriteria", lambda **kwargs: None)
    monkeypatch.setattr(neuprint, "fetch_adjacencies", fail)
    monkeypatch.setattr(neuprint, "fetch_synapse_connections", fail)
    ask = fw.connectivity
    for f in (
        lambda: ask.synapses(1, rois=rois),
        lambda: ask.edges(1, rois=rois, by_roi=rois != ["column", "layer"]),
    ):
        if rois:
            assert f().empty
        else:
            with pytest.raises(RuntimeError, match="No neurons"):
                f()
