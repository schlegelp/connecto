"""FlyWire has two sets of synapses, and mixing them up goes unnoticed."""

from __future__ import annotations

import re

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
