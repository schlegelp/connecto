"""FlyWire has two sets of synapses, and mixing them up goes unnoticed."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import connecto as co
from connecto.core.spec import Cap


def test_both_backends_use_the_same_synapses_by_default():
    """neuPrint has the newer ones, and so does the view in the public datastack."""
    assert co.FlyWire(backend="cave")._backend.synapse_table.startswith("synapses_v3")
    assert co.FlyWire("production")._backend.synapse_table.startswith("synapses_v3")
    files = {
        next(iter(co.FlyWire(backend=b)._backend.edge_files.values())).url
        for b in ("neuprint", "cave")
    }
    assert len(files) == 1 and "princeton" in files.pop()


@pytest.mark.parametrize("release", ["public", "production"])
def test_the_older_synapses(release):
    fw = co.FlyWire(release, synapses="buhmann")
    assert fw.backend_kind == "cave" and "Buhmann" in fw.label
    assert "_nt_" in fw._backend.synapse_table
    assert fw.supports(Cap.NT_PER_SYNAPSE) and fw.supports(Cap.SYNAPSE_SCORES)
    # The same dataset otherwise, down to the cache
    assert fw.name == co.FlyWire(release).name
    assert fw.spec.annotation_sources == co.FlyWire(release).spec.annotation_sources


def test_cached_edges_of_the_two_are_told_apart():
    new, old = co.FlyWire(backend="cave"), co.FlyWire(synapses="buhmann")
    assert new._edge_cache_revision != old._edge_cache_revision


@pytest.mark.parametrize("backend", ["neuprint", "cave"])
@pytest.mark.parametrize("option", [{"transmitters": True}, {"min_score": 50}])
def test_what_only_the_older_ones_have(backend, option):
    """neuPrint gives every synapse a score of 0, so filtering by it left nothing."""
    fw = co.FlyWire(backend=backend)
    fw._resolve_version_arg = lambda version: "v1"
    fw.ids = lambda x, version=None: [1]
    with pytest.raises(co.CapabilityError, match='FlyWire\\(synapses="buhmann"\\)'):
        fw.connectivity.synapses(1, **option)


def test_the_hint_for_production_stays_in_production():
    fw = co.FlyWire("production")
    fw._resolve_version_arg = lambda version: "v1"
    fw.ids = lambda x, version=None: [1]
    with pytest.raises(co.CapabilityError, match='"production", synapses="buhmann"'):
        fw.connectivity.synapses(1, transmitters=True)


def test_neuprint_has_none_of_the_older_ones():
    fw = co.FlyWire(synapses="buhmann", backend="neuprint")
    with pytest.raises(co.CapabilityError, match="cave backend does|no `connectivity`"):
        fw.connectivity.edges(1)


def test_wrong_name():
    with pytest.raises(ValueError, match="'princeton' or 'buhmann'"):
        co.FlyWire(synapses="v3")


def test_versions_without_the_synapses():
    """The public release has a version 630, from before the newer ones."""
    fw = co.FlyWire(backend="cave")

    class Client:
        class materialize:
            get_views = staticmethod(lambda version: ["valid_connection_v2"])
            get_tables = staticmethod(lambda version: ["synapses_nt_v1"])

    class Handle(type(fw)):
        client = Client()

    fw.__class__ = Handle
    version = SimpleNamespace(is_live=False, value=630, __str__=lambda self: "630")
    with pytest.raises(co.CapabilityError, match="only the older synapses"):
        fw._synapse_source(version)
