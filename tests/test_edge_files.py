"""`edges(via="file")`: all edges of a release, from the file its authors publish."""

from __future__ import annotations

import io
import tarfile
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import connecto as co
from connecto import cache as _cache
from connecto.core import edge_files

RAW = pd.DataFrame(
    [(1, 2, 5), (2, 1, 1), (1, 3, 2), (3, 3, 7), (4, 2, 1)], columns=["a", "b", "n"]
)
WANT = {(1, 2): 5, (2, 1): 1, (1, 3): 2, (4, 2): 1}  # without 3 -> 3


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """A handle whose file is `RAW`, packed as asked for. Counts the downloads."""
    monkeypatch.setattr(_cache, "CACHE_ROOT", tmp_path / "cache")

    def make(kind="feather", raw=RAW, **kwargs):
        downloads = []

        def download(url, *, size=""):
            downloads.append(url)
            path = tmp_path / "download"
            if kind == "feather":
                raw.to_feather(path)
            else:
                text = raw.to_csv(index=False).encode()
                with tarfile.open(path, "w:gz") as tar:
                    info = tarfile.TarInfo("folder/edges.csv")
                    info.size = len(text)
                    tar.addfile(info, io.BytesIO(text))
            return path

        monkeypatch.setattr(edge_files.cache, "download", download)
        if kind != "feather":
            kwargs["member"] = "folder/edges.csv"
        file = co.EdgeFile("http://x/edges", ("a", "b", "n"), size="1 MB", **kwargs)
        ds = co.Hemibrain()
        ds._backend = replace(ds._backend, edge_files={"v1": file})
        ds._resolve_version_arg = lambda version: "v1"
        ds.ids = lambda x, version=None: np.atleast_1d(x)
        return ds, downloads

    return make


def as_dict(edges):
    assert list(edges.columns) == ["pre", "post", "weight"]
    assert edges.dtypes.astype(str).tolist() == ["int64", "int64", "int32"]
    return dict(zip(zip(edges["pre"], edges["post"]), edges["weight"]))


@pytest.mark.parametrize("kind", ["feather", "archive"])
def test_all_edges(dataset, kind):
    ds, downloads = dataset(kind)
    edges = ds.connectivity.edges(via="file")
    assert as_dict(edges) == WANT
    assert edges.attrs["connecto"]["partners"] == "all"
    assert as_dict(ds.connectivity.edges(via="file", min_weight=2)) == {(1, 2): 5, (1, 3): 2}
    assert (3, 3) in as_dict(ds.connectivity.edges(via="file", autapses=True))
    if kind == "archive":
        assert len(downloads) == 1  # unpacked once


def test_edges_of_some_neurons(dataset):
    ds, _ = dataset()

    def edges(x, **kwargs):
        return set(as_dict(ds.connectivity.edges(x, via="file", **kwargs)))

    assert edges(2) == {(1, 2), (2, 1), (4, 2)}
    assert edges(2, upstream=False) == {(2, 1)}
    assert edges(2, downstream=False) == {(1, 2), (4, 2)}
    assert edges([3, 4]) == {(1, 3), (4, 2)}


def test_connections_split_by_neuropil_are_summed(dataset):
    raw = pd.concat([RAW, RAW.assign(n=1)], ignore_index=True)
    ds, _ = dataset(raw=raw, split=True)
    want = {k: v + 1 for k, v in WANT.items()}
    assert as_dict(ds.connectivity.edges(via="file")) == want


def test_neurons_that_a_file_does_not_cover(dataset):
    """No edges in a file of traced neurons does not mean that there are none."""
    ds, _ = dataset(partners="traced neurons")
    with pytest.warns(UserWarning, match="1 of 2 neurons .* traced neurons"):
        edges = ds.connectivity.edges([1, 99], via="file")
    assert edges.attrs["connecto"]["partners"] == "traced neurons"

    ds, _ = dataset()  # covers everything, so no edges it is
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds.connectivity.edges([1, 99], via="file")


def test_what_cannot_be_asked_of_a_file(dataset):
    ds, downloads = dataset()
    for kwargs in ({"by_roi": True}, {"rois": ["MB"]}):
        with pytest.raises(co.CapabilityError, match="neuropils"):
            ds.connectivity.edges(via="file", **kwargs)
    with pytest.raises(ValueError, match="which neurons"):
        ds.connectivity.edges()
    with pytest.raises(ValueError, match="`via`"):
        ds.connectivity.edges(1, via="disk")
    assert ds.connectivity.edges([], via="file").empty  # a type nobody has, say
    assert not downloads


def test_without_a_file_it_says_where_there_is_one():
    # neuPrint's FlyWire counts other synapses than the file does
    with pytest.raises(co.CapabilityError, match='backend="cave".*783'):
        edge_files._find(co.FlyWire(), "flywire-fafb:v783b")
    with pytest.raises(co.CapabilityError, match="hemibrain:v1.2.1"):
        edge_files._find(co.Hemibrain(), "hemibrain:v1.1")
    with pytest.raises(co.CapabilityError, match="none that connecto knows of"):
        edge_files._find(co.MANC(), "manc:v1.2.3")


def test_a_failed_download_names_the_host(tmp_path, monkeypatch):
    import requests

    monkeypatch.setattr(_cache, "CACHE_ROOT", tmp_path)

    def get(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr(_cache.requests, "get", get)
    with pytest.raises(co.ConnectoServerError, match="files.example.org"):
        _cache.download("https://files.example.org/edges.feather")


def test_a_refused_download_is_not_blamed_on_a_token(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from connecto.servers import upstream_errors

    monkeypatch.setattr(_cache, "CACHE_ROOT", tmp_path)
    refused = nullcontext(SimpleNamespace(status_code=403))
    monkeypatch.setattr(_cache.requests, "get", lambda *a, **k: refused)
    with pytest.raises(co.ConnectoError, match="example.org .*403") as e:
        with upstream_errors("neuprint"):
            _cache.download("https://files.example.org/edges.feather")
    assert not isinstance(e.value, co.ConnectoAuthError)


def test_hemibrain_annotations_from_github(tmp_path, monkeypatch):
    from connecto.core.schemas import normalize_annotations
    from connecto.sources import github_tsv

    path = tmp_path / "meta.csv"
    path.write_text(
        "bodyId,instance,type,cell_class,side,somaLocation\n"
        '1,A_R,A,CX,left,"10,20,30"\n2,B_L,B,,none,\n3,C_L,C,,right,\n'
    )
    monkeypatch.setattr(github_tsv.cache, "download", lambda url, force: path)
    ds = co.Hemibrain(annotations="github")
    src = ds._annotation_source
    ann = normalize_annotations(
        github_tsv.fetch_github_tsv(src, ds, "v1"), ds, id_column=src.id_column,
        fields=ds._annotation_fields(src), version="v1",
        position_units=src.position_units,
    )
    assert ann["type"].tolist() == ["A", "B", "C"]
    # Its own column, not the suffix of the instance
    assert ann["side"].astype(object).fillna("").tolist() == ["left", "", "right"]
    assert ann["class"].astype(object).fillna("").tolist() == ["CX", "", ""]
    assert ann.loc[0, ["soma_x", "soma_y", "soma_z"]].tolist() == [80, 160, 240]  # nm


@pytest.mark.parametrize("backend", ["neuprint", "cave"])
@pytest.mark.parametrize("source", ["neuprint", "public", "flytable"])
def test_flywire_soma_positions_are_in_nanometres(backend, source):
    """Its annotations are in voxels, unlike everything else on either backend."""
    ds = co.FlyWire(backend=backend, annotations=source)
    src = ds._annotation_source
    raw = pd.DataFrame({
        src.id_column: [1], "soma_x": [100], "soma_y": [200], "soma_z": [30],
    })
    ds._resolve_version_arg = lambda version: "v1"
    ds.annotations._memo.update({(src.name, "v1"): raw})
    soma = ds.annotations.get(verbose=False)[["soma_x", "soma_y", "soma_z"]]
    assert soma.iloc[0].tolist() == [400, 800, 1200]


@pytest.mark.parametrize("name", ["hemibrain", "malecns", "manc", "fish2"])
def test_soma_positions_from_neuprint_are_in_nanometres(name):
    """`soma_x/y/z` come in voxels. Without `soma` among the fields, they stay that way."""
    ds = co.get_dataset(name, annotations="neuprint")
    ds._resolve_version_arg = lambda version: "v1"
    ds.annotations._memo["neuprint", "v1"] = pd.DataFrame(
        {"bodyId": [1], "soma_x": [10], "soma_y": [10], "soma_z": [10]}
    )
    soma = ds.annotations.get(verbose=False)[["soma_x", "soma_y", "soma_z"]]
    assert soma.iloc[0].tolist() == [10 * size for size in ds.spec.voxel_size]
