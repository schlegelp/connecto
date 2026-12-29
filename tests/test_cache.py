"""The on-disk cache, and its Feather -> pickle fallback."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from connecto import cache as _cache
from connecto.exceptions import NoSuchDatasetError


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    monkeypatch.setattr(_cache, "CACHE_ROOT", tmp_path)
    return tmp_path


def _entry():
    return _cache.CacheEntry("ds", "v1", "annotations_flytable", "base.table")


def test_a_feather_friendly_frame_is_stored_as_feather(cache_root):
    df = pd.DataFrame({"root_id": [1, 2, 3], "type": ["a", "b", "c"]})
    e = _entry()
    e.write(df)

    assert e.path.exists() and not e._pickle.exists()
    assert e.exists()
    pd.testing.assert_frame_equal(e.read(), df)


def test_a_frame_feather_cannot_hold_falls_back_to_pickle(cache_root):
    """FlyTable's `aedes_main` has a `serial_id` column that mixes `int` and `str` in
    one object column - Arrow refuses it. Before the fallback the write raised, the
    entry was deleted, and every `.annotations.get()` re-downloaded all 17k rows."""
    df = pd.DataFrame({
        "root_id": [1, 2, 3],
        "serial_id": [10, "20", 30],  # mixed int/str object column - feather-hostile
    })
    with pytest.raises(Exception):  # noqa: B017 - confirm it really is hostile
        df.to_feather(cache_root / "probe.feather")

    e = _entry()
    e.write(df)

    assert e._pickle.exists() and not e.path.exists()  # pickle, not feather
    assert e.exists()
    # A hit is exactly what a miss would have returned - mixed types and all.
    got = e.read()
    pd.testing.assert_frame_equal(got, df)
    assert sorted({type(v).__name__ for v in got["serial_id"]}) == ["int", "str"]


def test_feather_is_preferred_and_leaves_no_stale_pickle(cache_root):
    e = _entry()
    e.write(pd.DataFrame({"x": [1, "2"]}))  # hostile -> pickle
    assert e._pickle.exists()

    e.write(pd.DataFrame({"x": [1, 2]}))  # clean -> feather, and the pickle is cleared
    assert e.path.exists() and not e._pickle.exists()


def test_disabling_the_cache_serves_nothing(cache_root, monkeypatch):
    e = _entry()
    e.write(pd.DataFrame({"x": [1, 2]}))
    assert e.exists()

    monkeypatch.setenv("CONNECTO_NO_CACHE", "1")
    assert not e.exists()  # present on disk, but never served when disabled


# --- verbose narration --------------------------------------------------------


def test_source_phrase_names_where_the_data_lives():
    """The one-line feedback has to say *which* source - and for SeaTable/CAVE the
    table is worth showing; a `github_tsv` URL is not."""
    from connecto.core.namespaces import _source_phrase
    from connecto.core.spec import AnnotationSource

    ft = AnnotationSource("flytable", "seatable", "main.info,optic_lobes.optic")
    assert _source_phrase(ft) == "FlyTable main.info,optic_lobes.optic"
    # A cloud-instance SeaTable source names the host, not "FlyTable" - BANC does not
    # live on the lab's instance, and the feedback must not pretend it does.
    cloud = AnnotationSource("flytable", "seatable", "banc_meta.banc_meta", instance="seatable")
    assert _source_phrase(cloud) == "cloud.seatable.io banc_meta.banc_meta"
    assert _source_phrase(AnnotationSource("public", "github_tsv", "http://x/y.tsv")) == "public TSV"
    assert _source_phrase(AnnotationSource("cave", "cave_table", "codex")) == "CAVE table codex"
    assert _source_phrase(AnnotationSource("np", "neuprint", "")) == "neuPrint"


def test_annotations_get_narrates_the_cache_decision(cache_root, monkeypatch, capsys):
    """`verbose=True` says which source, and whether it came from the remote server,
    the local cache, the session memo, or a refresh - the feedback a confused user
    reaches for. The states are driven entirely by the freshness token and what is on
    disk, so they can be exercised with a stub dataset and no network."""
    import connecto.sources as _sources
    from connecto.core.namespaces import Annotations
    from connecto.core.spec import AnnotationSource

    src = AnnotationSource("flytable", "seatable", "aedes.aedes_main", public=False)
    monkeypatch.setattr(_sources, "freshness", lambda s, ds, v: "TOKEN-1")  # live

    class FakeDS:
        name = "aedes"
        label = "Aedes (mosquito brain)"

        def _fetch_annotations(self, source, version):
            return pd.DataFrame({"root_id": [1, 2, 3]})

    # 1. cold cache -> download
    Annotations(FakeDS())._table(src, "v1", verbose=True)
    out = capsys.readouterr().out
    assert "downloading from remote" in out and "FlyTable aedes.aedes_main" in out

    # 2. fresh handle, warm cache, live token -> re-validated local cache
    Annotations(FakeDS())._table(src, "v1", verbose=True)
    out = capsys.readouterr().out
    assert "local cache" in out and "re-validated" in out

    # 3. same handle again -> session memo, no re-read
    ann = Annotations(FakeDS())
    ann._table(src, "v1", verbose=True)
    capsys.readouterr()
    ann._table(src, "v1", verbose=True)
    assert "already loaded this session" in capsys.readouterr().out

    # 4. verbose=False -> silent
    Annotations(FakeDS())._table(src, "v1", verbose=False)
    assert capsys.readouterr().out == ""

    # 5. the source moved on (token turns over) -> refresh, not a first fetch
    monkeypatch.setattr(_sources, "freshness", lambda s, ds, v: "TOKEN-2")
    Annotations(FakeDS())._table(src, "v1", verbose=True)
    assert "refreshing the local cache" in capsys.readouterr().out


def test_a_frozen_source_reads_from_local_cache_without_claiming_validation(cache_root, capsys):
    """A CAVE table is frozen at its version (freshness None), so the feedback must
    say "reading from local cache" - not "re-validated", which would imply a live
    check that never happened."""
    import connecto.sources as _sources  # noqa: F401 - real freshness returns None here
    from connecto.core.namespaces import Annotations
    from connecto.core.spec import AnnotationSource

    src = AnnotationSource("public", "cave_table", "table")  # freshness -> None

    class FakeDS:
        name = "flywire"
        label = "FlyWire (FAFB) public release"

        def _fetch_annotations(self, source, version):
            return pd.DataFrame({"root_id": [1, 2, 3]})

    Annotations(FakeDS())._table(src, "783", verbose=True)  # cold -> download
    capsys.readouterr()
    Annotations(FakeDS())._table(src, "783", verbose=True)  # warm -> local cache
    out = capsys.readouterr().out
    assert "reading from local cache" in out and "re-validated" not in out


# --- freshness / invalidation -------------------------------------------------


def test_freshness_is_none_for_materialization_scoped_sources():
    """A CAVE table is frozen at its materialization, so it is already pinned by the
    version in the key and needs no token."""
    from connecto.core.spec import AnnotationSource
    from connecto.sources import freshness

    cave = AnnotationSource("cave", "cave_table", "t", id_column="pt_root_id")
    assert freshness(cave, object(), "v1") is None


def test_files_on_github_are_read_again_when_they_change(cache_root, monkeypatch):
    """They are read from a branch, where corrections still go in."""
    from connecto.core.namespaces import Annotations
    from connecto.core.spec import AnnotationSource
    from connecto.sources import github_tsv

    content = {"etag": "a", "rows": "root_id,type\n1,X\n"}

    def head(url, **kwargs):
        return SimpleNamespace(
            headers={"ETag": content["etag"]}, raise_for_status=lambda: None
        )

    def download(url, to):
        to.write_text(content["rows"])
        return to

    monkeypatch.setattr(github_tsv.requests, "head", head)
    monkeypatch.setattr(github_tsv.cache, "download", download)

    class DS:
        name = label = "flywire"

        def _fetch_annotations(self, source, version):
            return github_tsv.fetch_github_tsv(source, self, version)

    src = AnnotationSource("public", "github_tsv", "http://x/y.csv")

    def types():
        return Annotations(DS())._table(src, "783")["type"].tolist()

    assert types() == ["X"]
    content["rows"] = "root_id,type\n1,Y\n"
    assert types() == ["X"]  # no sign of a change, so nothing is downloaded
    content["etag"] = "b"
    assert types() == ["Y"]

    # If GitHub does not answer, the copy at hand is better than nothing
    def no_answer(url, **kwargs):
        raise github_tsv.requests.ConnectionError

    monkeypatch.setattr(github_tsv.requests, "head", no_answer)
    monkeypatch.setattr(github_tsv.cache, "download", None)
    with pytest.warns(UserWarning, match="could not check .* Using the copy from 20"):
        assert types() == ["Y"]


def test_stopping_half_way_does_not_leave_half_a_file(tmp_path):
    path = tmp_path / "table.feather"
    with pytest.raises(KeyboardInterrupt):
        with _cache.replacing(path) as part:
            part.write_text("ha")
            raise KeyboardInterrupt
    assert not list(tmp_path.iterdir())


def test_supersede_drops_its_own_family_but_no_other_kind(cache_root):
    """When a live source's freshness token turns over, the new entry supersedes the
    old - but it must not touch a *different* kind. The connectivity cache keeps many
    `edges` entries under one kind, and sweeping those would be a data-loss bug."""
    old = _cache.CacheEntry("ds", "v1", "annotations_flytable", "loc", "OLD")
    old.write(pd.DataFrame({"x": [1]}))
    edges = _cache.CacheEntry("ds", "v1", "edges", b"query-A")
    edges.write(pd.DataFrame({"pre": [1]}))

    new = _cache.CacheEntry("ds", "v1", "annotations_flytable", "loc", "NEW")
    new.write(pd.DataFrame({"x": [2]}))
    new.supersede()

    assert not old.exists()  # the previous freshness token's entry is gone
    assert new.exists()      # the current one stays
    assert edges.exists()    # a different kind is untouched


@pytest.mark.network
def test_a_live_seatable_source_gets_a_stable_freshness_token():
    """aedes' FlyTable is a live curation DB with no version of its own; its token is
    `COUNT(*):MAX(_mtime)`, stable while the table is, and part of the cache key."""
    import connecto as cn
    from connecto.sources import freshness

    a = cn.get_dataset("aedes")
    src = a._annotation_source
    tok1 = freshness(src, a, a.version)
    tok2 = freshness(src, a, a.version)
    assert tok1 and tok1 == tok2

    keyed = _cache.CacheEntry(a.name, a.version, "annotations_flytable", src.location, tok1)
    plain = _cache.CacheEntry(a.name, a.version, "annotations_flytable", src.location, None)
    assert keyed.path != plain.path  # the token genuinely turns the key over


@pytest.mark.network
def test_a_live_neuprint_source_gets_a_freshness_token():
    """maleCNS is re-curated under the same version tag; `lastDatabaseEdit` catches it."""
    import connecto as cn
    from connecto.sources import freshness

    m = cn.get_dataset("malecns")
    assert freshness(m.spec.annotation_source("neuprint"), m, m.version)


def test_clio_is_read_again_by_every_handle(cache_root):
    """It is edited all the time, and does not say when it last was."""
    from connecto.core.namespaces import Annotations
    from connecto.core.spec import AnnotationSource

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


def test_cave_tables_cached_before_the_fix_are_not_used(cache_root):
    from connecto.core.namespaces import Annotations
    from connecto.core.spec import AnnotationSource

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
def test_live_annotations_are_not_stored(kind):
    from connecto.core.spec import AnnotationSource
    from connecto.sources import is_cacheable

    live, frozen = SimpleNamespace(is_live=True), SimpleNamespace(is_live=False)
    src = AnnotationSource("x", kind, "table")
    assert not is_cacheable(src, live)
    assert is_cacheable(src, frozen) == (kind == "cave_table")


def test_edges_cached_before_the_fix_are_not_used(cache_root):
    """Parts of a key are joined as they are, so a revision must not look like a number:
    `min_weight=1` at revision 2 would be `min_weight=12` from before."""
    from connecto.backends.cave.query import CACHE_REVISION

    new = _cache.CacheEntry("ds", "v1", "edges", "ids", 1, CACHE_REVISION)
    olds = [_cache.CacheEntry("ds", "v1", "edges", "ids", w) for w in range(1, 1000)]
    assert new.path not in {old.path for old in olds}


def test_the_copy_at_hand_has_to_be_of_the_same_table(cache_root, monkeypatch):
    """A source can move, and then an old copy is not an old version of the new one."""
    import connecto.sources as sources
    from connecto.core.namespaces import Annotations
    from connecto.core.spec import AnnotationSource

    class DS:
        name = label = "ds"

        def _fetch_annotations(self, source, version):
            return pd.DataFrame({"from": [source.location]})

    def read(location):
        src = AnnotationSource("public", "github_tsv", location)
        return Annotations(DS())._table(src, "v1")["from"].tolist()

    monkeypatch.setattr(sources, "freshness", lambda *args: "token")
    assert read("a") == ["a"]
    monkeypatch.setattr(sources, "freshness", lambda *args: sources.UNKNOWN)
    assert read("b") == ["b"]


def test_two_writers_do_not_get_in_each_others_way(tmp_path):
    path = tmp_path / "table"
    with _cache.replacing(path) as a, _cache.replacing(path) as b:
        a.write_text("same")
        b.write_text("same")
    assert path.read_text() == "same" and list(tmp_path.iterdir()) == [path]


def test_superseding_leaves_what_others_are_writing(cache_root):
    a = _cache.CacheEntry("ds", "v1", "annotations_x", "table", token=1)
    b = _cache.CacheEntry("ds", "v1", "annotations_x", "table", token=2)
    df = pd.DataFrame({"id": [1]})
    with _cache.replacing(a.path) as part:
        df.to_feather(part)
        b.write(df)
        b.supersede()
    assert a.exists() and b.exists()


def test_clearing_one_dataset_leaves_the_others_and_warns(cache_root):
    for name in ("flywire", "manc"):
        _cache.CacheEntry(name, "v1", "edges").write(pd.DataFrame({"id": [1]}))
    with pytest.warns(UserWarning, match="create them again"):
        _cache.clear("flywire")
    assert [d.name for d in cache_root.iterdir()] == ["manc"]


def test_clearing_everything_warns_only_if_there_was_something(cache_root):
    _entry().write(pd.DataFrame({"id": [1]}))
    with pytest.warns(UserWarning, match="create them again"):
        _cache.clear()
    assert not cache_root.exists()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _cache.clear()


def test_clearing_an_unknown_name_lists_what_there_is(cache_root):
    with pytest.raises(NoSuchDatasetError, match="cache is empty"):
        _cache.clear("flywire")
    for name in ("manc", "flywire"):
        _cache.cache_dir(name)
    with pytest.raises(NoSuchDatasetError, match="'FlyWire'.*flywire, manc"):
        _cache.clear("FlyWire")


def test_clearing_never_leaves_the_cache(tmp_path, monkeypatch):
    root, outside = tmp_path / "cache", tmp_path / "outside"
    monkeypatch.setattr(_cache, "CACHE_ROOT", root)
    _cache.cache_dir("flywire", "783")
    outside.mkdir()
    for name in ("", ".", "..", "../outside", str(outside), "/", "flywire/783"):
        with pytest.raises(NoSuchDatasetError):
            _cache.clear(name)
    assert outside.exists() and (root / "flywire" / "783").exists()


@pytest.mark.parametrize("name", ["", ".", "..", "../..", "/", "/tmp"])
def test_no_name_leads_out_of_the_cache(cache_root, name):
    assert _cache.cache_dir(name).resolve().parent == cache_root.resolve()


def test_the_cache_has_a_folder_of_its_own(tmp_path, monkeypatch):
    default = Path("~/.connecto/cache").expanduser()
    monkeypatch.delenv("CONNECTO_CACHE_DIR", raising=False)
    assert _cache._root() == default
    monkeypatch.setenv("CONNECTO_CACHE_DIR", "")  # not the current folder
    assert _cache._root() == default

    monkeypatch.setenv("CONNECTO_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(_cache, "CACHE_ROOT", _cache._root())
    assert _cache.CACHE_ROOT == tmp_path / "connecto_cache"
    (tmp_path / "results").mkdir()
    _cache.cache_dir("flywire")
    with pytest.raises(NoSuchDatasetError, match="There is: flywire.$"):
        _cache.clear("results")
    with pytest.warns(UserWarning):
        _cache.clear()
    assert [d.name for d in tmp_path.iterdir()] == ["results"]
