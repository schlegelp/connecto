"""The public API surface.

One generic implementation per namespace, shared by every backend. These are the
methods users call; they resolve versions, enforce capabilities, hit the backend's
``_fetch_*`` hook, and hand the raw result to :mod:`connecto.core.schemas`.

Method names inside a namespace carry information - ``ds.connectivity.edges()``,
never ``ds.connectivity.get()``.
"""

from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np
import pandas as pd

from .. import cache as _cache
from ..exceptions import CapabilityError
from . import schemas
from .criteria import to_criteria
from .dataset import UNSET, requires
from .edge_files import read_edges
from .spec import Cap

__all__ = ["Annotations", "Connectivity", "Skeletons", "Meshes", "Voxels", "ROIs", "Viz"]


class _Namespace:
    def __init__(self, ds):
        self._ds = ds

    def __repr__(self):
        methods = [
            m for m in dir(type(self)) if not m.startswith("_") and callable(getattr(type(self), m, None))
        ]
        return f"<{type(self).__name__} of {self._ds.label}: {', '.join(methods)}>"


def _resolve_rois(ds, rois) -> list[str] | None:
    """The neuropils asked for, given as one name or any collection of them."""
    rois = ds._resolve_opt("rois", rois, Cap.ROI_CONN, default=None)
    if rois is None:
        return None
    rois = [rois] if isinstance(rois, str) else sorted(set(rois))
    if not rois:
        raise ValueError("`rois` is empty. Leave it out to get all neuropils.")
    return rois


_SOURCE_KINDS = {
    "seatable": "FlyTable",
    "github_tsv": "public TSV",
    "cave_table": "CAVE table",
    "neuprint": "neuPrint",
    "clio": "Clio",
}


def _source_phrase(src) -> str:
    """A short human tag for where an annotation source's data lives.

    The table/base is worth showing for SeaTable and CAVE (``FlyTable main.info``);
    a ``github_tsv`` location is a long URL, so it is left off. For SeaTable it also
    names the *deployment* - ``FlyTable`` for the lab's own instance, the host
    (``cloud.seatable.io``) for a named cloud one - because the same base name can
    live on either and knowing which one you hit is the whole point of the feedback.
    """
    if src.kind == "seatable":
        from ..sources.seatable import _INSTANCES

        server = _INSTANCES.get(getattr(src, "instance", "flytable"))
        where = "FlyTable" if server is None else server.split("//")[-1].strip("/")
        return f"{where} {src.location}".rstrip()
    kind = _SOURCE_KINDS.get(src.kind, src.kind)
    if src.kind == "cave_table" and src.location:
        return f"{kind} {src.location}"
    return kind


class Annotations(_Namespace):
    """Neuron metadata: types, sides, classes, somas."""

    def __init__(self, ds):
        super().__init__(ds)
        self._memo: dict = {}  # per-handle: (source, version) -> raw table

    @requires(Cap.ANNOTATIONS)
    def get(
        self,
        x=None,
        *,
        fields: dict | None = None,
        source: str | None = None,
        raw: bool = False,
        version=None,
        units: str = "nm",
        verbose: bool = True,
        **filters,
    ) -> pd.DataFrame:
        """Annotations, with canonical columns added and every raw column kept.

        Canonical: ``id, type, side, superclass, class, subclass, nt, status,
        soma_x/y/z``. ``type`` is coalesced from ``spec.fields["type"]`` in
        priority order; ``side`` is mapped to ``left``/``right``/``center``. The
        three class levels are never coalesced into one another - each is fed from
        one column, and a dataset that lacks a level leaves it out. Pass
        ``raw=True`` for the untouched backend frame.

        ``verbose`` (default ``True``) prints one line saying which source is being
        read and whether it came from the remote server, the local cache, or a
        cache refresh. Set it ``False`` to silence that.
        """
        ds = self._ds
        v = ds._resolve_version_arg(version)
        src = (
            ds.spec.annotation_source(source)
            if source is not None
            else ds._annotation_source
        )
        if src is None:
            raise CapabilityError(
                f"{ds.label} has no annotation source configured."
            )

        table = self._table(src, v, verbose=verbose)

        if raw:
            return table.copy()

        ann = schemas.normalize_annotations(
            table, ds, id_column=src.id_column,
            fields=ds._annotation_fields(src, fields),
            version=v, units=units, position_units=src.position_units,
        )

        if x is not None or filters:
            crit = to_criteria(x) if x is not None else None
            ids = ds.ids(crit, version=version) if crit is not None else None
            if filters:
                from .criteria import NeuronCriteria, resolve_criteria

                extra = resolve_criteria(NeuronCriteria(**filters), ds, version=version)
                ids = extra if ids is None else np.intersect1d(ids, extra)
            ann = ann[ann["id"].isin(ids)].reset_index(drop=True)

        return ann

    def _table(self, src, version, *, verbose: bool = False) -> pd.DataFrame:
        """Fetch (and cache) the whole annotation table for a source.

        Two layers. The per-handle memo keeps a session consistent and cheap: a
        handle is pinned to one version, so it reads a source once and reuses it -
        which is exactly why ``at()`` returns a fresh handle instead of mutating.
        Under it, the on-disk cache is keyed by a *freshness token* (see
        ``sources.freshness``), so a *new* handle re-reads a live source that has been
        edited since, and a frozen one is served from disk forever.

        ``verbose`` narrates that decision - which source, and whether it came from
        the session memo, the on-disk cache, or the remote server. It stays off for
        the internal callers (criteria resolution, ``ids``/``search``) so that only a
        direct ``annotations.get()`` speaks.
        """
        ds = self._ds

        def say(action: str) -> None:
            if verbose:
                print(f"{ds.label}: '{src.name}' annotations "
                      f"[{_source_phrase(src)}] - {action}", flush=True)

        memo_key = (src.name, str(version))
        if memo_key in self._memo:
            say("already loaded this session.")
            return self._memo[memo_key]

        from ..sources import UNKNOWN, cache_revision, freshness, is_cacheable

        if not is_cacheable(src, version):
            say("downloading from remote (live, so never cached)...")
            table = self._memo[memo_key] = ds._fetch_annotations(src, version)
            return table

        token = freshness(src, ds, version)
        unknown = token is UNKNOWN
        key = _cache.CacheEntry(
            ds.name, version, f"annotations_{src.name}", src.location, None,
            cache_revision(src), token=None if unknown else token,
        )
        if unknown and (stored := key.latest()) is not None:
            date = datetime.fromtimestamp(stored.stat().st_mtime)
            warnings.warn(
                f"{ds.label}: could not check {_source_phrase(src)} for changes to the "
                f"{src.name!r} annotations. Using the copy from {date:%Y-%m-%d}.",
                stacklevel=4,
            )
            table = self._memo[memo_key] = key.read(stored)
            return table
        if key.exists():
            # A live source (token set) had its freshness re-checked to get here; a
            # frozen one is simply pinned by the version. Say which, so a stale-looking
            # result is never a mystery.
            say("up to date in local cache (re-validated against the source)."
                if token is not None else "reading from local cache.")
            table = key.read()
        elif not _cache.enabled():
            say("downloading from remote (caching is disabled)...")
            table = key.write(ds._fetch_annotations(src, version))
        elif key.latest() is not None:
            # An older file is still on disk: the source has moved on since we last
            # cached it, or connecto has fixed how it reads it. So this is a refresh, not
            # a first fetch. `supersede` then removes the file it replaced.
            say("local copy is out of date - refreshing the local cache from remote...")
            table = key.write(ds._fetch_annotations(src, version))
            key.supersede()
        else:
            say("downloading from remote (caching for next time)...")
            table = key.write(ds._fetch_annotations(src, version))
            key.supersede()

        self._memo[memo_key] = table
        return table

    @requires(Cap.ANNOTATIONS)
    def search(self, term: str, *, version=None, regex: bool = True) -> pd.DataFrame:
        """Rows whose `type`, `class` or `instance` matches ``term``.

        `class` here means all three levels of the hierarchy - `superclass`,
        `class` and `subclass` are separate columns holding separate tiers, and a
        free-text search that knew about only the middle one would miss
        `optic` and `KCg` while finding `Kenyon_Cell`.
        """
        ann = self.get(version=version, verbose=False)
        cols = [
            c
            for c in ("type", "superclass", "class", "subclass", "instance")
            if c in ann.columns
        ]
        mask = pd.Series(False, index=ann.index)
        for col in cols:
            s = ann[col].astype("string")
            mask |= (
                s.str.contains(term, case=False, regex=regex, na=False)
                if regex
                else s.str.lower().eq(term.lower())
            )
        return ann[mask].reset_index(drop=True)

    @requires(Cap.ANNOTATIONS)
    def ids(self, *, version=None) -> np.ndarray:
        """Every annotated neuron in the dataset."""
        got = self.get(version=version, verbose=False)
        return np.unique(got["id"].to_numpy(dtype="int64"))

    @property
    def sources(self) -> list[str]:
        return [s.name for s in self._ds.spec.annotation_sources]

    @property
    def fields(self) -> dict:
        """The field priorities in force for the source this handle will read.

        Not ``spec.fields``: a source may rename or disclaim a field (BANC's
        neuPrint mirror has no usable `side`), so the dataset's own list would
        describe a frame `get()` does not return.
        """
        return self._ds._annotation_fields(self._ds._annotation_source)


class Connectivity(_Namespace):
    """Edges, adjacency and synapses."""

    @requires(Cap.CONNECTIVITY)
    def edges(
        self,
        x=None,
        *,
        via: str = "server",
        upstream: bool = True,
        downstream: bool = True,
        by_roi: bool = False,
        rois=UNSET,
        min_weight: int = 1,
        version=None,
        cache: bool = False,
        extra: bool = False,
        autapses: bool = False,
    ) -> pd.DataFrame:
        """Edges to/from the given neurons as ``pre, post, weight``.

        A closed schema: identical columns and dtypes on every backend, so
        ``bodyId_pre`` and ``pre_pt_root_id`` both come back as ``pre``, and
        FlyWire's edge view does not smuggle in seventeen extra columns that
        hemibrain has never heard of. ``extra=True`` keeps whatever else the
        backend happened to return.

        For FlyWire's older synapses that "whatever else" is worth knowing about: their
        pre-aggregated edge view carries the six transmitter probabilities
        *averaged over the connection*, plus their standard deviations, so

            fw = cn.FlyWire(synapses="buhmann")
            fw.connectivity.edges(x, extra=True)[["pre", "post", "ach", "ach_std"]]

        gives you a per-connection transmitter profile without touching a single
        synapse. Only for those, and only when ``by_roi=False`` - the by-ROI path
        aggregates synapses itself and has nothing extra to hand over. For the
        per-synapse detail, or for any other dataset, use ``synapses(transmitters=
        True)`` and ``transmitters()``, which are the same numbers unaveraged.

        ``rois`` counts only the synapses in the given neuropils, and ``min_weight`` is
        compared with that number.

        ``autapses`` (pre == post) default to **off**. They are nearly always
        segmentation errors, neuPrint omits them entirely, and caveclient's own
        ``synapse_query`` drops them by default - so leaving them in would make the
        same neuron have different connectivity depending on which backend you
        asked. Pass ``autapses=True`` if you want them; you will get them from
        every backend that has them.

        ``via="file"`` reads the file with all edges that came with the release, which
        connecto downloads once. Without ``x``, it gives you all of them::

            mcns.connectivity.edges(via="file", min_weight=5)

        Weights are those of the server, but most files leave out partners that are mere
        fragments. ``.attrs["connecto"]["partners"]`` says what a file covers. ``by_roi``,
        ``rois`` and ``extra`` need the server.
        """
        ds = self._ds
        if via not in ("server", "file"):
            raise ValueError(f"`via` must be 'server' or 'file', got {via!r}.")
        if not (upstream or downstream):
            raise ValueError("One of `upstream` or `downstream` must be True.")
        v = ds._resolve_version_arg(version)
        if via == "file":
            if by_roi or extra or not (rois is UNSET or rois is None):
                raise CapabilityError(
                    "`by_roi`, `rois` and `extra` need `via=\"server\"`: files are only read "
                    "for how many synapses connect two neurons."
                )
            return read_edges(
                ds, v, None if x is None else ds.ids(x, version=version),
                upstream=upstream, downstream=downstream,
                min_weight=min_weight, autapses=autapses,
            )
        if x is None:
            raise ValueError(
                "Say which neurons, or pass `via=\"file\"` to get the edges of all."
            )
        ids = ds.ids(x, version=version)
        if not len(ids):
            return schemas.normalize_edges(
                pd.DataFrame(columns=["pre", "post", "weight"]), ds,
                colmap={}, version=v, extra=extra,
            )

        by_roi = ds._resolve_opt("by_roi", by_roi if by_roi else UNSET,
                                 Cap.ROI_CONN, default=False, neutral=False)
        rois = _resolve_rois(ds, rois)

        entry = None
        if cache and v.is_live:
            raise CapabilityError(
                "Live edges can change at any time, so they are not cached. Drop "
                "`cache=True`, or pin a version."
            )
        if cache:
            entry = _cache.CacheEntry(
                ds.name, v, "edges",
                ids.tobytes(), upstream, downstream, by_roi, rois, min_weight,
                ds._edge_cache_revision,
            )
            if entry.exists():
                return schemas.normalize_edges(
                    entry.read(), ds, colmap=ds._edge_colmap, version=v, extra=extra
                )

        frames = []
        if downstream:
            frames.append(
                ds._fetch_edges(pre=ids, post=None, version=v,
                                by_roi=by_roi, min_weight=min_weight, rois=rois)
            )
        if upstream:
            frames.append(
                ds._fetch_edges(pre=None, post=ids, version=v,
                                by_roi=by_roi, min_weight=min_weight, rois=rois)
            )
        raw = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

        if len(frames) > 1:
            # A query neuron connecting to another query neuron appears in both
            # the upstream and the downstream fetch.
            keys = [c for c in raw.columns if c in set(ds._edge_colmap.values())]
            dedup_on = [
                ds._edge_colmap[k] for k in ("pre", "post") if ds._edge_colmap.get(k) in keys
            ]
            if by_roi and ds._edge_colmap.get("roi") in raw.columns:
                dedup_on.append(ds._edge_colmap["roi"])
            if dedup_on:
                raw = raw.drop_duplicates(subset=dedup_on, ignore_index=True)

        if entry is not None:
            entry.write(raw)

        out = schemas.normalize_edges(
            raw, ds, colmap=ds._edge_colmap, version=v, extra=extra
        )
        if not autapses:
            prov = out.attrs["connecto"]
            out = out[out["pre"] != out["post"]].reset_index(drop=True)
            out.attrs["connecto"] = prov  # boolean masking doesn't reliably keep attrs
        return out

    @requires(Cap.CONNECTIVITY)
    def adjacency(
        self,
        sources,
        targets=None,
        *,
        version=None,
        min_weight: int = 1,
    ) -> pd.DataFrame:
        """Weight matrix, rows = sources, columns = targets."""
        ds = self._ds
        src = ds.ids(sources, version=version)
        tgt = src if targets is None else ds.ids(targets, version=version)

        edges = self.edges(
            src, upstream=False, downstream=True, min_weight=min_weight, version=version
        )
        edges = edges[edges["post"].isin(tgt)]

        adj = (
            edges.pivot_table(
                index="pre", columns="post", values="weight",
                aggfunc="sum", fill_value=0,
            )
            .reindex(index=src, columns=tgt, fill_value=0)
            .astype("int32")
        )
        adj.index.name, adj.columns.name = "pre", "post"
        return schemas.stamp(adj, ds, query="adjacency", version=ds._resolve_version_arg(version))

    @requires(Cap.SYNAPSES)
    def synapses(
        self,
        x,
        *,
        pre: bool = True,
        post: bool = True,
        min_score=UNSET,
        transmitters=UNSET,
        rois=UNSET,
        version=None,
        units: str = "nm",
    ) -> pd.DataFrame:
        """Individual synapses, positions in nanometres.

        ``min_score`` and ``transmitters`` raise on datasets that don't have them,
        rather than being quietly ignored.
        """
        ds = self._ds
        v = ds._resolve_version_arg(version)
        ids = ds.ids(x, version=version)

        min_score = ds._resolve_opt("min_score", min_score, Cap.SYNAPSE_SCORES, default=None)
        transmitters = ds._resolve_opt(
            "transmitters", transmitters, Cap.NT_PER_SYNAPSE, default=False, neutral=False
        )
        rois = _resolve_rois(ds, rois)

        frames = []
        if pre:
            frames.append(ds._fetch_synapses(
                pre=ids, post=None, version=v,
                min_score=min_score, transmitters=transmitters, rois=rois))
        if post:
            frames.append(ds._fetch_synapses(
                pre=None, post=ids, version=v,
                min_score=min_score, transmitters=transmitters, rois=rois))
        if not frames:
            raise ValueError("One of `pre` or `post` must be True.")

        if len(frames) > 1:  # those between two of the neurons are in both
            frames[1] = frames[1][~frames[1][ds._synapse_colmap["pre"]].isin(ids)]
        raw = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]

        return schemas.normalize_synapses(
            raw, ds, colmap=ds._synapse_colmap, version=v, units=units
        )

    @requires(Cap.CONNECTIVITY)
    def synapse_counts(self, x, *, by_roi: bool = False, version=None) -> pd.DataFrame:
        """Pre- and post-synapse counts per neuron."""
        ds = self._ds
        ids = ds.ids(x, version=version)

        out = self.edges(ids, version=version, by_roi=by_roi)
        group = ["roi"] if by_roi and "roi" in out.columns else []

        up = (
            out[out["post"].isin(ids)]
            .groupby(["post"] + group, as_index=False)["weight"].sum()
            .rename(columns={"post": "id", "weight": "post"})
        )
        down = (
            out[out["pre"].isin(ids)]
            .groupby(["pre"] + group, as_index=False)["weight"].sum()
            .rename(columns={"pre": "id", "weight": "pre"})
        )
        counts = pd.merge(down, up, on=["id"] + group, how="outer").fillna(0)
        for col in ("pre", "post"):
            counts[col] = counts[col].astype("int32")
        return counts[["id"] + group + ["pre", "post"]]

    @requires(Cap.NT_PER_SYNAPSE)
    def transmitters(self, x, *, version=None) -> pd.DataFrame:
        """Predicted transmitter per neuron, from its presynapses."""
        syn = self.synapses(x, pre=True, post=False, transmitters=True, version=version)
        if "nt" not in syn.columns:
            raise CapabilityError(f"{self._ds.label} returned no transmitter column.")
        counts = (
            syn.groupby(["pre", "nt"], observed=True).size().rename("n").reset_index()
        )
        top = counts.sort_values("n", ascending=False).drop_duplicates("pre")
        total = counts.groupby("pre", observed=True)["n"].sum().rename("total")
        top = top.merge(total, on="pre")
        top["confidence"] = top["n"] / top["total"]
        return (
            top.rename(columns={"pre": "id"})[["id", "nt", "confidence"]]
            .sort_values("id")
            .reset_index(drop=True)
        )


class Skeletons(_Namespace):
    """Skeletons, as navis TreeNeurons."""

    @requires(Cap.SKELETONS)
    def get(self, x, *, output: str = "navis", version=None, **opts):
        """Skeletons for the given neurons -> ``navis.NeuronList``."""
        from . import volume

        ds = self._ds
        v = ds._resolve_version_arg(version)
        ids = ds.ids(x, version=version)

        # A published precomputed skeleton is not backend data: it comes out of a
        # plain HTTPS bucket, canonical and in nanometres, whichever door fetched it.
        # So it is normalised as itself rather than through the backend's column map
        # and voxel scaling. (See PRECOMPUTED_SKELETON_COLMAP for what that cost.)
        precomputed = ds._skeleton_source(v) is not None
        colmap = volume.PRECOMPUTED_SKELETON_COLMAP if precomputed else ds._skeleton_colmap
        source_units = volume.PRECOMPUTED_SKELETON_UNITS if precomputed else None

        out = []
        for nid, raw in ds._fetch_skeletons(ids, v, **opts):
            nodes = schemas.normalize_skeleton(
                raw, ds, colmap=colmap, source_units=source_units
            )
            out.append((nid, nodes))

        if output == "raw":
            return {nid: nodes for nid, nodes in out}

        import navis

        neurons = []
        for nid, nodes in out:
            n = navis.TreeNeuron(nodes, id=nid, units="1 nm")
            n.name = str(nid)
            neurons.append(n)
        return navis.NeuronList(neurons)

    @requires(Cap.SKELETONS)
    def dotprops(self, x, *, k: int = 5, units: str = "nm", version=None):
        """Dotprops, for NBLAST. Built from the skeleton.

        ``units`` defaults to ``"nm"``, because everything connecto returns is in
        nanometres. **NBLAST is calibrated in microns.** Score it on nanometre dotprops
        and every pair collapses to the floor - two copies of the same cell type come
        back at -0.88 instead of +0.70 - which reads as "nothing is similar" rather than
        as an error. navis notices and logs a warning, but a log line is easy to miss.

        So when the next step is NBLAST, ask for microns::

            dp = ds.skeletons.dotprops(x, units="um")
            navis.nblast(dp, dp)

        If the dataset has an L2 cache, :meth:`~connecto.backends.cave.l2.L2.dotprops`
        gets there without building a skeleton first, and is much cheaper.
        """
        import navis

        if units not in ("nm", "um"):
            raise ValueError(f"`units` must be 'nm' or 'um', got {units!r}.")

        skels = self.get(x, version=version)
        if units == "um":
            skels = skels / 1000
        return navis.make_dotprops(skels, k=k)


class Meshes(_Namespace):
    """Meshes, as navis MeshNeurons."""

    @requires(Cap.MESHES)
    def get(
        self, x, *, output: str = "navis", lod=None, lod_fallback: bool = False,
        version=None, **opts,
    ):
        """Meshes for `x`, as a NeuronList (or ``output="raw"`` for trimeshes).

        ``lod`` is the level of the mesh octree, 0 being the full-resolution
        surface. Leave it as ``None`` and the dataset decides (``spec.mesh_lod``):
        the Janelia FlyEM volumes prefer level 1, because their level 0 runs to tens
        of millions of vertices per neuron, and everything else prefers level 0.

        A dataset's preference is clamped to what each object actually has, since
        octree depth varies per object - a small FlyWire neuron has exactly one
        level. A level you name yourself is not clamped: asking for one that does
        not exist raises rather than quietly handing back a different surface -
        unless you pass ``lod_fallback=True``, in which case a neuron too shallow
        for the level you asked for comes back at the coarsest level it does have.
        That is the thing to use on a mixed batch: ``lod=2, lod_fallback=True``
        gets level 2 wherever it exists and the best available elsewhere. For "the
        coarsest there is", ask for ``lod=-1``.
        """
        ds = self._ds
        v = ds._resolve_version_arg(version)
        ids = ds.ids(x, version=version)

        out = list(ds._fetch_meshes(ids, v, lod=lod, lod_fallback=lod_fallback, **opts))

        if output == "raw":
            return {nid: m for nid, m in out}

        import navis

        neurons = []
        for nid, mesh in out:
            n = navis.MeshNeuron(mesh, id=nid, units="1 nm", process=False)
            n.name = str(nid)
            neurons.append(n)
        return navis.NeuronList(neurons)


class Voxels(_Namespace):
    """Sparse volumes: every voxel belonging to a neuron.

    The one namespace whose cost varies by three orders of magnitude between
    datasets, so it is also the one that talks about cost. DVID and the aedes
    service keep a per-body index and answer in a single request; a chunkedgraph
    keeps none, and the same question there means reading dense blocks and masking
    them. ``estimate()`` says which you are in for before you commit to it.
    """

    @requires(Cap.VOXELS)
    def get(
        self,
        x,
        *,
        scale: int | None = None,
        output: str = "navis",
        units: str = "voxel",
        version=None,
        progress: bool = True,
        verbose: bool = False,
        **opts,
    ):
        """Sparse volumes for the given neurons.

        Parameters
        ----------
        scale :     int, optional
                    Pyramid level; each level halves resolution. Defaults to
                    something that returns a usable neuron without reading the whole
                    brain - **not** 0, which for a hemibrain neuron is 1.17 billion
                    voxels. ``ds.voxels.scales()`` lists what is available.
        output :    "navis" | "raw" | "rle"
                    ``navis`` gives ``VoxelNeuron``s; ``raw`` a dict of ``(N, 3)``
                    arrays; ``rle`` a dict of ``(M, 4)`` runs, which is ~20x smaller
                    and is what the wire already carries.
        units :     "voxel" | "nm"
                    Coordinate space of ``raw`` output. ``navis`` output is always
                    voxels *plus* the units metadata navis expects, so it plots and
                    measures in nm regardless.
        """
        if units not in ("voxel", "nm"):
            raise ValueError(f"`units` must be 'voxel' or 'nm', got {units!r}.")
        if output not in ("navis", "raw", "rle"):
            raise ValueError(
                f"`output` must be 'navis', 'raw' or 'rle', got {output!r}."
            )

        from .. import voxels as _voxels

        ds = self._ds
        ds._resolve_version_arg(version)
        ids = ds.ids(x, version=version)
        if scale is None:
            scale = _voxels.default_scale(ds)

        from tqdm.auto import tqdm

        out = []
        for nid in tqdm(
            ids, desc="Voxels", disable=not progress or len(ids) < 2, leave=False
        ):
            runs, resolution, stats = _voxels.fetch(ds, int(nid), scale, **opts)
            if verbose:
                print(f"{nid}: {_voxels.rle.run_voxel_count(runs):,} voxels @ {resolution} nm | {stats}")
            out.append((int(nid), runs, resolution))

        if output == "rle":
            return {nid: runs for nid, runs, _ in out}

        if output == "raw":
            return {
                nid: (
                    _voxels.to_nm(_voxels.rle.decode_runs(runs), res)
                    if units == "nm"
                    else _voxels.rle.decode_runs(runs)
                )
                for nid, runs, res in out
            }

        import navis

        neurons = []
        for nid, runs, res in out:
            # VoxelNeuron carries its own nm-per-voxel, so the coordinates stay in
            # the (compact, integral) voxel grid and navis still measures in nm.
            # Multiplying them out here would inflate the array and lose that.
            #
            # Units go in as a per-axis vector because these grids are routinely
            # anisotropic - aedes is 32x32x45, fish2 at scale 3 is 256x256x240 - and
            # a single scalar would be right about X and wrong about Z.
            n = navis.VoxelNeuron(
                _voxels.rle.decode_runs(runs),
                id=nid,
                units=(
                    f"{res[0]} nm"
                    if len(set(res)) == 1
                    else [f"{r} nm" for r in res]
                ),
            )
            n.name = str(nid)
            neurons.append(n)
        return navis.NeuronList(neurons)

    @requires(Cap.VOXELS)
    def estimate(self, x, *, scale: int | None = None, version=None) -> pd.DataFrame:
        """What ``get()`` would cost, without doing it.

        Meaningful mainly on the CAVE route, where the answer is a dense read whose
        size the caller controls. The indexed routes just say so.
        """
        from .. import voxels as _voxels

        ds = self._ds
        # Validates the version even though the volume is read from the handle's own
        # source, so a bad `version=` raises here rather than being ignored.
        ds._resolve_version_arg(version)
        ids = ds.ids(x, version=version)
        if scale is None:
            scale = _voxels.default_scale(ds)
        return pd.DataFrame([_voxels.estimate(ds, int(i), scale) for i in ids])

    @requires(Cap.VOXELS)
    def scales(self) -> tuple[int, ...]:
        """Which scales this dataset serves.

        That a scale is *available* says nothing about whether it is *affordable* -
        every CAVE dataset lists scale 0 and none of them can deliver a whole neuron
        at it. Use :meth:`estimate` for the cost.
        """
        from .. import voxels as _voxels

        return _voxels.scales(self._ds)


class ROIs(_Namespace):
    """Neuropils / brain regions."""

    @requires(Cap.ROIS)
    def list(self) -> pd.DataFrame:
        return self._ds._fetch_rois()

    @requires(Cap.ROIS)
    def hierarchy(self):
        """ROI containment tree as a ``networkx.DiGraph``."""
        return self._ds._fetch_roi_hierarchy()

    @requires(Cap.ROIS)
    def mesh(self, roi: str):
        return self._ds._fetch_roi_mesh(roi)


class Somas(_Namespace):
    @requires(Cap.SOMAS)
    def get(self, x=None, *, version=None) -> pd.DataFrame:
        ds = self._ds
        v = ds._resolve_version_arg(version)
        ids = ds.ids(x, version=version) if x is not None else None
        return ds._fetch_somas(ids, v)


class Viz(_Namespace):
    """Neuroglancer.

    ``scene()`` hands back the raw dict; ``neuroglancer_url()`` hands back a link. Both
    take the same arguments - see :func:`connecto.viz.construct_scene` - so::

        ds.viz.neuroglancer_url(ids, color_by="type")

    is a link with every cell type in its own colour, and::

        scene = ds.viz.scene(ids)
        scene = add_skeleton_layer(scene, ds.skeletons.get(ids))
        encode_url(scene, viewer="https://ngl.flywire.ai")

    is the escape hatch when the canned scene is not enough.
    """

    @requires(Cap.NEUROGLANCER)
    def scene(self, x=None, *, version=None, **kwargs) -> dict:
        from ..viz.neuroglancer import construct_scene

        ds = self._ds
        return construct_scene(ds, _viz_ids(ds, x, version), version=version, **kwargs)

    @requires(Cap.NEUROGLANCER)
    def neuroglancer_url(self, x=None, *, version=None, shorten: bool = False, **kwargs) -> str:
        from ..viz.neuroglancer import build_url

        ds = self._ds
        ids = _viz_ids(ds, x, version)
        return build_url(ds, ids, shorten=shorten, version=version, **kwargs)


def _viz_ids(ds, x, version) -> np.ndarray:
    """Resolve `x`, but keep the order the caller wrote it in.

    `ds.ids()` ends in `np.unique`, so it sorts. Everywhere else that is harmless -
    an edge list does not care. Here it is not: `seg_colors=["red", "blue"]` zips onto
    the IDs positionally, and a silently re-sorted list paints the second neuron with
    the first neuron's colour. The user sees a scene that is wrong but not obviously
    wrong, which is the worst kind. fafbseg never sorts, so this is also the difference
    between matching it and being quietly worse than it.
    """
    if x is None:
        return np.array([], dtype="int64")

    ids = ds.ids(x, version=version)

    written = _as_written(x)
    if written is None:  # a criteria query - the caller never chose an order
        return ids

    resolved = set(ids.tolist())
    kept = dict.fromkeys(i for i in written if i in resolved)
    return np.asarray(list(kept), dtype="int64")


def _as_written(x) -> list[int] | None:
    """`x` as the plain list of IDs the caller typed, or None if it was a query."""
    if isinstance(x, (int, np.integer)):
        return [int(x)]
    if isinstance(x, (list, tuple, np.ndarray, pd.Series, pd.Index)):
        values = np.asarray(x).ravel()
        if values.dtype.kind in "iu":
            return [int(v) for v in values]
    return None
