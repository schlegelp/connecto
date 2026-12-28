"""Annotation sources.

The annotation source is *not* the query backend, and that distinction is the
thing cocoa most needed:

    maleCNS  = neuPrint backend x (neuprint | clio)  annotations
    FlyWire  = CAVE     backend x (GitHub TSV | SeaTable) annotations
    BANC     = CAVE     backend x (CAVE table | SeaTable) annotations

Modelling it as a cross-product rather than a class hierarchy is what lets
``annotations="clio"`` be a parameter instead of a subclass.
"""

from __future__ import annotations

import pandas as pd

from ..core.spec import MULTI_SEP, AnnotationSource

__all__ = ["UNKNOWN", "borrow", "cache_revision", "fetch", "freshness", "is_cacheable"]


def cache_revision(source: AnnotationSource) -> str:
    """Changes when connecto fixes how it reads a source, to disown older copies."""
    if source.kind == "cave_table":
        from ..backends.cave.query import CACHE_REVISION

        return CACHE_REVISION
    return ""


def is_cacheable(source: AnnotationSource, version) -> bool:
    """Whether a table may be kept on disk.

    Not if it can change without there being a sign of it, as there would be no telling
    when a stored copy is out of date. That is clio, and a CAVE table read live. The
    other live sources have a token for it, see :func:`freshness`.
    """
    if source.kind == "cave_table":
        return not getattr(version, "is_live", False)
    return source.kind != "clio"


def borrow(ds, kind: str):
    """This dataset seen through another of its backends.

    The cross-product in the module docstring only works if a source can reach its
    own door regardless of which one is answering queries: BANC's annotations live
    in CAVE and on neuPrint, and `BANC(backend="neuprint", annotations="cave")` has
    to be a sentence. Returns `ds` itself when it is already on that backend.

    Goes through `backends.build` so a borrowed door is a real one - same token
    resolution, same version rules, same cached client, same error translation as
    the door you came in by. Building a Dataset does no I/O; the client underneath
    is process-cached, so this is cheap enough to call per fetch.
    """
    if ds.backend_kind == kind:
        return ds

    from ..backends import build

    # Raises with a clear message if the spec declares no such backend.
    return build(ds.spec, backend=kind)


#: From `freshness`: the source can change, and there is no telling whether it has.
UNKNOWN = object()


def freshness(source: AnnotationSource, ds, version):
    """A token that changes when the source's content does.

    Folded into the annotation cache key so a *live* source (FlyTable, a re-curated
    neuPrint, a file on GitHub) turns the cache over exactly when it is edited, while a
    frozen one yields a stable token and caches forever. None means "the version already
    scopes it": a CAVE table is frozen at its materialization. ``UNKNOWN`` means that
    the source could not be asked. See :mod:`connecto.cache`.
    """
    if source.kind == "seatable":
        from .seatable import seatable_freshness

        return seatable_freshness(source, ds) or UNKNOWN
    if source.kind == "neuprint":
        from .neuprint_source import neuprint_freshness

        return neuprint_freshness(source, ds)
    if source.kind == "github_tsv":
        from .github_tsv import github_freshness

        return github_freshness(source, version) or UNKNOWN
    return None


def fetch(source: AnnotationSource, ds, version) -> pd.DataFrame:
    """Fetch a whole annotation table. Returns a *raw* frame; core normalises it."""
    if source.kind == "cave_table":
        from .cave_table import fetch_cave_table

        df = fetch_cave_table(source, ds, version)
    elif source.kind == "github_tsv":
        from .github_tsv import fetch_github_tsv

        df = fetch_github_tsv(source, ds, version)
    elif source.kind == "neuprint":
        from .neuprint_source import fetch_neuprint

        df = fetch_neuprint(source, ds, version)
    elif source.kind == "clio":
        from .clio import fetch_clio

        df = fetch_clio(source, ds, version)
    elif source.kind == "seatable":
        from .seatable import fetch_seatable

        df = fetch_seatable(source, ds, version)
    else:
        raise ValueError(f"Unknown annotation source kind: {source.kind!r}")

    if source.pivot:
        df = pivot_long(df, source)
    return df


def pivot_long(df: pd.DataFrame, source: AnnotationSource) -> pd.DataFrame:
    """Turn a long (id, key, value) table into one row per neuron.

    A neuron can legitimately carry several values for one key - a FANC MDN is tagged
    "MDN", "MDN3" *and* "moonwalker descending neuron" - so collisions are joined with
    ``MULTI_SEP`` rather than silently dropped. ``criteria._match`` splits on the same
    constant, so each member of the set stays individually findable.
    """
    key, value = source.pivot
    idc = source.id_column

    missing = [c for c in (idc, key, value) if c not in df.columns]
    if missing:
        raise KeyError(
            f"Cannot pivot annotation table: missing {missing} "
            f"(got {list(df.columns)})."
        )

    wide = df.pivot_table(
        index=idc,
        columns=key,
        values=value,
        aggfunc=lambda s: MULTI_SEP.join(sorted({str(v) for v in s if pd.notna(v)})) or pd.NA,
    )
    wide.columns.name = None
    return wide.reset_index()
