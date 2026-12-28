"""Edges read from the file that came with a release, instead of from the server.

A server is the right place to ask about some neurons. For all of them it takes hours,
and the authors of a dataset usually publish the whole edge list as a file. connecto
downloads it once and keeps it in the cache.
"""

from __future__ import annotations

import tarfile
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .. import cache
from ..exceptions import CapabilityError
from . import schemas
from .spec import EdgeFile

__all__ = ["read_edges"]


def read_edges(
    ds, version, ids, *, upstream, downstream, min_weight, autapses
) -> pd.DataFrame:
    """``pre, post, weight`` of all neurons, or of ``ids``."""
    file = _find(ds, version)
    path = _fetch(ds, version, file)
    edges = _read(path, file, ids, upstream, downstream, min_weight, autapses)

    if ids is not None and file.partners:
        sides = [c for c, on in (("pre", downstream), ("post", upstream)) if on]
        found = np.concatenate([edges[c].unique() for c in sides])
        missing = len(np.setdiff1d(ids, found))
        if missing:
            warnings.warn(
                f"{missing:,} of {len(ids):,} neurons have no such edges in the file. It "
                f"only covers {file.partners}.",
                stacklevel=4,
            )
    out = schemas.stamp(edges, ds, query="edges", version=version)
    out.attrs["connecto"] |= {"source": file.url, "partners": file.partners or "all"}
    return out


def _find(ds, version) -> EdgeFile:
    file = ds._backend.edge_files.get(str(version))
    if file is not None:
        return file

    have = {b.kind: ", ".join(b.edge_files) for b in ds.spec.backends if b.edge_files}
    if ds.backend_kind in have:
        hint = f"There is one for: {have[ds.backend_kind]}."
    elif have:
        kind, versions = next(iter(have.items()))
        hint = (
            f'There is one that matches the {kind} backend: cn.get_dataset("{ds.name}", '
            f'backend="{kind}"), for {versions}.'
        )
    else:
        hint = "Its authors publish none that connecto knows of."
    raise CapabilityError(
        f"{ds.label} ({ds.backend_kind}): no file with all edges of version {version}. {hint}"
    )


def _fetch(ds, version, file: EdgeFile) -> Path:
    """The local copy, as a Feather file with one row per connection."""
    entry = cache.CacheEntry(ds.name, version, "edge_file", file.url)
    if entry.exists():
        return entry.path
    if not (file.member or file.split):
        return cache.download(file.url, entry.path, size=file.size)

    # Work it out once and keep only the result
    with TemporaryDirectory(dir=entry.path.parent) as folder:
        raw = cache.download(file.url, Path(folder) / "edges", size=file.size)
        if file.member:
            with tarfile.open(raw) as tar:
                df = pd.read_csv(tar.extractfile(file.member), usecols=list(file.columns))
        else:
            df = pd.read_feather(raw, columns=list(file.columns))
    if file.split:
        pre, post, weight = file.columns
        df = df.groupby([pre, post], as_index=False, sort=False)[weight].sum()
    with cache.replacing(entry.path) as part:
        df.to_feather(part)
    return entry.path


def _read(path, file, ids, upstream, downstream, min_weight, autapses) -> pd.DataFrame:
    import pyarrow as pa
    import pyarrow.dataset as pads

    columns = {c: pads.field(raw) for c, raw in zip(("pre", "post", "weight"), file.columns)}
    pre, post, weight = columns.values()

    # Filtered while reading, as the whole table can take gigabytes
    keep = weight >= min_weight
    if not autapses:
        keep &= pre != post
    if ids is not None:
        ids = pa.array(ids)
        sides = [c.isin(ids) for c, on in ((pre, downstream), (post, upstream)) if on]
        keep &= sides[0] if len(sides) == 1 else sides[0] | sides[1]

    table = pads.dataset(path, format="feather").to_table(
        columns={
            c: column.cast(pa.type_for_alias(schemas.EDGE_DTYPES[c]))
            for c, column in columns.items()
        },
        filter=keep,
    )
    return table.to_pandas(split_blocks=True, self_destruct=True)
