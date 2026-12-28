"""Edges read from the file that came with a release, instead of from the server.

A server is the right place to ask about some neurons. For all of them it takes hours,
and the authors of a dataset usually publish the whole edge list as a file. connecto
downloads it once and keeps it in the cache.
"""

from __future__ import annotations

import tarfile
import warnings
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .. import cache
from ..exceptions import CapabilityError
from . import schemas
from .dataset import how_to_build
from .spec import EdgeFile

__all__ = ["read_edges"]


def read_edges(
    ds, version, ids, *, upstream, downstream, min_weight, autapses
) -> pd.DataFrame:
    """``pre, post, weight`` of all neurons, or of ``ids``."""
    file = _find(ds, version)
    if ids is not None and not len(ids):  # not worth a download
        columns = ("pre", "post", "weight")
        edges = pd.DataFrame({c: pd.Series(dtype=schemas.EDGE_DTYPES[c]) for c in columns})
    else:
        with _local(ds, file) as path:
            edges = _read(path, file, ids, upstream, downstream, min_weight, autapses)
        if ids is not None and file.partners:
            sides = [c for c, on in (("pre", downstream), ("post", upstream)) if on]
            found = np.concatenate([edges[c].unique() for c in sides])
            missing = len(np.setdiff1d(ids, found))
            if missing:
                warnings.warn(
                    f"{missing:,} of {len(ids):,} neurons have no such edges in the file. "
                    f"It only covers {file.partners}.",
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
            f"There is one that matches the {kind} backend: "
            f"{how_to_build(ds.spec, backend=kind)}, for {versions}."
        )
    else:
        hint = "Its authors publish none that connecto knows of."
    raise CapabilityError(
        f"{ds.label} ({ds.backend_kind}): no file with all edges of version {version}. {hint}"
    )


@contextmanager
def _local(ds, file: EdgeFile):
    """The path of a Feather file with one row per connection.

    From the cache, or gone after use if that is switched off.
    """
    # Not by version, as two backends can call the same one by different names
    entry = cache.CacheEntry(ds.name, "edge_files", "edge_file", file.url)
    if entry.exists():
        yield entry.path
        return

    with TemporaryDirectory(dir=entry.path.parent if cache.enabled() else None) as folder:
        path = entry.path if cache.enabled() else Path(folder) / "table"
        if not (file.member or file.split or file.url.endswith(".csv.gz")):
            cache.download(file.url, path, size=file.size)
        else:  # work it out once and keep only the result
            raw = cache.download(file.url, Path(folder) / "raw", size=file.size)
            with cache.replacing(path) as part:
                _convert(raw, file).to_feather(part)
        yield path


def _convert(raw: Path, file: EdgeFile) -> pd.DataFrame:
    if file.member:
        with tarfile.open(raw) as tar:
            df = pd.read_csv(tar.extractfile(file.member), usecols=list(file.columns))
    elif file.url.endswith(".csv.gz"):
        df = pd.read_csv(raw, compression="gzip", usecols=list(file.columns))
    else:
        df = pd.read_feather(raw, columns=list(file.columns))
    if file.split:
        pre, post, weight = file.columns
        df = df.groupby([pre, post], as_index=False, sort=False)[weight].sum()
    return df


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
    if table["pre"].num_chunks < 2:
        # So small that the frame would share its memory, which is read-only
        return table.to_pandas().copy()
    return table.to_pandas(split_blocks=True, self_destruct=True)
