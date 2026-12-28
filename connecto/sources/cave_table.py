"""Annotations from a CAVE table.

Note the client here comes from the *spec's* CAVE backend, not from whichever
backend is currently answering queries. That is not a technicality - it is the
orthogonality claim made good.

BANC is served by CAVE (materialization 888) and by neuPrint (``banc:v888``), and
those are the same snapshot: its neuPrint body IDs are valid CAVE root IDs. But
the rich annotations (32 classification systems) live only in CAVE's
``codex_annotations``. So ``BANC(backend="neuprint")`` reads its edges from
neuPrint and its annotations from CAVE, and neither knows about the other.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["fetch_cave_table"]


def fetch_cave_table(source, ds, version) -> pd.DataFrame:
    # This borrows a whole CAVE *handle*, not just a client, so the version it reads at
    # is resolved by the same rules a first-class CAVE handle uses - rather than the
    # "newest materialization" this used to guess at, which was a third spelling of a
    # decision `CAVEDataset._resolve_version` already owns.
    from . import borrow

    cave = borrow(ds, "cave")
    if cave is not ds:
        version = cave.version  # `version` is another backend's
    return cave._query(source.location, **cave._mat_kwargs(version))
