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
    # A whole CAVE handle, not just a client, so that it resolves its own version.
    from . import borrow

    cave = borrow(ds, "cave")
    if cave is not ds:
        version = cave.version  # `version` is another backend's
    return cave._query(source.location, **cave._mat_kwargs(version))
