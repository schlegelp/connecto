"""Annotations from clio, Janelia's curation database.

Optional: ``pip install connecto[clio]``. clio is the *live* annotation store for
maleCNS and MANC; the neuPrint copy is a snapshot of it.
"""

from __future__ import annotations

import pandas as pd

from ..exceptions import IncompleteResultError, MissingDependencyError

__all__ = ["fetch_clio"]


def fetch_clio(source, ds, version) -> pd.DataFrame:
    try:
        import clio
    except ModuleNotFoundError as e:
        raise MissingDependencyError.for_extra(
            "clio-py", "clio", f"Fetching clio annotations for {ds.label}"
        ) from e

    from ..auth import get_token

    # The dataset belongs to the client. As an argument of `fetch_annotations` it
    # would be one more *filter*, which matches no neuron and raises nothing.
    client = clio.Client(dataset=source.location, token=get_token("clio").token)

    # clio speaks snake_case where neuPrint speaks camelCase. connecto does not
    # guess between them (cocoa's `_find_column` did): the source's own `fields`
    # name the exact columns.
    df = clio.fetch_annotations(client=client)
    if df.empty:
        raise IncompleteResultError(
            f"clio returned no annotations for its dataset {source.location!r}."
        )
    return df.reset_index(drop=True)
