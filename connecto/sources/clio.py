"""Annotations from clio, Janelia's curation database.

Optional: ``pip install connecto[clio]``. clio is the *live* annotation store for
maleCNS and MANC; the neuPrint copy is a snapshot of it.
"""

from __future__ import annotations

import pandas as pd

from ..auth import get_token
from ..exceptions import IncompleteResultError, MissingDependencyError
from ..servers import upstream_errors

__all__ = ["fetch_clio"]


def fetch_clio(source, ds, version) -> pd.DataFrame:
    try:
        import clio
    except ModuleNotFoundError as e:
        raise MissingDependencyError.for_extra(
            "clio-py", "clio", f"Fetching clio annotations for {ds.label}"
        ) from e

    # The dataset belongs to the client. As an argument of `fetch_annotations` it
    # would be one more *filter*, which matches no neuron and raises nothing.
    with upstream_errors("clio", dataset=ds):
        client = clio.Client(dataset=source.location, token=get_token("clio").token)
        df = clio.fetch_annotations(client=client)

    # clio speaks snake_case where neuPrint speaks camelCase. connecto does not
    # guess between them (cocoa's `_find_column` did): the source's own `fields`
    # name the exact columns.
    if df.empty:
        raise IncompleteResultError(
            f"clio returned no annotations for its dataset {source.location!r}."
        )
    return df.reset_index(drop=True)
