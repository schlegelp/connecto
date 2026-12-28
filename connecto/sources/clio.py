"""Annotations from clio, Janelia's curation database.

Optional: ``pip install connecto[clio]``. clio is the *live* annotation store for
maleCNS and MANC; the neuPrint copy is a snapshot of it.
"""

from __future__ import annotations

import pandas as pd

from ..auth import get_token
from ..exceptions import IncompleteResultError, MissingDependencyError
from ..servers import upstream_errors

__all__ = ["connect", "fetch_clio"]


def connect(dataset: str):
    """A clio client for connecto alone.

    clio-py makes the first client of a session the default for all of its functions.
    If that were this one, then the user's own calls would go to a dataset they did not
    choose, without any sign of it.
    """
    from clio import client as clio_client

    default = clio_client.DEFAULT_CLIO_CLIENT
    client = clio_client.Client(dataset=dataset, token=get_token("clio").token)
    if default is None:
        clio_client.DEFAULT_CLIO_CLIENT = None
        clio_client.CLIO_CLIENTS.clear()
    return client


def fetch_clio(source, ds, version) -> pd.DataFrame:
    try:
        import clio
    except ModuleNotFoundError as e:
        raise MissingDependencyError.for_extra(
            "clio-py", "clio", f"Fetching clio annotations for {ds.label}"
        ) from e

    # The dataset belongs to the client. As an argument of `fetch_annotations` it
    # would be one more *filter*, which matches no neuron and raises nothing.
    #
    # `version` is not used: this is the live database, which has a head and no versions
    # that match neuPrint's.
    with upstream_errors("clio", dataset=ds):
        df = clio.fetch_annotations(client=connect(source.location))

    # clio speaks snake_case where neuPrint speaks camelCase. connecto does not
    # guess between them (cocoa's `_find_column` did): the source's own `fields`
    # name the exact columns.
    if df.empty:
        raise IncompleteResultError(
            f"clio returned no annotations for its dataset {source.location!r}."
        )
    return df.reset_index(drop=True)
