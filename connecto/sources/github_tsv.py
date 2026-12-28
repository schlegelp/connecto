"""Annotations from a file in a GitHub repo.

FlyWire's authoritative annotations live in `flyconnectome/flywire_annotations`,
not in CAVE. This is exactly why criteria like ``type="DA1_lPN"`` cannot compile
to a CAVE filter and must be resolved client-side - see
:func:`connecto.core.criteria.resolve_criteria`.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import pandas as pd
import requests

from .. import cache
from . import UNKNOWN

__all__ = ["fetch_github_tsv", "github_freshness"]


def github_freshness(source, version):
    """The server's fingerprint of the file, or UNKNOWN if it cannot be had.

    The files are read from the `main` branch, where corrections go in long after a
    release.
    """
    try:
        r = requests.head(
            source.location.format(version=version), allow_redirects=True, timeout=10
        )
        r.raise_for_status()
        return r.headers.get("ETag") or UNKNOWN
    except requests.RequestException:
        return UNKNOWN


def fetch_github_tsv(source, ds, version) -> pd.DataFrame:
    url = source.location.format(version=version)
    # The table is what gets cached, not the file
    with TemporaryDirectory() as folder:
        # By its own name, which says whether it is compressed
        path = cache.download(url, Path(folder) / Path(urlparse(url).path).name)
        df = pd.read_csv(path, sep="," if ".csv" in url else "\t", low_memory=False)

    if source.id_column in df.columns:
        df[source.id_column] = pd.to_numeric(
            df[source.id_column], errors="coerce"
        ).astype("Int64")
        df = df[df[source.id_column].notna()]

    return df.reset_index(drop=True)
