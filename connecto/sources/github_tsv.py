"""Annotations from a file in a GitHub repo.

FlyWire's authoritative annotations live in `flyconnectome/flywire_annotations`,
not in CAVE. This is exactly why criteria like ``type="DA1_lPN"`` cannot compile
to a CAVE filter and must be resolved client-side - see
:func:`connecto.core.criteria.resolve_criteria`.
"""

from __future__ import annotations

import pandas as pd
import requests

from .. import cache

__all__ = ["fetch_github_tsv", "github_freshness"]


def github_freshness(source, version) -> str | None:
    """The server's fingerprint of the file, or None if it cannot be had.

    The files are read from the `main` branch, where corrections go in long after a
    release. They used to be cached for good, so that nobody got to see one.
    """
    try:
        r = requests.head(
            source.location.format(version=version), allow_redirects=True, timeout=10
        )
        r.raise_for_status()
        return r.headers.get("ETag")
    except requests.RequestException:
        return None


def fetch_github_tsv(source, ds, version) -> pd.DataFrame:
    url = source.location.format(version=version)
    # Asked for only when there is no table of this content yet, so not an older copy
    path = cache.download(url, force=True)

    sep = "\t" if path.suffix in (".tsv", ".dat") or ".tsv" in url else ","
    df = pd.read_csv(path, sep=sep, low_memory=False)

    if source.id_column in df.columns:
        df[source.id_column] = pd.to_numeric(
            df[source.id_column], errors="coerce"
        ).astype("Int64")
        df = df[df[source.id_column].notna()]

    # "x,y,z" -> three columns that `fields` can point at, as for neuPrint
    if "somaLocation" in df.columns:
        xyz = df.pop("somaLocation").str.split(",", expand=True).astype("float64")
        df[["soma_x", "soma_y", "soma_z"]] = xyz.to_numpy()

    return df.reset_index(drop=True)
