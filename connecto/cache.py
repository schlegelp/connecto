"""On-disk cache.

Layout::

    ~/.connecto/cache/<dataset>/<version>/<kind>_<hash>.feather

or, if ``CONNECTO_CACHE_DIR`` is set, in the subfolder ``connecto_cache`` of that.

Staleness is handled by what goes into the key, and that differs by what the source
is (see :func:`connecto.sources.freshness` and ``Annotations._table``):

* A **materialization** is frozen, so a CAVE annotation table and a neuPrint version
  string are content-stable at a given version - the version in the key is enough,
  and a frozen dataset caches forever.
* The **live** sources are not: FlyTable (SeaTable) is edited daily and is
  independent of any materialization, a neuPrint instance can be re-curated under the
  same version tag, and a file on GitHub is read from a branch. For those a *freshness
  token* joins the key - SeaTable's ``COUNT(*)``/``MAX(_mtime)``, neuPrint's
  ``lastDatabaseEdit``, GitHub's ``ETag`` - so it turns over exactly when the source
  does. ``CacheEntry.supersede`` then drops the file it
  replaced, so a live source keeps one entry, not one per edit.

Frames are written as Feather, falling back to pickle for the ones Arrow cannot
hold - a SeaTable table with a mixed ``int``/``str`` object column, say. Without
that fallback such a frame *silently never cached*: the write raised, the entry was
deleted, and the next call re-downloaded the lot (aedes' FlyTable annotations,
17k rows, on every ``.annotations.get()``). Pickle round-trips the frame exactly,
so a cache hit is byte-for-byte what a miss would have returned.

We cache annotation tables, ROI hierarchies and HTTP downloads - things that are
large, slow, and fetched over and over. We deliberately do **not** cache
connectivity or synapse queries by default: the key space is unbounded and it
would quietly fill the user's disk. Pass ``cache=True`` to opt in.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import warnings
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import pandas as pd
import requests

from .exceptions import ConnectoError, NoSuchDatasetError

__all__ = ["cache_dir", "clear", "size", "enabled", "CacheEntry", "download"]


def _root() -> Path:
    """Always a folder of connecto's own, as `clear` deletes all that is in it.

    Not just "connecto", which is what a checkout of the source code is called.
    """
    if folder := os.environ.get("CONNECTO_CACHE_DIR"):
        return Path(folder).expanduser() / "connecto_cache"
    return Path("~/.connecto/cache").expanduser()


CACHE_ROOT = _root()


def enabled() -> bool:
    return not os.environ.get("CONNECTO_NO_CACHE")


_UNSAFE = re.compile(r'[<>:"/\\|?*\s]+')


def _safe(part) -> str:
    """The name of a single folder, which cannot lead anywhere else.

    neuPrint versions look like "banc:v888" - fine on POSIX, illegal on Windows.
    """
    name = _UNSAFE.sub("_", str(part)).strip("_")
    return "_" if name in ("", ".", "..") else name


def cache_dir(*parts) -> Path:
    d = CACHE_ROOT.joinpath(*[_safe(p) for p in parts])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _hash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
    return h.hexdigest()[:12]


class CacheEntry:
    """A single cached DataFrame.

    Stored as Feather where possible and pickle otherwise, under the same stem.
    ``read``/``exists`` prefer whichever is present (Feather first).
    """

    def __init__(self, dataset: str, version, kind: str, *key_parts, token=None):
        d = cache_dir(dataset, str(version))
        # The token comes last and on its own, so that copies of the same thing from
        # different times can be told from copies of something else.
        self._stem = f"{kind}_{_hash(*key_parts)}"
        stem = d / (self._stem if token is None else f"{self._stem}_{_hash(token)}")
        self.path = Path(f"{stem}.feather")
        self._pickle = Path(f"{stem}.pkl")
        self._family = (d, f"{kind}_")

    def supersede(self) -> None:
        """Delete other entries in this ``(dataset, version, kind)`` family.

        For the annotation cache only, where a *freshness token* is part of the key:
        when a live source is edited the token turns over and a new file is written,
        so without this the old snapshots would pile up, one per edit. Kept opt-in on
        purpose - the connectivity cache deliberately holds many entries under the one
        ``edges`` kind, and sweeping those would throw away good caches.
        """
        d, prefix = self._family
        keep = {self.path.name, self._pickle.name}
        for f in d.glob(f"{prefix}*"):
            # A `.part` is being written by somebody else right now
            if f.name not in keep and f.suffix != ".part":
                f.unlink(missing_ok=True)

    def _hit(self) -> Path | None:
        """The stored file for this key, Feather preferred, or None."""
        if not enabled():
            return None
        if self.path.exists():
            return self.path
        if self._pickle.exists():
            return self._pickle
        return None

    def exists(self) -> bool:
        return self._hit() is not None

    def latest(self) -> Path | None:
        """The newest copy, under whichever freshness token, or None."""
        if not enabled():
            return None
        files = [
            f for f in self.path.parent.glob(f"{self._stem}*")
            if f.suffix in (".feather", ".pkl")
        ]
        return max(files, key=lambda f: f.stat().st_mtime, default=None)

    def read(self, path: Path | None = None) -> pd.DataFrame:
        path = path or self._hit()
        return pd.read_pickle(path) if path.suffix == ".pkl" else pd.read_feather(path)

    def write(self, df: pd.DataFrame) -> pd.DataFrame:
        if not enabled():
            return df
        # Feather can't round-trip a non-default index; reset it for both formats.
        df = df.reset_index(drop=True)
        try:
            with replacing(self.path) as part:
                df.to_feather(part)
            self._pickle.unlink(missing_ok=True)  # one canonical copy per key
        except OSError:
            pass  # no room, or not allowed to. A pickle would fare no better
        except Exception:
            # Feather can't hold this frame - an object column of mixed type, say.
            # Fall back to pickle rather than never caching it (which just silently
            # re-downloads every call). A failure to cache must never fail the query.
            self.path.unlink(missing_ok=True)
            try:
                with replacing(self._pickle) as part:
                    df.to_pickle(part)
            except Exception:
                pass
        return df


@contextmanager
def replacing(path: Path):
    """Write to the path this yields, which becomes ``path`` only if all goes well.

    So stopping half way does not leave half a file that looks like a whole one, and
    two processes that write the same file do not get in each other's way.
    """
    part = path.with_name(f"{path.name}.{uuid4().hex[:8]}.part")
    try:
        yield part
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def download(url: str, to: Path, *, verbose: bool = True, size: str = "") -> Path:
    """Download a public URL to a file. ``size`` is only mentioned to the user."""
    from .servers import server_errors

    parsed = urlparse(url)
    if verbose:
        note = f" ({size})" if size else ""
        print(f"Downloading {Path(parsed.path).name} from {parsed.netloc}{note}...",
              end=" ", flush=True)

    # Errors name the host, as it is not the server of the dataset. And there are no
    # logins here, so a refusal is not about anybody's token.
    with (
        server_errors(parsed.netloc),
        requests.get(url, allow_redirects=True, stream=True, timeout=60) as r,
    ):
        if 400 <= r.status_code < 500:
            raise ConnectoError(
                f"{parsed.netloc} does not hand out this file (HTTP {r.status_code}): {url}"
            )
        r.raise_for_status()
        with replacing(to) as part, open(part, "wb") as f:  # text mode would corrupt it
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
            # urllib3 1.x does not mind a connection that closes early
            size = r.headers.get("Content-Length")
            if size and "Content-Encoding" not in r.headers and f.tell() != int(size):
                raise requests.ConnectionError(
                    f"got {f.tell():,} of {int(size):,} bytes of {url}"
                )

    if verbose:
        print("Done.")
    return to


def clear(dataset: str | None = None):
    """Delete cached data - for one dataset (by its ``ds.name``), or all of it.

    Raises :class:`~connecto.exceptions.NoSuchDatasetError` if nothing is cached under
    that name. Datasets that are already in use keep what they have in memory.
    """
    target = CACHE_ROOT
    if dataset is not None:
        # Compared by name, as `exists()` ignores the case on some file systems
        names = sorted(d.name for d in CACHE_ROOT.glob("*") if d.is_dir())
        if _safe(dataset) not in names:
            have = f"There is: {', '.join(names)}." if names else "The cache is empty."
            raise NoSuchDatasetError(f"Nothing is cached for {dataset!r}. {have}")
        target = CACHE_ROOT / _safe(dataset)
    if not target.exists():
        return

    shutil.rmtree(target)
    warnings.warn(
        "Cleared the cache on disk. Datasets that you have already created still hold "
        "their annotations in memory: create them again to get fresh ones.",
        stacklevel=2,
    )


def size() -> int:
    """Total size of the cache in bytes."""
    if not CACHE_ROOT.exists():
        return 0
    return sum(f.stat().st_size for f in CACHE_ROOT.rglob("*") if f.is_file())
