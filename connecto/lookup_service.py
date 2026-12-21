"""Points to supervoxels, in one request, via a lookup service.

Reading supervoxels out of the volume costs one storage request per chunk the points
touch. Points from a skeleton or a synapse table are spread across a brain, so that is
close to one request per point, and tens of thousands of points take minutes. A
lookup service holds the supervoxel volume next to itself and answers the whole batch
in a single POST - the same question in well under a second.

These are the "transform services" fafbseg uses for ``locs_to_supervoxels``: one at
spine (``services.itanna.io``, which serves FlyWire) and one at the MRC-LMB
(``flyem.mrc-lmb.cam.ac.uk``, which serves Aedes). The wire format:

    POST {url}/query/dataset/{dataset}/s/{scale}/values_binary/format/array_float_Nx3
    body:  float32 x/y/z, in the service's own voxels, C order
    reply: one uint64 per point, 0 where there is no segment

What scales a service offers and what voxel size it expects come from its
``/info/``, which is read once per session. Its scale numbers count from its own
``voxel_size``, not from the volume's: spine lists FlyWire at 4x4x40 nm with scales
2 and up, and its scale 2 - 16x16x40 nm - is the finest level the FlyWire supervoxel
volume has. So the finest scale on offer is the same resolution the volume is read
at, and checked against 2,000 synapse positions each, both datasets give the same
supervoxel either way.

When the service is down
------------------------
It happens, and spine has gone through stretches where its front page answers while
the transform service behind it hangs until timeout. So a failed service is skipped
for five minutes rather than waited on again, and the caller falls back to reading
the volume - slower, but the same answer.
"""

from __future__ import annotations

import logging
import threading
import time
from urllib.parse import urlparse

import numpy as np

from .exceptions import ConnectoError, ConnectoServerError

__all__ = ["lookup_supervoxels", "info_url", "SERVICE_NAME"]

# What `server_status` calls these services, and the `service` of the error raised
# when none answers - one name, so `wait_until_available(service=err.service)` works.
SERVICE_NAME = "supervoxel lookup"

logger = logging.getLogger("connecto")

QUERY_PATH = "query/dataset/{dataset}/s/{scale}/values_binary/format/array_float_Nx3"

# For reading /info/, and for connecting at all. Short, because spine has been seen
# to accept the connection and then never answer, and requests' default is to wait
# for ever.
TIMEOUT = 10

# Read timeout for a query: a base plus time per point. Scaled to the batch rather
# than one generous constant, because a service that accepts the connection and then
# hangs would otherwise hold up every call for the full constant before the volume
# fallback starts. 30 s for anything up to tens of thousands of points, ~130 s for a
# full batch of a million.
READ_TIMEOUT_BASE = 30
READ_TIMEOUT_PER_POINT = 1e-4

# How long a service that failed is left alone before connecto tries it again.
DOWN_FOR = 300

# Points per request. 12 MB of float32 going out, 8 MB of uint64 coming back.
BATCH = 1_000_000

_LOCK = threading.Lock()
_INFO: dict[str, dict] = {}
_DOWN_UNTIL: dict[str, float] = {}
_UNSERVED: set[tuple[str, str]] = set()
_SESSION = None


def _session():
    import requests

    global _SESSION
    if _SESSION is None:
        _SESSION = requests.Session()
    return _SESSION


# A failed query means an outage - and the service is skipped for a while - only
# when it is the server that is down: no connection, a timeout, or a gateway
# saying the service behind it is not answering. Any other error may be down to
# this particular batch of points, so it costs only this call its fast path.
_OUTAGE_CODES = (502, 503, 504)


def _is_outage(e: Exception) -> bool:
    return _kind(e)[0] != ConnectoServerError.ERROR


def _kind(e: Exception) -> tuple[str, int | None]:
    """Which ``ConnectoServerError`` kind ``e`` is, and its HTTP status if any."""
    import requests

    response = getattr(e, "response", None)
    status = response.status_code if response is not None else None
    if isinstance(e, (requests.ConnectionError, requests.Timeout)):
        return ConnectoServerError.UNREACHABLE, None
    if status in _OUTAGE_CODES:
        return ConnectoServerError.UNAVAILABLE, status
    # Anything else came back from the server, and was wrong: a 500, a reply that
    # is not JSON or not the shape expected, a reply of the wrong length.
    return ConnectoServerError.ERROR, status


def _why(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"[:200]


def _mark_down(url: str, e: Exception) -> str:
    """Remember that ``url`` is down, say so once, and return why, for the error."""
    why = _why(e)
    with _LOCK:
        _DOWN_UNTIL[url] = time.monotonic() + DOWN_FOR
        _INFO.pop(url, None)
    # The one warning per outage. The caller's fallback message is logged at INFO,
    # so a failure is not reported twice.
    logger.warning(
        "Supervoxel lookup service at %s failed (%s); skipping it for %d minutes.",
        url, why, DOWN_FOR // 60,
    )
    return f"{url} ({why})"


def _is_down(url: str) -> bool:
    return time.monotonic() < _DOWN_UNTIL.get(url, 0)


def _warn_unserved(url: str, dataset: str) -> str:
    """Say once per session that ``url`` does not serve ``dataset``.

    Not an outage - the service answered - but without a word the caller would
    fall back to the volume, every call, for good, and be tens of times slower
    with nothing to say why.
    """
    with _LOCK:
        first = (url, dataset) not in _UNSERVED
        _UNSERVED.add((url, dataset))
    if first:
        logger.warning(
            "Supervoxel lookup service at %s does not list %r; reading the volume "
            "instead.", url, dataset,
        )
    return f"{url} (does not serve {dataset!r})"


def info_url(url: str) -> str:
    """The service's ``/info/``. With the trailing slash: without it the service
    answers with a redirect, which costs a round trip."""
    return f"{url}/info/"


def service_info(url: str) -> dict:
    """The service's ``/info/``: dataset name -> scales, voxel size, dtype.

    Cached for the session. Raises ``requests.RequestException`` if the service
    does not answer.
    """
    with _LOCK:
        if url in _INFO:
            return _INFO[url]
    r = _session().get(info_url(url), timeout=TIMEOUT)
    r.raise_for_status()
    info = r.json()
    with _LOCK:
        _INFO[url] = info
    return info


def _entry(url: str, dataset: str):
    """``(scales, voxel_size)`` for ``dataset`` at ``url``, or None if not served.

    Anything wrong with the reply - no answer, not JSON, not the shape expected -
    raises, and the caller treats all of it alike: this service cannot be used.
    """
    info = service_info(url)
    entry = info.get(dataset)  # AttributeError if the reply is not a mapping
    if entry is None:
        return None
    scales = sorted(int(s) for s in entry["scales"])
    if not scales:
        raise ValueError(f"lists no scales for {dataset!r}")
    voxel_size = np.asarray(entry["voxel_size"], dtype="float64").reshape(3)
    return scales, voxel_size


def _query(url: str, dataset: str, scale: int, voxels: np.ndarray) -> np.ndarray:
    """Post ``voxels`` (a float32 Nx3 array) and return int64 IDs."""
    endpoint = f"{url}/" + QUERY_PATH.format(dataset=dataset, scale=scale)
    out = np.empty(len(voxels), dtype="int64")
    for i in range(0, len(voxels), BATCH):
        batch = voxels[i : i + BATCH]
        read = READ_TIMEOUT_BASE + READ_TIMEOUT_PER_POINT * len(batch)
        # Bytes, not a memoryview of the array: requests takes Content-Length from
        # len(), which for an Nx3 view is N rows rather than 12N bytes, and the
        # service answers a short body with a 500.
        r = _session().post(endpoint, data=batch.tobytes(), timeout=(TIMEOUT, read))
        r.raise_for_status()
        ids = np.frombuffer(r.content, dtype="<u8")
        if len(ids) != len(batch):
            # A reply of the wrong length cannot be lined up with the points that
            # were sent. Better to fall back than to guess which ID belongs where.
            raise ValueError(f"sent {len(batch)} points, got {len(ids)} IDs back")
        # uint64 -> int64 reinterprets rather than converts: IDs fit in 63 bits.
        out[i : i + len(batch)] = ids.view("int64")
    return out


def _pick_scale(scales: list[int], scale: int | None, dataset: str) -> int:
    if scale is None:
        return scales[0]  # the finest it has
    if int(scale) not in scales:
        raise ValueError(
            f"The supervoxel lookup service serves {dataset!r} at scale "
            f"{', '.join(map(str, scales))} only, got scale={scale}."
        )
    return int(scale)


def lookup_supervoxels(
    source, locs_nm, *, scale: int | None = None, required: bool = False
) -> np.ndarray | None:
    """Supervoxel IDs at ``locs_nm`` (an Nx3 array in nanometres), as int64.

    Tries each of ``source.urls`` in turn. Returns ``None`` when none of them could
    answer, so the caller can read the volume instead - unless ``required``, in
    which case that raises. ``scale=None`` asks for the finest scale offered.
    Points with a non-finite coordinate are not sent, and come back as 0.

    ``required`` also means a service that failed recently is tried anyway: the
    caller has said there is no other route, so skipping it would only turn
    "it is back" into five more minutes of errors.

    A ``scale`` the service does not offer is a mistake in the call, not an outage,
    so that raises whatever ``required`` says.
    """
    import requests

    locs_nm = np.asarray(locs_nm, dtype="float64").reshape(-1, 3)
    finite = np.isfinite(locs_nm).all(axis=1)
    out = np.zeros(len(locs_nm), dtype="int64")
    if not finite.any():
        return out
    tried = []
    # What the last service to fail did, so a `required` error can say whether it
    # was the network, the server refusing, or the server breaking - three things
    # with three different fixes. None while every service merely lacked the data.
    last_kind, last_status = None, None

    for url in source.urls:
        if not required and _is_down(url):
            tried.append(f"{url} (failed recently)")
            continue

        try:
            entry = _entry(url, source.dataset)
        except (requests.RequestException, ValueError, KeyError, TypeError,
                AttributeError) as e:
            tried.append(_mark_down(url, e))
            last_kind, last_status = _kind(e)
            continue
        if entry is None:
            tried.append(_warn_unserved(url, source.dataset))
            continue

        scales, voxel_size = entry
        s = _pick_scale(scales, scale, source.dataset)
        # Floor, not round: a voxel is the box from its corner, and this is the
        # same conversion the volume reader makes.
        voxels = locs_nm[finite] / voxel_size
        np.floor(voxels, out=voxels)
        voxels = voxels.astype("<f4")

        try:
            ids = _query(url, source.dataset, s, voxels)
        except (requests.RequestException, ValueError) as e:
            last_kind, last_status = _kind(e)
            if _is_outage(e):
                tried.append(_mark_down(url, e))
            else:
                tried.append(f"{url} ({_why(e)})")
                logger.warning(
                    "Supervoxel lookup service at %s could not answer this request "
                    "(%s).", url, _why(e),
                )
            continue

        logger.debug("Looked up %d points at %s (scale %d).", len(ids), url, s)
        out[finite] = ids
        return out

    if required:
        msg = (
            f"No supervoxel lookup service could answer for {source.dataset!r}. "
            f"Tried: {'; '.join(tried)}. Use via='volume' to read the volume instead."
        )
        if last_kind is None:
            # Every service answered and none has the data: not an outage, and
            # nothing waiting would fix.
            raise ConnectoError(msg)
        # Otherwise the same error every other upstream failure raises, so the
        # documented `except co.ConnectoServerError` catches this one too.
        raise ConnectoServerError(
            msg,
            kind=last_kind,
            service=SERVICE_NAME,
            server=urlparse(source.urls[0]).netloc,
            status=last_status,
        )
    return None


def _reset() -> None:
    """Forget cached /info/ replies and failures. For tests."""
    with _LOCK:
        _INFO.clear()
        _DOWN_UNTIL.clear()
        _UNSERVED.clear()
