"""Queries against CAVE's materialization service that return *every* row.

The service caps a result (at 500,000 rows, or fewer if asked to) and returns
whatever it had by then, in no particular order. The only sign of it is a
``Warning: 201 - "Limited query to 500000 rows"`` header, which caveclient passes on
as a log message. The frame looks perfectly healthy, and connectivity computed from
it is wrong in a way nothing downstream can detect.

So every query connecto makes goes through :func:`query`, which looks for that header
and, when it is there, throws the result away and asks again in smaller parts: fewer
neurons at a time, and for a single neuron that is still too much, ranges of row IDs.

Ranges of row IDs rather than ``offset``/``limit``, because the service does not
promise the same row order from one request to the next. Paging by offset can return
some rows twice and others never, with the right total.
"""

from __future__ import annotations

import logging
import threading

import pandas as pd
import requests

from ...exceptions import IncompleteResultError
from ...servers import UNAVAILABLE_CODES

logger = logging.getLogger("connecto")

__all__ = ["CACHE_REVISION", "query"]

#: Part of the key of everything cached from CAVE. Raise it after fixing something here
#: that made results wrong, so that those are not served from the cache for ever after.
#: 2: complete results.
CACHE_REVISION = "2"

#: The most rows to ask for at once. Below the service's own cap, because it does not
#: always manage that many: BANC's `codex_annotations` then fails with a 502.
MAX_ROWS = 250_000

#: How many parts to split a query into that was cut short. Each split throws one
#: result away, so more parts waste less when the result is far over the cap.
PARTS = 4

# What the service said about the last response *in this thread*: queries for
# several datasets may well be running at once.
_last = threading.local()


def _note_limit(response, *args, **kwargs):
    if "limited query" in response.headers.get("Warning", "").lower():
        _last.limited = True


def _ask(mat, name, is_view, *, limit=MAX_ROWS, **kwargs) -> tuple[pd.DataFrame, bool]:
    """One request. Returns the frame and whether it was cut short."""
    # Read off the response rather than off caveclient's log message, which is gone
    # if somebody has turned its logger down.
    hooks = mat.session.hooks["response"]
    if _note_limit not in hooks:
        hooks.append(_note_limit)

    _last.limited = False
    # Nobody reads the metadata, and for a view it is another request.
    kwargs.update(limit=limit, metadata=False)
    if is_view:
        df = mat.query_view(name, **kwargs)
    else:
        # The cap is dealt with here, so it need not alarm anybody.
        df = mat.query_table(name, log_warning=False, **kwargs)
    return df, _last.limited


def query(mat, name: str, *, is_view: bool = False, filter_in_dict=None, **kwargs):
    """``mat.query_table`` (or ``query_view``), but complete.

    Raises :class:`IncompleteResultError` rather than return part of the rows.
    """
    # Without duplicates: the same ID in two parts would return its rows twice.
    filters = {k: list(dict.fromkeys(v)) for k, v in (filter_in_dict or {}).items()}
    longest = max(filters, key=lambda k: len(filters[k]), default=None)

    def with_ids(ids):
        return {**filters, longest: ids} if longest else None

    def split(ids):
        if len(ids) < 2:
            return _by_row_id(mat, name, is_view, filter_in_dict=with_ids(ids), **kwargs)
        logger.info("%s: too many rows for %s IDs, asking in parts", name, len(ids))
        return _split(ids)

    return _in_parts(
        filters[longest] if longest else [],
        ask=lambda ids: _ask(mat, name, is_view, filter_in_dict=with_ids(ids), **kwargs),
        split=split,
    )


def _in_parts(whole, *, ask, split) -> pd.DataFrame:
    """Ask for ``whole``, and for smaller parts of it wherever that is cut short.

    ``split`` returns a list of parts, or a frame if it got hold of the rows itself.
    """
    todo, frames = [whole], []
    cap = rows = asked = 0
    while todo:
        part = todo.pop(0)
        # Going by the parts so far, is this one too large as well? Then do not wait
        # for a result only to throw it away.
        if not (rows and rows / asked * len(part) >= cap > 0):
            df, limited = ask(part)
            if not limited:
                frames.append(df)
                rows, asked = rows + len(df), asked + len(part)
                continue
            cap = len(df)
        pieces = split(part)
        if isinstance(pieces, pd.DataFrame):
            frames.append(pieces)
        else:
            todo = pieces + todo

    # Empty ones have no dtypes to speak of, and would turn IDs into floats.
    frames = [f for f in frames if len(f)] or frames[:1]
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def _split(ids) -> list:
    size = -(-len(ids) // PARTS)
    return [ids[i : i + size] for i in range(0, len(ids), size)]


def _by_row_id(mat, name, is_view, **kwargs) -> pd.DataFrame:
    """All rows, fetched as ranges of the ``id`` column."""
    try:
        end = _end_of_ids(mat, name, is_view, **kwargs)
    except (ValueError, requests.HTTPError) as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403, *UNAVAILABLE_CODES):
            raise  # nothing to do with row IDs, and explained elsewhere
        raise IncompleteResultError(
            f"CAVE limits how many rows it returns, and a query of {name!r} for "
            f"{kwargs['filter_in_dict'] or 'all rows'} is over that limit. It could "
            f"not be split by row ID either: {e}"
        ) from e

    def split(ids):
        if len(ids) < 2:
            raise IncompleteResultError(
                f"CAVE does not return all rows of {name!r} with ID {ids[0]}."
            )
        return _split(ids)

    logger.info("%s: too many rows, asking by row ID", name)
    return _in_parts(
        range(end),
        ask=lambda ids: _ask(
            mat, name, is_view,
            filter_greater_equal_dict={"id": ids.start},
            filter_less_dict={"id": ids.stop},
            **kwargs,
        ),
        split=split,
    )


def _end_of_ids(mat, name, is_view, **kwargs) -> int:
    """A number above every row ID, by at most an eighth.

    Not from the service's count of rows. IDs have gaps, and the count can be wrong
    even for a frozen materialization: BANC's `codex_annotations` has 1,994,371 rows
    at 888, and the service says 1,841,078.
    """

    def any_from(i):
        df, _ = _ask(
            mat, name, is_view, filter_greater_equal_dict={"id": i}, limit=1, **kwargs
        )
        return len(df) > 0

    low, high = 0, 100_000
    while any_from(high):
        low, high = high, high * 2
        if high >= 2**62:
            raise ValueError("the server ignores the filter on row IDs")
    while high - low > max(high // 8, 1):
        middle = (low + high) // 2
        if any_from(middle):
            low = middle
        else:
            high = middle
    return high
