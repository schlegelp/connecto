"""Queries against CAVE's materialization service that return *every* row.

The service caps a result (at 500,000 rows, at the time of writing) and returns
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

logger = logging.getLogger("connecto")

__all__ = ["query", "query_whole_table"]

#: How many parts to split a query into that was cut short. Each split throws one
#: result away, so more parts waste less when the result is far over the cap.
PARTS = 4

#: Rows per request when reading a whole table. Well below the cap, because BANC's
#: `codex_annotations` has been seen to fail outright in larger requests.
PAGE = 100_000

# What the service said about the last response *in this thread*: queries for
# several datasets may well be running at once.
_last = threading.local()


def _note_limit(response, *args, **kwargs):
    if "limited query" in response.headers.get("Warning", "").lower():
        _last.limited = True


def _ask(mat, name, is_view, **kwargs) -> tuple[pd.DataFrame, bool]:
    """One request. Returns the frame and whether it was cut short."""
    # Read off the response rather than off caveclient's log message, which is gone
    # if somebody has turned its logger down.
    hooks = mat.session.hooks["response"]
    if _note_limit not in hooks:
        hooks.append(_note_limit)

    _last.limited = False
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
    todo = [{k: list(dict.fromkeys(v)) for k, v in (filter_in_dict or {}).items()}]
    frames = []
    while todo:
        filters = todo.pop()
        df, limited = _ask(mat, name, is_view, filter_in_dict=filters or None, **kwargs)
        if not limited:
            frames.append(df)
            continue

        longest = max(filters, key=lambda k: len(filters[k]), default=None)
        if longest is not None and len(filters[longest]) > 1:
            ids = filters[longest]
            logger.info("%s: too many rows for %s IDs, asking in parts", name, len(ids))
            size = -(-len(ids) // PARTS)
            parts = [ids[i : i + size] for i in range(0, len(ids), size)]
            # Reversed, as the last one is taken next, which keeps the order.
            todo += [{**filters, longest: part} for part in reversed(parts)]
        else:
            frames += _by_row_id(
                mat, name, is_view, parts=PARTS, filter_in_dict=filters or None, **kwargs
            )
    return _concat(frames)


def query_whole_table(mat, name: str, **kwargs) -> pd.DataFrame:
    """A whole table, for those that do not come back in a single request."""
    # Only good for an estimate. The count can be out of date even for a frozen
    # materialization: BANC's `codex_annotations` has 1,994,371 rows at 888, and the
    # service says 1,841,078.
    n = mat.get_annotation_count(name, version=kwargs.get("materialization_version"))
    logger.info("Fetching %s (about %s rows) in parts of %s...", name, n, PAGE)
    return _concat(_by_row_id(mat, name, False, parts=max(1, -(-n // PAGE)), **kwargs))


def _by_row_id(mat, name, is_view, *, parts, **kwargs) -> list[pd.DataFrame]:
    """All rows, fetched as ranges of the ``id`` column."""
    try:
        end = _end_of_ids(mat, name, is_view, **kwargs)
    except (ValueError, requests.HTTPError) as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403, 502, 503, 504):
            raise  # nothing to do with row IDs, and explained elsewhere
        raise IncompleteResultError(
            f"CAVE limits how many rows it returns, and a query of {name!r} for "
            f"{_describe(kwargs.get('filter_in_dict'))} is over that limit. It could "
            f"not be split by row ID either: {e}"
        ) from e

    edges = sorted({end * i // parts for i in range(parts + 1)})
    todo = list(zip(edges, edges[1:]))[::-1]
    frames = []
    while todo:
        start, stop = todo.pop()
        df, limited = _ask(
            mat, name, is_view,
            filter_greater_equal_dict={"id": start},
            filter_less_dict={"id": stop},
            **kwargs,
        )
        if not limited:
            frames.append(df)
        elif stop - start > 1:
            middle = (start + stop) // 2
            todo += [(middle, stop), (start, middle)]
        else:
            raise IncompleteResultError(
                f"CAVE does not return all rows of {name!r} with ID {start}."
            )
    return frames


def _end_of_ids(mat, name, is_view, **kwargs) -> int:
    """A number above every row ID, by at most an eighth.

    Row IDs have gaps, so a count says nothing about the largest one.
    """

    def any_from(i):
        df, _ = _ask(
            mat, name, is_view, filter_greater_equal_dict={"id": i}, limit=1, **kwargs
        )
        return len(df) > 0

    low, high = 0, PAGE
    while any_from(high):
        low, high = high, high * 2
        if high >= 2**63:
            raise ValueError("the server ignores the filter on row IDs")
    while high - low > max(high // 8, 1):
        middle = (low + high) // 2
        if any_from(middle):
            low = middle
        else:
            high = middle
    return high


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if len(frames) == 1:
        return frames[0]
    # Empty ones have no dtypes to speak of, and would turn IDs into floats.
    frames = [f for f in frames if len(f)] or frames[:1]
    for f in frames:
        f.attrs = {}  # describes the part, not the whole
    return pd.concat(frames, ignore_index=True)


def _describe(filters) -> str:
    if not filters:
        return "all rows"
    return " and ".join(f"{k} = {', '.join(map(str, v))}" for k, v in filters.items())
