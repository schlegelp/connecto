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
import re
import threading

import pandas as pd
import requests

from ...exceptions import IncompleteResultError
from ...servers import UNAVAILABLE_CODES

logger = logging.getLogger("connecto")

__all__ = ["CACHE_REVISION", "query"]

#: Part of the key of everything cached from CAVE. Raise it after fixing something here
#: that made results wrong, so that those are not served from the cache for ever after.
#: rev2: complete results.
CACHE_REVISION = "rev2"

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
    found = re.search(
        r"limited query to (\d+)", response.headers.get("Warning", ""), re.IGNORECASE
    )
    if found:
        _last.cap = int(found.group(1))


def _ask(mat, name, is_view, *, limit=MAX_ROWS, **kwargs) -> tuple[pd.DataFrame, int]:
    """One request. Returns the frame and, if it was cut short, at how many rows.

    The frame can have fewer. For a live query, caveclient asks for the neurons as they
    were at the last materialization, and then drops what is no longer theirs.
    """
    # Read off the response rather than off caveclient's log message, which is gone
    # if somebody has turned its logger down.
    hooks = mat.session.hooks["response"]
    if _note_limit not in hooks:
        hooks.append(_note_limit)

    _last.cap = 0
    # Nobody reads the metadata, and for a view it is another request.
    kwargs.update(limit=limit, metadata=False)
    if is_view:
        df = mat.query_view(name, **kwargs)
    else:
        # The cap is dealt with here, so it need not alarm anybody.
        df = mat.query_table(name, log_warning=False, **kwargs)
    return df, _last.cap


def query(
    mat, name: str, *, is_view: bool = False, row_id: str = "id", filter_in_dict=None,
    **kwargs,
) -> pd.DataFrame:
    """``mat.query_table`` (or ``query_view``), but complete.

    ``row_id`` is the column that numbers the rows. A view need not call it ``id``.

    Raises :class:`IncompleteResultError` rather than return part of the rows.
    """
    # Without duplicates: the same ID in two parts would return its rows twice.
    filters = {k: list(dict.fromkeys(v)) for k, v in (filter_in_dict or {}).items()}
    longest = max(filters, key=lambda k: len(filters[k]), default=None)

    def with_ids(ids):
        return {**filters, longest: ids} if longest else None

    return _in_parts(
        [filters.get(longest, [])],
        ask=lambda ids: _ask(mat, name, is_view, filter_in_dict=with_ids(ids), **kwargs),
        ask_single=lambda ids: _by_row_id(
            mat, name, is_view, row_id, filter_in_dict=with_ids(ids), **kwargs
        ),
    )


def _in_parts(todo: list, *, ask, ask_single) -> pd.DataFrame:
    """Ask for every part in ``todo``, and for parts of those that are cut short.

    ``ask_single`` gets the rows of a part that cannot be split any further.
    """
    todo, frames = list(todo), []
    rows = asked = 0
    cap = float("inf")  # until a part is cut short
    while todo:
        part = todo.pop(0)
        # Ask, unless the parts so far say that this one is too large as well. Then
        # there is no point in waiting for a result only to throw it away.
        if rows == 0 or rows / asked * len(part) < cap:
            df, cut_at = ask(part)
            if not cut_at:
                frames.append(df)
                rows, asked = rows + len(df), asked + len(part)
                continue
            cap = cut_at
        if len(part) < 2:
            frames.append(ask_single(part))
        else:
            todo = _split(part) + todo

    # Empty ones have no dtypes to speak of, and would turn IDs into floats.
    frames = [f for f in frames if len(f)] or frames[:1]
    return pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]


def _split(ids) -> list:
    size = -(-len(ids) // PARTS)
    return [ids[i : i + size] for i in range(0, len(ids), size)]


def _by_row_id(mat, name, is_view, row_id, **kwargs) -> pd.DataFrame:
    """All rows, fetched as ranges of the ``row_id`` column."""
    logger.info("%s: too many rows, asking by row ID", name)
    without_row_ids = dict(kwargs)
    # For a live query, caveclient filters the frame again, which takes the column.
    columns = kwargs.get("select_columns")
    if add := bool(columns) and row_id not in columns:
        kwargs["select_columns"] = [*columns, row_id]
    try:
        end = _end_of_ids(mat, name, is_view, row_id, **kwargs)
    except (ValueError, requests.HTTPError) as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403, *UNAVAILABLE_CODES):
            raise  # nothing to do with row IDs, and explained elsewhere
        # No such column, then. The service's own limit is higher and may be enough.
        df, cut_at = _ask(mat, name, is_view, limit=None, **without_row_ids)
        if not cut_at:
            return df
        raise IncompleteResultError(
            f"CAVE limits how many rows it returns, and a query of {name!r} for "
            f"{kwargs['filter_in_dict'] or 'all rows'} is over that limit. It could "
            f"not be split by row ID either: {e}"
        ) from e

    def give_up(ids):
        raise IncompleteResultError(
            f"CAVE does not return all rows of {name!r} with ID {ids[0]}."
        )

    df = _in_parts(
        _split(range(end)),  # not all at once, which has just been cut short
        ask=lambda ids: _ask(
            mat, name, is_view,
            filter_greater_equal_dict={row_id: ids.start},
            filter_less_dict={row_id: ids.stop},
            **kwargs,
        ),
        ask_single=give_up,
    )
    return df.drop(columns=row_id) if add else df


def _end_of_ids(mat, name, is_view, row_id, **kwargs) -> int:
    """A number above every row ID, by at most an eighth.

    Not from the service's count of rows. IDs have gaps, and the count can be wrong
    even for a frozen materialization: BANC's `codex_annotations` has 1,994,371 rows
    at 888, and the service says 1,841,078.
    """

    def any_from(i):
        df, cut_at = _ask(
            mat, name, is_view, filter_greater_equal_dict={row_id: i}, limit=1, **kwargs
        )
        # Reaching the limit says that there is a row, even if a live query dropped it.
        return cut_at > 0 or len(df) > 0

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
