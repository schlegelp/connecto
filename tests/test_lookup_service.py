"""The supervoxel lookup service client.

Offline: a fake HTTP session stands in for the transform services. What is under test
is the wire format (float32 voxels out, uint64 IDs back), the unit conversion, the
choice of scale, and what happens when a service is down - the last of which has
happened for days at a time.
"""

from __future__ import annotations

import numpy as np
import pytest
import requests

from connecto import lookup_service
from connecto.core.spec import SupervoxelLookupSource
from connecto.exceptions import ConnectoError, ConnectoServerError

A = "https://a.example/transform-service"
B = "https://b.example/transform-service"

INFO = {"seg": {"scales": [3, 2, 4], "voxel_size": [4, 4, 40], "dtype": "uint64"}}


class _Resp:
    def __init__(self, status=200, json=None, content=b""):
        self.status_code = status
        self._json = json
        self.content = content

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class _Session:
    """Answers like a transform service: each point's ID is 1000 * its x voxel."""

    def __init__(self, info=None, down=(), wrong_length=False):
        self.info = {A: INFO, B: INFO} if info is None else info
        self.down = set(down)
        self.wrong_length = wrong_length
        self.query_status = 200
        self.gets: list = []
        self.posts: list = []

    def get(self, url, timeout=None):
        self.gets.append(url)
        base = url.rsplit("/info/", 1)[0]
        if base in self.down:
            raise requests.ConnectTimeout("hung")
        return _Resp(json=self.info.get(base, {}))

    def post(self, url, data=None, timeout=None):
        self.posts.append((url, data))
        base = url.split("/query/", 1)[0]
        if base in self.down:
            raise requests.ReadTimeout("hung")
        if self.query_status != 200:
            return _Resp(status=self.query_status)
        # What requests will declare as Content-Length must be the whole body. A
        # 2-D memoryview declares its row count instead, and the real service
        # answers that with a 500.
        assert requests.utils.super_len(data) == len(bytes(data))
        vox = np.frombuffer(data, dtype="<f4").reshape(-1, 3)
        ids = (vox[:, 0].astype("uint64") * 1000).astype("<u8")
        if self.wrong_length:
            ids = ids[:-1]
        return _Resp(content=ids.tobytes())


@pytest.fixture
def session(monkeypatch):
    lookup_service._reset()
    s = _Session()
    monkeypatch.setattr(lookup_service, "_SESSION", s)
    yield s
    lookup_service._reset()


def _src(*urls):
    return SupervoxelLookupSource(urls=urls or (A,), dataset="seg")


def test_points_go_out_as_float32_voxels_and_ids_come_back_as_int64(session):
    # 400 nm in x is voxel 100 at 4 nm; 401 nm is still voxel 100 (floor, not round).
    ids = lookup_service.lookup_supervoxels(_src(), [[400, 0, 0], [401, 4, 40]])
    assert ids.dtype == np.int64
    assert ids.tolist() == [100_000, 100_000]

    url, body = session.posts[0]
    sent = np.frombuffer(body, dtype="<f4").reshape(-1, 3)
    assert sent.tolist() == [[100, 0, 0], [100, 1, 1]]


def test_the_finest_scale_is_the_default_and_info_is_read_once(session):
    src = _src()
    lookup_service.lookup_supervoxels(src, [[0, 0, 0]])
    lookup_service.lookup_supervoxels(src, [[0, 0, 0]])
    assert all("/s/2/values_binary" in u for u, _ in session.posts)
    assert session.gets == [f"{A}/info/"]


def test_a_scale_the_service_does_not_offer_is_refused(session):
    with pytest.raises(ValueError, match="scale 2, 3, 4 only"):
        lookup_service.lookup_supervoxels(_src(), [[0, 0, 0]], scale=0)


def test_an_explicit_scale_is_sent(session):
    lookup_service.lookup_supervoxels(_src(), [[0, 0, 0]], scale=4)
    assert "/s/4/values_binary" in session.posts[0][0]


def test_a_down_service_is_skipped_for_the_next_one(session):
    session.down.add(A)
    ids = lookup_service.lookup_supervoxels(_src(A, B), [[400, 0, 0]])
    assert ids.tolist() == [100_000]
    assert session.posts[-1][0].startswith(B)


def test_a_down_service_is_not_asked_again_for_a_while(session):
    session.down.add(A)
    assert lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]]) is None
    n = len(session.gets)
    assert lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]]) is None
    # The second call did not wait on the dead service again.
    assert len(session.gets) == n


def test_a_service_that_dies_mid_query_counts_as_down(session):
    lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]])  # info cached
    session.down.add(A)
    assert lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]]) is None


def test_a_service_that_does_not_list_the_dataset_is_passed_over(session):
    session.info[A] = {"other": INFO["seg"]}
    ids = lookup_service.lookup_supervoxels(_src(A, B), [[400, 0, 0]])
    assert ids.tolist() == [100_000]


def test_a_reply_of_the_wrong_length_is_not_trusted(session):
    session.wrong_length = True
    assert lookup_service.lookup_supervoxels(_src(), [[0, 0, 0], [4, 0, 0]]) is None


@pytest.mark.parametrize(
    "status, kind",
    [(503, ConnectoServerError.UNAVAILABLE), (500, ConnectoServerError.ERROR)],
)
def test_required_says_what_kind_of_failure_it_was(session, status, kind):
    session.query_status = status
    with pytest.raises(ConnectoServerError) as e:
        lookup_service.lookup_supervoxels(_src(), [[0, 0, 0]], required=True)
    assert (e.value.kind, e.value.status) == (kind, status)


def test_required_on_a_dataset_nobody_serves_is_not_an_outage(session):
    session.info[A] = {"other": INFO["seg"]}
    with pytest.raises(ConnectoError) as e:
        lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]], required=True)
    assert not isinstance(e.value, ConnectoServerError)


def test_required_raises_and_names_what_was_tried(session):
    session.down.add(A)
    with pytest.raises(ConnectoServerError, match="via='volume'") as e:
        lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]], required=True)
    assert e.value.kind == ConnectoServerError.UNREACHABLE


def test_large_batches_are_split(session, monkeypatch):
    monkeypatch.setattr(lookup_service, "BATCH", 2)
    ids = lookup_service.lookup_supervoxels(_src(), [[4 * i, 0, 0] for i in range(5)])
    assert ids.tolist() == [0, 1000, 2000, 3000, 4000]
    assert len(session.posts) == 3


def test_the_spec_takes_a_single_url_and_strips_trailing_slashes():
    src = SupervoxelLookupSource(urls=A + "/", dataset="seg")
    assert src.urls == (A,)


def test_a_bad_request_falls_back_without_marking_the_service_down(session):
    # A 500 for one batch may be down to the points, not the server: it costs this
    # call its fast path, and nothing else.
    session.query_status = 500
    assert lookup_service.lookup_supervoxels(_src(), [[0, 0, 0]]) is None
    session.query_status = 200
    assert lookup_service.lookup_supervoxels(_src(), [[400, 0, 0]]).tolist() == [100_000]


def test_a_gateway_error_does_mark_the_service_down(session):
    session.query_status = 503
    assert lookup_service.lookup_supervoxels(_src(), [[0, 0, 0]]) is None
    session.query_status = 200
    assert lookup_service.lookup_supervoxels(_src(), [[0, 0, 0]]) is None


@pytest.mark.parametrize(
    "info",
    [
        {"seg": {"voxel_size": [4, 4, 40]}},  # no scales
        {"seg": {"scales": [], "voxel_size": [4, 4, 40]}},
        {"seg": {"scales": [2]}},  # no voxel size
        ["not", "a", "mapping"],
    ],
)
def test_an_info_reply_of_the_wrong_shape_counts_as_a_failed_service(session, info):
    session.info[A] = info
    assert lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]]) is None
    # ...and the next service is still asked.
    assert lookup_service.lookup_supervoxels(_src(A, B), [[400, 0, 0]]).tolist() == [
        100_000
    ]


def test_required_tries_a_recently_failed_service_again(session):
    session.down.add(A)
    assert lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]]) is None
    session.down.clear()  # it is back
    ids = lookup_service.lookup_supervoxels(_src(A), [[400, 0, 0]], required=True)
    assert ids.tolist() == [100_000]


def test_a_service_that_does_not_list_the_dataset_says_so_once(session, caplog):
    session.info[A] = {"other": INFO["seg"]}
    with caplog.at_level("WARNING", logger="connecto"):
        lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]])
        lookup_service.lookup_supervoxels(_src(A), [[0, 0, 0]])
    assert sum("does not list" in r.message for r in caplog.records) == 1


def test_non_finite_points_are_not_sent_and_come_back_as_zero(session):
    ids = lookup_service.lookup_supervoxels(
        _src(), [[400, 0, 0], [np.nan, 0, 0], [np.inf, 0, 0]]
    )
    assert ids.tolist() == [100_000, 0, 0]
    sent = np.frombuffer(session.posts[0][1], dtype="<f4").reshape(-1, 3)
    assert len(sent) == 1


# ------------------------------------------------------------------------ live


@pytest.mark.network
def test_live_flywire_lookup_matches_fafbseg():
    """The two points from fafbseg's `locs_to_supervoxels` docstring.

    Given there in 4x4x40 nm voxels; here in nm. Needs only spine, no CAVE login.
    """
    import connecto as co

    lookup_service._reset()
    locs = np.array([[133131, 55615, 3289], [132802, 55661, 3289]]) * [4, 4, 40]
    ids = lookup_service.lookup_supervoxels(
        co.get_spec("flywire").supervoxel_source, locs, required=True
    )
    assert ids.tolist() == [79801454835332154, 79731086091150780]
