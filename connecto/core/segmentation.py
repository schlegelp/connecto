"""The segmentation namespace: what body is at this point, and - on CAVE - the graph.

Shared by both backends, because both have a segmentation volume. What they do not
share is a *chunkedgraph*, so the methods split in two:

``Cap.SEGMENTATION`` - reading the volume. ``locs_to_segments``, ``get_voxels``,
``get_segmentation_cutout``. Works on FlyWire's graphene source and on hemibrain's
flat ``precomputed://`` bucket alike.

``Cap.CHUNKEDGRAPH`` - the proofreading graph underneath. Supervoxels, root IDs that
change when someone makes an edit, ``update_ids``, ``is_latest_root``. CAVE only, and
asking a neuPrint dataset for any of it raises rather than inventing an answer -
hemibrain's body IDs are immutable, there are no supervoxels under them, and there is
no timeline to be out of date with respect to.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..exceptions import CapabilityError
from .dataset import requires
from .namespaces import _Namespace
from .spec import Cap

__all__ = ["Segmentation"]

logger = logging.getLogger("connecto")

VIA = ("auto", "service", "volume")


def _check_via(via: str) -> None:
    if via not in VIA:
        raise ValueError(f"`via` must be one of {', '.join(VIA)}; got {via!r}.")


class Segmentation(_Namespace):
    """Query the segmentation volume, and the chunkedgraph where there is one."""

    @property
    def _cg(self):
        return self._ds.client.chunkedgraph

    def _timestamp(self, version=None):
        ds = self._ds
        v = ds._resolve_version_arg(version)
        if v.is_live:
            return None
        return ds.client.materialize.get_timestamp(v.value)

    # ---------------------------------------------------------- reading the volume

    @requires(Cap.SEGMENTATION)
    def locs_to_segments(
        self,
        locs,
        *,
        units: str = "nm",
        version=None,
        via: str = "auto",
        progress: bool = True,
    ) -> np.ndarray:
        """The segment ID at each xyz location. ``locs`` is Nx3, in nanometres.

        On a chunkedgraph dataset this goes via supervoxels, so it honours
        ``version=`` and answers as of that materialization. ``via=`` says where the
        supervoxels are looked up; see :meth:`locs_to_supervoxels`. On a flat volume
        there is only one answer - the volume *is* the version - and ``version=`` is
        therefore refused rather than ignored, as is ``via="service"``.
        """
        from . import volume

        _check_via(via)
        ds = self._ds
        if not ds.supports(Cap.CHUNKEDGRAPH):
            if version is not None:
                raise CapabilityError(
                    f"{ds.label} has a flat segmentation volume, not a chunkedgraph: "
                    f"its segment IDs are immutable, so there is nothing for "
                    f"`version=` to select. Drop the argument."
                )
            if via == "service":
                raise CapabilityError(
                    f"{ds.label} is read here as a flat volume with no supervoxels, "
                    f"so there is nothing for a supervoxel lookup service to do. "
                    f"Drop `via=`."
                )
            return volume.lookup_points(ds, locs, units=units, progress=progress)

        sv = self.locs_to_supervoxels(locs, units=units, via=via, progress=progress)
        return self.supervoxels_to_roots(sv, version=version)

    @requires(Cap.SEGMENTATION)
    def neuron_to_segments(
        self,
        x,
        *,
        units: str = "nm",
        version=None,
        via: str = "auto",
        progress: bool = True,
    ) -> pd.DataFrame:
        """Which segments a neuron's nodes fall into. Useful for spotting merges.

        Every neuron's nodes go in one lookup, not one per neuron: with a lookup
        service the cost is almost all per request, so a thousand neurons would
        otherwise be a thousand round trips.
        """
        import navis

        nl = navis.NeuronList(x)
        if not len(nl):
            return pd.DataFrame(columns=["neuron", "segment", "n_nodes"])
        nodes = [n.nodes[["x", "y", "z"]].to_numpy() for n in nl]
        segs = self.locs_to_segments(
            np.concatenate(nodes), units=units, version=version, via=via,
            progress=progress,
        )
        # Grouped by position in the list rather than by ID, so neurons come back in
        # the order given; within each, most nodes first.
        frame = pd.DataFrame(
            {
                "pos": np.repeat(np.arange(len(nl)), [len(a) for a in nodes]),
                "segment": np.asarray(segs, dtype="int64"),
            }
        )
        counts = frame.groupby("pos")["segment"].value_counts().reset_index(name="n_nodes")
        # Through a Series so the column gets the dtype pandas infers for the IDs.
        ids = pd.Series([n.id for n in nl]).to_numpy()
        counts.insert(0, "neuron", ids[counts.pop("pos").to_numpy()])
        return counts

    @requires(Cap.SEGMENTATION)
    def get_voxels(self, x, *, mip: int = 0) -> np.ndarray:
        """Every voxel belonging to one segment, as raw ``(N, 3)`` voxel indices.

        Prefer :meth:`connecto.core.namespaces.Voxels.get` (``ds.voxels.get``) unless
        you specifically want this. That one takes any neuron query rather than a
        single ID, returns ``navis.VoxelNeuron``s that carry their own nm-per-voxel,
        can hand back the compact run-length form, and - where the dataset has an
        index behind it - is a single request instead of a dense read.

        This stays because it is a different, simpler thing: one segment, one
        mesh-bounded cutout, no chunkedgraph needed. It is also the only route for a
        segment that is not a neuron the graph knows about.
        """
        from . import volume

        return volume.get_voxels(self._ds, int(x), mip=mip)

    @requires(Cap.SEGMENTATION)
    def get_segmentation_cutout(self, bbox, *, mip: int = 0, units: str = "nm"):
        """Raw segmentation in a bounding box. ``bbox`` is ``[[x0,y0,z0],[x1,y1,z1]]``."""
        from . import volume

        return volume.segmentation_cutout(self._ds, bbox, mip=mip, units=units)

    # ----------------------------------------------------------- the chunkedgraph

    @requires(Cap.CHUNKEDGRAPH)
    def locs_to_supervoxels(
        self,
        locs,
        *,
        units: str = "nm",
        via: str = "auto",
        scale: int | None = None,
        progress: bool = True,
    ) -> np.ndarray:
        """The supervoxel ID at each xyz location. 0 where there is no segment.

        Parameters
        ----------
        locs :      (N, 3) array-like
                    x/y/z locations.
        units :     "nm" | "voxel"
                    Units of ``locs``. "voxel" means voxels of the supervoxel
                    volume at its full resolution.
        via :       "auto" | "service" | "volume"
                    Where to look the points up. "service" asks the dataset's
                    supervoxel lookup service, which answers a whole batch in one
                    request. "volume" reads the volume itself, one request per
                    storage chunk - for points spread across a brain, tens of times
                    slower. "auto", the default, uses the service where the dataset
                    has one and it is up, and the volume otherwise.
        scale :     int, optional
                    Service only: which of the service's scales to ask for, numbered
                    as its ``/info/`` numbers them. Default is the finest it offers,
                    which for FlyWire and Aedes is the volume's own resolution, so
                    both routes give the same answer. A coarser scale is faster
                    still, at the cost of points near a supervoxel boundary.
        progress :  bool
                    Show a progress bar when reading the volume.

        Notes
        -----
        The volume read always uses the *graph* source, never the spec's display
        volume. FlyWire's spec points at the flat v783 bucket - excellent for meshes
        and for neuroglancer, useless here: a flat volume hands back root IDs, and a
        root ID passed off as a supervoxel is a lie `get_roots` will happily accept,
        because it is idempotent on roots. It would be right at v783 and quietly
        wrong everywhere else.
        """
        from .. import lookup_service
        from . import volume

        _check_via(via)
        ds = self._ds
        src = ds.spec.supervoxel_source

        if via == "volume" and scale is not None:
            raise ValueError(
                "`scale=` picks the lookup service's scale; the volume is always "
                "read at full resolution. Drop `scale=`, or use via='service'."
            )
        if src is None and via == "service":
            raise CapabilityError(
                f"{ds.label} has no supervoxel lookup service. Use via='volume' "
                f"(or the default, via='auto')."
            )
        if src is None and scale is not None:
            raise CapabilityError(
                f"{ds.label} has no supervoxel lookup service, so there is no "
                f"service scale for `scale=` to pick. Drop it: the volume is "
                f"always read at full resolution."
            )

        # Converted once, for both routes. The graph source is asked for only when
        # it is needed - for "voxel" units, which are its voxels, or to read it - so
        # a service lookup in nanometres needs no CAVE client at all.
        nm = volume.to_nm(
            ds, locs, units, source=ds._graph_source() if units == "voxel" else None
        )
        if not len(nm):
            return np.array([], dtype="int64")

        if src is not None and via != "volume":
            ids = lookup_service.lookup_supervoxels(
                src, nm, scale=scale, required=(via == "service")
            )
            if ids is not None:
                return ids
            # The service already logged the warning, with its reason. A `scale=`
            # meant for it does not apply to the volume, and silently answering at
            # a different resolution than asked would be worse than saying so.
            if scale is not None:
                logger.warning(
                    "Reading %s's volume instead, at full resolution: scale=%s "
                    "was for the lookup service and is not used.", ds.label, scale,
                )
            else:
                logger.info("Reading %s's volume for supervoxels instead.", ds.label)

        return volume.lookup_points(
            ds, nm, units="nm", source=ds._graph_source(), progress=progress
        )

    @requires(Cap.CHUNKEDGRAPH)
    def supervoxels_to_roots(self, supervoxels, *, version=None) -> np.ndarray:
        sv = np.asarray(supervoxels, dtype="int64").ravel()
        out = np.zeros(len(sv), dtype="int64")
        mask = sv != 0
        if mask.any():
            out[mask] = self._cg.get_roots(sv[mask], timestamp=self._timestamp(version))
        return out

    @requires(Cap.CHUNKEDGRAPH)
    def roots_to_supervoxels(self, x, *, version=None) -> dict:
        ds = self._ds
        ids = ds.ids(x, version=version)
        return {int(i): np.asarray(self._cg.get_leaves(int(i), stop_layer=1)) for i in ids}

    @requires(Cap.CHUNKEDGRAPH)
    def is_latest_root(self, x, *, version=None) -> np.ndarray:
        ids = np.asarray(x, dtype="int64").ravel()
        return np.asarray(self._cg.is_latest_roots(ids, timestamp=self._timestamp(version)))

    @requires(Cap.CHUNKEDGRAPH)
    def is_valid_root(self, x) -> np.ndarray:
        ids = np.asarray(x, dtype="int64").ravel()
        return np.asarray(self._cg.is_valid_nodes(ids))

    @requires(Cap.CHUNKEDGRAPH)
    def is_valid_supervoxel(self, x) -> np.ndarray:
        sv = np.asarray(x, dtype="int64").ravel()
        return np.asarray(self._cg.is_valid_nodes(sv))

    @requires(Cap.CHUNKEDGRAPH)
    def update_ids(self, x, *, version=None, supervoxels=None) -> pd.DataFrame:
        """Map outdated root IDs onto their current equivalents.

        Returns ``old_id, new_id, confidence, changed`` - confidence being the
        fraction of the old neuron that ended up in the new one, so you can see
        when an ID has been split rather than merely renamed.
        """
        ids = np.asarray(x, dtype="int64").ravel()
        ts = self._timestamp(version)

        rows = []
        for i, old in enumerate(ids):
            if supervoxels is not None:
                new = int(self._cg.get_root_id(int(supervoxels[i]), timestamp=ts))
                rows.append({"old_id": int(old), "new_id": new, "confidence": 1.0})
                continue
            if self._cg.is_latest_roots([int(old)], timestamp=ts)[0]:
                rows.append({"old_id": int(old), "new_id": int(old), "confidence": 1.0})
                continue
            suggested, frac = self._cg.suggest_latest_roots(
                int(old), timestamp=ts, return_fraction_overlap=True
            )
            if np.isscalar(suggested):
                new, conf = int(suggested), 1.0
            else:
                best = int(np.argmax(list(frac.values()))) if isinstance(frac, dict) else 0
                new = int(np.atleast_1d(suggested)[best])
                conf = float(
                    np.atleast_1d(list(frac.values()) if isinstance(frac, dict) else frac)[best]
                )
            rows.append({"old_id": int(old), "new_id": new, "confidence": conf})

        out = pd.DataFrame(rows)
        out["changed"] = out["old_id"] != out["new_id"]
        return out

    @requires(Cap.CHUNKEDGRAPH)
    def find_common_time(self, x) -> pd.Timestamp:
        """The latest timestamp at which all the given root IDs co-existed."""
        ids = np.asarray(x, dtype="int64").ravel()
        stamps = self._cg.get_root_timestamps(ids)
        return pd.Timestamp(max(stamps))
