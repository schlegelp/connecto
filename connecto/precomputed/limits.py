"""How wide connecto is allowed to fan out, and why the numbers are what they are.

One module, because these three numbers are not independent. Fetching meshes nests a
pool inside a pool - neurons in flight, and within each neuron its fragments - and it
is the *product* that arrives at one host's connection pool. Get that wrong in the
generous direction and urllib3 does not fail: it discards the connections it cannot
keep and silently pays a fresh TLS handshake per read, so the concurrency is
requested, charged for, and spent on setup. That is a performance bug that looks like
a slow network.

They lived in three modules once, each with a comment pointing at the other two.
``POOL_MAXSIZE`` is derived here instead, so raising a fan-out cannot outrun it.

A leaf module on purpose: ``store`` needs the ceiling and ``mesh`` needs the
fan-out, and ``mesh`` already imports ``store``, so neither can own all three.
"""

from __future__ import annotations

__all__ = [
    "DEFAULT_MESH_PARALLEL",
    "DEFAULT_MESH_WORKERS",
    "POOL_MAXSIZE",
]

#: Neurons in flight in :func:`connecto.core.volume.fetch_meshes`.
#:
#: Eight Aedes neurons (40M vertices), interleaved runs, medians: 8.9 s at 4, 7.8 s
#: at 8, 8.0 s at 12 and at 16. So 8, where the curve flattens.
#:
#: It was 4 while draco decoding held the GIL, because then most of what a neuron
#: cost once its bytes arrived serialised however many were in flight. A decoder that
#: releases it (see ``mesh.DEFAULT_DECODE_WORKERS``) overlaps that work, and what is left
#: serialising is the numpy seam welding, around 0.1 s per large neuron.
#:
#: The product with ``DEFAULT_MESH_PARALLEL`` is 256 fragment reads at once, which
#: ``POOL_MAXSIZE`` below is sized to keep.
DEFAULT_MESH_WORKERS = 8

#: Fragment reads in flight within one mesh.
#:
#: High, because the cost of a fragment is a round trip and not a download - tens of
#: kB each - so wall clock divides almost linearly by this number. Measured on one
#: Aedes neuron (71 fragments, 2.8 MB): 3.3 s at 8, 1.6 s at 16, 1.3 s at 32, 0.8 s
#: at 64.
#:
#: 32 rather than 64 because of the product below: one neuron gives up ~0.5 s, and
#: four neurons at 64 apiece would ask for 256 connections at once.
DEFAULT_MESH_PARALLEL = 32

#: Live connections one host may hold, for the shared anonymous session.
#:
#: Generous rather than exact. It caps *retained idle* connections and urllib3 opens
#: them lazily, so headroom costs nothing until it is used - whereas running out is
#: the silent-handshake failure this module opens by describing, and a caller who
#: tunes ``meshes.get(max_workers=8, parallel=64)`` can ask for 512 without any way
#: to raise the ceiling themselves. So: room for a tuned fan-out, with the derivation
#: kept as a floor so the shipped defaults can never outgrow it either.
POOL_MAXSIZE = max(512, DEFAULT_MESH_WORKERS * DEFAULT_MESH_PARALLEL + 64)
