---
title: Changelog
---

# Changelog

All notable changes to `connecto`.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Below `1.0` a minor bump can still change behaviour you were relying on; those changes
are listed under **Changed** rather than left for you to find.

## [Unreleased]

### Changed

- `cache.clear("name")` raises `NoSuchDatasetError` if nothing is cached under that name, and
  lists what there is. It used to do nothing.
- `cache.clear()` warns that datasets you have already created keep their annotations in
  memory.
- With `CONNECTO_CACHE_DIR` set, the cache is now in the subfolder `connecto_cache` of that
  folder. `cache.clear()` used to delete everything in the folder, whether it was connecto's
  or not. Existing copies are not found any more and are downloaded again. To keep them, move
  the folders of the datasets, for example
  `cd $CONNECTO_CACHE_DIR && mkdir -p connecto_cache && mv flywire connecto_cache/`.
  If you do not, delete them by hand, as `clear()` does not see them. The default location
  has not changed.

### Fixed

- `cache.clear()` could delete folders outside the cache, for example with `".."` or an
  absolute path. An empty name deleted the whole cache.
- An empty `CONNECTO_CACHE_DIR` made the current folder the cache, and `cache.clear()` deleted
  what was in it. It now means the default location.

## [0.5.1] - 2026-12-29

### Changed

- The male CNS is now version v1.0.1 by default. neuPrint does not serve v1.0 at the moment, so
  `MaleCNS()` failed. The segmentation is that of v1.0.1, too.
- `attrs["connecto"]["fetched"]` and `["version_timestamp"]` are text in ISO format instead of
  `datetime`. `datetime.fromisoformat` turns them back.

### Fixed

- Tables could not be saved with `to_parquet`, as that writes their `attrs` as JSON.
- MANC: neurons on the midline had no `side`. They are now `"center"`, as in the other datasets.

## [0.5.0] - 2026-12-28

**Some results change with this version:**

- FlyWire through CAVE now counts the newer synapses, so its edges change.
- Soma positions in the annotations of FlyWire, MANC and fish2 were wrong.
- `edges(rois=...)` counted synapses outside the neuropils, too, on every dataset.
- `synapses()` through neuPrint returned those between two of your neurons twice.

See *Changed* and *Fixed*.

### Added

- `connectivity.edges(via="file")` reads all edges of a release from the file that its
  authors publish. It is downloaded once. For hemibrain, the male CNS (v0.9, v1.0 and
  v1.0.1) and FlyWire (783). Works for some neurons, too.
- `FlyWire(synapses="buhmann")`, for the older synapses.
- `edges.attrs["connecto"]["synapses"]` says which of FlyWire's synapses were counted.
- `EdgeFile` and `BackendSpec.edge_files`, to declare such a file for a dataset, and
  `AnnotationSource.position_units`.
- `Hemibrain(annotations="github")`, the annotations published with FlyWire's: cell classes,
  hemilineages and more sides than neuPrint has.

### Changed

- **FlyWire uses the same synapses on both backends**: the newer ones ("Princeton", 2025),
  which neuPrint and Codex have. Through CAVE, connecto used to count the older ones
  ("Buhmann", 2019). For 100 neurons, that was 146,994 synapses instead of 203,869. The
  same goes for `FlyWire("production")`. Use `synapses="buhmann"` to get the older ones,
  for example to reproduce results. Version 630 only has those.
- The newer synapses have neither scores nor transmitters, so `min_score=`,
  `transmitters=True` and `connectivity.transmitters()` need `synapses="buhmann"`, too.
  neuPrint gives all of FlyWire's synapses a score of 0, so filtering by it returned none
  of them. It now raises.
- `cache.download(url, to)` takes the path to write to, and no longer keeps files in a
  folder shared by all datasets. `cache.clear("flywire")` could not remove those.

### Fixed

- `FlyWire(annotations="public")` never got corrections that were published after the first
  download. The file is now downloaded again when it has changed.
- **Soma positions in the annotations of FlyWire, MANC and fish2 were wrong.** `soma_x/y/z`
  were in voxels, although positions are in nanometres unless you ask otherwise. For FlyWire
  they are now 4, 4 and 40 times larger, for MANC 8 times and for fish2 15 to 16 times.
  `somas.get()` was right.
- **`connectivity.edges(rois=...)` counted synapses outside the neuropils, too.** Through
  neuPrint, a connection with at least one synapse in there came with its total weight.
  Through CAVE, `rois` was ignored unless `by_roi=True`. Both now count only the synapses in
  the neuropils, and compare `min_weight` with that number.
- **`connectivity.synapses()` through neuPrint returned some synapses twice**: those between
  two of the neurons you asked for. `transmitters()` was right.
- `connectivity.synapses(rois=...)` through neuPrint failed for regions that are not
  "primary", such as `SNP(R)` in hemibrain or the columns of the optic lobe.
- `rois=` takes one name or any collection of names, and through CAVE there is a warning if
  no synapse is in any of them.
- `BANC(backend="cave")` claimed to know the neuropils of synapses. It does not, and now says
  so instead of failing on the server.
- `edges(by_roi=True)` on `FlyWire("production")` failed. It works for pinned versions now,
  and says that live queries have no neuropils.
- If a source cannot be asked whether annotations have changed, the copy in the cache is
  used, with a warning. It used to be ignored, and the query failed.
- A download that fails is no longer blamed on the dataset's own server.
- Stopping while something is being cached no longer leaves half a file behind.

## [0.4.0] - 2026-12-28

**If you use CAVE datasets, please update.** Queries with many results came back
incomplete without an error, see *Fixed*. Large results from earlier versions are worth
fetching again.

### Added

- `IncompleteResultError`, raised when a server returns only part of the rows and there is
  no way to get the rest.
- Fast supervoxel lookup for FlyWire and Aedes. `segmentation.locs_to_supervoxels` now
  asks a lookup service — spine's transform service for FlyWire, the MRC-LMB's for
  Aedes, the same ones fafbseg uses — which answers a whole batch of points in one
  request. For 2,000 synapse positions that is about 1–2 s instead of 50–90 s, with
  the same supervoxel for every point. `locs_to_segments` and `neuron_to_segments`
  on the CAVE door get faster with it.
- `via="auto" | "service" | "volume"` on `locs_to_supervoxels`, `locs_to_segments`
  and `neuron_to_segments`. `"auto"` uses the service where there is one and falls
  back to reading the volume, with a warning, when it does not respond.
  With `via="service"` a failure raises `ConnectoServerError`, whose `kind` says
  whether it was the network, the server refusing, or the server breaking.
- `scale=` on `locs_to_supervoxels`, to ask the service for a coarser scale. Refused
  on a dataset without a lookup service; if `"auto"` has to fall back to the volume,
  a warning says the scale was not used.
- `DatasetSpec.supervoxel_source` and `SupervoxelLookupSource`, to declare a lookup
  service for a dataset.
- `server_status()` lists the lookup service as `supervoxel lookup`. It is probed
  without your CAVE token, which has no business going to another host.
  `wait_until_available()` does not wait on it unless you name it with `service=`,
  since connecto reads the volume when it is down.

### Changed

- **BANC defaults to CAVE**, for connectivity and for annotations, which needs a CAVE
  login. neuprint.janelia.org does not list `banc:v888`, so `BANC()` raised
  `NoSuchVersionError`. `BANC(backend="neuprint")` is still there for when it does.
- Needs `caveclient` 8.3.1 or newer. Before that, `client.l2cache.get_l2data_table`
  returned arbitrary numbers where the L2 cache has no value. connecto worked around it,
  but your own calls through `ds.client` did not.
- `locs_to_segments` and `locs_to_supervoxels` return 0 for a point with a NaN or
  infinite coordinate, on every route. Reading the volume used to turn such a point
  into a garbage voxel index.
- `neuron_to_segments` looks up all neurons' nodes in one go rather than one neuron
  at a time. Same rows, same order.
- Clio annotations, and annotations and edges from CAVE with `version="live"`, are no
  longer cached on disk. They can change without any sign of it, so a stored copy could be
  out of date. Annotations are downloaded once per handle, and `edges(cache=True)` raises
  `CapabilityError` on a live version.
- `AnnotationSource` has no option `chunked` any more. Every table is now read in parts
  if it has to be.

### Fixed

- **CAVE results were cut off at 500,000 rows.** The server returns no more than that per
  request and only says so in a header, which connecto ignored. Synapses, edges, somas
  and annotations are now requested in smaller parts whenever that happens. As an
  example, the inputs of 420 MICrONS neurons came back as 500,000 synapses instead of
  730,982. If the rest cannot be had, `IncompleteResultError` is raised.
- **BANC's CAVE annotations could miss rows and hold others twice**
  (`annotations="cave"`). They were read page by page, but the server does not keep the
  order of rows between pages, and its count of rows is too low. A test in December 2026
  missed 188,598 of 1,994,371 rows. They are now read by ranges of row IDs.
- `annotations.get(version=...)` on a CAVE table returned the annotations of the handle's
  own version instead.
- Copies of CAVE annotations and edges that were cached by earlier versions are not used
  any more, since they may be incomplete.
- **Clio annotations for the male CNS came back empty**, or not at all. The name of the
  dataset was passed as a filter on neurons, and it was not a name that Clio knows. `type`,
  `side` and `nt` are now filled from Clio's columns, too. A rejected Clio token
  is no longer reported as a problem with the neuPrint token.
- connecto's own connection to Clio no longer becomes the default for your calls of
  `clio`, which could then go to the wrong dataset.

## [0.3.0] - 2026-09-29

Mostly speed: skeletons, meshes and the L2 namespace now fetch in parallel. It is a
minor rather than a patch release because two defaults change what you get back - the
cell-class columns and the default mesh level of detail - and because the DracoPy
floor goes up.

### Added

- `meshes.get(lod_fallback=True)`: small neurons often don't get downsample to the level
  you ask for. With `lod_fallback=True`, gets the coarsest level it does have, instead
  of raising. That is what a mixed batch wants - `lod=2, lod_fallback=True`.
- `DatasetSpec.mesh_lod`, the default level of detail for a dataset's meshes. It belongs
  to the mesh bucket rather than to a backend, so both doors of a dataset agree.
- `MultiResMeshSource.get(clamp=True)`, and a `has_lods` flag on mesh sources so callers
  ask whether a level means anything rather than sniffing the URL.
- `max_workers=` on `skeletons.get()`, and on `meshes.get()` for both doors. `parallel=`
  also reaches the graphene mesh reader, which previously accepted it and ignored it.
- Progress bars on every method of the L2 namespace.

### Changed

- **`superclass`, `class` and `subclass` are three separate canonical columns**, each fed
  from exactly one source column and never coalesced into one another. A neuron with no
  cell class now has none, rather than borrowing the tier above. MANC's `class` and
  FANC's `primary class` hold superclass-level values (`descending neuron`, `glia`, ...),
  so both now feed canonical `superclass` and neither has a canonical `class`;
  `ids("class:descending neuron")` on MANC refuses rather than answering at the wrong
  level. `annotations.search` covers all three levels.
- **The default mesh level of detail is per dataset, and clamped per object.**
  hemibrain, male-CNS, MANC, fish2 and probed neuPrint datasets keep level 1; everything
  else defaults to 0. `FlyWire()` meshes are therefore finer than before and now
  identical to `FlyWire(backend="cave")`. A defaulted level is clamped to the levels each
  object has; a level you name explicitly is not, and still raises if it does not exist
  (see `lod_fallback` above).
- **Requires `DracoPy>=2.1.0`** (was `>=1.4.0`). 2.1 is the first release that frees the
  GIL while decoding, so mesh fragments decode across threads - 4.2x faster serially and
  3.5-5.6x more across 8 threads. 2.0 does *not*, despite the major version. If
  cloud-volume shares the environment it must be `>=12.15.1`, since every earlier
  release pins `DracoPy<2.0.0`; see the installation page.
- Skeletons are fetched in parallel on every route. Over 16 neurons: FlyWire's bucket
  2.2 s -> 0.22 s, MICrONS' skeleton service 52.6 s -> 5.3 s, hemibrain's neuPrint store
  5.6 s -> 1.3 s. Results keep the order you asked for.
- Meshes are faster: fragment fan-out is no longer capped at 8, decoding runs on the
  fetch workers, and seam welding is ~8x quicker with byte-identical output. One Aedes
  neuron 5.3 s -> 2.3 s; eight 22.5 s -> 10.8 s; two hemibrain meshes at LOD 0
  2.41 s -> 0.97 s. `DEFAULT_MESH_WORKERS` goes from 4 to 8.
- The L2 namespace fans out per neuron, and `l2.skeleton` overlaps its two fetches.
  Over 6 MICrONS neurons, all four methods run about 2x faster.
- neuPrint clients are pooled on the dataset rather than deep-copied per call, so the
  TLS handshakes are paid once: 9 hemibrain skeletons go 4.6 s -> ~1.3 s after the
  first call.
- CAVE's connection pool is raised to fit connecto's fan-out, through caveclient's
  `set_session_defaults`. It only ever raises, and keeps any retry policy or larger pool
  you have already set.
- `meshes.get()` builds its `navis.MeshNeuron`s with `process=False`.
- male-CNS moved to the public neuPrint server, `neuprint.janelia.org`.
- `DEFAULT_SKELETON_WORKERS` is now `connecto.core.parallel.DEFAULT_NEURON_WORKERS`.

### Fixed

- `FlyWire().meshes.get(...)` raised "Level of detail 1 out of range" for neurons whose
  octree has one level. neuPrint's mesh path hard-coded `lod=1`, which only holds for
  the Janelia buckets.
- FlyWire's and BANC's neuPrint sources overwrote `class` with `superclass` - all
  107,504 FlyWire cell classes and 89,409 BANC ones were lost, with no `class_raw` kept.
  male-CNS put subclass values (`lt`, `xn`, `pm`) into `class` for 14,067 bodies, and
  Aedes coalesced the other way round.
- L2 `dotprops` and `skeleton` could carry garbage for chunks the L2 cache had no
  principal axis or position for: caveclient fills a missing attribute with
  uninitialised memory, not NaN. connecto now asks for the unsplit frame, where
  missing is honestly null.
- Unknown keyword arguments to `skeletons.get()` and `meshes.get()` were swallowed
  silently - `wrokers=2` ran at the default. They now raise `TypeError`.
- "Connection pool is full, discarding connection" warnings from CAVE at raised
  `max_workers`, each of which cost a fresh TLS handshake on the next read.
- A race in which concurrent skeleton workers could leave cloud-volume's root check
  permanently stubbed out on a shared client.
- Cold-cache precomputed volumes are built under a lock, so parallel workers no longer
  each fetch the same `info`.

## [0.2.0] - 2026-08-21

### Added

- `connecto.precomputed`: an in-house reader for neuroglancer precomputed and graphene
  volumes over plain HTTPS. Sharded containers (both hash functions, delta-encoded
  minishard indices, compressed morton codes, per-shard index caching),
  `compressed_segmentation`, multi-resolution draco meshes, and graphene - watershed
  reads, label decoding, and meshes assembled from static shards plus the fragments
  re-meshed since a proofreader last touched the neuron, with the seams welded.
  Read-only by design: no writing, no image codecs, no cloud SDK credentials.
- Per-synapse neurotransmitters for BANC, male-CNS and MANC through neuPrint. Their
  `Synapse` nodes carry the eight-class probability vector, so `Cap.NT_PER_SYNAPSE` is
  no longer denied backend-wide - `synapses(transmitters=True)` and `transmitters()`
  work on all three.
- `BackendSpec.nt_columns` and `BackendSpec.nt_table` declare *where* transmitters live
  for a given (dataset, backend). A dataset that claims `NT_PER_SYNAPSE` without either
  is now rejected at import rather than returning a frame with no `nt` column.
- Synapse frames carry a transmitter provenance stamp in
  `df.attrs["connecto"]["transmitters"]`. BANC's two doors serve different runs of the
  same model - they agree on the neuron-level call but on only ~57% of shared synapses -
  so a frame now says which run it holds.
- `nt_source` column on neuron-level annotations, naming the column each value came
  from. `known_nt` is somebody's immunostaining, `top_nt` is a CNN's argmax; coalescing
  them silently let "this neuron is GABAergic" mean either.
- `AnnotationSource.fields`: per-source column spellings, and a way for a source to
  declare that it has not got a field at all.
- neuPrint annotation sources for FlyWire and BANC. `fetch_neuprint` now borrows the
  spec's neuPrint door instead of assuming the query backend *is* neuPrint, so
  annotation source and backend are a genuine cross-product:
  `FlyWire(backend="cave", annotations="neuprint")` is a sentence, not a crash.
- `DracoPy` as a direct dependency (draco has no reasonable pure-Python fallback), and
  `compressed-segmentation` in the `voxels` extra - about 25x quicker per chunk than the
  numpy decoder in `connecto.precomputed.codecs`, which stays exact and is used
  otherwise.
- The capability tables in the README and on the docs landing page are now checked
  against the registry, per cell and per door, so a table that says it is generated has
  to prove it. `NT` is split into `NT/syn` (the capability) and `NT/neuron` (an
  annotation column, marked dense / sparse / none), and the `vox` column was added.

### Changed

- **FlyWire and BANC default to their neuPrint annotations.** For BANC the mirror is the
  better table almost everywhere: 153,984 neurons with a type against codex's 118,446,
  154,830 with a transmitter against 115,601, plus somas and status codex has not got.
  Both datasets' previous sources are one `annotations=` argument away.
- BANC's neuPrint source declares `side` absent - it covers 8,153 bodies against codex's
  158,250. `ids("PFNd", side="left")` now refuses and names the source that can answer,
  instead of returning 0 where the truth is 18.
- Annotation field precedence is stated in one resolver, in one order: spec, then
  source, then the handle's `fields=`, then the call's. The handle's `fields=` is the
  escape hatch `resolve_criteria` names by name, so it now outranks the source.
- `Annotations.fields` reports the priorities in force for the source the handle will
  actually read, not `spec.fields`.
- male-CNS's neuron-level `nt` prefers `consensusNt` over `predictedNt`.
- neuPrint meshes are read from the published bucket directly rather than through navis,
  and mesh fetching is threaded instead of one neuron at a time.
- `PrecomputedMeta.resolution` no longer rounds to int. FANC's mip 0 is 17.2 x 17.2 x 45
  nm, and rounding to 17 is a 1.2% error - a hundred voxels at the far edge of the
  volume, far enough to land a point lookup inside the neighbouring neuron.
- Detecting list-valued annotation columns only scans object columns and stops at the
  first hit: 0.9 s -> 0.3 s on a 175k x 50 frame, which two datasets now read by default.
- `borrow(ds, kind)` in `connecto.sources` replaces two hand-rolled copies of "reach the
  dataset's other backend". The CAVE side now gets the cached client, the real version
  rules and connecto's error translation rather than its own token lookup and a version
  guess.

### Fixed

- neuPrint `synapses()` and `synapse_counts()` silently undercounted, by up to 5x: the
  unconstrained side was passed as `None`, which neuprint-python turns into
  `:Neuron`-only criteria, dropping every `:Segment` fragment partner (hemibrain
  2,018 -> 4,903; male-CNS 1,186 -> 4,491; BANC 187 -> 994; MANC 3,190 -> 8,044). They
  now match `edges()` exactly.
- `soma_x/y/z` were all-null in neuPrint annotation frames on hemibrain, male-CNS, MANC
  and fish2. `somaLocation` comes back as a raw Neo4j point on the unfiltered query, not
  the list `fetch_neurons` hands back for a body-ID list.
- FlyWire's neuPrint door claimed `NT_PER_SYNAPSE` without having the columns behind it,
  so `transmitters=True` returned a frame with no `nt` column and no error. It now denies
  the capability on its own `BackendSpec`.
- A source's "declared empty" field rename runs *after* `spec.derive`, so a suppressed
  column is no longer recreated from a regex two lines later.
- The "another source has this column" suggestion carries the caller's `backend=`
  through; annotation source and backend are independent axes, and it was resetting one.
- `get_dataset("banc", fields={"side": (...)})` was silently overruled by the annotation
  source that declared `side` absent.

### Removed

- `cloud-volume` is no longer a runtime dependency. Reading is a much smaller job than
  reading *and writing to* half a dozen cloud backends, and paying for the latter cost
  56 packages and ~78 MB of a default install (boto3, the Google Cloud SDK, gevent,
  protobuf and the rest). It stays a *dev* dependency: `tests/test_precomputed.py` reads
  the same cutouts and meshes through both readers and asserts they agree, so
  cloud-volume is the oracle the new reader is checked against.

## [0.1.1] - 2026-07-20

### Added

- `ds.voxels`: sparse volumes - every voxel belonging to a neuron - as
  `navis.VoxelNeuron`s, or as `raw` `(N, 3)` arrays or `rle` runs, in voxel or nm
  coordinates. `ds.voxels.scales()` lists the pyramid levels a dataset actually serves.
- `Cap.VOXELS`, kept separate from `SEGMENTATION` because "there is a segmentation
  volume" and "you can get one neuron's voxels out of it without reading the whole
  brain" are different claims. DVID keeps a live per-body index and answers in one
  request; a chunkedgraph keeps none, so the same question degrades to reading dense
  blocks and masking them - 100-1000x more voxels touched than kept.
- `ds.voxels.estimate()`, and a refusal rather than an apparent hang when a read would
  transfer billions of voxels. `voxels.get()` also picks a sensible default scale, since
  scale 0 for a hemibrain neuron is 1.17 billion voxels.
- `SparseVolSource`, for datasets served by an external per-body index - with the scales
  it really serves and a per-axis `downsample` factor, because fly pyramids routinely
  halve X and Y while leaving Z alone.
- DVID servers and nodes are discovered at runtime from neuPrint and clio metadata, so
  nothing is hard-coded and the node always matches the snapshot the rest of the query
  came from.
- `NoSuchBodyError`, which is also a `KeyError` so `except KeyError` around a per-neuron
  loop keeps working.
- The `voxels` extra, installing `fastremap` to speed up masking a dense cutout down to
  one root. `connecto.voxels.pcg` falls back to numpy without it.

## [0.1.0] - 2026-07-16

Initial release: one interface over CAVE and neuPrint.

### Added

- Dataset handles for FlyWire, Hemibrain, BANC, FANC, MANC, male-CNS, MICrONS, Aedes and
  fish2, plus generic `CAVE` and `NeuPrint` constructors and `register()` for pointing
  connecto at any datastack or neuPrint server. Handles are immutable; `ds.at(version)`
  gives you another one.
- Namespaces with normalised output: `annotations`, `connectivity`, `skeletons`,
  `meshes`, `rois`, `somas`, `viz`, and - where the backend has them - `segmentation`,
  `proofreading` and `l2`. Edges are always `pre, post, weight` as `int64, int64,
  int32`, positions are always nanometres, side is always `left`/`right`/`center`, and
  skeletons and meshes are always navis neurons.
- The capability model: `Cap`, `DatasetSpec`/`BackendSpec`, `ds.supports()` and
  `capability_matrix()`. A capability belongs to a *(dataset, backend)* pair, so
  `FlyWire(backend="neuprint")` no longer claims a chunkedgraph it cannot reach. Nothing
  degrades silently - an explicit request a dataset cannot honour raises
  `CapabilityError`, and whole namespaces are absent rather than broken, so `hasattr`
  works as feature detection.
- `NeuronCriteria` and the mini-language it desugars from, so the same selection reads
  the same on every dataset.
- Version handling: materialization versions and neuPrint dataset tags behind one
  `Version`, `ds.versions()`, `ds.find_version()`, and an error rather than a guess when
  a request is ambiguous.
- Annotation sources as a separate axis from the backend - CAVE tables, neuPrint,
  GitHub TSVs, SeaTable/FlyTable and clio - with per-source freshness tokens.
- An on-disk cache under `~/.connecto/cache` whose key includes the materialization, so
  it can never serve you the wrong version; live sources join a freshness token to the
  key and keep one entry rather than one per edit.
- Neuroglancer scene building via `ds.viz`.
- Token handling (`set_token`, `get_token`, `auth_status`) and server status helpers
  (`server_status`, `wait_until_available`), which wait only when you ask - connecto
  never silently retries a 503.
- `ds.cite()`, because connecto knows exactly which dataset produced the numbers in your
  figure.

[0.5.1]: https://github.com/schlegelp/connecto/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/schlegelp/connecto/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/schlegelp/connecto/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/schlegelp/connecto/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/schlegelp/connecto/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/schlegelp/connecto/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/schlegelp/connecto/releases/tag/v0.1.0
