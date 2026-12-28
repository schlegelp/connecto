# 3. Connectivity

Everything lives under `ds.connectivity`.

```python
import connecto as cn

fw = cn.FlyWire()
hb = cn.Hemibrain()
```

## Edges

```python
fw.connectivity.edges("DA1_lPN")            # both directions   -> (40581, 3)
fw.connectivity.edges("DA1_lPN", upstream=False)     # outputs only
fw.connectivity.edges("DA1_lPN", downstream=False)   # inputs only
fw.connectivity.edges("DA1_lPN", min_weight=10)      # >= 10 synapses
```

`weight` is a synapse count. Always `int32`, always the same column name.

Edges between two of your query neurons appear once, not twice — connecto
de-duplicates across the up- and downstream fetches for you.

## Adjacency

When you want a matrix rather than a list:

```python
fw.connectivity.adjacency("DA1_lPN")
```

```
post                720575940603231916  720575940604407468  720575940605102694  ...
pre
720575940603231916                   0                   0                   2
720575940604407468                   0                   0                   0
720575940605102694                  10                   0                   0
720575940613345442                   4                   0                   6
...
```

Rows are sources, columns are targets, `int32`, zeros filled in. Different sets on the
two axes if you want them:

```python
fw.connectivity.adjacency(sources="DA1_lPN", targets="class:ALLN")
```

The row and column order is exactly the order of the IDs you passed, so it lines up
with anything else you built from the same selection.

## Synapse counts

```python
fw.connectivity.synapse_counts("DA1_lPN")
```

```
                   id   pre  post
0  720575940603231916  4571   887
1  720575940604407468  4719   852
2  720575940605102694  5252  1155
3  720575940613345442  4381   852
4  720575940614309535  4308   876
```

`pre` = outgoing synapses, `post` = incoming. Add `by_roi=True` to split by neuropil.
`edges(rois=["LH_R"])` counts only the synapses in the neuropils that you name.

## Individual synapses

```python
syn = fw.connectivity.synapses("DA1_lPN")
syn.shape
```

```
(79127, 21)
```

```python
syn[["id", "pre", "post", "pre_x", "pre_y", "pre_z", "score", "roi"]].head(3)
```

```
          id                 pre                post     pre_x     pre_y     pre_z  score      roi
0  191366973  720575940621185050  720575940622964735  350712.0  152184.0  147120.0  176.0     LH_L
1    1200702  720575940621185050  720575940626999114  431108.0  146448.0  198600.0   71.0  MB_CA_L
2    1201179  720575940630066007  720575940588344515  615904.0  146364.0  199560.0  133.0  MB_CA_R
```

**Positions are in nanometres.** Not voxels, not "whatever the backend used". CAVE
hands connecto nanometres; neuPrint hands it voxels and connecto multiplies by the
dataset's voxel size. You never have to remember which.

```python
fw.connectivity.synapses("DA1_lPN", units="um")   # or ask for micrometres
```

### Filtering synapses

```python
hb.connectivity.synapses("DA1_lPN", min_score=0.9)       # confidence
fw.connectivity.synapses("DA1_lPN", rois=["LH_L"])       # by neuropil
fw.connectivity.synapses("DA1_lPN", pre=True, post=False) # outgoing only
```

`min_score` is the interesting one:

```python
cn.MICrONS().connectivity.synapses(ids, min_score=100)
```

```
CapabilityError: MICrONS (minnie65) public does not support `min_score`
(no synapse_scores). Drop the argument, or use a dataset that has it.
```

MICrONS has no per-synapse cleft score. It would be *easy* for connecto to accept the
argument and ignore it — and you would then believe you had filtered when you had not.
That is the single most dangerous thing a normalisation layer can do, so it does not do
it. See [Capabilities](../guides/capabilities.md).

## Per-ROI connectivity

On datasets with neuropil annotations, split the edges by region:

```python
hb.connectivity.edges("DA1_lPN", by_roi=True).head()
```

```
         pre       post  weight    roi
0  722817260  296199149       1  LH(R)
1  722817260  297520036       1  LH(R)
2  722817260  297869179       2  LH(R)
3  722817260  329206392       1  LH(R)
4  722817260  329906396       7  LH(R)
```

Same three columns, plus `roi`. What ROIs are there?

```python
hb.rois.list()
```

```
         roi  primary
0      AB(L)     True
1      AB(R)     True
2      AL(L)     True
3      AL(R)     True
4    AL-D(L)    False
...
[231 rows x 2 columns]
```

`primary=True` marks the non-overlapping set — the one to use if you want the parts to
sum to the whole. neuPrint's ROIs nest (`AL-DA1(R)` is inside `AL(R)`), and summing
across all 231 would double-count. There is a containment tree if you need it:

```python
hb.rois.hierarchy()     # networkx.DiGraph
```

## Transmitters

Four datasets have per-synapse neurotransmitter predictions: `flywire`, for its older
synapses only, `banc` (**both** backends), `malecns` and `manc`. The models differ
in how many classes they have — FlyWire six, male-CNS seven, BANC eight, MANC three plus
an explicit `unknown` — so `nt` can only ever say what that dataset's classifier was
trained to say. FlyWire has plenty of histaminergic photoreceptors and its `nt` will
never call one, because histamine is not one of its six classes.

FlyWire has [two sets of synapses](../guides/datasets.md#flywire-flywire-fafb-public-release),
and only the older one comes with transmitters:

```python
fw_old = cn.FlyWire(synapses="buhmann")
fw_old.connectivity.transmitters("DA1_lPN")
```

```
                   id             nt  confidence
0  720575940603231916  acetylcholine    0.972872
1  720575940604407468  acetylcholine    0.960161
2  720575940605102694  acetylcholine    0.942879
3  720575940613345442  acetylcholine    0.958457
4  720575940614309535  acetylcholine    0.964485
```

The vote is taken over that neuron's *presynapses*, and `confidence` is the winning
fraction — so you can see how convincing the call was, rather than just being handed a
label. Cholinergic, and confidently so, which is what an olfactory PN should be.

hemibrain has no per-synapse predictions, so:

```python
hb.connectivity.transmitters("DA1_lPN")
```

```
CapabilityError: hemibrain (neuprint) does not support nt_per_synapse.
Available: annotations, connectivity, meshes, roi_connectivity, rois, segmentation,
skeletons, somas, synapse_scores, synapses.
```

Ask *FlyWire* for them with its newer synapses and you get the same refusal — but with a
way out:

```
CapabilityError: FlyWire (FAFB) public release (neuprint) does not support
nt_per_synapse. ... With its 'buhmann' synapses it does:
cn.get_dataset("flywire", synapses="buhmann", backend="cave").
```

### Two doors, two model runs

BANC is the one dataset with per-synapse transmitters through *both* backends, and they
are **not the same predictions**:

```python
cn.BANC(backend="neuprint").connectivity.transmitters(720575941350526512)
cn.BANC(backend="cave").connectivity.transmitters(720575941350526512)
```

```
neuPrint:  serotonin  0.605
CAVE    :  serotonin  0.520
```

The neuron-level call agrees — it is serotonergic either way — but the synapses
underneath do not: on that neuron the two doors agree on only 57% of the synapses they
share. CAVE serves `synapses_v2_nt_prediction_5`, a numbered model run; neuPrint's copy
is a different run of the same eight-class model. Neither is wrong, and connecto will not
pick for you. It records which one you have:

```python
syn = cn.BANC(backend="neuprint").connectivity.synapses(x, transmitters=True)
syn.attrs["connecto"]["transmitters"]
```

```python
{'source': 'neuprint.janelia.org/banc:v888',
 'classes': ['acetylcholine', 'dopamine', 'gaba', 'glutamate',
             'histamine', 'octopamine', 'serotonin', 'tyramine']}
```

The two doors also carry different *shapes* of answer. neuPrint has the full probability
vector, so you get an `nt_<transmitter>` column per class and can see the runner-up; CAVE
has already taken the argmax, so it can only give you `nt` and `nt_confidence`. And
CAVE's table only covers synapses of size ≥ 5, so some synapses come back with `nt` null
— asking for transmitters never changes *which* synapses you get, only what is known
about them.

## All edges at once

A server is made for questions about some neurons. For *all* of them, use the file that the
authors published with the release. connecto downloads it once:

```python
hb = cn.Hemibrain()
hb.connectivity.edges(via="file")                  # every edge
hb.connectivity.edges(via="file", min_weight=5)
hb.connectivity.edges("DA1_lPN", via="file")       # works for some neurons, too
```

| Dataset | Download | Covers |
|---|---|---|
| `Hemibrain()` | 81 MB | connections between traced neurons |
| `MaleCNS()`, v0.9, v1.0 and v1.0.1 | 1.1–1.2 GB | everything, like the server |
| `FlyWire()`, 783 | 276 MB | connections between proofread neurons |

Weights are those of the server. What differs is which partners there are: servers also
count synapses with fragments that belong to no neuron, and in two of the files those are
left out. For a typical hemibrain neuron that is most of its edges, though they have few
synapses each. `edges.attrs["connecto"]["partners"]` says what you have.

- FlyWire has another file for its older synapses (850 MB), which
  `FlyWire(synapses="buhmann")` uses.
- All of the male CNS is 152 million edges, or 3 GB in memory. `min_weight=3` brings it
  down to 23 million.
- With the cache switched off (`CONNECTO_NO_CACHE`), the file is downloaded for every call.
- `by_roi=`, `rois=` and `extra=` need the server.

## Caching

Edge fetches can be slow. `cache=True` writes the raw response to disk and reuses it:

```python
fw.connectivity.edges(big_list, cache=True)   # slow once, instant after
```

The cache key includes the dataset, the version and the query — so a cached result can
never be served for a different materialization. See [Caching](../guides/caching.md).

Next: [morphology](morphology.md).
