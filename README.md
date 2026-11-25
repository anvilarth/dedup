# dedup

Image copy detection for a gallery of a few thousand to tens of thousands of images. A query returns
the gallery clusters it was copied from: a recompressed file, a crop, a screenshot, a sketch of it,
an HDR merge of two shots, a collage panel, a pasted face or object. An empty list means no source.

```python
from dedup import Index

index = Index.build({"a": "a.jpg", "b": "b.heic"}, clusters={"a": "trip", "b": "trip"})
index.save("gallery.dedup")

answer = Index.load("gallery.dedup").query("query.png")
answer.sources   # ["trip"]
answer.steps     # branches that changed the answer, e.g. ["residual"]
answer.ms        # wall time per stage
```

```bash
uv venv && uv pip install -e ".[test]"
python -m dedup build gallery.json gallery.dedup     # {key: {"path": ..., "cluster": ...}}
python -m dedup query gallery.dedup q1.jpg q2.png
python -m dedup check gallery.dedup expected.json    # same answers as a reference run, latency per stage
pytest -q
```

Weights download on first use to `~/.cache/dedup` (or `$DEDUP_WEIGHTS`) and are checked by sha256:
SSCD `sscd_disc_mixup`, YuNet 2023mar, SFace 2021dec. The matcher is
`zju-community/matchanything_eloftr` pinned to a Hugging Face revision.

## The cascade

Every threshold lives in [`dedup/rules.py`](dedup/rules.py) and was fit on the dev split of the
benchmark; the test split was read once. The branches are in [`dedup/branches.py`](dedup/branches.py),
their order and trigger conditions in `Index.query`.

| Step | Runs when | Problem it solves |
|---|---|---|
| SSCD + background normalisation | always | ordinary copies; flat icons and documents that are close to everything |
| Face (YuNet + SFace + gradient templates) | one answer, small query | a second person pasted into a crop |
| Sketch (gradient orientations, gray share) | empty | a drawing or a stylised copy |
| dHash | empty | heavy compression, tiny thumbnails |
| Geometry (MatchAnything-ELoFTR + MAGSAC) | empty | style change, heavy crop, perspective |
| Second source (alignment gate) | non-empty | HDR or a bracket merged from two shots |
| Collage (panel seams) | always | panels from several sources |
| Residual (subtract the aligned source) | one answer | an object pasted into the source |
| Detail (unexplained pixels) | several answers | same-template look-alikes |

## Speed

400 benchmark queries, Apple M3 Pro, MPS, one query at a time, p50 / p95 / mean in ms. A stage
is timed only on the queries that reach it.

| Stage | Queries | p50 | p95 | Mean |
|---|---:|---:|---:|---:|
| decode | 400 | 3 | 22 | 8 |
| SSCD | 400 | 16 | 55 | 23 |
| second source | 341 | 386 | 984 | 517 |
| geometry | 59 | 1289 | 2635 | 1587 |
| residual | 296 | 151 | 1513 | 457 |
| detail | 150 | 149 | 494 | 210 |
| collage | 400 | 7 | 88 | 21 |
| total | 400 | 1063 | 2728 | 1154 |

Almost all the time goes to matcher pairs: second source, residual, detail and geometry together.
Planned, in order of risk:

1. Cache matcher results per (query, gallery image) inside a query: second source, residual and
   detail often align the same pair.
2. SSCD on the Neural Engine through Core ML.
3. Batched matcher pairs (the keypoint post-processing of transformers 5.23 breaks on batches).
4. A cheap trigger for the second-source branch, fit on dev with zero broken answers.
