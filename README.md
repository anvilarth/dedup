# dedup

[![CI](https://github.com/anvilarth/image-dedup/actions/workflows/ci.yml/badge.svg)](https://github.com/anvilarth/image-dedup/actions/workflows/ci.yml)

Image copy detection for a gallery of a few thousand to tens of thousands of images. A query returns
the gallery clusters it was copied from: a recompressed file, a crop, a screenshot, a sketch of it,
an HDR merge of two shots, a collage panel, a pasted face or object. An empty list means no source.

```python
from dedup import Index

index = Index.build({"a": "a.jpg", "b": "b.heic"}, clusters={"a": "trip", "b": "trip"})
index.save("gallery.dedup")

answer = Index.load("gallery.dedup").query("query.png")
answer.sources  # ["trip"]
answer.steps  # branches that changed the answer, e.g. ["residual"]
answer.ms  # wall time per stage
```

## Install and run

```bash
pip install image-dedup          # after the first release; until then: pip install git+https://github.com/anvilarth/image-dedup
dedup download                   # SSCD, YuNet, SFace and the matcher in parallel, ~7 s on a fast link
dedup build gallery.json gallery.dedup     # {key: {"path": ..., "cluster": ...}}
dedup query gallery.dedup q1.jpg q2.png
dedup check gallery.dedup expected.json    # same answers as a reference run, latency per stage
```

Docker (CPU, weights baked in, runs with `--network none`; image ~2.2 GB):

```bash
docker build -t image-dedup .
docker run --rm -v "$PWD/data:/data" image-dedup build /data/gallery.json /data/gallery.dedup
docker run --rm -v "$PWD/data:/data" image-dedup query /data/gallery.dedup /data/q.jpg
docker/smoke.sh image-dedup      # twelve synthetic images, one crop query, no network
```

CUDA image (PyTorch 2.15 + CUDA 13.2, ~10 GB). The wheels carry their own CUDA libraries; the host
needs the NVIDIA driver (R580 or newer, through CUDA 13 minor-version compatibility) and the NVIDIA
Container Toolkit. Without a GPU the same image falls back to CPU.

```bash
docker build --build-arg TORCH=cu132 -t image-dedup:cuda .
docker run --rm --gpus all -v "$PWD/data:/data" image-dedup:cuda query /data/gallery.dedup /data/q.jpg
```

Prebuilt images (private registry of the repository; `docker login ghcr.io` first):

```bash
docker pull ghcr.io/anvilarth/image-dedup:0.1.0        # CPU
docker pull ghcr.io/anvilarth/image-dedup:0.1.0-cuda   # CUDA 13.2
```

`$DEDUP_DEVICE` (`cuda`, `cuda:1`, `cpu`, `mps`) overrides the device choice. Inside a container on a
Mac there is no MPS, so queries run on CPU and are several times slower than native.

Development:

```bash
uv sync                          # package + dev group (pytest, ruff, pre-commit, build, twine)
pre-commit install
uv run pytest                    # unit tests on a synthetic gallery
```

The parity test runs the cascade on a saved reference run:
`DEDUP_PARITY_INDEX=gallery.dedup DEDUP_PARITY_EXPECTED=expected.json pytest -m parity`.

## Weights

`dedup download` fetches all of them at once; otherwise each file downloads on first use. Files go to
`~/.cache/dedup` (or `$DEDUP_WEIGHTS`), are checked by sha256 once and stamped, so later loads skip
hashing. `$DEDUP_WEIGHTS_MIRROR` points the three files at a mirror (`<mirror>/<file name>`); the
matcher comes from the Hugging Face cache.

| Model | Role | Source | Licence |
|---|---|---|---|
| SSCD `sscd_disc_mixup` (ResNet-50) | global descriptor | [facebookresearch/sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection) | MIT (repository) |
| MatchAnything-ELoFTR | dense matcher | [zju-community/matchanything_eloftr](https://huggingface.co/zju-community/matchanything_eloftr), pinned revision | Apache-2.0 |
| YuNet 2023mar | face detector | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| SFace 2021dec | face embedding | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache-2.0 |

## The cascade

Every threshold lives in [`rules.py`](https://github.com/anvilarth/image-dedup/blob/main/src/dedup/rules.py) and was fit on the dev split of the
benchmark; the test split was read once. The branches are in [`branches.py`](https://github.com/anvilarth/image-dedup/blob/main/src/dedup/branches.py),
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

## Results

Exact-set accuracy on the private benchmark (index `sha256:a1c0e6fa…`, 4,317 gallery images): a query
counts only when the answer equals its set of source clusters, including the empty set for queries
without a source. Rules were fit on dev; test was read once.

| Split | Queries | Exact | Miss | Partial | Extra | Wrong | False merge |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev | 3,794 | **94.78%** (3,596) | 75 | 54 | 13 | 8 | 48 |
| test | 8,594 | **94.28%** (8,102) | 163 | 150 | 53 | 33 | 93 |

Miss: no answer although a source exists. Partial: some sources missing. Extra: a foreign cluster
added. Wrong: a different set. False merge: an answer for a query without a source.

The package reproduces the reference run (`sscd_full` in the research repository) on 400 of 400
checked queries, 200 dev and 200 test, half of them queries a rescue branch changed.

## Speed

The same 400 queries, Apple M3 Pro, MPS, one query at a time, ms. The sample over-represents
queries that reach the expensive branches. A stage is timed only on the queries that reach it.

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

## Scope and limits

- Needs at least 10 gallery clusters: retrieval subtracts the mean score at ranks 3-9 (a warning
  is raised below that).
- Built for one gallery of a few thousand to tens of thousands of images; search is exact
  (brute-force inner products). A larger gallery needs an ANN index for SSCD and faces.
- Answers are clusters, not single images: duplicates inside the gallery should share a cluster.
- Known weak spots on the benchmark, kept out of the rules for now: an inset on a foreign
  background, downscale plus heavy JPEG, pixelation, mixup and cutmix, photographed ID cards, and
  same-template documents, icons, charts, logos and slides with different content.
- Faces are used only to find a pasted second person, never to identify anyone.
- Not a forensic tool: no localisation output, no provenance direction (source vs. edit).

## Releasing

A published GitHub release builds the sdist and wheel, runs `twine check`, pushes the CPU and CUDA
images to `ghcr.io/anvilarth/image-dedup` and, when the repository variable `PYPI_PUBLISH` is
`true`, uploads to PyPI through trusted publishing (`.github/workflows/release.yml`, environment
`pypi`). The distribution is
`image-dedup`; the name `dedup` on PyPI belongs to another project.

## Citation of the components

SSCD: Pizzi et al., [A Self-Supervised Descriptor for Image Copy Detection](https://arxiv.org/abs/2202.10261), CVPR 2022.
MatchAnything: He et al., [MatchAnything](https://arxiv.org/abs/2501.07556), 2025.
Efficient LoFTR: Wang et al., [CVPR 2024](https://arxiv.org/abs/2403.04765).
YuNet: Wu et al., [YuNet](https://doi.org/10.1007/s11633-023-1423-y), MIR 2023.
SFace: Zhong et al., [SFace](https://arxiv.org/abs/2205.12010), TIP 2021.
