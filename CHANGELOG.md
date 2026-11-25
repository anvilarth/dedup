# Changelog

## 0.1.0 — 2026-11-25

- The `sscd_full` cascade as one package: SSCD retrieval with background normalisation, then face,
  sketch, dHash, geometry, second-source, collage, residual and detail branches.
- `Index.build / save / load / query`, CLI `dedup build | query | check`.
- All thresholds in `dedup.rules`; weights pinned by sha256 and Hugging Face revision.
- Parity with the reference run on 400 of 400 checked queries.
- `dedup download`: all weights in parallel, sha256 checked once; `$DEDUP_WEIGHTS_MIRROR`.
- CUDA image (`--build-arg TORCH=cu132`) and `$DEDUP_DEVICE`; release pushes both images to GHCR.
- `dedup.__version__`, `dedup --version`.
- Docker image for CPU with weights baked in; smoke test in CI. A warning for galleries under
  10 clusters.
- src layout, ruff, codespell, zizmor, pre-commit, CI on CPU, PyPI release by trusted publishing.
