"""Frozen rules of the cascade: every threshold, with the probe that picked it on dev.

The probes live in the research repository (image-dedup-papers/bench). Change a value here only
with a new probe result; the parity check (`python -m dedup check`) compares against the saved
benchmark answers.
"""
from dataclasses import dataclass

SIDE, THUMB, SSCD_SIDE = 512, 256, 288        # decode side, rule thumbnail (JPEG q82), SSCD input
THUMB_QUALITY = 82
MATCHER = "zju-community/matchanything_eloftr"
MATCHER_REVISION = "7bd52a4d5e2ca0f7c4edfaa518a25fb1cd6eea47"
MATCH_SIDE, MATCH_CONF = 256, 0.2


@dataclass(frozen=True)
class Retrieval:
    """SSCD with background normalisation. benchmark.py score sscd_bg."""
    threshold: float = 0.0723293125629425
    gap: float = 0.2                  # answer clusters within gap of the top-1
    bg_ranks: tuple = (3, 10)         # subtract the mean cluster score at these ranks


@dataclass(frozen=True)
class Face:
    """One answer and a small query: YuNet + SFace + gradient templates. benchmark_face.py."""
    threshold: float = 0.873221755027771
    max_short_side: int = 128
    k: int = 20


@dataclass(frozen=True)
class Sketch:
    """Empty answer: gradient-orientation descriptor and gray share. benchmark_sketch.py."""
    similarity: float = 0.86
    margin: float = 0.08
    gray_delta: float = 0.05


@dataclass(frozen=True)
class Hash:
    """Empty answer: dHash top-1. benchmark_hash.py, probes/hash-fusion."""
    bits: int = 54
    margin: int = 4


@dataclass(frozen=True)
class Geometry:
    """Empty answer: MatchAnything-ELoFTR + MAGSAC on SSCD and gradient shortlists. probe_geometry_verify.py."""
    k: int = 10
    min_inliers: int = 10
    ratio: float = 3.0


@dataclass(frozen=True)
class SecondSource:
    """Non-empty answer: another source through the alignment gate. probe_geometry_gate.py."""
    k: int = 3
    floor: int = 20
    inliers: int = 20
    residual_px: float = 0.02
    agreement: float = 0.7
    coverage: float = 0.3
    overlap: float = 0.95
    dominant: float = 0.3


@dataclass(frozen=True)
class Collage:
    """Panel seams: every panel searched; two panels with different sources confirm. probe_collage.py."""
    coverage: float = 0.5
    strength: float = 2.0
    palette: float = 0.5
    dominant: float = 0.45
    panel_threshold: float = 0.154


@dataclass(frozen=True)
class Residual:
    """One answer: subtract the aligned source, search the leftover blob. probe_residual.py."""
    k: int = 10
    min_inliers: int = 8              # to align the found source before subtracting it
    diff: int = 40
    area: tuple = (0.01, 0.7)
    geometry: tuple = (0.01, 0.35, 40, 1.0)    # share range, inliers, ratio to runner-up
    appearance: tuple = (0.05, 0.5, 0.02)      # max share, SSCD score, margin


@dataclass(frozen=True)
class Detail:
    """Several answers: drop a same-template sibling. probe_detail.py."""
    diff: int = 40
    max_best: float = 0.08
    min_gap: float = 0.02
    min_inliers: int = 12


@dataclass(frozen=True)
class Rules:
    retrieval: Retrieval = Retrieval()
    face: Face = Face()
    sketch: Sketch = Sketch()
    hash: Hash = Hash()
    geometry: Geometry = Geometry()
    second_source: SecondSource = SecondSource()
    collage: Collage = Collage()
    residual: Residual = Residual()
    detail: Detail = Detail()


RULES = Rules()
