"""Decoding and cheap image descriptors."""

import io
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageOps

from .rules import SIDE, THUMB, THUMB_QUALITY

Image.MAX_IMAGE_PIXELS = None


def decode(path, side=SIDE):
    """RGB uint8 image (longest side <= side) and the native short side, EXIF orientation applied.
    Formats Pillow cannot open (HEIC, some RAW) go through ImageMagick or sips."""
    try:
        im = Image.open(path)
        im.load()
    except Exception:  # noqa: BLE001 - Pillow raises many types for formats it cannot open
        try:
            raw = subprocess.check_output(["magick", str(path), "png:-"], stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):  # no ImageMagick or it failed: try sips
            raw = subprocess.check_output(
                ["sips", "-s", "format", "png", str(path), "--out", "/dev/stdout"], stderr=subprocess.DEVNULL
            )
        im = Image.open(io.BytesIO(raw))
        im.load()
    im = ImageOps.exif_transpose(im)
    short = min(im.size)
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        im = im.point(lambda x: x / 256).convert("L")
    im = im.convert("RGB")
    im.thumbnail((side, side))
    return np.asarray(im, np.uint8), short


def thumb_jpeg(arr):
    """The 256 px JPEG every rule was fit on; its decoded pixels are the rule input."""
    im = Image.fromarray(arr)
    im.thumbnail((THUMB, THUMB))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=THUMB_QUALITY)
    return buf.getvalue()


def open_jpeg(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def prepare(path):
    arr, short = decode(path)
    return arr, short, thumb_jpeg(arr)


CELL = ((np.arange(128)[:, None] // 16) * 8 + np.arange(128)[None, :] // 16) * 9


def gradient_descriptor(image):
    """8x8 cells x 9 unsigned orientation bins of a 128 px gray image; L2 per cell and overall.
    Keeps the layout of a sketch or a stylised copy when the appearance changes."""
    gray = cv2.cvtColor(np.asarray(image.resize((128, 128))), cv2.COLOR_RGB2GRAY)
    mag, angle = cv2.cartToPolar(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1), angleInDegrees=True
    )
    bins = (angle % 180 / 20).astype(np.int32).clip(0, 8)
    hist = np.bincount((CELL + bins).ravel(), weights=mag.ravel(), minlength=576).reshape(64, 9)
    hist /= np.maximum(np.linalg.norm(hist, axis=1, keepdims=True), 1e-9)
    v = hist.ravel().astype(np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def gray_share(image, side=128):
    """Share of near-gray pixels; a pencil sketch is grayer than its colour source.
    The query side uses 128 px, the gallery side 64 px, as in benchmark_sketch.py."""
    rgb = np.asarray(image.resize((side, side)), dtype=np.float32)
    return float(np.mean(np.ptp(rgb, axis=2) <= 12))


def dhash_bits(arr):
    import imagehash

    return np.packbits(imagehash.dhash(Image.fromarray(arr)).hash.ravel())


def dominant_share(x, bins=8):
    """Share of pixels in the most common colour bin: near 1 for flat graphics, low for photos."""
    b = np.clip((x.reshape(-1, 3) / 256 * bins).astype(int), 0, bins - 1)
    v = np.bincount((b[:, 0] * bins + b[:, 1]) * bins + b[:, 2], minlength=bins**3)
    return float(v.max() / max(v.sum(), 1))


# ---------- collage panels: guillotine split along straight full-length seams ----------

OFFSETS, MIN_SIDE, DEPTH, MIN_PANEL, HIST_BINS = (-6, -5, -4, -3, 3, 4, 5, 6), 0.18, 3, 40, 4


def _seam_profile(a, axis):
    """Strength and coverage of a cut before each index: a panel border jumps at the same x in most
    rows, a natural edge wanders. A uniform gutter shows as near-zero spread along the seam."""
    if axis == 0:
        a = a.transpose(1, 0, 2)
    h = a.shape[0]
    d = np.abs(np.diff(a, axis=1)).sum(2)
    n = d.shape[1]
    pad = np.full((h, n + 12), np.nan, np.float32)
    pad[:, 6 : 6 + n] = d
    nb = np.stack([pad[:, 6 + o : 6 + o + n] for o in OFFSETS])
    with np.errstate(all="ignore"):
        strength = d.mean(0) / (np.nanmean(nb, axis=(0, 1)) + 1.0)
        coverage = (d > np.maximum(np.nanmax(nb, axis=0), 6.0)).mean(0)
    return np.nan_to_num(strength), coverage, a.std(0).mean(1)[1:] < 2.5


def _hist_distance(p, q):
    def h(x):
        b = np.clip((x.reshape(-1, 3) / 256 * HIST_BINS).astype(int), 0, HIST_BINS - 1)
        v = np.bincount((b[:, 0] * HIST_BINS + b[:, 1]) * HIST_BINS + b[:, 2], minlength=HIST_BINS**3)
        return v / max(v.sum(), 1)

    return float(np.abs(h(p) - h(q)).sum())


def _best_cut(a, cov_thr, str_thr, cache, box, axes=(1, 0), hist_thr=0.0, flat_thr=1.0):
    best = None
    for axis in axes:
        side = a.shape[axis]
        lo, hi = int(side * MIN_SIDE), int(side * (1 - MIN_SIDE))
        if hi - lo < 4:
            continue
        if (box, axis) not in cache:
            cache[box, axis] = _seam_profile(a, axis)
        strength, coverage, flat = cache[box, axis]
        xs = np.arange(lo, hi)
        ok = (coverage[xs] >= cov_thr) & (strength[xs] >= str_thr)
        score = coverage[xs] * np.minimum(strength[xs], 10)
        f = flat[lo:hi]
        if f.any():
            runs = np.flatnonzero(np.diff(np.r_[0, f.astype(int), 0]))
            for r0, r1 in zip(runs[::2], runs[1::2], strict=True):
                if r0 > 0 and r1 < len(xs) and 1 <= r1 - r0 <= side * 0.08:
                    mid = (r0 + r1) // 2
                    ok[mid], score[mid] = True, max(score[mid], 5.0)
        for i in np.argsort(-np.where(ok, score, -1))[:3]:
            if not ok[i]:
                break
            x = int(xs[i]) + 1
            sides = (a[:, :x], a[:, x:]) if axis == 1 else (a[:x], a[x:])
            if hist_thr and _hist_distance(*sides) < hist_thr:
                continue
            if flat_thr < 1 and max(dominant_share(sides[0]), dominant_share(sides[1])) > flat_thr:
                continue
            if best is None or score[i] > best[0]:
                best = (float(score[i]), axis, x)
            break
    return best


def _split(a, box, axis, x):
    x0, y0, x1, y1 = box
    if axis == 1:
        return [(a[:, :x], (x0, y0, x0 + x, y1)), (a[:, x:], (x0 + x, y0, x1, y1))]
    return [(a[:x], (x0, y0, x1, y0 + x)), (a[x:], (x0, y0 + x, x1, y1))]


def panels(a, cov_thr, str_thr, hist_thr=0.0, flat_thr=1.0, depth=DEPTH, box=None, cache=None):
    """Panel boxes (x0, y0, x1, y1) of a float32 thumbnail. After a cut the perpendicular seam is
    searched across the whole parent, so a faint 2x2 border is found from both halves together."""
    h, w = a.shape[:2]
    box = box or (0, 0, w, h)
    cache = {} if cache is None else cache
    if not depth or min(h, w) < MIN_PANEL:
        return [box]
    cut = _best_cut(a, cov_thr, str_thr, cache, box, hist_thr=hist_thr, flat_thr=flat_thr)
    if cut is None:
        return [box]
    _, axis, x = cut
    parts = _split(a, box, axis, x)
    cross = _best_cut(a, cov_thr, str_thr, cache, box, axes=(1 - axis,), hist_thr=hist_thr, flat_thr=flat_thr)
    args = (cov_thr, str_thr, hist_thr, flat_thr)
    if cross is not None and depth >= 2:
        y = cross[2]
        parts = [
            q
            for sub, bx in parts
            for q in _split(sub, bx, 1 - axis, y - (bx[1] - box[1] if axis == 1 else bx[0] - box[0]))
        ]
        return [b for sub, bx in parts for b in panels(sub, *args, depth - 2, bx, cache)]
    return [b for sub, bx in parts for b in panels(sub, *args, depth - 1, bx, cache)]
