"""Homographies between matched keypoints and what the aligned source leaves unexplained."""

import cv2
import numpy as np


def homography(k_from, k_to):
    """MAGSAC homography and inlier count; (None, 0) below 8 matches."""
    if len(k_from) < 8:
        return None, 0
    H, mask = cv2.findHomography(k_from, k_to, cv2.USAC_MAGSAC, 3.0)
    return (None, 0) if mask is None else (H, int(mask.sum()))


def inliers(k0, k1):
    return homography(k0, k1)[1]


def _orient(gray):
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    dx, dy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return dx, dy, np.hypot(dx, dy)


def gate_features(a, b, k0, k1):
    """Source b aligned onto query a: inliers, median reprojection residual (a parallax test for
    another exposure of the same scene), keypoint coverage, gradient agreement and overlap."""
    if len(k0) < 8:
        return None
    H, mask = cv2.findHomography(k1, k0, cv2.USAC_MAGSAC, 3.0)
    if H is None:
        return None
    inl = mask.ravel().astype(bool)
    proj = cv2.perspectiveTransform(k1[inl][:, None], H)[:, 0]
    w, h = a.size
    ga = cv2.cvtColor(np.asarray(a), cv2.COLOR_RGB2GRAY)
    gb = cv2.warpPerspective(cv2.cvtColor(np.asarray(b), cv2.COLOR_RGB2GRAY), H, (w, h))
    valid = cv2.warpPerspective(np.ones(b.size[::-1], np.uint8), H, (w, h)) > 0
    ax, ay, am = _orient(ga)
    bx, by, bm = _orient(gb)
    cos2 = (ax * bx + ay * by) ** 2 / np.maximum(am**2 * bm**2, 1e-6)
    weight = np.minimum(am, bm) * valid
    return dict(
        inliers=int(inl.sum()),
        residual=float(np.median(np.linalg.norm(proj - k0[inl], axis=1))),
        coverage=float(np.ptp(k0[inl, 0]) / w * np.ptp(k0[inl, 1]) / h),
        agreement=float((cos2 * weight).sum() / max(weight.sum(), 1e-6)),
        overlap=float(valid.mean()),
    )


def _warp(q, g, H):
    h, w = q.shape[:2]
    if H is None:
        return cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA), np.ones((h, w), bool)
    return cv2.warpPerspective(g, H, (w, h)), cv2.warpPerspective(np.ones(g.shape[:2], np.uint8), H, (w, h)) > 0


def unexplained(q, g, H, level):
    """Share of query pixels the warped (without H: resized) source does not explain."""
    warped, valid = _warp(q, g, H)
    d = np.abs(cv2.GaussianBlur(q, (3, 3), 0).astype(int) - cv2.GaussianBlur(warped, (3, 3), 0).astype(int)).max(axis=2)
    return float(((d > level) | ~valid).mean())


def residual_blob(q, g, H, level):
    """Share and box of the largest query blob the warped source does not explain: a pasted object."""
    h, w = q.shape[:2]
    warped, valid = _warp(q, g, H)
    d = np.abs(cv2.GaussianBlur(q, (5, 5), 0).astype(int) - cv2.GaussianBlur(warped, (5, 5), 0).astype(int)).max(axis=2)
    bad = ((d > level) | ~valid).astype(np.uint8)
    bad = cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bad = cv2.morphologyEx(bad, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bad)
    if n < 2:
        return 0.0, None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[i]
    return float(area / (h * w)), (int(x), int(y), int(x + bw), int(y + bh))
