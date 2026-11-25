"""Branches of the cascade. Each one takes the index, the query state and its rule, and returns the
clusters to add (or drop). The order and the conditions that run them are in `Index.query`."""

import numpy as np
from PIL import Image

from .geometry import gate_features, homography, inliers, residual_blob, unexplained
from .image import dhash_bits, dominant_share, gray_share, open_jpeg, panels, thumb_jpeg
from .models import face_gradients, face_score


def face(ix, q, existing, rule):
    """A second person pasted into a small query: SFace neighbours outside the found cluster, kept
    only when exactly one cluster passes the gradient-template check."""
    faces = ix.models.faces
    crop = faces.crop(q.arr)
    if crop is None:
        return None
    ids = np.argsort(-(ix.face_vectors() @ faces.vectors([crop])[0]), kind="stable")
    short = [int(j) for j in ids if ix.cl[ix.face_keys[j]] != existing][: rule.k]
    qg = face_gradients(crop)
    verified = {}
    for j in short:
        s = face_score(qg, ix.face_templates(j))
        if s > rule.threshold:
            c = int(ix.cl[ix.face_keys[j]])
            verified[c] = max(verified.get(c, 0), s)
    return next(iter(verified)) if len(verified) == 1 else None


def sketch(ix, q, rule):
    """A drawing of the source: same gradient layout, clear lead, and the query is grayer."""
    G = ix.cluster_max(q.grad)
    lead, run = sorted(np.argpartition(G, -2)[-2:], key=lambda j: -float(G[j]))
    if G[lead] < rule.similarity or G[lead] - G[run] < rule.margin:
        return None
    member = max(ix.members[int(lead)], key=lambda i: float(q.grad[i]))
    return int(lead) if gray_share(q.img) - ix.gray[member] >= rule.gray_delta else None


def dhash(ix, q, rule):
    """Heavy compression or tiny size: dHash top-1 with enough matching bits and a margin."""
    qb = np.unpackbits(dhash_bits(q.arr)).astype(np.float32)
    gb = ix.dhash_bits()
    H = ix.cluster_max(64 - (gb @ (1 - qb) + (1 - gb) @ qb))
    top = np.argsort(-H, kind="stable")[:2]
    return int(top[0]) if H[top[0]] >= rule.bits and H[top[0]] - H[top[1]] >= rule.margin else None


def geometry(ix, q, rule):
    """Style change, heavy crop or perspective: the matcher on SSCD and gradient shortlists; one
    candidate must lead the runner-up by a ratio of inliers."""
    cands = {**ix.shortlist(q.grad, rule.k), **ix.shortlist(q.sscd_scores, rule.k)}
    best = {c: inliers(*ix.models.match(q.img, ix.thumb(i))) for c, i in cands.items()}
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    if not ranked:
        return None
    c, n = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0
    return c if n >= rule.min_inliers and n >= rule.ratio * max(runner, 1) else None


def second_source(ix, q, ans, rule):
    """HDR or a bracket merged from two shots: a further cluster whose best member aligns onto the
    query with low parallax, high gradient agreement and full overlap."""
    cands = {}
    for scores in (q.sscd_scores, q.grad):
        for c, i in ix.shortlist(scores, rule.k + len(ans)).items():
            if c not in ans and c not in cands and len(cands) < 2 * rule.k:
                cands[c] = i
    if dominant_share(np.asarray(q.img)) > rule.dominant:  # flat graphics align with anything
        return []
    add = []
    for c, i in cands.items():
        if inliers(*ix.models.match(q.img, ix.thumb(i))) < rule.floor:
            continue
        b = ix.thumb(ix.best_member(c, q.sscd))
        f = gate_features(q.img, b, *ix.models.match(q.img, b))
        if (
            f
            and f["inliers"] >= rule.inliers
            and f["residual"] <= rule.residual_px
            and f["agreement"] >= rule.agreement
            and f["coverage"] >= rule.coverage
            and f["overlap"] >= rule.overlap
        ):
            add.append(c)
    return add


def collage(ix, q, base, rule, retrieval):
    """Panels split along straight seams, each searched; two panels with different sources confirm."""
    th = np.asarray(open_jpeg(thumb_jpeg(q.arr)), np.float32)
    boxes = panels(th, rule.coverage, rule.strength, rule.palette, rule.dominant)
    if len(boxes) < 2:
        return []
    sy, sx = q.arr.shape[0] / th.shape[0], q.arr.shape[1] / th.shape[1]
    crops = [
        Image.fromarray(q.arr[round(y0 * sy) : round(y1 * sy), round(x0 * sx) : round(x1 * sx)])
        for x0, y0, x1, y1 in boxes
    ]
    C = ix.background(ix.cluster_max_rows(ix.models.sscd(crops) @ ix.sscd.T))
    hits = [{int(t) for t in np.flatnonzero((c >= rule.panel_threshold) & (c >= c.max() - retrieval.gap))} for c in C]
    nonempty = [h for h in hits if h]
    if len(nonempty) < 2 or len(set().union(*nonempty)) < 2:
        return []
    return sorted(set(base) | set().union(*nonempty), key=lambda c: ix.names[c])


def residual(ix, q, found, rule):
    """An object pasted into the found source: align the source, subtract it, search the leftover blob."""
    gimg = ix.thumb(ix.best_member(found, q.sscd))
    k0, k1 = ix.models.match(q.img, gimg)
    H, n = homography(k1, k0)
    if n < rule.min_inliers or H is None:
        return None
    share, box = residual_blob(np.asarray(q.img), np.asarray(gimg), H, rule.diff)
    if not box or not rule.area[0] <= share <= rule.area[1]:
        return None
    crop = q.img.crop(box)
    s = ix.sscd @ ix.models.sscd([crop])[0]
    s[ix.cl == found] = -1
    cands, seen = [], set()
    for i in np.argsort(-s):
        if ix.cl[i] not in seen:
            seen.add(ix.cl[i])
            cands.append(int(i))
            if len(cands) == rule.k:
                break
    rows = [(int(ix.cl[i]), float(s[i]), inliers(*ix.models.match(crop, ix.thumb(i)))) for i in cands]
    (min_share, max_share, min_in, ratio), (max_small, min_score, min_margin) = rule.geometry, rule.appearance
    by_in = sorted(rows, key=lambda r: -r[2])
    second = by_in[1][2] if len(by_in) > 1 else 0
    if min_share <= share <= max_share and by_in[0][2] >= min_in and by_in[0][2] >= ratio * max(second, 1):
        return by_in[0][0]
    by_s = sorted(rows, key=lambda r: -r[1])
    gap = by_s[0][1] - (by_s[1][1] if len(by_s) > 1 else 0)
    if share <= max_small and by_s[0][1] >= min_score and gap >= min_margin:
        return by_s[0][0]
    return None


def detail(ix, q, ans, keep, rule):
    """Same-template look-alikes: a cluster that explains the query pixels much worse than the best
    one is a sibling, not a source. Clusters added by face or residual are kept."""
    qa, un = np.asarray(q.img), {}
    for c in ans:
        gimg = ix.thumb(ix.best_member(c, q.sscd))
        k0, k1 = ix.models.match(q.img, gimg)
        H, n = homography(k1, k0)
        un[c] = unexplained(qa, np.asarray(gimg), H if n >= rule.min_inliers else None, rule.diff)
    top = min(un, key=un.get)
    if un[top] > rule.max_best:
        return []
    return [c for c in un if c != top and c not in keep and un[c] - un[top] >= rule.min_gap]
