"""Gallery index and the query cascade."""

import json
import warnings
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from . import branches
from .image import decode, dhash_bits, gradient_descriptor, gray_share, open_jpeg, prepare, thumb_jpeg
from .models import Models, face_templates
from .rules import RULES

FORMAT = 1


@dataclass
class Answer:
    sources: list  # gallery clusters the query was copied from; [] = none
    steps: list = field(default_factory=list)  # branches that changed the answer
    ms: dict = field(default_factory=dict)  # wall time per stage


@dataclass
class Query:
    arr: np.ndarray  # decoded RGB, longest side 512
    short: int  # native short side
    img: Image.Image  # 256 px JPEG thumbnail, the rule input
    sscd: np.ndarray  # query descriptor
    sscd_scores: np.ndarray  # cosine to every gallery image
    grad: np.ndarray = None  # gradient-descriptor similarity to every gallery image


class Index:
    def __init__(
        self, keys, clusters, sscd, dhash, grad, gray, thumbs, face_keys, face_crops, models=None, rules=RULES
    ):
        self.keys, self.cluster = list(keys), list(clusters)
        self.names = list(dict.fromkeys(self.cluster))
        cid = {c: i for i, c in enumerate(self.names)}
        self.cl = np.array([cid[c] for c in self.cluster])
        self.order = np.argsort(self.cl, kind="stable")
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.cl[self.order])) + 1]
        self.sscd, self.dhash, self.grad, self.gray, self.thumbs = sscd, dhash, grad, gray, thumbs
        self.face_keys, self.face_crops = list(face_keys), face_crops
        self.models = models or Models()
        self.rules = rules
        if len(self.names) < rules.retrieval.bg_ranks[1]:
            warnings.warn(
                f"{len(self.names)} clusters: background normalisation needs at least "
                f"{rules.retrieval.bg_ranks[1]}, so SSCD answers are unreliable on this gallery",
                stacklevel=2,
            )
        self.members = {}
        for i, c in enumerate(self.cl):
            self.members.setdefault(int(c), []).append(i)
        self._faces = self._dhash = None
        self._templates = {}

    def __len__(self):
        return len(self.keys)

    # ---------- build / save / load ----------

    @classmethod
    def build(cls, paths, clusters=None, models=None, workers=8, log=print):
        """paths: {key: image path}. clusters: {key: cluster}; by default every key is its own cluster."""
        keys = list(paths)
        clusters = clusters or {}
        models = models or Models()
        arrs, thumbs = [], []
        with Pool(workers) as pool:
            for n, (arr, _, jpg) in enumerate(pool.imap(prepare, [str(paths[k]) for k in keys], chunksize=4), 1):
                arrs.append(arr)
                thumbs.append(jpg)
                if n % 1000 == 0:
                    log(f"decoded {n}/{len(keys)}")
        sscd = np.concatenate(
            [models.sscd([Image.fromarray(a) for a in arrs[i : i + 256]]) for i in range(0, len(arrs), 256)]
        ).astype(np.float32)
        dhash = np.stack([dhash_bits(a) for a in arrs])
        small = [open_jpeg(t) for t in thumbs]
        grad = np.stack([gradient_descriptor(im) for im in small])
        gray = np.array([gray_share(im, 64) for im in small], np.float32)
        face_keys, face_crops = [], []
        for i, a in enumerate(arrs):
            crop = models.faces.crop(a)
            if crop is not None:
                face_keys.append(i)
                face_crops.append(crop)
        log(f"gallery {len(keys)}, faces {len(face_keys)}")
        crops = np.stack(face_crops) if face_crops else np.zeros((0, 112, 112, 3), np.uint8)
        return cls(keys, [clusters.get(k, k) for k in keys], sscd, dhash, grad, gray, thumbs, face_keys, crops, models)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        lens = np.array([len(t) for t in self.thumbs], np.int64)
        np.savez(
            path / "arrays.npz",
            sscd=self.sscd,
            dhash=self.dhash,
            grad=self.grad,
            gray=self.gray,
            thumb_len=lens,
            thumbs=np.frombuffer(b"".join(self.thumbs), np.uint8),
            face_keys=np.array(self.face_keys, np.int64),
            face_crops=self.face_crops,
        )
        (path / "meta.json").write_text(json.dumps({"format": FORMAT, "keys": self.keys, "clusters": self.cluster}))

    @classmethod
    def load(cls, path, models=None, rules=RULES):
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        z = np.load(path / "arrays.npz")
        raw, ends = z["thumbs"].tobytes(), np.cumsum(z["thumb_len"])
        thumbs = [raw[a:b] for a, b in zip(np.r_[0, ends[:-1]], ends, strict=True)]
        return cls(
            meta["keys"],
            meta["clusters"],
            z["sscd"],
            z["dhash"],
            z["grad"],
            z["gray"],
            thumbs,
            z["face_keys"].tolist(),
            z["face_crops"],
            models,
            rules,
        )

    # ---------- helpers used by the branches ----------

    def cluster_max(self, s):
        """Best member score per cluster."""
        return np.maximum.reduceat(s[self.order], self.starts)

    def cluster_max_rows(self, S):
        return np.maximum.reduceat(S[:, self.order], self.starts, axis=1)

    def background(self, C):
        """Subtract the mean cluster score at ranks 3-9: a query that is close to everything
        (a flat icon, a document page) loses its lead."""
        lo, hi = self.rules.retrieval.bg_ranks
        return C - (-np.sort(-C, axis=-1)[..., lo:hi]).mean(axis=-1, keepdims=True)

    def shortlist(self, scores, k, skip=()):
        """Top-k clusters {cluster: best member} by member score."""
        best = {}
        for i in np.argsort(-scores)[: 8 * k]:
            c = int(self.cl[i])
            if c not in best and c not in skip:
                best[c] = int(i)
                if len(best) == k:
                    break
        return best

    def best_member(self, c, q):
        return max(self.members[c], key=lambda i: float(self.sscd[i] @ q))

    def thumb(self, i):
        return open_jpeg(self.thumbs[i])

    def face_vectors(self):
        if self._faces is None:
            self._faces = self.models.faces.vectors(list(self.face_crops))
        return self._faces

    def dhash_bits(self):
        if self._dhash is None:
            self._dhash = np.unpackbits(self.dhash, axis=1).astype(np.float32)
        return self._dhash

    def face_templates(self, j):
        if j not in self._templates:
            self._templates[j] = face_templates(self.face_crops[j])
        return self._templates[j]

    # ---------- query ----------

    def query(self, path):
        """Clusters the image at `path` was copied from, the branches that changed the answer and
        the time of every stage."""
        R = self.rules
        ms, steps, keep = {}, [], set()
        t = perf_counter()

        def tick(name):
            nonlocal t
            now = perf_counter()
            ms[name] = ms.get(name, 0.0) + 1000 * (now - t)
            t = now

        arr, short = decode(path)
        img = open_jpeg(thumb_jpeg(arr))
        tick("decode")
        d = self.models.sscd([Image.fromarray(arr)])[0]
        q = Query(arr, short, img, d, self.sscd @ d)
        C = self.background(self.cluster_max(q.sscd_scores))
        ans = [int(c) for c in np.flatnonzero((R.retrieval.threshold <= C) & (C.max() - R.retrieval.gap <= C))]
        base = list(ans)
        tick("sscd")

        if len(ans) == 1 and short <= R.face.max_short_side and self.face_keys:
            add = branches.face(self, q, ans[0], R.face)
            if add is not None:
                ans, steps, keep = sorted([ans[0], add]), steps + ["face"], {add}
            tick("face")

        q.grad = self.grad @ gradient_descriptor(img)
        for name, branch, rule in (("sketch", branches.sketch, R.sketch), ("hash", branches.dhash, R.hash)):
            if not ans:
                c = branch(self, q, rule)
                if c is not None:
                    ans, steps = [c], steps + [name]
                tick(name)

        if not ans:
            c = branches.geometry(self, q, R.geometry)
            if c is not None:
                ans, steps = [c], steps + ["geometry"]
            tick("geometry")
        else:
            add = branches.second_source(self, q, ans, R.second_source)
            if add:
                ans, steps = ans + [c for c in add if c not in ans], steps + ["second_source"]
            tick("second_source")

        extra = [c for c in dict.fromkeys(branches.collage(self, q, base, R.collage, R.retrieval)) if c not in ans]
        if extra:
            ans, steps = ans + extra, steps + ["collage"]
        tick("collage")

        if len(ans) == 1:
            add = branches.residual(self, q, ans[0], R.residual)
            if add is not None and add not in ans:
                ans, steps = ans + [add], steps + ["residual"]
                keep.add(add)
            tick("residual")

        if len(ans) > 1:
            drop = branches.detail(self, q, ans, keep, R.detail)
            if drop:
                ans, steps = [c for c in ans if c not in drop], steps + ["detail"]
            tick("detail")
        return Answer([self.names[c] for c in ans], steps, ms)
