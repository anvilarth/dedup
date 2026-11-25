"""Model weights and lazy model wrappers: SSCD, MatchAnything-ELoFTR, YuNet + SFace."""

import contextlib
import hashlib
import os
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .rules import MATCH_CONF, MATCH_SIDE, MATCHER, MATCHER_REVISION, SSCD_SIDE

ZOO = "https://github.com/opencv/opencv_zoo/raw"
WEIGHTS = {  # name: (url, sha256)
    "sscd_disc_mixup.torchscript.pt": (
        "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt",
        "9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56",
    ),
    "face_detection_yunet_2023mar.onnx": (
        f"{ZOO}/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec.onnx": (
        f"{ZOO}/ba91a3b91d00d76e86540d4013f944bd6b514e39/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def weights_dir():
    return Path(os.environ.get("DEDUP_WEIGHTS", Path.home() / ".cache/dedup"))


def _url(name):
    """`$DEDUP_WEIGHTS_MIRROR/<name>` when a mirror is set, else the upstream URL."""
    mirror = os.environ.get("DEDUP_WEIGHTS_MIRROR")
    return f"{mirror.rstrip('/')}/{name}" if mirror else WEIGHTS[name][0]


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weight(name):
    """Local path of a weight file: downloaded on first use, sha256-checked once. A verified file
    leaves a `.ok` stamp with its size and mtime, so later loads skip hashing."""
    path = weights_dir() / name
    sha = WEIGHTS[name][1]
    stamp = path.with_name(path.name + ".ok")
    st = path.stat() if path.exists() else None
    if st and stamp.exists() and stamp.read_text() == f"{sha} {st.st_size} {int(st.st_mtime)}":
        return path
    if st is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        with urllib.request.urlopen(_url(name)) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        tmp.replace(path)
    digest = _sha256(path)
    if digest != sha:
        path.unlink()
        raise RuntimeError(f"{name}: sha256 {digest}, expected {sha}; the file was removed, run again")
    st = path.stat()
    with contextlib.suppress(OSError):  # a read-only weights folder: verified, just not stamped
        stamp.write_text(f"{sha} {st.st_size} {int(st.st_mtime)}")
    return path


def download(matcher=True, log=print):
    """Fetch every weight in parallel, plus the pinned matcher snapshot from the Hugging Face Hub."""
    with ThreadPoolExecutor(len(WEIGHTS)) as pool:
        for path in pool.map(weight, WEIGHTS):
            log(f"ok {path}")
    if matcher:
        from huggingface_hub import snapshot_download

        log(f"ok {snapshot_download(MATCHER, revision=MATCHER_REVISION)}")


class Faces:
    """YuNet detection on an upscaled thumbnail, SFace alignment and 128-d vectors."""

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(weight("face_detection_yunet_2023mar.onnx")), "", (320, 320), 0.75
        )
        self.model = cv2.FaceRecognizerSF.create(str(weight("face_recognition_sface_2021dec.onnx")), "")

    def crop(self, rgb):
        """Aligned 112 px BGR crop of the most confident face, or None."""
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = image.shape[:2]
        scale = max(1, 256 / max(h, w))
        if scale > 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        _, hits = self.detector.detect(image)
        if hits is None:
            return None
        return self.model.alignCrop(image, max(hits, key=lambda row: row[-1]))

    def vectors(self, crops):
        v = np.vstack([self.model.feature(c).ravel() for c in crops]).astype(np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def face_gradients(image):
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    return cv2.merge([cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)])


def face_templates(crop):
    """Gradient templates of the inner face at several scales and small rotations."""
    out = []
    for scale, angle in ((1.0, 0), (0.85, 0), (0.93, 0), (1.07, 0), (1.15, 0), (1.0, -6), (1.0, 6)):
        m = cv2.getRotationMatrix2D((56, 56), angle, scale)
        warped = cv2.warpAffine(crop, m, (112, 112), borderMode=cv2.BORDER_REFLECT)
        out.append(face_gradients(warped)[40:84, 33:79].copy())
    return out


def face_score(query_grad, templates, radius=9):
    """Best normalised correlation of the templates inside the query face: the same face pixels,
    not only the same person."""
    region = query_grad[40 - radius : 84 + radius, 33 - radius : 79 + radius]
    return max(float(cv2.matchTemplate(region, t, cv2.TM_CCORR_NORMED).max()) for t in templates)


class Models:
    """SSCD, matcher and faces, loaded on first use, on MPS, CUDA or CPU."""

    def __init__(self, device=None):
        import torch

        self.torch = torch
        self.device = (
            device
            or os.environ.get("DEDUP_DEVICE")
            or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        )
        self._sscd = self._matcher = self._faces = None

    def sscd(self, images, bs=64):
        """L2-normalised 512-d SSCD descriptors of PIL images at 288 x 288."""
        torch = self.torch
        if self._sscd is None:
            self._sscd = torch.jit.load(str(weight("sscd_disc_mixup.torchscript.pt"))).eval().to(self.device)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        out = []
        with torch.no_grad():
            for i in range(0, len(images), bs):
                x = torch.stack(
                    [
                        torch.from_numpy(np.asarray(im.resize((SSCD_SIDE, SSCD_SIDE)), np.uint8).copy())
                        .permute(2, 0, 1)
                        .float()
                        / 255
                        for im in images[i : i + bs]
                    ]
                )
                y = self._sscd(((x - mean) / std).to(self.device)).float()
                out.append(torch.nn.functional.normalize(y, dim=-1).cpu())
        return torch.cat(out).numpy() if out else np.zeros((0, 512), np.float32)

    def match(self, a, b):
        """MatchAnything-ELoFTR keypoints (k0 in a, k1 in b) at 256 px.
        One pair per call: batched pairs return broken keypoints1 in transformers 5.23."""
        torch = self.torch
        if self._matcher is None:
            from transformers import AutoImageProcessor, AutoModelForKeypointMatching

            self._proc = AutoImageProcessor.from_pretrained(MATCHER, revision=MATCHER_REVISION)
            self._matcher = AutoModelForKeypointMatching.from_pretrained(MATCHER, revision=MATCHER_REVISION)
            self._matcher = self._matcher.eval().to(self.device)
        x = self._proc([[a, b]], return_tensors="pt", size={"height": MATCH_SIDE, "width": MATCH_SIDE}).to(self.device)
        with torch.no_grad():
            o = self._matcher(**x)
        (r,) = self._proc.post_process_keypoint_matching(
            o, [[(a.height, a.width), (b.height, b.width)]], threshold=MATCH_CONF
        )
        return r["keypoints0"].cpu().numpy().astype(np.float32), r["keypoints1"].cpu().numpy().astype(np.float32)

    @property
    def faces(self):
        if self._faces is None:
            self._faces = Faces()
        return self._faces
