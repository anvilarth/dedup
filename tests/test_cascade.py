"""Small synthetic gallery: textured images, each its own cluster, plus a two-image cluster."""

import os

import numpy as np
import pytest
from PIL import Image, ImageDraw

from dedup import RULES, Index
from dedup.__main__ import check
from dedup.image import gradient_descriptor, open_jpeg, panels, thumb_jpeg


def picture(seed, size=(480, 360)):
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", size, tuple(int(x) for x in rng.integers(0, 255, 3)))
    d = ImageDraw.Draw(im)
    for _ in range(40):
        x0, y0 = rng.integers(0, size[0]), rng.integers(0, size[1])
        x1, y1 = x0 + rng.integers(20, 160), y0 + rng.integers(20, 160)
        shape = d.ellipse if rng.random() < 0.5 else d.rectangle
        shape((x0, y0, x1, y1), fill=tuple(int(x) for x in rng.integers(0, 255, 3)))
    return im


@pytest.fixture(scope="module")
def gallery(tmp_path_factory):
    root = tmp_path_factory.mktemp("gallery")
    paths, clusters = {}, {}
    for i in range(30):
        p = root / f"g{i}.png"
        picture(i).save(p)
        paths[f"g{i}"], clusters[f"g{i}"] = p, f"c{i}"
    clusters["g1"] = "c0"  # two members in one cluster
    index = Index.build(paths, clusters, workers=2, log=lambda m: None)
    out = root / "index.dedup"
    index.save(out)
    return Index.load(out), root


def test_save_load_roundtrip(gallery):
    index, _ = gallery
    assert len(index) == 30
    assert index.names[:2] == ["c0", "c2"]
    assert index.sscd.shape == (30, 512)
    assert np.allclose(np.linalg.norm(index.sscd, axis=1), 1, atol=1e-4)


def test_recompressed_crop_finds_source(gallery):
    index, root = gallery
    p = root / "q_crop.jpg"
    picture(7).crop((40, 30, 440, 330)).resize((300, 225)).save(p, quality=50)
    a = index.query(p)
    assert a.sources == ["c7"]
    assert {"decode", "sscd"} <= set(a.ms)


def test_member_of_merged_cluster(gallery):
    index, root = gallery
    p = root / "q_member.jpg"
    picture(1).save(p, quality=70)
    assert index.query(p).sources == ["c0"]


def test_unrelated_image_has_no_source(gallery):
    index, root = gallery
    p = root / "q_none.png"
    picture(1000).save(p)
    assert index.query(p).sources == []


def test_gradient_descriptor_is_unit_norm():
    v = gradient_descriptor(picture(3))
    assert v.shape == (576,)
    assert abs(float(np.linalg.norm(v)) - 1) < 1e-5


def test_two_panel_collage_is_split():
    left, right = picture(11, (240, 360)), picture(12, (240, 360))
    im = Image.new("RGB", (490, 360), "white")
    im.paste(left, (0, 0))
    im.paste(right, (250, 0))
    th = np.asarray(open_jpeg(thumb_jpeg(np.asarray(im))), np.float32)
    c = RULES.collage
    assert len(panels(th, c.coverage, c.strength, c.palette, c.dominant)) >= 2


@pytest.mark.parity
@pytest.mark.skipif(not os.environ.get("DEDUP_PARITY_INDEX"), reason="no reference run")
def test_parity_with_reference():
    n = int(os.environ.get("DEDUP_PARITY_N", "0"))
    assert check(os.environ["DEDUP_PARITY_INDEX"], os.environ["DEDUP_PARITY_EXPECTED"], n)


def test_tiny_gallery_warns(gallery):
    index, _ = gallery
    with pytest.warns(UserWarning, match="background normalisation"):
        Index(
            index.keys[:3],
            index.cluster[:3],
            index.sscd[:3],
            index.dhash[:3],
            index.grad[:3],
            index.gray[:3],
            index.thumbs[:3],
            [],
            index.face_crops[:0],
            index.models,
        )
