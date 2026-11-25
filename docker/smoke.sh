#!/bin/sh
# Build a twelve-image gallery inside the container and find a recompressed crop of one of them.
set -eu
IMAGE="${1:-image-dedup}"
DIR="$(mktemp -d "$PWD/.smoke-XXXXXX")"   # under $PWD: Colima shares only the home folder
trap 'rm -rf "$DIR"' EXIT
chmod 777 "$DIR"
RUN="docker run --rm --user $(id -u):$(id -g) -v $DIR:/data"   # files stay removable by the caller
$RUN --entrypoint python "$IMAGE" -c '
import json
import numpy as np
from PIL import Image, ImageDraw
g = {}
for i in range(12):
    rng = np.random.default_rng(i)
    im = Image.new("RGB", (480, 360), tuple(int(x) for x in rng.integers(0, 255, 3)))
    d = ImageDraw.Draw(im)
    for _ in range(40):
        x, y = rng.integers(0, 480), rng.integers(0, 360)
        d.ellipse((x, y, x + rng.integers(20, 160), y + rng.integers(20, 160)), fill=tuple(int(c) for c in rng.integers(0, 255, 3)))
    im.save(f"/data/g{i}.png")
    g[f"g{i}"] = {"path": f"g{i}.png", "cluster": f"c{i}"}
    if i == 1:
        im.crop((40, 30, 440, 330)).save("/data/q.jpg", quality=50)
json.dump(g, open("/data/gallery.json", "w"))
'
$RUN --network none "$IMAGE" build /data/gallery.json /data/gallery.dedup
OUT="$($RUN --network none "$IMAGE" query /data/gallery.dedup /data/q.jpg)"
echo "$OUT"
echo "$OUT" | grep -q '"sources": \["c1"\]'
echo "smoke ok"
