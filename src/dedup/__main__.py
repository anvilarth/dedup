"""python -m dedup download                     # all weights into ~/.cache/dedup and the HF cache
python -m dedup build GALLERY.json OUT      # GALLERY.json: {key: {"path": ..., "cluster": ...}}
python -m dedup query INDEX IMAGE...
python -m dedup check INDEX EXPECTED.json [N]   # EXPECTED.json: {key: {"path": ..., "sources": [...]}}
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import Index


def build(spec, out):
    g = json.loads(Path(spec).read_text())
    base = Path(spec).parent
    index = Index.build({k: base / v["path"] for k, v in g.items()}, {k: v.get("cluster", k) for k, v in g.items()})
    index.save(out)
    print(f"saved {len(index)} images to {out}")


def query(path, images):
    index = Index.load(path)
    for im in images:
        a = index.query(im)
        print(json.dumps(dict(image=im, sources=a.sources, steps=a.steps, ms=round(sum(a.ms.values())))))


def check(path, expected, n=0):
    """Same answers as the reference run, and the time of every stage."""
    index = Index.load(path)
    exp = json.loads(Path(expected).read_text())
    base = Path(expected).parent
    keys = list(exp)[: n or None]
    times, bad = defaultdict(list), {}
    for j, k in enumerate(keys, 1):
        a = index.query(base / exp[k]["path"])
        want = exp[k]["sources"]
        same = set(a.sources) == set(want) if not exp[k].get("truncated") else set(want) <= set(a.sources)
        if not same:
            bad[k] = dict(got=a.sources, steps=a.steps, want=want)
        for s, v in a.ms.items():
            times[s].append(v)
        times["total"].append(sum(a.ms.values()))
        if j % 50 == 0 or j == len(keys):
            print(f"{j}/{len(keys)} agree {j - len(bad)}", flush=True)
    lat = {
        s: dict(
            runs=len(v),
            p50=round(float(np.median(v)), 1),
            p95=round(float(np.percentile(v, 95)), 1),
            mean=round(float(np.mean(v)), 1),
        )
        for s, v in times.items()
    }
    print(json.dumps(dict(queries=len(keys), agree=len(keys) - len(bad), disagreements=bad, latency_ms=lat), indent=1))
    return not bad


def main(argv=None):
    cmd, *args = (sys.argv[1:] if argv is None else argv) or ["help"]
    if cmd in ("--version", "version"):
        from . import __version__

        print(__version__)
    elif cmd == "download":
        from .models import download

        download()
    elif cmd == "build":
        build(*args)
    elif cmd == "query":
        query(args[0], args[1:])
    elif cmd == "check":
        return 0 if check(args[0], args[1], int(args[2]) if len(args) > 2 else 0) else 1
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
