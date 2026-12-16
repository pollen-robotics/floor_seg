"""Pack render sets into the public dataset folder (WebDataset tars), or unpack them again. Nothing is uploaded.

    python scripts/pack_synth.py pack data/synth/thor_v1 data/synth/infinigen_v1 --out hf/floor-synth
    python scripts/pack_synth.py unpack hf/floor-synth/thor_v1 --out data/synth/thor_v1     # the folder train.py reads

One folder per set, so a new set is added without touching the published ones:
    README.md                          dataset card (= DATASET_CARD.md of this repo; lists the sets as configs)
    <set>/{train,validation}-NNNNN.tar the floor views (camera above the room floor)
    <set>/table-{train,validation}-NNNNN.tar   views from a table top, if the set has some (stats.jsonl kind = table)
    <set>/stats.jsonl                  every field of every view, unchanged
    <set>/camera.json                  lens calibration the set was rendered with

Split by scene, as floor_seg/train.py: house % 10 == 0 -> validation. A new set needs new scene numbers (or the same
scenes with the same numbers), else training scenes end up in validation.

In a tar, the files of one view share their name up to the first dot (WebDataset rule): <name>.jpg, <name>.floor.png,
<name>.depth.png..., instead of <name>_floor.png on disk. Images are stored byte for byte. <name>.json holds the
view's simple fields only: typed loaders need the same fields, with the same types, in every view.
"""
import argparse
import io
import json
import shutil
import tarfile
from pathlib import Path

from floor_seg import DEFAULT_CALIB

REPO = Path(__file__).resolve().parent.parent
MASKS = ("floor", "under", "plinth", "above", "depth")   # <name>_<mask>.png, those the set has
# not in <name>.json (still in stats.jsonl): a list of varying length, and a measure that is missing in some views
JSON_SKIP = ("doorways", "far_near_lum")


def split_of(house):
    return "validation" if house % 10 == 0 else "train"


def simple_fields(stats):
    """The records with the same keys and types everywhere: a field a view lacks (or null) becomes '' or 0."""
    kind = {k: type(v) for s in stats for k, v in s.items() if v is not None and k not in JSON_SKIP}
    return [{k: t() if s.get(k) is None else s[k] for k, t in kind.items()} for s in stats]


def add(tar, name, data):
    """Fixed date and owner: the same input always gives the same tar, and no user name leaks."""
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def pack(root, out, shard_mb=500, calib=DEFAULT_CALIB):
    """Pack one render folder into out/<set>; returns {tar prefix: number of views}."""
    root, dst = Path(root), Path(out) / Path(root).name
    if dst.exists():
        raise SystemExit(f"{dst} exists: published sets are not modified, delete it first to rebuild it")
    stats = sorted((json.loads(line) for line in open(root / "stats.jsonl")), key=lambda s: s["name"])
    groups = {}
    for s, fields in zip(stats, simple_fields(stats)):
        table = "table-" if s.get("kind") == "table" else ""
        groups.setdefault(table + split_of(s["house"]), []).append((s["name"], fields))
    dst.mkdir(parents=True)
    for prefix, views in groups.items():
        masks = [m for m in MASKS if (root / f"{views[0][0]}_{m}.png").exists()]
        tar, shard = None, 0
        for name, fields in views:
            found = [m for m in MASKS if (root / f"{name}_{m}.png").exists()]
            if found != masks:
                raise SystemExit(f"{root.name} {name}: has {found}, the first view has {masks}")
            if tar is None or tar.offset > shard_mb * 1e6:
                if tar:
                    tar.close()
                tar = tarfile.open(dst / f"{prefix}-{shard:05d}.tar", "w")
                shard += 1
            add(tar, f"{name}.jpg", (root / f"{name}.jpg").read_bytes())
            for m in masks:
                add(tar, f"{name}.{m}.png", (root / f"{name}_{m}.png").read_bytes())
            add(tar, f"{name}.json", json.dumps(fields).encode())
        tar.close()
    shutil.copyfile(root / "stats.jsonl", dst / "stats.jsonl")
    shutil.copyfile(calib, dst / "camera.json")
    return {p: len(v) for p, v in groups.items()}


def unpack(src, out):
    """Restore the render folder floor_seg.train reads from out/<set>; returns the number of images written."""
    src, out, n = Path(src), Path(out), 0
    out.mkdir(parents=True)   # refuses an existing folder: never mixes two sets
    for path in sorted(src.glob("*.tar")):
        with tarfile.open(path) as tar:
            for info in tar:
                name, ext = Path(info.name).name.split(".", 1)
                if ext == "json":
                    continue   # stats.jsonl has it all
                data = tar.extractfile(info).read()
                (out / (f"{name}.jpg" if ext == "jpg" else f"{name}_{ext}")).write_bytes(data)
                n += 1
    shutil.copyfile(src / "stats.jsonl", out / "stats.jsonl")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("renders", nargs="+", help="render folders with stats.jsonl")
    p.add_argument("--out", required=True, help="dataset folder")
    p.add_argument("--shard-mb", type=int, default=500)
    p.add_argument("--calib", default=DEFAULT_CALIB, help="lens calibration of these renders")
    u = sub.add_parser("unpack")
    u.add_argument("set", help="one set's folder in the dataset")
    u.add_argument("--out", required=True, help="new render folder")
    a = ap.parse_args()
    if a.cmd == "unpack":
        print(f"{a.out}: {unpack(a.set, a.out)} images")
        return
    for root in a.renders:
        print(Path(root).name, pack(root, a.out, a.shard_mb, a.calib), flush=True)
    shutil.copyfile(REPO / "DATASET_CARD.md", Path(a.out) / "README.md")


if __name__ == "__main__":
    main()
