"""scripts/pack_synth.py on a fake render folder: split, loading with datasets, exact round trip, uneven fields."""
import importlib.util
import json
import os

import numpy as np
import pytest
from datasets import load_dataset

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("pack_synth", os.path.join(REPO, "scripts", "pack_synth.py"))
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)


def files(d):
    return {p.name: p.read_bytes() for p in d.iterdir()}


def test_pack_load_unpack(renders, tmp_path):
    assert ps.pack(renders, tmp_path / "ds") == {"train": 2, "validation": 2}   # house 3 -> train, 10 -> validation
    d = tmp_path / "ds" / "renders"
    ds = load_dataset("webdataset", data_files={s: str(d / f"{s}-*.tar") for s in ("train", "validation")},
                      cache_dir=str(tmp_path / "cache"))
    assert {e["house"] for e in ds["validation"]["json"]} == {10}
    ex = ds["train"][0]
    assert ex["__key__"].endswith("h00003_0") and ex["jpg"].size == (640, 360)
    assert set(np.unique(np.array(ex["floor.png"]))) == {0, 255} and np.array(ex["depth.png"]).max() == 3000
    assert ps.unpack(d, tmp_path / "back") == 12
    assert files(tmp_path / "back") == files(renders)                           # byte for byte, stats.jsonl included


def test_same_input_same_tar(renders, tmp_path):
    ps.pack(renders, tmp_path / "a")
    ps.pack(renders, tmp_path / "b")
    assert files(tmp_path / "a" / "renders") == files(tmp_path / "b" / "renders")


def test_uneven_fields_are_filled():
    out = ps.simple_fields([dict(name="a", paint=None, doorways=[]), dict(name="b", paint="white", gain=2.5)])
    assert out == [dict(name="a", paint="", gain=0.0), dict(name="b", paint="white", gain=2.5)]


def test_missing_mask_and_existing_set_are_refused(renders, tmp_path):
    ps.pack(renders, tmp_path / "ds")
    with pytest.raises(SystemExit, match="exists"):
        ps.pack(renders, tmp_path / "ds")
    (renders / "h00003_1_depth.png").unlink()
    with pytest.raises(SystemExit, match="h00003_1"):
        ps.pack(renders, tmp_path / "other")


def test_table_views_apart(renders, tmp_path):
    stats = [json.loads(line) for line in open(renders / "stats.jsonl")]
    stats[0]["kind"] = "table"
    (renders / "stats.jsonl").write_text("".join(json.dumps(s) + "\n" for s in stats))
    assert ps.pack(renders, tmp_path / "ds") == {"table-train": 1, "train": 1, "validation": 2}
