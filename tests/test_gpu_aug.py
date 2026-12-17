"""GPU augmentations (floor_seg/gpu_aug.py) against the CPU reference: same seed, same noise values -> same image, same
labels, same random draws left. Synthetic scene; skipped without a CUDA GPU."""
import random
from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch

from floor_seg import DEFAULT_CALIB
from floor_seg.aug_structures import StructAug, StructAugCfg
from floor_seg.floor_tex import FloorTex, H, W, floor_coords, heights
from floor_seg.train import augment_colour

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from floor_seg.gpu_aug import FloorTexGpu, NumpyNoise, StructAugGpu, colour_aug  # noqa: E402

PITCH, ROLL, CAM_H = 18.0, 1.5, 0.27
OFF = StructAugCfg(p_threshold=0.0, p_door_threshold=0.0, p_level=0.0, p_plinth_render=0.0)


@pytest.fixture(scope="module")
def scene():
    """(bgr, floor, depth_mm, plinth): smooth random colours, a floor plane up to a wall 2 m ahead with a 12 cm board."""
    s = StructAug(OFF, DEFAULT_CALIB)
    gz1, dh1 = floor_coords(s.xn, s.yn, 1.0, PITCH, ROLL)[1], heights(s.xn, s.yn, 1.0, PITCH, ROLL, 0.0)
    with np.errstate(divide="ignore"):
        tf, tw = np.where(dh1 < 0, -CAM_H / dh1, np.inf), np.where(gz1 > 0, 2.0 / gz1, np.inf)
    t, floor = np.minimum(tf, tw), (tf < tw)
    noise = np.random.default_rng(0).integers(40, 220, (H // 20, W // 20, 3), np.uint8)
    plinth = (~floor & (CAM_H + dh1 * t < 0.12)).astype(np.uint8) * 255
    return cv2.resize(noise, (W, H)), floor.astype(np.uint8), np.clip(t * 1000, 0, 65000).astype(np.uint16), plinth


@pytest.fixture(scope="module")
def textures(tmp_path_factory):
    root = tmp_path_factory.mktemp("tex")
    for k, group in enumerate(("floor", "wood", "rug")):
        (root / group).mkdir()
        img = np.random.default_rng(k).integers(0, 256, (64, 64, 3), np.uint8)
        cv2.imwrite(str(root / group / "a.jpg"), cv2.resize(img, (1024, 1024)))
    return str(root)


def check(a, b, ra, rb):
    """Equal up to rounding, same draws consumed. A few pixels may differ more: those lying exactly on a painted line
    (the lines go through a pixel's floor point), where the last digit decides the side."""
    d = np.abs(a.astype(int) - b.astype(int)).max(2)
    assert (d > 3).sum() <= 20 and (d > 0).mean() < 0.01
    assert ra.getstate() == rb.getstate()


def test_floor_retexturing(scene, textures):
    bgr, floor, depth, _ = scene
    cpu, gpu = FloorTex(textures, DEFAULT_CALIB), FloorTexGpu(textures, DEFAULT_CALIB, NumpyNoise)
    changed = 0
    for seed in range(30):      # every variation is drawn several times (the rarest has probability 0.2)
        ra, rb = random.Random(seed), random.Random(seed)
        a = cpu.apply(bgr, floor, depth, PITCH, ROLL, ra, cam_h=CAM_H)
        check(a, gpu.apply(bgr, floor, depth, PITCH, ROLL, rb, cam_h=CAM_H), ra, rb)
        changed += (a != bgr).any()
    assert changed > 20


DOOR = [[0.6, 1.4, -0.6, 1.4]]


@pytest.mark.parametrize("effect, p, doors", [
    ("threshold", dict(p_threshold=1.0), None),
    ("threshold", dict(p_threshold=1.0, p_door=0.0, p_transition=1.0), None),
    ("threshold", dict(p_door_threshold=1.0), DOOR),
    ("level", dict(p_level=1.0, p_level_flat=0.0), None),
    ("level", dict(p_level=1.0, p_level_flat=1.0), None),
    ("plinth", dict(p_plinth_render=1.0), None),
    ("plinth", dict(p_plinth_render=1.0, plinth_style=(0, 0, 0, 1, 0)), None),
    ("bright_step", dict(p_bright_step=1.0), None),
    ("bright_step", dict(p_bright_step=1.0), DOOR)])
def test_structures(scene, effect, p, doors):
    bgr, floor, depth, plinth = scene
    cfg = replace(OFF, **p)
    cpu, gpu = StructAug(cfg, DEFAULT_CALIB), StructAugGpu(cfg, DEFAULT_CALIB, NumpyNoise)
    seen = 0
    for seed in range(15):
        ra, rb = random.Random(seed), random.Random(seed)
        kw = dict(plinth=plinth if effect == "plinth" else None, doorways=doors)
        a, la, ia = cpu.apply(bgr, floor, depth, PITCH, ROLL, CAM_H, ra, **kw)
        b, lb, ib = gpu.apply(bgr, floor, depth, PITCH, ROLL, CAM_H, rb, **kw)
        check(a, b, ra, rb)
        assert np.array_equal(la, lb) and bool(ia.get(effect)) == bool(ib.get(effect))
        seen += bool(ia.get(effect))
    assert seen > 5


def test_colour(scene):
    for seed in range(20):
        ra, rb = random.Random(seed), random.Random(seed)
        check(augment_colour(scene[0], ra), colour_aug(scene[0], rb, NumpyNoise), ra, rb)


def test_gpu_noise_has_the_same_spread(scene):
    # the default noise is the GPU's own: other values, same strength
    flat = np.full((H, W, 3), 128, np.uint8)
    for seed in range(5):
        a, b = augment_colour(flat, random.Random(seed)), colour_aug(flat, random.Random(seed))
        assert abs(a.std() - b.std()) < 0.2 and abs(a.mean() - b.mean()) < 0.2


def test_unported_effects_are_refused():
    with pytest.raises(ValueError):
        StructAugGpu(replace(OFF, p_sun=0.5), DEFAULT_CALIB)
