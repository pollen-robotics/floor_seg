"""Train the floor segmentation model on synthetic renders (floor_seg/thor_render.py output). Needs a CUDA GPU.

    # v2 recipe (released model): ProcTHOR renders + floor retexturing, 30 epochs
    python -m floor_seg.train --data data/synth/thor_v1 --out models/floor_v2 --tex data/textures/ambientcg

Split by house (house % 10 == 0 -> validation), so validation measures unseen houses.
Augmentation imitates our camera, not the renderer: colour / gamma, sensor noise, defocus and motion blur,
JPEG artefacts, small zoom-crops, horizontal flip, roll +-15 deg (exposed corners ignored in the loss).
With --tex, floors are first retextured (tiles, rugs, sun patches: floor_seg/floor_tex.py), using the lens
calibration the renders were made with (--calib, default: the bundled Reachy Mini calibration).
Metrics on validation: floor IoU, and false-floor rate = obstacle pixels predicted as floor / obstacle
pixels (the error that drives the robot into things).
--under (thor_v3 renders, with _under.png): 3-channel model, the third channel says "floor with something lower
than the robot above it" (see model.FloorNet); its loss is on floor pixels only, its metrics (under IoU,
precision, recall) are reported but best.pt is still chosen on floor IoU.

    python -m floor_seg.train --data data/synth/thor_v3 --out models/floor_v5_under --tex data/textures/ambientcg --under
    # several folders are mixed (thor_v1 views have no _under.png: they train the floor output only)
    python -m floor_seg.train --data data/synth/thor_v1 data/synth/thor_v3 --out models/floor_v6_mix --tex data/textures/ambientcg --under
--aug-structures (off by default): after the retexturing, paint skirting boards or tiles on wall bases (obstacle),
flush threshold strips (floor), level changes (floor beyond an edge: a 10-20 cm step -> obstacle, or a flat
flooring change <= 1 cm -> floor) and, if their probabilities are set, sun streaks / specular highlights (floor),
placed in metres with the same depth + pose (floor_seg/aug_structures.py); --aug-p-* set their probabilities
(0 turns one off). Render sets made with thor_render --plinths (thor_v4) have real plinths along the walls,
recoloured in the same styles (_plinth.png), and list the doorways in view: there the threshold strips go in
real doorways only. Validation is never augmented (its rendered plinths stay neutral grey).

    # v9b: thor_v1 (no plinths) + thor_v4 (rendered plinths, doorways)
    python -m floor_seg.train --data data/synth/thor_v1 data/synth/thor_v4 --kinds floor \\
        --out models/floor_v9b_plinth --tex data/textures/ambientcg --under --aug-structures
    # v10a: v9b + the Infinigen pilot (scripts/infinigen_gen.py), its 720 training views 4 times per epoch
    python -m floor_seg.train --data data/synth/thor_v1 data/synth/thor_v4 data/synth/infinigen_v1 --repeat 1 1 4 \\
        --kinds floor --out models/floor_v10a_infinigen --tex data/textures/ambientcg --under --aug-structures
Saves best.pt (by floor IoU), last.pt, floor.onnx (fp32, from best) and metrics.jsonl.
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from floor_seg import DEFAULT_CALIB
from floor_seg.aug_structures import StructAug, StructAugCfg
from floor_seg.export_onnx import export
from floor_seg.floor_tex import FloorTex
from floor_seg.model import IN_H, IN_W, MEAN, STD, FloorNet

cv2.setNumThreads(1)  # parallelism comes from DataLoader workers; per-worker OpenCV threads only contend
ROT_P, ROT_DEG = 0.7, 15.0
# One label image carries both masks, so every geometric augmentation transforms them together:
NOT_FLOOR, FLOOR, UNDER, FLOOR_NA = 0, 1, 2, 3  # UNDER = floor with something low above it; FLOOR_NA = floor,
IGNORE = 255                                     # 'under' unknown (no _under.png, e.g. thor_v1); IGNORE: no label
BASE_BAND = (2, 11)  # rows (of 192) above the floor edge: gap left out, height. eval_real's base band (3, 20 of 360)


def encode_labels(floor, under=None):
    """floor, under: 0/1 masks -> one uint8 label image (NOT_FLOOR / FLOOR / UNDER, or FLOOR_NA if under is None)."""
    if under is None:
        return (floor * FLOOR_NA).astype(np.uint8)
    return (floor * np.where(under > 0, UNDER, FLOOR)).astype(np.uint8)


def base_band(lab):
    """N x H x W labels -> mask of the obstacle pixels just above the floor: those with floor at most BASE_BAND[1] rows
    below in the same column, but none within BASE_BAND[0] rows (there the error is edge blur, not the object).
    Same definition as eval_real.base_band, at the network's resolution."""
    floor = ((lab != NOT_FLOOR) & (lab != IGNORE)).float()[:, None]

    def below(k):   # floor somewhere in rows r + 1 .. r + k
        return torch.nn.functional.max_pool2d(torch.nn.functional.pad(floor, (0, 0, 0, k))[:, :, 1:], (k, 1), 1)[:, 0] > 0
    return below(BASE_BAND[1]) & ~below(BASE_BAND[0]) & (lab == NOT_FLOOR)


def seg_loss(logits, lab, w_under=1.0, w_base=1.0):
    """Floor: cross-entropy on channels 0-1 (target: any floor label), the pixels of base_band counting w_base times.
    Under (3-channel model): binary cross-entropy on channel 2, on pixels labelled FLOOR or UNDER only (not on
    obstacles, unknown or ignored)."""
    floor_t = torch.where(lab == IGNORE, lab, (lab != NOT_FLOOR).long())
    if w_base == 1:
        loss = torch.nn.functional.cross_entropy(logits[:, :2], floor_t, ignore_index=IGNORE)
    else:
        w = (lab != IGNORE).float() + (w_base - 1) * base_band(lab)
        ce = torch.nn.functional.cross_entropy(logits[:, :2].float(), floor_t, ignore_index=IGNORE, reduction="none")
        loss = (ce * w).sum() / w.sum().clamp(min=1)
    if logits.shape[1] > 2:
        m = (lab == FLOOR) | (lab == UNDER)
        if m.any():
            loss = loss + w_under * torch.nn.functional.binary_cross_entropy_with_logits(
                logits[:, 2][m].float(), (lab[m] == UNDER).float())
    return loss


def augment_colour(img, rng):
    """Colour, gamma, defocus, motion blur and sensor noise of a uint8 image (GPU version: gpu_aug.colour_aug)."""
    img = img.astype(np.float32) / 255
    # colour: per-channel gain (white balance), brightness, contrast, saturation, gamma
    img = img * np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32)
    img = (img - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.15, 0.15)
    gray = img.mean(axis=2, keepdims=True)
    img = gray + (img - gray) * rng.uniform(0.6, 1.3)
    img = np.clip(img, 0, 1) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.3:  # defocus
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < 0.2:  # motion blur, random direction
        k = rng.choice([5, 7, 9])
        kern = np.zeros((k, k), np.float32)
        kern[k // 2] = 1 / k
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        kern = cv2.warpAffine(kern, rot, (k, k))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
    img = img + np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(0, 0.03), img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


class Renders(Dataset):
    def __init__(self, root, names, train, poses=None, ftex=None, under=False, saug=None, doorways=None,
                 colour=augment_colour):
        """poses: name -> (pitch deg, roll deg, camera height m); ftex: FloorTex for floor retexturing (train only,
        needs poses); under: also read <name>_under.png (labels: encode_labels); saug: StructAug (train only,
        needs poses), None = off; doorways: name -> the view's stats.jsonl 'doorways' (None when the render set
        does not list them). With saug, a <name>_plinth.png (thor_render --plinths) is recoloured by it.
        colour: augment_colour, or its GPU version."""
        self.root, self.names, self.train = root, names, train
        self.poses, self.ftex, self.under, self.saug = poses, ftex, under, saug
        self.doorways = doorways or {}
        self.colour = colour

    def __len__(self):
        return len(self.names)

    def augment(self, img, mask, rng):
        h, w = mask.shape
        if rng.random() < 0.5:  # small zoom-crop (keeps aspect)
            s = rng.uniform(0.8, 1.0)
            cw, ch = int(w * s), int(h * s)
            x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
            img, mask = img[y0:y0 + ch, x0:x0 + cw], mask[y0:y0 + ch, x0:x0 + cw]
        if rng.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if rng.random() < ROT_P:  # roll: our unit's head rests tilted, the base tilts; be roll-invariant
            h, w = mask.shape
            rot = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-ROT_DEG, ROT_DEG), 1.0)
            img = cv2.warpAffine(np.ascontiguousarray(img), rot, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(np.ascontiguousarray(mask), rot, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)  # exposed corners: no label
        img = self.colour(img, rng)
        if rng.random() < 0.5:  # JPEG artefacts
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 95)])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)

    def __getitem__(self, i):
        base = os.path.join(self.root, self.names[i])
        img = cv2.imread(base + ".jpg")  # BGR
        floor = (cv2.imread(base + "_floor.png", 0) > 127).astype(np.uint8)
        mask = floor  # 0 / 1, IGNORE added by augment
        if self.under:  # no _under.png (thor_v1 views in a mixed set): floor with 'under' unknown
            u = cv2.imread(base + "_under.png", 0) if os.path.exists(base + "_under.png") else None
            mask = encode_labels(floor, None if u is None else (u > 127).astype(np.uint8))
        if self.train:
            rng = random.Random(random.getrandbits(32))
            if self.ftex is not None or self.saug is not None:  # first, while pixels match the stored depth / pose
                depth = cv2.imread(base + "_depth.png", cv2.IMREAD_UNCHANGED)
                pitch, roll, h = self.poses[self.names[i]]
            plinth, src, rug = None, None, None
            if self.saug is not None and os.path.exists(base + "_plinth.png"):   # rendered plinths (thor_v4)
                plinth, src = cv2.imread(base + "_plinth.png", 0), img.copy()   # the board's light, before retexturing
                rug = np.zeros(floor.shape, bool)
            if self.ftex is not None:
                img = self.ftex.apply(img, floor, depth, pitch, roll, rng, cam_h=h, rug=rug)
            if self.saug is not None:  # after the retexturing: plinths copy the (new) floor texture
                img, mask, _ = self.saug.apply(img, mask, depth, pitch, roll, h, rng, plinth=plinth, plinth_src=src,
                                               doorways=self.doorways.get(self.names[i]), rug=rug)
            img, mask = self.augment(img, mask, rng)
        img = cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
        mask = cv2.resize(mask, (IN_W, IN_H), interpolation=cv2.INTER_NEAREST)
        x = ((img - MEAN) / STD).transpose(2, 0, 1)
        return torch.from_numpy(x.copy()), torch.from_numpy(mask.astype(np.int64))


def datasets(roots, under=False, kinds=None, ftex=None, saug=None, repeat=None, colour=augment_colour, exclude=()):
    """Train and val datasets over one or several render folders (e.g. thor_v1 + thor_v3), each split by house
    (house % 10 == 0 -> val). One Renders per folder: view names repeat across folders (same house, same index),
    so names and poses stay per folder. kinds: keep only these view kinds (thor_v1 has none: all floor views).
    ftex, saug: training augmentations (validation is never augmented). repeat: per folder, how many times its
    training views come in an epoch (a small set mixed with a big one, e.g. infinigen_v1 with thor_v4); default 1.
    exclude: '<folder name>/<view>' of training views left out (validation keeps all its views: its scores stay
    comparable between runs)."""
    exclude = set(exclude)
    tr, va = [], []
    for k, root in enumerate(roots):
        stats = [json.loads(line) for line in open(os.path.join(root, "stats.jsonl"))]
        if kinds:
            stats = [s for s in stats if s.get("kind", "floor") in kinds]
        poses = {s["name"]: (s["pitch"], s["roll"], s["h"]) for s in stats}
        doorways = {s["name"]: s.get("doorways") for s in stats}   # None: the set does not list them (thor_v1 / v3)
        tr += [Renders(root, [s["name"] for s in stats if s["house"] % 10 != 0
                              and f"{os.path.basename(os.path.normpath(root))}/{s['name']}" not in exclude], True, poses, ftex, under=under,
                       saug=saug, doorways=doorways, colour=colour)] * (repeat[k] if repeat else 1)
        va.append(Renders(root, [s["name"] for s in stats if s["house"] % 10 == 0], False, under=under))
    return ConcatDataset(tr), ConcatDataset(va)


def evaluate(model, loader, dev):
    """Floor: IoU, false-floor and missed-floor rates (labels 0 = not floor, any other floor label = floor).
    Under (3-channel model): IoU, precision, recall of sigmoid > 0.5 over GT FLOOR / UNDER pixels."""
    model.eval()
    tp = fp = fn = obst = 0
    utp = ufp = ufn = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in loader:
            z = model(x.to(dev)).float().cpu()
            pred = z[:, :2].argmax(1)
            gt = (y != NOT_FLOOR) & (y != IGNORE)
            tp += ((pred == 1) & gt).sum().item()
            fp += ((pred == 1) & (y == NOT_FLOOR)).sum().item()
            fn += ((pred == 0) & gt).sum().item()
            obst += (y == NOT_FLOOR).sum().item()
            if z.shape[1] > 2:
                m = (y == FLOOR) | (y == UNDER)
                pu, gu = (z[:, 2] > 0)[m], (y == UNDER)[m]
                utp, ufp, ufn = utp + (pu & gu).sum().item(), ufp + (pu & ~gu).sum().item(), ufn + (~pu & gu).sum().item()
    m = {"floor_iou": tp / max(tp + fp + fn, 1), "false_floor_rate": fp / max(obst, 1),
         "missed_floor_rate": fn / max(tp + fn, 1)}
    if utp + ufp + ufn:
        m.update(under_iou=utp / (utp + ufp + ufn), under_precision=utp / max(utp + ufp, 1),
                 under_recall=utp / max(utp + ufn, 1))
    return m


def struct_aug(args):
    """StructAug from the command line, or None (default: --aug-structures not given, training data unchanged)."""
    if not args.aug_structures:
        return None
    cfg = StructAugCfg(p_plinth=args.aug_p_plinth, p_threshold=args.aug_p_threshold, p_level=args.aug_p_level,
                       p_sun=args.aug_p_sun, p_specular=args.aug_p_specular, p_wall_tiles=args.aug_p_wall_tiles,
                       p_plinth_render=args.aug_p_plinth_render, p_door_threshold=args.aug_p_door_threshold,
                       p_bright_step=args.aug_p_bright_step)
    if args.aug_plinth_tiles is not None:   # the other styles share the rest, in their default proportions
        k = StructAug.PLINTH_STYLES.index("tiles")
        rest = sum(cfg.plinth_style) - cfg.plinth_style[k]
        cfg.plinth_style = tuple(args.aug_plinth_tiles if i == k else w * (1 - args.aug_plinth_tiles) / rest
                                 for i, w in enumerate(cfg.plinth_style))
    if args.gpu_aug:
        from floor_seg.gpu_aug import StructAugGpu
        return StructAugGpu(cfg, args.calib)
    return StructAug(cfg, args.calib)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, nargs="+", help="one or several render folders (mixed, each split by house)")
    ap.add_argument("--repeat", type=int, nargs="+", help="per --data folder: times its training views come per epoch "
                                                         "(oversample a small set; default 1 each)")
    ap.add_argument("--exclude", metavar="FILE", help="training views to leave out, one <folder name>/<view> per line "
                                                     "(scripts/floating_plinths.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tex", help="texture root (data/textures/ambientcg): enables floor retexturing")
    ap.add_argument("--calib", default=DEFAULT_CALIB, help="lens calibration the renders were made with (for --tex)")
    ap.add_argument("--kinds", nargs="+", help="keep only these view kinds of stats.jsonl (thor_v2: floor, table)")
    ap.add_argument("--under", action="store_true", help="3-channel model with the 'under' output (needs _under.png)")
    ap.add_argument("--w-under", type=float, default=1.0, help="weight of the under loss (with --under)")
    ap.add_argument("--w-base", type=float, default=1.0,
                    help="weight of the obstacle pixels just above the floor (plinths, feet, door bottoms: base_band)")
    ap.add_argument("--ema", type=float, default=0.0, metavar="DECAY",
                    help="also keep a running average of the weights (e.g. 0.999: about the last 1000 steps) and save "
                         "its last state as ema.pt and floor_ema.onnx; best.pt and floor.onnx are unchanged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backbone", choices=["small", "large"], default="small", help="MobileNetV3 size (model.FloorNet)")
    ap.add_argument("--no-gate", action="store_true", help="model without LR-ASPP's whole-image gate (model.FloorNet)")
    d = StructAugCfg()
    ap.add_argument("--aug-structures", action="store_true",
                    help="plinths / wall tiles, threshold strips, level changes (sun streaks and highlights: off "
                         "unless --aug-p-sun / --aug-p-specular) (floor_seg/aug_structures.py)")
    ap.add_argument("--aug-p-plinth", type=float, default=d.p_plinth, help="with --aug-structures")
    ap.add_argument("--aug-p-wall-tiles", type=float, default=d.p_wall_tiles, help="tiled wall base, instead of a plinth")
    ap.add_argument("--aug-p-plinth-render", type=float, default=d.p_plinth_render,
                    help="recolour the rendered plinths (thor_render --plinths sets: _plinth.png)")
    ap.add_argument("--aug-plinth-tiles", type=float, metavar="SHARE",
                    help="share (0-1) of the recoloured plinths made of the floor's own tiles (default: 0.1)")
    ap.add_argument("--aug-p-threshold", type=float, default=d.p_threshold, help="with --aug-structures")
    ap.add_argument("--aug-p-door-threshold", type=float, default=d.p_door_threshold,
                    help="threshold strip in a real doorway (sets that list doorways), instead of --aug-p-threshold")
    ap.add_argument("--aug-p-level", type=float, default=d.p_level, help="step up / down beyond an edge")
    ap.add_argument("--aug-p-sun", type=float, default=d.p_sun, help="with --aug-structures")
    ap.add_argument("--aug-p-specular", type=float, default=d.p_specular, help="with --aug-structures")
    ap.add_argument("--aug-p-bright-step", type=float, default=d.p_bright_step,
                    help="with --aug-structures: everything beyond a line on the floor brighter (a daylit next room)")
    ap.add_argument("--gpu-aug", action="store_true",
                    help="retexturing, structures, colour and noise on the GPU, in the workers (floor_seg/gpu_aug.py)")
    return ap


def main():
    args = build_parser().parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.repeat and len(args.repeat) != len(args.data):
        raise SystemExit(f"--repeat needs one count per --data folder ({len(args.data)})")
    Tex, colour = FloorTex, augment_colour
    if args.gpu_aug:
        from floor_seg.gpu_aug import FloorTexGpu as Tex, colour_aug as colour
    ftex = Tex(args.tex, args.calib) if args.tex else None
    train_ds, val_ds = datasets(args.data, args.under, args.kinds, ftex, struct_aug(args), args.repeat,
                                colour, open(args.exclude).read().split() if args.exclude else ())
    print(f"train {len(train_ds)} views, val {len(val_ds)} views (by house)", flush=True)
    tl = DataLoader(train_ds, batch_size=args.batch,
                    shuffle=True, num_workers=args.workers, drop_last=True, persistent_workers=True,
                    multiprocessing_context="spawn" if args.gpu_aug else None)   # CUDA does not survive a fork
    vl = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers)

    dev = "cuda"
    model = FloorNet(under=args.under, backbone=args.backbone, gate=not args.no_gate).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(tl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    ema = None
    if args.ema:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema), use_buffers=True)  # batch norm too
    best = -1.0
    log = open(os.path.join(args.out, "metrics.jsonl"), "w")
    for ep in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = seg_loss(model(x), y, args.w_under, args.w_base)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            tot += loss.item()
        m = evaluate(model, vl, dev)
        m.update(epoch=ep, loss=tot / len(tl), s=round(time.time() - t0, 1))
        log.write(json.dumps(m) + "\n")
        log.flush()
        under = (f" | under IoU {m['under_iou']:.4f} P {m['under_precision']:.3f} R {m['under_recall']:.3f}"
                 if "under_iou" in m else "")
        print(f"ep {ep:2d} loss {m['loss']:.4f} | val floor IoU {m['floor_iou']:.4f} false-floor "
              f"{m['false_floor_rate']:.4f} missed-floor {m['missed_floor_rate']:.4f}{under} | {m['s']} s", flush=True)
        torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))
        if m["floor_iou"] > best:
            best = m["floor_iou"]
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    export(model, os.path.join(args.out, "floor.onnx"))
    print(f"best val floor IoU {best:.4f}; exported floor.onnx", flush=True)
    if ema is not None:
        m = evaluate(ema.module, vl, dev)
        torch.save(ema.module.state_dict(), os.path.join(args.out, "ema.pt"))
        export(ema.module, os.path.join(args.out, "floor_ema.onnx"))
        print(f"averaged weights: val floor IoU {m['floor_iou']:.4f} false-floor {m['false_floor_rate']:.4f} missed-floor "
              f"{m['missed_floor_rate']:.4f}; exported floor_ema.onnx", flush=True)


if __name__ == "__main__":
    main()
