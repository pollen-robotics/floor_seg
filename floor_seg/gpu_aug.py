"""GPU versions of the slow training augmentations (train.py --gpu-aug), drop-in for the CPU ones.

FloorTexGpu, StructAugGpu and colour_aug follow floor_tex.FloorTex, aug_structures.StructAug and train.augment_colour
step by step: numpy images in and out, the same random.Random draws in the same order, the same conventions. The same
seed therefore gives the same image on both, up to interpolation rounding. One exception: pixel noise comes from the
GPU's generator (same distribution, other values); noise=NumpyNoise gives the CPU's own noise, to compare the two
(tests/test_gpu_aug.py). The CPU code is the reference: change it first, then here.

Not ported, because off by default: painted plinths, wall tiles, sun streaks, specular highlights (StructAugGpu
refuses them).

Runs inside the DataLoader workers (start method "spawn", CUDA does not survive a fork). The textures are loaded once
in the main process and shared with the workers through CUDA memory.

Arrays: images H x W x 3 float (BGR, 0..1), textures 3 x 1024 x 1024 uint8.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from floor_seg import DEFAULT_CALIB
from floor_seg.aug_structures import PLINTH_ALBEDO, UNDER, StructAug
from floor_seg.floor_tex import (H, LEVELS, NEG_MAX_H, NEG_MIN_PX, P_GLARE, P_NEG, P_PROCEDURAL, P_RETEX, P_RUG, P_SUN,
                                 W, FloorTex, floor_coords, heights)

DEV = "cuda"


# -------------------------------------------------------------------- noise
class TorchNoise:
    """Gaussian noise drawn on the GPU."""
    def __init__(self, seed):
        self.g = torch.Generator(DEV).manual_seed(seed)

    def normal(self, std, size):
        return torch.randn(size, generator=self.g, device=DEV) * std


class NumpyNoise:
    """The CPU code's own noise values (slow: for comparisons only)."""
    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def normal(self, std, size):
        return torch.from_numpy(self.g.normal(0, std, size).astype(np.float32)).to(DEV)


# -------------------------------------------------------------------- OpenCV equivalents
def up(a):
    return torch.from_numpy(np.ascontiguousarray(a)).to(DEV)


def vec(v):
    return torch.tensor(np.asarray(v, np.float32), device=DEV)


def to_uint8(img):
    """As (np.clip(img, 0, 1) * 255).astype(np.uint8): truncated, not rounded."""
    return (img.clamp(0, 1) * 255).to(torch.uint8)


def put(img, mask, val):
    """img[mask] = val[mask], in place, without the CPU / GPU synchronisation of a boolean index."""
    img.copy_(torch.where(mask[..., None] if img.ndim == 3 and mask.ndim == 2 else mask, val, img))


def median(x):
    """np.median(x, axis=0)."""
    s = x.sort(0).values
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2


def blur(x, sx, sy=None):
    """cv2.GaussianBlur(x, (0, 0), sx, sigmaY=sy) of a float H x W (x C) image (kernel size and border as OpenCV)."""
    y = (x[None] if x.ndim == 2 else x.permute(2, 0, 1))[:, None]
    for dim, s in ((3, sx), (2, sx if sy is None else sy)):
        k = round(s * 8 + 1) | 1
        if y.shape[dim] == 1:      # reflected, a single row stays itself
            continue
        g = np.exp(-(np.arange(k) - k // 2) ** 2 / (2 * s * s))
        g = vec(g / g.sum())
        r = k // 2
        y = F.conv2d(F.pad(y, (r, r, 0, 0) if dim == 3 else (0, 0, r, r), mode="reflect"),
                     g.view(1, 1, 1, k) if dim == 3 else g.view(1, 1, k, 1))
    return y[0, 0] if x.ndim == 2 else y[:, 0].permute(1, 2, 0)


def remap(tex, mx, my, border="zeros"):
    """cv2.remap(tex, mx, my, INTER_LINEAR) of a float 3 x h x w texture -> H x W x 3. border: zeros / border."""
    h, w = tex.shape[1:]
    grid = torch.stack([mx * (2 / (w - 1)) - 1, my * (2 / (h - 1)) - 1], -1)
    return F.grid_sample(tex[None], grid[None].float(), align_corners=True, padding_mode=border)[0].permute(1, 2, 0)


def remap_wrap(tex, mx, my):
    """cv2.remap(..., borderMode=BORDER_WRAP): the texture repeats."""
    h, w = tex.shape[1:]
    return remap(F.pad(tex[None], (0, 1, 0, 1), mode="circular")[0], torch.remainder(mx, w), torch.remainder(my, h))


PYR = np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1]) / 256


def pyramid(tex):
    """floor_tex.pyramid (cv2.pyrDown levels) of a 3 x n x n uint8 texture, as float 0..1."""
    levels, k = [tex.float() / 255], vec(PYR)[None, None]
    for _ in range(LEVELS - 1):
        levels.append(F.conv2d(F.pad(levels[-1][:, None], (2, 2, 2, 2), mode="reflect"), k, stride=2)[:, 0])
    return levels


def resize_area_up(tex, n=1024):
    """cv2.resize(tex, (n, n), INTER_AREA) of a 3 x m x m texture with m <= n (how OpenCV's 'area' enlarges)."""
    m = tex.shape[1]
    if m == n:
        return tex
    d = np.arange(n)
    s = np.floor(d * (m / n)).astype(int)
    f = (d + 1) - (s + 1) * (n / m)
    f = vec(np.where(f <= 0, 0, f - np.floor(f)))
    s0, s1 = up(s), up(np.minimum(s + 1, m - 1))
    tex = tex[:, s0] * (1 - f)[:, None] + tex[:, s1] * f[:, None]
    return tex[:, :, s0] * (1 - f) + tex[:, :, s1] * f


def mirror(t, n):
    """aug_structures._mirror."""
    t = torch.remainder(t, 2 * n)
    return torch.where(t >= n, 2 * n - 1 - t, t).clamp(0, n - 1)


# -------------------------------------------------------------------- procedural textures
def procedural_tiles(rng, noise):
    """floor_tex.procedural_tiles."""
    n = rng.choice([2, 3, 4, 5, 6, 8])
    tile_m = rng.uniform(0.1, 0.6)
    px = 1024 // n
    base = np.array(rng.choice([(0.35, 0.2, 0.1), (0.15, 0.25, 0.55), (0.2, 0.35, 0.75), (0.85, 0.85, 0.82),
                                (0.55, 0.45, 0.35), (0.25, 0.25, 0.25), (0.75, 0.7, 0.6),
                                (rng.random(), rng.random(), rng.random())]), np.float32)
    base *= rng.uniform(0.5, 1.2)
    grout = np.array([rng.uniform(0.3, 0.95)] * 3, np.float32) * rng.uniform(0.6, 1.1)
    brick = rng.random() < 0.3
    shade = vec([[rng.uniform(0.85, 1.15) for _ in range(n)] for _ in range(n)])
    shade = shade.repeat_interleave(px, 0).repeat_interleave(px, 1)
    row = np.arange(n * px) // px
    if brick:   # odd rows of tiles shifted by half a tile
        shade = torch.where(up(row % 2 == 1)[:, None], shade.roll(px // 2, 1), shade)
    g_noise = noise(rng.randint(0, 2**31))
    tex = vec(base)[:, None, None] * (shade * (1 + g_noise.normal(rng.uniform(0.02, 0.15), (n * px, n * px))))
    g = max(1, int(px * rng.uniform(0.01, 0.06)))
    joint = np.arange(n * px) % px < g
    if brick:
        odd = np.zeros(n * px, bool)
        for j in range(n):
            c = (j * px + px // 2) % (n * px)
            odd[c:c + g] = True
        lines = up(joint)[:, None] | up(joint & (row % 2 == 0)) | (up(row % 2 == 1)[:, None] & up(odd))
    else:
        lines = up(joint)[:, None] | up(joint)
    tex = torch.where(lines, vec(grout)[:, None, None], tex)
    return to_uint8(resize_area_up(tex.clamp(0, 1))), tile_m * n


def strip_texture(rng, noise, kinds=("wood", "metal", "stone", "tile", "dark")):
    """aug_structures.strip_texture."""
    kind = rng.choice(kinds)
    if kind == "tile":
        return procedural_tiles(rng, noise)
    g, n = noise(rng.randint(0, 2**31)), 1024
    if kind == "wood":
        base = rng.choice([(0.25, 0.4, 0.6), (0.15, 0.25, 0.4), (0.4, 0.55, 0.7), (0.1, 0.15, 0.25)])
        f = 1 + 0.15 * blur(g.normal(1, (1, n)), 3)
        f = f + 0.04 * g.normal(1, (n, n))
        size = rng.uniform(0.3, 0.6)
    elif kind == "metal":
        base = rng.choice([(0.7, 0.7, 0.72), (0.5, 0.5, 0.52), (0.35, 0.6, 0.75)])
        f = 1 + 0.6 * blur(g.normal(1, (n, n)), 40, 0.8)
        size = rng.uniform(0.15, 0.3)
    elif kind == "stone":
        base = rng.choice([(0.75, 0.75, 0.75), (0.6, 0.65, 0.7), (0.35, 0.35, 0.37), (0.85, 0.85, 0.8)])
        f = 1 + 0.08 * sum(blur(g.normal(1, (n, n)), s) * s ** 0.5 for s in (1, 4, 16))
        size = rng.uniform(0.3, 0.6)
    else:
        base = [rng.uniform(0.06, 0.2)] * 3
        f = 1 + 0.05 * g.normal(1, (n, n))
        size = 0.3
    return to_uint8(vec(base)[:, None, None] * f), size


def sample(levels, gx, gz, size_m, rng):
    """FloorTex.sample: texture colour at metric coordinates, random rotation / offset, mip level from the footprint."""
    th = rng.uniform(0, 2 * math.pi)
    s = 1024 / size_m
    a = (math.cos(th) * gx - math.sin(th) * gz) * s + rng.uniform(0, 1024)
    b = (math.sin(th) * gx + math.cos(th) * gz) * s + rng.uniform(0, 1024)
    foot = torch.maximum(torch.hypot(*torch.gradient(a)), torch.hypot(*torch.gradient(b)))
    lev = torch.log2(foot.clamp(min=1e-3)).clamp(0, LEVELS - 1)
    out = 0
    for k in range(LEVELS):
        w = (1 - (lev - k).abs()).clamp(0, 1)
        out = out + remap_wrap(levels[k], a * 2.0 ** -k, b * 2.0 ** -k) * w[..., None]
    return out


def shading(lum, mask, lo=0.15, hi=2.5):
    """Blurred luminance inside mask, relative to its median there (floor_tex / aug_structures.floor_shade)."""
    mf = mask.float()
    lb = blur(lum * mf, 4) / blur(mf, 4).clamp(min=1e-3)
    med = torch.where(mask, lb, torch.nan).nanmedian().clamp(min=1e-3)
    return (lb / med).clamp(lo, hi)[..., None]


# -------------------------------------------------------------------- floor retexturing
class FloorTexGpu(FloorTex):
    def __init__(self, tex_root, calib_path, noise=TorchNoise):
        super().__init__(tex_root, calib_path)
        self.noise = noise
        self.xt, self.yt = up(self.xn), up(self.yn)
        paths = [p for g in self.tex for p in self.tex[g]]
        self.index = {p: k for k, p in enumerate(paths)}
        self.bank = torch.stack([up(cv2.resize(cv2.imread(p), (1024, 1024), interpolation=cv2.INTER_AREA)
                                    .transpose(2, 0, 1)) for p in paths]) if paths else None

    def load(self, group, rng):
        tex = self.bank[self.index[rng.choice(self.tex[group])]]
        size = {"floor": (0.8, 3.0), "terrazzo": (0.6, 2.0), "marble": (0.8, 2.5), "stone": (1.0, 3.0),
                "concrete": (1.0, 3.0), "wood": (1.0, 3.0), "rug": (0.3, 1.2)}[group]
        return tex, rng.uniform(*size)

    def apply(self, bgr, floor, depth_mm, pitch, roll, rng, cam_h=None, rug=None):
        """FloorTex.apply. Choices that depend on the image (a floor pixel, a surface) are made on the CPU arrays."""
        m_np = (floor > 0) & (depth_mm > 0)
        if m_np.mean() < 0.05:
            return bgr
        m, mf = up(m_np), up(m_np).float()
        depth_m = up(depth_mm.astype(np.float32) / 1000)
        gx, gz = floor_coords(self.xt, self.yt, depth_m, pitch, roll)
        img = up(bgr).float() / 255
        lum = img.mean(2)
        shade = shading(lum, m)
        out = img.clone()
        tex = None
        flat = np.flatnonzero(m_np)

        def pick():
            """A random floor pixel: (row, column, gx, gz)."""
            y, x = divmod(int(flat[rng.randrange(len(flat))]), W)
            px, pz = floor_coords(float(self.xn[y, x]), float(self.yn[y, x]), depth_mm[y, x] / 1000, pitch, roll)
            return y, x, float(px), float(pz)

        if rng.random() < P_RETEX:
            if rng.random() < P_PROCEDURAL:
                tex, size = procedural_tiles(rng, self.noise)
            else:
                tex, size = self.load(rng.choice(self.floor_groups), rng)
            col = sample(pyramid(tex), gx, gz, size, rng)
            col = col * vec([rng.uniform(0.8, 1.2) for _ in range(3)]) * rng.uniform(0.5, 1.1)
            put(out, m, col * shade)
        if cam_h is not None and self.floor_groups and rng.random() < P_NEG:
            d = depth_mm.astype(np.float32) / 1000
            hgt = heights(self.xn, self.yn, d, pitch, roll, cam_h)
            ld = np.log(np.maximum(d, 1e-3))
            edge = np.zeros(ld.shape, bool)
            edge[:, 1:] |= np.abs(np.diff(ld, axis=1)) > 0.03
            edge[1:] |= np.abs(np.diff(ld, axis=0)) > 0.03
            surf = (floor == 0) & (depth_mm > 0) & ~edge
            n, lab, st, _ = cv2.connectedComponentsWithStats(surf.astype(np.uint8), connectivity=4)
            minh = np.full(n, np.inf)
            np.minimum.at(minh, lab[surf], hgt[surf])
            comps = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= NEG_MIN_PX and minh[k] < NEG_MAX_H]
            if comps:
                if tex is None:
                    tex, size = self.load(rng.choice(self.floor_groups), rng)
                col = sample(pyramid(tex), gx + gz, up(hgt), size, rng) * rng.uniform(0.5, 1.1)
                for k in rng.sample(comps, min(len(comps), rng.randint(1, 3))):
                    c = up(lab == k)
                    put(out, c, col * shading(lum, c))
        if self.tex["rug"] and rng.random() < P_RUG:
            for _ in range(rng.choice([1, 1, 2])):
                _, _, cx, cz = pick()
                th = rng.uniform(0, math.pi)
                u = math.cos(th) * (gx - cx) - math.sin(th) * (gz - cz)
                v = math.sin(th) * (gx - cx) + math.cos(th) * (gz - cz)
                hw, hl = rng.uniform(0.3, 1.0), rng.uniform(0.4, 1.4)
                inside = m & (u.abs() < hw) & (v.abs() < hl)
                if not inside.any():
                    continue
                tex, size = self.load("rug", rng)
                col = sample(pyramid(tex), gx, gz, size, rng) * rng.uniform(0.6, 1.2)
                border = inside & ((hw - u.abs() < 0.04) | (hl - v.abs() < 0.04))
                put(col, border, col * rng.uniform(0.5, 1.3))
                put(out, inside, col * shade)
                if rug is not None:
                    rug |= inside.cpu().numpy()
        if rng.random() < P_SUN:
            _, _, cx, cz = pick()
            th, shear = rng.uniform(0, math.pi), rng.uniform(-0.8, 0.8)
            u = math.cos(th) * (gx - cx) - math.sin(th) * (gz - cz)
            v = math.sin(th) * (gx - cx) + math.cos(th) * (gz - cz)
            sun = m & ((u + shear * v).abs() < rng.uniform(0.2, 0.8)) & (v.abs() < rng.uniform(0.3, 1.5))
            gain = rng.uniform(1.6, 3.5) * np.array([rng.uniform(0.8, 0.95), rng.uniform(0.9, 1.0), 1.0], np.float32)
            soft = (blur(sun.float(), rng.uniform(0.5, 2.0)) * mf)[..., None]
            out = out * (1 + (vec(gain) - 1) * soft)
        if rng.random() < P_GLARE:
            y, x, _, _ = pick()
            blob = np.zeros((H, W), np.float32)
            cv2.ellipse(blob, (x, y), (rng.randint(10, 60), rng.randint(30, 140)), rng.uniform(-30, 30), 0, 360, 1.0, -1)
            out = out + (blur(up(blob), rng.uniform(8, 25)) * mf * rng.uniform(0.3, 0.9))[..., None]
        return to_uint8(out).cpu().numpy()


# -------------------------------------------------------------------- structures
class GeomGpu:
    """aug_structures.Geom, as tensors."""
    def __init__(self, xt, yt, depth_mm, pitch, roll, cam_h):
        self.pitch, self.roll, self.cam_h = pitch, roll, cam_h
        self.gx1, self.gz1 = floor_coords(xt, yt, 1.0, pitch, roll)
        self.dh1 = heights(xt, yt, 1.0, pitch, roll, 0.0)
        self.valid = up(depth_mm > 0)
        self.depth = up(depth_mm.astype(np.float32) / 1000)
        self.gx, self.gz = self.gx1 * self.depth, self.gz1 * self.depth
        self.hgt = cam_h + self.dh1 * self.depth
        self.tf = torch.where(self.dh1 < -1e-6, -cam_h / self.dh1, 50.0).clamp(0, 50)


def slab(d, lo, hi):
    """aug_structures._slab."""
    t1, t2 = lo / d, hi / d
    par, inside = d.abs() < 1e-9, lo <= 0 <= hi
    return (torch.where(par, -torch.inf if inside else torch.inf, torch.minimum(t1, t2)),
            torch.where(par, torch.inf if inside else -torch.inf, torch.maximum(t1, t2)))


def box(geo, du, dv, uc, length, v0, v1, top):
    """StructAug.box."""
    ts = [slab(geo.dh1, -geo.cam_h, top - geo.cam_h), slab(dv, v0, v1), slab(du, uc - length / 2, uc + length / 2)]
    tin, face = torch.stack([t[0] for t in ts]).max(0)
    tout = torch.stack([t[1] for t in ts]).amin(0)
    return tin, face, (tin <= tout) & (tin > 0) & geo.valid & (tin < geo.depth * 1.005 + 0.01)


class StructAugGpu(StructAug):
    def __init__(self, cfg=None, calib_path=DEFAULT_CALIB, noise=TorchNoise):
        super().__init__(cfg, calib_path)
        c = self.cfg
        if c.p_plinth or c.p_wall_tiles or c.p_sun or c.p_specular:
            raise ValueError("--gpu-aug has no painted plinths, wall tiles, sun streaks or specular highlights")
        self.noise = noise
        self.xt, self.yt = up(self.xn), up(self.yn)

    def project(self, gx, gz, geo):
        """StructAug.project for points on the floor plane (height 0): pixel (u, v), nan behind the camera. Double
        precision: the calibration's rational distortion has large coefficients that nearly cancel."""
        p, r = math.radians(geo.pitch), math.radians(geo.roll)
        gx, gz, hp = gx.double(), gz.double(), -geo.cam_h
        z = gz * math.cos(p) - hp * math.sin(p)
        y1 = gz * math.sin(p) + hp * math.cos(p)
        x = (gx * math.cos(r) + y1 * math.sin(r)) / z
        y = -(-gx * math.sin(r) + y1 * math.cos(r)) / z      # optical frame: y down
        k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4 = np.pad(self.D.ravel(), (0, 12))[:12].tolist()
        r2 = x * x + y * y
        rad = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) + r2 * (s1 + r2 * s2)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y + r2 * (s3 + r2 * s4)
        nan = torch.where(z <= 0.05, torch.nan, 0.0)
        return xd * self.K[0, 0] + self.K[0, 2] + nan, yd * self.K[1, 1] + self.K[1, 2] + nan

    def edge(self, geo, cand, rng):
        """StructAug.edge; cand: N x 2 candidate pixels (row, column)."""
        y, x = cand[rng.randrange(len(cand))].tolist()
        cx, cz = torch.stack([geo.gx[y, x], geo.gz[y, x]]).tolist()
        th = math.radians(rng.uniform(-self.cfg.thr_angle, self.cfg.thr_angle))
        a, nrm = (math.cos(th), math.sin(th)), (-math.sin(th), math.cos(th))
        return (a[0] * cx + a[1] * cz, nrm[0] * cx + nrm[1] * cz, th,
                a[0] * geo.gx1 + a[1] * geo.gz1, nrm[0] * geo.gx1 + nrm[1] * geo.gz1)

    def candidates(self, geo, free):
        return (free & (geo.gz > self.cfg.thr_dist[0]) & (geo.gz < self.cfg.thr_dist[1])).nonzero()

    def apply(self, bgr, label, depth_mm, pitch, roll, cam_h, rng, plinth=None, plinth_src=None, doorways=None,
              rug=None):
        """StructAug.apply."""
        c, info = self.cfg, {}
        free = (depth_mm > 0) & (label != 0) & (label != UNDER)
        if free.mean() < 0.05:
            return bgr, label, info
        p_thr = c.p_threshold if doorways is None else c.p_door_threshold
        do = [rng.random() < p for p in (0.0, p_thr, c.p_level, 0.0, 0.0, 0.0)]    # same draws as the CPU version
        do_bright = c.p_bright_step > 0 and rng.random() < c.p_bright_step
        do_plinth = plinth is not None and bool(plinth.any()) and rng.random() < c.p_plinth_render
        if not (do[1] or do[2] or do_bright or do_plinth):
            return bgr, label, info
        geo = GeomGpu(self.xt, self.yt, depth_mm, pitch, roll, cam_h)
        img, lab = up(bgr).float() / 255, up(label).clone()
        if do_plinth:
            src = bgr if plinth_src is None else plinth_src
            bare = free if rug is None else free & ~rug
            info["plinth"] = self.plinth_render(img, label, geo, plinth > 0, bare, up(src).float() / 255, rng)
        free = up(free)
        if do[1]:
            info["threshold"] = self.threshold(img, lab, geo, free, rng, doorways)
        if do[2]:
            info["level"] = self.level(img, lab, geo, free, rng)
            free = free & (lab != 0)
        if do_bright:
            info["bright_step"] = self.bright_step(img, geo, free, rng, info, doorways)
        if not any(info.values()):
            return bgr, label, info
        return to_uint8(img).cpu().numpy(), lab.cpu().numpy(), info

    def floor_patch(self, img, free, geo, rng, ppm=256.0, size=0.5):
        """StructAug.floor_patch -> 3 x n x n, or None."""
        cand = (free & (geo.gz > 0.3) & (geo.gz < 1.5)).nonzero()
        if len(cand) < 100:
            return None
        for size in (size, 0.6 * size, 0.3 * size):
            n = int(size * ppm)
            off = (torch.arange(n, device=DEV, dtype=torch.float32) + 0.5) / ppm - size / 2
            for _ in range(6):
                y, x = cand[rng.randrange(len(cand))].tolist()
                px, pz = (geo.gx[y, x] + off).expand(n, n), (geo.gz[y, x] - off)[:, None].expand(n, n)
                u, v = self.project(px, pz, geo)
                ui, vi = u.round().nan_to_num(-1).long(), v.round().nan_to_num(-1).long()
                ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
                ok &= free[vi.clamp(0, H - 1), ui.clamp(0, W - 1)]
                if ok.float().mean() < 0.95:
                    continue
                patch = remap(img.permute(2, 0, 1), u.nan_to_num(-1), v.nan_to_num(-1))
                put(patch, ~ok, median(patch[ok]))
                lum = patch.mean(2)
                flat = blur(lum, n / 6) / lum.mean().clamp(min=1e-3)
                return (patch / flat.clamp(min=0.2)[..., None]).permute(2, 0, 1)
        return None

    def plinth_render(self, img, label, geo, pm_np, free_np, src, rng):
        """StructAug.plinth_render (label, pm_np, free_np: CPU arrays; the labels do not change)."""
        c = self.cfg
        if pm_np.sum() < 50:
            return None
        light = src / PLINTH_ALBEDO
        style = rng.choices(self.PLINTH_STYLES, weights=c.plinth_style)[0]
        pm, obst = up(pm_np), up(label == 0)
        hgt = geo.hgt[pm & geo.valid]
        hp = float(torch.quantile(hgt, 0.98)) if len(hgt) else 0.12
        above = np.zeros_like(pm_np)
        for k in range(2, 20, 2):
            above[:-k] |= pm_np[k:]
        above = up(above) & ~pm & obst & geo.valid
        if style == "wall" and int(above.sum()) < 30:
            style = "white"
        patch = self.floor_patch(img, up(free_np), geo, rng) if style == "tiles" else None
        if style == "tiles" and patch is None:
            style = "white"
        # StructAug._arc: coordinate along the board (m), from the floor contact of each column
        cols = np.nonzero(pm_np.any(axis=0))[0]
        rows = up(H - 1 - np.argmax(pm_np[::-1, cols], axis=0))
        ct = up(cols)
        cx, cz = geo.gx[rows, ct], geo.gz[rows, ct]
        step = torch.hypot(cx.diff(), cz.diff())
        step = torch.where(step > 0.15, rng.uniform(0, 1), step)
        s = torch.zeros(W, device=DEV)
        s[ct] = F.pad(step.cumsum(0), (1, 0)) + rng.uniform(0, 10)
        s = s.expand(H, W)
        g = self.noise(rng.randint(0, 2**31))
        if style == "tiles":
            n = patch.shape[1]
            alb = remap(patch, mirror(s * 256.0, n), mirror((hp - geo.hgt) * 256.0 + rng.uniform(0, n), n))
            lum = light.mean(2, keepdim=True)          # relative shading only: the patch is the floor as lit
            light = lum / median(lum[pm]).clamp(min=1e-3) * rng.uniform(0.6, 1.0)
        elif style == "wood":
            tex, size = strip_texture(rng, self.noise, ("wood",))
            ppm = 1024 / size
            alb = remap_wrap(tex.float() / 255, (geo.hgt + rng.uniform(0, 1)) * ppm, s * ppm)
        else:
            if style == "wall":
                colour = median(img[above]) / median(light[pm]).clamp(min=1e-3) * rng.uniform(0.85, 1.12)
            elif style == "white":
                colour = vec(np.array([rng.uniform(0.82, 0.95)] * 3) * [rng.uniform(0.96, 1.0), 1.0, rng.uniform(0.96, 1.0)])
            else:
                colour = vec(rng.choice([(0.55, 0.55, 0.55), (0.1, 0.1, 0.1), (0.15, 0.22, 0.3)]))
            alb = colour.expand(H, W, 3)
        col = alb * light * (1 + 0.02 * g.normal(1, (H, W, 1)))
        top = pm.clone()
        top[1:] &= ~pm[:-1]
        put(col, top, col * rng.uniform(1.15, 1.35))
        bottom = torch.zeros_like(pm)
        bottom[:-1] = pm[:-1] & ~obst[1:]
        put(col, bottom, col * 0.75)
        put(img, pm, col)
        joint = torch.zeros_like(pm)
        joint[:-1] = top[1:] & ~pm[:-1] & obst[:-1]
        put(img, joint, img * rng.uniform(0.6, 0.8))
        return {"h": hp, "style": style, "px": int(pm_np.sum()), "rendered": True}

    def threshold(self, img, lab, geo, free, rng, doorways=None):
        """StructAug.threshold."""
        c = self.cfg
        if doorways is not None:
            top = max(rng.uniform(*c.flush_h), 1e-3)
            width = rng.uniform(*c.thr_width)
            for seg in rng.sample(doorways, len(doorways)):
                uc, ve, th, du, dv, length = self.door_edge(geo, seg)
                if length < 0.4:
                    continue
                v0, v1 = ve - width / 2, ve + width / 2
                tin, face, hit = box(geo, du, dv, uc, length, v0, v1, top)
                if (hit & free).sum() >= 40:
                    return self._paint_strip(img, geo, free, rng, top, width, True, length, uc, th, du, dv, v0, v1,
                                             tin, face, hit, doorway=True)
            return None
        cand = self.candidates(geo, free)
        if len(cand) < 50:
            return None
        top = max(rng.uniform(*c.flush_h), 1e-3)
        width = rng.uniform(*c.thr_width)
        door = rng.random() < c.p_door
        length = rng.uniform(*c.door_len) if door else 8.0
        for _ in range(6):
            uc, ve, th, du, dv = self.edge(geo, cand, rng)
            v0, v1 = ve - width / 2, ve + width / 2
            tin, face, hit = box(geo, du, dv, uc, length, v0, v1, top)
            if (hit & free).sum() >= 40:
                return self._paint_strip(img, geo, free, rng, top, width, door, length, uc, th, du, dv, v0, v1,
                                         tin, face, hit)
        return None

    def _paint_strip(self, img, geo, free, rng, top, width, door, length, uc, th, du, dv, v0, v1, tin, face, hit,
                     doorway=False):
        """StructAug._paint_strip."""
        paint = hit & free
        t = torch.where(hit, tin, geo.tf)
        u, v, h = t * du, t * dv, geo.cam_h + t * geo.dh1
        tex, size = strip_texture(rng, self.noise)
        col = sample(pyramid(tex), torch.where(face == 2, v, u), torch.where(face == 0, v, h), size, rng)
        col = col * vec([rng.uniform(0.85, 1.15) for _ in range(3)]) * rng.uniform(0.6, 1.1)
        put(col, face == 1, col * rng.uniform(0.4, 0.75))
        put(col, face == 2, col * 0.6)
        j = 0.004
        put(col, (face == 0) & (((v - v0).abs() < j) | ((v - v1).abs() < j)), col * 0.5)
        shade = shading(img.mean(2), free)
        put(img, paint, col * shade)
        info = {"h": top, "width": width, "door": door, "th": th, "uc": uc, "v0": v0, "v1": v1, "len": length,
                "px": int(paint.sum()), "doorway": doorway}
        if not door and rng.random() < self.cfg.p_transition:
            beyond = free & ~paint & (geo.tf * dv > v1)
            if beyond.any():
                tex2, size2 = strip_texture(rng, self.noise, ("tile", "tile", "wood", "stone"))
                col2 = sample(pyramid(tex2), geo.tf * du, geo.tf * dv, size2, rng) * rng.uniform(0.5, 1.1)
                put(img, beyond, col2 * shade)
                info["transition_px"] = int(beyond.sum())
        return info

    def reproject(self, img0, lab0, geo, gx, gz, extrude_v=None, nrm=None):
        """StructAug.reproject for a whole H x W map of floor points (the caller keeps the pixels it needs)."""
        u, v = self.project(gx, gz, geo)
        inside = (u > -0.5) & (u < W - 0.5) & (v > -0.5) & (v < H - 0.5)     # false for nan
        ui = u.round().nan_to_num(0).clamp(0, W - 1).long()
        vi = v.round().nan_to_num(0).clamp(0, H - 1).long()
        sx, sz, sl = geo.gx[vi, ui], geo.gz[vi, ui], lab0[vi, ui]
        seen = inside & geo.valid[vi, ui]
        same = torch.hypot(sx - gx, sz - gz) < 0.03 + 0.03 * torch.hypot(gx, gz)
        floor = seen & (sl != 0) & (sl != UNDER) & same
        extruded = torch.zeros_like(floor)
        if extrude_v is not None:
            extruded = seen & (sl == 0) & (nrm[0] * sx + nrm[1] * sz > extrude_v)
        return (remap(img0.permute(2, 0, 1), u.nan_to_num(-1).clamp(-1, W), v.nan_to_num(-1).clamp(-1, H), "border"),
                floor, extruded)

    def level(self, img, lab, geo, free, rng):
        """StructAug.level."""
        c = self.cfg
        cand = self.candidates(geo, free)
        if len(cand) < 50:
            return None
        flat = rng.random() < c.p_level_flat
        up_ = rng.random() < c.p_level_up
        other = rng.random() < (c.p_flat_other if flat else c.p_level_other)
        dz = rng.uniform(0.002, c.flat_dz) if flat else rng.uniform(*c.level_dz)
        dz = dz if up_ else -dz
        door, length = False, 8.0
        for _ in range(8):
            uc, ve, th, du, dv = self.edge(geo, cand, rng)
            if up_:
                tin, face, region = box(geo, du, dv, uc, length, ve, ve + 30.0, dz)
                t = torch.where(region, tin, geo.tf)
            else:
                region = free & (geo.tf * dv > ve) & ((geo.tf * du - uc).abs() < length / 2)
                td = torch.where(geo.dh1 < -1e-6, (dz - geo.cam_h) / geo.dh1, 50.0)
                ud = td * du
                side = (ud - uc).abs() > length / 2
                t = torch.where(side, (uc + torch.sign(ud - uc) * length / 2) / du, td)
                face = torch.where(side, 2, 0)
            paint = region & free if flat else region & (lab != UNDER)
            if (paint & free).sum() >= 300:
                break
        else:
            return None
        nrm = (-math.sin(th), math.cos(th))
        img0, lab0 = img.clone(), lab.clone()
        u, v, h = t * du, t * dv, geo.cam_h + t * geo.dh1
        top, vert = paint & (face == 0), paint & (face != 0)
        patch = self.floor_patch(img0, free, geo, rng)
        col, okf, oke = self.reproject(img0, lab0, geo, t * geo.gx1, t * geo.gz1, None if up_ else ve,
                                       None if up_ else nrm)
        use = oke if other else oke | okf
        if (top & ~use).any():
            if other:
                tex, size = strip_texture(rng, self.noise, ("tile", "tile", "wood", "stone"))
                alt = sample(pyramid(tex), u, v, size, rng) * rng.uniform(0.5, 1.1)
            elif patch is not None:
                n = patch.shape[1]
                alt = remap(patch, mirror(u * 256.0, n), mirror(v * 256.0, n))
            else:
                alt = median(img0[free]).expand(H, W, 3)
            col = torch.where(use[..., None], col, alt)
        col = col * rng.uniform(0.85, 1.1)
        if not up_:
            col = col * (0.55 + 0.45 * ((v - ve) / 0.08).clamp(0, 1))[..., None]
        put(img, top, col)
        if patch is not None and rng.random() < 0.6:
            n = patch.shape[1]
            vcol = remap(patch, mirror(torch.where(face == 2, v, u) * 256.0, n), mirror(h * 256.0, n))
        else:
            colour = rng.choice([(0.85, 0.87, 0.88), (0.6, 0.6, 0.6), (0.2, 0.35, 0.5), (0.1, 0.1, 0.1), None])
            vcol = (median(img0[free]) if colour is None else vec(colour)).expand(H, W, 3)
        vcol = vcol * rng.uniform(0.45, 0.8)
        put(vcol, face == 2, vcol * 0.6)
        if up_:
            put(vcol, (face == 1) & (h > dz - min(0.01, 0.25 * dz)), vcol * 1.35)
        put(img, vert, vcol)
        uf, vf = geo.tf * du, geo.tf * dv
        lip = rng.uniform(0.01, 0.025) if not up_ else 0.006
        near = free & ~paint & (vf > ve - lip) & (vf <= ve) & ((uf - uc).abs() < length / 2)
        put(img, near, img * (0.6 if up_ else rng.choice([0.6, 1.35])))
        if not flat:
            lab[paint] = 0
            lab[(lab == UNDER) & (vf > ve) & ((uf - uc).abs() < length / 2)] = 0
        return {"up": up_, "dz": dz, "flat": flat, "door": door, "th": th, "uc": uc, "ve": ve, "len": length,
                "other": other, "px": int(paint.sum())}

    def bright_step(self, img, geo, free, rng, info, doorways=None):
        """StructAug.bright_step."""
        c = self.cfg
        thr, lv = info.get("threshold"), info.get("level")
        if thr:
            th, ve = thr["th"], thr["v1"]
        elif lv:
            th, ve = lv["th"], lv["ve"]
        elif doorways:
            _, ve, th, _, _, _ = self.door_edge(geo, rng.choice(doorways))
        else:
            cand = self.candidates(geo, free)
            if len(cand) < 50:
                return None
            _, ve, th, _, _ = self.edge(geo, cand, rng)
        beyond = geo.valid & (-math.sin(th) * geo.gx + math.cos(th) * geo.gz > ve)
        if (beyond & free).sum() < 300:
            return None
        soft = blur(beyond.float(), rng.uniform(*c.bright_edge_px))[..., None]
        gain = rng.uniform(*c.bright_gain)
        tint = np.array([rng.uniform(0.92, 1.08) for _ in range(3)], np.float32)
        lin = img.clamp(0, 1) ** 2.2
        put(img, soft[..., 0] > 1e-3, (lin * (1 + (vec(gain * tint) - 1) * soft)).clamp(0, 1) ** (1 / 2.2))
        return {"gain": gain, "th": th, "ve": ve, "px": int((soft > 0.5).sum())}


# -------------------------------------------------------------------- camera colour, blur and noise
def colour_aug(img, rng, noise=TorchNoise):
    """train.augment_colour."""
    img = up(img).float() / 255
    img = img * vec([rng.uniform(0.85, 1.15) for _ in range(3)])
    img = (img - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.15, 0.15)
    gray = img.mean(2, keepdim=True)
    img = gray + (img - gray) * rng.uniform(0.6, 1.3)
    img = img.clamp(0, 1) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.3:
        img = blur(img, rng.uniform(0.5, 1.5))
    if rng.random() < 0.2:
        k = rng.choice([5, 7, 9])
        kern = np.zeros((k, k), np.float32)
        kern[k // 2] = 1 / k
        kern = cv2.warpAffine(kern, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1), (k, k))
        x = F.pad(img.permute(2, 0, 1)[:, None], (k // 2,) * 4, mode="reflect")
        img = F.conv2d(x, vec(kern / max(kern.sum(), 1e-6))[None, None])[:, 0].permute(1, 2, 0)
    g = noise(rng.randint(0, 2**31))
    return to_uint8(img + g.normal(rng.uniform(0, 0.03), img.shape)).cpu().numpy()
