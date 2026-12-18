"""floor_seg.infinigen_labels (the Blender-free parts of the Infinigen generator): camera conventions match the
thor sets', labels by the height rule + object identity, lens remap, room choice, stats format."""
import json
import math
import random

import numpy as np
import pytest
from floor_seg import DEFAULT_CALIB
from floor_seg import infinigen_labels as L
from floor_seg.floor_tex import floor_coords, heights, lens_rays


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 15, 0), (37, 22, -2.5), (-120, 5, 3)])
def test_camera_axes_match_the_floor_tex_conventions(yaw, pitch, roll):
    """World height and forward distance of a camera ray agree with floor_tex.heights / floor_coords, so the stored
    pitch / roll / h drive the training-time floor retexturing exactly as for the thor sets."""
    rng = np.random.default_rng(0)
    xn, yn, d, h = rng.uniform(-1, 1, 50), rng.uniform(-0.6, 0.6, 50), rng.uniform(0.5, 4, 50), 0.31
    v = np.stack([xn * d, -yn * d, d], -1)  # camera frame: x right, y up, z forward
    w = v @ L.camera_axes(yaw, pitch, roll).T
    assert np.allclose(h + w[:, 2], heights(xn, yn, d, pitch, roll, h), atol=1e-9)
    gx, gz = floor_coords(xn, yn, d, pitch, roll)
    fwd = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    right = np.array([math.sin(math.radians(yaw)), -math.cos(math.radians(yaw))])
    assert np.allclose(w[:, :2] @ fwd, gz, atol=1e-9) and np.allclose(w[:, :2] @ right, gx, atol=1e-9)


def test_blender_rotation_is_a_rotation_looking_forward():
    axes = L.camera_axes(30, 18, 2)
    R = L.blender_rotation(axes)
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R @ np.array([0, 0, -1.0]), axes[:, 2])  # a Blender camera looks down its local -z
    assert axes[2, 2] < 0  # pitched down: the optical axis points below the horizon


def test_labels_height_rule_with_rugs_and_flat_objects():
    floor_z, cam = -0.005, np.array([1.0, 2.0, 0.3])
    axes = L.camera_axes(0, 20, 0)
    pts = {  # (world z, object index) -> expected floor
        "floor": (floor_z + 0.002, L.IDX_FLOOR, True),
        "floor_too_high": (floor_z + 0.03, L.IDX_FLOOR, False),     # e.g. a bump in a floor mesh: height rule
        "rug_top": (floor_z + 0.018, L.IDX_RUG, True),             # 1-2 cm thick rugs are floor by rule
        "rug_far_above": (floor_z + 0.2, L.IDX_RUG, False),
        "cable": (floor_z + 0.006, L.IDX_FLAT, True),
        "object_on_floor": (floor_z + 0.005, L.IDX_OTHER, False),   # bottom of a box / plinth: not floor
        "wall": (floor_z + 1.0, L.IDX_OTHER, False),
    }
    pos = np.array([[[2.0, 2.0, z] for z, _, _ in pts.values()]])
    idx = np.array([[i for _, i, _ in pts.values()]], np.float32)
    pos = np.concatenate([pos, np.zeros((1, 1, 3))], 1)            # + one pixel that hit nothing
    idx = np.concatenate([idx, np.array([[L.IDX_FLOOR]], np.float32)], 1)
    floor, depth = L.labels_from_passes(pos, idx, cam, axes, floor_z)
    assert floor[0].tolist() == [e for _, _, e in pts.values()] + [False]
    p = np.array([2.0, 2.0, floor_z + 0.002])
    assert depth[0, 0] == pytest.approx((p - cam) @ axes[:, 2]) and depth[0, -1] == 0


def test_lens_maps_match_thor_render_and_rays_match_floor_tex():
    pytest.importorskip("cv2")
    from floor_seg.thor_render import lens_maps as thor_maps
    mx, my, wr, hr, f = L.lens_maps(DEFAULT_CALIB, pixel_center=0.0)
    tx, ty, twr, thr, tf, _ = thor_maps(DEFAULT_CALIB)
    assert (wr, hr) == (twr, thr) and f == pytest.approx(tf)
    assert np.allclose(mx, tx, atol=1e-4) and np.allclose(my, ty, atol=1e-4)
    # Blender pixel centres: the render pixel sampled for each output pixel looks along that pixel's lens ray
    mx, my, wr, hr, f = L.lens_maps(DEFAULT_CALIB)
    xn, yn = lens_rays(DEFAULT_CALIB)
    assert np.allclose((mx + 0.5 - wr / 2) / f, xn, atol=1e-5) and np.allclose((my + 0.5 - hr / 2) / f, yn, atol=1e-5)
    d = L.pinhole_dirs(wr, hr, f)
    assert d.shape == (hr, wr, 3) and np.allclose(d[0, 0, :2], [(0.5 - wr / 2) / f, -(0.5 - hr / 2) / f])


def test_fisheye_lens_maps_microduck():
    """The MicroDuck lens (fisheye model): every output pixel maps to a render ray that projects back onto it
    through the same model, the maps are monotonic (no fold at the edges, unlike the radtan solve it was refit
    from) and the view is about 113 deg wide."""
    cv2 = pytest.importorskip("cv2")
    import os
    calib = os.path.join(os.path.dirname(DEFAULT_CALIB), "microduck_camera.json")
    mx, my, wr, hr, f = L.lens_maps(calib, pixel_center=0.0)
    cal = json.load(open(calib))
    K = np.array(cal["K"]) * np.array([[L.W / 1280], [L.H / 720], [1]])
    xn = np.stack([(mx - wr / 2) / f, (my - hr / 2) / f], -1).reshape(-1, 1, 2).astype(np.float64)
    back = cv2.fisheye.distortPoints(xn, K, np.array(cal["D"]).reshape(4, 1)).reshape(L.H, L.W, 2)
    uu, vv = np.meshgrid(np.arange(L.W), np.arange(L.H))
    assert np.abs(back[..., 0] - uu).max() < 0.05 and np.abs(back[..., 1] - vv).max() < 0.05
    assert (np.diff(mx, axis=1) > 0).all() and (np.diff(my, axis=0) > 0).all()
    hfov = math.degrees(math.atan(-(mx[180, 0] - wr / 2) / f) + math.atan((mx[180, -1] - wr / 2) / f))
    assert 108 < hfov < 118


def test_finish_output_format():
    maps = L.lens_maps(DEFAULT_CALIB)
    wr, hr = maps[2], maps[3]
    rgb_r = np.full((hr, wr, 3), 100, np.uint8)
    floor_r = np.zeros((hr, wr), bool)
    floor_r[hr // 2:] = True
    rgb, floor, depth, under = L.finish(rgb_r, floor_r, np.full((hr, wr), 1.234), maps, under_r=floor_r)
    assert under.dtype == np.uint8 and (under == floor).all()
    assert L.finish(rgb_r, floor_r, np.full((hr, wr), 1.0), maps)[3] is None
    assert rgb.shape == (L.H, L.W, 3) and floor.dtype == np.uint8 and set(np.unique(floor)) <= {0, 255}
    assert depth.dtype == np.uint16 and depth[L.H // 2, L.W // 2] == 1234
    assert floor[-1].all() and not floor[0].any()


def room_heights():
    """A 3 x 2 m room raster (2 cm cells): open floor (clear), a bed (underside 0.2 m), a slatted shelf (0.3 m slats
    4 cm apart), a box standing on the floor (contact), and a 30 x 30 cm free pocket enclosed by a ring of chair
    stretchers (0.1 m). Returns (bounds, heights, cell xy)."""
    bounds = (0.0, 0.0, 3.0, 2.0)
    xs, ys = L.raster_xy(*bounds)
    h = np.full(xs.shape, L.CLEAR_H, np.float32)
    h[(xs > 0.2) & (xs < 1.0) & (ys > 0.2) & (ys < 1.6)] = 0.2                       # bed
    slats = (xs > 1.4) & (xs < 2.0) & (ys > 1.4) & (ys < 1.9)
    h[slats & ((np.round(ys / 0.02) % 4) < 2)] = 0.3                                   # 4 cm slats, 4 cm gaps
    h[(xs > 1.2) & (xs < 1.5) & (ys > 0.2) & (ys < 0.5)] = 0.0                         # box on the floor
    ring = (xs > 2.2) & (xs < 2.7) & (ys > 0.2) & (ys < 0.7)
    inner = (xs > 2.3) & (xs < 2.6) & (ys > 0.3) & (ys < 0.6)
    h[ring & ~inner] = 0.1                                                             # stretchers around a pocket
    return bounds, h, xs, ys


def test_underside_map_thor_rules():
    bounds, h, xs, ys = room_heights()
    um = L.underside_map(*bounds, h)
    at = lambda x, y: bool(um.lookup(np.array([x]), np.array([y]))[0])  # noqa: E731
    assert at(0.6, 0.9)                     # under the bed
    assert not at(2.0, 1.0) and not at(0.1, 0.1)   # open floor
    assert at(1.7, 1.65) and at(1.7, 1.63)  # slats and the 4 cm gaps between them (closed)
    assert not at(1.35, 0.35)               # box standing on the floor: contact, not under
    assert at(2.45, 0.45)                   # free pocket enclosed by stretchers (< 0.25 m^2): unreachable, under
    with pytest.raises(ValueError):
        L.underside_map(*bounds, h[:-1])


def test_under_mask_is_a_subset_of_floor():
    bounds, h, _, _ = room_heights()
    um = L.underside_map(*bounds, h)
    pos = np.array([[[0.6, 0.9, 0.0], [0.6, 0.9, 0.0], [2.0, 1.0, 0.0], [5.0, 5.0, 0.0]]])  # last: outside the room
    floor = np.array([[True, False, True, True]])
    assert L.under_mask(pos, floor, um).tolist() == [[True, False, False, False]]


def test_heavy_under_views_capped_per_room():
    assert L.keep_view(0.2, 5, 5)                                       # not heavy: always kept
    assert L.keep_view(0.9, 0, 5) and L.keep_view(0.9, 1, 5) and not L.keep_view(0.9, 2, 5)  # ceil(5 / 3) = 2
    assert L.keep_view(0.9, 0, 3) and not L.keep_view(0.9, 1, 3)


def test_fisheye_polynomial_cannot_match_our_lens():
    """Why the generator renders a pinhole and remaps: the radial polynomial is centred, our principal point is
    not (~16 px at 640x360)."""
    k, rms, worst = L.fit_fisheye_poly(DEFAULT_CALIB)
    assert len(k) == 5 and rms > 1.0 and worst > rms


def test_room_types_and_seeds_are_deterministic():
    a = [L.room_type(L.new_rng(0, r)) for r in range(300)]
    assert a == [L.room_type(L.new_rng(0, r)) for r in range(300)]
    assert set(a) == {"livingroom", "bedroom", "kitchen", "diningroom", "bathroom", "house"}
    assert a.count("livingroom") > a.count("diningroom") and 0.08 < a.count("house") / len(a) < 0.2
    assert L.room_type(random.Random(1), {"house": 1.0}) == "house"
    name, rgb = L.wall_paint(random.Random(3))
    assert name in {n for n, _, _ in L.WALL_PALETTE} and all(0 <= c <= 1 for c in rgb)


def test_floor_kind_from_node_groups():
    assert L.floor_kind(["_carpet_cell_randomizer", "carpet_weaver"]) == "carpet"
    assert L.floor_kind(["wood_planks", "coord_warp"]) == "wood"
    assert L.floor_kind(["brick_concrete"]) == "concrete"
    assert L.floor_kind(["tile_indoor_ground", "concrete_layer"]) == "tiles"
    assert L.floor_kind([]) == "other"
    # smoke test 2026-11-22: Infinigen tile floors without 'tile' in their node groups
    assert L.floor_kind(["brick_concrete", "ceramic", "hexagon"]) == "tiles"
    assert L.floor_kind(["brick_concrete", "spanish_bound"]) == "tiles"
    assert L.floor_kind(["brick_cutter", "wood_grain_generator", "wood_planks_grain_colors", "wood_shader"]) == "wood"
    assert L.floor_kind(["wood_shader", "herringbone"]) == "wood"


def test_reject_carpet_in_wet_rooms_and_concrete_mostly():
    assert L.p_reject("carpet", "bathroom") == 1.0
    assert L.p_reject("carpet", "kitchen") == 1.0
    assert L.p_reject("carpet", "bedroom") == L.P_REJECT_CARPET
    assert L.p_reject("concrete", "livingroom") == L.P_REJECT_CONCRETE
    assert L.p_reject("wood", "bathroom") == 0.0
    assert L.p_reject("tiles", "livingroom") == 0.0


def test_floor_plan_replaces_instead_of_rejecting_and_makes_a_third_tiles():
    rng = random.Random(0)
    assert all(L.floor_plan(k, "bathroom", rng) == "keep" for k in ("tiles", "other") for _ in range(50))
    # carpet never stays in wet rooms; replaced by tiles mostly there
    plans = [L.floor_plan("carpet", "bathroom", rng) for _ in range(2000)]
    assert "keep" not in plans and 0.75 < plans.count("tiles") / 2000 < 0.85
    # concrete kept as often as before (1 - P_REJECT_CONCRETE), never rejected
    plans = [L.floor_plan("concrete", "bedroom", rng) for _ in range(4000)]
    assert abs(plans.count("keep") / 4000 - (1 - L.P_REJECT_CONCRETE)) < 0.02 and set(plans) <= {"keep", "tiles", "wood"}
    # wood: tiles or kept
    assert {L.floor_plan("wood", "kitchen", rng) for _ in range(200)} == {"keep", "tiles"}
    # rooms drawn as the generator does, with the pilot's floor families (wood 86 %, concrete 8 %, carpet 6 % after
    # the old rejection; before it about wood 60 %, concrete 25 %, carpet 15 %): about a third tiles
    n, tiles = 0, 0
    for r in range(6000):
        rt = L.room_type(L.new_rng(0, r))
        fk = L.weighted(rng, [("wood", 0.6), ("concrete", 0.25), ("carpet", 0.15)])
        n, tiles = n + 1, tiles + (L.floor_plan(fk, rt, rng) == "tiles")
    assert 0.28 < tiles / n < 0.45


def test_floor_look():
    rng = random.Random(1)
    looks = [L.floor_look("tiles", rng) for _ in range(1000)]
    groups = [g for g, _, _, _ in looks]
    assert set(groups) == {g for g, _ in L.TILE_LOOKS} and groups.count("floor") > groups.count("procedural")
    assert all((s is None) == (g == "procedural") for g, s, _, _ in looks)
    assert all(0.05 <= r <= 0.45 and rot in (0.0, 90.0, 45.0) for _, _, r, rot in looks)
    g, s, r, rot = L.floor_look("wood", rng)
    assert g == "wood" and 1.0 <= s <= 3.0 and rot in (0.0, 90.0)


def test_stats_line_is_what_train_reads():
    s = json.loads(L.stats_line("r00012_3", 12, "bedroom", 99, (1, 2, 30, 0.3, 15, -1), 0.4, {"cables": 1}))
    assert s["name"] == "r00012_3" and s["house"] == 12 and s["kind"] == "floor"
    assert (s["pitch"], s["roll"], s["h"]) == (15, -1, 0.3) and s["cables"] == 1


def test_base_candidates_are_floor_standing_furniture():
    cab = (0, 0.6, 0, 2.4, 0.0, 0.9)
    # names as Infinigen writes them (smoke test log)
    assert L.base_candidate("alias_5", cab, 0.0)
    assert L.base_candidate("sofa", (0, 2, 0, 0.9, 0.01, 0.8), 0.0)
    assert L.base_candidate("storage_cell_shelf.005", (0, 0.4, 0, 1.2, 0, 1.8), 0.0)
    assert not L.base_candidate("chair_office", (0, 0.5, 0, 0.5, 0, 0.9), 0.0)   # legs are its look
    assert not L.base_candidate("table_dining_circular", (0, 1, 0, 1, 0, 0.75), 0.0)
    assert not L.base_candidate("room_walls", (0, 4, 0, 4, 0, 2.6), 0.0)
    assert not L.base_candidate("skirting", (0, 4, 0, 4, 0, 0.3), 0.0)
    assert not L.base_candidate("alias", (0, 0.6, 0, 1, 1.4, 2.2), 0.0)   # wall unit: not on the floor
    assert not L.base_candidate("bed", (0, 0.1, 0, 2, 0, 0.5), 0.0)   # too thin


def test_base_boards_close_around_a_rotated_footprint():
    # a 2 x 1 m footprint rotated 30 deg, centred at (1, 2)
    a = math.radians(30)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c0 = np.array([1.0, 2.0])
    corners = [c0 - u - 0.5 * v, c0 - u + 0.5 * v, c0 + u + 0.5 * v, c0 + u - 0.5 * v]
    boards = L.base_boards(corners, 0.02, 0.01)
    assert sorted(round(b[3], 3) for b in boards) == [1.02, 1.02, 2.02, 2.02]   # sides grown 1 cm at each end
    for cx, cy, yaw, length, thick in boards:
        d = np.array([cx, cy]) - c0
        # outer face 1 cm beyond the side, so the centre (half of 2 cm inward from it) lies on the side
        assert min(abs(abs(d @ u) - 1.0), abs(abs(d @ v) - 0.5)) < 1e-9
        w = np.array([math.cos(yaw), math.sin(yaw)])
        assert abs(abs(w @ u) - 1) < 1e-9 or abs(abs(w @ v) - 1) < 1e-9   # along a side
    # recessed 5 cm: outer faces 5 cm inside, sides shrunk 5 cm at each end
    boards = L.base_boards(corners, 0.02, -0.05)
    assert sorted(round(b[3], 3) for b in boards) == [0.9, 0.9, 1.9, 1.9]
    for cx, cy, _, _, _ in boards:
        d = np.array([cx, cy]) - c0
        assert min(abs(abs(d @ u) - 0.94), abs(abs(d @ v) - 0.44)) < 1e-9


def test_obstacles_stand_above_the_floor_tolerance():
    rng = random.Random(3)
    specs = [L.obstacle_spec(rng) for _ in range(500)]
    assert {s[0] for s in specs} == {"box", "cylinder", "slab", "blob"}
    assert all(s[1][2] >= 0.02 > L.FLOOR_TOL and all(0 <= c <= 1 for c in s[3]) for s in specs)
