---
license: cc-by-4.0
pretty_name: floor-synth, synthetic indoor floor segmentation from a low camera
task_categories:
  - image-segmentation
tags:
  - robotics
  - floor-segmentation
  - indoor-navigation
  - synthetic
  - depth
  - procthor
  - ai2thor
  - infinigen
  - webdataset
size_categories:
  - 10K<n<100K
configs:
  - config_name: infinigen_v2
    default: true
    data_files:
      - {split: train, path: infinigen_v2/train-*.tar}
      - {split: validation, path: infinigen_v2/validation-*.tar}
  - config_name: infinigen_v1
    data_files:
      - {split: train, path: infinigen_v1/train-*.tar}
      - {split: validation, path: infinigen_v1/validation-*.tar}
  - config_name: infinigen_v3
    data_files:
      - {split: train, path: infinigen_v3/train-*.tar}
      - {split: validation, path: infinigen_v3/validation-*.tar}
  - config_name: infinigen_v4
    data_files:
      - {split: train, path: infinigen_v4/train-*.tar}
      - {split: validation, path: infinigen_v4/validation-*.tar}
  - config_name: thor_v1
    data_files:
      - {split: train, path: thor_v1/train-*.tar}
      - {split: validation, path: thor_v1/validation-*.tar}
  - config_name: thor_v4
    data_files:
      - {split: train, path: thor_v4/train-*.tar}
      - {split: validation, path: thor_v4/validation-*.tar}
  - config_name: thor_v4_table
    data_files:
      - {split: train, path: thor_v4/table-train-*.tar}
      - {split: validation, path: thor_v4/table-validation-*.tar}
---

# floor-synth: synthetic indoor floor segmentation from a low camera

34,834 rendered views of furnished homes, seen by a small robot with its camera 0.25-0.55 m above the floor. Each view
has a pixel-exact **floor** mask and metric **depth**, and most have an **under** mask (floor with something low above
it). Made by Pollen Robotics to train [pollen-robotics/floor_seg](https://huggingface.co/pollen-robotics/floor_seg),
which tells a robot where it can drive.

Every image is rendered: there are no photos of real homes or people.

## Sets

Each set is one folder and one config. Sets are never modified once published; new ones are added next to them, and
releases are tagged.

| Set | Views | Scenes | Train / validation | Made with | What it adds |
|---|---|---|---|---|---|
| `thor_v1` | 9,929 | 1,996 | 9,011 / 918 | ProcTHOR | cluttered houses; no `under` mask |
| `thor_v4` | 9,743 | 1,979 | 8,847 / 896 | ProcTHOR | skirting boards along the walls, `under`, `plinth` and `above` |
| `thor_v4_table` | 1,453 | same houses | 1,322 / 131 | ProcTHOR | the robot stands on a table: its top is floor, the room floor is not |
| `infinigen_v1` | 805 | 163 | 720 / 85 | Infinigen | first photoreal rooms |
| `infinigen_v2` | 4,982 | 998 | 4,482 / 500 | Infinigen | many more floors (tiles, terrazzo, stone, wood, carpet), some whole houses |
| `infinigen_v3` | 5,000 | 1,000 | 4,500 / 500 | Infinigen | views through doorways, different flooring on each side, often a brighter far room |
| `infinigen_v4` | 2,922 | 593 | 2,623 / 299 | Infinigen | varied skirting boards, furniture with solid bases, small obstacles |

**Split:** by scene. A scene whose number (`house`) ends in 0 is validation, so no validation room is seen in training.
`thor_v1` and `thor_v4` use the same ProcTHOR houses with the same split.

**Released model:** `floor_seg` v10c was trained on `thor_v1`, `thor_v4` (without the table views), `infinigen_v1`,
`infinigen_v2` and `infinigen_v3`, repeated 1, 1, 4, 2 and 2 times per epoch. `infinigen_v4` came later.

## Use

```python
from datasets import load_dataset
ds = load_dataset("pollen-robotics/floor-synth", "infinigen_v3", split="validation")
ex = ds[0]   # ex["jpg"], ex["floor.png"], ex["under.png"], ex["depth.png"]: PIL images; ex["json"]: the view's fields
```

Add `streaming=True` to read without downloading everything. The files are ordinary tars in
[WebDataset](https://github.com/webdataset/webdataset) layout. To download one set only:

```bash
hf download pollen-robotics/floor-synth --repo-type dataset --include "infinigen_v3/*" --local-dir floor-synth
```

To train with the [floor_seg](https://github.com/pollen-robotics/floor_seg) code, restore the folder it reads:

```bash
python scripts/pack_synth.py unpack floor-synth/infinigen_v3 --out data/synth/infinigen_v3
```

## Files of a view

All images are 640 x 360.

| File | Type | Meaning |
|---|---|---|
| `<name>.jpg` | RGB | the view, with the distortion of the real lens |
| `<name>.floor.png` | 8-bit | 255 = floor, 0 = not floor |
| `<name>.under.png` | 8-bit | 255 = floor with something lower than 0.45 m above it, e.g. under a bed (a subset of floor). Not in `thor_v1`; all 0 in the table views |
| `<name>.depth.png` | 16-bit | depth along the optical axis in mm (not the ray length), 0 = no value |
| `<name>.plinth.png` | 8-bit | 255 = skirting board. `thor_v4` only |
| `<name>.above.png` | 16-bit | on floor pixels, height in mm of the lowest surface above; 65535 = unknown. `thor_v4` floor views only |
| `<name>.json` | JSON | the view's simple fields; a field that does not apply to a view is empty or 0 |

Next to the tars, `stats.jsonl` has every field of every view, and `camera.json` the lens calibration.

| Main fields | Meaning |
|---|---|
| `name`, `house`, `kind` | view name, scene number, `floor` or `table` (`thor_v1` has no `kind`: all floor views) |
| `h`, `pitch`, `roll`, `yaw` | camera height above the floor (m), then angles (deg); positive pitch looks down |
| `floor_frac`, `under_frac` | share of the image that is floor; share of that floor that is under |
| `agree` | ProcTHOR: agreement (IoU) of the two floor tests below, at least 0.85 |
| `doorways` | `thor_v4`, in `stats.jsonl` only: door floor segments near the camera, in its heading frame (m) |
| `room_type`, `floor_material`, `wall_paint`, `cables`, `thresholds` | Infinigen: what is in the room |
| `near_floor`, `far_floor`, `far_gain` | `infinigen_v3` views through a doorway: flooring on each side, extra light in the far room (0 = none) |
| `furniture_bases`, `obstacles`, `skirt_look` | `infinigen_v4`: boards and obstacles added, skirting board style |

**Camera:** `camera.json` is the calibration of one Reachy Mini head camera (1280 x 720, OpenCV rational model; halve K
at 640 x 360), about 76 x 48 degrees. With depth, pitch and roll it puts every pixel back in 3D.

## Labels

**Floor** is what a small wheeled robot can drive on: surfaces level with the floor it stands on. Rugs, cables and
door thresholds are floor. Walls, skirting boards, furniture and objects are not.

- **ProcTHOR sets:** the pixel's 3D point is within 1 cm of the floor, and it belongs to a room floor in the instance
  segmentation (this removes what is seen through glass).
- **Infinigen sets:** the point is within 1.5 cm of the floor, and it belongs to the floor or to something flat lying on
  it. Rugs count as floor although they are 1-2 cm thick.

**Under** is measured from the scene geometry, not from object boxes. It is a separate mask: the floor mask keeps those
pixels.

## How it was made

- **ProcTHOR sets:** ProcTHOR-10K houses in AI2-THOR 5.0. Extra objects are dropped on the free floor, and materials and
  lights are randomised. Camera 0.25-0.55 m high, pitch -5 to 29 degrees, roll within 3 degrees.
- **Infinigen sets:** Infinigen Indoors 2.0 rooms rendered with Blender Cycles. Most walls are repainted in ordinary
  colours; from `infinigen_v2` on, many floors use ambientCG textures. Camera 0.25-0.40 m high, pitch 5 to 25 degrees,
  roll within 3 degrees.

Views with little floor, or mostly facing a wall, are dropped. No noise, blur or colour change is baked in: we add them
while training, with new floor textures for variety. The code is in
[floor_seg](https://github.com/pollen-robotics/floor_seg) (`floor_seg/thor_render.py`, `scripts/infinigen_gen.py`).

## Limitations

- **One lens and a narrow range of poses.** A model trained on this alone may do worse with a wider lens, or a camera
  that looks straight ahead or rolls more.
- **Synthetic only.** Check on real images before trusting a robot with it.
- **ProcTHOR floors are all wood**, so plan on retexturing them. There are no rugs, cables or thresholds there.
- **In `thor_v1`, some added objects float or sink into the floor.**
- **No stairs, people or pets.** Do not rely on this data to detect drops.
- Some Infinigen views are very dark, and some materials are unusual for a home.

## License and credits

**The dataset is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).** You may use, change and share
it, including commercially, if you credit Pollen Robotics, link to the license and say what you changed.

This covers what Pollen Robotics made: the rendered images, the masks, the depth maps and the metadata, in all the sets.
The tools and assets used to make them are not included here and keep their own licenses:

| Source | Used in | Its license | What we used it for |
|---|---|---|---|
| [AI2-THOR](https://github.com/allenai/ai2thor), Allen Institute for AI | `thor_*` | Apache-2.0 | simulator, 3D objects and materials |
| [ProcTHOR-10K](https://github.com/allenai/procthor-10k), Allen Institute for AI | `thor_*` | Apache-2.0 | house layouts |
| [Infinigen](https://github.com/princeton-vl/infinigen), Princeton Vision & Learning Lab | `infinigen_*` | BSD-3-Clause | procedural rooms and furniture |
| [ambientCG](https://ambientcg.com) | `infinigen_v2` and later | CC0 1.0 | photo textures on floors and some objects |

**What these licenses do not say:** the AI2-THOR, ProcTHOR and Infinigen licenses do not mention images rendered with
them, and the AI2-THOR license does not name its 3D objects separately. We found no term that forbids publishing such
images. If this matters for your use, check the sources yourself. This is our understanding, not legal advice.

The code that made and packs this dataset is in [floor_seg](https://github.com/pollen-robotics/floor_seg), under
Apache-2.0.

Please also cite the projects this dataset is built on:

- Kolve et al., "AI2-THOR: An Interactive 3D Environment for Visual AI", 2017.
- Deitke et al., "ProcTHOR: Large-Scale Embodied AI Using Procedural Generation", NeurIPS 2022.
- Raistrick et al., "Infinigen Indoors: Photorealistic Indoor Scenes using Procedural Generation", CVPR 2024.
