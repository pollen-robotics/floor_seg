"""List the views of a render set whose plinths float: boards standing where the house has no wall (seen in thor_v4, probably
ProcTHOR's undrawn walls between open-plan rooms). Found from the depth: a plinth stands 1 cm in front of its wall, so right
above its top edge the render must be a wall at about the same distance (or something nearer); there it is a floor or objects
much farther away.

    python scripts/floating_plinths.py data/synth/thor_v4 > floor_seg/assets/thor_v4_floating_plinths.txt

One line per view, <set>/<view>, as train.py --exclude reads them.
"""
import glob
import os
import sys

import cv2
import numpy as np

MIN_SHARE, MIN_COLS = 0.02, 8    # floating columns: share of the plinth's columns, and how many (of 640)
JUMP = 0.10, 0.10                # how much farther counts: m + share of the distance (a grazing wall is a few cm farther)


def floating_columns(plinth, depth_mm):
    """(floating, all) columns of a plinth mask, judged 2 to 4 px above the board's top edge."""
    cols = np.nonzero(plinth.any(axis=0))[0]
    top = plinth[:, cols].argmax(axis=0)
    cols, top = cols[top >= 4], top[top >= 4]
    z = depth_mm.astype(np.float32) / 1000
    z0 = z[top, cols]
    far = np.all([z[top - k, cols] > z0 * (1 + JUMP[1]) + JUMP[0] for k in (2, 3, 4)], axis=0)
    return int(far.sum()), len(cols)


def main():
    root = sys.argv[1].rstrip("/")
    for p in sorted(glob.glob(os.path.join(root, "*_plinth.png"))):
        pl = cv2.imread(p, 0) > 0
        if not pl.any():
            continue
        far, n = floating_columns(pl, cv2.imread(p.replace("_plinth.png", "_depth.png"), cv2.IMREAD_UNCHANGED))
        if far >= MIN_COLS and far > MIN_SHARE * n:
            print(f"{os.path.basename(root)}/{os.path.basename(p)[:-len('_plinth.png')]}")


if __name__ == "__main__":
    main()
