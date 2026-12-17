#!/usr/bin/env bash
# Can v12 (v10c without the painted steps) stop calling plinths made of the floor's tiles floor? Two 10-epoch trainings,
# v12's data and augmentations, with half of thor_v4's plinths in the floor's own tiles instead of a tenth (about 11 %
# of the training views instead of 1 %), and without the thor_v4 views where a plinth stands with no wall behind it
# (911 of 8847, scripts/floating_plinths.py):
#
#   tiles_s0    seed 0      compare with base_v12.sh's ref_s0
#   tiles_s1    seed 1      compare with base_v12.sh's ref_s1
#
# A gain counts only if it is larger than the difference between the two reference runs.
# Runs already finished (floor.onnx exists) are skipped. Needs a CUDA GPU (--gpu-aug).
#
#   THOR=<folder of thor_v1, thor_v4> INFINIGEN=<folder of infinigen_v1..v3> TEX=<ambientcg> scripts/plinth_v12.sh
set -euo pipefail
cd "$(dirname "$0")/.."

THOR=${THOR:-data/synth}
INFINIGEN=${INFINIGEN:-data/synth}
TEX=${TEX:-data/textures/ambientcg}
OUT=${OUT:-models/plinth_v12}
EPOCHS=${EPOCHS:-10}

for d in "$THOR/thor_v1" "$THOR/thor_v4" "$INFINIGEN"/infinigen_v{1,2,3} "$TEX"; do
    [ -d "$d" ] || { echo "missing folder: $d"; exit 1; }
done

for seed in 0 1; do
    out=$OUT/tiles_s$seed
    if [ -f "$out/floor.onnx" ]; then echo "== $out: done, skipped"; continue; fi
    mkdir -p "$out"
    echo "== $out"
    uv run python -m floor_seg.train \
        --data "$THOR/thor_v1" "$THOR/thor_v4" "$INFINIGEN/infinigen_v1" "$INFINIGEN/infinigen_v2" "$INFINIGEN/infinigen_v3" \
        --repeat 1 1 4 2 2 --aug-p-level 0 --aug-p-bright-step 0.3 --kinds floor --under --aug-structures --tex "$TEX" \
        --aug-plinth-tiles 0.5 --exclude floor_seg/assets/thor_v4_floating_plinths.txt \
        --epochs "$EPOCHS" --gpu-aug --seed "$seed" --out "$out" 2>&1 | tee "$out/train.log"
done

tar czf "$OUT.tgz" "$OUT"/*/floor.onnx "$OUT"/*/metrics.jsonl "$OUT"/*/train.log
echo "all done: $OUT.tgz"
