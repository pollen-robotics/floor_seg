#!/usr/bin/env bash
# Can v12 (v10c without the painted steps) mark less false floor at the base of objects? Four 10-epoch trainings, one
# after the other, v12's data and augmentations:
#
#   run         obstacle pixels just above the floor   seed
#   ref_s0      weight 1 (v12's loss)                  0
#   base_s0     weight 3                               0
#   ref_s1      weight 1                               1
#   base_s1     weight 3                               1
#
# Two seeds: a gain counts only if it is larger than the difference between two identical runs. Every run also saves
# its averaged weights (--ema, floor_ema.onnx), so averaging is compared inside each run, at no extra training.
# Compare at equal false floor, not at equal threshold: the weight also makes the model more careful everywhere.
#
# Runs already finished (floor_ema.onnx exists) are skipped. Needs a CUDA GPU (--gpu-aug).
#
#   THOR=<folder of thor_v1, thor_v4> INFINIGEN=<folder of infinigen_v1..v3> TEX=<ambientcg> scripts/base_v12.sh
set -euo pipefail
cd "$(dirname "$0")/.."

THOR=${THOR:-data/synth}
INFINIGEN=${INFINIGEN:-data/synth}
TEX=${TEX:-data/textures/ambientcg}
OUT=${OUT:-models/base_v12}
EPOCHS=${EPOCHS:-10}

for d in "$THOR/thor_v1" "$THOR/thor_v4" "$INFINIGEN"/infinigen_v{1,2,3} "$TEX"; do
    [ -d "$d" ] || { echo "missing folder: $d"; exit 1; }
done

run() {  # name, then the options that differ
    local out=$OUT/$1; shift
    if [ -f "$out/floor_ema.onnx" ]; then echo "== $out: done, skipped"; return; fi
    mkdir -p "$out"
    echo "== $out: $*"
    uv run python -m floor_seg.train \
        --data "$THOR/thor_v1" "$THOR/thor_v4" "$INFINIGEN/infinigen_v1" "$INFINIGEN/infinigen_v2" "$INFINIGEN/infinigen_v3" \
        --repeat 1 1 4 2 2 --aug-p-level 0 --aug-p-bright-step 0.3 --kinds floor --under --aug-structures --tex "$TEX" \
        --epochs "$EPOCHS" --gpu-aug --ema 0.999 --out "$out" "$@" 2>&1 | tee "$out/train.log"
}

run ref_s0  --seed 0
run base_s0 --seed 0 --w-base 3
run ref_s1  --seed 1
run base_s1 --seed 1 --w-base 3

tar czf "$OUT.tgz" "$OUT"/*/floor.onnx "$OUT"/*/floor_ema.onnx "$OUT"/*/metrics.jsonl "$OUT"/*/train.log
echo "all done: $OUT.tgz"
