#!/usr/bin/env bash
# Which change after v10a makes v10c lose the floor on a robot with a wider lens (MicroDuck)? Eight short trainings,
# one after the other. Only what differs from v10a / v10c is varied:
#
#   run                data added      augmentations added            whole-image gate
#   A_v10a             -               -                              yes    control: should keep the floor
#   B_v10c             infinigen 2, 3  level, threshold, bright step  yes    control: should lose it
#   C_data             infinigen 2, 3  -                              yes
#   D_aug              -               level, threshold, bright step  yes
#   E_v10c_nogate      infinigen 2, 3  level, threshold, bright step  no
#
# Result: B, D, E lose the floor, A and C keep it, so the augmentations do it. Then C plus one of them at a time:
#
#   F_level            infinigen 2, 3  level                          yes
#   G_threshold        infinigen 2, 3  threshold                      yes
#   H_bright           infinigen 2, 3  bright step                    yes
#
# The comparison means something only if A and B differ. Runs already finished (floor.onnx exists) are skipped, so the
# script can be stopped and started again. Needs a CUDA GPU (--gpu-aug).
#
#   THOR=<folder of thor_v1, thor_v4> INFINIGEN=<folder of infinigen_v1..v3> TEX=<ambientcg> scripts/diag_v10.sh
set -euo pipefail
cd "$(dirname "$0")/.."

THOR=${THOR:-data/synth}
INFINIGEN=${INFINIGEN:-data/synth}
TEX=${TEX:-data/textures/ambientcg}
OUT=${OUT:-models/diag_v10}
EPOCHS=${EPOCHS:-10}

V10A_DATA="--data $THOR/thor_v1 $THOR/thor_v4 $INFINIGEN/infinigen_v1 --repeat 1 1 4"
V10C_DATA="--data $THOR/thor_v1 $THOR/thor_v4 $INFINIGEN/infinigen_v1 $INFINIGEN/infinigen_v2 $INFINIGEN/infinigen_v3 --repeat 1 1 4 2 2"
V10A_AUG="--aug-p-level 0 --aug-p-threshold 0"
V10C_AUG="--aug-p-bright-step 0.3"                # level and threshold at their defaults (0.2, 0.3)

for d in "$THOR/thor_v1" "$THOR/thor_v4" "$INFINIGEN"/infinigen_v{1,2,3} "$TEX"; do
    [ -d "$d" ] || { echo "missing folder: $d"; exit 1; }
done

run() {  # name, then train.py options (no spaces in paths: the options are split on spaces)
    local out=$OUT/$1; shift
    if [ -f "$out/floor.onnx" ]; then echo "== $out: done, skipped"; return; fi
    mkdir -p "$out"
    echo "== $out: $*"
    uv run python -m floor_seg.train $* --kinds floor --under --aug-structures --tex "$TEX" --epochs "$EPOCHS" \
        --gpu-aug --out "$out" 2>&1 | tee "$out/train.log"
}

run A_v10a        $V10A_DATA $V10A_AUG
run B_v10c        $V10C_DATA $V10C_AUG
run C_data        $V10C_DATA $V10A_AUG
run D_aug         $V10A_DATA $V10C_AUG
run E_v10c_nogate $V10C_DATA $V10C_AUG --no-gate
run F_level       $V10C_DATA --aug-p-threshold 0
run G_threshold   $V10C_DATA --aug-p-level 0
run H_bright      $V10C_DATA $V10A_AUG $V10C_AUG

tar czf "$OUT.tgz" "$OUT"/*/floor.onnx "$OUT"/*/metrics.jsonl "$OUT"/*/train.log
echo "all done: $OUT.tgz"
