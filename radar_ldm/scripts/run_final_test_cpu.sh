#!/bin/bash
# Local CPU part of the one-time FINAL TEST (review/FINAL_TEST_PROTOCOL.md §7-8). NOT approved yet.
#   1. test_freeze.py verify (abort on any problem)          2. TEST_LOCK.json check (freeze sha must match)
#   3. [EVAL_CPU=1, option C] model evaluations on CPU via run_final_test_vm.sh MODE=local
#      (option T: the VM wrote <OUT>/eval and <OUT>/controls; they are copied here first and not re-run)
#   4. Claim C per seed (CPU; Tiny-S K=8 runs of the 3 seeds in parallel)   5. B0 frozen detector
#   6. one-pass analysis (figures/run_final_test_analysis.py -> F25T..F28T)
# Each step runs once; existing outputs are never overwritten (a re-run skips them); failures are logged, not retried.
# MODE=dry: validation split, first DRY_N frames (claim C / B0) and --subset DRY_N (evaluations), OUT and FIG_DIR in a
#   scratch dir. Tests the whole chain with NO test access. In dry mode the validation selection flags (in_sel512) are
#   cleared in a copy, because test outputs carry none.
set -u
MODE=${MODE:-test}   # test | dry
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
PY=${PY:-/home/yt250/miniforge3/envs/lotus2/bin/python}
LD=/home/yt250/datasets/zjufast; D=$LD/coloradar_cascade_full_power_doppler_sync60ms; M=$LD/coloradar_cascade_obsmask_v1
AE=results/runs/j2_ae_v1_s0/ae_v1_frozen.pt; FREEZE=review/FINAL_TEST_FREEZE.json
if [ "$MODE" = dry ]; then
  OUT=${OUT:?OUT required for dry}; FIG=${FIG_DIR:?FIG_DIR required for dry}; N=${DRY_N:-64}
  SPLIT="--split validation"; LIM="--subset $N"; B0ARGS="--latent_cache $LD/latent_cache_ae_v1"
else
  OUT=${OUT:-results/final_test}; FIG=""; SPLIT="--split test"; LIM=""; B0ARGS="--split test"
fi
mkdir -p $OUT/claim_c $OUT/b0; LOG=$OUT/ft_cpu.log
jget() { python3 -c "import json;f=json.load(open('$FREEZE'));$1"; }
{
echo "FTCPU_START $(date -u +%FT%TZ) mode=$MODE out=$OUT"
$PY radar_ldm/scripts/test_freeze.py verify || { echo "ABORT freeze verification failed"; exit 2; }
if [ "$MODE" != dry ]; then
  [ -f TEST_LOCK.json ] || { echo "ABORT TEST_LOCK.json missing: test not approved"; exit 2; }
  [ "$(python3 -c "import json;print(json.load(open('TEST_LOCK.json'))['freeze_sha256'])")" = "$(sha256sum $FREEZE | cut -d' ' -f1)" ] \
    || { echo "ABORT TEST_LOCK freeze_sha256 does not match $FREEZE"; exit 2; }
  echo "TEST_LOCK_OK"
fi
# ---- 3. evaluations ------------------------------------------------------------------------------------------------
if [ "${EVAL_CPU:-0}" = 1 ] || [ "$MODE" = dry ]; then
  EM=local; [ "$MODE" = dry ] && EM=dry
  MODE=$EM OUT=$OUT DRY_SUBSET=${N:-64} FT_HOURS=${FT_HOURS:-48} bash radar_ldm/scripts/run_final_test_vm.sh
  echo "EVAL_LAUNCHER_DONE $(grep -c EVAL_RC $OUT/ft.log) runs; nonzero: $(grep EVAL_RC $OUT/ft.log | grep -vc '=0 ')"
fi
# ---- 4. Claim C (frozen addendum; identical arguments to results/claim_c/run_s*.sh) ---------------------------------
COMMON="--ae $AE --data $D --masks $M --host_procs 24 $SPLIT $LIM"
cc() {  # out name, ckpt, extra args
  [ -s "$OUT/claim_c/$1/per_frame_claimc.csv" ] && { echo "CLAIMC_EXISTS $1"; return 0; }
  OMP_NUM_THREADS=16 $PY radar_ldm/scripts/claim_c_cpu.py $COMMON --ckpt "$2" "${@:3}" --out $OUT/claim_c/$1 \
    --save_pred $OUT/claim_c_preds/$1 > $OUT/claim_c/$1.log 2>&1
  echo "CLAIMC_RC $1=$? $(date -u +%FT%TZ)"
}
for s in 0 1 2; do
  RSCK=$(jget "print([m for m in f['models'] if m['key']=='regs_s$s'][0]['local_path'])")
  TSCK=$(jget "print([m for m in f['models'] if m['key']=='tinys_s$s'][0]['local_path'])")
  ( cc regs_s$s $RSCK; cc tinys_ddim5_s$s $TSCK --k 1 --steps 5; cc tinys_ddim1_s$s $TSCK --k 8 --steps 1 ) &
done
wait
# ---- 5. B0 (frozen detector) ----------------------------------------------------------------------------------------
if [ ! -s $OUT/b0/per_frame_test_selected.csv ]; then
  FIX=$(jget "b=f['b0']['selected'];print(f\"{b['alpha']},{b['rmin']},{b['peak']}\")")
  if [ "$MODE" = dry ]; then   # validation mode (selection on the limited frames), then renamed: plumbing test only
    OMP_NUM_THREADS=1 $PY radar_ldm/scripts/b0_cfar.py --data $D --masks $M --out $OUT/b0_val --procs 48 $B0ARGS > $OUT/b0.log 2>&1
    python3 -c "  # keep exactly the evaluated frames (the dry-run evaluations use --subset)
import csv;keys={(r['sequence'],r['frame']) for r in csv.DictReader(open('$OUT/eval/regs_s0/per_frame_regression_correct.csv'))}
r=[x for x in csv.DictReader(open('$OUT/b0_val/per_frame_valfull_selected.csv')) if (x['sequence'],x['frame']) in keys]
w=csv.DictWriter(open('$OUT/b0/per_frame_test_selected.csv','w',newline=''),fieldnames=list(r[0]));w.writeheader();w.writerows(r)"
  else
    OMP_NUM_THREADS=1 $PY radar_ldm/scripts/b0_cfar.py --data $D --masks $M --out $OUT/b0 --procs 48 $B0ARGS --fixed "$FIX" > $OUT/b0.log 2>&1
  fi
  echo "B0_RC=$? fixed=$FIX"
fi
if [ "$MODE" = dry ]; then  # validation outputs flag the 512 selection frames; test outputs have none
  for f in $OUT/claim_c/*/per_frame_claimc.csv; do
    python3 -c "
import csv,sys;r=list(csv.DictReader(open('$f')));[x.__setitem__('in_sel512','0') for x in r]
w=csv.DictWriter(open('$f','w',newline=''),fieldnames=list(r[0]));w.writeheader();w.writerows(r)"
  done
  echo "DRY: in_sel512 cleared in claim C copies"
fi
# ---- 6. analysis ----------------------------------------------------------------------------------------------------
if [ "$MODE" = dry ]; then FINAL_TEST_DIR=$OUT FIG_DIR=$FIG $PY figures/run_final_test_analysis.py
else FINAL_TEST_DIR=$OUT $PY figures/run_final_test_analysis.py; fi
echo "ANALYSIS_RC=$?"
echo "FTCPU_DONE $(date -u +%FT%TZ)"
} 2>&1 | tee -a "$LOG"
