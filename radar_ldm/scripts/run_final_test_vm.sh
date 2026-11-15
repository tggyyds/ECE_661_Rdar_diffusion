#!/bin/bash
# One-time FINAL TEST evaluation (review/FINAL_TEST_PROTOCOL.md). NOT approved yet: runs on the test split only if
# TEST_LOCK.json exists next to radar_ldm/ (it does not; writing it needs the user's approval, §7).
# Every model / sampler / threshold / frame rule comes from review/FINAL_TEST_FREEZE.json; nothing is selected here.
#   per model:  evaluate.py --split test --taus 0.5,<frozen tau*> --configs <frozen> --radar correct      -> eval/<key>/
#   controls:   evaluate.py --subset 960 --radar zero,shuffle (deployed config only; same tau)             -> controls/<key>/
# Each configuration runs ONCE (no retry; a failure is logged and the next model runs). Checkpoints are sha-verified
# against the freeze file before use; any mismatch aborts that model (never substituted).
# MODE (same command lines in every mode):
#   vm    (option T, TPU VM, production): GIT_SHA=<sha> nohup bash run_final_test_vm.sh > ~/ft_launcher.out 2>&1 &
#   local (option C, local CPU, test split): MODE=local OUT=results/final_test [TINYL_CKPT=<sha-verified copy>]
#   dry   (CPU, $0, NO test access): validation split, --subset DRY_SUBSET, local checkpoints, output under OUT;
#         Tiny-L (bucket-only) is skipped. Exercises the command lines; used to test this launcher.
# vm/local need TEST_LOCK.json whose freeze_sha256 equals sha256(review/FINAL_TEST_FREEZE.json).
set -u
MODE=${MODE:-vm}
case "$MODE" in vm|local|dry) ;; *) echo "MODE must be vm, local or dry"; exit 2;; esac
DRY=0; [ "$MODE" = dry ] && DRY=1
LOCALD=/home/yt250/datasets/zjufast
HERE=$(cd "$(dirname "$0")/../.." && pwd)            # contains radar_ldm/, review/ (and TEST_LOCK.json after approval)
FREEZE=$HERE/review/FINAL_TEST_FREEZE.json
G=${GROUP_MNT:-/mnt/group}
jget0() { python3 -c "import json;f=json.load(open('$FREEZE'));$1"; }
T_START=$(date +%s); FT_HOURS=${FT_HOURS:-5}
DEADLINE=$(python3 -c "print(int($T_START + float('$FT_HOURS') * 3600 - 15 * 60))")
left() { echo $(( DEADLINE - $(date +%s) )); }
if [ "$MODE" != vm ]; then   # local CPU (dry run on validation, or option C on test)
  DEV=cpu; PY=${PY:-/home/yt250/miniforge3/envs/lotus2/bin/python}; OUT=${OUT:?OUT required}
  D=$LOCALD/coloradar_cascade_full_power_doppler_sync60ms; M=$LOCALD/coloradar_cascade_obsmask_v1
  AE=$HERE/results/runs/j2_ae_v1_s0/ae_v1_frozen.pt; SD2DIR=$(jget0 "print(f['sd2_reference']['local_dir'])")
  LOTUS=$HERE/results/sd2_radar_large/code_bundle; PROMPT=$HERE/results/sd2_radar_large/empty_prompt_embedding.pt
  if [ "$MODE" = dry ]; then SPLIT=validation; SUBSET=${DRY_SUBSET:-64}; CTRL_SUBSET=$SUBSET; EXTRA="--subset $SUBSET --host_procs 24"
  else SPLIT=test; CTRL_SUBSET=960; EXTRA="--host_procs 24"; fi
else
  SPLIT=test; DEV=xla; PY=~/venv/bin/python; OUT=~; CTRL_SUBSET=960; EXTRA=""
  D=~/data/coloradar_cascade_full_power_doppler_sync60ms; M=~/data/coloradar_cascade_obsmask_v1; AE=~/data/ae_v1_frozen.pt
  SD2DIR=~/sd2/final; LOTUS=~/sd2/code_bundle; PROMPT=~/sd2/empty_prompt_embedding.pt
fi
LOG=$OUT/ft.log; mkdir -p $OUT/eval $OUT/controls $OUT/ck
FT=$G/final_test   # bucket copy of all outputs (production)
persist() { [ "$MODE" != vm ] && return 0; mkdir -p $FT; cp $LOG $FT/ 2>/dev/null; rsync -a $OUT/eval $OUT/controls $FT/ 2>/dev/null; true; }
jget() { python3 -c "import json,sys;f=json.load(open('$FREEZE'));$1"; }
ft_setup() { bash $HERE/radar_ldm/scripts/setup_tpu_vm.sh; ~/venv/bin/pip -q install --no-deps "accelerate==1.14.0" psutil pyyaml 2>&1 | tail -1; }
run_eval() {  # dir name, min_left_s, args...
  local name=$1 need=$2; shift 2
  if [ "$(left)" -le "$need" ]; then echo "EVAL_SKIPPED $name reason=time left_s=$(left)"; return 0; fi
  if [ -s "$OUT/$name/summary.json" ]; then echo "EVAL_EXISTS $name (never re-run)"; return 0; fi
  echo "EVAL_START $name $(date -u +%FT%TZ) left_s=$(left)"
  timeout $(( $(left) - 180 )) $PY $HERE/radar_ldm/scripts/evaluate.py --split $SPLIT --device $DEV --data $D --masks $M "$@" \
    $EXTRA --out $OUT/$name
  echo "EVAL_RC $name=$? $(date -u +%FT%TZ)"; persist
}
{
  echo "FT_START $(date -u +%FT%TZ) git=${GIT_SHA:-unknown} dry=$DRY split=$SPLIT left_s=$(left)"
  # ---- 0. lock and integrity (before any data is staged or read) -----------------------------------------------
  if [ "$SPLIT" = test ]; then
    [ -f "$HERE/TEST_LOCK.json" ] || { echo "ABORT TEST_LOCK.json missing: test not approved"; exit 2; }
    want=$(python3 -c "import json;print(json.load(open('$HERE/TEST_LOCK.json'))['freeze_sha256'])")
    have=$(sha256sum $FREEZE | cut -d' ' -f1)
    [ "$want" = "$have" ] || { echo "ABORT freeze file sha $have != TEST_LOCK $want"; exit 2; }
    python3 -c "import json,sys;sys.exit(0 if json.load(open('$HERE/TEST_LOCK.json')).get('approved') is True else 1)" \
      || { echo "ABORT TEST_LOCK.json is not marked approved"; exit 2; }
    echo "TEST_LOCK_OK freeze_sha256=$have"
  fi
  if [ -f $HERE/radar_ldm/CODE_SHA256SUMS ]; then
    (cd $HERE/radar_ldm && sha256sum -c --quiet CODE_SHA256SUMS) || { echo "ABORT code checksum mismatch"; exit 2; }
    echo "CODE_SHA256SUMS_OK $(wc -l < $HERE/radar_ldm/CODE_SHA256SUMS) files"
  elif [ "$MODE" = vm ]; then echo "ABORT radar_ldm/CODE_SHA256SUMS missing from the code archive"; exit 2; fi
  # ---- 1. staging (production only) ----------------------------------------------------------------------------
  if [ "$MODE" = vm ]; then
    touch /tmp/ece661-busy
    # FT_SETUP: test hook only (mock rehearsal); production runs the same setup + SD2 env fix as run_c3.sh
    ${FT_SETUP:-ft_setup}
    source ~/tpu_env.sh; ulimit -s 524288
    mkdir -p $FT; ~/venv/bin/pip freeze > $FT/pip_freeze.txt 2>/dev/null; cp $HERE/TEST_LOCK.json $FREEZE $FT/ 2>/dev/null
    nohup $PY $HERE/radar_ldm/scripts/mem_monitor.py --out ~/ft_mem.csv --sync $FT --every 30 --sync_every 300 --match evaluate.py > ~/mem_monitor.out 2>&1 &
    $PY $HERE/radar_ldm/scripts/stage_data.py --src $G/datasets --dst ~/data --splits test --allow_test || { echo "ABORT staging failed"; persist; exit 3; }
    cp $G/runs/j2_ae_v1_s0/ae_v1_frozen.pt $AE
    mkdir -p ~/sd2 && cp -r $G/models/sd2_radar_large/. ~/sd2/ && (cd ~/sd2 && sha256sum -c --quiet SHA256SUMS_ALL) \
      && echo "SD2_SHA256_OK" || { echo "ABORT SD2 sha mismatch"; persist; exit 3; }
  fi
  echo "$(jget "print(f['autoencoder']['sha256'])")  $AE" | sha256sum -c - >/dev/null || { echo "ABORT AE sha mismatch"; persist; exit 3; }
  echo "STAGED $(date -u +%FT%TZ) left_s=$(left)"; persist
  # ---- 2. models (freeze order), each sha-verified, each configuration once -----------------------------------
  for key in $(jget "print(' '.join(m['key'] for m in f['models']))"); do
    src=$(jget "m=[x for x in f['models'] if x['key']=='$key'][0];print('$G/'+m['bucket_path'] if '$MODE'=='vm' else m['local_path'])")
    [ "$MODE" = local ] && [ "$src" = None ] && [ -n "${TINYL_CKPT:-}" ] && src=$TINYL_CKPT   # option C: fetched copy, sha-checked below
    sha=$(jget "print([x for x in f['models'] if x['key']=='$key'][0]['sha256'])")
    cfgs=$(jget "print(','.join([x for x in f['models'] if x['key']=='$key'][0]['configs']))")
    taus=$(jget "m=[x for x in f['models'] if x['key']=='$key'][0];print(','.join(str(t) for t in sorted({0.5,*m['tau_star'].values()})))")
    if [ "$src" = None ]; then echo "NOT_TESTED $key (bucket-only checkpoint not available in mode $MODE)"; continue; fi
    case "$src" in /*) ;; *) src=$HERE/$src;; esac
    ck=$OUT/ck/$key.pt; cp "$src" "$ck" 2>/dev/null || { echo "CKPT_MISSING $key $src -> not evaluated"; continue; }
    got=$(sha256sum "$ck" | cut -d' ' -f1)
    [ "$got" = "$sha" ] || { echo "CKPT_SHA_MISMATCH $key $got != $sha -> not evaluated"; rm -f "$ck"; continue; }
    echo "CKPT_OK $key $sha"
    run_eval eval/$key 900 --model tiny --ckpt "$ck" --ae $AE --taus "$taus" --configs "$cfgs" --radar correct
  done
  s2taus=$(jget "print(','.join(str(t) for t in sorted({0.5,*f['sd2_reference']['tau_star'].values()})))")
  SD2ARGS="--sd2_dir $SD2DIR --lotus_repo $LOTUS --prompt $PROMPT"
  run_eval eval/sd2 1200 --model sd2 $SD2ARGS --taus "$s2taus" --configs single --radar correct
  # ---- 3. controls on the pre-registered subset (deployed configuration only) ----------------------------------
  for key in $(jget "print(' '.join(m['key'] for m in f['models']))"); do
    ck=$OUT/ck/$key.pt; [ -f "$ck" ] || continue
    cfg=$(jget "m=[x for x in f['models'] if x['key']=='$key'][0];print('regression' if m['mode']=='regression' else 'ddim1')")
    taus=$(jget "m=[x for x in f['models'] if x['key']=='$key'][0];print(','.join(str(t) for t in sorted({0.5,*m['tau_star'].values()})))")
    run_eval controls/$key 300 --model tiny --ckpt "$ck" --ae $AE --taus "$taus" --configs $cfg --radar zero,shuffle \
      $( [ "$DRY" = 1 ] || echo "--subset $CTRL_SUBSET" )
  done
  run_eval controls/sd2 300 --model sd2 $SD2ARGS --taus "$s2taus" --configs single --radar zero,shuffle \
    $( [ "$DRY" = 1 ] || echo "--subset $CTRL_SUBSET" )
  echo "FT_END $(date -u +%FT%TZ) left_s=$(left)"
  rm -f /tmp/ece661-busy
} > "$LOG" 2>&1
persist
echo "FT_DONE $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))" >> "$LOG"
persist
