#!/bin/bash
# Batch D2 (approved 2026-11-11, after the Batch D guard stop): ONE flex TPU v6e-1 session, <= 7 h, quote <= $9.45.
#   J6  Regression-S  RESUMED from its bucket checkpoint at step 6300 (bitwise: model/opt/EMA/RNG state) -> 30 000  <- FIRST
#   J8  Tiny-L        fresh run (mode diffusion x0/cosine, width 128) 30 000 steps
# (Batch D itself is scripts/run_batch_d.sh, kept unchanged as run.)
# Fix for the Batch D guard stop (CPU-diagnosed 2026-11-11, BATCH_D_REPORT §5): both runs use --opt_device_scalars
# (AdamW capturable=True, lr as a device tensor; same update rule). Without it, Adam's per-step Python scalars collide in
# float32 (shared device buffer) or become exactly 1.0 at steps 6212 / 12779 / 16628, each forcing a mid-run XLA compile
# whose ~28 GB host-RAM spike tripped the unchanged memory guard. Guards themselves are unchanged.
#   J8  Tiny-L        (mode diffusion x0/cosine, width 128) 30 000 steps
# then evaluation on the SAME validation frames as Tiny-S 30k / SD2-Radar-Large (F22 protocol): the fixed 512-frame subset
# (tau grid 0.30-0.70), batch-1/32 TPU latency + device memory, and (time permitting) the complete validation split and
# standalone zero/shuffled-radar controls. Test split locked (data loader TEST_LOCK; only train/validation are staged).
# Training args are IDENTICAL to J4 (Tiny-S x0/cosine seed 0) except --mode/--width and the run id (and --max_hours, a
# wall-clock bound). Memory guards inside train_ldm.py are unchanged (20 GB available floor; > 30 GB decline vs the
# step-(start+1000) baseline -> checkpoint + stop); NaN guard unchanged.
# If a guard stops Regression-S, Tiny-L is NOT started (checkpoint, stop, report); nothing is ever retried.
# Checkpoints: ckpt_latest every 2500 steps; ckpt_step5000..30000 kept (--keep_every 5000); all synced to the bucket.
# Internal deadline = start + 7 h - 15 min; every stage checks the remaining time first.
# Usage: GIT_SHA=<sha> nohup bash run_batch_d.sh > ~/bd_launcher.out 2>&1 &
set -u
G=${GROUP_MNT:-/mnt/group}           # test hook only (mock dry run); production = /mnt/group
T_START=$(date +%s)
DEADLINE=$(( T_START + 7*3600 - 15*60 ))
BD=$G/runs/batch_d2
LOG=~/bd.log
RS=j6_regs_s0
TL=j8_tinyl_x0cos_s0
J4=$G/runs/j4_tinys_x0cos_s0
AE_SHA=af7fcd9fdc37c0078ae92e66f15c2262497f434c625593fdd64a7c68f6046e2e
TAUS=0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7
left() { echo $(( DEADLINE - $(date +%s) )); }
persist() { mkdir -p "$BD"; cp "$LOG" "$BD/bd_stdout.log" 2>/dev/null; cp ~/bd_mem.csv "$BD/" 2>/dev/null; true; }
persist_dir() { mkdir -p "$BD/$2"; for f in "$1"/*; do [ -f "$f" ] && cp "$f" "$BD/$2/"; done; true; }
D=~/data/coloradar_cascade_full_power_doppler_sync60ms; M=~/data/coloradar_cascade_obsmask_v1
DATA="--data $D --masks $M --ae $HOME/data/ae_v1_frozen.pt --latent_cache $HOME/data/latent_cache_ae_v1"
train() {  # run_id, job, mode, width, max_hours
  ~/venv/bin/python ~/radar_ldm/scripts/train_ldm.py $DATA \
     --out ~/runs/$1 --sync_dir $G/runs/$1 --run_id "$1" --job "$2" --git_sha "${GIT_SHA:-unknown}" \
     --device xla --mode "$3" --width "$4" --schedule cosine --param x0 --batch 32 --precision fp32 \
     --max_steps 30000 --max_hours "$5" --ckpt_every 2500 --keep_every 5000 --val_every 2500 \
     --val_subset 512 --workers 8 --host_procs 24 --compile_cache ~/xla_cache --opt_device_scalars
}
finish_run() {  # run_id: copy logs/metadata to the bucket, list kept checkpoints, show memory events
  for f in ~/runs/$1/*.json ~/runs/$1/*.jsonl ~/runs/$1/val_step*.csv; do [ -f "$f" ] && cp "$f" $G/runs/$1/; done
  ls -la $G/runs/$1/ckpt_*.pt 2>/dev/null
  for f in $G/runs/$1/ckpt_step*.pt $G/runs/$1/ckpt_final.pt; do
    [ -f "$f" ] && echo "KEPT $1 $(basename $f) $(sha256sum $f | cut -d' ' -f1)"; done
  grep -h '"event"' ~/runs/$1/train_log.jsonl | grep -E 'HOST_MEMORY|NON_FINITE|val_mem|compile_cache|post_compile' | cut -c1-300 | tail -8
  echo "LAST_STEP $1 $(grep -h '"step"' ~/runs/$1/train_log.jsonl | grep -v event | tail -1 | cut -c1-200)"
}
run_eval() {  # name, min_left_s, args...
  local name=$1 need=$2; shift 2
  if [ "$(left)" -gt "$need" ]; then
    echo "EVAL_START $name $(date -u +%FT%TZ) left_s=$(left)"
    timeout $(( $(left) - 180 )) ~/venv/bin/python ~/radar_ldm/scripts/evaluate.py "$@" --out ~/eval/$name
    echo "EVAL_RC $name=$? $(date -u +%FT%TZ)"; persist_dir ~/eval/$name $name; persist
  else
    echo "EVAL_SKIPPED $name reason=time left_s=$(left)"
  fi
}
bench() {  # name, min_left_s, ckpt, ddim_steps
  if [ "$(left)" -gt "$2" ]; then
    echo "BENCH_START $1 $(date -u +%FT%TZ) left_s=$(left)"
    timeout $(( $(left) - 180 )) ~/venv/bin/python ~/radar_ldm/scripts/bench_latency.py --tiny_ckpt "$3" \
      --ae ~/data/ae_v1_frozen.pt --radar_npz "$NPZ" --ddim_steps "$4" --out ~/eval/latency_$1.json
    echo "BENCH_RC $1=$?"; cp ~/eval/latency_$1.json "$BD/" 2>/dev/null; persist
    python3 -c "
import json; d=json.load(open('$HOME/eval/latency_$1.json'))['tiny']
for k,v in d.items():
    if isinstance(v,dict) and 'median_ms' in v: print('LAT','$1',k,round(v['median_ms'],2),'exec/call',v.get('xla_executions_per_call'),'valid',v.get('valid'))
print('MEM','$1',d.get('device_memory_after'))" 2>&1
  else
    echo "BENCH_SKIPPED $1 reason=time left_s=$(left)"
  fi
}
{
  echo "BD_START $(date -u +%FT%TZ) git=${GIT_SHA:-unknown} deadline_in_s=$(left)"
  touch /tmp/ece661-busy
  # ---- 0. code integrity + fresh-run guard -------------------------------------------------------------------------
  (cd ~/radar_ldm && sha256sum -c --quiet CODE_SHA256SUMS) || { echo "ABORT code checksum mismatch"; persist; exit 2; }
  echo "CODE_SHA256SUMS ok"
  for marker in val_cache_built release_host_memory compile_cache_restore mem_phase HOST_MEMORY_DECLINE HOST_MEMORY_LOW NON_FINITE opt_device_scalars; do
    grep -q "$marker" ~/radar_ldm/scripts/train_ldm.py || { echo "ABORT guard/fix '$marker' not in train_ldm.py"; persist; exit 2; }
  done
  # J6 must resume from exactly the Batch D guard-stop checkpoint (step 6300, RNG state present); J8 must be fresh
  [ -f $G/runs/$RS/ckpt_latest.pt ] || { echo "ABORT $G/runs/$RS/ckpt_latest.pt missing"; persist; exit 2; }
  echo "J6_RESUME_CKPT_SHA256=$(sha256sum $G/runs/$RS/ckpt_latest.pt | cut -d' ' -f1)"
  if ls $G/runs/$TL/ckpt_*.pt >/dev/null 2>&1; then echo "ABORT $G/runs/$TL already has checkpoints (would resume, not a fresh run)"; persist; exit 2; fi
  echo "J8_FRESH_RUN_DIR ok"
  ${BD_SETUP:-bash $HOME/radar_ldm/scripts/setup_tpu_vm.sh}   # BD_SETUP: test hook only
  source ~/tpu_env.sh
  ~/venv/bin/python -c "
import torch, sys
st = torch.load('$G/runs/$RS/ckpt_latest.pt', map_location='cpu', weights_only=False)
ok = st['step'] == 6300 and 'rng' in st and st['args']['mode'] == 'regression' and st['args']['width'] == 32 and st['args']['seed'] == 0
print('J6_RESUME_CHECK step', st['step'], 'rng', 'rng' in st, 'mode', st['args']['mode'], 'width', st['args']['width'], 'ok', ok)
sys.exit(0 if ok else 1)" || { echo "ABORT J6 resume checkpoint is not the step-6300 Regression-S checkpoint"; persist; exit 2; }
  ulimit -s 524288
  mkdir -p "$BD" $G/runs/$RS $G/runs/$TL ~/eval
  nohup ~/venv/bin/python ~/radar_ldm/scripts/mem_monitor.py --out ~/bd_mem.csv --sync "$BD" --every 30 --sync_every 300 \
     --match train_ldm.py,evaluate.py,bench_latency.py > ~/mem_monitor.out 2>&1 &
  ~/venv/bin/python ~/radar_ldm/scripts/stage_data.py --src $G/datasets --dst ~/data --splits train,validation
  cp -r $G/datasets/latent_cache_ae_v1 ~/data/ && echo "cache files: $(ls ~/data/latent_cache_ae_v1 | wc -l)"
  cp $G/runs/j2_ae_v1_s0/ae_v1_frozen.pt ~/data/ae_v1_frozen.pt
  echo "$AE_SHA  $HOME/data/ae_v1_frozen.pt" | sha256sum -c - || { echo "ABORT AE sha mismatch"; persist; exit 3; }
  ~/venv/bin/pip freeze > "$BD/pip_freeze.txt" 2>/dev/null
  GAL=$(python3 -c "import json;f=json.load(open('$J4/run_meta.json'))['val_frames_list'];print(','.join(f'{s}/{i}' for s,i in f[::64][:8]))")
  NPZ=$D/${GAL%%,*}.npz; NPZ=${NPZ%/*}/range_image_pairs/${NPZ##*/}
  COMMON="--data $D --masks $M --taus $TAUS --ae $HOME/data/ae_v1_frozen.pt --latent_cache $HOME/data/latent_cache_ae_v1"
  echo "STAGED $(date -u +%FT%TZ) left_s=$(left)"; persist

  # ---- 1. Regression-S (first) -------------------------------------------------------------------------------------
  MAXH=$(python3 -c "print(round(max(0.1, ($(left) - 2400) / 3600), 3))")
  echo "J6_START $(date -u +%FT%TZ) max_hours=$MAXH"
  train $RS J6 regression 32 "$MAXH"; RC_RS=$?
  echo "J6_TRAIN_RC=$RC_RS $(date -u +%FT%TZ) left_s=$(left)"
  finish_run $RS; persist
  RS_CK=$G/runs/$RS/ckpt_final.pt; [ -f "$RS_CK" ] || RS_CK=$G/runs/$RS/ckpt_latest.pt
  run_eval regs_val512 600 --model tiny --ckpt "$RS_CK" $COMMON --subset 512 --configs regression --radar correct --gallery "$GAL"
  RS_OK=0; TL_OK=0; [ $RC_RS -eq 0 ] && RS_OK=1
  if [ $RC_RS -ne 0 ]; then
    echo "BD_STOPPED J6 rc=$RC_RS (guard or error): val512 of its last checkpoint only; Tiny-L NOT started; no retry"; persist
  else
    # ---- 2. Tiny-L --------------------------------------------------------------------------------------------------
    AVAIL=$(( $(left) - 1800 ))   # keep 30 min for Tiny-L val512 + both latency benchmarks
    if [ $AVAIL -lt 3600 ]; then
      echo "J8_SKIPPED reason=time left_s=$(left)"
    else
      MAXH=$(python3 -c "print(round($AVAIL / 3600, 3))")
      echo "J8_START $(date -u +%FT%TZ) max_hours=$MAXH"
      train $TL J8 diffusion 128 "$MAXH"; RC_TL=$?
      echo "J8_TRAIN_RC=$RC_TL $(date -u +%FT%TZ) left_s=$(left)"
      finish_run $TL; persist
      TL_CK=$G/runs/$TL/ckpt_final.pt; [ -f "$TL_CK" ] || TL_CK=$G/runs/$TL/ckpt_latest.pt
      [ $RC_TL -eq 0 ] && TL_OK=1 || echo "BD_STOPPED J8 rc=$RC_TL (guard or error): val512 of its last checkpoint only; no retry"
      run_eval tinyl_val512 600 --model tiny --ckpt "$TL_CK" $COMMON --subset 512 --configs ddim1,ddim5 --radar correct --gallery "$GAL"
    fi
  fi
  # ---- 3. latency + device memory (one process per model) ----------------------------------------------------------
  # (only for runs that ended without a guard/error; a stopped run gets its val512 evaluation only)
  [ $RS_OK = 1 ] && bench regs 420 "$RS_CK" 1
  [ $TL_OK = 1 ] && bench tinyl 720 "$TL_CK" 1,2,5,10,50
  # ---- 4. complete validation split + standalone controls (if time) ------------------------------------------------
  [ $RS_OK = 1 ] && run_eval regs_valfull 900 --model tiny --ckpt "$RS_CK" $COMMON --configs regression --radar correct
  [ $TL_OK = 1 ] && run_eval tinyl_valfull 1800 --model tiny --ckpt "$TL_CK" $COMMON --configs ddim1,ddim5 --radar correct
  [ $RS_OK = 1 ] && run_eval regs_val512_controls 600 --model tiny --ckpt "$RS_CK" $COMMON --subset 512 --configs regression --radar zero,shuffle
  [ $TL_OK = 1 ] && run_eval tinyl_val512_controls 700 --model tiny --ckpt "$TL_CK" $COMMON --subset 512 --configs ddim1 --radar zero,shuffle
  echo "BD_END $(date -u +%FT%TZ) left_s=$(left)"
  rm -f /tmp/ece661-busy
} > "$LOG" 2>&1
persist
echo "BD_DONE $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))" >> "$LOG"
persist
