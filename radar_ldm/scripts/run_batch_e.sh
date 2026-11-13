#!/bin/bash
# Batch E (three-seed Claim C comparison). E1 approved 2026-11-12: seed 1. E2 (seed 2) prepared, NOT authorized.
# ONE flex TPU v6e-1 session, <= 7 h, quote <= $9.45.
#   J6  Regression-S  seed E_SEED, fresh, 30 000 steps   <- FIRST
#   J4  Tiny-S x0/cosine seed E_SEED, fresh, 30 000 steps
# Training args are IDENTICAL to the seed-0 runs (J4 Tiny-S, J6 Regression-S) except --seed, the run id and --max_hours (a
# wall-clock bound); same frozen AE, data, splits, losses, schedule, EMA, batch, fp32 precision, validation subset.
# --opt_device_scalars (AdamW capturable + device-tensor lr; same update rule; BATCH_D_REPORT §5) is used for both, as for
# J6 steps 6300-30000 and J8: without it the mid-run XLA compiles at Adam steps 6212/12779/16628 trip the memory guard.
# J4 seed 0 used the non-capturable path (float rounding only). Guards unchanged (20 GB floor, 30 GB decline, NaN).
# If a guard/error stops Regression-S, Tiny-S is NOT started (checkpoint, stop, report); nothing is ever retried.
# Evaluation (F22 protocol, identical frames to seed 0): val512 (tau grid 0.30-0.70), complete validation split, zero/
# shuffled-radar controls. No latency bench (architectures identical to seed 0; seed-0 measurements are reused).
# Test split locked (only train/validation are staged).
# Checkpoints: ckpt_latest every 2500 steps; ckpt_step5000..30000 + ckpt_final kept; all synced to the bucket.
# Internal deadline = start + 7 h - 15 min; every stage checks the remaining time first.
# Usage: E_SEED=1 GIT_SHA=<sha> nohup bash run_batch_e.sh > ~/bd_launcher.out 2>&1 &
set -u
G=${GROUP_MNT:-/mnt/group}           # test hook only (mock dry run); production = /mnt/group
T_START=$(date +%s)
DEADLINE=$(( T_START + 7*3600 - 15*60 ))
E_SEED=${E_SEED:?E_SEED required}
case "$E_SEED" in 1|2) ;; *) echo "E_SEED must be 1 or 2"; exit 2;; esac
BD=$G/runs/batch_e_s$E_SEED
LOG=~/bd.log
RS=j6_regs_s$E_SEED
TS=j4_tinys_x0cos_s$E_SEED
J4=$G/runs/j4_tinys_x0cos_s0
AE_SHA=af7fcd9fdc37c0078ae92e66f15c2262497f434c625593fdd64a7c68f6046e2e
TAUS=0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7
left() { echo $(( DEADLINE - $(date +%s) )); }
persist() { mkdir -p "$BD"; cp "$LOG" "$BD/bd_stdout.log" 2>/dev/null; cp ~/bd_mem.csv "$BD/" 2>/dev/null; true; }
persist_dir() { mkdir -p "$BD/$2"; for f in "$1"/*; do [ -f "$f" ] && cp "$f" "$BD/$2/"; done; true; }
D=~/data/coloradar_cascade_full_power_doppler_sync60ms; M=~/data/coloradar_cascade_obsmask_v1
DATA="--data $D --masks $M --ae $HOME/data/ae_v1_frozen.pt --latent_cache $HOME/data/latent_cache_ae_v1"
train() {  # run_id, job, mode, width, max_hours, seed
  ~/venv/bin/python ~/radar_ldm/scripts/train_ldm.py $DATA \
     --out ~/runs/$1 --sync_dir $G/runs/$1 --run_id "$1" --job "$2" --git_sha "${GIT_SHA:-unknown}" \
     --device xla --mode "$3" --width "$4" --schedule cosine --param x0 --batch 32 --precision fp32 \
     --max_steps 30000 --max_hours "$5" --ckpt_every 2500 --keep_every 5000 --val_every 2500 \
     --val_subset 512 --workers 8 --host_procs 24 --compile_cache ~/xla_cache --opt_device_scalars --seed "$6"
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
{
  echo "BD_START $(date -u +%FT%TZ) git=${GIT_SHA:-unknown} deadline_in_s=$(left)"
  touch /tmp/ece661-busy
  # ---- 0. code integrity + fresh-run guard -------------------------------------------------------------------------
  (cd ~/radar_ldm && sha256sum -c --quiet CODE_SHA256SUMS) || { echo "ABORT code checksum mismatch"; persist; exit 2; }
  echo "CODE_SHA256SUMS ok"
  for marker in val_cache_built release_host_memory compile_cache_restore mem_phase HOST_MEMORY_DECLINE HOST_MEMORY_LOW NON_FINITE opt_device_scalars; do
    grep -q "$marker" ~/radar_ldm/scripts/train_ldm.py || { echo "ABORT guard/fix '$marker' not in train_ldm.py"; persist; exit 2; }
  done
  for r in $RS $TS; do
    if ls $G/runs/$r/ckpt_*.pt >/dev/null 2>&1; then echo "ABORT $G/runs/$r already has checkpoints (would resume, not a fresh run)"; persist; exit 2; fi
  done
  echo "FRESH_RUN_DIRS ok ($RS $TS) seed=$E_SEED"
  ${BD_SETUP:-bash $HOME/radar_ldm/scripts/setup_tpu_vm.sh}   # BD_SETUP: test hook only
  source ~/tpu_env.sh
  ulimit -s 524288
  mkdir -p "$BD" $G/runs/$RS $G/runs/$TS ~/eval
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
  MAXH=$(python3 -c "print(round(max(0.1, ($(left) - 3*3600) / 3600), 3))")   # keep >= 3 h for Tiny-S + evaluation
  echo "J6_START $(date -u +%FT%TZ) seed=$E_SEED max_hours=$MAXH"
  train $RS J6 regression 32 "$MAXH" $E_SEED; RC_RS=$?
  echo "J6_TRAIN_RC=$RC_RS $(date -u +%FT%TZ) left_s=$(left)"
  finish_run $RS; persist
  RS_CK=$G/runs/$RS/ckpt_final.pt; [ -f "$RS_CK" ] || RS_CK=$G/runs/$RS/ckpt_latest.pt
  run_eval regs_s${E_SEED}_val512 600 --model tiny --ckpt "$RS_CK" $COMMON --subset 512 --configs regression --radar correct --gallery "$GAL"
  RS_OK=0; TS_OK=0; [ $RC_RS -eq 0 ] && RS_OK=1
  if [ $RC_RS -ne 0 ]; then
    echo "BD_STOPPED J6 rc=$RC_RS (guard or error): val512 of its last checkpoint only; Tiny-S NOT started; no retry"; persist
  else
    # ---- 2. Tiny-S --------------------------------------------------------------------------------------------------
    AVAIL=$(( $(left) - 1200 ))   # keep 20 min for Tiny-S val512; complete validation + controls run only if time is left
    if [ $AVAIL -lt 3600 ]; then
      echo "J4_SKIPPED reason=time left_s=$(left)"
    else
      MAXH=$(python3 -c "print(round($AVAIL / 3600, 3))")
      echo "J4_START $(date -u +%FT%TZ) seed=$E_SEED max_hours=$MAXH"
      train $TS J4 diffusion 32 "$MAXH" $E_SEED; RC_TS=$?
      echo "J4_TRAIN_RC=$RC_TS $(date -u +%FT%TZ) left_s=$(left)"
      finish_run $TS; persist
      TS_CK=$G/runs/$TS/ckpt_final.pt; [ -f "$TS_CK" ] || TS_CK=$G/runs/$TS/ckpt_latest.pt
      [ $RC_TS -eq 0 ] && TS_OK=1 || echo "BD_STOPPED J4 rc=$RC_TS (guard or error): val512 of its last checkpoint only; no retry"
      run_eval tinys_s${E_SEED}_val512 600 --model tiny --ckpt "$TS_CK" $COMMON --subset 512 --configs ddim1,ddim5 --radar correct --gallery "$GAL"
    fi
  fi
  # ---- 3. complete validation split + standalone controls (if time) ------------------------------------------------
  [ $RS_OK = 1 ] && run_eval regs_s${E_SEED}_valfull 900 --model tiny --ckpt "$RS_CK" $COMMON --configs regression --radar correct
  [ $TS_OK = 1 ] && run_eval tinys_s${E_SEED}_valfull 1500 --model tiny --ckpt "$TS_CK" $COMMON --configs ddim1,ddim5 --radar correct
  [ $RS_OK = 1 ] && run_eval regs_s${E_SEED}_val512_controls 600 --model tiny --ckpt "$RS_CK" $COMMON --subset 512 --configs regression --radar zero,shuffle
  [ $TS_OK = 1 ] && run_eval tinys_s${E_SEED}_val512_controls 600 --model tiny --ckpt "$TS_CK" $COMMON --subset 512 --configs ddim1 --radar zero,shuffle
  echo "BD_END $(date -u +%FT%TZ) left_s=$(left)"
  rm -f /tmp/ece661-busy
} > "$LOG" 2>&1
persist
echo "BD_DONE $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))" >> "$LOG"
persist
