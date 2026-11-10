#!/bin/bash
# Gate C on one TPU v6e-1 session (approved: <= 4 h, flex, J4-resume + J3 only).
#   1. setup (+ diffusers), independent host-memory monitor, stage train+val + latent cache + AE-v1
#   2. J4-resume: Tiny-S x0/cosine/seed0 from bucket ckpt_latest (15k) to 30k, IDENTICAL args to run_j4.sh
#      (only --max_hours differs: it is a wall-clock bound, not a training hyper-parameter)
#   3. only if J4 finished within 3 h of session start (Gate C rule): J3 evaluation-only, each step time-boxed
#      against a hard compute deadline (start + 3 h 40 min) so artifacts can be persisted before the 4 h reservation ends:
#        a. batch-1 latency + device memory (Tiny-S 30k, SD2-Radar-Large)
#        b. SD2-Radar-Large, full validation split, correct radar, tau sweep
#        c. Tiny-S 30k, full validation split, DDIM-1 + DDIM-5, correct radar, same tau sweep
#        d. SD2-Radar-Large zero + shuffle radar on the 512-frame training-validation subset (same frames + donors
#           as Tiny-S's in-training controls)
#   Test split is never staged (stage_data.py refuses it). Weights of SD2-Radar-Large are read-only.
# Usage: GIT_SHA=<sha> nohup bash run_gatec.sh > ~/gatec_launcher.out 2>&1 &
set -u
T_START=$(date +%s)
DEADLINE=$(( T_START + 3*3600 + 40*60 ))
RUN_ID=j4_tinys_x0cos_s0
SYNC=/mnt/group/runs/$RUN_ID
GC=/mnt/group/runs/gate_c
LOG=~/gatec.log
TAUS=0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7
left() { echo $(( DEADLINE - $(date +%s) )); }
persist() { mkdir -p "$GC"; cp "$LOG" "$GC/gatec_stdout.log" 2>/dev/null; cp ~/gatec_mem.csv "$GC/" 2>/dev/null; true; }
persist_dir() { mkdir -p "$GC/$2"; for f in "$1"/*; do [ -f "$f" ] && cp "$f" "$GC/$2/"; done; true; }
{
  echo "GATEC_START $(date -u +%FT%TZ) git=${GIT_SHA:-unknown}"
  touch /tmp/ece661-busy
  bash ~/radar_ldm/scripts/setup_tpu_vm.sh
  source ~/tpu_env.sh
  ulimit -s 524288
  mkdir -p "$SYNC" "$GC"
  nohup ~/venv/bin/python ~/radar_ldm/scripts/mem_monitor.py --out ~/gatec_mem.csv --sync "$GC" --every 30 --sync_every 300 \
     > ~/mem_monitor.out 2>&1 &
  echo "MEM_MONITOR_PID=$!"
  ~/venv/bin/python ~/radar_ldm/scripts/stage_data.py --src /mnt/group/datasets --dst ~/data --splits train,validation
  cp -r /mnt/group/datasets/latent_cache_ae_v1 ~/data/ && echo "cache files: $(ls ~/data/latent_cache_ae_v1 | wc -l)"
  cp /mnt/group/runs/j2_ae_v1_s0/ae_v1_frozen.pt ~/data/ae_v1_frozen.pt && sha256sum ~/data/ae_v1_frozen.pt
  cp ~/pip_freeze.txt "$GC/pip_freeze.txt"
  echo "STAGED $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))"
  persist

  # ---- 2. J4-resume ---------------------------------------------------------------------------------------
  echo "J4_RESUME_START $(date -u +%FT%TZ)"
  ~/venv/bin/python ~/radar_ldm/scripts/train_ldm.py \
     --data ~/data/coloradar_cascade_full_power_doppler_sync60ms --masks ~/data/coloradar_cascade_obsmask_v1 \
     --ae ~/data/ae_v1_frozen.pt --latent_cache ~/data/latent_cache_ae_v1 \
     --out ~/runs/$RUN_ID --sync_dir "$SYNC" --run_id "$RUN_ID" --job J4 --git_sha "${GIT_SHA:-unknown}" \
     --device xla --mode diffusion --width 32 --schedule cosine --param x0 --batch 32 --precision fp32 \
     --max_steps 30000 --max_hours ${J4_MAX_HOURS:-2.6} --ckpt_every 2500 --keep_every 5000 --val_every 2500 \
     --val_subset 512 --workers 8 --host_procs 24 --compile_cache ~/xla_cache
  echo "TRAIN_RC=$?"
  J4_END=$(date +%s)
  echo "J4_RESUME_END $(date -u +%FT%TZ) elapsed_s=$(( J4_END - T_START ))"
  cp ~/runs/$RUN_ID/train_log.jsonl "$SYNC/" 2>/dev/null
  persist
  CK=~/runs/$RUN_ID/ckpt_latest.pt
  CK_STEP=$(~/venv/bin/python -c "import torch;print(torch.load('$CK',map_location='cpu',weights_only=False)['step'])" 2>/dev/null || echo 0)
  echo "CKPT_STEP=$CK_STEP"

  # ---- 3. J3 (only if J4 used <= 3 h) ------------------------------------------------------------------------
  if [ $(( J4_END - T_START )) -gt $(( 3*3600 )) ]; then
    echo "J3_SKIPPED reason=J4_over_3h"
  else
    E=~/radar_ldm/scripts/evaluate.py
    D=~/data/coloradar_cascade_full_power_doppler_sync60ms; M=~/data/coloradar_cascade_obsmask_v1
    S2=~/sd2; mkdir -p $S2
    cp -r /mnt/group/models/sd2_radar_large/. $S2/ && (cd $S2 && sha256sum -c --quiet SHA256SUMS_ALL && echo "SD2_SHA256_OK") \
      || echo "SD2_SHA256_FAIL"
    SD2ARGS="--sd2_dir $S2/final --lotus_repo $S2/code_bundle --prompt $S2/empty_prompt_embedding.pt"
    GAL=$(python3 -c "import json;f=json.load(open('$SYNC/run_meta.json'))['val_frames_list'];print(','.join(f'{s}/{i}' for s,i in f[::64][:8]))" 2>/dev/null)
    NPZ=$D/${GAL%%,*}.npz; NPZ=${NPZ%/*}/range_image_pairs/${NPZ##*/}  # first gallery frame (a validation frame)
    ls -l $NPZ
    echo "J3_START $(date -u +%FT%TZ) left_s=$(left) gallery=$GAL"

    # a. latency + device memory
    if [ "$(left)" -gt 900 ]; then
      timeout $(( $(left) < 1500 ? $(left) - 300 : 1200 )) ~/venv/bin/python ~/radar_ldm/scripts/bench_latency.py \
        --tiny_ckpt $CK --ae ~/data/ae_v1_frozen.pt $SD2ARGS --radar_npz $NPZ --out ~/latency_gatec.json
      echo "BENCH_RC=$?"; cp ~/latency_gatec.json "$GC/" 2>/dev/null; persist
    fi
    # b. SD2-Radar-Large full validation, correct radar
    if [ "$(left)" -gt 900 ]; then
      timeout $(( $(left) - 300 )) ~/venv/bin/python $E --model sd2 $SD2ARGS --data $D --masks $M --out ~/eval/sd2_full \
        --configs single --radar correct --taus $TAUS --gallery "$GAL"
      echo "EVAL_SD2_FULL_RC=$?"; persist_dir ~/eval/sd2_full eval_sd2_full; persist
    fi
    # c. Tiny-S 30k full validation, DDIM-1 + DDIM-5
    if [ "$(left)" -gt 900 ]; then
      timeout $(( $(left) - 300 )) ~/venv/bin/python $E --model tiny --ckpt $CK --ae ~/data/ae_v1_frozen.pt \
        --latent_cache ~/data/latent_cache_ae_v1 --data $D --masks $M --out ~/eval/tiny_full \
        --configs ddim1,ddim5 --radar correct --taus $TAUS --gallery "$GAL"
      echo "EVAL_TINY_FULL_RC=$?"; persist_dir ~/eval/tiny_full eval_tiny_full; persist
    fi
    # d. SD2 radar controls on the training-validation subset (512 frames, donor seed 0)
    if [ "$(left)" -gt 600 ]; then
      timeout $(( $(left) - 300 )) ~/venv/bin/python $E --model sd2 $SD2ARGS --data $D --masks $M --out ~/eval/sd2_ctrl512 \
        --subset 512 --configs single --radar correct,zero,shuffle --taus $TAUS
      echo "EVAL_SD2_CTRL_RC=$?"; persist_dir ~/eval/sd2_ctrl512 eval_sd2_ctrl512; persist
    fi
    echo "J3_END $(date -u +%FT%TZ) left_s=$(left)"
  fi
  echo "TPU_MEM_AND_HOST_TELEMETRY: see $SYNC/train_log.jsonl (trainer) and $GC/gatec_mem.csv (independent)"
} > "$LOG" 2>&1
persist
echo "GATEC_DONE $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))" >> "$LOG"
persist
