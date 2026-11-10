#!/bin/bash
# FALLBACK (Gate C split, needs approval before use): J3 evaluation-only session, no training.
# Same evaluation protocol, commands and tau grid as run_gatec.sh step 3; differences are only logistical:
#   - stages the VALIDATION split only (~1/8 of train+val), latent cache and AE-v1 -> short setup
#   - Tiny-S checkpoint = current bucket ckpt_latest of j4_tinys_x0cos_s0 (15k today); its step is recorded and the
#     output directories are suffixed with it, so a later 30k evaluation never overwrites it
#   - SD2-Radar-Large first (central comparison), then latency, then SD2 controls, then Tiny-S full validation
# Hard compute deadline = start + J3_HOURS - 15 min (default 2 h reservation -> 1 h 45 min).
# Usage: GIT_SHA=<sha> J3_HOURS=2 nohup bash run_j3_only.sh > ~/j3_launcher.out 2>&1 &
set -u
T_START=$(date +%s)
J3_HOURS=${J3_HOURS:-2}
DEADLINE=$(( T_START + J3_HOURS*3600 - 15*60 ))
RUN_ID=j4_tinys_x0cos_s0
SYNC=/mnt/group/runs/$RUN_ID
GC=/mnt/group/runs/gate_c_j3
LOG=~/j3.log
TAUS=0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7
left() { echo $(( DEADLINE - $(date +%s) )); }
persist() { mkdir -p "$GC"; cp "$LOG" "$GC/j3_stdout.log" 2>/dev/null; cp ~/j3_mem.csv "$GC/" 2>/dev/null; true; }
persist_dir() { mkdir -p "$GC/$2"; for f in "$1"/*; do [ -f "$f" ] && cp "$f" "$GC/$2/"; done; true; }
{
  echo "J3_ONLY_START $(date -u +%FT%TZ) git=${GIT_SHA:-unknown} deadline_s=$(left)"
  touch /tmp/ece661-busy
  bash ~/radar_ldm/scripts/setup_tpu_vm.sh
  source ~/tpu_env.sh
  ulimit -s 524288
  mkdir -p "$GC"
  nohup ~/venv/bin/python ~/radar_ldm/scripts/mem_monitor.py --out ~/j3_mem.csv --sync "$GC" --every 30 --sync_every 300 \
     > ~/mem_monitor.out 2>&1 &
  ~/venv/bin/python ~/radar_ldm/scripts/stage_data.py --src /mnt/group/datasets --dst ~/data --splits validation
  cp -r /mnt/group/datasets/latent_cache_ae_v1 ~/data/
  cp /mnt/group/runs/j2_ae_v1_s0/ae_v1_frozen.pt ~/data/ae_v1_frozen.pt && sha256sum ~/data/ae_v1_frozen.pt
  mkdir -p ~/ck && cp $SYNC/ckpt_latest.pt ~/ck/ckpt_latest.pt && sha256sum ~/ck/ckpt_latest.pt
  CK=~/ck/ckpt_latest.pt
  CK_STEP=$(~/venv/bin/python -c "import torch;print(torch.load('$CK',map_location='cpu',weights_only=False)['step'])" 2>/dev/null || echo unknown)
  echo "TINY_CKPT_STEP=$CK_STEP"
  S2=~/sd2; mkdir -p $S2
  cp -r /mnt/group/models/sd2_radar_large/. $S2/ && (cd $S2 && sha256sum -c --quiet SHA256SUMS_ALL && echo "SD2_SHA256_OK") \
    || { echo "SD2_SHA256_FAIL -> abort"; exit 3; }
  cp ~/pip_freeze.txt "$GC/pip_freeze.txt"
  echo "STAGED $(date -u +%FT%TZ) left_s=$(left)"; persist
  E=~/radar_ldm/scripts/evaluate.py
  D=~/data/coloradar_cascade_full_power_doppler_sync60ms; M=~/data/coloradar_cascade_obsmask_v1
  SD2ARGS="--sd2_dir $S2/final --lotus_repo $S2/code_bundle --prompt $S2/empty_prompt_embedding.pt"
  GAL=$(python3 -c "import json;f=json.load(open('$SYNC/run_meta.json'))['val_frames_list'];print(','.join(f'{s}/{i}' for s,i in f[::64][:8]))" 2>/dev/null)
  NPZ=$D/${GAL%%,*}.npz; NPZ=${NPZ%/*}/range_image_pairs/${NPZ##*/}
  # 1. SD2-Radar-Large, full validation, correct radar
  if [ "$(left)" -gt 900 ]; then
    timeout $(( $(left) - 300 )) ~/venv/bin/python $E --model sd2 $SD2ARGS --data $D --masks $M --out ~/eval/sd2_full \
      --configs single --radar correct --taus $TAUS --gallery "$GAL"
    echo "EVAL_SD2_FULL_RC=$?"; persist_dir ~/eval/sd2_full eval_sd2_full; persist
  fi
  # 2. latency + device memory (both models; Tiny-S latency does not depend on the training step)
  if [ "$(left)" -gt 900 ]; then
    timeout $(( $(left) < 1500 ? $(left) - 300 : 1200 )) ~/venv/bin/python ~/radar_ldm/scripts/bench_latency.py \
      --tiny_ckpt $CK --ae ~/data/ae_v1_frozen.pt $SD2ARGS --radar_npz $NPZ --out ~/latency_j3.json
    echo "BENCH_RC=$?"; cp ~/latency_j3.json "$GC/" 2>/dev/null; persist
  fi
  # 3. SD2 radar controls on the 512-frame training-validation subset
  if [ "$(left)" -gt 600 ]; then
    timeout $(( $(left) - 300 )) ~/venv/bin/python $E --model sd2 $SD2ARGS --data $D --masks $M --out ~/eval/sd2_ctrl512 \
      --subset 512 --configs single --radar correct,zero,shuffle --taus $TAUS
    echo "EVAL_SD2_CTRL_RC=$?"; persist_dir ~/eval/sd2_ctrl512 eval_sd2_ctrl512; persist
  fi
  # 4. Tiny-S (current checkpoint) full validation, DDIM-1 + DDIM-5
  if [ "$(left)" -gt 900 ]; then
    timeout $(( $(left) - 300 )) ~/venv/bin/python $E --model tiny --ckpt $CK --ae ~/data/ae_v1_frozen.pt \
      --latent_cache ~/data/latent_cache_ae_v1 --data $D --masks $M --out ~/eval/tiny_step${CK_STEP}_full \
      --configs ddim1,ddim5 --radar correct --taus $TAUS --gallery "$GAL"
    echo "EVAL_TINY_FULL_RC=$?"; persist_dir ~/eval/tiny_step${CK_STEP}_full eval_tiny_step${CK_STEP}_full; persist
  fi
  echo "J3_ONLY_END $(date -u +%FT%TZ) left_s=$(left)"
} > "$LOG" 2>&1
persist
echo "J3_DONE $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))" >> "$LOG"
persist
