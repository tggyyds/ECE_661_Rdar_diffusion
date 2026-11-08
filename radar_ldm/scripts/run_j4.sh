#!/bin/bash
# J4 on the TPU VM: setup -> stage train+val + masks + latent cache + AE-v1 -> TPU cache check -> train Tiny-S -> J4_DONE.
# Usage: RUN_ID=j4_tinys_x0cos_s0 GIT_SHA=<sha> MAX_HOURS=<h> bash run_j4.sh
set -u
RUN_ID=${RUN_ID:-j4_tinys_x0cos_s0}
SYNC=/mnt/group/runs/$RUN_ID
LOG=~/j4.log
{
  echo "J4_START $(date -u +%FT%TZ) run=$RUN_ID git=${GIT_SHA:-unknown}"
  touch /tmp/ece661-busy
  bash ~/radar_ldm/scripts/setup_tpu_vm.sh
  source ~/tpu_env.sh
  ulimit -s 524288
  mkdir -p "$SYNC"
  ~/venv/bin/python ~/radar_ldm/scripts/stage_data.py --src /mnt/group/datasets --dst ~/data --splits train,validation
  cp -r /mnt/group/datasets/latent_cache_ae_v1 ~/data/ && echo "cache files: $(ls ~/data/latent_cache_ae_v1 | wc -l)"
  cp /mnt/group/runs/j2_ae_v1_s0/ae_v1_frozen.pt ~/data/ae_v1_frozen.pt && sha256sum ~/data/ae_v1_frozen.pt
  cp ~/pip_freeze.txt "$SYNC/pip_freeze.txt"
  ~/venv/bin/python ~/radar_ldm/scripts/tpu_cache_check.py ~/data/coloradar_cascade_full_power_doppler_sync60ms \
     ~/data/coloradar_cascade_obsmask_v1 ~/data/latent_cache_ae_v1 ~/data/ae_v1_frozen.pt ~/tpu_cache_check.json
  cp ~/tpu_cache_check.json "$SYNC/" 2>/dev/null
  ~/venv/bin/python ~/radar_ldm/scripts/train_ldm.py \
     --data ~/data/coloradar_cascade_full_power_doppler_sync60ms --masks ~/data/coloradar_cascade_obsmask_v1 \
     --ae ~/data/ae_v1_frozen.pt --latent_cache ~/data/latent_cache_ae_v1 \
     --out ~/runs/$RUN_ID --sync_dir "$SYNC" --run_id "$RUN_ID" --job J4 --git_sha "${GIT_SHA:-unknown}" \
     --device xla --mode diffusion --width 32 --schedule cosine --param x0 --batch 32 --precision fp32 \
     --max_steps 30000 --max_hours ${MAX_HOURS:-6.0} --ckpt_every 2500 --keep_every 5000 --val_every 2500 \
     --val_subset 512 --workers 8 --host_procs 24 --compile_cache ~/xla_cache
  echo "TRAIN_RC=$?"
} > "$LOG" 2>&1
cp "$LOG" "$SYNC/j4_stdout.log"
echo "J4_DONE $(date -u +%FT%TZ)" >> "$LOG"
cp "$LOG" "$SYNC/j4_stdout.log"
