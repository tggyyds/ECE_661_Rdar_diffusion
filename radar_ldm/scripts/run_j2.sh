#!/bin/bash
# J2 on the TPU VM: setup -> stage train+val -> train AE-v1 (time-capped) -> final eval -> persist -> J2_DONE marker.
# Usage: RUN_ID=j2_ae_v1_s0 GIT_SHA=<sha> MAX_HOURS=1.9 bash run_j2.sh
set -u
RUN_ID=${RUN_ID:-j2_ae_v1_s0}
SYNC=/mnt/group/runs/$RUN_ID
mkdir -p "$SYNC"
LOG=~/j2.log
{
  echo "J2_START $(date -u +%FT%TZ) run=$RUN_ID git=${GIT_SHA:-unknown}"
  touch /tmp/ece661-busy
  bash ~/radar_ldm/scripts/setup_tpu_vm.sh
  source ~/tpu_env.sh
  ~/venv/bin/python ~/radar_ldm/scripts/stage_data.py --src /mnt/group/datasets --dst ~/data --splits train,validation
  cp ~/pip_freeze.txt "$SYNC/pip_freeze.txt"
  ~/venv/bin/python ~/radar_ldm/scripts/train_ae.py \
     --data ~/data/coloradar_cascade_full_power_doppler_sync60ms --masks ~/data/coloradar_cascade_obsmask_v1 \
     --out ~/runs/$RUN_ID --sync_dir "$SYNC" --run_id "$RUN_ID" --git_sha "${GIT_SHA:-unknown}" \
     --device xla --batch 32 --max_steps ${MAX_STEPS:-20000} --max_hours ${MAX_HOURS:-1.9} \
     --ckpt_every 1000 --val_every 2000 --workers 8 --compile_cache ~/xla_cache
  echo "TRAIN_RC=$?"
} > "$LOG" 2>&1
cp "$LOG" "$SYNC/j2_stdout.log"
echo "J2_DONE $(date -u +%FT%TZ)" | tee -a "$LOG"
cp "$LOG" "$SYNC/j2_stdout.log"
