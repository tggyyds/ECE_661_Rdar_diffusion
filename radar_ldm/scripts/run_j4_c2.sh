#!/bin/bash
# Gate C / C2 (conditionally approved 2026-11-10): ONE flex TPU v6e-1 session, <= 2.5 h, quote <= $3.40.
# Continue J4 (Tiny-S x0/cosine/seed 0) from the bucket checkpoint at step 17 600 toward 30 000 with the C2 memory fixes
# (commit 4796e51: validation subset cached in host RAM with 0 workers, shuffled radar from the same cache, gc+malloc_trim,
# persistent XLA compile cache in the bucket, per-phase validation memory logging).
# Model, data, objectives, optimiser, checkpoint and validation protocol are unchanged; args are IDENTICAL to the earlier
# J4 segments except --max_hours (a wall-clock bound, not a hyper-parameter).
# Memory guards inside train_ldm.py are unchanged (20 GB available floor; >30 GB decline vs the step-(start+1000) baseline
# -> checkpoint + stop). If a guard fires, this script stops; it NEVER retries the paid run.
# Checkpoints: ckpt_latest every 2500 steps; ckpt_step20000/25000/30000 kept (--keep_every 5000), all synced to the bucket.
# Usage: GIT_SHA=<sha> nohup bash run_j4_c2.sh > ~/c2_launcher.out 2>&1 &
set -u
T_START=$(date +%s)
DEADLINE=$(( T_START + 2*3600 + 30*60 - 15*60 ))   # 15 min margin before the 2.5 h reservation ends
RUN_ID=j4_tinys_x0cos_s0
SYNC=/mnt/group/runs/$RUN_ID
C2=/mnt/group/runs/gate_c2
LOG=~/c2.log
EXPECT_STEP=17600
EXPECT_SHA=dbbdd6c1a879b9faa040c885f2ababd96483f37259cb382af199f2501e469d0d
persist() { mkdir -p "$C2"; cp "$LOG" "$C2/c2_stdout.log" 2>/dev/null; cp ~/c2_mem.csv "$C2/" 2>/dev/null; true; }
{
  echo "C2_START $(date -u +%FT%TZ) git=${GIT_SHA:-unknown}"
  touch /tmp/ece661-busy
  # ---- 0. code integrity: the deployed tree must match the committed files (incl. the 4796e51 memory fixes) -----------
  if [ -f ~/radar_ldm/CODE_SHA256SUMS ]; then
    (cd ~/radar_ldm && sha256sum -c --quiet CODE_SHA256SUMS) || { echo "ABORT code checksum mismatch"; persist; exit 2; }
    echo "CODE_SHA256SUMS ok"
  else
    echo "ABORT CODE_SHA256SUMS missing"; persist; exit 2
  fi
  for marker in val_cache_built release_host_memory compile_cache_restore mem_phase; do
    grep -q "$marker" ~/radar_ldm/scripts/train_ldm.py || { echo "ABORT memory fix '$marker' not in train_ldm.py"; persist; exit 2; }
  done
  bash ~/radar_ldm/scripts/setup_tpu_vm.sh
  source ~/tpu_env.sh
  ulimit -s 524288
  mkdir -p "$SYNC" "$C2"
  nohup ~/venv/bin/python ~/radar_ldm/scripts/mem_monitor.py --out ~/c2_mem.csv --sync "$C2" --every 30 --sync_every 300 \
     --match train_ldm.py > ~/mem_monitor.out 2>&1 &
  echo "MEM_MONITOR_PID=$!"
  # ---- 1. starting checkpoint must be exactly the step-17600 checkpoint ---------------------------------------------
  GOT_SHA=$(sha256sum "$SYNC/ckpt_latest.pt" | cut -d' ' -f1)
  echo "BUCKET_CKPT_LATEST_SHA256=$GOT_SHA"
  [ "$GOT_SHA" = "$EXPECT_SHA" ] || { echo "ABORT bucket ckpt_latest is not the step-$EXPECT_STEP checkpoint"; persist; exit 3; }
  ~/venv/bin/python ~/radar_ldm/scripts/stage_data.py --src /mnt/group/datasets --dst ~/data --splits train,validation
  cp -r /mnt/group/datasets/latent_cache_ae_v1 ~/data/ && echo "cache files: $(ls ~/data/latent_cache_ae_v1 | wc -l)"
  cp /mnt/group/runs/j2_ae_v1_s0/ae_v1_frozen.pt ~/data/ae_v1_frozen.pt && sha256sum ~/data/ae_v1_frozen.pt
  ~/venv/bin/pip freeze > "$C2/pip_freeze.txt" 2>/dev/null
  echo "BUCKET_XLA_CACHE_KEYS: $(ls $SYNC/xla_cache 2>/dev/null | tr '\n' ' ')"
  echo "STAGED $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))"
  persist

  # ---- 2. J4 continuation -------------------------------------------------------------------------------------------
  MAXH=$(python3 -c "print(round(max(0.1, ($DEADLINE - $(date +%s)) / 3600), 3))")
  echo "J4_C2_START $(date -u +%FT%TZ) max_hours=$MAXH"
  ~/venv/bin/python ~/radar_ldm/scripts/train_ldm.py \
     --data ~/data/coloradar_cascade_full_power_doppler_sync60ms --masks ~/data/coloradar_cascade_obsmask_v1 \
     --ae ~/data/ae_v1_frozen.pt --latent_cache ~/data/latent_cache_ae_v1 \
     --out ~/runs/$RUN_ID --sync_dir "$SYNC" --run_id "$RUN_ID" --job J4 --git_sha "${GIT_SHA:-unknown}" \
     --device xla --mode diffusion --width 32 --schedule cosine --param x0 --batch 32 --precision fp32 \
     --max_steps 30000 --max_hours "$MAXH" --ckpt_every 2500 --keep_every 5000 --val_every 2500 \
     --val_subset 512 --workers 8 --host_procs 24 --compile_cache ~/xla_cache
  RC=$?
  echo "TRAIN_RC=$RC"
  echo "J4_C2_END $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))"
  for f in train_log.jsonl run_meta_resume$EXPECT_STEP.json early_checks_resume$EXPECT_STEP.json final_metrics.json; do
    [ -f ~/runs/$RUN_ID/$f ] && cp ~/runs/$RUN_ID/$f "$SYNC/"
  done
  ls -la "$SYNC"/ckpt_*.pt
  for s in 20000 25000 30000; do [ -f "$SYNC/ckpt_step$s.pt" ] && echo "KEPT ckpt_step$s.pt $(sha256sum $SYNC/ckpt_step$s.pt | cut -d' ' -f1)"; done
  grep -h 'val_mem\|HOST_MEMORY\|post_compile_trim_diag\|compile_cache_saved\|val_cache_built' ~/runs/$RUN_ID/train_log.jsonl | cut -c1-400 | tail -25
  sleep 35; persist
  if [ $RC -ne 0 ]; then echo "C2_STOPPED rc=$RC (no retry; report memory behaviour)"; else echo "C2_DONE"; fi
  touch "$C2/C2_FINISHED"
  rm -f /tmp/ece661-busy
} 2>&1 | tee -a "$LOG"
persist
