#!/bin/bash
# C1 (approved 2026-11-10): J3 SD2-Radar-Large evaluation as a standalone, evaluation-only session. No training.
# Order (Gate C revised decision):
#   0. stage validation split only + latent cache + AE-v1; Tiny-S 17.6k checkpoint (sha256 pinned); SD2 weights (sha256)
#   1. SD2 inference correctness: TPU vs CPU reference on 8 fixed validation frames
#   2. SAME fixed 512-frame validation subset (= training-validation subset) for BOTH models, same metric code,
#      tau sweep: SD2-Radar-Large single-step; Tiny-S DDIM-1 + DDIM-5
#   3. batch-1 end-to-end TPU latency + device memory (both models)
#   4. complete validation split for both models (if time)
#   5. zero / shuffled radar controls on the 512-frame subset for both models (if time)
# Hard compute deadline = start + J3_HOURS - 15 min (artifacts persisted before the reservation ends).
# Usage: GIT_SHA=<sha> J3_HOURS=2 nohup bash run_j3_only.sh > ~/j3_launcher.out 2>&1 &
set -u
T_START=$(date +%s)
J3_HOURS=${J3_HOURS:-2}
DEADLINE=$(date -u -d 2026-11-10T16:55:00Z +%s)  # C1 op. bound: reservation ends 17:10:58Z
RUN_ID=j4_tinys_x0cos_s0
SYNC=/mnt/group/runs/$RUN_ID
GC=/mnt/group/runs/gate_c_j3
LOG=~/j3.log
TAUS=0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7
TINY_SHA=dbbdd6c1a879b9faa040c885f2ababd96483f37259cb382af199f2501e469d0d   # ckpt_latest = step 17600 (Gate C)
left() { echo $(( DEADLINE - $(date +%s) )); }
persist() { mkdir -p "$GC"; cp "$LOG" "$GC/j3_stdout.log" 2>/dev/null; cp ~/j3_mem.csv "$GC/" 2>/dev/null; true; }
persist_dir() { mkdir -p "$GC/$2"; for f in "$1"/*; do [ -f "$f" ] && cp "$f" "$GC/$2/"; done; true; }
run_eval() {  # name, min_left_s, args...
  local name=$1 need=$2; shift 2
  if [ "$(left)" -gt "$need" ]; then
    echo "EVAL_START $name $(date -u +%FT%TZ) left_s=$(left)"
    timeout $(( $(left) - 240 )) ~/venv/bin/python ~/radar_ldm/scripts/evaluate.py "$@" --out ~/eval/$name
    echo "EVAL_RC $name=$? $(date -u +%FT%TZ)"; persist_dir ~/eval/$name $name; persist
  else
    echo "EVAL_SKIPPED $name reason=time left_s=$(left)"
  fi
}
{
  echo "J3_ONLY_START $(date -u +%FT%TZ) git=${GIT_SHA:-unknown} deadline_in_s=$(left)"
  touch /tmp/ece661-busy
  bash ~/radar_ldm/scripts/setup_tpu_vm.sh
  source ~/tpu_env.sh
  ulimit -s 524288
  mkdir -p "$GC"
  nohup ~/venv/bin/python ~/radar_ldm/scripts/mem_monitor.py --out ~/j3_mem.csv --sync "$GC" --every 30 --sync_every 300 \
     --match evaluate.py,bench_latency.py,sd2_parity_check.py > ~/mem_monitor.out 2>&1 &
  ~/venv/bin/python ~/radar_ldm/scripts/stage_data.py --src /mnt/group/datasets --dst ~/data --splits validation
  cp -r /mnt/group/datasets/latent_cache_ae_v1 ~/data/
  cp /mnt/group/runs/j2_ae_v1_s0/ae_v1_frozen.pt ~/data/ae_v1_frozen.pt && sha256sum ~/data/ae_v1_frozen.pt
  mkdir -p ~/ck && cp $SYNC/ckpt_latest.pt ~/ck/ckpt_step17600.pt
  echo "$TINY_SHA  $HOME/ck/ckpt_step17600.pt" | sha256sum -c - || { echo "TINY_CKPT_SHA_FAIL -> abort"; persist; exit 3; }
  CK=~/ck/ckpt_step17600.pt
  echo "TINY_CKPT_STEP=$(~/venv/bin/python -c "import torch;print(torch.load('$CK',map_location='cpu',weights_only=False)['step'])")"
  S2=~/sd2; mkdir -p $S2
  cp -r /mnt/group/models/sd2_radar_large/. $S2/ && (cd $S2 && sha256sum -c --quiet SHA256SUMS_ALL) && echo "SD2_SHA256_OK" \
    || { echo "SD2_SHA256_FAIL -> abort"; persist; exit 3; }
  cp ~/pip_freeze.txt "$GC/pip_freeze.txt"
  echo "STAGED $(date -u +%FT%TZ) left_s=$(left)"; persist
  D=~/data/coloradar_cascade_full_power_doppler_sync60ms; M=~/data/coloradar_cascade_obsmask_v1
  SD2ARGS="--sd2_dir $S2/final --lotus_repo $S2/code_bundle --prompt $S2/empty_prompt_embedding.pt"
  TINYARGS="--ckpt $CK --ae $HOME/data/ae_v1_frozen.pt --latent_cache $HOME/data/latent_cache_ae_v1"
  COMMON="--data $D --masks $M --taus $TAUS"
  GAL=$(python3 -c "import json;f=json.load(open('$SYNC/run_meta.json'))['val_frames_list'];print(','.join(f'{s}/{i}' for s,i in f[::64][:8]))")
  NPZ=$D/${GAL%%,*}.npz; NPZ=${NPZ%/*}/range_image_pairs/${NPZ##*/}

  # 1. SD2 inference correctness (TPU vs CPU reference)
  timeout 900 ~/venv/bin/python ~/radar_ldm/scripts/sd2_parity_check.py --data $D --frames "$GAL" $SD2ARGS --device xla \
    --ref $S2/parity_ref_cpu_8frames.npz --out ~/sd2_parity_tpu.json
  echo "PARITY_RC=$?"; cp ~/sd2_parity_tpu.json "$GC/" 2>/dev/null; persist

  # 2. same 512-frame validation subset, both models
  run_eval sd2_val512 600 --model sd2 $SD2ARGS $COMMON --subset 512 --configs single --radar correct --gallery "$GAL"
  run_eval tiny17600_val512 600 --model tiny $TINYARGS $COMMON --subset 512 --configs ddim1,ddim5 --radar correct --gallery "$GAL"

  # 3. latency + device memory
  if [ "$(left)" -gt 600 ]; then
    timeout $(( $(left) < 1500 ? $(left) - 240 : 1200 )) ~/venv/bin/python ~/radar_ldm/scripts/bench_latency.py \
      --tiny_ckpt $CK --ae ~/data/ae_v1_frozen.pt $SD2ARGS --radar_npz $NPZ --out ~/latency_j3.json
    echo "BENCH_RC=$?"; cp ~/latency_j3.json "$GC/" 2>/dev/null; persist
  fi

  # 4. complete validation split, both models (each needs >= 20 min left)
  run_eval sd2_valfull 1200 --model sd2 $SD2ARGS $COMMON --configs single --radar correct
  run_eval tiny17600_valfull 1200 --model tiny $TINYARGS $COMMON --configs ddim1,ddim5 --radar correct

  # 5. radar controls on the 512-frame subset (donor seed 0 = training-validation donors)
  run_eval sd2_val512_controls 600 --model sd2 $SD2ARGS $COMMON --subset 512 --configs single --radar zero,shuffle
  run_eval tiny17600_val512_controls 600 --model tiny $TINYARGS $COMMON --subset 512 --configs ddim1 --radar zero,shuffle
  echo "J3_ONLY_END $(date -u +%FT%TZ) left_s=$(left)"
} > "$LOG" 2>&1
persist
echo "J3_DONE $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))" >> "$LOG"
persist
