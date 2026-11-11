#!/bin/bash
# C3 (approved 2026-11-10: "one short TPU session"): evaluation only, no training, SD2 weights read-only.
# Order:
#   0. stage validation split + latent cache + AE-v1; Tiny-S 30k checkpoint (sha256 pinned); SD2 weights (sha256);
#      env fix found in C1 (accelerate 1.14.0 --no-deps, psutil, pyyaml) so diffusers can load SD2 safetensors
#   1. VALID batch-1 / batch-32 TPU latency + device memory (fixed bench_latency.py: outputs held across the XLA sync,
#      e2e copies the result to host, per-call XLA execution count; "valid": false if nothing executed)
#   2. Tiny-S 30k on the fixed 512-frame validation subset, DDIM-1 + DDIM-5, tau grid (same command as C1's tiny17600)
#   3. Tiny-S 30k on the complete validation split (if time)
#   4. bounded DDIM diagnostic (ddim_diag.py; if time): per-step x0 error, DDIM-1/2/5/10 eta 0 + DDIM-5/10 eta 1
#   5. Tiny-S 30k zero / shuffled radar controls on the 512 frames (if time)
#   SD2-Radar-Large quality is NOT re-run: weights, frames, metric code unchanged and inference deterministic -> C1 results.
# Hard compute deadline = start + C3_MIN minutes - 15 min.
# Usage: GIT_SHA=<sha> C3_MIN=90 nohup bash run_c3.sh > ~/c3_launcher.out 2>&1 &
set -u
T_START=$(date +%s)
C3_MIN=${C3_MIN:-90}
DEADLINE=$(( T_START + C3_MIN*60 - 15*60 ))
RUN_ID=j4_tinys_x0cos_s0
SYNC=/mnt/group/runs/$RUN_ID
GC=/mnt/group/runs/gate_c3
LOG=~/c3.log
TAUS=0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7
TINY_SHA=779f7f3c8f4d317f19c2461662294f64310053f9a0c1f7c89ebc9015fd616e91   # ckpt_step30000.pt (C2)
left() { echo $(( DEADLINE - $(date +%s) )); }
persist() { mkdir -p "$GC"; cp "$LOG" "$GC/c3_stdout.log" 2>/dev/null; cp ~/c3_mem.csv "$GC/" 2>/dev/null; true; }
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
  echo "C3_START $(date -u +%FT%TZ) git=${GIT_SHA:-unknown} deadline_in_s=$(left)"
  touch /tmp/ece661-busy
  bash ~/radar_ldm/scripts/setup_tpu_vm.sh
  ~/venv/bin/pip -q install --no-deps "accelerate==1.14.0" psutil pyyaml 2>&1 | tail -1
  source ~/tpu_env.sh
  ulimit -s 524288
  mkdir -p "$GC"
  ~/venv/bin/pip list 2>/dev/null | grep -iE "^(torch|torch-xla|diffusers|safetensors|accelerate|huggingface-hub|libtpu) " > "$GC/pip_versions.txt"
  nohup ~/venv/bin/python ~/radar_ldm/scripts/mem_monitor.py --out ~/c3_mem.csv --sync "$GC" --every 30 --sync_every 300 \
     --match evaluate.py,bench_latency.py > ~/mem_monitor.out 2>&1 &
  ~/venv/bin/python ~/radar_ldm/scripts/stage_data.py --src /mnt/group/datasets --dst ~/data --splits validation
  cp -r /mnt/group/datasets/latent_cache_ae_v1 ~/data/
  cp /mnt/group/runs/j2_ae_v1_s0/ae_v1_frozen.pt ~/data/ae_v1_frozen.pt && sha256sum ~/data/ae_v1_frozen.pt
  mkdir -p ~/ck && cp $SYNC/ckpt_step30000.pt ~/ck/ckpt_step30000.pt
  echo "$TINY_SHA  $HOME/ck/ckpt_step30000.pt" | sha256sum -c - || { echo "TINY_CKPT_SHA_FAIL -> abort"; persist; exit 3; }
  CK=~/ck/ckpt_step30000.pt
  echo "TINY_CKPT_STEP=$(~/venv/bin/python -c "import torch;print(torch.load('$CK',map_location='cpu',weights_only=False)['step'])")"
  S2=~/sd2; mkdir -p $S2
  cp -r /mnt/group/models/sd2_radar_large/. $S2/ && (cd $S2 && sha256sum -c --quiet SHA256SUMS_ALL) && echo "SD2_SHA256_OK" \
    || { echo "SD2_SHA256_FAIL -> abort"; persist; exit 3; }
  ~/venv/bin/python -c "import sys; from diffusers import UNet2DConditionModel; print('SAFETENSORS_TORCH_LOADED', 'safetensors.torch' in sys.modules)" 2>&1 | tail -1
  echo "STAGED $(date -u +%FT%TZ) left_s=$(left)"; persist
  D=~/data/coloradar_cascade_full_power_doppler_sync60ms; M=~/data/coloradar_cascade_obsmask_v1
  SD2ARGS="--sd2_dir $S2/final --lotus_repo $S2/code_bundle --prompt $S2/empty_prompt_embedding.pt"
  TINYARGS="--ckpt $CK --ae $HOME/data/ae_v1_frozen.pt --latent_cache $HOME/data/latent_cache_ae_v1"
  COMMON="--data $D --masks $M --taus $TAUS"
  GAL=$(python3 -c "import json;f=json.load(open('$SYNC/run_meta.json'))['val_frames_list'];print(','.join(f'{s}/{i}' for s,i in f[::64][:8]))")
  NPZ=$D/${GAL%%,*}.npz; NPZ=${NPZ%/*}/range_image_pairs/${NPZ##*/}

  # 1. valid latency + device memory (both models)
  timeout $(( $(left) < 1800 ? $(left) - 240 : 1500 )) ~/venv/bin/python ~/radar_ldm/scripts/bench_latency.py \
    --tiny_ckpt $CK --ae ~/data/ae_v1_frozen.pt $SD2ARGS --radar_npz $NPZ --out ~/latency_fixed.json
  echo "BENCH_RC=$?"; cp ~/latency_fixed.json "$GC/" 2>/dev/null; persist
  python3 -c "
import json; d=json.load(open('$HOME/latency_fixed.json'))
for m in ('tiny','sd2_radar_large'):
    for k,v in d.get(m,{}).items():
        if isinstance(v,dict) and 'median_ms' in v: print('LAT',m,k,round(v['median_ms'],2),'exec/call',v.get('xla_executions_per_call'),'valid',v.get('valid'))
    print('MEM',m,d.get(m,{}).get('device_memory_after'))" 2>&1

  # 2. Tiny-S 30k, same 512-frame subset, tau grid
  run_eval tiny30000_val512 600 --model tiny $TINYARGS $COMMON --subset 512 --configs ddim1,ddim5 --radar correct --gallery "$GAL"
  # 3. complete validation split
  run_eval tiny30000_valfull 1500 --model tiny $TINYARGS $COMMON --configs ddim1,ddim5 --radar correct
  # 4. bounded DDIM diagnostic (if time): per-step x0 error + final OR metrics, DDIM-1/2/5/10 eta 0, DDIM-5/10 eta 1
  if [ "$(left)" -gt 900 ]; then
    echo "DIAG_START $(date -u +%FT%TZ) left_s=$(left)"
    timeout $(( $(left) - 240 )) ~/venv/bin/python ~/radar_ldm/scripts/ddim_diag.py --data $D --masks $M \
      --latent_cache $HOME/data/latent_cache_ae_v1 --ckpt $CK --ae $HOME/data/ae_v1_frozen.pt --out ~/eval/tiny30000_ddim_diag
    echo "DIAG_RC=$? $(date -u +%FT%TZ)"; persist_dir ~/eval/tiny30000_ddim_diag tiny30000_ddim_diag; persist
  else
    echo "DIAG_SKIPPED reason=time left_s=$(left)"
  fi
  # 5. controls (donor seed 0 = training-validation donors)
  run_eval tiny30000_val512_controls 600 --model tiny $TINYARGS $COMMON --subset 512 --configs ddim1 --radar zero,shuffle
  echo "C3_END $(date -u +%FT%TZ) left_s=$(left)"
} > "$LOG" 2>&1
persist
echo "C3_DONE $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))" >> "$LOG"
persist
