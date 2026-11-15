#!/bin/bash
# CPU-only integration runs of the real train_ldm.py on XLA-CPU (torch / torch_xla 2.9.0) for the v2 memory guard.
# Harness: radar_ldm/tests/xla_cpu_guard_wrapper.py (shortens step constants only; host_mem() profile by step).
# Outputs (logs, rc) are copied to results/guard_v2_tests/integration/<name>/; run dirs (with checkpoints) in $W.
#   H   v2, held-compile memory profile, validation at 100 (compile after the freeze)   -> expect rc 0
#   L   v2, held profile then leak after the freeze                                       -> expect HOST_MEMORY_DECLINE, rc 1
#   DN  default (no guard flag), new code;  DO  same with the pre-v2 code (f1256be)       -> identical events
#   EN  --guard_baseline_after_ema (alias v1-ema), new code; EO same with the pre-v2 code -> identical events
set -u
REPO=/home/yt250/ece661
W=${W:?scratch dir}
XPY=${XPY:?python with torch_xla}
HEAD_SCRIPTS=${HEAD_SCRIPTS:?pre-v2 scripts dir}
OUT=$REPO/results/guard_v2_tests/integration
mkdir -p $W $OUT
export LD_LIBRARY_PATH=/home/yt250/miniforge3/envs/lotus2/lib PJRT_DEVICE=CPU OMP_NUM_THREADS=32
COMMON="--data /home/yt250/datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms \
 --masks /home/yt250/datasets/zjufast/coloradar_cascade_obsmask_v1 --ae $REPO/results/runs/j2_ae_v1_s0/ae_v1_frozen.pt \
 --latent_cache /home/yt250/datasets/zjufast/latent_cache_ae_v1 --device xla --mode regression --width 32 \
 --schedule cosine --param x0 --batch 32 --precision fp32 --ckpt_every 2500 --keep_every 5000 --val_subset 32 \
 --workers 4 --host_procs 8 --limit_train 256 --opt_device_scalars --seed 1 --ema_start 20"
WRAP=$REPO/radar_ldm/tests/xla_cpu_guard_wrapper.py
run() {  # name env... -- args...
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  rm -rf $W/$name; mkdir -p $W/$name $OUT/$name
  env "${envs[@]}" timeout 10800 $XPY $WRAP $COMMON --out $W/$name --run_id GV2_$name "$@" > $W/$name.out 2>&1
  local rc=$?
  echo "rc=$rc" > $OUT/$name/rc.txt
  cp $W/$name.out $OUT/$name/stdout.log
  cp $W/$name/train_log.jsonl $OUT/$name/ 2>/dev/null
  cp $W/$name/early_checks*.json $OUT/$name/ 2>/dev/null
  ls -la $W/$name > $OUT/$name/run_dir_listing.txt
}
run H  SHORT=1 LOG10=1 MEM=held -- --guard_version v2 --val_every 100 --max_steps 120 &
run L  SHORT=1 LOG10=1 MEM=leak -- --guard_version v2 --val_every 5000 --max_steps 140 &
run DN MEM=const -- --val_every 5000 --max_steps 110 &
run DO MEM=const TRAIN_DIR=$HEAD_SCRIPTS -- --val_every 5000 --max_steps 110 &
run EN SHORT=1 MEM=const -- --guard_baseline_after_ema --val_every 5000 --max_steps 110 &
run EO SHORT=1 MEM=const TRAIN_DIR=$HEAD_SCRIPTS -- --guard_baseline_after_ema --val_every 5000 --max_steps 110 &
wait
echo ALL_DONE
