#!/bin/bash
# POST-TEST SUPPLEMENTARY (validation only, CPU, $0): DDIM 1/2/5/10/50 + DDPM-1000 for the frozen Tiny-S seeds 0-2.
# Usage: bash radar_ldm/scripts/posttest_sampling_run.sh [seeds]   (outputs: results/posttest/sampling_s<k>/)
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniforge3/envs/lotus2/bin/python}
DS=$HOME/datasets/zjufast
SHARDS=${SHARDS:-6}; THREADS=${THREADS:-24}
GAL=$(python3 -c "import json;print(json.load(open('results/c3/tiny30000_val512/eval_meta.json'))['args']['gallery'])")
declare -A CK=( [0]=results/c3_cpu/inputs/ckpt_step30000.pt
               [1]=results/ckpt_local/runs/j4_tinys_x0cos_s1/ckpt_final.pt
               [2]=results/ckpt_local/runs/j4_tinys_x0cos_s2/ckpt_final.pt )
declare -A SHA=( [0]=779f7f3c8f4d317f19c2461662294f64310053f9a0c1f7c89ebc9015fd616e91
                [1]=e799b21192f09d8682aae8d93d78d6107fbab75ebae43d1eace8c21475553224
                [2]=b1d9477aacb9bbcafeadc66e038300148583f1302e67acfe7e2226c780440539 )
for s in ${1:-0 1 2}; do
  OUT=results/posttest/sampling_s$s; mkdir -p $OUT
  echo "SEED $s start $(date -u +%FT%TZ)"
  for i in $(seq 0 $((SHARDS-1))); do
    nice -n 10 $PY radar_ldm/scripts/posttest_sampling_eval.py --ckpt ${CK[$s]} --expect_sha256 ${SHA[$s]} \
      --ae results/runs/j2_ae_v1_s0/ae_v1_frozen.pt --data $DS/coloradar_cascade_full_power_doppler_sync60ms \
      --masks $DS/coloradar_cascade_obsmask_v1 --latent_cache $DS/latent_cache_ae_v1 --out $OUT \
      --shard $i/$SHARDS --threads $THREADS --host_procs 4 --gallery "$GAL" > $OUT/shard$i.log 2>&1 &
  done
  wait
  echo "SEED $s done $(date -u +%FT%TZ) rc_logs: $(grep -l Traceback $OUT/shard*.log | tr '\n' ' ')"
done
