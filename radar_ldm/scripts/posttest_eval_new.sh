#!/bin/bash
# POST-TEST SUPPLEMENTARY (validation only, CPU, $0): held-out-validation evaluation of the new TPU-trained checkpoints,
# exactly as POST_TEST_EXPERIMENT_PROTOCOL.md §3-§5 (same frames, order, z_T stream and metric code as sampling_s1).
#   eps : pt_tinys_eps_cos_s1  DDIM 1/2/5/10/50 + DDPM-1000, x0 clamp +-6 (training clamp)   -> results/posttest/eval_eps_s1
#   lin : pt_tinys_x0_lin_s1   DDIM 1/2/5/10/50 + DDPM-1000, no clamp                         -> results/posttest/eval_lin_s1
#   tmp : pt_tinys_tmp3_s1     DDIM-1, DDIM-5 in input modes aligned / repeat / noalign / single -> results/posttest/eval_tmp3_s1_<mode>
#   tmpi: pt_tinys_tmp3i_full_s1 (input-space alignment) DDIM-1, DDIM-5, aligned / noalign / single -> results/posttest/eval_tmp3i_s1_<mode>
# Usage: bash posttest_eval_new.sh "eps lin tmp"   (checkpoints in results/posttest/ckpt/runs/<run>/ckpt_final.pt)
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-$HOME/miniforge3/envs/lotus2/bin/python}
DS=$HOME/datasets/zjufast
SHARDS=${SHARDS:-6}; THREADS=${THREADS:-24}
GAL=$(python3 -c "import json;print(json.load(open('results/c3/tiny30000_val512/eval_meta.json'))['args']['gallery'])")
CK=results/posttest/ckpt/runs
common() {  # out ckpt extra-args...
  local out=$1 ck=$2; shift 2; mkdir -p $out
  [ -f "$ck" ] || { echo "MISSING $ck"; return 1; }
  echo "EVAL $out $(date -u +%FT%TZ) ckpt_sha256=$(sha256sum $ck | cut -d' ' -f1)"
  for i in $(seq 0 $((SHARDS-1))); do
    nice -n 10 $PY radar_ldm/scripts/posttest_sampling_eval.py --ckpt $ck --ae results/runs/j2_ae_v1_s0/ae_v1_frozen.pt \
      --data $DS/coloradar_cascade_full_power_doppler_sync60ms --masks $DS/coloradar_cascade_obsmask_v1 \
      --latent_cache $DS/latent_cache_ae_v1 --out $out --shard $i/$SHARDS --threads $THREADS --host_procs 4 \
      --gallery "$GAL" "$@" > $out/shard$i.log 2>&1 &
  done
  wait
  echo "DONE $out $(date -u +%FT%TZ) tracebacks: $(grep -l Traceback $out/shard*.log | tr '\n' ' ')"
}
for j in ${1:-eps lin tmp}; do
  case $j in
    eps) common results/posttest/eval_eps_s1 $CK/pt_tinys_eps_cos_s1/ckpt_final.pt --x0_clip 6 ;;
    lin) common results/posttest/eval_lin_s1 $CK/pt_tinys_x0_lin_s1/ckpt_final.pt ;;
    tmp) for m in aligned repeat noalign single; do
           common results/posttest/eval_tmp3_s1_$m $CK/pt_tinys_tmp3_s1/ckpt_final.pt --configs ddim1,ddim5 --temporal_mode $m
         done ;;
    tmpi) # input-space temporal full run (PT-E); repeat == single by construction (reported once), so not re-run
         for m in aligned noalign single; do
           common results/posttest/eval_tmp3i_s1_$m $CK/pt_tinys_tmp3i_full_s1/ckpt_final.pt --configs ddim1,ddim5 --temporal_mode $m
         done ;;
  esac
done
