#!/bin/bash
# Seed-2 Tiny-S Claim C runs launched in parallel (same frozen arguments as run_s2.sh lines 2-3; only the scheduling differs).
cd ~/ece661
export OMP_NUM_THREADS=32
PY=/home/yt250/miniforge3/envs/lotus2/bin/python
COMMON="--ae results/runs/j2_ae_v1_s0/ae_v1_frozen.pt --data /home/yt250/datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms --masks /home/yt250/datasets/zjufast/coloradar_cascade_obsmask_v1 --latent_cache /home/yt250/datasets/zjufast/latent_cache_ae_v1 --host_procs 48"
TS=results/ckpt_local/runs/j4_tinys_x0cos_s2/ckpt_final.pt
test -s $TS || { echo "missing $TS"; exit 1; }
$PY radar_ldm/scripts/claim_c_cpu.py $COMMON --ckpt $TS --k 8 --steps 1 --out results/claim_c/tinys_ddim1_s2 --save_pred results/claim_c_preds/tinys_ddim1_s2 > results/claim_c/tinys_ddim1_s2.log 2>&1 &
$PY radar_ldm/scripts/claim_c_cpu.py $COMMON --ckpt $TS --k 1 --steps 5 --out results/claim_c/tinys_ddim5_s2 --save_pred results/claim_c_preds/tinys_ddim5_s2 > results/claim_c/tinys_ddim5_s2.log 2>&1 &
wait
echo CLAIMC_S2_TINYS_DONE
