#!/bin/bash
# Claim C CPU runs, seed 1 (frozen protocol 4ff4b46; identical arguments to run_s0.sh, only checkpoints/outputs differ).
# Inputs: sha-verified ckpt_final.pt copies fetched from the E1 recovery session (batch_d_local.sh FETCH_CKPTS).
# Reproduce: bash results/claim_c/run_s1.sh
set -e
cd ~/ece661
export OMP_NUM_THREADS=32
PY=/home/yt250/miniforge3/envs/lotus2/bin/python
COMMON="--ae results/runs/j2_ae_v1_s0/ae_v1_frozen.pt --data /home/yt250/datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms --masks /home/yt250/datasets/zjufast/coloradar_cascade_obsmask_v1 --latent_cache /home/yt250/datasets/zjufast/latent_cache_ae_v1 --host_procs 48"
RS=results/ckpt_local/runs/j6_regs_s1/ckpt_final.pt
TS=results/ckpt_local/runs/j4_tinys_x0cos_s1/ckpt_final.pt
for f in $RS $TS; do test -s $f || { echo "missing $f"; exit 1; }; done
$PY radar_ldm/scripts/claim_c_cpu.py $COMMON --ckpt $RS --out results/claim_c/regs_s1 --save_pred results/claim_c_preds/regs_s1 > results/claim_c/regs_s1.log 2>&1
$PY radar_ldm/scripts/claim_c_cpu.py $COMMON --ckpt $TS --k 8 --steps 1 --out results/claim_c/tinys_ddim1_s1 --save_pred results/claim_c_preds/tinys_ddim1_s1 > results/claim_c/tinys_ddim1_s1.log 2>&1
$PY radar_ldm/scripts/claim_c_cpu.py $COMMON --ckpt $TS --k 1 --steps 5 --out results/claim_c/tinys_ddim5_s1 --save_pred results/claim_c_preds/tinys_ddim5_s1 > results/claim_c/tinys_ddim5_s1.log 2>&1
echo CLAIMC_S1_DONE
