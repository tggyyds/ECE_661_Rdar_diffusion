#!/bin/bash
# CPU (device=cpu) evaluations of Regression-S s1 ckpt_final (sha 1b72e6f8...), same arguments as the TPU launcher
# (run_batch_e.sh). Hedge / cross-check for the TPU evals; validation only (TEST_LOCK). Reproduce: bash this file
cd ~/ece661
export OMP_NUM_THREADS=24
PY=/home/yt250/miniforge3/envs/lotus2/bin/python
D=/home/yt250/datasets/zjufast
CK=results/ckpt_local/runs/j6_regs_s1/ckpt_final.pt
GAL=12_21_2020_arpg_lab_run2/000000,12_21_2020_ec_hallways_run0/000136,12_21_2020_ec_hallways_run1/000278,2_23_2021_edgar_classroom_run3/000021,2_23_2021_edgar_classroom_run3/000661,2_23_2021_edgar_classroom_run3/001301,2_24_2021_aspen_run5/000040,2_24_2021_aspen_run9/000226
COMMON="--data $D/coloradar_cascade_full_power_doppler_sync60ms --masks $D/coloradar_cascade_obsmask_v1 --latent_cache $D/latent_cache_ae_v1 --ae results/runs/j2_ae_v1_s0/ae_v1_frozen.pt --taus 0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7 --device cpu --host_procs 24"
O=results/batch_e1r_cpu
$PY radar_ldm/scripts/evaluate.py --model tiny --ckpt $CK $COMMON --subset 512 --configs regression --radar correct --gallery "$GAL" --out $O/regs_s1_val512 > $O/regs_s1_val512.log 2>&1 &
$PY radar_ldm/scripts/evaluate.py --model tiny --ckpt $CK $COMMON --configs regression --radar correct --out $O/regs_s1_valfull > $O/regs_s1_valfull.log 2>&1 &
$PY radar_ldm/scripts/evaluate.py --model tiny --ckpt $CK $COMMON --subset 512 --configs regression --radar zero,shuffle --out $O/regs_s1_val512_controls > $O/regs_s1_val512_controls.log 2>&1 &
wait
echo CPU_EVALS_DONE
