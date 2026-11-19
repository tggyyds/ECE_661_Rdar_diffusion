#!/bin/bash
# POST-TEST SUPPLEMENTARY TPU launcher (VM side). NOT AUTHORIZED until the user approves the experiment list and cap.
# One flex TPU v6e-1 session runs the jobs in P_JOBS sequentially (fresh runs only, never a retry):
#   eps : Tiny-S, eps-prediction, cosine          run pt_tinys_eps_cos_s1   (proposal B1: x0 vs eps)
#   lin : Tiny-S, x0-prediction, LINEAR schedule  run pt_tinys_x0_lin_s1    (proposal: noise-schedule comparison)
#   tmp : Tiny-S temporal K=3 (aligned, oracle poses, frame dropout 0.2), x0, cosine  run pt_tinys_tmp3_s1  (optional req.)
#   tmpr: as tmp, but the past-frame warp uses the row gather (--temporal_gather rows; identical values, added
#         2026-11-18 after tmp trained at 16.7 s/step)                                run pt_tinys_tmp3r_s1
#   tmpi: temporal K=3 with INPUT-SPACE alignment: past radar cubes warped on the CPU by the data loader, no device
#         gather (--temporal_gather input; added 2026-11-18 after tmpr ran at 2.2 s/step); 24 loader workers
#                                                                                     run pt_tinys_tmp3i_s1
#   tmpif: tmpi as a full run (user 2026-11-18 "Run it, $9.72 max"): training-time validation every 5 000 steps
#         instead of 2 500 so 30 000 steps fit one 7.2 h session (validation is monitoring only)  run pt_tinys_tmp3i_full_s1
#   tmpifr: RESUME of tmpif (same run, same arguments) from the bucket's ckpt_latest.pt to 30 000 steps, after tmpif hit
#         its session time bound (user 2026-11-18: no cost cap, finish all proposal tasks). The only job allowed to
#         start from existing checkpoints; it aborts if ckpt_latest.pt is missing.
# P_MAX_SPS=<s>: speed gate. The first training record at step >= GATE_STEP (100; the 2026-11-18 run was already at its steady 16.7 s/step by step 50) must show s_per_step <= P_MAX_SPS,
#   otherwise the run is stopped at once (PT_<job>_SPEED_ABORT) so a too-slow run does not use the whole session.
# Every run uses the training arguments of the frozen Tiny-S seed-1 run (j4_tinys_x0cos_s1: width 32, batch 32, fp32,
# 30 000 steps, AdamW 2e-4, EMA 0.999, --opt_device_scalars, seed 1) and changes ONE factor. Memory guard v2.
# Only train/validation are staged; the test split is never staged or read. Nothing is evaluated here except the
# trainer's built-in 512-frame validation; held-out validation evaluation runs later on CPU (posttest_sampling_eval.py).
# P_BENCH=1: after training, TPU latency (posttest_bench.py): temporal model (DDIM-1/5, batch 32) if trained, and the
# frozen Tiny-S s0 checkpoint with DDPM-1000 and DDIM-50 (the only missing latency).
# Usage: P_JOBS="eps lin" P_HOURS=6.5 GIT_SHA=<sha> nohup bash run_posttest_tpu.sh > ~/bd_launcher.out 2>&1 &
# Test hooks (mock only): GROUP_MNT, BD_SETUP, PYV, P_STEPS.
set -u
G=${GROUP_MNT:-/mnt/group}
PYV=${PYV:-$HOME/venv/bin/python}
T_START=$(date +%s)
P_HOURS=${P_HOURS:?}; P_JOBS=${P_JOBS:?}; P_BENCH=${P_BENCH:-0}; P_STEPS=${P_STEPS:-30000}
DEADLINE=$(python3 -c "print(int($T_START + float('$P_HOURS') * 3600 - 15 * 60))")
MIN_S_SINGLE=${MIN_S_SINGLE:-9000}   # 30k single-frame steps: 2.57 h measured incl. validations (s1/s2) -> require 2.5 h
MIN_S_TMP=${MIN_S_TMP:-14400}        # temporal: [S] estimate, see TPU_BUDGET_PROPOSAL.md -> require 4 h
BD=$G/runs/posttest_$(echo $P_JOBS | tr ' ' '_')
LOG=~/bd.log
AE_SHA=af7fcd9fdc37c0078ae92e66f15c2262497f434c625593fdd64a7c68f6046e2e
J4S0_SHA=779f7f3c8f4d317f19c2461662294f64310053f9a0c1f7c89ebc9015fd616e91
left() { echo $(( DEADLINE - $(date +%s) )); }
persist() { mkdir -p "$BD"; cp "$LOG" "$BD/bd_stdout.log" 2>/dev/null; cp ~/bd_mem.csv "$BD/" 2>/dev/null; true; }
D=~/data/coloradar_cascade_full_power_doppler_sync60ms; M=~/data/coloradar_cascade_obsmask_v1
DATA="--data $D --masks $M --ae $HOME/data/ae_v1_frozen.pt --latent_cache $HOME/data/latent_cache_ae_v1"
declare -A RUN=( [eps]=pt_tinys_eps_cos_s1 [lin]=pt_tinys_x0_lin_s1 [tmp]=pt_tinys_tmp3_s1 [tmpr]=pt_tinys_tmp3r_s1 [tmpi]=pt_tinys_tmp3i_s1 [tmpif]=pt_tinys_tmp3i_full_s1 [tmpifr]=pt_tinys_tmp3i_full_s1 )
declare -A FLAGS=( [eps]="--schedule cosine --param eps" [lin]="--schedule linear --param x0"
                   [tmp]="--schedule cosine --param x0 --temporal_frames 3 --temporal_mode aligned --frame_dropout 0.2"
                   [tmpr]="--schedule cosine --param x0 --temporal_frames 3 --temporal_mode aligned --frame_dropout 0.2 --temporal_gather rows"
                   [tmpi]="--schedule cosine --param x0 --temporal_frames 3 --temporal_mode aligned --frame_dropout 0.2 --temporal_gather input"
                   [tmpif]="--schedule cosine --param x0 --temporal_frames 3 --temporal_mode aligned --frame_dropout 0.2 --temporal_gather input"
                   [tmpifr]="--schedule cosine --param x0 --temporal_frames 3 --temporal_mode aligned --frame_dropout 0.2 --temporal_gather input" )
declare -A WORKERS=( [tmpi]=24 [tmpif]=24 [tmpifr]=24 )
# tmpifr validates only at step 30 000 (after the last guarded step): in tmpif the memory guard's decline check (baseline
# - 30 GB) tripped at step 20 100 on the post-validation transient (76.97 vs 77.34 GB; steady state ~91 GB), not on a
# sustained decline. Training-time validation is monitoring only; guard thresholds are unchanged.
declare -A VALEVERY=( [tmpif]=5000 [tmpifr]=10000 )
MIN_S_RESUME=${MIN_S_RESUME:-3600}   # input-space alignment costs ~0.22 s CPU per sample (measured) -> more loader workers
P_MAX_SPS=${P_MAX_SPS:-}; GATE_STEP=${GATE_STEP:-100}; GATE_POLL=${GATE_POLL:-60}
speed_gate() {  # job, trainer subshell pid: stop the run if the first record at step >= GATE_STEP is too slow
  local j=$1 tp=$2 rec st sps
  while kill -0 $tp 2>/dev/null; do
    rec=$(grep -v '"event"' ~/runs/${RUN[$j]}/train_log.jsonl 2>/dev/null | grep '"s_per_step"' | \
          python3 -c "import json,sys
for l in sys.stdin:
    d=json.loads(l)
    if d.get('step',0)>=$GATE_STEP: print(d['step'],d['s_per_step']); break" 2>/dev/null)
    if [ -n "$rec" ]; then
      st=${rec% *}; sps=${rec#* }
      if python3 -c "import sys;sys.exit(0 if $sps>$P_MAX_SPS else 1)"; then
        echo "PT_${j}_SPEED_ABORT step=$st s_per_step=$sps > $P_MAX_SPS"
        pkill -TERM -f -- "--run_id ${RUN[$j]} " ; sleep 5; pkill -KILL -f -- "--run_id ${RUN[$j]} "; kill $tp 2>/dev/null
      else echo "PT_${j}_SPEED_OK step=$st s_per_step=$sps <= $P_MAX_SPS"; fi
      return
    fi
    sleep $GATE_POLL
  done
}
train() {  # job, max_hours
  $PYV ~/radar_ldm/scripts/train_ldm.py $DATA \
     --out ~/runs/${RUN[$1]} --sync_dir $G/runs/${RUN[$1]} --run_id "${RUN[$1]}" --job "PT_$1" --git_sha "${GIT_SHA:-unknown}" \
     --device xla --mode diffusion --width 32 ${FLAGS[$1]} --batch 32 --precision fp32 \
     --max_steps $P_STEPS --max_hours "$2" --ckpt_every 2500 --keep_every 5000 --val_every ${VALEVERY[$1]:-2500} \
     --val_subset 512 --workers ${WORKERS[$1]:-8} --host_procs 24 --compile_cache ~/xla_cache --opt_device_scalars --guard_version v2 --seed 1
}
finish_run() {
  for f in ~/runs/$1/*.json ~/runs/$1/*.jsonl ~/runs/$1/val_step*.csv; do [ -f "$f" ] && cp "$f" $G/runs/$1/; done
  for f in $G/runs/$1/ckpt_step*.pt $G/runs/$1/ckpt_final.pt; do
    [ -f "$f" ] && echo "KEPT $1 $(basename $f) $(sha256sum $f | cut -d' ' -f1)"; done
  grep -h '"event"' ~/runs/$1/train_log.jsonl 2>/dev/null | grep -E 'HOST_MEMORY|NON_FINITE|GUARD|mem_baseline' | cut -c1-300 | tail -6
  echo "LAST_STEP $1 $(grep -h '"step"' ~/runs/$1/train_log.jsonl 2>/dev/null | grep -v event | tail -1 | cut -c1-200)"
}
{
  echo "BD_START $(date -u +%FT%TZ) git=${GIT_SHA:-unknown} jobs='$P_JOBS' hours=$P_HOURS deadline_in_s=$(left) POST_TEST_SUPPLEMENTARY"
  touch /tmp/ece661-busy
  for j in $P_JOBS; do case "$j" in eps|lin|tmp|tmpr|tmpi|tmpif|tmpifr) ;; *) echo "ABORT unknown job $j"; persist; exit 2;; esac; done
  (cd ~/radar_ldm && sha256sum -c --quiet CODE_SHA256SUMS) || { echo "ABORT code checksum mismatch"; persist; exit 2; }
  echo "CODE_SHA256SUMS ok"
  for marker in opt_device_scalars guard_version temporal_frames r_float HOST_MEMORY_LOW NON_FINITE; do
    grep -q "$marker" ~/radar_ldm/scripts/train_ldm.py || { echo "ABORT '$marker' not in train_ldm.py"; persist; exit 2; }
  done
  for j in $P_JOBS; do
    if [ "$j" = tmpifr ]; then
      [ -f $G/runs/${RUN[$j]}/ckpt_latest.pt ] || { echo "ABORT resume job $j: $G/runs/${RUN[$j]}/ckpt_latest.pt missing"; persist; exit 2; }
      echo "RESUME_FROM $(sha256sum $G/runs/${RUN[$j]}/ckpt_latest.pt | cut -d' ' -f1)"
    elif ls $G/runs/${RUN[$j]}/ckpt_*.pt >/dev/null 2>&1; then echo "ABORT $G/runs/${RUN[$j]} already has checkpoints (no resume/retry in this launcher)"; persist; exit 2; fi
  done
  echo "FRESH_RUN_DIRS ok"
  ${BD_SETUP:-bash $HOME/radar_ldm/scripts/setup_tpu_vm.sh}
  [ -f ~/tpu_env.sh ] && source ~/tpu_env.sh
  ulimit -s 524288
  mkdir -p "$BD" ~/eval
  nohup $PYV ~/radar_ldm/scripts/mem_monitor.py --out ~/bd_mem.csv --sync "$BD" --every 30 --sync_every 300 \
     --match train_ldm.py,posttest_bench.py > ~/mem_monitor.out 2>&1 &
  $PYV ~/radar_ldm/scripts/stage_data.py --src $G/datasets --dst ~/data --splits train,validation
  [ -e ~/data/coloradar_cascade_full_power_doppler_sync60ms/splits.json ] || { echo "ABORT staging"; persist; exit 3; }
  test -d ~/data/coloradar_cascade_full_power_doppler_sync60ms/$(python3 -c "import json;print(json.load(open('$D/splits.json'))['sequences']['test'][0])") \
    && { echo "ABORT test sequences staged"; persist; exit 3; }
  cp -r $G/datasets/latent_cache_ae_v1 ~/data/ && echo "cache files: $(ls ~/data/latent_cache_ae_v1 | wc -l)"
  cp $G/runs/j2_ae_v1_s0/ae_v1_frozen.pt ~/data/ae_v1_frozen.pt
  echo "$AE_SHA  $HOME/data/ae_v1_frozen.pt" | sha256sum -c - || { echo "ABORT AE sha mismatch"; persist; exit 3; }
  $PYV -m pip freeze > "$BD/pip_freeze.txt" 2>/dev/null
  echo "STAGED $(date -u +%FT%TZ) left_s=$(left)"; persist
  TMP_OK=0; TMP_RUN=
  for j in $P_JOBS; do
    need=$MIN_S_SINGLE; case $j in tmp|tmpr|tmpi|tmpif) need=$MIN_S_TMP;; tmpifr) need=$MIN_S_RESUME;; esac
    AVAIL=$(( $(left) - 600 )); [ "$P_BENCH" = 1 ] && AVAIL=$(( AVAIL - 1500 ))
    if [ $AVAIL -lt $need ]; then echo "PT_${j}_SKIPPED reason=time avail_s=$AVAIL < $need"; persist; continue; fi
    MAXH=$(python3 -c "print(round($AVAIL / 3600, 3))")
    mkdir -p $G/runs/${RUN[$j]}
    echo "PT_${j}_START $(date -u +%FT%TZ) run=${RUN[$j]} max_hours=$MAXH"
    if [ -n "$P_MAX_SPS" ]; then
      train $j "$MAXH" & TP=$!
      speed_gate $j $TP
      wait $TP; RC=$?
    else
      train $j "$MAXH"; RC=$?
    fi
    echo "PT_${j}_TRAIN_RC=$RC $(date -u +%FT%TZ) left_s=$(left)"
    finish_run ${RUN[$j]}; persist
    [ $RC -ne 0 ] && echo "PT_${j}_STOPPED rc=$RC (guard or error): no retry"
    [ $RC -eq 0 ] && case $j in tmp|tmpr|tmpi|tmpif|tmpifr) TMP_OK=1; TMP_RUN=${RUN[$j]};; esac
  done
  if [ "$P_BENCH" = 1 ] && [ "$(left)" -gt 900 ]; then
    FR=12_21_2020_ec_hallways_run0/000136   # second gallery frame; first gallery frame is a sequence start (no past)
    if [ $TMP_OK = 1 ]; then
      timeout $(( $(left) - 300 )) $PYV ~/radar_ldm/scripts/posttest_bench.py --ckpt $G/runs/$TMP_RUN/ckpt_final.pt \
        --ae ~/data/ae_v1_frozen.pt --data $D --frame $FR --samplers ddim1,ddim5 --batch32 --out ~/eval/latency_tmp3.json
      echo "BENCH_RC tmp=$?"; cp ~/eval/latency_tmp3.json $BD/ 2>/dev/null
    fi
    cp $G/runs/j4_tinys_x0cos_s0/ckpt_step30000.pt ~/data/j4s0.pt && echo "$J4S0_SHA  $HOME/data/j4s0.pt" | sha256sum -c - && \
    timeout $(( $(left) - 120 )) $PYV ~/radar_ldm/scripts/posttest_bench.py --ckpt ~/data/j4s0.pt \
        --ae ~/data/ae_v1_frozen.pt --data $D --frame $FR --samplers ddim1,ddim50,ddpm1000 --out ~/eval/latency_tinys_s0_ddpm.json
    echo "BENCH_RC tinys_s0=$?"; cp ~/eval/latency_tinys_s0_ddpm.json $BD/ 2>/dev/null
  fi
  echo "BD_END $(date -u +%FT%TZ) left_s=$(left)"
  rm -f /tmp/ece661-busy
} > "$LOG" 2>&1
persist
echo "BD_DONE $(date -u +%FT%TZ) elapsed_s=$(( $(date +%s) - T_START ))" >> "$LOG"
persist
