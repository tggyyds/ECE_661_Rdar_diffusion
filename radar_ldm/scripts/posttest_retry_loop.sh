#!/bin/bash
# Bounded retry of ONE approved post-test TPU session (user: "retry", then "continue", 2026-11-16).
# Runs posttest_local.sh at most MAX_PASSES times, GAP_MIN minutes apart, over the five approved zones.
# Stops for good after the first pass that reaches SSH_READY (session ran: at most ONE paid session per call,
# so the approved per-session quote cap - and the $18.91 total - cannot be exceeded), or after MAX_PASSES.
# Round 2 approved by the user 2026-11-17 ("Retry TPU, 4 passes"; same zones, same caps): run with TAG=r2.
# Usage: SESSION=pta|ptb bash posttest_retry_loop.sh   (all other settings fixed below, as approved)
set -u
cd "$(dirname "$0")"
R=/home/yt250/ece661/results/posttest
A=${ARCHIVE:?}
MAX_PASSES=${MAX_PASSES:-4}; GAP_MIN=${GAP_MIN:-90}; TAG=${TAG:-}  # TAG=r2 etc. keeps earlier rounds' pass logs
export ZONES="europe-west4-a southamerica-west1-a us-east5-a us-east5-b us-central1-b" MAX_OPEN=2 VM_SCRIPT=run_posttest_tpu.sh \
       FETCH_J4=0 CKPT_DIR=$R/ckpt ARCHIVE=$A SHA=e3811e5
case ${SESSION:?} in
  pta) export QUOTE_MAX=8.78 HOURS=6.5 PURPOSE=posttest-eps-lin VM_ENV='P_JOBS="eps lin" P_HOURS=6.5' \
         RUNS="pt_tinys_eps_cos_s1 pt_tinys_x0_lin_s1" FETCH_CKPTS="runs/pt_tinys_eps_cos_s1/ckpt_final.pt runs/pt_tinys_x0_lin_s1/ckpt_final.pt" \
         RESULTS=$R/tpu_pta ;;
  ptb) export QUOTE_MAX=10.13 HOURS=7.5 PURPOSE=posttest-temporal VM_ENV='P_JOBS="tmp" P_HOURS=7.5 P_BENCH=1' \
         RUNS="pt_tinys_tmp3_s1" FETCH_CKPTS="runs/pt_tinys_tmp3_s1/ckpt_final.pt" RESULTS=$R/tpu_ptb ;;
  *) echo "SESSION must be pta or ptb"; exit 2 ;;
esac
L=$RESULTS/retry_loop.log
for n in $(seq 1 $MAX_PASSES); do
  if [ $n -gt 1 ]; then
    echo "$(date -u +%FT%TZ) LOOP pass $n/$MAX_PASSES: waiting $GAP_MIN min" >> $L
    sleep $((GAP_MIN * 60))
  fi
  OUT=$RESULTS/orchestrator_loop$TAG$n.log
  echo "$(date -u +%FT%TZ) LOOP$TAG pass $n start -> $OUT" >> $L
  bash posttest_local.sh > $OUT 2>&1; rc=$?
  echo "$(date -u +%FT%TZ) LOOP pass $n rc=$rc" >> $L
  if grep -q "SSH_READY" $OUT; then echo "$(date -u +%FT%TZ) LOOP_END session ran (rc=$rc); no further passes" >> $L; exit $rc; fi
done
echo "$(date -u +%FT%TZ) LOOP_END no capacity in $MAX_PASSES passes" >> $L
