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
       FETCH_J4=0 CKPT_DIR=$R/ckpt ARCHIVE=$A SHA=${SHA:-e3811e5}
case ${SESSION:?} in
  pta) export QUOTE_MAX=8.78 HOURS=6.5 PURPOSE=posttest-eps-lin VM_ENV='P_JOBS="eps lin" P_HOURS=6.5' \
         RUNS="pt_tinys_eps_cos_s1 pt_tinys_x0_lin_s1" FETCH_CKPTS="runs/pt_tinys_eps_cos_s1/ckpt_final.pt runs/pt_tinys_x0_lin_s1/ckpt_final.pt" \
         RESULTS=$R/tpu_pta ;;
  ptb) export QUOTE_MAX=10.13 HOURS=7.5 PURPOSE=posttest-temporal VM_ENV='P_JOBS="tmp" P_HOURS=7.5 P_BENCH=1' \
         RUNS="pt_tinys_tmp3_s1" FETCH_CKPTS="runs/pt_tinys_tmp3_s1/ckpt_final.pt" RESULTS=$R/tpu_ptb ;;
  ptc) # temporal re-run with the row-gather warp + speed gate. approved by the user 2026-11-18 (cap $10.81); still refuses to run unless
       # PTC_APPROVED is set to the user's approval note (see TPU_BUDGET_PROPOSAL.md, "Proposal PT-C").
       [ -n "${PTC_APPROVED:-}" ] || { echo "PT-C not approved: set PTC_APPROVED only after the user approves it"; exit 2; }
       export QUOTE_MAX=10.81 HOURS=8 PURPOSE=posttest-temporal-rows VM_ENV='P_JOBS="tmpr" P_HOURS=8 P_BENCH=1 P_MAX_SPS=0.7' \
         RUNS="pt_tinys_tmp3r_s1" FETCH_CKPTS="runs/pt_tinys_tmp3r_s1/ckpt_final.pt" RESULTS=$R/tpu_ptc ;;
  ptd) # PT-C second attempt: temporal with INPUT-SPACE alignment (user 2026-11-18: "Align on CPU"), inside the PT-C cap
       # ($10.81; PT-C used $0.45, this quote <= $10.13 -> total <= $10.58).
       [ -n "${PTC_APPROVED:-}" ] || { echo "PT-C not approved: set PTC_APPROVED only after the user approves it"; exit 2; }
       export QUOTE_MAX=10.13 HOURS=7.5 PURPOSE=posttest-temporal-input VM_ENV='P_JOBS="tmpi" P_HOURS=7.5 P_BENCH=1 P_MAX_SPS=0.7' \
         RUNS="pt_tinys_tmp3i_s1" FETCH_CKPTS="runs/pt_tinys_tmp3i_s1/ckpt_final.pt" RESULTS=$R/tpu_ptd ;;
  pte) # full input-space temporal run (user 2026-11-18: "Run it, $9.72 max"); PT-C total <= $1.035 + $9.72 = $10.76
       [ -n "${PTE_APPROVED:-}" ] || { echo "PT-E not approved: set PTE_APPROVED only after the user approves it"; exit 2; }
       export QUOTE_MAX=9.72 HOURS=7.2 PURPOSE=posttest-temporal-input-full VM_ENV='P_JOBS="tmpif" P_HOURS=7.2 P_BENCH=0 P_MAX_SPS=0.8' \
         RUNS="pt_tinys_tmp3i_full_s1" FETCH_CKPTS="runs/pt_tinys_tmp3i_full_s1/ckpt_final.pt" RESULTS=$R/tpu_pte ;;
  ptf) # resume of the PT-E temporal run to 30 000 steps + temporal TPU latency (user 2026-11-18: "没有费用上限
       # 把proposal的所有任务做完就好" = no cost cap, finish all proposal tasks). HOURS from the remaining steps.
       [ -n "${PTF_APPROVED:-}" ] || { echo "PT-F not approved"; exit 2; }
       PTF_HOURS=${PTF_HOURS:?}
       export QUOTE_MAX=$(python3 -c "print(round($PTF_HOURS * 1.35 + 0.01, 2))") HOURS=$PTF_HOURS PURPOSE=posttest-temporal-input-resume \
         VM_ENV="P_JOBS=tmpifr P_HOURS=$PTF_HOURS P_BENCH=1" RUNS="pt_tinys_tmp3i_full_s1" \
         FETCH_CKPTS="runs/pt_tinys_tmp3i_full_s1/ckpt_final.pt" RESULTS=$R/tpu_ptf ;;
  *) echo "SESSION must be pta, ptb, ptc, ptd, pte or ptf"; exit 2 ;;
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
