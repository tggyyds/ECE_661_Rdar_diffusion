#!/bin/bash
# FINAL TEST, option T, end to end (FINAL_TEST_PROTOCOL.md §7-9). Requires a committed, approved TEST_LOCK.json.
#   1. ft_local.sh: one TPU session (model evaluations + controls), outputs -> results/final_test/{eval,controls,session}
#   2. only if the session completed (FT_DONE, no ABORT): run_final_test_cpu.sh (Claim C, B0, one-pass analysis)
# No capacity, a pre-flight abort or a VM abort stops here: nothing else is run, no second session, no fallback to
# option C (that needs a new decision). Test hooks (mock rehearsal only): FT_SKIP_GIT=1, FT_CPU_CMD. Usage: bash radar_ldm/scripts/ft_run.sh > results/final_test_run.log 2>&1
set -u
cd "$(dirname "$0")/../.."
log() { echo "$(date -u +%FT%TZ) $*"; }
[ -f TEST_LOCK.json ] || { log "ABORT TEST_LOCK.json missing"; exit 2; }
[ "${FT_SKIP_GIT:-0}" = 1 ] || git ls-files --error-unmatch TEST_LOCK.json >/dev/null 2>&1 || { log "ABORT TEST_LOCK.json is not committed"; exit 2; }
SHA=${SHA:-$(git rev-parse HEAD)} bash radar_ldm/scripts/ft_local.sh; rc=$?
log "FT_LOCAL_RC=$rc"
[ $rc = 0 ] || { log "STOP: no completed session (rc=$rc); CPU part not started"; exit $rc; }
L=${RESULTS:-results/final_test}/session/ft.log
grep -q "^ABORT" $L && { log "STOP: VM launcher aborted ($(grep -m1 '^ABORT' $L)); CPU part not started"; exit 3; }
grep -q "^FT_DONE\|^FT_END" $L || { log "STOP: VM launcher did not finish (hard deadline); CPU part not started"; exit 3; }
log "VM part complete: $(grep -c '^EVAL_RC .*=0 ' $L) runs rc 0, $(grep -cE '^EVAL_RC [^ ]+=[1-9]' $L) failed, $(grep -c '^EVAL_SKIPPED' $L) skipped"
${FT_CPU_CMD:-env MODE=test bash radar_ldm/scripts/run_final_test_cpu.sh}; log "FT_CPU_RC=$?"   # FT_CPU_CMD: test hook only
log "FT_RUN_DONE"
