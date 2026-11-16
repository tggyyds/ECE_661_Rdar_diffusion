#!/bin/bash
# Mock of posttest_local.sh quote-cap logic with a fake `ece661` CLI (no broker call, no TPU, no billing).
#   Q1 quote above QUOTE_MAX -> session stopped immediately, "ABORT: quote", exit 2, no SSH attempt
#   Q2 quote within QUOTE_MAX -> no quote abort; the mock session never becomes ready -> FAILED + closed, exit 1
#   Q3 missing required variable (QUOTE_MAX) -> refuses to start, no `compute start` call
# Usage: OUT=<new empty dir> bash posttest_orchestrator_mock.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:?}; mkdir -p "$OUT/bin"; FAIL=0
cat > "$OUT/bin/ece661" <<'CLI'
#!/bin/bash
S=$MOCK_STATE
[ -f "$S" ] || echo '[]' > "$S"
case "$*" in
  "--json compute list") cat "$S";;
  compute\ start*)
    python3 -c "
import json;L=json.load(open('$S'));L.append({'id':'mock1234abcd','state':'failed','zone':'europe-west4-a','purpose':'pt-mock','ended_at':None,'error':'mock never ready'});json.dump(L,open('$S','w'))"
    echo "Reserves \$${MOCK_QUOTE}"; echo "Id: mock1234abcd"; echo "State: pending"; echo "START $*" >> "$S.calls";;
  compute\ stop*)
    python3 -c "
import json;L=json.load(open('$S'));[d.update(state='ended',ended_at='2026-11-16T00:00:00Z') for d in L];json.dump(L,open('$S','w'))"
    echo '"detail": "stopped"'; echo "STOP $*" >> "$S.calls";;
esac
CLI
chmod +x "$OUT/bin/ece661"
run() {  # name quote [env...]
  local n=$1 q=$2; shift 2
  env PATH="$OUT/bin:$PATH" MOCK_STATE="$OUT/state_$n" MOCK_QUOTE=$q HOURS=6.5 PURPOSE=pt-mock RUNS=x \
    RESULTS="$OUT/res_$n" ARCHIVE=/dev/null SHA=mock ZONES=europe-west4-a "$@" \
    timeout 120 bash "$HERE/posttest_local.sh" > "$OUT/out_$n.log" 2>&1
  echo $?
}
rc=$(run Q1 9.99 QUOTE_MAX=8.78)
grep -q "ABORT: quote" "$OUT/out_Q1.log" && grep -q "^STOP" "$OUT/state_Q1.calls" && [ "$rc" = 2 ] && ! grep -q SSH_READY "$OUT/out_Q1.log" \
  && echo "PASS Q1 (rc $rc)" || { echo "FAIL Q1 (rc $rc)"; cat "$OUT/out_Q1.log"; FAIL=$((FAIL+1)); }
rc=$(run Q2 8.00 QUOTE_MAX=8.78)
! grep -q "ABORT: quote" "$OUT/out_Q2.log" && grep -q "FAILED mock1234abcd" "$OUT/out_Q2.log" && grep -q "^STOP" "$OUT/state_Q2.calls" && [ "$rc" = 1 ] \
  && echo "PASS Q2 (rc $rc)" || { echo "FAIL Q2 (rc $rc)"; cat "$OUT/out_Q2.log"; FAIL=$((FAIL+1)); }
rc=$(run Q3 8.00)
grep -q "QUOTE_MAX" "$OUT/out_Q3.log" && [ ! -f "$OUT/state_Q3.calls" ] && [ "$rc" != 0 ] \
  && echo "PASS Q3 (rc $rc)" || { echo "FAIL Q3 (rc $rc)"; cat "$OUT/out_Q3.log"; FAIL=$((FAIL+1)); }
echo "ORCH_MOCK_FAILURES $FAIL"; exit $FAIL
