#!/bin/bash
# Local orchestrator for the one-time FINAL TEST, option T (review/FINAL_TEST_PROTOCOL.md §7-9).
# ONE flex TPU v6e-1 session, HOURS (default 5) h, quote <= QUOTE_MAX (default $6.75). Zones in order, one attempt
# each (europe-west4-a, then southamerica-west1-a); no On-Demand, no other zones, no second session, no retry.
# Reservation / zone / stop logic is copied unchanged from batch_e_local.sh (used for Batch D/E sessions).
# Pre-flight (all before any request; any failure exits 2 and nothing is requested):
#   clean git tree at SHA; test_freeze.py verify; TEST_LOCK.json approved and bound to the freeze file;
#   results/final_test has no evaluation output yet (one access); code archive built here from HEAD with
#   CODE_SHA256SUMS + review/FINAL_TEST_FREEZE.json + TEST_LOCK.json, and re-checked after packing.
# Session: deploy archive, run run_final_test_vm.sh (its deadline = broker deadline - 15 min), monitor ~/ft.log,
#   copy back eval/ controls/ and the session logs, optionally fetch the Tiny-L checkpoint (sha-checked against the
#   freeze; for later CPU reproduction only), stop the session explicitly and wait for ended_at.
# Usage: SHA=<git sha of HEAD> bash radar_ldm/scripts/ft_local.sh   (exit 0 = session ran, 1 = no capacity, 2 = abort)
# Test hooks (mock rehearsal only): FT_ARCH_DIR (where the archive is built), FT_SKIP_GIT=1 (no clean-tree check).
set -u
SHA=${SHA:?}
cd "$(dirname "$0")/../.."; ROOT=$(pwd)
R=${RESULTS:-$ROOT/results/final_test}
PURPOSE=${PURPOSE:-final-test}
ZONES=${ZONES:-"europe-west4-a southamerica-west1-a"}
HOURS=${HOURS:-5}; MAX_OPEN=${MAX_OPEN:-1}; QUOTE_MAX=${QUOTE_MAX:-6.75}
FETCH_TINYL=${FETCH_TINYL:-1}
PY=${PY:-/home/yt250/miniforge3/envs/lotus2/bin/python}
FREEZE=review/FINAL_TEST_FREEZE.json
LAST_ID=""
log() { echo "$(date -u +%FT%TZ) $*"; }
fail_row() {  # stage, item, detail -> results/failures.csv (REVISED_RESEARCH_PLAN §6.14)
  f=$ROOT/results/failures.csv; [ -f $f ] || echo "date_utc,stage,item,detail" > $f
  echo "$(date -u +%FT%TZ),$1,$2,\"$3\"" >> $f
}
# ---- pre-flight ------------------------------------------------------------------------------------------------------
if [ "${FT_SKIP_GIT:-0}" != 1 ]; then
  [ -z "$(git status --porcelain)" ] || { log "ABORT: git tree not clean"; exit 2; }
  [ "$(git rev-parse HEAD)" = "$(git rev-parse $SHA)" ] || { log "ABORT: HEAD is not $SHA"; exit 2; }
fi
$PY radar_ldm/scripts/test_freeze.py verify || { log "ABORT: freeze verification failed"; exit 2; }
[ -f TEST_LOCK.json ] || { log "ABORT: TEST_LOCK.json missing (test not approved)"; exit 2; }
FSHA=$(sha256sum $FREEZE | cut -d' ' -f1)
python3 -c "import json,sys;l=json.load(open('TEST_LOCK.json'));sys.exit(0 if l.get('approved') is True and l['freeze_sha256']=='$FSHA' else 1)" \
  || { log "ABORT: TEST_LOCK.json not approved or not bound to $FREEZE ($FSHA)"; exit 2; }
if ls $R/eval/*/summary.json >/dev/null 2>&1; then log "ABORT: $R/eval already has outputs (one test access only)"; exit 2; fi
A=${FT_ARCH_DIR:-$(mktemp -d)}; rm -rf $A/pkg; mkdir -p $A/pkg/review
git archive HEAD radar_ldm | tar x -C $A/pkg
(cd $A/pkg/radar_ldm && find . -type f \( -name '*.py' -o -name '*.sh' \) | sort | xargs sha256sum > CODE_SHA256SUMS)
[ "${FT_SKIP_GIT:-0}" = 1 ] && cp -r radar_ldm/scripts radar_ldm/radar_ldm $A/pkg/radar_ldm/ && \
  (cd $A/pkg/radar_ldm && find . -type f \( -name '*.py' -o -name '*.sh' \) | sort | xargs sha256sum > CODE_SHA256SUMS)
cp $FREEZE $A/pkg/review/; cp TEST_LOCK.json $A/pkg/
ARCHIVE=$A/ft_$SHA.tgz; tar czf $ARCHIVE -C $A/pkg radar_ldm review TEST_LOCK.json
for f in $FREEZE TEST_LOCK.json; do
  [ "$(tar xzf $ARCHIVE -O $f | sha256sum | cut -d' ' -f1)" = "$(sha256sum $f | cut -d' ' -f1)" ] || { log "ABORT: archive $f differs"; exit 2; }
done
for c in $(python3 -c "import json;print(' '.join(k for k in json.load(open('$FREEZE'))['code_sha256'] if k.startswith('radar_ldm/')))"); do
  want=$(python3 -c "import json;print(json.load(open('$FREEZE'))['code_sha256']['$c'])")
  [ "$(tar xzf $ARCHIVE -O $c | sha256sum | cut -d' ' -f1)" = "$want" ] || { log "ABORT: archive $c differs from the freeze"; exit 2; }
done
log "PREFLIGHT_OK sha=$SHA freeze=$FSHA archive=$ARCHIVE ($(tar tzf $ARCHIVE | wc -l) entries, $(tar xzf $ARCHIVE -O radar_ldm/CODE_SHA256SUMS | wc -l) checksummed)"
mkdir -p $R/session
# ---- reservation (unchanged from batch_e_local.sh) ------------------------------------------------------------------
field() {  # id -> "state ended_at"
  ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;L=json.load(sys.stdin);d=[x for x in L if x['id']=='$1']
print((d[0]['state']+' '+str(d[0].get('ended_at'))) if d else 'missing None')"
}
nonterminal() { ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;L=json.load(sys.stdin);print(' '.join(x['id'] for x in L if x['state'] not in ('failed','ended')))"; }
same_purpose() { ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;L=json.load(sys.stdin);print(' '.join(x['id'] for x in L if x['state'] not in ('failed','ended') and x.get('purpose')=='$PURPOSE'))"; }
close_and_wait() {
  ece661 compute stop "$1" 2>&1 | grep -E "detail" | sed 's/^/    /'
  for _ in $(seq 1 60); do
    f=$(field "$1"); case "$f" in *" None") sleep 10;; *) log "CLOSED $1 -> $f"; return 0;; esac
  done
  log "ABORT: $1 has no ended_at after 10 min"; exit 2
}
for zone in $ZONES; do
  nt=$(nonterminal); nn=$(echo $nt | wc -w)
  [ $nn -ge $MAX_OPEN ] && { log "ABORT: $nn open reservation(s) ($nt) >= MAX_OPEN=$MAX_OPEN"; exit 2; }
  sp=$(same_purpose); [ -n "$sp" ] && { log "ABORT: open reservation with purpose $PURPOSE: $sp (no duplicates)"; exit 2; }
  if [ -n "$LAST_ID" ]; then f=$(field "$LAST_ID"); case "$f" in *" None") log "ABORT: $LAST_ID ended_at not recorded"; exit 2;; esac; fi
  log "ZONE $zone: request"
  before=$(ece661 --json compute list 2>/dev/null | python3 -c "import json,sys;print(' '.join(x['id'] for x in json.load(sys.stdin)))")
  outp=$(ece661 compute start --shape v6e-1 --hours "$HOURS" --purpose "$PURPOSE" --zone "$zone" -y 2>&1)
  echo "$outp" | grep -E "Reserves|Id:|State|rror" | sed 's/^/    /'
  ID=$(echo "$outp" | awk '/^Id:/{print $2}')
  if [ -z "$ID" ] && echo "$outp" | grep -q "ZONE_RESOURCE_POOL_EXHAUSTED"; then
    new=$(ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;b='$before'.split();print(' '.join(x['id'] for x in json.load(sys.stdin) if x['id'] not in b and x['zone']=='$zone'))")
    log "REFUSED 409 $zone (new record(s): ${new:-none})"
    for n in $new; do LAST_ID=$n; close_and_wait "$n"; done
    continue
  fi
  [ -z "$ID" ] && { log "ABORT: no Id returned"; exit 2; }
  LAST_ID=$ID
  q=$(echo "$outp" | grep -oE 'Reserves \$[0-9.]+' | tr -dc '0-9.')
  if [ -n "$q" ] && ! python3 -c "import sys; sys.exit(0 if float('$q') <= $QUOTE_MAX else 1)"; then
    log "ABORT: quote \$$q > \$$QUOTE_MAX"; close_and_wait "$ID"; exit 2; fi
  H=ece661-${ID:0:8}; END=$(( $(date +%s) + 900 )); ok=0
  while true; do
    st=$(field "$ID"); st=${st%% *}
    if [ "$st" = running ] && grep -q "Host $H" ~/.ssh/ece661_config && \
       timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new $H 'mount | grep -q /mnt/group' 2>/dev/null; then
      ok=1; break; fi
    case "$st" in failed|ended|deleting|paused|missing) break;; esac
    [ $(date +%s) -gt $END ] && { log "pending > 15 min"; break; }
    sleep 15
  done
  if [ $ok = 0 ]; then
    log "FAILED $ID $zone: $(ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;L=json.load(sys.stdin);d=[x for x in L if x['id']=='$ID'][0];print(d['state'], (d.get('error') or d.get('detail') or '')[:90])")"
    close_and_wait "$ID"; continue
  fi
  # ---- capacity obtained ---------------------------------------------------------------------------------------------
  log "SSH_READY $ID $zone"
  DL=$(ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys,datetime as dt;L=json.load(sys.stdin);d=[x for x in L if x['id']=='$ID'][0]
print(int(dt.datetime.fromisoformat(d['deadline'].replace('Z','+00:00')).timestamp()) if d.get('deadline') else 0)")
  [ "$DL" -gt 0 ] 2>/dev/null || DL=$(( $(date +%s) + ${HOURS%.*}*3600 ))
  HARD=$(( DL - 6*60 )); log "broker deadline $(date -u -d @$DL +%FT%TZ); local hard stop $(date -u -d @$HARD +%FT%TZ)"
  FTH=$(python3 -c "print(round(($DL - $(date +%s)) / 3600, 4))")   # VM launcher deadline = broker deadline - 15 min
  scp -q -o BatchMode=yes "$ARCHIVE" $H:~/ && ssh -o BatchMode=yes $H "tar xzf ~/$(basename $ARCHIVE) -C ~ && touch /tmp/ece661-busy && (GIT_SHA=$SHA FT_HOURS=$FTH nohup bash ~/radar_ldm/scripts/run_final_test_vm.sh > ~/ft_launcher.out 2>&1 &); sleep 5; head -3 ~/ft.log"
  log "LAUNCHED ft_hours=$FTH"
  last=""
  while true; do
    m=$(ssh -o BatchMode=yes -o ConnectTimeout=20 $H 'grep -E "ABORT|TEST_LOCK_OK|CODE_SHA256SUMS_OK|SD2_SHA256_OK|STAGED|CKPT_|NOT_TESTED|EVAL_START|EVAL_RC|EVAL_SKIPPED|FT_END|FT_DONE|Traceback" ~/ft.log | tail -3' 2>/dev/null)
    [ "$m" != "$last" ] && { log "| $(echo $m | cut -c1-600)"; last="$m"; }
    echo "$m" | grep -q "FT_DONE" && { sleep 10; break; }
    echo "$m" | grep -q "ABORT" && { log "VM launcher aborted"; break; }
    [ $(date +%s) -ge $HARD ] && { log "HARD DEADLINE (broker deadline - 6 min)"; break; }
    sleep 60
  done
  # ---- retrieve (outputs are also in the bucket under final_test/, written by the VM launcher) ----------------------
  timeout 600 rsync -a -e "ssh -o BatchMode=yes" $H:eval $H:controls $R/
  timeout 120 rsync -a -e "ssh -o BatchMode=yes" $H:ft.log $H:ft_launcher.out $H:ft_mem.csv $H:mem_monitor.out $R/session/
  ssh -o BatchMode=yes $H "ls -laR /mnt/group/final_test | head -200" > $R/session/bucket_listing.txt 2>&1
  if [ "$FETCH_TINYL" = 1 ]; then   # for CPU reproduction of the Tiny-L numbers later; never re-evaluated here
    c=$(python3 -c "import json;print([m for m in json.load(open('$FREEZE'))['models'] if m['key']=='tinyl_s0'][0]['bucket_path'])")
    w=$(python3 -c "import json;print([m for m in json.load(open('$FREEZE'))['models'] if m['key']=='tinyl_s0'][0]['sha256'])")
    d=$ROOT/results/ckpt_local/$(dirname $c); mkdir -p $d
    timeout 600 scp -q -o BatchMode=yes $H:/mnt/group/$c $d/ && [ "$(sha256sum $d/$(basename $c) | cut -d' ' -f1)" = "$w" ] \
      && log "CKPT_FETCHED $c $w" || { log "CKPT_FETCH_FAILED $c"; rm -f $d/$(basename $c); }
  fi
  grep -E "ABORT|TEST_LOCK_OK|CKPT_|NOT_TESTED|EVAL_RC|EVAL_SKIPPED|FT_END|FT_DONE" $R/session/ft.log
  grep -h "^ABORT" $R/session/ft.log | while read -r l; do fail_row vm_launcher abort "$l"; done
  grep -hE "EVAL_RC [^ ]+=[1-9]|EVAL_SKIPPED|CKPT_SHA_MISMATCH|CKPT_MISSING" $R/session/ft.log | while read -r l; do fail_row vm_eval "$(echo $l | awk '{print $2}')" "$l"; done
  close_and_wait "$ID"
  ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;L=json.load(sys.stdin);d=[x for x in L if x['id']=='$ID'][0];print('SESSION', d['id'], d['zone'], d['state'], d.get('running_hours'), d.get('est_cost_usd'), d.get('ended_at'))" | tee $R/session/session_record.txt
  log "FT_SESSION_COMPLETE zone=$zone"
  exit 0
done
log "NO CAPACITY in: $ZONES; stopping (no further requests)"
exit 1
