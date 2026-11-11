#!/bin/bash
# Local orchestrator for the approved bounded C3 retry (2026-11-10):
#   TPU v6e-1, flex only, 1.5 h, quote <= $2.03; zones europe-west4-a then southamerica-west1-a; if both fail wait 30 min;
#   at most 3 rounds; one pending/active reservation at a time; a new request only after the broker recorded ended_at
#   of the previous one; stop retrying as soon as a TPU is available; no on-demand, no other zones.
# On success: deploy the code archive, run run_c3.sh (evaluation only), monitor, rsync results, stop the session
# explicitly and wait for ended_at.
# Usage: ARCHIVE=<tgz> SHA=<git sha> bash c3_retry_local.sh   (prints a log; exit 0 = C3 ran, 1 = all rounds failed, 2 = abort)
set -u
ARCHIVE=${ARCHIVE:?}; SHA=${SHA:?}
R=~/ece661/results/c3
ZONES="europe-west4-a southamerica-west1-a"
LAST_ID=""
log() { echo "$(date -u +%FT%TZ) $*"; }
field() {  # id -> "state ended_at"
  ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;L=json.load(sys.stdin);d=[x for x in L if x['id']=='$1']
print((d[0]['state']+' '+str(d[0].get('ended_at'))) if d else 'missing None')"
}
nonterminal() { ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;L=json.load(sys.stdin);print(' '.join(x['id'] for x in L if x['state'] not in ('failed','ended')))"; }
close_and_wait() {  # id: stop (idempotent) and wait until the broker records ended_at
  ece661 compute stop "$1" 2>&1 | grep -E "detail" | sed 's/^/    /'
  for _ in $(seq 1 60); do
    f=$(field "$1"); case "$f" in *" None") sleep 10;; *) log "CLOSED $1 -> $f"; return 0;; esac
  done
  log "ABORT: $1 has no ended_at after 10 min"; exit 2
}
for round in 1 2 3; do
  for zone in $ZONES; do
    nt=$(nonterminal)
    [ -n "$nt" ] && { log "ABORT: nonterminal reservation(s) open: $nt"; exit 2; }
    if [ -n "$LAST_ID" ]; then f=$(field "$LAST_ID"); case "$f" in *" None") log "ABORT: $LAST_ID ended_at not recorded"; exit 2;; esac; fi
    log "ROUND $round ZONE $zone: request"
    outp=$(ece661 compute start --shape v6e-1 --hours 1.5 --purpose c3-eval --zone "$zone" -y 2>&1)
    echo "$outp" | grep -E "Reserves|Id:|State|rror" | sed 's/^/    /'
    ID=$(echo "$outp" | awk '/^Id:/{print $2}')
    [ -z "$ID" ] && { log "ABORT: no Id returned"; exit 2; }
    LAST_ID=$ID
    q=$(echo "$outp" | grep -oE 'Reserves \$[0-9.]+' | tr -dc '0-9.')
    if [ -z "$q" ] || python3 -c "import sys; sys.exit(0 if float('$q') <= 2.03 else 1)"; then :; else
      log "ABORT: quote \$$q > \$2.03"; close_and_wait "$ID"; exit 2; fi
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
    # ---- capacity obtained: run C3, then stop explicitly -------------------------------------------------------------
    log "SSH_READY $ID $zone"
    scp -q -o BatchMode=yes "$ARCHIVE" $H:~/ && ssh -o BatchMode=yes $H "tar xzf ~/$(basename $ARCHIVE) -C ~ && touch /tmp/ece661-busy && (GIT_SHA=$SHA C3_MIN=90 nohup bash ~/radar_ldm/scripts/run_c3.sh > ~/c3_launcher.out 2>&1 &); sleep 4; head -2 ~/c3.log"
    log "LAUNCHED"
    HARD=$(( $(date +%s) + 80*60 )); last=""
    while true; do
      m=$(ssh -o BatchMode=yes -o ConnectTimeout=20 $H 'grep -E "SHA|STAGED|SAFETENSORS|BENCH_RC|^LAT |^MEM |EVAL_START|EVAL_RC|EVAL_SKIPPED|DIAG_|C3_END|C3_DONE|abort|Traceback" ~/c3.log | tail -3' 2>/dev/null)
      [ "$m" != "$last" ] && { log "| $(echo $m | cut -c1-500)"; last="$m"; }
      echo "$m" | grep -q C3_DONE && { sleep 20; break; }
      [ $(date +%s) -ge $HARD ] && { log "HARD DEADLINE"; break; }
      sleep 60
    done
    mkdir -p $R/session
    timeout 300 rsync -a -e "ssh -o BatchMode=yes" $H:eval/ $R/
    timeout 120 rsync -a -e "ssh -o BatchMode=yes" $H:c3.log $H:c3_mem.csv $H:latency_fixed.json $H:c3_launcher.out $R/session/
    ls $R $R/session
    grep -E "^LAT|^MEM|BENCH_RC|EVAL_RC|SKIPPED|DIAG_RC" $R/session/c3.log
    close_and_wait "$ID"
    ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;L=json.load(sys.stdin);d=[x for x in L if x['id']=='$ID'][0];print('SESSION', d['id'], d['zone'], d['state'], d.get('running_hours'), d.get('est_cost_usd'), d.get('ended_at'))"
    log "C3_SESSION_COMPLETE round=$round zone=$zone"
    exit 0
  done
  [ $round -lt 3 ] && { log "ROUND $round: both zones failed; waiting 30 min"; sleep 1800; }
done
log "ALL 3 ROUNDS FAILED"
exit 1
