#!/bin/bash
# batch_e_local.sh = batch_d_local.sh + concurrency for the E2 parallel split (approved 2026-11-14):
#   HOURS (reserved hours, default 7); MAX_OPEN (max open sessions incl. this one, default 1 = original rule; E2: 2,
#   the course cap). A request is refused if MAX_OPEN would be exceeded or if an open session has the same PURPOSE
#   (no duplicate reservation). Everything else is unchanged (flex only, zones in order, one attempt each, ended_at gating).
# Local orchestrator for Batch D (approved 2026-11-11): ONE flex TPU v6e-1 session, 7 h, quote <= $9.45.
#   Zones: europe-west4-a, then southamerica-west1-a only if the first request fails (one attempt each, no rounds).
#   One pending/active reservation at a time; a new request only after the broker recorded ended_at of the previous one.
#   No on-demand, no other zones, no duplicate sessions, no automatic re-run of a failed/stopped training.
# On success: deploy the code archive (with CODE_SHA256SUMS), copy the J4 30k checkpoint back for the CPU-only in-band
# DDIM diagnostic (sha-verified), run run_batch_d.sh, monitor, rsync results (no checkpoints; those stay in the bucket),
# stop the session explicitly and wait for ended_at.
# Usage: ARCHIVE=<tgz> SHA=<git sha> bash batch_d_local.sh  (exit 0 = session ran, 1 = no capacity, 2 = abort)
set -u
ARCHIVE=${ARCHIVE:?}; SHA=${SHA:?}
VM_SCRIPT=${VM_SCRIPT:-run_batch_d.sh}     # Batch D2 (resume): VM_SCRIPT=run_batch_d2.sh RESULTS=.../batch_d2 FETCH_J4=0
R=${RESULTS:-$HOME/ece661/results/batch_d}
PURPOSE=${PURPOSE:-batch-d-train}
FETCH_J4=${FETCH_J4:-1}
RUNS=${RUNS:-"j6_regs_s0 j8_tinyl_x0cos_s0"}   # run dirs to monitor/rsync (Batch E: j6_regs_s1 j4_tinys_x0cos_s1)
VM_ENV=${VM_ENV:-}                            # extra env for the VM launcher (Batch E: E_SEED=1)
FETCH_CKPTS=${FETCH_CKPTS:-}                  # bucket paths (relative to /mnt/group) copied back before stop, for CPU-only evaluation
CKPT_DIR=${CKPT_DIR:-$HOME/ece661/results/ckpt_local}
CK_LOCAL=~/ece661/results/c3_cpu/inputs
J4_SHA=779f7f3c8f4d317f19c2461662294f64310053f9a0c1f7c89ebc9015fd616e91
ZONES=${ZONES:-"europe-west4-a southamerica-west1-a"}   # D2 retry (approved 2026-11-11): + us-east5-a us-east5-b us-central1-b
LAST_ID=""
HOURS=${HOURS:-7}; MAX_OPEN=${MAX_OPEN:-1}
log() { echo "$(date -u +%FT%TZ) $*"; }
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
if [ -n "${ATTACH_ID:-}" ]; then  # re-attach to an already running session (e.g. after the local orchestrator was killed)
  ZONES=${ATTACH_ZONE:?}; ATTACH=1
else ATTACH=0; fi
for zone in $ZONES; do
  if [ $ATTACH = 1 ]; then ID=$ATTACH_ID; H=ece661-${ID:0:8}; log "ATTACH $ID $zone"; else
  nt=$(nonterminal); nn=$(echo $nt | wc -w)
  [ $nn -ge $MAX_OPEN ] && { log "ABORT: $nn open reservation(s) ($nt) >= MAX_OPEN=$MAX_OPEN"; exit 2; }
  sp=$(same_purpose); [ -n "$sp" ] && { log "ABORT: open reservation with purpose $PURPOSE: $sp (no duplicates)"; exit 2; }
  [ -n "$nt" ] && log "OPEN (other purpose, allowed by MAX_OPEN=$MAX_OPEN): $nt"
  if [ -n "$LAST_ID" ]; then f=$(field "$LAST_ID"); case "$f" in *" None") log "ABORT: $LAST_ID ended_at not recorded"; exit 2;; esac; fi
  log "ZONE $zone: request"
  before=$(ece661 --json compute list 2>/dev/null | python3 -c "import json,sys;print(' '.join(x['id'] for x in json.load(sys.stdin)))")
  outp=$(ece661 compute start --shape v6e-1 --hours "$HOURS" --purpose "$PURPOSE" --zone "$zone" -y 2>&1)
  echo "$outp" | grep -E "Reserves|Id:|State|rror" | sed 's/^/    /'
  ID=$(echo "$outp" | awk '/^Id:/{print $2}')
  if [ -z "$ID" ] && echo "$outp" | grep -q "ZONE_RESOURCE_POOL_EXHAUSTED"; then
    # immediate 409 capacity refusal: the broker may still have created a (failed) record; close it and wait for ended_at
    new=$(ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;b='$before'.split();print(' '.join(x['id'] for x in json.load(sys.stdin) if x['id'] not in b and x['zone']=='$zone'))")
    log "REFUSED 409 $zone (new record(s): ${new:-none})"
    for n in $new; do LAST_ID=$n; close_and_wait "$n"; done
    continue
  fi
  [ -z "$ID" ] && { log "ABORT: no Id returned"; exit 2; }
  LAST_ID=$ID
  q=$(echo "$outp" | grep -oE 'Reserves \$[0-9.]+' | tr -dc '0-9.')
  if [ -n "$q" ] && ! python3 -c "import sys; sys.exit(0 if float('$q') <= 9.45 else 1)"; then
    log "ABORT: quote \$$q > \$9.45"; close_and_wait "$ID"; exit 2; fi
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
  fi
  DL=$(ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys,datetime as dt;L=json.load(sys.stdin);d=[x for x in L if x['id']=='$ID'][0]
print(int(dt.datetime.fromisoformat(d['deadline'].replace('Z','+00:00')).timestamp()) if d.get('deadline') else 0)")
  [ "$DL" -gt 0 ] 2>/dev/null || DL=$(( $(date +%s) + 7*3600 ))
  HARD=$(( DL - 6*60 )); log "broker deadline $(date -u -d @$DL +%FT%TZ); local hard stop $(date -u -d @$HARD +%FT%TZ)"
  [ $ATTACH = 0 ] && scp -q -o BatchMode=yes "$ARCHIVE" $H:~/ && ssh -o BatchMode=yes $H "tar xzf ~/$(basename $ARCHIVE) -C ~ && touch /tmp/ece661-busy && (GIT_SHA=$SHA $VM_ENV nohup bash ~/radar_ldm/scripts/$VM_SCRIPT > ~/bd_launcher.out 2>&1 &); sleep 5; head -3 ~/bd.log"
  [ $ATTACH = 0 ] && log "LAUNCHED"
  if [ $ATTACH = 0 ] && [ "$FETCH_J4" = 1 ]; then
    mkdir -p $CK_LOCAL && timeout 300 scp -q -o BatchMode=yes $H:/mnt/group/runs/j4_tinys_x0cos_s0/ckpt_step30000.pt $CK_LOCAL/ && \
      (cd $CK_LOCAL && echo "$J4_SHA  ckpt_step30000.pt" | sha256sum -c - && log "J4_CKPT_FETCHED for CPU diagnostic") || log "J4_CKPT_FETCH_FAILED"
  fi
  last=""; tick=0
  while true; do
    m=$(ssh -o BatchMode=yes -o ConnectTimeout=20 $H 'grep -E "ABORT|STAGED|_START|_RC|TRAIN_RC|SKIPPED|STOPPED|KEPT .*final|LAST_STEP|^LAT |^MEM |BD_END|BD_DONE|Traceback|HOST_MEMORY|NON_FINITE" ~/bd.log | tail -3' 2>/dev/null)
    [ "$m" != "$last" ] && { log "| $(echo $m | cut -c1-600)"; last="$m"; }
    tick=$((tick+1))
    if [ $((tick % 10)) = 0 ]; then
      p=$(ssh -o BatchMode=yes -o ConnectTimeout=20 $H "RUNS='$RUNS'; "'for r in $RUNS; do [ -f ~/runs/$r/train_log.jsonl ] && echo "$r $(grep -v event ~/runs/$r/train_log.jsonl | grep "\"loss\"" | tail -1 | python3 -c "import json,sys;d=json.loads(sys.stdin.read() or \"{}\");print(d.get(\"step\"),d.get(\"s_per_step\"),d.get(\"host_mem_avail_GB\"))")"; done' 2>/dev/null)
      [ -n "$p" ] && log "progress: $(echo $p)"
    fi
    echo "$m" | grep -q "BD_DONE" && { sleep 20; break; }
    echo "$m" | grep -q "ABORT" && { log "VM launcher aborted"; break; }
    [ $(date +%s) -ge $HARD ] && { log "HARD DEADLINE (broker deadline - 6 min)"; break; }
    sleep 60
  done
  mkdir -p $R/session $R/runs
  timeout 600 rsync -a -e "ssh -o BatchMode=yes" $H:eval/ $R/
  for r in $RUNS; do
    timeout 300 rsync -a --exclude '*.pt' -e "ssh -o BatchMode=yes" $H:runs/$r/ $R/runs/$r/ 2>/dev/null
  done
  timeout 120 rsync -a -e "ssh -o BatchMode=yes" $H:bd.log $H:bd_mem.csv $H:bd_launcher.out $R/session/
  ssh -o BatchMode=yes $H "for r in $RUNS; do ls -la /mnt/group/runs/\$r/ 2>/dev/null; done" > $R/session/bucket_listing.txt 2>&1
  for c in $FETCH_CKPTS; do  # checkpoints for CPU-only evaluation (sha-verified against the bucket copy)
    d=$CKPT_DIR/$(dirname $c); mkdir -p $d
    rs=$(timeout 120 ssh -o BatchMode=yes $H "sha256sum /mnt/group/$c" 2>/dev/null | cut -d' ' -f1)
    timeout 600 scp -q -o BatchMode=yes $H:/mnt/group/$c $d/ && [ -n "$rs" ] && [ "$(sha256sum $d/$(basename $c) | cut -d' ' -f1)" = "$rs" ] \
      && log "CKPT_FETCHED $c $rs" || log "CKPT_FETCH_FAILED $c"
  done
  ls -R $R | head -60
  grep -E "TRAIN_RC|KEPT|LAST_STEP|_RC |EVAL_RC|BENCH_RC|SKIPPED|STOPPED|^LAT|^MEM|BD_END|BD_DONE" $R/session/bd.log
  close_and_wait "$ID"
  ece661 --json compute list 2>/dev/null | python3 -c "
import json,sys;L=json.load(sys.stdin);d=[x for x in L if x['id']=='$ID'][0];print('SESSION', d['id'], d['zone'], d['state'], d.get('running_hours'), d.get('est_cost_usd'), d.get('ended_at'))"
  log "BATCH_D_SESSION_COMPLETE zone=$zone"
  exit 0
done
log "NO CAPACITY in: $ZONES; stopping (no further requests)"
exit 1
