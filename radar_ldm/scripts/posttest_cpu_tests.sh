#!/bin/bash
# POST-TEST SUPPLEMENTARY: CPU / XLA-CPU tests before any paid TPU run (no TPU, no test split, $0).
#   P1  default path unchanged: train_ldm.py at HEAD~ (before the temporal flags) vs current, same tiny CPU run ->
#       identical training log losses and validation per-frame CSV
#   P2  eps-prediction (cosine) tiny run: finite losses, early checks, checkpoint; resume continues from the checkpoint
#   P3  x0-prediction with the LINEAR schedule: tiny run, finite losses, schedule recorded
#   P4  temporal K=3 (aligned, frame dropout 0.2) tiny CPU run + resume; temporal validity manifest written
#   P5  XLA-CPU (torch_xla 2.9 CPU PJRT): eps, linear and temporal runs with the TPU flags
#       (--opt_device_scalars --guard_version v2) -> lowering works, no non-finite loss, run completes
# Usage: OUT=<dir> XPY=<python with torch_xla> BASE_REV=<git rev> bash posttest_cpu_tests.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
PY=${PY:-$HOME/miniforge3/envs/lotus2/bin/python}
XPY=${XPY:?python with torch_xla}; OUT=${OUT:?}; BASE_REV=${BASE_REV:-HEAD}
DS=$HOME/datasets/zjufast
D="--data $DS/coloradar_cascade_full_power_doppler_sync60ms --masks $DS/coloradar_cascade_obsmask_v1 --ae $ROOT/results/runs/j2_ae_v1_s0/ae_v1_frozen.pt --latent_cache $DS/latent_cache_ae_v1"
C="$D --device cpu --batch 4 --limit_train 64 --val_subset 16 --workers 2 --host_procs 4 --ckpt_every 4 --keep_every 4 --val_every 4 --warmup 2 --ema_start 2"
mkdir -p "$OUT"; FAIL=0
pass() { echo "PASS $1"; }; fail() { echo "FAIL $1"; FAIL=$((FAIL+1)); }
# P1
git -C "$ROOT" show $BASE_REV:radar_ldm/scripts/train_ldm.py > "$HERE/_base_train_ldm.py"
OMP_NUM_THREADS=16 timeout 2000 $PY "$HERE/_base_train_ldm.py" $C --max_steps 4 --out "$OUT/p1_old" > "$OUT/p1_old.log" 2>&1
OMP_NUM_THREADS=16 timeout 2000 $PY "$HERE/train_ldm.py" $C --max_steps 4 --out "$OUT/p1_new" > "$OUT/p1_new.log" 2>&1
rm -f "$HERE/_base_train_ldm.py"
$PY - "$OUT" <<'PYEOF' && pass P1 || fail P1
import csv, json, sys
o = sys.argv[1]
def log(p): return [(r['step'], r['loss'], r['latent']) for r in map(json.loads, open(p)) if 'loss' in r]
def val(p): return {(r['config'], r['sequence'], r['frame']): r for r in csv.DictReader(open(p))}
a, b = log(f'{o}/p1_old/train_log.jsonl'), log(f'{o}/p1_new/train_log.jsonl')
va, vb = val(f'{o}/p1_old/val_step000004.csv'), val(f'{o}/p1_new/val_step000004.csv')
diff = [(k, c) for k in va for c in va[k] if c in vb.get(k, {}) and va[k][c] != vb[k][c]]
print('train log', a == b, len(a), '| val rows', len(va), len(vb), 'diffs', len(diff))
sys.exit(0 if a == b and a and len(va) == len(vb) > 0 and not diff else 1)
PYEOF
chk() {  # dir, min_step
$PY - "$1" "$2" <<'PYEOF'
import json, math, sys
d, n = sys.argv[1], int(sys.argv[2])
recs = [json.loads(l) for l in open(f'{d}/train_log.jsonl')]
import glob, torch
L = [r for r in recs if 'loss' in r]
st = torch.load(f'{d}/ckpt_latest.pt', map_location='cpu', weights_only=False)
ema_ok = all(torch.isfinite(e).all() for e in st['ema'])
ok = bool(L) and all(math.isfinite(r['loss']) for r in L) and st['step'] >= n and ema_ok
bad = []
for f in glob.glob(f'{d}/early_checks*.json'):
    bad += [k for k, v in json.load(open(f)).get('checks', {}).items() if not v.get('ok')]
val = sorted(glob.glob(f'{d}/val_step*.csv'))
print(d.split('/')[-1], 'ckpt_step', st['step'], 'finite_logged_loss+ema', ok, 'early_check_fail', bad, 'val_csvs', len(val))
ok = ok and len(val) >= 1 and not bad
sys.exit(0 if ok else 1)
PYEOF
}
# P2 eps + resume
OMP_NUM_THREADS=16 timeout 2000 $PY "$HERE/train_ldm.py" $C --param eps --max_steps 4 --out "$OUT/p2_eps" > "$OUT/p2_eps.log" 2>&1
OMP_NUM_THREADS=16 timeout 2000 $PY "$HERE/train_ldm.py" $C --param eps --max_steps 8 --out "$OUT/p2_eps" > "$OUT/p2_eps_resume.log" 2>&1
chk "$OUT/p2_eps" 8 && grep -q '"param": "eps"' "$OUT/p2_eps/run_meta.json" && ls "$OUT"/p2_eps/run_meta_resume4.json >/dev/null 2>&1 && pass P2 || fail P2
# P3 linear
OMP_NUM_THREADS=16 timeout 2000 $PY "$HERE/train_ldm.py" $C --schedule linear --max_steps 4 --out "$OUT/p3_lin" > "$OUT/p3_lin.log" 2>&1
chk "$OUT/p3_lin" 4 && grep -q '"name": "linear"' "$OUT/p3_lin/run_meta.json" && pass P3 || fail P3
# P4 temporal + resume
OMP_NUM_THREADS=16 timeout 3000 $PY "$HERE/train_ldm.py" $C --temporal_frames 3 --max_steps 4 --out "$OUT/p4_tmp" > "$OUT/p4_tmp.log" 2>&1
OMP_NUM_THREADS=16 timeout 3000 $PY "$HERE/train_ldm.py" $C --temporal_frames 3 --max_steps 8 --out "$OUT/p4_tmp" > "$OUT/p4_tmp_resume.log" 2>&1
chk "$OUT/p4_tmp" 8 && ls "$OUT"/p4_tmp/run_meta_resume4.json >/dev/null && test -s "$OUT/p4_tmp/temporal_train.json" && grep -q '"temporal"' "$OUT/p4_tmp/run_meta.json" && pass P4 || fail P4
# P5 XLA-CPU with TPU flags
XC="$D --device xla --batch 32 --limit_train 128 --val_subset 32 --workers 2 --host_procs 4 --ckpt_every 4 --keep_every 4 --val_every 4 --warmup 2 --ema_start 2 --max_steps 4 --opt_device_scalars --guard_version v2"
for v in "eps:--param eps" "lin:--schedule linear" "tmp:--temporal_frames 3"; do
  n=${v%%:*}; f=${v#*:}
  PJRT_DEVICE=CPU LD_LIBRARY_PATH=$HOME/miniforge3/envs/lotus2/lib OMP_NUM_THREADS=32 timeout 5400 $XPY "$HERE/train_ldm.py" $XC $f --out "$OUT/p5_$n" > "$OUT/p5_$n.log" 2>&1
  chk "$OUT/p5_$n" 4 && pass "P5_$n" || fail "P5_$n"
done
echo "FAILURES $FAIL"; exit $FAIL
