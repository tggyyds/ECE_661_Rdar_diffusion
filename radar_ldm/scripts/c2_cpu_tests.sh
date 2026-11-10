#!/bin/bash
# CPU pre-launch tests for the C2 memory fixes (commit 4796e51). Unpaid; run before any paid J4 continuation.
#   T1  validation equivalence: pre-fix train_ldm.py (a417b2e) vs current, same tiny run -> identical per-frame CSV,
#       and no new processes during validation (val_mem events)
#   T2  persistent compile cache on the XLA CPU backend: run 1 saves graphs to <sync>/xla_cache/<key>, run 2 restores
#       them under the same key (the CPU PJRT backend cannot deserialize executables, so HITS are only checkable on TPU)
#   T3  invalidation: changed width -> different key; tampered manifest under the same key -> refused
# Usage: OUT=<dir> bash c2_cpu_tests.sh   (prints PASS/FAIL per test; exit code = number of failures)
set -u
OUT=${OUT:?}
Z=~/datasets/zjufast
PY=${PY:-/home/yt250/miniforge3/envs/lotus2/bin/python}
XPY=${XPY:?path to python with torch_xla (CPU PJRT)}
HERE=$(cd "$(dirname "$0")" && pwd)
AE=$HOME/ece661/results/runs/j2_ae_v1_s0/ae_v1_frozen.pt
rm -rf "$OUT"; mkdir -p "$OUT"
FAIL=0
D="--data $Z/coloradar_cascade_full_power_doppler_sync60ms --masks $Z/coloradar_cascade_obsmask_v1 --ae $AE --latent_cache $Z/latent_cache_ae_v1 --run_id t"

# ---- T1 -------------------------------------------------------------------------------------------------------------
git -C "$HERE" show a417b2e:radar_ldm/scripts/train_ldm.py > "$HERE/_old_train_ldm.py"
C="$D --device cpu --batch 4 --limit_train 64 --val_subset 16 --workers 2 --host_procs 4 --ckpt_every 4 --keep_every 4 --val_every 4 --warmup 2 --ema_start 2 --max_steps 4"
OMP_NUM_THREADS=16 timeout 1500 $PY "$HERE/_old_train_ldm.py" $C --out "$OUT/eq_old" > "$OUT/eq_old.log" 2>&1
OMP_NUM_THREADS=16 timeout 1500 $PY "$HERE/train_ldm.py" $C --out "$OUT/eq_new" > "$OUT/eq_new.log" 2>&1
rm -f "$HERE/_old_train_ldm.py"
$PY - "$OUT" <<'EOF' || FAIL=$((FAIL+1))
import csv, json, sys
o_, = sys.argv[1:]
def load(p): return {(r['config'], r['sequence'], r['frame']): r for r in csv.DictReader(open(p))}
o, n = load(f'{o_}/eq_old/val_step000004.csv'), load(f'{o_}/eq_new/val_step000004.csv')
diff = [(k, c) for k in o for c in o[k] if c in n.get(k, {}) and o[k][c] != n[k][c]]
L = [json.loads(l) for l in open(f'{o_}/eq_new/train_log.jsonl')]
vm = [r for r in L if r.get('event') == 'val_mem']
procs = [[p['procs'] for p in r['phases']] for r in vm]  # same-cmdline processes per phase, per validation
no_new_procs = bool(vm) and all(len(set(pp)) == 1 for pp in procs)
ok = len(o) == len(n) > 0 and set(o) == set(n) and not diff and any(r.get('event') == 'val_cache_built' for r in L) and no_new_procs
print(json.dumps({"T1": "PASS" if ok else "FAIL", "rows_old": len(o), "rows_new": len(n), "differing_cells": len(diff),
                  "val_mem_events": len(vm), "procs_per_phase": procs, "no_new_processes_during_validation": no_new_procs},
                 default=str))
sys.exit(0 if ok else 1)
EOF

# ---- T2 -------------------------------------------------------------------------------------------------------------
export LD_LIBRARY_PATH=/home/yt250/miniforge3/envs/lotus2/lib PJRT_DEVICE=CPU
C="$D --device xla --batch 32 --limit_train 96 --val_subset 32 --workers 2 --host_procs 4 --ckpt_every 2 --keep_every 2 --val_every 2 --warmup 1 --ema_start 1 --out $OUT/xt --sync_dir $OUT/xt_sync --compile_cache $OUT/xt_cache"
OMP_NUM_THREADS=32 timeout 3500 $XPY "$HERE/train_ldm.py" $C --max_steps 2 > "$OUT/xt_run1.log" 2>&1; R1=$?
rm -rf "$OUT/xt_cache"
OMP_NUM_THREADS=32 timeout 3500 $XPY "$HERE/train_ldm.py" $C --max_steps 4 > "$OUT/xt_run2.log" 2>&1; R2=$?
$PY - "$OUT" $R1 $R2 <<'EOF' || FAIL=$((FAIL+1))
import json, sys, glob
o_, r1, r2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
metas = sorted(glob.glob(f'{o_}/xt/run_meta*.json'))
cc = [json.load(open(m)).get('compile_cache', {}) for m in metas]
keys = glob.glob(f'{o_}/xt_sync/xla_cache/*/manifest.json')
restore2 = cc[-1].get('restore', {}) if cc else {}
ok = r1 == 0 and r2 == 0 and len(keys) == 1 and restore2.get('reason') == 'restored' and restore2.get('restored_files', 0) > 0
print(json.dumps({"T2": "PASS" if ok else "FAIL", "rc": [r1, r2], "cache_keys": len(keys), "run1_restore": cc[0].get('restore') if cc else None,
                  "run2_restore": restore2}))
sys.exit(0 if ok else 1)
EOF

# ---- T3 -------------------------------------------------------------------------------------------------------------
(cd "$HERE" && $XPY - "$OUT" <<'EOF') || FAIL=$((FAIL+1))
import sys, json, argparse, shutil, glob
sys.path.insert(0, '.'); sys.path.insert(0, '..')
import train_ldm as T
o_ = sys.argv[1]
base = dict(width=32, mode='diffusion', schedule='cosine', param='x0', batch=32, precision='fp32', elev_collapse=False,
            val_subset=32, device='xla', compile_cache=f'{o_}/xt_inv_cache', sync_dir=f'{o_}/xt_sync')
a = argparse.Namespace(**base); m = T.compile_cache_manifest(a)
r_same = T.compile_cache_restore(a, m)['reason']
b = argparse.Namespace(**{**base, 'width': 48}); mb = T.compile_cache_manifest(b)
r_width = T.compile_cache_restore(b, mb)['reason']
d = f'{o_}/xt_sync/xla_cache/{m["key"]}/manifest.json'
man = json.load(open(d)); shutil.copyfile(d, d + '.bak'); man['versions']['torch_xla'] = '0.0.0'; json.dump(man, open(d, 'w'))
r_tamper = T.compile_cache_restore(a, m)['reason']; shutil.move(d + '.bak', d)
ok = r_same == 'restored' and mb['key'] != m['key'] and r_width == 'no cache for this key' and 'mismatch' in r_tamper
print(json.dumps({"T3": "PASS" if ok else "FAIL", "same_args": r_same, "width_changed": r_width, "keys_differ": mb['key'] != m['key'],
                  "tampered_manifest": r_tamper}))
sys.exit(0 if ok else 1)
EOF
echo "C2_CPU_TESTS_FAILURES=$FAIL"
exit $FAIL
