#!/bin/bash
# Mock rehearsal of run_posttest_tpu.sh (no TPU, no data, no training): fake python dispatches on the script name.
#   M1 eps+lin normal          -> both trained, KEPT final checkpoints, BD_DONE
#   M2 existing checkpoint     -> ABORT before staging (no resume / retry)
#   M3 eps guard stop (rc 1)   -> PT_eps_STOPPED, lin still trained (independent single-factor runs), no retry
#   M4 too little time         -> PT_*_SKIPPED, nothing trained
#   M5 tmp + bench             -> temporal trained, bench for temporal and Tiny-S s0 DDPM-1000
#   M6 test sequence staged    -> ABORT (test split must never be on the VM)
#   M7 unknown job             -> ABORT
#   M8 tmpr + speed gate pass  -> trained with --temporal_gather rows, bench uses the tmpr checkpoint
#   M9 tmpr + speed gate fail  -> SPEED_ABORT, run stopped, no temporal bench
#   M10 tmpi (input-space)     -> --temporal_gather input, 24 workers, bench uses the tmpi checkpoint
#   M11 tmpif (full run)       -> as tmpi with --val_every 5000, no bench; other jobs keep 2500
#   M12 tmpifr w/o checkpoint  -> ABORT;  M13 tmpifr with ckpt_latest -> RESUME_FROM, trained, temporal bench, --val_every 10000
#   M14 tmpif (fresh job) with existing checkpoint -> still ABORT
# Usage: OUT=<dir> bash posttest_launcher_mock.sh   (exit code = number of failed scenarios)
set -u
HERE=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:?}; mkdir -p "$OUT"; FAIL=0
REAL_SPLITS=$HOME/datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms/splits.json
scenario() {  # name, env..., expectations checked by caller
  local name=$1; shift
  local H=$OUT/$name; rm -rf "$H"; mkdir -p "$H/home/radar_ldm/scripts" "$H/group/runs/j2_ae_v1_s0" "$H/group/runs/j4_tinys_x0cos_s0" "$H/group/datasets/latent_cache_ae_v1"
  cp "$HERE/run_posttest_tpu.sh" "$H/home/radar_ldm/scripts/"
  echo x > "$H/home/radar_ldm/scripts/train_ldm.py"
  echo "opt_device_scalars guard_version temporal_frames r_float HOST_MEMORY_LOW NON_FINITE" >> "$H/home/radar_ldm/scripts/train_ldm.py"
  (cd "$H/home/radar_ldm" && sha256sum scripts/train_ldm.py > CODE_SHA256SUMS)
  echo ae > "$H/group/runs/j2_ae_v1_s0/ae_v1_frozen.pt"; echo ck > "$H/group/runs/j4_tinys_x0cos_s0/ckpt_step30000.pt"
  cat > "$H/fakepy" <<'PYEOF'
#!/bin/bash
case "$*" in
  *stage_data.py*) d=$HOME/data/coloradar_cascade_full_power_doppler_sync60ms; mkdir -p $d; cp $REAL_SPLITS $d/
                   [ "${MOCK_STAGE_TEST:-0}" = 1 ] && mkdir -p $d/$(python3 -c "import json;print(json.load(open('$REAL_SPLITS'))['sequences']['test'][0])"); exit 0;;
  *mem_monitor.py*) exit 0;;
  *"-m pip"*) echo "torch==mock"; exit 0;;
  *train_ldm.py*) run=$(echo "$*" | grep -oE -- '--run_id [^ ]+' | cut -d' ' -f2); sd=$(echo "$*" | grep -oE -- '--sync_dir [^ ]+' | cut -d' ' -f2)
                  mkdir -p $HOME/runs/$run $sd; echo "ARGS $*" >> $HOME/train_calls.log
                  rcvar=MOCK_RC_$(echo $run | tr -c 'a-zA-Z0-9_\n' '_'); rc=${!rcvar:-0}
                  echo '{"step": 100, "loss": 1.0}' > $HOME/runs/$run/train_log.jsonl
                  spsvar=MOCK_SPS_$(echo $run | tr -c 'a-zA-Z0-9_\n' '_')
                  if [ -n "${!spsvar:-}" ]; then echo "{\"step\": 300, \"loss\": 1.0, \"s_per_step\": ${!spsvar}}" >> $HOME/runs/$run/train_log.jsonl; sleep 6; fi
                  if [ "$rc" = 0 ]; then echo f > $sd/ckpt_final.pt; echo s > $sd/ckpt_step30000.pt; else echo l > $sd/ckpt_latest.pt; fi
                  exit $rc;;
  *posttest_bench.py*) o=$(echo "$*" | grep -oE -- '--out [^ ]+' | cut -d' ' -f2); echo '{}' > $o; echo "BENCH $*" >> $HOME/bench_calls.log; exit 0;;
esac
echo "fakepy: unhandled $*" >&2; exit 9
PYEOF
  chmod +x "$H/fakepy"
  # the launcher copies the frozen AE and checks its sha: make the mock AE hash match by patching the expected value
  sed -i "s/^AE_SHA=.*/AE_SHA=$(sha256sum "$H/group/runs/j2_ae_v1_s0/ae_v1_frozen.pt" | cut -d' ' -f1)/; s/^J4S0_SHA=.*/J4S0_SHA=$(sha256sum "$H/group/runs/j4_tinys_x0cos_s0/ckpt_step30000.pt" | cut -d' ' -f1)/" "$H/home/radar_ldm/scripts/run_posttest_tpu.sh"
  (cd "$H/home/radar_ldm" && sha256sum scripts/train_ldm.py > CODE_SHA256SUMS)
  env -i PATH=$PATH HOME="$H/home" REAL_SPLITS=$REAL_SPLITS GROUP_MNT="$H/group" BD_SETUP=true PYV="$H/fakepy" GIT_SHA=mock "$@" \
    bash "$H/home/radar_ldm/scripts/run_posttest_tpu.sh" > "$H/launcher.out" 2>&1
  echo "$H"
}
expect() {  # name, dir, grep-pattern(s) that must appear; prefix '!' = must NOT appear
  local name=$1 dir=$2; shift 2; local ok=1
  for p in "$@"; do
    if [ "${p:0:1}" = "!" ]; then grep -qE -- "${p:1}" "$dir/home/bd.log" && { echo "  unexpected: ${p:1}"; ok=0; }
    else grep -qE -- "$p" "$dir/home/bd.log" || { echo "  missing: $p"; ok=0; }; fi
  done
  [ $ok = 1 ] && echo "PASS $name" || { echo "FAIL $name"; sed 's/^/    /' "$dir/home/bd.log" | tail -15; FAIL=$((FAIL+1)); }
}
d=$(scenario M1 P_JOBS="eps lin" P_HOURS=6.5)
expect M1 $d "STAGED" "PT_eps_TRAIN_RC=0" "PT_lin_TRAIN_RC=0" "KEPT pt_tinys_eps_cos_s1 ckpt_final.pt" "KEPT pt_tinys_x0_lin_s1 ckpt_final.pt" "BD_DONE" "!ABORT" "!BENCH_RC"
grep -q -- "--param eps" $d/home/train_calls.log && grep -q -- "--schedule linear --param x0" $d/home/train_calls.log && grep -q -- "--seed 1" $d/home/train_calls.log \
  && grep -q -- "--guard_version v2" $d/home/train_calls.log && echo "PASS M1_args" || { echo "FAIL M1_args"; FAIL=$((FAIL+1)); }
d=$OUT/M2; rm -rf $d; mkdir -p $d/group/runs/pt_tinys_eps_cos_s1; echo x > $d/group/runs/pt_tinys_eps_cos_s1/ckpt_latest.pt
# scenario() recreates the dir, so pre-create the checkpoint via a wrapper env hook instead
d=$(scenario M2pre P_JOBS="eps" P_HOURS=6.5); mkdir -p $d/group/runs/pt_tinys_eps_cos_s1; echo x > $d/group/runs/pt_tinys_eps_cos_s1/ckpt_latest.pt
env -i PATH=$PATH HOME="$d/home" REAL_SPLITS=$REAL_SPLITS GROUP_MNT="$d/group" BD_SETUP=true PYV="$d/fakepy" GIT_SHA=mock P_JOBS="eps" P_HOURS=6.5 \
  bash "$d/home/radar_ldm/scripts/run_posttest_tpu.sh" > "$d/launcher2.out" 2>&1
expect M2 $d "ABORT .*already has checkpoints" "!STAGED"
d=$(scenario M3 P_JOBS="eps lin" P_HOURS=6.5 MOCK_RC_pt_tinys_eps_cos_s1=1)
expect M3 $d "PT_eps_TRAIN_RC=1" "PT_eps_STOPPED" "PT_lin_TRAIN_RC=0" "BD_DONE"
[ "$(grep -c pt_tinys_eps_cos_s1 $d/home/train_calls.log)" = 1 ] && echo "PASS M3_no_retry" || { echo "FAIL M3_no_retry"; FAIL=$((FAIL+1)); }
d=$(scenario M4 P_JOBS="eps lin" P_HOURS=2.0)
expect M4 $d "PT_eps_SKIPPED" "PT_lin_SKIPPED" "!PT_eps_START" "BD_DONE"
d=$(scenario M5 P_JOBS="tmp" P_HOURS=7 P_BENCH=1)
expect M5 $d "PT_tmp_TRAIN_RC=0" "BENCH_RC tmp=0" "BENCH_RC tinys_s0=0" "BD_DONE"
grep -q "temporal_frames 3 --temporal_mode aligned --frame_dropout 0.2" $d/home/train_calls.log && grep -q "ddpm1000" $d/home/bench_calls.log \
  && echo "PASS M5_args" || { echo "FAIL M5_args"; FAIL=$((FAIL+1)); }
d=$(scenario M6 P_JOBS="eps" P_HOURS=6.5 MOCK_STAGE_TEST=1)
expect M6 $d "ABORT test sequences staged" "!PT_eps_START"
d=$(scenario M7 P_JOBS="eps foo" P_HOURS=6.5)
expect M7 $d "ABORT unknown job foo" "!STAGED"
d=$(scenario M8 P_JOBS="tmpr" P_HOURS=7 P_BENCH=1 P_MAX_SPS=0.8 GATE_POLL=1 MOCK_SPS_pt_tinys_tmp3r_s1=0.55)
expect M8 $d "PT_tmpr_SPEED_OK step=300 s_per_step=0.55" "PT_tmpr_TRAIN_RC=0" "KEPT pt_tinys_tmp3r_s1 ckpt_final.pt" "BENCH_RC tmp=0" "BD_DONE" "!SPEED_ABORT"
grep -q -- "--temporal_gather rows" $d/home/train_calls.log && grep -q "pt_tinys_tmp3r_s1/ckpt_final.pt" $d/home/bench_calls.log \
  && echo "PASS M8_args" || { echo "FAIL M8_args"; FAIL=$((FAIL+1)); }
d=$(scenario M9 P_JOBS="tmpr" P_HOURS=7 P_BENCH=1 P_MAX_SPS=0.8 GATE_POLL=1 MOCK_SPS_pt_tinys_tmp3r_s1=16.7)
expect M9 $d "PT_tmpr_SPEED_ABORT step=300 s_per_step=16.7 > 0.8" "PT_tmpr_STOPPED" "!KEPT pt_tinys_tmp3r_s1 ckpt_final.pt" "!BENCH_RC tmp" "BENCH_RC tinys_s0=0" "BD_DONE"
d=$(scenario M10 P_JOBS="tmpi" P_HOURS=7.5 P_BENCH=1 P_MAX_SPS=0.7 GATE_POLL=1 MOCK_SPS_pt_tinys_tmp3i_s1=0.45)
expect M10 $d "PT_tmpi_SPEED_OK step=300 s_per_step=0.45" "PT_tmpi_TRAIN_RC=0" "KEPT pt_tinys_tmp3i_s1 ckpt_final.pt" "BENCH_RC tmp=0" "BD_DONE"
grep -q -- "--temporal_gather input" $d/home/train_calls.log && grep -q -- "--workers 24" $d/home/train_calls.log \
  && ! grep -q -- "--workers 24" <(grep -v tmp3i $d/home/train_calls.log) && grep -q "pt_tinys_tmp3i_s1/ckpt_final.pt" $d/home/bench_calls.log \
  && echo "PASS M10_args" || { echo "FAIL M10_args"; FAIL=$((FAIL+1)); }
d=$(scenario M11 P_JOBS="tmpif" P_HOURS=7.2 P_BENCH=0 P_MAX_SPS=0.8 GATE_POLL=1 MOCK_SPS_pt_tinys_tmp3i_full_s1=0.75)
expect M11 $d "PT_tmpif_SPEED_OK step=300 s_per_step=0.75" "PT_tmpif_TRAIN_RC=0" "KEPT pt_tinys_tmp3i_full_s1 ckpt_final.pt" "!BENCH_RC" "BD_DONE"
grep -q -- "--temporal_gather input" $d/home/train_calls.log && grep -q -- "--workers 24" $d/home/train_calls.log && grep -q -- "--val_every 5000" $d/home/train_calls.log \
  && echo "PASS M11_args" || { echo "FAIL M11_args"; FAIL=$((FAIL+1)); }
grep -h -- "--val_every 2500" $OUT/M1/home/train_calls.log >/dev/null && echo "PASS M11_default_val_every" || { echo "FAIL M11_default_val_every"; FAIL=$((FAIL+1)); }
d=$(scenario M12pre P_JOBS="tmpifr" P_HOURS=4 P_BENCH=1)
expect M12 $d "ABORT resume job tmpifr: .*ckpt_latest.pt missing" "!STAGED"
d=$(scenario M13pre P_JOBS="tmpifr" P_HOURS=4 P_BENCH=1); mkdir -p $d/group/runs/pt_tinys_tmp3i_full_s1; echo l > $d/group/runs/pt_tinys_tmp3i_full_s1/ckpt_latest.pt
env -i PATH=$PATH HOME="$d/home" REAL_SPLITS=$REAL_SPLITS GROUP_MNT="$d/group" BD_SETUP=true PYV="$d/fakepy" GIT_SHA=mock P_JOBS="tmpifr" P_HOURS=4 P_BENCH=1 \
  bash "$d/home/radar_ldm/scripts/run_posttest_tpu.sh" > "$d/launcher2.out" 2>&1
expect M13 $d "RESUME_FROM [0-9a-f]{64}" "STAGED" "PT_tmpifr_TRAIN_RC=0" "KEPT pt_tinys_tmp3i_full_s1 ckpt_final.pt" "BENCH_RC tmp=0" "BENCH_RC tinys_s0=0" "BD_DONE" "!ABORT"
grep -q -- "--run_id pt_tinys_tmp3i_full_s1" $d/home/train_calls.log && grep -q -- "--val_every 10000" $d/home/train_calls.log && grep -q -- "--temporal_gather input" $d/home/train_calls.log \
  && echo "PASS M13_args" || { echo "FAIL M13_args"; FAIL=$((FAIL+1)); }
d=$(scenario M14pre P_JOBS="tmpif" P_HOURS=7.2); mkdir -p $d/group/runs/pt_tinys_tmp3i_full_s1; echo l > $d/group/runs/pt_tinys_tmp3i_full_s1/ckpt_latest.pt
env -i PATH=$PATH HOME="$d/home" REAL_SPLITS=$REAL_SPLITS GROUP_MNT="$d/group" BD_SETUP=true PYV="$d/fakepy" GIT_SHA=mock P_JOBS="tmpif" P_HOURS=7.2 \
  bash "$d/home/radar_ldm/scripts/run_posttest_tpu.sh" > "$d/launcher2.out" 2>&1
expect M14 $d "ABORT .*already has checkpoints" "!STAGED"
echo "MOCK_FAILURES $FAIL"; exit $FAIL
