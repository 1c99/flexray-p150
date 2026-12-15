#!/usr/bin/env bash
# Device runs on a real p150: device tests, per-stage PCC, end-to-end Dice, the speed table, the server smoke.
# Everything lands in $OUT (packaging/evidence/p150/wavefive-r7-9700x/ by default) as <step>.log + <step>.log.exit (+ JSON). Every command that opens
# the device takes $LOCK (one card, shared with other jobs), one command at a time.
#
#   packaging/p150_run.sh                        # all steps; PY=python3 PORT=20301 ITERS=20 WARMUP=3 OUT=...
#   STEPS="stage e2e" packaging/p150_run.sh
#
# Needs: tt-metal v0.81.0-rc1 (18b718f8) with ttnn importable, the pinned weights (FLEXRAY_WEIGHTS_DIR), the fp32
# goldens in goldens/tensors (make_goldens.py). The stock open_device gives worker dispatch (11 x 10 grid).
# Device logits go to eval/scratch/p150_logits (gitignored), never over the ttsim ones in goldens/tensors.
#
# Steps (a later step runs even when an earlier one failed; every exit code is in <step>.log.exit):
#   env     ttnn / tt-metal facts -> env.json (no host name), and $PLATFORM (sanitized fingerprint) -> platform.json
#   device  pytest -m device per profile (op tests, live flagship e2e, traced ensemble and traced API bitwise)
#   stage   stage_pcc.py, 5 members x 2 samples x 2 profiles + the 3 negative controls -> stage_pcc/
#   e2e     e2e_dice.py cached (from the p150 logits) and live (upstream segmenter, 5 TT members) -> e2e/
#   speed   bench.py --speed-table per profile -> speed_table.<profile>.json, both under one hold of $LOCK
#   sweep   tools/precision_sweep.py, precision sweeps 3 and 4 -> precision/
#   smoke   uvicorn on $PORT + server/smoke_test.py per profile -> server_smoke.<profile>.json
#   card    tools/card_performance.py (the whole performance block, p150 section and speed rows included)
set -u
cd "$(dirname "$0")/.." || exit 2
OUT=${OUT:-packaging/evidence/p150/wavefive-r7-9700x}
PLATFORM=${PLATFORM:-$HOME/setup/platform.json}
LOGITS=eval/scratch/p150_logits
mkdir -p "$OUT/stage_pcc" "$OUT/e2e" "$OUT/precision" "$LOGITS"
PY=${PY:-python3} PORT=${PORT:-20301} ITERS=${ITERS:-20} WARMUP=${WARMUP:-3} LOCK=${LOCK:-$HOME/.p150.lock}
STEPS=${STEPS:-"env device stage e2e speed smoke sweep card"}
[ "$PORT" = 20000 ] && { echo "PORT 20000 is the shared serving port; use a private one"; exit 2; }
unset TT_METAL_SLOW_DISPATCH_MODE TT_METAL_SIMULATOR
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_DISABLE_TELEMETRY=1
MEMBERS="flux0375 flux000 flux025 flux050 flux075"

step() {  # step <name> <command...>
  local name=$1; shift
  echo "== $(date -u +%H:%M:%S) $name: $*"
  "$@" > "$OUT/$name.log" 2>&1
  echo $? > "$OUT/$name.log.exit"
  echo "   exit $(cat "$OUT/$name.log.exit")  ($OUT/$name.log)"
}

locked() { flock "$LOCK" "$@"; }

env_json() {
  "$PY" - <<'EOF' > "$OUT/env.json"
import json, os, platform, subprocess, time
import ttnn
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e: return f"error: {e}"
print(json.dumps({"recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "python": platform.python_version(), "ttnn": getattr(ttnn, "__version__", None),
                  "tt_metal_rev": sh('git -C "${TT_METAL_HOME:-.}" rev-parse HEAD'), "repo_rev": sh("git rev-parse HEAD"),
                  "tt_smi": sh("tt-smi -ls 2>&1 | head -40")}, indent=1))
EOF
  cp "$PLATFORM" "$OUT/platform.json"
}

sweep() {  # sweep <n> <base variants...>: one device process, its per-variant lines in precision/sweep<n>.log
  local n=$1; shift
  locked "$PY" tools/precision_sweep.py --out "$OUT/precision/sweep$n.json" --trace-time --variants "$@"
}

sweeps() {  # sweeps 3 and 4 (fast pinned to HiFi2 in enc0, the profile sweep 3 compares against)
  local F=fast+conv=HiFi2@enc0 E=enc0,enc1,enc2,enc3,enc4,enc5,enc6 rc=0
  step precision/sweep3 sweep 3 $F fast+conv=HiFi4@enc0 fast+conv=HiFi4@enc0,enc1 $F+conv=HiFi4@enc1,enc2 \
    fast+conv=HiFi4@enc0,enc1,enc2 fast+conv=HiFi4 $F+ups=accurate accurate || rc=1
  step precision/sweep4 sweep 4 accurate+w=split@enc5,enc6,dec0 accurate+w=float32@enc5,enc6,dec0 \
    accurate+w=split@$E,dec0 accurate+w=split || rc=1
  return $rc
}

stage_all() {
  local rc=0
  for prof in accurate fast; do for s in chest_pa_cc0 hand_pa_cc0; do for m in $MEMBERS; do
    locked "$PY" code/scripts/stage_pcc.py --member "$m" --profile "$prof" --sample "$s" \
      --out-dir "$OUT/stage_pcc" --logits-dir "$LOGITS" || rc=1
  done; done; done
  for c in "accurate swap_skip" "fast swap_skip" "fast flip_kernels"; do
    set -- $c
    locked "$PY" code/scripts/stage_pcc.py --member flux0375 --profile "$1" --sample chest_pa_cc0 --control "$2" \
      --out-dir "$OUT/stage_pcc" --logits-dir "$LOGITS" || rc=1
  done
  return $rc
}

e2e_all() {
  local rc=0
  for prof in accurate fast; do for s in chest_pa_cc0 hand_pa_cc0; do
    "$PY" code/scripts/e2e_dice.py --sample "$s" --profile "$prof" --logits-dir "$LOGITS" --out-dir "$OUT/e2e" || rc=1
    locked "$PY" code/scripts/e2e_dice.py --sample "$s" --profile "$prof" --live --out-dir "$OUT/e2e" || rc=1
  done; done
  for c in "accurate swap_skip" "fast swap_skip" "fast flip_kernels"; do
    set -- $c
    "$PY" code/scripts/e2e_dice.py --sample chest_pa_cc0 --profile "$1" --members flux0375 --control "$2" \
      --logits-dir "$LOGITS" --out-dir "$OUT/e2e" || rc=1
  done
  return $rc
}

device_tests() {  # device_tests <profile>
  mkdir -p "$OUT/e2e_flagship"
  FLEXRAY_PROFILE=$1 FLEXRAY_E2E_OUT="$OUT/e2e_flagship" FLEXRAY_TRACE_OUT="$OUT/trace_equal.$1.json" \
    FLEXRAY_API_TRACE_OUT="$OUT/api_trace_equal.$1.json" \
    locked "$PY" -m pytest -q -s -p no:cacheprovider -m device code/tt_flexray/tests
}

smoke() {  # smoke <profile>; the server is the only process holding the lock while it runs
  locked "$PY" code/scripts/served_smoke.py --port "$PORT" --profile "$1" --out "$OUT/server_smoke.$1.json" \
    --log "$OUT/server_smoke.$1.server.log"
}

for s in $STEPS; do
  case $s in
    env)    step env env_json ;;
    device) step device_tests.accurate device_tests accurate; step device_tests.fast device_tests fast ;;
    stage)  step stage stage_all ;;
    e2e)    step e2e e2e_all ;;
    speed)  exec 9> "$LOCK"; flock 9   # one hold for both profiles: no other job between or inside the rows
            for p in accurate fast; do
              step "speed_table.$p" "$PY" code/scripts/bench.py --speed-table --profile "$p" --iters "$ITERS" \
                --warmup "$WARMUP" --port "$PORT" --out "$OUT/speed_table.$p.json"
            done
            flock -u 9; exec 9>&- ;;
    smoke)  step server_smoke.accurate smoke accurate; step server_smoke.fast smoke fast ;;
    sweep)  sweeps ;;
    card)   step card bash -c "'$PY' tools/card_performance.py > /dev/null && '$PY' packaging/speed_table.py --check" ;;
    *)      echo "unknown step $s"; exit 2 ;;
  esac
done
sync
echo "== done $(date -u +%H:%M:%S)"
