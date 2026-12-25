#!/usr/bin/env bash
# flash-attention-mars functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh              # full gate (GPU1 + flock)
#   FA_TEST_GPU=0 bash mars/tests/run_all.sh
#
# Steps (each under timeout; SUMLINE per step; exit 0 = all pass):
#   1 env        probe: torch/flash_attn import + GPU visibility + ht-smi
#   2 subs       four fa-subs wheels smoke (test_fa_subs.py, 50 cases vs torch ref)
#   3 grads      fwd/bwd gradient parity (verify_grads.py, 12 checks)
#   4 gtype4     grid-layout precision parity (verify_gtype4.py)
#   5 bwd_cfg1   bwd default-config gradient spot check (check_bwd_cfg1.py)
#
# GPU discipline: CUDA_VISIBLE_DEVICES default 1 (GPU0 may host external
# workloads); serialized via flock on $FA_TEST_LOCK (default
# /home/test/.gpu-test.lock); release verified via ht-smi post-run.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# repo-root self-check (relative depth guard)
if [ ! -f "$REPO/setup.py" ] || [ ! -d "$REPO/flash_attn" ]; then
    echo "run_all.sh: repo-root self-check FAILED (looked in $REPO)" >&2
    exit 4
fi

# GPU lock (re-exec under flock)
LOCK="${FA_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${FA_TEST_LOCKED:-}" ] && [ -e "$(dirname "$LOCK")" ] && command -v flock >/dev/null 2>&1; then
    export FA_TEST_LOCKED=1
    exec flock -w "${FA_TEST_LOCK_TIMEOUT:-7200}" "$LOCK" bash "$0" "$@"
fi

# environment
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_HOME="${CUDA_HOME:-$HOME/fa-cudir}"
export PATH="$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
export CUDA_VISIBLE_DEVICES="${FA_TEST_GPU:-1}"
GPU="$CUDA_VISIBLE_DEVICES"
STEP_TIMEOUT="${FA_STEP_TIMEOUT:-1800}"

PY="${FA_PYTHON:-}"
if [ -z "$PY" ]; then
    for cand in "$HOME/fa-venv/bin/python" python3; do
        [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1 && \
            "$cand" -c "import torch, flash_attn" >/dev/null 2>&1 && { PY="$cand"; break; }
    done
fi
[ -n "$PY" ] || { echo "FATAL: no python with torch+flash_attn found" >&2; exit 4; }

REPORT="${FA_REPORT:-/tmp/fa-mars-functional-$(date +%Y%m%d-%H%M%S)-$$.log}"
declare -a RESULTS=(); RC_ALL=0

echo "=== flash-attention-mars functional test runner ==="
echo "repo: $REPO | python: $PY | gpu: $GPU | report: $REPORT"

run_step() {  # run_step <name> <cmd...>
    local name="$1"; shift
    echo; echo "===== $name ====="
    if timeout "$STEP_TIMEOUT" "$@" 2>&1 | tee -a "$REPORT"; then
        rc=${PIPESTATUS[0]}
    else
        rc=${PIPESTATUS[0]}
    fi
    echo "SUMLINE $name rc=$rc" | tee -a "$REPORT"
    RESULTS+=("$name:$rc")
    [ "$rc" -ne 0 ] && RC_ALL=1
}

# step 1: env probe
echo; echo "===== env ====="
ht-smi 2>/dev/null | tail -6 || true
(cd /tmp && "$PY" - <<'EOF' 2>&1 | tee -a "$REPORT"
import torch, flash_attn
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "| devices:", torch.cuda.device_count())
print("flash_attn:", flash_attn.__version__)
EOF
)

# test_fa_subs.py needs the four fa-subs wheels importable (isolated install
# dir on PYTHONPATH; see AGENTS.md runner record). Set FA_SUBS_PATH or let
# the runner auto-detect the conventional location.
SUBS_HINT="${FA_SUBS_PATH:-}"
if [ -z "$SUBS_HINT" ] && [ -d "$HOME/fa-subs-pkgs" ]; then SUBS_HINT="$HOME/fa-subs-pkgs"; fi
if [ -n "$SUBS_HINT" ]; then
    echo "[info] fa-subs via PYTHONPATH=$SUBS_HINT"
    export PYTHONPATH="$SUBS_HINT${PYTHONPATH:+:$PYTHONPATH}"
fi
run_step subs "$PY" "$HERE/test_fa_subs.py"
run_step grads     "$PY" "$HERE/verify_grads.py"
run_step gtype4    "$PY" "$HERE/verify_gtype4.py"
run_step bwd_cfg1  "$PY" "$HERE/check_bwd_cfg1.py"

echo; echo "===== summary ====="
printf '%s\n' "${RESULTS[@]}" | tee -a "$REPORT"
echo; echo "== ht-smi (post-run; Process section must show no leftover) =="
ht-smi 2>/dev/null | tail -6 || true

if [ "$RC_ALL" -eq 0 ]; then
    echo "RESULT: ALL PASS"; exit 0
else
    echo "RESULT: FAILURES PRESENT"; exit 1
fi
