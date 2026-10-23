#!/usr/bin/env bash
# Attention-stage crossover for the fused small-row path.
#
# End-to-end prefill throughput hides the attention change behind the expert
# fetch, so this reads the profiler's per-stage table instead: prefill the same
# prompt in chunks of N rows with the fused kernels enabled and disabled, and
# compare the time attributed to attention inside the prefill-chunk records.
#
# Usage: tests/small_row_crossover.sh [gguf] [rows...]
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
GGUF=${1:-$ROOT/ds4flash.gguf}
shift || true
ROWS=("$@")
[ ${#ROWS[@]} -eq 0 ] && ROWS=(2 4 8)

WORK=${TMPDIR:-/tmp}/ds4_sra_cross
mkdir -p "$WORK"
PROMPT=${PROMPT_FILE:-/tmp/p128.txt}

attn_ms() { # report -> summed attention ms in the prefill-chunk stage table
    python3 - "$1" <<'PY'
import sys
total, in_sec = 0.0, False
for line in open(sys.argv[1]):
    if line.startswith("stages on "):
        in_sec = line.startswith("stages on prefill")
        continue
    if not in_sec:
        continue
    cols = line.split()
    if len(cols) < 7:
        continue
    try:
        ms = float(cols[0])
    except ValueError:
        continue
    # Only the core QK^T/softmax/PV stage differs between the paths; the
    # surrounding attention stages (q_path, compressor, ...) do not. The stage
    # key is the last column, which survives the "0 B" bytes column.
    if cols[-1] == "attn/attention":
        total += ms
print(f"{total:.3f}")
PY
}

printf '%-6s %-12s %-12s %s\n' rows fused_ms cublas_ms speedup
for rows in "${ROWS[@]}"; do
    declare -A ms
    for variant in on off; do
        envs=()
        [ "$variant" = off ] && envs=(DS4_CUDA_NO_SMALL_ROW_ATTN=1)
        dump="$WORK/${rows}_${variant}.txt"
        env "${envs[@]}" "$ROOT/ds4" -m "$GGUF" -c 96000 -t 8 --gpu-devices 0,1 \
            --ssd-streaming --expert-arena 52GB --expert-arena-preload 52GB \
            --nothink --temp 0 -n 1 --prefill-chunk "$rows" \
            --prompt-file "$PROMPT" --profile-dump "$dump" --profile-kind prefill \
            --profile-records 1 >/dev/null 2>"$WORK/${rows}_${variant}.err"
        ms[$variant]=$(attn_ms "$dump")
    done
    python3 - "$rows" "${ms[on]}" "${ms[off]}" <<'PY'
import sys
rows, on, off = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
speed = f"{off / on:.2f}x" if on > 0 else "n/a"
print(f"{rows:<6} {on:<12.3f} {off:<12.3f} {speed}")
PY
done
