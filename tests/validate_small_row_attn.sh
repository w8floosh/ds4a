#!/usr/bin/env bash
# Correctness check for the fused small-row attention path.
#
# Two levels, because they answer different questions:
#
# 1. Kernel level. DS4_CUDA_SMALL_ROW_ATTN_AUDIT makes every call the hook
#    serves run the reference kernel it replaced (attention_decode_mixed_kernel)
#    beside the fused one and compares the head outputs. This is the pass/fail
#    criterion: no production shape may diverge.
#
# 2. End to end. Prefill logits with the fused path on and off. Not a pass/fail
#    criterion on its own: the reference path already moves the logits by several
#    units when only the prefill chunk size changes (2 vs 4 rows), because a
#    numerically different but equivalent reduction flips discrete MoE routing
#    downstream. The script measures that baseline and requires the fused path to
#    stay inside it.
#
# Usage: tests/validate_small_row_attn.sh [gguf] [rows...]
# Requires a CUDA machine with the model.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
GGUF=${1:-$ROOT/ds4flash.gguf}
shift || true
ROWS=("$@")
[ ${#ROWS[@]} -eq 0 ] && ROWS=(2 4)

WORK=${TMPDIR:-/tmp}/ds4_sra
mkdir -p "$WORK"
PROMPT=$WORK/prompt.txt
if [ ! -s "$PROMPT" ]; then
    python3 - "$PROMPT" <<'PY'
import sys
# 240 words (~490 tokens), a multiple of every row count under test.
line = " ".join(f"word{i}" for i in range(0, 240))
open(sys.argv[1], "w").write(line + "\n")
PY
fi

run() {  # run <tag> <chunk> [env...]
    local tag=$1 chunk=$2
    shift 2
    env "$@" "$ROOT/ds4" -m "$GGUF" -c 96000 -t 8 --gpu-devices 0,1 \
        --ssd-streaming --expert-arena 52GB --expert-arena-preload 52GB \
        --nothink --temp 0 -n 1 --prefill-chunk "$chunk" \
        --prompt-file "$PROMPT" --dump-logits "$WORK/$tag.json" \
        >/dev/null 2>"$WORK/$tag.err"
}

status=0

# Per chunk size: one reference run, and one audited fused run whose dump is
# also the end-to-end "on" side.
for rows in "${ROWS[@]}"; do
    run "${rows}_off" "$rows" DS4_CUDA_NO_SMALL_ROW_ATTN=1
    run "${rows}_on" "$rows" DS4_CUDA_SMALL_ROW_ATTN_AUDIT=1
    mismatches=$(grep -c "small-row AUDIT mismatch" "$WORK/${rows}_on.err" || true)
    worst=$(grep -o "small-row AUDIT calls=[0-9]* worst=[^ ]*" "$WORK/${rows}_on.err" \
            | tail -1 | sed 's/.*worst=//')
    calls=$(grep -o "small-row AUDIT calls=[0-9]*" "$WORK/${rows}_on.err" \
            | tail -1 | sed 's/.*calls=//')
    echo "chunk=$rows audit: calls=${calls:-?} worst=${worst:-?} mismatches=$mismatches"
    [ "$mismatches" != "0" ] && status=1
done
python3 - "$WORK" "${ROWS[@]}" <<'PY' || status=1
import json, sys
work, rows = sys.argv[1], [int(r) for r in sys.argv[2:]]

def load(tag):
    return json.load(open(f"{work}/{tag}.json"))

def diff(a, b):
    la, lb = a["logits"], b["logits"]
    return max(abs(x - y) for x, y in zip(la, lb)), max(la) - min(la)

# Reference path, different chunk size: the noise floor of an equivalent but
# reassociated reduction on this model.
base, spread = diff(load(f"{rows[0]}_off"), load(f"{rows[-1]}_off"))
print(f"reference chunk {rows[0]} vs {rows[-1]}: max|dlogit|={base:.3f} "
      f"({100 * base / spread:.2f}% of spread {spread:.1f})")
ok = True
for r in rows:
    d, _ = diff(load(f"{r}_on"), load(f"{r}_off"))
    fused = load(f"{r}_on")["argmax_token"]
    ref = load(f"{r}_off")["argmax_token"]
    rel = d / base if base else 0.0
    print(f"chunk {r}: fused vs reference max|dlogit|={d:.3f} "
          f"({rel:.2f}x the chunk-shape baseline) "
          f"argmax {'match' if fused['id'] == ref['id'] else 'differs'} "
          f"({fused['text']!r} vs {ref['text']!r})")
    if rel > 2.0:
        ok = False
sys.exit(0 if ok else 1)
PY
exit $status
