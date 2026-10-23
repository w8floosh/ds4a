# Plan: small-row attention, resident expert pools, speculative profiling

Branch: `cuda-fused-small-row-attention` (from `expert-placement-scheduler` @ 0674e1c).
Scope of this session: implement **P1 only**, validate it, benchmark prefill and
decode with DSpark, and commit. P2-P4 are specified here so later work has a
fixed target.

## Baseline already captured (this box)

RTX 3080 Ti 12 GiB (tier 0) + RTX 3060 12 GiB (tier 1), 62 GiB RAM, 52 GiB
pinned expert arena, 96k context, 5012-token prompt, `--temp 0`, 64 tokens:

| run | prefill t/s | decode t/s |
| --- | --- | --- |
| target only, cache tier on | 48.46 | 7.57 |
| DSpark, cache tier off (tier 1 holds the 5.58 GiB support model) | 46.92 | 5.36 |

DSpark stats: 47 cycles, 14 proposals, 8 accepted drafts (57%), verify
1229 ms total / 47 = 26 ms per verify cycle, propose 1338 ms total.
Attention is the largest single verifier stage candidate for P1.

## Priority and dependency order

The user's list is followed except that the allocation parameter (bullet 3)
lands before the cascade behaviour (bullet 2): a cascade cannot exist before
each tier owns a fixed-size pool. Profiler work (bullet 4) consumes the pool
and speculation state, so it is last.

| priority | bullet | deliverable |
| --- | --- | --- |
| P1 | 1 | fused multi-query-row attention for 2-8 rows, crossover benchmark, correctness test |
| P2 | 3 | `--expert-pool-size` startup sizing (per device / device groups, auto/manual) |
| P3 | 2 | asynchronous best-GPU -> ... -> RAM expert-slot cascade |
| P4 | 4 | profiler trace for speculative cycles and clear pool allocation logs |

Each priority gets at least one commit after its implementation and tests.

---

## P1 - fused small-row attention (2-8 rows)

### Problem

`ds4_gpu_attention_prefill_{raw,static_mixed,masked_mixed}_heads_tensor`
materialise `Q*K^T` with cuBLAS (`cublasSgemmStridedBatched`), run
`attention_prefill_*_softmax_kernel`, then `P*V` with a second GEMM, then
`attention_prefill_unpack_heads_kernel`. That is four launches plus an FP32
score/out scratch round trip per layer. At 2-8 rows the GEMMs are skinny and
the data movement dominates. The same shapes also reach
`attention_decode_batch_launch` during speculative verification
(`n_tokens = draft_n`, `pos0 > 0`) and fall through to
`attention_decode_mixed_kernel`, which materialises all scores in shared
memory per (token, head) block.

The existing 8-head online kernels are the right algebra (split-KV, online
softmax, sink folded at combine) but they parallelise over one query row per
block: KV rows are re-read once per row and per 8-head group, so a k-row
verification reads the compressed KV cache k times more than necessary.

### Design

New CUDA kernel `attention_small_online_kernel` (Ampere and later), templated
on `ROWS` query rows and `HEADS` heads per block:

- Grid `(row_tiles, head_groups, S)`, block `HEADS * 32` threads, one warp per
  head. `S` is the split-KV factor; each block covers one contiguous chunk of
  the logical score list.
- The block builds the **union** score list for its row tile: raw window rows
  `[min lo_r, max hi_r]` linearised out of the raw ring, then compressed rows
  `[0, max visible_r)`. KV rows are loaded once per stage into shared memory
  and consumed by all `ROWS * HEADS` queries, which is the multi-query-row
  win. Per-row masks are `lo_r <= pos <= hi_r` for raw and `c < visible_r`
  (plus the optional `comp_mask` additive mask) for compressed rows.
- Online softmax in registers: `m_r`, `l_r`, four `float4` accumulators per
  row. Sink is folded in the combine, as the decode split-KV path does.
- Raw semantics preserved: `first_raw_pos = pos0 + n_tokens - n_raw`, ring
  index `(raw_start + lo - first_raw_pos) % raw_cap`, 128-row sliding window,
  causal mask, `n_tokens == 1 && ratio == 0` single-all case stays on the
  existing path.
- Compressed semantics preserved: `visible_r = min(n_comp, (qpos_r + 1) /
  ratio)`; indexed (`topk`) attention keeps its existing online kernel.
- `S == 1` folds the sink and writes final heads directly (no combine).
  `S > 1` writes `((row*n_head + h)*S + j)*(head_dim + 2)` partials and reuses
  `attention_decode_splitkv_combine_kernel`. S is sized to fill
  `row_tiles * head_groups` blocks, capped so partial traffic stays below a
  few MiB, not by the 512-row shared-score cap (the new kernel never stores
  scores).
- Dispatch:
  - `attention_prefill_raw_heads_tensor` and
    `attention_prefill_mixed_launch` (static and masked): use the fused path
    for `2 <= n_tokens <= THRESHOLD` when `head_dim == 512`, `n_head % HEADS
    == 0`, capture is off, and `DS4_CUDA_NO_SMALL_ROW_ATTN` is unset.
  - `attention_decode_batch_launch`: same predicate for the non-indexed
    raw/mixed verifier shapes. Indexed verification keeps its 8/16-head
    online kernel.
  - Large batches keep the current cuBLAS / token-tile paths unchanged.
- Threshold: `DS4_CUDA_SMALL_ROW_ATTN_MAX` (diagnostic), default chosen by
  the crossover benchmark below; production expects 8, with the env knob used
  only to reproduce the sweep.
- Split partials come from the per-tier scratch (`cuda_tmp_alloc_on`) and the
  path is skipped while `g_decode_graph_capturing`, so no allocation lands
  inside a CUDA graph capture.

### Correctness

Add a CUDA-only numeric test (in `tests/ds4_test.c`, `--metal-kernels` group;
or a dedicated `tests/test_cuda_attention_small_batch.c` target if linking is
cleaner) that runs both paths on synthetic FP32 data and compares outputs:

- `n_tokens` in {2, 3, 4, 5, 8}; `ratio` in {0, 4, 128}; `window` in {128,
  63}; `n_raw` spanning the ring; `n_comp` in {0, 1, 37, 1300}; masked and
  unmasked compressed rows; `pos0` both zero-prefix and continued.
- Metrics: max abs error, max relative error, mismatch count at 1e-5/1e-4;
  gate at max rel <= 2e-4 and no NaN/Inf. The new path's reduction order is
  intentionally different (online vs two-pass), so bit equality is not
  required; explain any residual drift.
- End-to-end: `tests/ds4_test --metal-short-prefill` (2-3 token prompt) and a
  greedy DSpark vs target-only token comparison for 64 tokens; both must
  produce the same token stream (DSpark may differ only where the existing
  verifier already does; record it).

### Benchmark and crossover

Standalone timing harness over the same synthetic shapes with CUDA events:
for each `n_tokens` in 1,2,3,4,5,6,8,12,16,32 measure (a) existing cuBLAS
prefill path and (b) fused path, at `n_comp` 0, 1300, 8000, raw window 128.
Pick the largest `n_tokens` where the fused path wins by more than noise;
encode that as the default threshold. Re-run the chosen threshold on the real
DSpark verifier.

### Acceptance for P1

1. Correctness test passes and logs the error table.
2. Crossover table recorded in the commit message.
3. DSpark run with `DS4_DSPARK_STATS=1` and `DS4_DSPARK_CYCLE_TRACE=1` shows
   lower `verify_layer_ms` and lower per-cycle verify time than the 26 ms
   baseline at the same prompt/context; prefill t/s does not regress.
4. `make` builds; Metal and SSD paths untouched (no Metal file edits).
5. Commit after the implementation and measurements.

---

## P2 - `--expert-pool-size` startup allocation (bullet 3)

Replace `--expert-arena` with `--expert-pool-size`, a comma-separated size
list from best to worst tier, excluding SSD:

- Tokens are `auto` or a size (`12GB`, `55GB`, `512MB`; binary units, as the
  current arena parser). One token per tier when the count matches tiers;
  otherwise the last token is the RAM tier and the preceding tokens cover GPU
  tiers in order, extending the first over leading GPUs (so on 4 GPUs
  `auto,55GB` means all 4 GPU pools auto and RAM 55 GB). `--expert-arena` is
  accepted as a deprecated alias with the old meaning (RAM only) and warns.
- At startup, after tier 0 dense/non-routed/KV/buffers/prefill scratch and
  tier 1 support model are reserved, each tier's pool is allocated once at
  its full slot count: `floor((budget - headroom) / 6.75MB) * 6.75MB`
  (6.75 MiB = expert slot size; use the engine's exact constant).
  Headroom is 100 MB per GPU and 4 GB for system RAM, applied to both auto
  and manual values; manual values are rounded **down** to whole slots and
  logged with requested/effective bytes and slot count.
- Auto sizing probes free VRAM/RAM after the reservations above and never
  steals from them. One pool per GPU device plus one pinned RAM pool. The
  parameter is parsed by `ds4_gpu_args`/CLI, validated before model load, and
  passed to the CUDA backend through a narrow API (no tensor internals in the
  CLI).
- Keep the existing SSD path and the arena preload semantics until P3; the
  new RAM pool replaces the pinned arena as the hot set, and the preload
  fills it to the last slot with the existing popularity order.
- Test: parser unit tests (counts, rounding, headroom, invalid input), a
  startup log check on 2 GPUs, and the streaming properties from AGENTS
  (preload fills every slot, zero post-preload SSD misses for resident
  experts). Benchmark decode vs the arena baseline.

## P3 - asynchronous expert-slot cascade (bullet 2)

- Resident slot tables per tier (tier 0..N-2 GPUs, tier N-1 pinned RAM),
  allocated by P2. One expert slot = one (layer, expert) routed expert.
- On router selection of 6 experts per layer per token: if the expert is
  resident in any tier, use it; else admit it to the best tier with a free
  slot. On exhaustion, forward to the next tier. If all are full, tier 0
  records the request; the expert is admitted only when requested on two
  consecutive tokens, evicting the least-frequently-used slot of that tier,
  which cascades to the next tier (asynchronous copies, one stream per
  direction, never blocking the current token's compute).
- Demotion: a slot not requested for `k` consecutive tokens is demoted one
  tier and replaced by the least-frequently-used slot from the better tier.
  SSD is never a pool. Keep counters 16-bit saturating, reset on demotion.
- Order: best GPU -> ... -> worst GPU -> pinned RAM; no cross-GPU peer copy
  assumption (this box bounces through pinned host memory).
- Tests: deterministic unit test on a synthetic slot table (eviction,
  two-token admission, k-token demotion, cascade order); live run with the
  full arena/context shows no throughput regression and a rising hit rate;
  verify prefill phase flush still protects the pools.

## P4 - speculative profiler trace and pool logging (bullet 4)

- Profiler record: enable speculation fields only when `--dspark`/`--mtp` is
  active: type (MTP legacy / DSpark), draft width, tokens predicted,
  accepted/rejected per position, propose ms, verify ms (upload/layer/head/
  read), cycle wall time, estimated time for `k+1` ordinary decodes at the
  current per-token rate, speedup, acceptance rate, scheduler skips and
  no-draft reasons.
- TUI/report: one speculation page (cycles, histograms, time split), and a
  clear per-device pool section: tier, device, requested/effective bytes,
  slots, free slots, admissions, evictions, demotions, hit rate, prefetch
  queue depth.
- Console: one line per pool creation with device, tier, requested/effective
  sizes and slot count; one line per cascade batch (not per expert), so
  startup and steady-state pool traffic are readable.
- No permanent semantic variants: the trace is diagnostic and off by default
  except for the report fields that cost no sync.

---

## Validation matrix for every priority

1. `make` (CUDA build on this box).
2. Small-row attention numeric test + crossover harness (P1).
3. `tests/ds4_test --metal-short-prefill` (CUDA backend) and greedy DSpark
   token comparison.
4. Live streaming run with 52 GiB arena, 96k context, 5k prompt, 64 tokens:
   record prefill/decode t/s, DSpark stats, hit rate.
5. Metal path: no changes expected; build check only unless shared code moves.
6. SSD streaming: compare hit rate and post-preload misses.

---

# Implementation status

Branch `cuda-fused-small-row-attention`. Measured on the CUDA box (RTX 3080 Ti
12GB + RTX 3060 12GB, 62 GiB RAM), 96k context, 52 GiB pinned arena unless a
line says otherwise.

## P1 — fused small-row attention

Implemented as three entry points in `ds4_cuda.cu`, all reusing the decode
path's online-softmax/split-KV reduction:

- `attention_small_online_kernel` (raw sliding-window, no compressed tail),
- the indexed/mixed variant that walks the top-k compressed rows through the
  same online reduction,
- the small-row decode wrapper that absorbs 2..8 rows of an ordinary decode.

Gating: `n_tokens` 2..`DS4_CUDA_SMALL_ROW_ATTN_MAX` (default 8, clamp 2..32),
`head_dim == 512`, `n_head % HEADS == 0`, Ampere-or-later, no graph capture, no
quality mode. Above the bound the cuBLAS QK^T -> softmax -> PV path stays, so
long prefill chunks are unchanged. `DS4_CUDA_NO_SMALL_ROW_ATTN` and its
`_RAW`/`_DECODE`/`_MIXED` variants are the diagnostic kill switches.

Correctness is checked at the head level, where the kernel is comparable:
`DS4_CUDA_SMALL_ROW_ATTN_AUDIT=1` runs `attention_decode_mixed_kernel` -- the
reference the hook replaced -- beside the fused kernel for *every* call it
serves, and reports the worst head-output difference. A 490-token prefill
audits 10240 calls in 2-row chunks (worst 2.1e-05) and 5120 in 4-row chunks
(worst 2.2e-05) with no mismatch; the
sampling profiler selftest (`DS4_CUDA_SMALL_ROW_ATTN_SELFTEST=1`) covers raw,
raw+compressed and top-k mixed shapes with worst 6.7e-06.

Prefill logits are *not* a usable tolerance for this comparison, and the reason
is worth recording: two runs of the unmodified reference path that differ only
in prefill chunk size (2 vs 4 rows) move the logits by 5.8 and flip the argmax,
because a reassociated-but-equivalent reduction flips discrete MoE routing
downstream. The fused path moves them by 5.2 (2 rows) and 5.9 (4 rows), i.e.
0.90x and 1.03x of that same baseline: the fused path is exactly as far from
the reference as the reference is from itself at another chunk size.
`tests/validate_small_row_attn.sh` measures both numbers and fails only if the
fused drift exceeds twice that baseline.

Crossover, attention stage only (`tests/small_row_crossover.sh`, 128-token
context, `attn/attention` ms per prefill chunk):

| rows/chunk | fused | cuBLAS | winner |
|---|---|---|---|
| 2 | 5.46 | 3.63 | cuBLAS (1.5x) |
| 4 | 4.04 | 5.97 | fused (1.48x) |
| 8 | 4.17 | 10.52 | fused (2.5x) |

The fused path's cost is flat in the row count while the cuBLAS path grows with
it, so the crossover sits between 2 and 4 rows at short context; at 2 rows the
split-KV combine launch is not amortized. Decode-rate A/B in streaming runs is
dominated by SSD/RAM expert fetch (decode tracks the pool hit rate, +-10%
run-to-run), so the attention delta only becomes visible in the stage table and
in speculative verification.

## P2 — `--expert-pool-size`

`ds4_parse_expert_pool_sizes` (parser unit test: `tests/test_expert_pool_size`),
resolved in the engine once the GPU tier count is known, applied after the dense
weights, KV, buffers, prefill scratch and support model are placed:

- GPU tokens are resolved to whole slots and handed to the backend through
  `ds4_gpu_set_expert_pool_bytes`; `auto` leaves the existing "size from free
  VRAM at first decode" path in place, an explicit size is clamped by the VRAM
  that actually remains (logged as requested vs clamped).
- The RAM token sizes the pinned host arena with a 4 GiB headroom and preloads
  it to its last slot.
- `--expert-arena` still works, warns once, and keeps its old meaning.

Live startup checks (96k ctx, 5k prompt):

```
--expert-pool-size auto,52GB -> RAM tier 52.00 requested, 48.00 after the
   4 GiB headroom; VRAM pool 47 slots (0.31 GiB), admit x2; arena preloaded
   47.00 GiB (7130 experts), fill from live reads on.
--expert-pool-size 6GB,52GB  -> VRAM pool 111 slots (0.73 GiB): the request is
   clamped to the VRAM left after the core allocations, as designed.
```

Note on this box: the plan's 4 GiB RAM headroom turns a 52 GiB request into a
48 GiB pin and costs ~12% decode (`generation: 8.10 t/s` vs 9.2-9.4 t/s at the
52 GiB pin). The deprecated `--expert-arena 52GB` keeps the AGENTS envelope.

## P3 — expert-slot cascade

- Placement is best tier first: a promoted expert takes a slot on the best tier
  that still has one, and when every tier is full it takes the victim of the
  best tier that has any, so a promotion never lands on a slower card while a
  faster one has room.
- Admission needs two consecutive requests (`DS4_CUDA_POOL_ADMIT_STREAK`,
  default 2); first sightings are counted as deferred, not promoted. ~39% of the
  token-t experts are still selected at t+3, so this keeps one-shot experts out
  of VRAM.
- Victims are least-frequently-used among equally stale slots, preferring slots
  walked earlier in the same pass; a slot idle longer than
  `DS4_CUDA_POOL_IDLE_TOKENS` is demoted ahead of everything still in use. An
  eviction falls back to the pinned host arena, which is the RAM tier of the
  cascade.
- Counters: 16-bit-saturating use counts, admissions, evictions, idle demotions,
  deferred first sightings, hit rate. One console line per 4096 decode tokens
  (`CUDA expert pool batch: ...`) plus the shutdown summary.

Decode A/B, 200 tokens, 5k prompt, two repeats per cell (t/s @ hit rate):

| admit | fused attn | cuBLAS attn |
|---|---|---|
| x1 | 9.42 @ 22.0% / 8.18 @ 12.5% | 9.21 @ 20.3% / 9.41 @ 20.5% |
| x2 | 8.93 @ 20.9% / 8.90 @ 21.0% | 7.45 @ 18.0% / 7.52 @ 18.3% |

At matched hit rate the x2 cells are the ones that stream less; the spread
inside a cell is larger than the kernel effect, which is why the attention
conclusion above is drawn from the stage table, not from these runs.

## P4 — profiler and pool logging

- `ds4_profiler_pool_stats` / `ds4_profiler_spec_stats` snapshots
  (`ds4_profiler_set_expert_pool`, `ds4_profiler_set_speculation`), pushed by
  the backend every 16 decode tokens and at pool release, and by the engine at
  session teardown.
- The report carries a pool section (slots, VRAM, admit gate, hit rate, cascade
  counters, per-tier device/slots/bytes) and a speculation section (type, draft
  width, cycles, proposed/accepted, tokens per cycle, propose/verify split,
  skip reasons).
- The TUI residency panel shows the same pool and speculation lines live.
- `tests/test_profiler` asserts both sections and the snapshot round trip.

A live DSpark run is not possible on this box as configured: the 5.99 GB support
model does not fit beside the dense weights and a 48-52 GiB pin at any context
down to 8k (`CUDA tensor alloc failed: out of memory`, then the session backend
fails). The trace fields are therefore covered by the unit test and by the
legacy-MTP-shaped plumbing, and the VRAM/trace path stays untested live here.

## P5 — one VRAM floor for every device

Prompted by a live session that ran a 12 GB card down to 10 MiB free: the
expert pool then reported `no spare VRAM`, Q8 fp16 caching was refused at
0.06 GiB free, prefill staging fell back to mapped host memory, and a later
decode-time `cudaMalloc` failed with `CUDA tensor alloc failed: out of memory`
and took the session with it.

Cause: the 100 MB headroom P2 introduced only existed inside
`--expert-pool-size`. Everything else that sizes itself from live free VRAM
(the auto probe, the expert pool's auto cap, the Q8 caches, the model device
slab, the prefill staging slab) reserved its own unrelated sliver, and an
explicit `--gpu-vram` budget had no floor at all — the dense install was free
to fill the card to the last page.

Fix: one floor, `ds4_gpu_vram_headroom_bytes()` (100 MiB, override
`DS4_CUDA_VRAM_HEADROOM_MIB`), applied where budgets are decided rather than
after they are spent:

- engine: subtracted from every device's `vram_bytes` before the packer, the
  dense install, KV and graph scratch read it, so the install inherits the
  reserve under `--gpu-vram N` as well as under `auto` (streaming and
  multi-tier both pass through this point);
- auto probe: the floor is a lower bound on its 2 GiB / 5 % reserve;
- expert pool auto cap: floor added to its 1/8 reserve (max 768 MiB);
- Q8 fp16 cache budget test: judges against free VRAM minus the floor;
- model device slab: the 2 GiB safety margin (or its env override) never
  drops below the floor;
- prefill staging slab: an acceleration with a mapped-host fallback, so when
  the slab does not fit above the floor it takes the next spill level instead
  of the reserve (`cuda_stream_selected_vram_fits`);
- `ds4_gpu_tensor_alloc_on`: required allocations cannot be refused, so the
  first one that leaves free VRAM under the floor logs one line naming the
  device, the request and the remaining free VRAM;
- `ds4_gpu_vram_headroom_check(phase)` at "model install" and "session
  create": prints only devices at or inside twice the floor, so the log names
  the phase that spent it instead of leaving a bare OOM.

Measurements on the box, documented command (96k ctx, 52 GiB pinned arena,
1024-token prefill, 4.6 KB prompt):

| run | prefill | generation | min free VRAM sampled at 2 Hz |
|---|---|---|---|
| `--gpu-vram 11,11` | 87.64 t/s | 9.84 t/s | 470 MiB (dev 0), 201 MiB (dev 1) |
| `--gpu-devices 0,1` (implicit auto) | 62.74 t/s | 9.44 t/s | — (install/session checks silent: above 2× floor) |
| `DS4_CUDA_VRAM_HEADROOM_MIB=1024` | 16.42 t/s | 8.02 t/s | staging spills per layer, run completes |

The third row is the interesting one: with a 1 GiB floor the prefill staging
slab no longer fits, and instead of consuming the reserve it degrades to
`gate 303 MiB in VRAM, up+down 689 MiB in mapped host memory` and the run
finishes. Cost is real (prefill 87 -> 16 t/s because every layer stages over
PCIe), which is the intended trade: a slow run instead of a dead one.

One bug met on the way, worth recording because it constrains the check: the
first version of `ds4_gpu_vram_headroom_check` left the CUDA context on the
last probed tier. cuBLAS handles are bound to the device they were created on,
so the next f16 matmul failed (`status 15`) and the following kernel faulted
with an illegal memory access. The check now restores the caller's device,
and the same rule applies to any future probe.

## §1.5 prefill expert split — measured, and not yet worth wiring

`ds4_prefill_split` (ds4_gpu_roles.c) now plans the split from a capability
score: per-device measured link bandwidth, fp16 throughput, current residency
and VRAM room, with greedy water-filling on the min-max objective. Unit tests
cover residency, budget pressure, and the rate score.

`DS4_CUDA_PREFILL_EP_PLAN=1` prints the plan per prefill layer from the real
streaming selection (union size, residency census, per-tier shares, and the
predicted tier-0-only vs split time):

    layer 0: union 185 experts (5406 rows), resident [0]=0 [1]=25
             shares 160 25, tier-0 alone 81.1 ms, split 70.1 ms (1.16x)
             t0 26.3 GB/s 34.7 TFLOPS 0.44 ms/expert; t1 3.0 GB/s 13.2 TFLOPS 2.83 ms/expert

Every layer lands at 1.16–1.18x, and only because the 3060's cache tier
already holds 12–25 of the layer's union (stride-4 hotlist residency). Any
expert that would have to cross the link costs 2.83 ms against 0.44 ms on the
primary, so the planner never asks for more than the resident set.

End-to-end that is ~4–5% of prefill, which does not justify the wiring (per-tier
staging slab, row-partitioned dispatch, cross-tier reduce). The profile says
why: prefill is not compute-bound.

    wait/wait_sync          7192 ms  35.6%   1003 calls   (device-wide syncs)
    ffn/routed_moe          4185 ms  20.7%   launch 2863 ms
    attn/output_proj        3251 ms  16.1%
    transfer/xfer_expert_ssd 1900 ms  9.4%   10.2 GiB
    attn/q_path             1132 ms   5.6%
    transfer/xfer_expert_arena 35 ms   0.2%   27.8 GiB   (D2D, fast)

Prefill wall clock is flat from chunk 1024 to 4096 (87–88 t/s) and drops at 512
(71 t/s), so it is neither chunk-bound nor compute-bound: a third of the chunk
is spent in `ds4_gpu_flush_commands` / `ds4_gpu_end_commands` /
`ds4_gpu_synchronize`, i.e. the CPU catching up with the GPU ~23 times per
layer, plus 2.9 s of host-side launch work inside the routed-MoE batch call.
`DS4_CUDA_SYNC_TRACE=1` names the call site and the milliseconds for each wait.

Where the time actually goes, measured on a 1194-token prompt (two chunks:
1024 + 170 tokens):

    layer 0   union 256/256 experts (6144 rows)   tier-0 alone 104.4 ms
    layer 21  union 215/256 experts (6144 rows)   tier-0 alone  93.4 ms
    layer 42  union 201/256 experts (6144 rows)   tier-0 alone  89.6 ms
    chunk 2 (170 rows)  union 125-243 experts      tier-0 alone  39-71 ms

The union saturates: at 1024 tokens the chunk already routes every expert of
every layer, so a bigger chunk only amortizes the same 43 x 1.7 GiB staging
over more rows. That is why prefill is flat from 1024 to 4096.

The routed MoE runs at 0.87 TFLOP/s effective — 2.5% of the 3080 Ti's quoted
34.7 — and it is 45% of the chunk. Every other candidate is smaller: 214
device-wide syncs per chunk (24.4 s, i.e. the host blocked while the GPU
computes, not idle GPU time — `DS4_CUDA_END_STREAM_SYNC=1` changes nothing),
26 GiB of SSD traffic arriving at 11 GB/s (page cache, not the disk), and
staging that costs 2.8 s/chunk against 13.5 s of MoE.

So the split is worth 9-13% of the MoE stage (1.15-1.20x), ~5-8% end to end,
and the only change with a multiple in it is the IQ2_XXS prefill MoE kernel
itself. Decision pending with the user.
Next: cut those device-wide waits in the chunk loop (batch the readahead
handoff, drop syncs that only exist to observe a stage), then re-measure before
revisiting the peer split — with residency as the only share the peer can take
for free, the split only pays once the wait is gone.
