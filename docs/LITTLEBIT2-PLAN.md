# LittleBit-2 in ds4 — work plan

> **STATUS: VIABLE ONLY WITH QAT — PTQ-INIT UNUSABLE END-TO-END (2026-12-02).**
> End-to-end PPL probe on the paper's own flagship (Llama-2-7B, WikiText-2
> raw test, 131k tokens, dense fp32 CPU baseline PPL 6.1826): replacing ALL
> 32 MLPs with LB2 rank-804 (0.55 bpp) gives PPL 40,775 (x6,595 collapse).
> Depth curve is NON-MONOTONE (8/32: PPL 10.5k, 16/32: PPL 6.4k, 32/32:
> 40.8k) -- mixed stacks feed out-of-distribution residuals into the
> remaining dense layers (quantization incoherence), so partial replacement
> is not a gradual option; the paper's published quality (PPL ~2x) is
> POST-QAT and the init-to-post gap is the QAT workload. Weight recon mean
> 0.7916 over 96 matrices vs truncation floor 0.6228 (top-804 = 61.2% of
> energy, exact f64 SVD). LB2 MLP output norm is 0.21-0.30x dense through
> SwiGLU: the beta projection is fit in matrix space, not through the
> activation -- activation-aware calibration (what the paper does) is the
> concrete init-improvement lead. LB2 forward is 1.27x faster than dense
> even on CPU; speed is not the issue, quality is.
> Control measurement on the paper's own flagship (Llama-2-7B, official
> ungated mirror, FP16) and on Qwen2.5-7B-Instruct (BF16) shows FLAT spectra
> too (gamma -0.05..-0.39, energy at the 0.55bpp rank 41-61%). Flat spectra
> are the norm across modern LLMs including the paper's models; the paper's
> own quality record (PPL ~11.5 at 0.55bpp vs ~5.9 base on Llama-3-8B) is the
> correct yardstick, not energy retention. Correction of my earlier
> "unviable" verdict: that compared sub-1-bit energy retention to 4-bit
> quantization, which no sub-1-bit method can pass.
> Conversion source constraint stands: official V4 Flash experts exist ONLY
> as MXFP4 (I8-packed E2M1 + E8M0/32); the crusoeai "BF16" was its dequant.
> Converter fixes (027c7f8, found by the layer-local quality probe): the torch
> port scaled both factors by the Gram eigenvalue sqrt (product sigma^2), and
> the QR of the Ritz bases scrambled the per-column (u_i, v_i) pairing on
> flat spectra, so real-matrix recon was garbage (~1.0, cos ~0) while the
> synthetic selftest passed. Fix: re-align pairs via the small cross-Gram
> M = U^T W V (SVD r x r), scale each factor by sqrt(sigma). Real layer-7
> gate_proj at r=804: rel 1.000 -> 0.776 vs float floor ~0.66-0.70.
> Layer-local probe (unit-RMS synthetic inputs, full SwiGLU flow, 2026-12-02):
> V4 Flash l15/l30 rel 0.961/0.976 cos 0.275/0.214; Llama-2 l7/l15 rel
> 0.992/0.994 cos 0.126/0.113 -- the paper's flagship measures the same or
> worse damage than V4 Flash at the same bpp, so V4 is within the normal
> pre-QAT class of the method. Span energies must be measured by direct
> matmul ||WQ||^2/||W||^2: svd_lowrank S-values overstate top-k capture
> (0.803 claimed vs 0.62 actual). 6-expert benchmark on official weights:
> LB2 parity/slightly-faster at batch 1 with naive GEMV, 7.9x smaller slab
> than MXFP4.

## End-to-end PTQ verdict (Llama-2-7B probe, 2026-12-02)

Measured with the fixed converter (misc/lb2_ppl_llama2.py; slabs+journals in
/store/nvme1n1p2/ds4-gguf/lb2-llama2/):

| replaced MLPs | PPL | ratio |
|---|---|---|
| baseline dense fp32 | 6.18 | 1.0x |
| 8/32 | 10,481 | x1,695 |
| 16/32 | 6,355 | x1,028 |
| 32/32 | 40,775 | x6,595 |

Two scaling bugs in the first factorize_torch (Gram-eigenvalue sqrt applied
to both factors -> product sigma^2; QR of Ritz bases scrambling the
(u_i, v_i) pairing on flat spectra) are fixed via cross-Gram realignment
M = U^T W V + sqrt(sigma) split (027c7f8); svd_lowrank S-values overstate
top-k capture (0.803 claimed vs 0.62 actual span) -- measure span energies
by direct matmul. Implications: (1) sub-1-bit LittleBit-2 requires the
paper's QAT, which is the whole cost of the 26 GB target; (2) a ~2 bpp LB2
variant has a binary noise floor (~0.34 rel) comparable to MXFP4's own
error (~0.28), so it buys at most ~2x expert size with no quality
headroom -- unattractive; (3) mixed precision (exact top-k singular
triplets stored in fp16 inside each expert slab) is the quality lever that
attacks the truncation term directly; (4) activation-aware beta calibration
fit through SwiGLU, not matrix space, is the init-improvement lead
(0.21-0.30x output norm shrinkage is the visible symptom).

Support for sub-1-bit low-rank binary weight compression (LittleBit-2, arXiv
2603.00042) in the ds4 inference engine. This document is the working plan;
implementation notes live beside the code.

## Spectrum finding (measured, exact SVD, bf16 weights)

> **RETRACTED** — see status above; the "bf16" source was an FP4 re-upload.
> Kept below for the record of what was measured and why it looked decisive;
> numbers to be re-derived on the official FP8 weights.

LittleBit-2 needs sigma_k ~ k^-gamma with gamma >= ~0.36 (break-even): the tail
must decay fast enough that a rank-r binary factorization beats a small-rank
float one. Measured on the actual V4 Flash weights:

| tensor | sigma24/sigma1 | energy at rank 352 | rank for 95% energy |
|---|---|---|---|
| layer 0 routed expert w1  | 0.856 | 42.9% | - |
| layer 15 routed expert w1 | 0.549 | 48.9% | ~1536 (2.28 bpp) |
| layer 30 routed expert w1 | 0.373 | 39.0% | - |
| layer 15 shared expert w1 | 0.426 | 59.8% | - |
| layer 15 attn wq_a        | 0.634 | 53.8% | - |
| layer 15 attn wo_b        | 0.828 | 29.4% | - |

Implied gamma on the top-24 singular values: -0.06 to -0.24 (flat), vs the
paper's Llama-2/3 weight spectra. Consequence: rank 352 (0.54 bpp) discards
50-70% of the energy; the 6-expert micro-benchmark (misc/lb2_bench6.py) yields
FFN outputs ~86x farther from the dense reference than the dense output norm —
unusable, and unrecoverable by QAT because the truncation error (rank, not
signs) is the bottleneck. Reaching 95% energy needs rank ~1536 = 2.28 bpp:
worse than the existing IQ2_XXS at 2.06 bpp.

The paper's models are dense Llama-2/3 and Gemma-3; V4 Flash experts are
fine-grained (2048) and apparently trained to a flat spectrum. Verdict: the
sub-1-bit scheme is mathematically unsound for THIS model's routed experts.

## Why this model

DeepSeek V4 Flash: 43 layers, 256 routed experts + 1 shared expert/token mix,
hidden 4096, expert intermediate 2048, 6 experts used per token. The routed
experts hold ~276B of the ~284B parameters (~97%). Compressing only the routed
experts already covers essentially the whole footprint.

At target 0.55 bpp the per-matrix rank from the paper's Eq. 26 (memory formula
`2r(din+dout+16) + 32(din+dout)` bits) is r ≈ 358; we store r = 352 (multiple
of 32, 11 packed int32 words) giving 0.540 stored bpp.

Expected expert payload: 33,024 routed expert matrices × ~0.28 MiB ≈ **9.3 GiB**
(vs ~60-70 GiB at IQ2_XXS). The whole model should land around 15-18 GiB —
i.e. all routed experts could become fully resident (arena or even VRAM),
retiring SSD streaming for this quant.

## Stored format (per expert matrix, one contiguous slab)

Matrix W (dout x din), rank r padded to rp = ceil(r/32)*32 words. Signs packed
row-major, LSB-first, 32 values per int32 word: +1 -> bit 0, -1 -> bit 1, pad
rows/columns with +1 (bit 0). Pad latents beyond r get l-scale 0 so they
contribute nothing.

```
u_b_packed   dout x rp/32 int32   primary path, bits across latent rank
v_b_packed   rp/32 x din  int32   primary path, bits across input dim  (rows = latent)
u_r_packed   dout x rp/32 int32   residual path
v_r_packed   rp/32 x din  int32   residual path
h, h_r       dout x f16           row scales (primary / residual)
g, g_r       din  x f16           column scales
l, l_r       rp   x f16           central scales (zeros beyond r)
```

Forward: `y = h*(U_b (l * (V_b^T (g*x)))) + h_r*(U_r (l_r * (V_r^T (g_r*x))))`
(binary matvecs + element-wise scale vectors; no matrix is ever rebuilt).

Tensor dims stay `dim[0]=din, dim[1]=dout, dim[2]=n_experts` exactly like today,
so `routed_expert_row_bytes()` keeps driving arena slot size and SSD pread
ranges. The rank is carried in a per-tensor GGUF KV `lb2.rank`.

## Pipeline (one-off, offline)

1. Truncated SVD of W to rank 2r (block power iteration, no full SVD).
2. Joint-ITQ: concatenate both factors Z=[U;V], find orthogonal R (50 iters,
   alternating sign / Procrustes) that aligns latent coordinates with the
   binary hypercube vertices. R is absorbed into the factors, zero runtime cost.
3. Binarize sign(); extract tri-scales via rank-1 SVD of the magnitude matrices.
4. Residual path: subtract the reconstruction, repeat 1-3 on the error.
5. QAT (later phase, Samsung repo): brief recovery training with the BF16
   model as teacher so binary factors settle.

## Phases and review checkpoints

| Phase | Content | Estimate | Stop for review |
|-------|---------|----------|-----------------|
| 0 | Commit pending work, symlink, BF16 download started | done/running | - |
| 1 | Converter math module + synthetic validation + time estimate | this session | yes |
| 2 | Full GGUF conversion (experts LittleBit-2, attention/shared Q8 as today) | ~5-8 h GPU, 2 GPUs | yes |
| 3 | Engine: loader types + CPU reference matvec, correctness vs float | ~1 session | yes |
| 4 | CUDA/Ampere binary-matmul kernels + run under existing expert scheduling | ~1-2 sessions | yes |
| 5 | Speed + footprint benchmark (decode, prefill, resident vs streamed) | ~1 session | yes |
| 6 | QAT phase (Samsung repo, 2 GPUs, English corpora, PPL at every iteration) | days | yes |

## Risks

- Without QAT the model is unusable-quality (measured on third-party models:
  PPL collapse). Phases 2-5 still give the speed/footprint answer the user wants
  before spending QAT time.
- Heavy-tail assumption may be weaker on fine-grained experts; the converter
  reports per-matrix gamma and reconstruction error so we can adapt ranks.
- Attention/shared tensors stay in existing quant recipes; only routed experts
  switch format in phase A.
