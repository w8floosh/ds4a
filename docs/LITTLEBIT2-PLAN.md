# LittleBit-2 in ds4 — work plan

> **STATUS: prior "flat-spectrum finding" RETRACTED (2026-12-02).** It was
> measured on `crusoeai/DeepSeek-V4-Flash-BF16`, which turned out to be a
> dequantized FP4/MXFP4 re-upload stored as bf16 (evidence: exactly the E2M1
> level grid {0.25,0.5,0.75,1,1.5,2,3,4,6}x2^-8 across a 500k-value sample,
> 21 distinct values). The measured flatness was 4-bit quantization noise, not
> the model. Conversion is proceeding from the official
> `deepseek-ai/DeepSeek-V4-Flash-0731` FP8 release (155.4 GiB, the engine's
> 0731 build). FP8 E4M3 has ~4 mantissa bits — negligible spectral distortion
> vs bf16 — and is the highest-fidelity source DeepSeek ships. Spectrum
> measurement to be re-run on the FP8 shards as they land; phases 2-6 resume
> after that measurement.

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
