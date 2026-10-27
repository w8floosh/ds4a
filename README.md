<p align="center">
  <img src="logo.svg" alt="DwarfStar logo" width="220">
</p>

# ds4a — an Ampere-optimized DwarfStar fork

`ds4a` is a fork of [`antirez/ds4`](https://github.com/antirez/ds4) whose goal
is to make the CUDA backend excellent on **NVIDIA Ampere** GPUs (compute
capability 8.0/8.6: RTX 30-series, A100, and similar), especially small-VRAM
cards that must run models far larger than their memory by streaming routed
experts from an NVMe SSD. It tracks upstream closely and keeps the Metal
backend, the CPU reference, and the distributed paths intact; all work here is
CUDA-focused.

The primary target is a single 12 GB Ampere card (for example an RTX 3080 Ti)
running the ~81 GiB DeepSeek V4 Flash model, and DeepSeek V4.1 Flash, from a
fast local SSD.

Build for a local Ampere card with:

```sh
make cuda-generic            # detects the local architecture (sm_86 on RTX 30)
make ds4 CUDA_ARCH=sm_86     # or request Ampere explicitly
```

## What this fork changes over antirez/ds4

### CUDA SSD streaming tuned for discrete 12 GB GPUs

The upstream CUDA streaming path was written for the large unified-memory DGX
Spark. On a 12 GB discrete card the bottleneck is VRAM, PCIe, and random NVMe
reads, so this fork adds:

* **Global Least-Stale resident expert pool.** One VRAM slab across all layers
  holds the hottest routed experts and reuses them with device-to-device copies
  instead of host reads plus PCIe uploads. Eviction follows the Least-Stale
  policy (arXiv 2602.03921): experts already used by the current forward pass
  are protected, experts last used by an earlier pass are evicted first, oldest
  use first, which avoids the collision misses plain LRU causes on a
  front-to-back layer walk. `DS4_CUDA_STREAM_RESIDENT=auto` (the default) sizes
  the pool from spare VRAM after the model arena settles; `N` fixes a total slot
  count, `NGB` a byte budget, and the explicit forms also preload the built-in
  hotlist before the first token. `DS4_CUDA_STREAM_RESIDENT_POLICY=lru` selects
  pure recency for comparison. The pool is a pure speed cache: output is
  bit-identical with it off, and it disables itself when VRAM is saturated. It
  reports its decode hit rate on release (shutdown or self-disable), so the
  resident-expert effectiveness is visible without a profiler. With
  `--gpu-devices`, SSD streaming spreads the pinned pool across every GPU's
  VRAM (one tier per device, primary first) so a run uses SSD, host RAM, and
  all GPUs together; secondary tiers require a validated peer path.
* **F16 compressed attention KV cache on CUDA.** The persistent per-layer
  compressed attention cache is stored F16, matching Metal, which halves it:
  about 0.17 / 0.34 / 0.68 GiB freed at 32k / 64k / 128k context. Producers keep
  F32 staging and commit through `ds4_gpu_tensor_copy_f32_to_f16`; the CUDA
  consumers expand the selected rows into a reusable per-tier F32 scratch, so
  the proven F32 attention kernels are reused unchanged. The indexed path
  gathers only the indexer top-k rows back at their original positions, leaving
  the top-k indices and visible-row bound untouched. `DS4_CUDA_KV_F16=0`
  restores the F32 cache for A/B debugging. The raw and indexer caches stay F32.
* **Device scoring and role assignment for heterogeneous multi-GPU.** When
  several CUDA devices are configured, startup probes PCIe bandwidth, free
  VRAM, memory bandwidth, FP16 throughput, and SM count, scores each device
  for prefill/decode/capacity, and orders the device list as primary, expert
  cache, secondary before the layer packer runs. The plan is logged as TSON.
  `--force-primary-gpu`, `--force-cache-gpu`, `--disable-multi-gpu`,
  `--kv-cache-location`, and `--chunk-size` override it. One device (or
  `--disable-multi-gpu`) degrades to the unchanged single-GPU path.
* **Four-pane terminal UI and per-token profiler.** In the interactive REPL
  (on by default on a TTY; `--no-tui` keeps the line editor), the screen is
  split into chat and a live profiler on top, with a console and a help pane
  below them. `Tab`/`Shift-Tab` cycles the panes and `Alt-1`..`Alt-4` jumps to
  one directly; every pane scrolls independently with `PgUp`/`PgDn` and a row
  cursor that never pins the viewport. Controls and engine stderr go to the
  console, never into the assistant text. The profiler has five views:
  aggregate cost, a compact token/prefill-chunk list, a full per-record detail
  page, live VRAM occupation by component, and expert residency. The help pane follows
  the visible profiler view with an explanation of its numbers and lists every
  hotkey. `Ctrl-Y` copies the focused pane to the terminal clipboard over OSC 52
  (`set-clipboard on` in tmux); `Y` in the profiler copies the whole visible view
  instead of the window, so every record page and the full detail of the open
  token come along. The detail page draws a Gantt-style timeline of the open
  token: CPU launch, each device with the causes of its idle time, and
  bytes-in-flight on one millisecond axis, with `t` to see it full width. The chat line accepts
  bracketed pastes as one paste instead of a burst of keys.
  `--profile-dump FILE|-` writes the same numbers as text when the run ends, so
  a scripted run can be measured without a terminal; add `--profile-capture` to
  carry each record's ordered events into that dump.
* **Parallel `pread` pool (8 workers)** into pinned staging buffers, replacing
  the single-threaded chunk loop and saturating host read bandwidth.
* **Host-side expert page-cache budget.** Hot experts stay in the OS page cache
  (system RAM) instead of being re-read from the SSD; `O_DIRECT` is skipped when
  the budget is set.
* **Deeper read/upload overlap.** The streaming staging pool was doubled to 8
  buffers.
* **Arena fills to the last free MiB.** When the model arena runs out of VRAM
  it retries smaller `cudaMalloc` chunks instead of failing one over-large
  allocation and downgrading the whole run to PCIe reads.
* **MMQ routed-MoE prefill from the compacted selected-expert table**, so batch
  prefill runs on GPUs whose VRAM cannot hold the full expert set.
* **Dense token-tile HMMA attention gated behind an env flag**, because its
  stage ring faults on discrete GPUs below a full prefill chunk.
* **Host-RAM-based manual expert-cache sizing** and disabled shared-expert
  streaming overlap on discrete NVIDIA GPUs.

### CUDA crash recovery instead of aborting on VRAM exhaustion

On small discrete GPUs the streaming model arena (plain `cudaMalloc`) and the
vendored MMQ scratch pool (`cudaMallocAsync`) compete for the same physical
VRAM. Once the arena cached the non-routed weights, a large prefill could fail
inside the pool's `cudaMallocAsync`, and the vendored `CUDA_CHECK` aborted the
process (the "crash on the second prompt after a long output" report).

This fork adds `ds4_cuda_pool_oom_relief()`: when the scratch pool cannot
allocate, it drops the resident expert pools and the Q8-to-F16/F32 derived
caches (pure speed caches; correctness never depends on them), keeps the
resident pool disabled so the next decode does not immediately re-starve the
pool, and retries once. The model arena's own OOM path sheds the rebuildable
Q8-to-F16/F32 derived caches first and only drops the resident expert pool when
those were already gone (the document's §7.2 fallback order: the pool is the
more valuable cache, since a dropped pool re-reads every resident expert on the
next token while a derived cache rebuilds lazily). The from-fd range resolver
no longer hands a raw host address to a kernel on a full device.

Verified with a 6-turn server conversation on a 12 GiB RTX 3080 Ti using
`DS4_CUDA_STREAM_RESIDENT=3`, which previously aborted on the second prompt.

### DeepSeek V4.1 Flash on CUDA

Upstream shipped V4.1 Flash for Metal only. This fork ports the V4.1 primitives
to CUDA (`ds4_cuda_dsv41.inc`) and enables the shared V4.1 graph for the CUDA
backend, so V4.1 text inference can run on Ampere cards with SSD streaming:

* Activation/cache formats: BF16 rounding, FP8 E8M0, FP4 E8M0, and FP4 E4M3.
* Unit-magnitude RoPE (normal and compressed frequencies) and compressed-pair
  striding.
* Engram residual gating; Engram tables stay on disk as upstream requires.
* Compressed KV pair pooling, causal candidate-block selection/filtering,
  compact prefill carry, and sparse KV gather.
* Indexer scores, indexer top-k, F16 row projections, attention output, and the
  fused HC RMS-scale projection reuse the existing CUDA kernels.

V4.1 on CUDA uses the F32 GLM indexer fallback; the packed tensor-core indexer
path remains Metal-only. V4.1 tensor parallelism is not wired for CUDA yet
(sessions keep `tp_world = 1`). While porting, the shared indexed-attention
kernel was also hardened: it now masks top-k rows whose id is negative or
beyond the row's causal visible count instead of dereferencing them, which is
what V4.1's padded selection produces.

The primitives are covered by the CPU-oracle test
`make test-deepseek41-cuda` (quantization, RoPE, Engram gate, pooling,
candidate selection, gather, index scores, projections, top-k, carry, and
attention output). Full end-to-end V4.1 generation has not been run here
because the released checkpoint is hundreds of GiB; treat the path as
experimental until it is validated on a real V4.1 GGUF.

---

**DwarfStar** aims to be the best way to run a few excellent large
language models on consumer hardware (that is, hardware that people
can actually own). To reach this goal, we are building
a small native inference engine optimized first for
**DeepSeek V4 Flash** (including the experimental vision model),
**DeepSeek V4.1 Flash** (Metal and CUDA),
and additionally **GLM 5.2 and 5.3**, **GLM 5.3 Flash** and
**DeepSeek V4 PRO**. The code is self-contained and
deliberately narrow, not a general GGUF runner: you need to use the
GGUF files the project produces, that are part of the project
itself.

We test things in integration: model loading, prompt rendering,
tool calls, KV state, the HTTP server, and the coding agent are built and tested together.
The repository also includes tools and data for GGUF, imatrix, quality, and speed.

## Supported hardware

* **Metal**, the primary target, on Macs with 96 GB or more. Smaller machines
  can use SSD streaming. SSD streaming is also needed in order to run very
  large models such as full GLM 5.x (not Flash) on 128GB systems.
* **NVIDIA CUDA**, the DGX Spark is our main gaol. DwarfStar also supports multi-GPU systems that are not supported by other backends, for instance it can run DeepSeek v4 Flash on Ada Lovelace cards. **In this fork the CUDA backend is additionally tuned for Ampere (sm_80/sm_86), including single 12 GB cards running from NVMe via SSD streaming.**
* **ROCm** on Strix Halo systems such as the Framework Desktop.

This project would not exist without **llama.cpp and GGML**, make sure to read
the acknowledgements section, a big thank you to Georgi Gerganov and all the
other contributors.

**Model support is intentionally opportunistic**. The project follows the best open
weights for useful local machine sizes, especially 128 GB laptops and 256/512 GB
workstations. A model may be removed when a better replacement arrives.

# So, what can I do with this software?

* You can run a very capable models in your consumer hardware, a MacBook, a DGX Spark, or a Strix Halo for example. Even if you have not enough RAM, with SSD streaming, you can run it at a decent speed.
* You can use multiple CUDA cards as a multi-user LLM server. Ada Lovelace, including L40S, is supported: newer models can run here even when their other inference implementations require newer GPUs. Our eight-L40S Flash setup has reached about 126 t/s aggregate generation with 16 sessions.
* Using two 128 GB Macs connected with RDMA, you can run 4-bit DeepSeek Flash or GLM 5.3 Flash with tensor parallelism. Larger GLM 5.2 quants need larger machines, such as Mac Studios.
* You can also use pipeline paralellism to glue together multiple systems to sum their RAM and run larger models.

## Motivations

* Capable open-weight models now fit on high-end personal machines.
* DeepSeek V4 Flash and PRO, GLM 5.2, tolerate aggressive routed-expert quantization.
* Compressed KV caches and fast local SSDs make long contexts practical.
* The idea of an inference system specialized for a few models.

# AI full disclosure

* This software is developed with **strong assistance from AI coding agents** and with humans leading the ideas, testing, and debugging. We say this openly because it shaped how the project was built. If you are not happy with AI-developed code, this software is not for you. The acknowledgement below is equally important: this would not exist without `llama.cpp` and GGML, largely written by hand.

## Acknowledgements to llama.cpp and GGML

`ds4.c` does not link against GGML, but it **exists thanks to the path opened by the
llama.cpp project and the kernels, quantization formats, GGUF ecosystem, and hard-won
engineering knowledge developed there**.
We are thankful and indebted to [`llama.cpp`](https://github.com/ggml-org/llama.cpp)
and its contributors. Their implementation, kernels, tests, and design choices were
an essential reference while building this DeepSeek V4 specific inference path.
Some source-level pieces are retained or adapted here under the MIT license: GGUF
quant layouts and tables, CPU quant/dot logic, and certain kernels. For this
reason, and because we are genuinely grateful, we keep the GGML authors copyright
notice in our `LICENSE` file.

## Status

The software is currently very fast changing. Consider it beta quality.
Before each release, a big QA run is executed, however instabilities
and regressions are definitely possible.

# How to use this project?

I (Salvatore) believe that the way projects should be shipped and used changed because of AI. The main differences today are:

1. With AI, users can modify the software in significant ways with low efforts, costs, and even lacking deep domain knowledge about the task they want to accomplish. For instance, a DwarfStar user with a specific hardware setup can ask a coding agent to improve the inference speed of this software for the specific hardware setup, asking the model to reach the maximum prefill and generation speed without impacting correctness, and also asking to do a deep QA pass.
2. Similiarly, because of "1", software may be shipped in a different way than before. It must be more a working template for the biggest use cases, without trying to cover every possible setup. If DwarfStar showcases a few good implementations of tensor parallel execution, the code will work as a rail for implementing the same feature in specific conditions, for a new model, and so forth.

So, while this project attempts to be usable for the featured models and the most common hardware setups, I ask you, if you have access to coding agents, to consider using coding agents as an interface to discover the project, make modifications, create personalized setups. This way you can likely do more than what we ship, and certain things that are not documented or implemented, and that you require, are potentially very easy to achieve.

## Start Here

```sh
git clone https://github.com/antirez/ds4.git
cd ds4
```

Choose your build. The platform guides cover prerequisites, memory sizing,
and hardware-specific setups:

| Platform guide | Build |
| --- | --- |
| [Metal on Apple Silicon](docs/METAL.md) | `make` |
| [DGX Spark](docs/DGX_SPARK.md) | `make cuda-spark` |
| [Strix Halo / Framework Desktop](docs/STRIX_HALO.md) | `make strix-halo` |
| [One or more CUDA cards, including Ada/L40S](docs/CUDA_MULTI_GPU.md) | `make cuda-generic` |

For a first run on a 96 or 128 GB machine, download DeepSeek V4 Flash Q2:

```sh
./download_model.sh ds4f-q2
```

Downloads go in `gguf/`. Repeat the command to resume an interrupted download.
Leave memory for the context and runtime buffers as well as the model.
See [other models](docs/MODELS.md) or use [SSD streaming](docs/SSD_STREAMING.md)
on a smaller Mac.

## Everyday Use

Once built and with a model downloaded:

```sh
./ds4
./ds4 -p "Explain Redis streams in one paragraph."
./ds4-agent
./ds4-server --ctx 32768
```

The default model is `ds4flash.gguf`, a link updated by main-model downloads.
Pass `-m FILE` to choose explicitly. Commands normally run from the repository
root; use `--chdir /path/to/ds4` when launching elsewhere.

The server listens at `http://127.0.0.1:8000` by default; see [serving](docs/SERVER.md)
for API access and multiple sessions.

The interactive CLI keeps a multi-turn conversation. Use `/help`, `/read FILE`,
`/ctx N`, and `/quit`. Ctrl+C interrupts generation and returns to the prompt.
Run each binary with `--help` for its full options.

On a terminal the REPL uses the four-pane UI: chat, profiler, console and help.
`Tab`/`Shift-Tab` cycles them, `Alt-1`..`Alt-4` focuses one directly, and `?`
opens the help pane from anywhere. Each pane scrolls with `Up`/`Down`,
`PgUp`/`PgDn` and `Home`/`End`; scrolling is never constrained by the cursor.
In the profiler, `1` overview, `2` tokens/chunks, `3` selected record detail,
`4` devices, `5` experts; `Up`/`Down` selects, `Enter` opens, `Esc` returns,
`PgUp`/`PgDn` pages the record list, `f` filters decode/prefill, `[`/`]` pages
older records, `u` reloads it, `p` toggles stage capture and `r` resets
aggregates. The help pane explains whichever profiler view is visible and lists
the keys. The list is frozen while decoding so it cannot slide under the
reader; new records are counted and appear on `u` or when decoding stops.
Cards are numbered by CUDA device (fastest first), the same index the engine and
the timeline use, so `GPU0` is the compute card even when `nvidia-smi` lists it
second; the name is printed beside every number.
The detail page of a token or prefill chunk opens with a timeline: one row
per lane — CPU launch, each device, bytes in flight — on the record's own
millisecond axis, so overlapping work is visible as rows filled at the same
column. Under each device sit the causes of the time it was *not* working, as a
partition of it: `bytes` (its own data still in flight), `bus` (other traffic,
so the card had nothing to do while bytes moved), `host` (the CPU had not
launched the next stage), `peer` (the other card was computing) and `idle`
(nothing outstanding). Those rows answer why a token cannot go faster without
guessing: a large `bytes` is bandwidth, a large `host` is launch overhead, and a
large `bus` on an otherwise idle card means the work was never assigned to it.
A CPU blocked inside a sync it just issued is overlap, not loss, so it is not a
cause. A device-efficiency line reports the share of the token the GPUs were
working. A bar's weight is the lane's duty in that column, and each lane drops
the time a more specific lane already covers, so a read that blocked the CPU is
counted once. Two of the rows look alike and are not: `xfer` is demand (an expert
was wanted from the moment it was asked for until the layer that needed it could
read it, so it spans the compute behind it), while `dma` is the copy stream
measured with an event pair around the copies, so it alone says how much of the
token the link was actually working and at what rate. When `dma` runs near the
card's PCIe peak, the idle time that remains is the serial chain attention,
router, upload, MoE, and no amount of lookahead removes it: the router for a
layer cannot run before that layer's attention. `t` opens the
timeline full width (with `+`/`-` zoom and Left/Right panning, since a 2 µs
launch is invisible in a whole-token view), and `Ctrl-Y` copies it.

`Ctrl-B` enables breakpoint mode: the engine pauses after each token or prefill
chunk so the profiler can be inspected; `Space` continues, `b` disables and
continues, `Ctrl-C` cancels generation. `--no-tui` keeps the classic line
editor. The profiler is also written as JSONL when
`DS4_PROFILE_TRACE=/path/to/trace.jsonl` is set.

The UI repaints only the cells that changed, so it stays usable over slow links
and on software-rendered terminals. `DS4_TUI_FPS=N` caps the frame rate while
tokens stream (default 10, keys always repaint at once) and
`DS4_TUI_SYNC=1` wraps frames in synchronized updates (`ESC[?2026h`) for
terminals that render them correctly; it is off by default because terminals
that mishandle the sequence show a stray `[?2026h` on screen.

### Native coding agent

`ds4-agent` runs inference directly, without a separate HTTP server. It keeps
the token history and live model state together, shows prefill progress, and
uses the model's native tool format. DeepSeek and GLM have their own templates.

Use `/hints on` for occasional, brief explanations of the programming choices
behind the work, and `/hints off` to stop them. Changes take effect at the next
conversation boundary without rebuilding the cached context. New and resumed
sessions start with hints off.

Sessions are stored in `~/.ds4/kvcache`:

| Command | Action |
| --- | --- |
| `/save` | Save the current session |
| `/list` | List saved sessions |
| `/switch <sha>` | Resume a session |
| `/del <sha>` | Delete a saved session |
| `/strip <sha>` | Keep text and title, removing the large KV payload |

Compatible local KV snapshots avoid rebuilding the prompt. Stripped sessions
and network TP restores require prefill. Sessions containing images cannot yet
be saved. Saved conversations and traces may contain private information.

For Pi, OpenCode, Codex CLI, or Claude Code, use `ds4-server` instead and follow
the [client setup guide](docs/CLIENTS.md).

### Models, images, and speculation

[Models and vision](docs/MODELS.md) lists the supported downloads and memory
requirements. DeepSeek Vision Experimental uses a different checkpoint from
Flash 0731; GLM 5.3 Flash adds vision to the same text model.

DeepSeek V4.1 Flash text runs on Metal and, in this fork, on CUDA/Ampere.
Q2 runs with SSD streaming on one 128 GB Mac, or resident across two using
RDMA. Q4 needs SSD streaming or a 512 GB Mac. Engram tables remain on disk in
every mode, so use a fast local SSD. V4.1 vision is currently Metal-only. See
the [model guide](docs/MODELS.md#deepseek-v41-flash) for downloads and setup.

With the matching encoder passed as `--vision FILE`, use `/read image.png`
in the CLI or `view_image` in the native agent.

Speculative decoding is opt-in. GLM uses `--mtp`; V4 Flash DSpark needs a matching
support GGUF. It can improve generation, but not every workload benefits.
Read [speculative decoding](docs/SPECULATIVE_DECODING.md) for setup and the
difference between default opportunistic sampling and `--mtp-exact-sampling`.

### Output and power

Thinking is enabled by default. Use `--nothink` or `/nothink` for direct
answers, and `--think` or `/think` to enable it again.
For V4.1, `ds4` and `ds4-agent` also accept
`--think-level 25` or `/think 25`: 1 to 100 sets the reasoning effort, and
0 disables thinking. `--think` selects 75, `--think-max` selects 100.
Changing the level in a conversation rebuilds its cached prefix.
The normal sampling defaults are temperature 1, top-p 1, and min-p 0.05;
`--temp 0` selects greedy output.

For DeepSeek V4, `--power N` trades throughput for lower sustained GPU load.
The default is 100. V4.1 and GLM currently require `--power 100`.

DeepSeek V4 Flash and GLM 5.3 Flash also support directional steering. Load a
vector with `--dir-steering-file FILE`; `/steer F` adjusts its scale for
subsequent tokens in a local CLI or agent session, without rebuilding the
existing KV cache. See [steering documentation](dir-steering/README.md).

`--prefix-file FILE` preloads complete `USER:` / `ASSISTANT:` pairs before
the live conversation. A turn marker must start a line, roles must alternate,
and the last turn must be `ASSISTANT:`.

## Capability Evaluation

`ds4-eval` runs embedded capability regression tests against a real GGUF.
These are DwarfStar integration checks, not official leaderboard scores.

```sh
./ds4-eval -m ds4flash.gguf --trace /tmp/ds4-eval.txt
./ds4-eval -m ds4flash.gguf --suite hard-smoke
./ds4-eval -m ds4flash.gguf --suite hard --retry-incomplete
```

The default suite is `core`; `--suite all` runs core and hard cases.
`--list-cases` lists tests without loading a model. `--plain` selects
non-interactive output, and `--regrade-trace FILE` scores an existing trace
without generating again. Sources and licenses are in [EVAL_DATA.md](EVAL_DATA.md).
For inference correctness and release checks, read [testing](docs/TESTING.md).

## Speed

This recorded DeepSeek V4 Flash Q2 sweep uses an M5 Max with 128 GB RAM,
2048-token continued-prefill intervals, and 128 greedy generation tokens per
frontier. It is a baseline, not a fresh benchmark of every commit.

![M5 Max Flash Q2 throughput](speed-bench/m5_max_ts.svg)

See [performance and benchmarking](docs/PERFORMANCE.md) for the full numbers,
DGX Spark results, comparison conditions, and benchmark commands.

## Detailed Guides

- [Models and vision](docs/MODELS.md): Flash, PRO, GLM, and matching encoders.
- [SSD streaming](docs/SSD_STREAMING.md): run larger than RAM and size the cache.
- [Inference across machines](docs/DISTRIBUTED.md): two-Mac TP/RDMA and layer pipelines.
- [Speculative decoding](docs/SPECULATIVE_DECODING.md): DSpark, GLM MTP, and sampling.
- [Serving](docs/SERVER.md): APIs, images, batching, and disk KV caches.
- [Coding agent clients](docs/CLIENTS.md): Pi, OpenCode, Codex CLI, and Claude Code.
- [Performance](docs/PERFORMANCE.md): reproducible measurements and recorded baselines.
- [Testing and development](docs/TESTING.md): regression tests, debugging, and model-building tools.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before sending a pull request.

## Logo

The DwarfStar logo was designed by hand by Salvatore Sanfilippo, made more
graphical with AI, and manually reworked by Ben Gnomino, whose human touch made
it rock.
