/* ds4_profiler.c — see ds4_profiler.h. Numbers only; no terminal rendering. */
#include "ds4_profiler.h"

#include <ctype.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

/* ---- shared state -------------------------------------------------------- */

#if !defined(_WIN32)
static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
#define LOCK()   pthread_mutex_lock(&g_mtx)
#define UNLOCK() pthread_mutex_unlock(&g_mtx)
#else
#define LOCK()   ((void)0)
#define UNLOCK() ((void)0)
#endif

/* The CUDA backend owns the real snapshot; other backends report no devices. */
#if defined(DS4_NO_GPU) || defined(__APPLE__) || defined(DS4_ROCM_BUILD)
void ds4_gpu_profiler_stats(ds4_profiler_stats *out) {
    if (out) memset(out, 0, sizeof(*out));
}
void ds4_gpu_profiler_init(void) {}
void ds4_gpu_set_streaming_expert_type_name(const char *name) { (void)name; }
#endif
/* Pool and speculative-cycle facts pushed by the backend and the engine. They
 * are plain snapshots: the writer owns no device state, so a report can be
 * produced after the session is gone. */
static ds4_profiler_pool_stats g_pool_stats;
static ds4_profiler_spec_stats g_spec_stats;

void ds4_profiler_set_expert_pool(const ds4_profiler_pool_stats *st) {
    if (!st) {
        memset(&g_pool_stats, 0, sizeof(g_pool_stats));
        return;
    }
    g_pool_stats = *st;
}

void ds4_profiler_set_speculation(const ds4_profiler_spec_stats *st) {
    if (!st) {
        memset(&g_spec_stats, 0, sizeof(g_spec_stats));
        return;
    }
    g_spec_stats = *st;
}

const ds4_profiler_pool_stats *ds4_profiler_expert_pool(void) {
    return &g_pool_stats;
}

const ds4_profiler_spec_stats *ds4_profiler_speculation(void) {
    return &g_spec_stats;
}

#if defined(DS4_NO_GPU) || defined(__APPLE__) || defined(DS4_ROCM_BUILD)
void ds4_gpu_profiler_set_device_resident(int device_id, uint64_t dense_bytes,
                                          uint32_t expert_entries,
                                          uint64_t expert_bytes) {
    (void)device_id; (void)dense_bytes; (void)expert_entries; (void)expert_bytes;
}
void ds4_gpu_profiler_set_graph_vram(int tier, const ds4_gpu_graph_vram *v) {
    (void)tier; (void)v;
}
void ds4_gpu_profiler_clear_graph_vram(void) {}
int ds4_gpu_transfer_snapshot(ds4_gpu_transfer *out, int max_tiers) {
    (void)out; (void)max_tiers;
    return 0;
}
uint64_t ds4_gpu_pcie_peak_bps(int tier) { (void)tier; return 0; }
void ds4_gpu_phase_snapshot(ds4_gpu_phases *out) {
    if (out) memset(out, 0, sizeof(*out));
}
void ds4_gpu_machine_snapshot(ds4_gpu_machine *out) {
    if (out) memset(out, 0, sizeof(*out));
}
#endif

static ds4_profiler_host_stats g_host;
static ds4_profiler_timing     g_timing;
static int                     g_host_set;

static double monotonic_sec(void) {
#if !defined(_WIN32)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static void stat_add(ds4_prof_stat *s, double v) {
    if (s->n == 0) {
        s->min = v;
        s->max = v;
    } else {
        if (v < s->min) s->min = v;
        if (v > s->max) s->max = v;
    }
    s->last = v;
    s->sum += v;
    s->n++;
}

void ds4_profiler_set_host_stats(const ds4_profiler_host_stats *s) {
    if (!s) return;
    LOCK();
    g_host = *s;
    g_host_set = 1;
    UNLOCK();
}

/* One row per kind of cost; see ds4_profiler.h for the category rules. The
 * label is what the profiler pane prints, the hint explains it. */
static const struct {
    const char *id;
    const char *label;
    const char *hint;
    const char *category;
} k_steps[DS4_PSTEP_COUNT] = {
    [DS4_PSTEP_HOST_EMBED]        = {"host_embed", "Input & embedding",
        "Turn the sampled token id into the vector the model reads. CPU-side lookup and staging.",
        "host"},
    [DS4_PSTEP_HOST_ROUTER]       = {"host_router", "Router dispatch",
        "CPU work to launch the gate that scores all 256 experts and picks 6 per layer. GPU time is a separate device row.",
        "host"},
    [DS4_PSTEP_HOST_ATTN]         = {"host_attn", "Attention dispatch",
        "CPU work to encode the attention kernels (QKV, RoPE, KV cache). The kernels themselves are device rows.",
        "host"},
    [DS4_PSTEP_HOST_SHARED]       = {"host_shared", "Shared expert dispatch",
        "CPU work to launch the dense expert every token uses, on top of the 6 routed ones.",
        "host"},
    [DS4_PSTEP_HOST_TIER_DISPATCH] = {"host_tier", "Second-GPU dispatch (CPU)",
        "CPU work to hand the experts resident on the 3060 to that card. Does not include waiting for it.",
        "host"},
    [DS4_PSTEP_HOST_COMBINE]      = {"host_combine", "MoE combine dispatch",
        "CPU work to launch the weighted sum of the 6 routed expert outputs plus the shared one.",
        "host"},
    [DS4_PSTEP_HOST_HEAD]         = {"host_head", "Output head dispatch",
        "CPU work to launch the final projection that turns the hidden state into 163,840 vocab logits.",
        "host"},
    [DS4_PSTEP_HOST_SAMPLE]       = {"host_sample", "Sampling (CPU)",
        "Turning logits into a token on the CPU: softmax filtering (top-p/min-p) and the draw. The 22 ms slow path lives here.",
        "host"},
    [DS4_PSTEP_HOST_OTHER]        = {"host_other", "Other CPU work",
        "Everything else the CPU does for a token: scheduling, stop checks. Residual of the host rows.",
        "host"},
    [DS4_PSTEP_HOST_MOE_SYNC]     = {"host_moe_sync", "Routed MoE: drain before the ids",
        "CPU time draining the command queue so the router's choice is readable. A device wait at the top of the routed stage, paid once per layer.",
        "host"},
    [DS4_PSTEP_HOST_MOE_RESUME]   = {"host_moe_resume", "Routed MoE: reopen the queue",
        "CPU time resuming command recording after the staged experts are in place.",
        "host"},
    [DS4_PSTEP_HOST_MOE_READBACK] = {"host_moe_readback", "Routed MoE: wait for router ids",
        "CPU time blocking until the router's six selected expert ids have been read back from the GPU. The expert load cannot start before this, so it is part of the layer's serial chain.",
        "host"},
    [DS4_PSTEP_HOST_MOE_BOOK]     = {"host_moe_book", "Routed MoE: dedupe + job build",
        "CPU time to turn the six ids into cache lookups, arena probes and a flat job list for the upload wave. No device work; it is the price of the bookkeeping in front of every layer's upload.",
        "host"},
    [DS4_PSTEP_HOST_MOE_ALLOC]    = {"host_moe_alloc", "Routed MoE: slab alloc + release",
        "CPU time freeing and re-allocating the per-call expert slab. On-device allocation can block the whole context, so a layer that re-allocates pays for it once per layer.",
        "host"},
    [DS4_PSTEP_HOST_MOE_STALL]    = {"host_moe_stall", "Routed MoE: stage-bank reuse wait",
        "CPU time waiting for the copies of an earlier wave to finish before its pinned stage buffer can be reused.",
        "host"},
    [DS4_PSTEP_HOST_MOE_ADOPT]    = {"host_moe_adopt", "Routed MoE: D2D copy enqueue",
        "CPU time queueing pool-to-table copies for resident experts and promoting this layer's misses into the pool.",
        "host"},
    [DS4_PSTEP_HOST_MOE_TAIL]     = {"host_moe_tail", "Routed MoE: promotions + id remap",
        "CPU time after the uploads land: promoting misses into the resident pool and copying the remapped slot ids, which ends in a synchronizing copy.",
        "host"},
    [DS4_PSTEP_HOST_MOE_DISPATCH] = {"host_moe_dispatch", "Routed MoE: dispatch",
        "CPU time inside the routed-MoE call itself: sorted-pair setup, kernel launches and the combine. Device time of the same call is the measured MoE kernel row.",
        "host"},
    [DS4_PSTEP_HOST_DETOK]        = {"host_detok", "Host: detokenize + display",
        "Turning the sampled id into text and handing it to the frontend. Part of what the user waits for, not model compute.",
        "host"},

    [DS4_PSTEP_DEV_EMBED]         = {"dev_embed", "Embedding kernel (GPU)",
        "GPU work to materialise the token's embedding rows.", "device"},
    [DS4_PSTEP_DEV_ATTN_SCORE]    = {"dev_attn_score", "Attention scores (GPU)",
        "GPU time scoring how much each earlier token matters (QK^T over the KV cache).", "device"},
    [DS4_PSTEP_DEV_ATTN_VALUE]    = {"dev_attn_value", "Attention values (GPU)",
        "GPU time mixing the KV values with those scores (softmax*V) and the output projection.", "device"},
    [DS4_PSTEP_DEV_ROUTER]        = {"dev_router", "Router kernel (GPU)",
        "GPU time for the expert gate scoring and top-6 selection.", "device"},
    [DS4_PSTEP_DEV_SHARED]        = {"dev_shared", "Shared expert (GPU)",
        "GPU time for the always-on dense expert's matmuls.", "device"},
    [DS4_PSTEP_DEV_MOE]           = {"dev_moe", "Routed MoE kernels (GPU)",
        "Device time the routed-MoE call itself occupies: every kernel of the six experts, measured with an event pair around the call rather than inferred from launch time. This is the time a better overlap with the expert uploads could hide.", "device"},
    [DS4_PSTEP_DEV_MOE_GATE_UP]   = {"dev_moe_gate_up", "Routed gate+up (GPU)",
        "GPU time for the gate and up projections of the 6 selected experts.", "device"},
    [DS4_PSTEP_DEV_MOE_DOWN]      = {"dev_moe_down", "Routed down (GPU)",
        "GPU time for the down projections of the 6 selected experts.", "device"},
    [DS4_PSTEP_DEV_TIER]          = {"dev_tier", "Second-GPU kernels",
        "GPU time on the 3060 computing the experts it holds. Overlaps the primary's work.", "device"},
    [DS4_PSTEP_DEV_HEAD]          = {"dev_head", "Output head (GPU)",
        "GPU time for the final projection to vocabulary logits.", "device"},
    [DS4_PSTEP_DEV_IDLE]          = {"dev_idle", "GPU idle",
        "Time the primary GPU is not running any kernel for this token, i.e. waiting for data or launches.", "device"},

    [DS4_PSTEP_XFER_EXPERT_POOL]  = {"xfer_expert_pool", "Expert load: from VRAM pool",
        "Expert weights already in a GPU's VRAM: copied device-to-device, no PCIe or disk.", "transfer"},
    [DS4_PSTEP_XFER_EXPERT_ARENA] = {"xfer_expert_arena", "Expert load: from host RAM",
        "Expert weights held in pinned host memory, copied to the GPU over PCIe. This is the streaming hot path.", "transfer"},
    [DS4_PSTEP_XFER_EXPERT_SSD]   = {"xfer_expert_ssd", "Expert load: from SSD",
        "Expert weights read from the model file on disk, then sent to the GPU. The slowest source.", "transfer"},
    [DS4_PSTEP_XFER_PEER]         = {"xfer_peer", "Inter-GPU copies",
        "Activation or expert traffic between the two cards (partial results, owned-slot data).", "transfer"},
    [DS4_PSTEP_XFER_LOGITS]       = {"xfer_logits", "Logits readback",
        "Copying 163,840 floats of logits from GPU to CPU each token so the sampler can run.", "transfer"},
    [DS4_PSTEP_XFER_PARTIALS]     = {"xfer_partials", "Partial results readback",
        "Copying routed-expert partial outputs from the second GPU back to the primary.", "transfer"},
    [DS4_PSTEP_XFER_KV]           = {"xfer_kv", "KV cache expansion",
        "Expanding the compressed (F16) KV cache to F32 for attention, every layer, every token.", "transfer"},
    [DS4_PSTEP_XFER_ACT_HOST]     = {"xfer_act_host", "Transfers: activations in",
        "Activation or control tensors copied host-to-device: router ids, weights, handoff buffers. Measured copy time and bytes.",
        "transfer"},
    [DS4_PSTEP_XFER_ACT_READBACK] = {"xfer_act_readback", "Transfers: activations out",
        "Activation, partial-result or id tensors copied device-to-host. The blocking time is also charged to the readback wait row.",
        "transfer"},

    [DS4_PSTEP_WAIT_UPLOAD]       = {"wait_upload", "Wait: expert upload",
        "CPU blocked until the expert upload stream catches up. Large values mean the GPU is starved for weights.", "wait"},
    [DS4_PSTEP_WAIT_READBACK]     = {"wait_readback", "Wait: device readback",
        "CPU blocked on a device-to-host copy finishing (logits or partials).", "wait"},
    [DS4_PSTEP_WAIT_TIER]         = {"wait_tier", "Wait: second GPU",
        "CPU blocked on the 3060 finishing its expert kernels or copies.", "wait"},
    [DS4_PSTEP_WAIT_SYNC]         = {"wait_sync", "Wait: other synchronisation",
        "CPU blocked on any other device sync (graph completion, event waits).", "wait"},
};

static uint64_t monotonic_ns(void);

static ds4_prof_step_stat g_steps[DS4_PSTEP_COUNT];

/* Time the profiler itself spent on the token path, charged to its own row so
 * the cost of measuring stays visible instead of silently inflating the other
 * rows. Written by whichever thread records (decode thread, pread pool), read
 * once per token, so a relaxed atomic keeps the hot path lock-free. */
static uint64_t g_self_ns;

static void prof_self_add(uint64_t dt) {
    if (dt == 0) return;
#if defined(_MSC_VER)
    g_self_ns += dt;
#else
    __atomic_fetch_add(&g_self_ns, dt, __ATOMIC_RELAXED);
#endif
}

/* Expert-usage ring: one record per (token, layer, expert). The write index
 * wraps, so the snapshot is rotated back into chronological order. */
static ds4_prof_expert_trace g_experts[DS4_PTRACE_EXPERT_RING];
static int      g_experts_head;
static int      g_experts_count;
static uint32_t g_trace_token;
static uint64_t g_expert_next_seq;

/* Defined after the record state below; called with the profiler lock held. */
static uint64_t current_rec_seq_locked(void);
static uint32_t current_rec_token_locked(void);
static void current_rec_note_expert_locked(void);

void ds4_profiler_trace_token(uint32_t token_seq) {
    LOCK();
    g_trace_token = token_seq;
    UNLOCK();
}

void ds4_profiler_trace_expert(uint16_t layer, uint16_t expert,
                               uint8_t source, uint8_t src_gpu,
                               uint8_t dest_gpu, uint32_t bytes) {
    const uint64_t self_t0 = monotonic_ns();
    LOCK();
    ds4_prof_expert_trace *e = &g_experts[g_expert_next_seq % DS4_PTRACE_EXPERT_RING];
    memset(e, 0, sizeof(*e));
    e->rec_seq = current_rec_seq_locked();
    e->layer = layer;
    e->expert = expert;
    e->source = source;
    e->src_gpu = src_gpu;
    e->dest_gpu = dest_gpu;
    e->bytes = bytes;
    e->token = current_rec_token_locked();
    g_expert_next_seq++;
    g_experts_head = (int)(g_expert_next_seq % DS4_PTRACE_EXPERT_RING);
    if (g_experts_count < DS4_PTRACE_EXPERT_RING) g_experts_count++;
    current_rec_note_expert_locked();
    UNLOCK();
    prof_self_add(monotonic_ns() - self_t0);
}

int ds4_profiler_trace_snapshot(ds4_prof_expert_trace *out, int max) {
    if (!out || max <= 0) return 0;
    int n = 0;
    LOCK();
    const int count = g_experts_count;
    const int start = (g_experts_head - count + DS4_PTRACE_EXPERT_RING)
                    % DS4_PTRACE_EXPERT_RING;
    for (int i = 0; i < count && n < max; i++) {
        out[n++] = g_experts[(start + i) % DS4_PTRACE_EXPERT_RING];
    }
    UNLOCK();
    return n;
}

uint32_t ds4_profiler_trace_current_token(void) {
    LOCK();
    const uint32_t t = g_trace_token;
    UNLOCK();
    return t;
}

/* ---- ordered event log + records + all-device state --------------------- */

static ds4_prof_event     g_events[DS4_PEV_RING];
static int                g_events_head;
static int                g_events_count;
static uint64_t           g_event_next_seq;
/* g_expert_next_seq lives with the expert ring above (one definition). */
static double             g_trace_t0;
static ds4_prof_dev_state g_dev_state[DS4_PEV_DEV_MAX];
static int                g_dev_state_n;
/* CUDA device index -> PCI bus id, published by the backend at init. Empty
 * when the backend has no device profiler (or no PCI bus, e.g. Metal). */
static char               g_dev_pci[DS4_PEV_DEV_MAX][32];
static int                g_dev_pci_set[DS4_PEV_DEV_MAX];

void ds4_profiler_set_device_pci(int cuda_index, const char *bus_id) {
    if (cuda_index < 0 || cuda_index >= (int)DS4_PEV_DEV_MAX || !bus_id) return;
    LOCK();
    snprintf(g_dev_pci[cuda_index], sizeof(g_dev_pci[cuda_index]), "%s", bus_id);
    g_dev_pci_set[cuda_index] = 1;
    UNLOCK();
}

static const char *const k_event_names[DS4_PEV_COUNT] = {
    "expert transfer start", "expert transfer end", "expert cache hit",
    "compute start", "compute end", "activation transfer start",
    "activation transfer end", "choose token", "route experts",
    "stage complete", "detokenize", "host stall", "dma copy",
};

const char *ds4_profiler_event_kind(uint16_t kind) {
    return kind < DS4_PEV_COUNT ? k_event_names[kind] : "";
}

/* ---- stage table --------------------------------------------------------- */

typedef struct {
    int      used;
    char     key[48];
    char     label[56];
    char     part[16];
    char     name[40];
    char     category[16];
    char     hint[256];
    uint64_t total_ns, encode_ns, wait_ns, count, bytes;
    /* The same sums restricted to one record kind, so decode tokens and
     * prefill chunks keep separate denominators and never blur into one
     * "average" for a boundary that ran in both. */
    uint64_t k_total_ns[DS4_PREC_KIND_MAX];
    uint64_t k_encode_ns[DS4_PREC_KIND_MAX];
    uint64_t k_wait_ns[DS4_PREC_KIND_MAX];
    uint64_t k_count[DS4_PREC_KIND_MAX];
    uint64_t k_bytes[DS4_PREC_KIND_MAX];
    /* Per-record accumulation, zeroed at record begin. */
    uint64_t tok_total_ns, tok_encode_ns, tok_wait_ns, tok_count, tok_bytes;
    ds4_prof_stat total_ms;
    ds4_prof_stat encode_ms;
    ds4_prof_stat wait_ms;
} stage_slot;

static stage_slot g_stages[DS4_PROF_MAX_STAGES];
static int        g_stage_n;
static int        g_stage_capture;
static int        g_record_enabled;
static ds4_prof_profile_level g_profile = DS4_PROF_PROFILE_ADVANCED;

/* ---- system sampling ----------------------------------------------------- */

typedef struct {
    uint64_t proc_cpu_ns;
    uint64_t sys_total_ns;
    uint64_t sys_busy_ns;
    uint64_t ram_used;
    uint64_t ram_avail;
} sys_sample;

static uint64_t monotonic_ns(void) {
#if !defined(_WIN32)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#else
    return (uint64_t)(monotonic_sec() * 1e9);
#endif
}

static void sys_sample_now(sys_sample *s) {
    memset(s, 0, sizeof(*s));
#if !defined(_WIN32)
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        s->proc_cpu_ns = (uint64_t)ru.ru_utime.tv_sec * 1000000000ull +
                         (uint64_t)ru.ru_utime.tv_usec * 1000ull +
                         (uint64_t)ru.ru_stime.tv_sec * 1000000000ull +
                         (uint64_t)ru.ru_stime.tv_usec * 1000ull;
    }
    FILE *fp = fopen("/proc/stat", "r");
    if (fp) {
        unsigned long long v[10] = {0};
        if (fscanf(fp, "cpu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu",
                   &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7],
                   &v[8], &v[9]) >= 4) {
            for (int i = 0; i < 10; i++) s->sys_total_ns += v[i];
            const uint64_t idle = v[3] + v[4];
            s->sys_busy_ns = s->sys_total_ns > idle ? s->sys_total_ns - idle : 0;
        }
        fclose(fp);
    }
    if (s->sys_total_ns == 0) s->sys_total_ns = 1;
    fp = fopen("/proc/meminfo", "r");
    if (fp) {
        char line[128];
        unsigned long long kb = 0, avail = 0, total = 0;
        while (fgets(line, sizeof(line), fp)) {
            if (sscanf(line, "MemTotal: %llu kB", &kb) == 1) total = kb;
            else if (sscanf(line, "MemAvailable: %llu kB", &avail) == 1) { }
        }
        fclose(fp);
        s->ram_used = total > avail ? (total - avail) * 1024ull : 0;
        s->ram_avail = avail * 1024ull;
    }
#endif
}

/* Query EVERY NVIDIA device, including ones this process does not use: a
 * token can be slowed by another card (display, browser) and the trace should
 * say so. dlopen keeps NVML an optional runtime dependency. */
/* The identity of a card as both APIs spell it: "domain:bus:device.function".
 * CUDA and NVML agree on this string; they disagree on index order. */
typedef struct { unsigned domain, bus, dev, fn; } pci_key;

static int pci_key_parse(const char *s, pci_key *k) {
    if (!s || !k) return 0;
    unsigned d = 0, b = 0, dv = 0, fn = 0;
    if (sscanf(s, "%x:%x:%x.%x", &d, &b, &dv, &fn) != 4) return 0;
    k->domain = d; k->bus = b; k->dev = dv; k->fn = fn;
    return 1;
}

static int pci_key_equal(const pci_key *a, const pci_key *b) {
    return a->domain == b->domain && a->bus == b->bus &&
           a->dev == b->dev && a->fn == b->fn;
}

/* Newest host/device sample cache from the telemetry thread: token records
 * read the device rows instead of paying the NVML sweep on the hot decode
 * path, which is what keeps record capture from taxing the wall it measures.
 * g_stats_started doubles as "the thread has published at least once". */
static ds4_prof_dev_state g_dev_cache[DS4_PEV_DEV_MAX];
static int                g_dev_cache_n;
static int                g_sample_cache_set;

/* Newest cached host/device samples (the telemetry thread publishes at its
 * cadence). Returns 0 when the thread has not sampled yet, so token records
 * fall back to one direct read instead of waiting.
 *
 * Only the NVML pass goes through this cache: /proc readbacks are ~0.1 ms and
 * stay direct on the token path so busy% keeps full-token precision, while
 * the NVML device query (the part that stalls decode) rides the thread. */
static int sample_cache_copy_dev(ds4_prof_dev_state *dev, int *dev_n) {
    int have = 0;
    LOCK();
    have = g_sample_cache_set;
    if (have) {
        const int n = g_dev_cache_n;
        memcpy(dev, g_dev_cache, sizeof(ds4_prof_dev_state) * (size_t)(n > 0 ? n : 0));
        *dev_n = n;
    }
    UNLOCK();
    return have;
}

static void dev_state_sample(ds4_prof_dev_state *out, int *out_n) {
    typedef struct { unsigned int gpu, memory; } nvml_util;
    typedef struct { unsigned long long total, free, used; } nvml_mem;
    /* nvmlPciInfo_t: the bus id arrives last, so a definition up to that field
     * is enough to read it, and the version suffix has not changed the layout. */
    typedef struct {
        char bus_id_legacy[16];
        unsigned domain, bus, device, pci_device_id, pci_subsystem_id;
        char bus_id[32];
    } nvml_pci;
    static int tried;
    static void *lib;
    static int (*p_count)(unsigned *) ;
    static int (*p_init)(void);
    static int (*p_handle)(unsigned, void **);
    static int (*p_name)(void *, char *, unsigned);
    static int (*p_util)(void *, nvml_util *);
    static int (*p_mem)(void *, nvml_mem *);
    static int (*p_pci)(void *, nvml_pci *);
    *out_n = 0;
    if (!tried) {
        tried = 1;
        lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (lib) {
            *(void **)(&p_init)  = dlsym(lib, "nvmlInit_v2");
            *(void **)(&p_count) = dlsym(lib, "nvmlDeviceGetCount_v2");
            *(void **)(&p_handle) = dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
            *(void **)(&p_name)  = dlsym(lib, "nvmlDeviceGetName");
            *(void **)(&p_util)  = dlsym(lib, "nvmlDeviceGetUtilizationRates");
            *(void **)(&p_mem)   = dlsym(lib, "nvmlDeviceGetMemoryInfo");
            *(void **)(&p_pci)   = dlsym(lib, "nvmlDeviceGetPciInfo_v3");
            if (!p_pci) *(void **)(&p_pci) = dlsym(lib, "nvmlDeviceGetPciInfo_v2");
        }
    }
    if (!lib || !p_init || !p_count || !p_handle || p_init() != 0) return;
    unsigned n = 0;
    if (p_count(&n) != 0) return;
    if (n > DS4_PEV_DEV_MAX) n = DS4_PEV_DEV_MAX;

    char     map_pci[DS4_PEV_DEV_MAX][32];
    int      map_set[DS4_PEV_DEV_MAX];
    LOCK();
    memcpy(map_pci, g_dev_pci, sizeof(map_pci));
    memcpy(map_set, g_dev_pci_set, sizeof(map_set));
    UNLOCK();

    ds4_prof_dev_state row[DS4_PEV_DEV_MAX];
    pci_key row_key[DS4_PEV_DEV_MAX];
    int     row_ok[DS4_PEV_DEV_MAX];
    int     rows = 0;
    for (unsigned i = 0; i < n; i++) {
        void *h = NULL;
        if (p_handle(i, &h) != 0 || !h) continue;
        ds4_prof_dev_state *s = &row[rows];
        memset(s, 0, sizeof(*s));
        s->device = (int)i;
        s->nvml_index = (int)i;
        if (p_name) p_name(h, s->name, sizeof(s->name));
        nvml_util u = {0, 0};
        if (p_util && p_util(h, &u) == 0) s->util_pct = u.gpu;
        nvml_mem m = {0, 0, 0};
        if (p_mem && p_mem(h, &m) == 0) { s->mem_used = m.used; s->mem_total = m.total; }
        row_key[rows].domain = row_key[rows].bus = 0;
        row_key[rows].dev = row_key[rows].fn = 0;
        row_ok[rows] = 0;
        if (p_pci) {
            nvml_pci pi;
            memset(&pi, 0, sizeof(pi));
            if (p_pci(h, &pi) == 0) {
                row_key[rows].domain = pi.domain;
                row_key[rows].bus = pi.bus;
                row_key[rows].dev = pi.device;
                row_key[rows].fn = 0;
                row_ok[rows] = 1;
                if (!pci_key_parse(pi.bus_id, &row_key[rows]))
                    row_ok[rows] = pci_key_parse(pi.bus_id_legacy, &row_key[rows]);
            }
        }
        rows++;
    }

    /* Cards the engine knows come first, numbered the way it numbers them, so
     * "gpu0" means one card in the timeline and in the device panel. A card
     * the engine was not given keeps its NVML number after them; its name is
     * printed beside it, which is how it stays identifiable. */
    for (int ci = 0; ci < (int)DS4_PEV_DEV_MAX; ci++) {
        if (!map_set[ci]) continue;
        pci_key want;
        if (!pci_key_parse(map_pci[ci], &want)) continue;
        for (int r = 0; r < rows; r++) {
            if (!row_ok[r] || !pci_key_equal(&row_key[r], &want)) continue;
            out[*out_n] = row[r];
            out[*out_n].device = ci;
            (*out_n)++;
            row_ok[r] = 0;              /* consumed */
            break;
        }
    }
    for (int r = 0; r < rows; r++) {
        if (!row_ok[r]) continue;
        out[*out_n] = row[r];
        (*out_n)++;
    }
}

static void dev_state_publish(const ds4_prof_dev_state *s, int n) {
    LOCK();
    g_dev_state_n = n < DS4_PEV_DEV_MAX ? n : DS4_PEV_DEV_MAX;
    for (int i = 0; i < g_dev_state_n; i++) g_dev_state[i] = s[i];
    UNLOCK();
}

/* ---- record state -------------------------------------------------------- */

typedef struct {
    int      dev_n;
    ds4_prof_dev_state dev[DS4_PROF_REC_MAX_DEV];
} dev_sample;

typedef struct {
    int open;
    uint64_t seq;
    ds4_prof_rec_kind kind;
    uint32_t token;
    int32_t pos;
    uint32_t n_tokens;
    char text[52];
    uint64_t start_ns;
    uint32_t stage_n;
    ds4_prof_stage_use stages[DS4_PROF_REC_MAX_STAGES];
    uint32_t event_n;
    uint32_t expert_n;
    uint64_t event_first;
    uint64_t expert_first;
    sys_sample sys0;
    ds4_gpu_machine m0;
    dev_sample dev0;
} cur_record;

/* Device residency/VRAM sampling touches backend state. Keep it off the
 * engine thread (which may be mid-tier) by refreshing a cache from a detached
 * telemetry thread; the TUI and the report only read the cache. */
static ds4_profiler_stats g_cached_stats;
static int                g_stats_started;
static pthread_once_t     g_stats_once = PTHREAD_ONCE_INIT;

static void *stats_thread_main(void *ud) {
    (void)ud;
    for (;;) {
        ds4_profiler_stats s;
        ds4_gpu_profiler_stats(&s);
        /* Device util/memory needs NVML, so it samples off the engine
         * thread on the same cadence; this is the only live utilisation
         * source when records are off (token ends skip the NVML pass). */
        ds4_prof_dev_state dev[DS4_PEV_DEV_MAX];
        int de_n = 0;
        dev_state_sample(dev, &de_n);
        LOCK();
        g_cached_stats = s;
        if (de_n > 0) {
            memcpy(g_dev_cache, dev, sizeof(ds4_prof_dev_state) * (size_t)de_n);
            g_dev_cache_n = de_n;
            g_sample_cache_set = 1;
        }
        UNLOCK();
        dev_state_publish(dev, de_n);
        /* Cadence follows capture: an open token record wants its deltas
         * refreshed within a token (~25 ms), wall-only levels need only the
         * dashboard cadence. */
        const int fast = g_record_enabled && g_profile >= DS4_PROF_PROFILE_ADVANCED;
        const struct timespec ts = {0, fast ? 25000000L : 250000000L};
        nanosleep(&ts, NULL);
    }
    return NULL;
}

static void stats_thread_start_once(void) {
#if !defined(_WIN32)
    pthread_attr_t attr;
    pthread_t th;
    if (pthread_attr_init(&attr) == 0) {
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, stats_thread_main, NULL) == 0)
            g_stats_started = 1;
        pthread_attr_destroy(&attr);
    }
#endif
}

static void stats_thread_ensure(void) {
    if (!g_stats_started) pthread_once(&g_stats_once, stats_thread_start_once);
}

static void stats_snapshot_cached(ds4_profiler_stats *out) {
    stats_thread_ensure();
    LOCK();
    *out = g_cached_stats;
    UNLOCK();
}

static cur_record      g_cur;
static uint64_t        g_rec_next_seq;
static ds4_prof_record g_records[DS4_PROF_REC_RING];
static int             g_rec_head;
static int             g_rec_count;

/* Coarse per-token accounting (host/device split) fed by the backend phase
 * counters. The record above is the detailed view; both are measured. */
static double           g_tok_t0;
static ds4_gpu_phases   g_tok_ph0;
static ds4_gpu_transfer g_tok_prev[DS4_PROFILER_MAX_DEV];
static int              g_tok_prev_n;
static int              g_tok_open;
static void timing_note_token(uint64_t tokens, uint64_t self_ns);

static uint64_t current_rec_seq_locked(void) {
    return g_cur.open ? g_cur.seq : 0;
}
static uint32_t current_rec_token_locked(void) {
    return g_cur.open ? g_cur.token : g_trace_token;
}
static void current_rec_note_expert_locked(void) {
    if (g_cur.open && g_cur.expert_n < UINT32_MAX) g_cur.expert_n++;
}


static void stage_note_ex(const char *part, const char *name,
                          const char *label, const char *hint,
                          const char *category, uint8_t device, uint32_t layer,
                          uint64_t total_ns, uint64_t encode_ns,
                          uint64_t wait_ns, uint64_t bytes);

void ds4_profiler_trace_begin(void) {
    LOCK();
    g_trace_token++;
    g_trace_t0 = monotonic_sec();
    UNLOCK();
}

void ds4_profiler_trace_end(void) {
    /* Records own the trace now; this entry point is kept for the old
     * sample-to-sample writers and deliberately writes nothing. */
}

/* ---- stage naming -------------------------------------------------------- */

static void pretty_label(const char *name, char *out, size_t cap) {
    size_t w = 0;
    const char *p = name;
    while (*p && w + 1 < cap) {
        const char *e = strchr(p, '_');
        size_t n = e ? (size_t)(e - p) : strlen(p);
        char word[32];
        if (n >= sizeof(word)) n = sizeof(word) - 1;
        memcpy(word, p, n);
        word[n] = '\0';
        const char *fixed = NULL;
        if (!strcmp(word, "attn")) fixed = "Attention";
        else if (!strcmp(word, "ffn")) fixed = "FFN";
        else if (!strcmp(word, "hc")) fixed = "HC";
        else if (!strcmp(word, "moe")) fixed = "MoE";
        else if (!strcmp(word, "rope")) fixed = "RoPE";
        else if (!strcmp(word, "kv")) fixed = "KV";
        else if (!strcmp(word, "qkv")) fixed = "QKV";
        else if (!strcmp(word, "q")) fixed = "Q";
        else if (!strcmp(word, "qat")) fixed = "QAT";
        else if (!strcmp(word, "ssd")) fixed = "SSD";
        else if (!strcmp(word, "gpu")) fixed = "GPU";
        else if (!strcmp(word, "cpu")) fixed = "CPU";
        if (w && w + 1 < cap) out[w++] = ' ';
        if (fixed) {
            for (const char *q = fixed; *q && w + 1 < cap; q++) out[w++] = *q;
        } else {
            for (size_t i = 0; i < n && w + 1 < cap; i++)
                out[w++] = (char)(i == 0 ? toupper((unsigned char)word[i]) : word[i]);
        }
        if (!e) break;
        p = e + 1;
    }
    out[w] = '\0';
}

static const char *stage_category(const char *part, const char *name) {
    if (!strcmp(part, "attn") || !strcmp(part, "decode_attn") ||
        strstr(name, "attn") || strstr(name, "q_") ||
        !strcmp(name, "q_path") || strstr(name, "rope") ||
        strstr(name, "attention") || strstr(name, "kv_path"))
        return "attention";
    if (strstr(name, "routed") || strstr(name, "moe")) return "routed";
    if (strstr(name, "shared")) return "shared";
    if (strstr(name, "router") || strstr(name, "route")) return "router";
    if (strstr(name, "compressor") || strstr(name, "indexer")) return "indexer";
    if (strstr(name, "head") || !strcmp(part, "output")) return "output";
    if (strstr(name, "hc_") || strstr(name, "norm") || strstr(name, "flat"))
        return "norm and mixing";
    if (strstr(name, "sample") || strstr(name, "detok")) return "sampling";
    return "other";
}

static const char *stage_hint(const char *part, const char *name) {
    static const struct { const char *name, *hint; } k[] = {
        {"attn_hc_pre", "Mix the residual streams and project the attention pre-norm weights."},
        {"attn_norm", "Normalise the attention input for this layer."},
        {"q_path", "Project and normalise the query, then apply RoPE."},
        {"kv_path", "Project K/V, normalise, apply RoPE and append to the KV cache."},
        {"compressor_proj", "Project the compressed-attention keys and query for this layer."},
        {"compressor_update", "Update the latent compressor state with the new token."},
        {"compressor_quantize", "Quantise the new compressed KV row."},
        {"compressor_commit", "Commit the compressed KV row and its metadata."},
        {"indexer_compressor_proj", "Project the sparse-indexer query/key for this layer."},
        {"indexer_compressor_update", "Update the indexer compressor state."},
        {"indexer_compressor_qat", "Quantise the indexer state for top-k scoring."},
        {"compressor_indexer", "Run the sparse indexer's top-k selection."},
        {"attn_inv_rope", "Undo the RoPE rotation on the attention output."},
        {"attn_output", "Apply the output projection and fold the attention result back."},
        {"attn_hc_post", "Mix the attention result into the residual streams."},
        {"ffn_hc_pre", "Mix and project the FFN pre-norm weights."},
        {"ffn_norm", "Normalise the FFN input for this layer."},
        {"router", "Score all routed experts and pick the top six."},
        {"shared_gate_up", "Compute gate and up projections of the always-on shared expert."},
        {"routed_moe", "Among the 256 experts per layer, the six picked for this token: their weights are fetched from VRAM, host RAM or SSD and their MLPs run. It holds the most weight bytes and FLOPs of any stage, so it is usually the hot one."},
        {"routed_moe_folded", "Combined routed-expert pass with the shared expert fused in."},
        {"shared_down", "Down-project the shared expert and add it to the routed sum."},
        {"ffn_hc_post", "Mix the FFN result back into the residual streams."},
        {"output_norm", "Final normalisation before the vocabulary projection."},
        {"output_proj", "Project the hidden state to the full vocabulary."},
        {"head_norm", "Normalise the hidden state for the output head."},
        {"attention", "Batched prefill attention over the whole chunk."},
        {"hc_weights", "Compute the hyper-connection mixing weights."},
        {"hc_pre", "Apply the hyper-connection pre-mix."},
        {"hc_post", "Apply the hyper-connection post-mix."},
        {"hc_flat_norm", "Normalise the flattened hyper-connection rows."},
        {"hc_weighted_sum", "Combine the hyper-connection branches."},
        {"norm", "Normalise the token rows."},
        {"rope", "Apply rotary position encoding to the batch."},
        {"pre_q", "Prepare the query rows before projection."},
        {"q_a", "Low-rank query projection (A)."},
        {"q_a_norm", "Normalise the low-rank query."},
        {"q_b", "Low-rank query projection (B)."},
        {"inv_rope", "Undo RoPE on the attention output rows."},
        {"ffn", "Batched routed/shared FFN half of a prefill layer."},
    };
    for (size_t i = 0; i < sizeof(k) / sizeof(k[0]); i++)
        if (!strcmp(name, k[i].name)) return k[i].hint;
    if (!strcmp(part, "transfer"))
        return "Bytes moved across a link. The measured time is the part the CPU waited for; bytes and rate show the rest.";
    if (!strcmp(part, "wait"))
        return "CPU time blocked on a device or read. This is waiting, not work.";
    if (!strcmp(part, "host"))
        return "CPU work on the calling thread.";
    if (!strcmp(part, "device"))
        return "Device time inside this operation.";
    return "Scheduler stage. Total = CPU launch + time blocked on the device.";
}

static void stage_reset_accum(stage_slot *s) {
    s->tok_total_ns = s->tok_encode_ns = s->tok_wait_ns = 0;
    s->tok_count = s->tok_bytes = 0;
}

static int stage_intern_locked(const char *part, const char *name,
                               const char *label, const char *hint,
                               const char *category) {
    char key[48];
    snprintf(key, sizeof(key), "%s/%s", part, name);
    for (int i = 0; i < g_stage_n; i++)
        if (!strcmp(g_stages[i].key, key)) return i;
    if (g_stage_n >= DS4_PROF_MAX_STAGES) return -1;
    stage_slot *s = &g_stages[g_stage_n];
    memset(s, 0, sizeof(*s));
    s->used = 1;
    snprintf(s->key, sizeof(s->key), "%s", key);
    snprintf(s->part, sizeof(s->part), "%s", part);
    snprintf(s->name, sizeof(s->name), "%s", name);
    if (label && label[0]) snprintf(s->label, sizeof(s->label), "%s", label);
    else pretty_label(name, s->label, sizeof(s->label));
    if (hint && hint[0]) snprintf(s->hint, sizeof(s->hint), "%s", hint);
    else snprintf(s->hint, sizeof(s->hint), "%s", stage_hint(part, name));
    if (category && category[0]) snprintf(s->category, sizeof(s->category), "%s", category);
    else snprintf(s->category, sizeof(s->category), "%s", stage_category(part, name));
    return g_stage_n++;
}

static void event_add_locked(uint16_t kind, uint16_t stage, uint16_t layer,
                             uint16_t expert, uint8_t device, uint32_t bytes,
                             uint32_t dur_ns, uint32_t enc_ns) {
    const uint64_t now = monotonic_ns();
    ds4_prof_event *e = &g_events[g_event_next_seq % DS4_PEV_RING];
    memset(e, 0, sizeof(*e));
    e->seq = g_event_next_seq++;
    e->rec_seq = g_cur.open ? g_cur.seq : 0;
    e->t_us = (g_cur.open && now >= g_cur.start_ns)
        ? (uint32_t)((now - g_cur.start_ns) / 1000ull) : 0;
    e->dur_ns = dur_ns;
    e->enc_ns = enc_ns;
    e->kind = kind;
    e->stage = stage;
    e->layer = layer;
    e->expert = expert;
    e->device = device;
    e->bytes = bytes;
    e->token = g_cur.open ? g_cur.token : g_trace_token;
    g_events_head = (int)(g_event_next_seq % DS4_PEV_RING);
    if (g_events_count < DS4_PEV_RING) g_events_count++;
    if (g_cur.open && g_cur.event_n < UINT32_MAX) g_cur.event_n++;
}

static void stage_note_ex(const char *part, const char *name,
                          const char *label, const char *hint,
                          const char *category, uint8_t device, uint32_t layer,
                          uint64_t total_ns, uint64_t encode_ns,
                          uint64_t wait_ns, uint64_t bytes) {
    /* Rows exist for whichever consumer is listening: the verbose running
     * board, or the record's explained split. Records arm the timers, so
     * dropping the rows here would only discard work already paid for. */
    if (!g_stage_capture && !g_record_enabled) return;
    const double total_ms = (double)total_ns / 1e6;
    const double enc_ms = (double)encode_ns / 1e6;
    const double wait_ms = (double)wait_ns / 1e6;
    LOCK();
    const int id = stage_intern_locked(part, name, label, hint, category);
    if (id < 0) { UNLOCK(); return; }
    stage_slot *s = &g_stages[id];
    s->total_ns += total_ns;
    s->encode_ns += encode_ns;
    s->wait_ns += wait_ns;
    s->count++;
    s->bytes += bytes;
    stat_add(&s->total_ms, total_ms);
    stat_add(&s->encode_ms, enc_ms);
    stat_add(&s->wait_ms, wait_ms);
    /* Kind-tagged sums for the record kinds the profiler actually records.
     * They stay zero for boundaries only reached outside a record. */
    if (g_cur.open && g_cur.kind < DS4_PREC_KIND_MAX) {
        const int k = (int)g_cur.kind;
        s->k_total_ns[k] += total_ns;
        s->k_encode_ns[k] += encode_ns;
        s->k_wait_ns[k] += wait_ns;
        s->k_count[k]++;
        s->k_bytes[k] += bytes;
    }
    if (g_cur.open) {
        s->tok_total_ns += total_ns;
        s->tok_encode_ns += encode_ns;
        s->tok_wait_ns += wait_ns;
        s->tok_count++;
        s->tok_bytes += bytes;
        ds4_prof_stage_use *u = NULL;
        for (uint32_t i = 0; i < g_cur.stage_n; i++)
            if (g_cur.stages[i].id == (uint16_t)id) { u = &g_cur.stages[i]; break; }
        if (!u && g_cur.stage_n < DS4_PROF_REC_MAX_STAGES) {
            u = &g_cur.stages[g_cur.stage_n++];
            memset(u, 0, sizeof(*u));
            u->id = (uint16_t)id;
        }
        if (u) {
            u->total_ns += total_ns;
            u->encode_ns += encode_ns;
            u->wait_ns += wait_ns;
            u->count++;
            u->bytes += bytes;
        }
        /* The event keeps the split: the timeline draws the CPU launch and the
         * device part as two spans, which is where the overlap lives. */
        event_add_locked(DS4_PEV_STAGE, (uint16_t)id, (uint16_t)layer, 0,
                         device, (uint32_t)bytes,
                         (uint32_t)(total_ns > UINT32_MAX ? UINT32_MAX : total_ns),
                         (uint32_t)(encode_ns > UINT32_MAX ? UINT32_MAX : encode_ns));
    }
    UNLOCK();
}

void ds4_profiler_note_stage_dev(const char *part, const char *name,
                                 uint8_t device, uint32_t layer, uint32_t pos,
                                 uint32_t n_tokens, uint64_t total_ns,
                                 uint64_t encode_ns, uint64_t wait_ns,
                                 uint64_t bytes) {
    (void)pos;
    (void)n_tokens;
    stage_note_ex(part ? part : "stage", name ? name : "unnamed",
                  NULL, NULL, NULL, device, layer, total_ns, encode_ns,
                  wait_ns, bytes);
}

void ds4_profiler_note_stage(const char *part, const char *name,
                             uint32_t layer, uint32_t pos, uint32_t n_tokens,
                             uint64_t total_ns, uint64_t encode_ns,
                             uint64_t wait_ns, uint64_t bytes) {
    ds4_profiler_note_stage_dev(part, name, DS4_PROF_DEV_UNKNOWN, layer, pos,
                                n_tokens, total_ns, encode_ns, wait_ns, bytes);
}

void ds4_profiler_set_stage_capture(int on) { g_stage_capture = on ? 1 : 0; }
int ds4_profiler_stage_capture_enabled(void) { return g_stage_capture; }

void ds4_profiler_trace_event(uint16_t kind, uint16_t layer, uint16_t expert,
                              uint8_t device, uint32_t bytes) {
    if (!g_stage_capture && !g_record_enabled && !ds4_profiler_trace_enabled())
        return;
    LOCK();
    event_add_locked(kind, 0, layer, expert, device, bytes, 0, 0);
    UNLOCK();
}

void ds4_profiler_trace_dma(uint16_t layer, uint8_t device, uint32_t bytes,
                            uint32_t dur_ns) {
    if (dur_ns == 0) return;
    if (!g_stage_capture && !g_record_enabled && !ds4_profiler_trace_enabled())
        return;
    LOCK();
    /* t_us is the window's end, as for a stage: the timeline derives the span. */
    event_add_locked(DS4_PEV_DMA, 0, layer, 0, device, bytes, dur_ns, 0);
    UNLOCK();
}

int ds4_profiler_trace_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *p = getenv("DS4_PROFILE_TRACE");
        cached = (p && p[0]) ? 1 : 0;
    }
    return cached || g_stage_capture || g_record_enabled;
}

int ds4_profiler_event_snapshot(ds4_prof_event *out, int max) {
    if (!out || max <= 0) return 0;
    int n = 0;
    LOCK();
    const int count = g_events_count;
    const int start = (g_events_head - count + DS4_PEV_RING) % DS4_PEV_RING;
    for (int i = 0; i < count && n < max; i++)
        out[n++] = g_events[(start + i) % DS4_PEV_RING];
    UNLOCK();
    return n;
}

int ds4_profiler_nvml_index(int cuda_index) {
    static int map[DS4_PEV_DEV_MAX];
    static int mapped;
    if (!mapped) {
        for (int i = 0; i < (int)DS4_PEV_DEV_MAX; i++) map[i] = -1;
        ds4_prof_dev_state s[DS4_PEV_DEV_MAX];
        int n = 0;
        dev_state_sample(s, &n);
        for (int i = 0; i < n; i++) {
            const int d = s[i].device;
            if (d >= 0 && d < (int)DS4_PEV_DEV_MAX)
                map[d] = s[i].nvml_index;
        }
        mapped = 1;
    }
    if (cuda_index < 0 || cuda_index >= (int)DS4_PEV_DEV_MAX) return -1;
    return map[cuda_index];
}

uint64_t ds4_profiler_external_vram(int cuda_index) {
    typedef struct {
        unsigned int pid;
        unsigned long long used;
        unsigned int gpu_instance;
        unsigned int compute_instance;
    } nvml_proc;
    typedef int (*procs_fn)(void *, unsigned int *, nvml_proc *);
    static int tried;
    static void *lib;
    static int (*p_init)(void);
    static int (*p_handle)(unsigned, void **);
    static procs_fn p_graphics, p_compute;
    if (!tried) {
        tried = 1;
        lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
        if (lib) {
            *(void **)(&p_init) = dlsym(lib, "nvmlInit_v2");
            *(void **)(&p_handle) =
                dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
            *(void **)(&p_graphics) =
                dlsym(lib, "nvmlDeviceGetGraphicsRunningProcesses_v2");
            *(void **)(&p_compute) =
                dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v2");
            if (!p_graphics)
                *(void **)(&p_graphics) =
                    dlsym(lib, "nvmlDeviceGetGraphicsRunningProcesses_v1");
            if (!p_compute)
                *(void **)(&p_compute) =
                    dlsym(lib, "nvmlDeviceGetComputeRunningProcesses_v1");
        }
    }
    const int ni = ds4_profiler_nvml_index(cuda_index);
    if (!lib || !p_init || !p_handle || !p_graphics || ni < 0 ||
        p_init() != 0)
        return 0;
    void *h = NULL;
    if (p_handle((unsigned)ni, &h) != 0 || !h) return 0;
    nvml_proc proc[128];
    unsigned int pid[128];
    unsigned long long bytes[128];
    int np = 0;
    const int self = (int)getpid();
    for (int pass = 0; pass < 2; pass++) {
        procs_fn fn = pass == 0 ? p_graphics : p_compute;
        if (!fn) continue;
        unsigned int n = (unsigned int)(sizeof(proc) / sizeof(proc[0]));
        if (fn(h, &n, proc) != 0) continue;
        if (n > (unsigned int)(sizeof(proc) / sizeof(proc[0])))
            n = (unsigned int)(sizeof(proc) / sizeof(proc[0]));
        for (unsigned int i = 0; i < n; i++) {
            if ((int)proc[i].pid == self || proc[i].used == 0 ||
                proc[i].used > (1ull << 48))
                continue;
            int seen = -1;
            for (int k = 0; k < np; k++)
                if (pid[k] == proc[i].pid) { seen = k; break; }
            if (seen >= 0) {
                if (proc[i].used > bytes[seen]) bytes[seen] = proc[i].used;
                continue;
            }
            if (np >= (int)(sizeof(pid) / sizeof(pid[0]))) continue;
            pid[np] = proc[i].pid;
            bytes[np] = proc[i].used;
            np++;
        }
    }
    uint64_t sum = 0;
    for (int i = 0; i < np; i++) sum += bytes[i];
    return sum;
}

int ds4_profiler_dev_state_snapshot(ds4_prof_dev_state *out, int max) {
    if (!out || max <= 0) return 0;
    LOCK();
    const int n = g_dev_state_n < max ? g_dev_state_n : max;
    for (int i = 0; i < n; i++) out[i] = g_dev_state[i];
    UNLOCK();
    return n;
}

/* ---- records ------------------------------------------------------------- */

static void trace_write_record(const ds4_prof_record *rec);

static uint64_t counter_delta(uint64_t end, uint64_t start) {
    return end >= start ? end - start : 0;
}

int ds4_profiler_record_enabled(void) { return g_record_enabled; }
void ds4_profiler_set_record_enabled(int on) {
    g_record_enabled = on ? 1 : 0;
    if (on) stats_thread_ensure();
}

/* The level decides both flags; callers may still set them independently
 * (the engine gates stage capture off in pieces where it cannot measure),
 * but nothing forces records and capture to move together any more. */
void ds4_profiler_set_profile(ds4_prof_profile_level lv) {
    if (lv < DS4_PROF_PROFILE_BASIC || lv > DS4_PROF_PROFILE_VERBOSE) lv =
        DS4_PROF_PROFILE_ADVANCED;
    g_profile = lv;
    g_record_enabled = 1;
    g_stage_capture = lv >= DS4_PROF_PROFILE_VERBOSE ? 1 : 0;
    stats_thread_ensure();
}
ds4_prof_profile_level ds4_profiler_get_profile(void) { return g_profile; }

const char *ds4_profiler_profile_name(ds4_prof_profile_level lv) {
    switch (lv) {
    case DS4_PROF_PROFILE_BASIC: return "basic";
    case DS4_PROF_PROFILE_VERBOSE: return "verbose";
    default: return "advanced";
    }
}

int ds4_profiler_token_begin_ex(ds4_prof_rec_kind kind, int token,
                                int pos, uint32_t n_tokens) {
    /* Wall/machine/rates bookkeeping is cheap counters and runs on every
     * token whatever the capture level says; only the per-record extras
     * (two /proc readbacks, an NVML pass, stage-board resets) pay the
     * record flag. Losing rates because 'capture' toggles off was the
     * profiler's biggest complaint. */
    const int records = g_record_enabled;
    /* Basic keeps the wall and the rates but pays no NVML sweep or /proc
     * readback: those two are the per-token cost the level exists for. */
    const int detail = records && g_profile >= DS4_PROF_PROFILE_ADVANCED;
    const uint64_t self_t0 = monotonic_ns();
    LOCK();
    if (g_cur.open) { UNLOCK(); return 0; }
    UNLOCK();

    sys_sample sys;
    ds4_gpu_machine m;
    dev_sample devs;
    memset(&sys, 0, sizeof(sys));
    memset(&m, 0, sizeof(m));
    memset(&devs, 0, sizeof(devs));
    ds4_gpu_machine_snapshot(&m);
    if (detail) {
        /* Host counters direct (cheap); the NVML device sweep rides the
         * telemetry cache so record open never stalls the decode loop. */
        sys_sample_now(&sys);
        if (!sample_cache_copy_dev(devs.dev, &devs.dev_n))
            dev_state_sample(devs.dev, &devs.dev_n);
    }

    const uint64_t now = monotonic_ns();
    LOCK();
    if (g_cur.open) { UNLOCK(); return 0; }
    memset(&g_cur, 0, sizeof(g_cur));
    g_cur.open = 1;
    g_cur.seq = g_rec_next_seq++;
    g_cur.kind = kind;
    g_cur.token = token < 0 ? UINT32_MAX : (uint32_t)token;
    g_cur.pos = pos;
    g_cur.n_tokens = n_tokens ? n_tokens : 1;
    g_cur.start_ns = now;
    g_cur.event_first = g_event_next_seq;
    g_cur.expert_first = g_expert_next_seq;
    g_cur.sys0 = sys;
    g_cur.m0 = m;
    g_cur.dev0 = devs;
    if (records || g_stage_capture)
        for (int i = 0; i < g_stage_n; i++) stage_reset_accum(&g_stages[i]);
    /* The coarse host/device split is a decode statistic. Prefill chunks
     * have their own record and must not be folded into decode ms/token. */
    g_tok_open = kind == DS4_PREC_DECODE_TOKEN ? 1 : 0;
    g_tok_t0 = (double)now / 1e9;
    ds4_gpu_phase_snapshot(&g_tok_ph0);
    g_tok_prev_n = ds4_gpu_transfer_snapshot(g_tok_prev, DS4_PROFILER_MAX_DEV);
    UNLOCK();
    prof_self_add(monotonic_ns() - self_t0);
    return 1;
}

void ds4_profiler_record_text(const char *text, size_t len) {
    if (!text || len == 0) return;
    size_t w = 0;
    LOCK();
    if (g_cur.open) {
        for (size_t i = 0; i < len && w + 1 < sizeof(g_cur.text); i++) {
            unsigned char c = (unsigned char)text[i];
            g_cur.text[w++] = (c == '\n' || c == '\r' || c == '\t' ||
                               c < 0x20) ? ' ' : (char)c;
        }
        g_cur.text[w] = '\0';
    }
    UNLOCK();
}

void ds4_profiler_token_begin(void) {
    ds4_profiler_token_begin_ex(DS4_PREC_DECODE_TOKEN, -1, -1, 1);
}

void ds4_profiler_token_end(uint64_t tokens) {
    if (!g_cur.open) return;
    if (tokens == 0) tokens = 1;

    /* Charge the bookkeeping recorded since the last token end to its own
     * line. This function's own cost lands in the next token's sample, which
     * is what keeps the flush from measuring itself. */
    LOCK();
    const uint64_t self_ns = g_self_ns;
    g_self_ns = 0;
    UNLOCK();

    sys_sample sys1;
    ds4_gpu_machine m1;
    dev_sample devs1;
    const uint64_t end_ns = monotonic_ns();
    /* Basic level: skip the /proc readbacks and the NVML pass; wall, machine
     * deltas and the stage accumulators still close. The device-util panel
     * in that level is fed by the 250 ms stats thread. */
    memset(&sys1, 0, sizeof(sys1));
    memset(&devs1, 0, sizeof(devs1));
    memset(&m1, 0, sizeof(m1));
    ds4_gpu_machine_snapshot(&m1);
    const int end_records = g_record_enabled;
    const int end_detail = end_records && g_profile >= DS4_PROF_PROFILE_ADVANCED;
    if (end_detail) {
        sys_sample_now(&sys1);
        if (!sample_cache_copy_dev(devs1.dev, &devs1.dev_n))
            dev_state_sample(devs1.dev, &devs1.dev_n);
    }

    ds4_prof_record rec;
    memset(&rec, 0, sizeof(rec));


    LOCK();
    if (!g_cur.open) { UNLOCK(); return; }
    g_cur.open = 0;
    rec.seq = g_cur.seq;
    rec.kind = (uint8_t)g_cur.kind;
    rec.closed = 1;
    rec.token = g_cur.token;
    rec.pos = g_cur.pos;
    rec.n_tokens = (uint32_t)tokens;
    memcpy(rec.text, g_cur.text, sizeof(rec.text));
    rec.start_ns = g_cur.start_ns;
    rec.end_ns = end_ns;
    rec.ms = (double)(end_ns - g_cur.start_ns) / 1e6;
    rec.stage_n = g_cur.stage_n;
    for (uint32_t i = 0; i < g_cur.stage_n; i++) rec.stages[i] = g_cur.stages[i];
    rec.event_first = (uint32_t)g_cur.event_first;
    rec.event_n = g_cur.event_n;
    rec.expert_first = (uint32_t)g_cur.expert_first;
    rec.expert_n = g_cur.expert_n;
    rec.dev_n = devs1.dev_n > g_cur.dev0.dev_n ? devs1.dev_n : g_cur.dev0.dev_n;
    if (rec.dev_n > DS4_PROF_REC_MAX_DEV) rec.dev_n = DS4_PROF_REC_MAX_DEV;
    for (uint32_t i = 0; i < rec.dev_n; i++) {
        const ds4_prof_dev_state *a = i < (uint32_t)g_cur.dev0.dev_n
            ? &g_cur.dev0.dev[i] : NULL;
        const ds4_prof_dev_state *b = i < (uint32_t)devs1.dev_n
            ? &devs1.dev[i] : NULL;
        ds4_prof_rec_dev *d = &rec.dev[i];
        d->device = b ? b->device : (a ? a->device : (int)i);
        d->util_start = a ? a->util_pct : 0;
        d->util_end = b ? b->util_pct : 0;
        d->mem_start = a ? a->mem_used : 0;
        d->mem_end = b ? b->mem_used : 0;
        d->mem_total = b ? b->mem_total : (a ? a->mem_total : 0);
    }
    rec.ssd_read_bytes = counter_delta(m1.ssd_read_bytes, g_cur.m0.ssd_read_bytes);
    rec.host_ram_used = sys1.ram_used;
    rec.host_ram_avail = sys1.ram_avail;
    rec.proc_cpu_ns = counter_delta(sys1.proc_cpu_ns, g_cur.sys0.proc_cpu_ns);
    rec.sys_cpu_busy_ns = counter_delta(sys1.sys_busy_ns, g_cur.sys0.sys_busy_ns);
    rec.sys_cpu_total_ns = counter_delta(sys1.sys_total_ns, g_cur.sys0.sys_total_ns);
    const int tiers = m1.tiers < DS4_PROF_MACHINE_TIERS ? m1.tiers : DS4_PROF_MACHINE_TIERS;
    for (int t = 0; t < tiers; t++) {
        rec.tier_weight_bytes[t] = counter_delta(m1.weight_bytes[t], g_cur.m0.weight_bytes[t]);
        rec.tier_activation_bytes[t] = counter_delta(m1.activation_bytes[t], g_cur.m0.activation_bytes[t]);
        rec.tier_tx_bytes[t] = counter_delta(m1.tx_bytes[t], g_cur.m0.tx_bytes[t]);
        rec.tier_rx_bytes[t] = counter_delta(m1.rx_bytes[t], g_cur.m0.rx_bytes[t]);
    }

    g_records[rec.seq % DS4_PROF_REC_RING] = rec;
    g_rec_head = (int)((rec.seq + 1) % DS4_PROF_REC_RING);
    if (g_rec_count < DS4_PROF_REC_RING) g_rec_count++;
    for (int i = 0; i < g_stage_n; i++) stage_reset_accum(&g_stages[i]);

    UNLOCK();

    if (end_records) dev_state_publish(devs1.dev, devs1.dev_n);
    trace_write_record(&rec);
    timing_note_token(tokens, self_ns);
}

const char *ds4_profiler_record_kind_name(int kind) {
    switch (kind) {
    case DS4_PREC_PREFILL_CHUNK: return "prefill chunk";
    case DS4_PREC_PREFILL_TOKEN: return "prefill token";
    default: return "decode token";
    }
}

int ds4_profiler_record_list(ds4_prof_record_meta *out, int max) {
    if (!out || max <= 0) return 0;
    int n = 0;
    LOCK();
    for (uint64_t seq = (g_rec_count > 0
             ? g_rec_next_seq - (uint64_t)g_rec_count : g_rec_next_seq);
         seq < g_rec_next_seq && n < max; seq++) {
        const ds4_prof_record *r = &g_records[seq % DS4_PROF_REC_RING];
        if (r->seq != seq) continue;
        ds4_prof_record_meta *m = &out[n++];
        memset(m, 0, sizeof(*m));
        m->seq = r->seq;
        m->kind = r->kind;
        m->closed = r->closed;
        m->token = r->token;
        m->pos = r->pos;
        m->n_tokens = r->n_tokens;
        m->ms = r->ms;
        memcpy(m->text, r->text, sizeof(m->text));
        m->events = r->event_n;
        m->experts = r->expert_n;
        m->hot_stage = 0xFFFF;
        for (uint32_t i = 0; i < r->stage_n; i++) {
            if (m->hot_stage == 0xFFFF ||
                r->stages[i].total_ns > (uint64_t)(m->hot_ms * 1e6)) {
                m->hot_stage = r->stages[i].id;
                m->hot_ms = (double)r->stages[i].total_ns / 1e6;
            }
        }
        if (m->hot_stage == 0xFFFF) { m->hot_stage = 0; m->hot_ms = 0; }
        for (uint32_t i = 0; i < r->expert_n; i++) {
            const ds4_prof_expert_trace *x =
                &g_experts[(r->expert_first + i) % DS4_PTRACE_EXPERT_RING];
            if (x->rec_seq != r->seq) continue;
            switch (x->source) {
            case DS4_PTRACE_SRC_POOL: m->experts_pool++; break;
            case DS4_PTRACE_SRC_ARENA: m->experts_arena++; break;
            case DS4_PTRACE_SRC_SSD: m->experts_ssd++; break;
            default: m->experts_cpu++; break;
            }
        }
        for (uint32_t i = 0; i < r->dev_n; i++)
            if (r->dev[i].util_end > m->util_max) m->util_max = (uint8_t)r->dev[i].util_end;
    }
    UNLOCK();
    return n;
}

int ds4_profiler_record_get(uint64_t seq, ds4_prof_record *out) {
    if (!out) return 0;
    LOCK();
    const ds4_prof_record *r = &g_records[seq % DS4_PROF_REC_RING];
    if (r->seq != seq) { UNLOCK(); return 0; }
    *out = *r;
    UNLOCK();
    return 1;
}

int ds4_profiler_record_events(uint64_t seq, ds4_prof_event *out, int max) {
    if (!out || max <= 0) return 0;
    ds4_prof_record r;
    if (!ds4_profiler_record_get(seq, &r)) return 0;
    int n = 0;
    LOCK();
    for (uint32_t i = 0; i < r.event_n && n < max; i++) {
        const uint64_t sq = (uint64_t)r.event_first + i;
        const ds4_prof_event *e = &g_events[sq % DS4_PEV_RING];
        if (e->seq != sq || e->rec_seq != seq) continue;
        out[n++] = *e;
    }
    UNLOCK();
    return n;
}

int ds4_profiler_record_experts(uint64_t seq, ds4_prof_expert_trace *out, int max) {
    if (!out || max <= 0) return 0;
    ds4_prof_record r;
    if (!ds4_profiler_record_get(seq, &r)) return 0;
    int n = 0;
    LOCK();
    for (uint32_t i = 0; i < r.expert_n && n < max; i++) {
        const uint64_t sq = (uint64_t)r.expert_first + i;
        const ds4_prof_expert_trace *x = &g_experts[sq % DS4_PTRACE_EXPERT_RING];
        if (x->rec_seq != seq) continue;
        out[n++] = *x;
    }
    UNLOCK();
    return n;
}

void ds4_profiler_note_step_dev(ds4_prof_step step, uint8_t device, uint64_t ns,
                                uint64_t count, uint64_t bytes) {
    if ((unsigned)step >= (unsigned)DS4_PSTEP_COUNT) return;
    const uint64_t self_t0 = monotonic_ns();
    LOCK();
    g_steps[step].ns += ns;
    g_steps[step].count += count;
    g_steps[step].bytes += bytes;
    UNLOCK();
    if (g_stage_capture || g_record_enabled) {
        const char *cat = ds4_profiler_step_category(step);
        const uint64_t enc = !strcmp(cat, "wait") || !strcmp(cat, "transfer") ? 0 : ns;
        const uint64_t wait = enc == 0 ? ns : 0;
        stage_note_ex(cat, ds4_profiler_step_id(step),
                      ds4_profiler_step_label(step),
                      ds4_profiler_step_hint(step), cat, device, 0,
                      ns, enc, wait, bytes);
    }
    prof_self_add(monotonic_ns() - self_t0);
}

void ds4_profiler_note_step(ds4_prof_step step, uint64_t ns,
                            uint64_t count, uint64_t bytes) {
    ds4_profiler_note_step_dev(step, DS4_PROF_DEV_UNKNOWN, ns, count, bytes);
}

void ds4_profiler_step_snapshot(ds4_prof_step_stat *out, int n) {
    if (!out || n <= 0) return;
    LOCK();
    for (int i = 0; i < n && i < (int)DS4_PSTEP_COUNT; i++) out[i] = g_steps[i];
    UNLOCK();
}

const char *ds4_profiler_step_id(ds4_prof_step step) {
    return (unsigned)step < (unsigned)DS4_PSTEP_COUNT ? k_steps[step].id : "";
}
const char *ds4_profiler_step_label(ds4_prof_step step) {
    return (unsigned)step < (unsigned)DS4_PSTEP_COUNT ? k_steps[step].label : "";
}
const char *ds4_profiler_step_hint(ds4_prof_step step) {
    return (unsigned)step < (unsigned)DS4_PSTEP_COUNT ? k_steps[step].hint : "";
}
const char *ds4_profiler_step_category(ds4_prof_step step) {
    return (unsigned)step < (unsigned)DS4_PSTEP_COUNT ? k_steps[step].category : "";
}

void ds4_profiler_reset_timing(void) {
    LOCK();
    memset(&g_timing, 0, sizeof(g_timing));
    memset(g_steps, 0, sizeof(g_steps));
    memset(g_stages, 0, sizeof(g_stages));
    g_stage_n = 0;
    g_experts_head = 0;
    g_experts_count = 0;
    g_expert_next_seq = 0;
    memset(&g_cur, 0, sizeof(g_cur));
    g_rec_next_seq = 0;
    g_rec_head = 0;
    g_rec_count = 0;
    memset(g_records, 0, sizeof(g_records));
    g_events_head = 0;
    g_events_count = 0;
    g_event_next_seq = 0;
    memset(g_events, 0, sizeof(g_events));
    g_trace_token = 0;
    g_tok_open = 0;
    UNLOCK();
}

/* ---- coarse per-token timing -------------------------------------------- */

static void timing_note_token(uint64_t tokens, uint64_t self_ns) {
    const double now = monotonic_sec();
    if (!g_tok_open) return;
    g_tok_open = 0;
    if (tokens == 0) tokens = 1;

    ds4_gpu_phases ph1;
    ds4_gpu_phase_snapshot(&ph1);

    ds4_gpu_transfer cur[DS4_PROFILER_MAX_DEV];
    const int n = ds4_gpu_transfer_snapshot(cur, DS4_PROFILER_MAX_DEV);
    const int m = n < g_tok_prev_n ? n : g_tok_prev_n;

    double weight_ms = 0.0, act_ms = 0.0;
    for (int t = 0; t < m; t++) {
        const uint64_t wb = cur[t].weight_into >= g_tok_prev[t].weight_into
            ? cur[t].weight_into - g_tok_prev[t].weight_into : 0;
        const uint64_t ab = cur[t].activation_io >= g_tok_prev[t].activation_io
            ? cur[t].activation_io - g_tok_prev[t].activation_io : 0;
        const uint64_t bps = ds4_gpu_pcie_peak_bps(t);
        /* Bytes to time at the measured link rate. The transfers overlap
         * compute, so these are link-time equivalents; subtracting them from
         * the device time leaves a floor on kernel compute. */
        if (bps != 0) {
            weight_ms += (double)wb / (double)bps * 1000.0;
            act_ms    += (double)ab / (double)bps * 1000.0;
        }
    }

    const double per_token = (now - g_tok_t0) * 1000.0 / (double)tokens;
    const double tk = (double)tokens;
#define PH_DELTA(field)                                                     \
    ((ph1.field >= g_tok_ph0.field)                                         \
        ? (double)(ph1.field - g_tok_ph0.field) / 1e6 / tk : 0.0)
    /* Every term is measured elapsed time, so the parts sum to the total.
     * device_wait is the CPU's blocked-on-device time; host is the remainder
     * (graph encode, launches, sampling, detokenize). */
    double device_wait = PH_DELTA(device_wait_ns);
    double d_upload    = PH_DELTA(upload_wait_ns);
    double d_readback  = PH_DELTA(readback_ns);
    double h_read      = PH_DELTA(host_read_ns);
    double p_sync      = PH_DELTA(boundary_wait_ns);
#undef PH_DELTA
    if (device_wait > per_token) device_wait = per_token;
    if (device_wait < 0.0) device_wait = 0.0;
    double host = per_token - device_wait;
    if (host < 0.0) host = 0.0;
    /* Split the device time into upload, readback, the stage profiler's own
     * boundaries and the rest of the syncs. */
    if (d_upload > device_wait) d_upload = device_wait;
    if (d_readback > device_wait - d_upload) d_readback = device_wait - d_upload;
    if (p_sync > device_wait - d_upload - d_readback)
        p_sync = device_wait - d_upload - d_readback;
    double d_sync = device_wait - d_upload - d_readback - p_sync;
    if (d_sync < 0.0) d_sync = 0.0;
    /* Split the host time into the expert read/staging wait and the rest. */
    if (h_read > host) h_read = host;
    if (h_read < 0.0) h_read = 0.0;

    LOCK();
    stat_add(&g_timing.per_token_ms, per_token);
    stat_add(&g_timing.host_ms, host);
    stat_add(&g_timing.host_read_ms, h_read);
    stat_add(&g_timing.device_wait_ms, device_wait);
    stat_add(&g_timing.device_upload_ms, d_upload);
    stat_add(&g_timing.device_readback_ms, d_readback);
    stat_add(&g_timing.device_sync_ms, d_sync);
    /* The profiler's own bookkeeping, measured where it happens. It is part of
     * host time, so this is a slice of the total, not an extra term. */
    stat_add(&g_timing.profiler_ms, (double)self_ns / 1e6 / tk);
    stat_add(&g_timing.profiler_sync_ms, p_sync);
    stat_add(&g_timing.weight_transfer_ms, weight_ms);
    stat_add(&g_timing.activation_transfer_ms, act_ms);
    stat_add(&g_timing.tokens_per_s, per_token > 0.0 ? 1000.0 / per_token : 0.0);
    g_timing.tokens += tokens;
    UNLOCK();
}

void ds4_profiler_note_prefill(double ms, uint64_t tokens, uint32_t chunks) {
    if (tokens == 0) return;
    LOCK();
    stat_add(&g_timing.prefill_ms, ms);
    /* A clean chunk count: wall averages of prefill_ms stay per-chunk, table
     * denominators read prefill_chunks instead of hijacking prefill_ms.n. */
    g_timing.prefill_chunks += chunks ? chunks : 1u;
    stat_add(&g_timing.prefill_tokens_per_s,
             ms > 0.0 ? (double)tokens * 1000.0 / ms : 0.0);
    g_timing.prefill_tokens += tokens;
    UNLOCK();
}

void ds4_profiler_timing_snapshot(ds4_profiler_timing *out) {
    if (!out) return;
    LOCK();
    *out = g_timing;
    UNLOCK();
}

/* ---- views / JSONL ------------------------------------------------------- */

static int stage_key_copy(int id, char *out, size_t cap) {
    int ok = 0;
    LOCK();
    if (id >= 0 && id < g_stage_n) {
        snprintf(out, cap, "%s", g_stages[id].key);
        ok = 1;
    }
    UNLOCK();
    return ok;
}

int ds4_profiler_view(ds4_prof_view *out) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    stats_snapshot_cached(&out->stats);
    sys_sample sys;
    sys_sample_now(&sys);
    out->ssd_read_bytes = 0;
    ds4_gpu_machine m;
    memset(&m, 0, sizeof(m));
    ds4_gpu_machine_snapshot(&m);
    out->ssd_read_bytes = m.ssd_read_bytes;
    out->host_ram_used = sys.ram_used;
    out->host_ram_avail = sys.ram_avail;
    out->proc_cpu_ns = sys.proc_cpu_ns;
    dev_sample devs;
    memset(&devs, 0, sizeof(devs));
    dev_state_sample(devs.dev, &devs.dev_n);
    out->dev_n = devs.dev_n;
    for (int i = 0; i < devs.dev_n; i++) out->dev[i] = devs.dev[i];

    LOCK();
    out->timing = g_timing;
    out->host = g_host;
    out->n_stages = g_stage_n;
    for (int i = 0; i < g_stage_n; i++) {
        const stage_slot *s = &g_stages[i];
        ds4_prof_stage_view *v = &out->stages[i];
        snprintf(v->key, sizeof(v->key), "%s", s->key);
        snprintf(v->label, sizeof(v->label), "%s", s->label);
        snprintf(v->part, sizeof(v->part), "%s", s->part);
        snprintf(v->name, sizeof(v->name), "%s", s->name);
        snprintf(v->category, sizeof(v->category), "%s", s->category);
        snprintf(v->hint, sizeof(v->hint), "%s", s->hint);
        v->total_ms = s->total_ms;
        v->encode_ms = s->encode_ms;
        v->wait_ms = s->wait_ms;
        v->calls = s->count;
        v->bytes = s->bytes;
        for (int k = 0; k < DS4_PREC_KIND_MAX; k++) {
            v->kind[k].total_ms = (double)s->k_total_ns[k] / 1e6;
            v->kind[k].encode_ms = (double)s->k_encode_ns[k] / 1e6;
            v->kind[k].wait_ms = (double)s->k_wait_ns[k] / 1e6;
            v->kind[k].calls = s->k_count[k];
            v->kind[k].bytes = s->k_bytes[k];
        }
    }
    UNLOCK();
    out->n_records = ds4_profiler_record_list(out->records, DS4_PROF_REC_RING);
    return out->n_stages;
}

static FILE *trace_file(void) {
    static FILE *fp;
    static int opened;
    if (!opened) {
        opened = 1;
        const char *p = getenv("DS4_PROFILE_TRACE");
        if (p && p[0]) {
            if (p[0] == '1' && p[1] == '\0') p = "ds4-trace.jsonl";
            fp = fopen(p, "a");
        }
    }
    return fp;
}

/* One self-contained JSON object per decoded token or prefilled chunk. This is
 * deliberately the full record: stages (total/encode/wait), ordered events,
 * expert uses, all-device state at both ends, and byte/CPU deltas. */
static void trace_write_record(const ds4_prof_record *rec) {
    FILE *fp = trace_file();
    if (!fp || !rec) return;
    ds4_prof_event *ev = rec->event_n
        ? malloc((size_t)rec->event_n * sizeof(*ev)) : NULL;
    ds4_prof_expert_trace *ex = rec->expert_n
        ? malloc((size_t)rec->expert_n * sizeof(*ex)) : NULL;
    const int evn = ev ? ds4_profiler_record_events(rec->seq, ev, (int)rec->event_n) : 0;
    const int exn = ex ? ds4_profiler_record_experts(rec->seq, ex, (int)rec->expert_n) : 0;

    fprintf(fp, "{\"seq\":%llu,\"kind\":\"%s\",\"token\":%u,\"pos\":%d,"
                "\"tokens\":%u,\"ms\":%.4f,\"text\":\"%s\","
                "\"start_ns\":%llu,\"end_ns\":%llu,"
                "\"ssd_read_bytes\":%llu,\"host_ram_used\":%llu,"
                "\"host_ram_avail\":%llu,\"proc_cpu_ms\":%.3f,"
                "\"sys_cpu_pct\":%.2f,"
                "\"stages\":[",
            (unsigned long long)rec->seq,
            ds4_profiler_record_kind_name(rec->kind), rec->token, rec->pos,
            rec->n_tokens, rec->ms, rec->text,
            (unsigned long long)rec->start_ns,
            (unsigned long long)rec->end_ns,
            (unsigned long long)rec->ssd_read_bytes,
            (unsigned long long)rec->host_ram_used,
            (unsigned long long)rec->host_ram_avail,
            (double)rec->proc_cpu_ns / 1e6,
            rec->sys_cpu_total_ns
                ? 100.0 * (double)rec->sys_cpu_busy_ns / (double)rec->sys_cpu_total_ns
                : 0.0);
    for (uint32_t i = 0; i < rec->stage_n; i++) {
        char key[48] = {0};
        stage_key_copy(rec->stages[i].id, key, sizeof(key));
        fprintf(fp, "%s{\"id\":%u,\"key\":\"%s\",\"total_ms\":%.4f,"
                    "\"encode_ms\":%.4f,\"wait_ms\":%.4f,\"calls\":%llu,"
                    "\"bytes\":%llu}",
                i ? "," : "", (unsigned)rec->stages[i].id, key,
                (double)rec->stages[i].total_ns / 1e6,
                (double)rec->stages[i].encode_ns / 1e6,
                (double)rec->stages[i].wait_ns / 1e6,
                (unsigned long long)rec->stages[i].count,
                (unsigned long long)rec->stages[i].bytes);
    }
    fprintf(fp, "],\"events\":[");
    for (int i = 0; i < evn; i++) {
        char skey[48] = {0};
        if (ev[i].kind == DS4_PEV_STAGE)
            stage_key_copy(ev[i].stage, skey, sizeof(skey));
        fprintf(fp, "%s{\"us\":%u,\"ns\":%u,\"k\":\"%s\",\"stage\":\"%s\","
                    "\"layer\":%u,\"expert\":%u,\"dev\":%u,\"bytes\":%u}",
                i ? "," : "", ev[i].t_us, ev[i].dur_ns,
                ds4_profiler_event_kind(ev[i].kind), skey,
                (unsigned)ev[i].layer, (unsigned)ev[i].expert,
                (unsigned)ev[i].device, ev[i].bytes);
    }
    fprintf(fp, "],\"experts\":[");
    for (int i = 0; i < exn; i++) {
        fprintf(fp, "%s[%u,%u,%u,%u,%u,%u]", i ? "," : "",
                (unsigned)ex[i].layer, (unsigned)ex[i].expert,
                (unsigned)ex[i].source, (unsigned)ex[i].src_gpu,
                (unsigned)ex[i].dest_gpu, ex[i].bytes);
    }
    fprintf(fp, "],\"devices\":[");
    for (uint32_t i = 0; i < rec->dev_n; i++) {
        fprintf(fp, "%s{\"dev\":%d,\"util_start\":%u,\"util_end\":%u,"
                    "\"mem_start\":%llu,\"mem_end\":%llu,\"mem_total\":%llu}",
                i ? "," : "", rec->dev[i].device, rec->dev[i].util_start,
                rec->dev[i].util_end,
                (unsigned long long)rec->dev[i].mem_start,
                (unsigned long long)rec->dev[i].mem_end,
                (unsigned long long)rec->dev[i].mem_total);
    }
    fprintf(fp, "],\"tiers\":[");
    for (int t = 0; t < DS4_PROF_MACHINE_TIERS; t++) {
        if (rec->tier_weight_bytes[t] == 0 && rec->tier_activation_bytes[t] == 0 &&
            rec->tier_tx_bytes[t] == 0 && rec->tier_rx_bytes[t] == 0) continue;
        fprintf(fp, "%s{\"tier\":%d,\"weight_bytes\":%llu,"
                    "\"activation_bytes\":%llu,\"tx_bytes\":%llu,\"rx_bytes\":%llu}",
                t ? "," : "", t,
                (unsigned long long)rec->tier_weight_bytes[t],
                (unsigned long long)rec->tier_activation_bytes[t],
                (unsigned long long)rec->tier_tx_bytes[t],
                (unsigned long long)rec->tier_rx_bytes[t]);
    }
    fprintf(fp, "]}\n");
    fflush(fp);
    free(ev);
    free(ex);
}

/* ---- JSON ---------------------------------------------------------------- */

typedef struct {
    char  *buf;
    size_t cap;
    size_t n;
} jbuf;

static void jraw(jbuf *j, const char *s) {
    const size_t len = strlen(s);
    if (j->n + len >= j->cap) {
        if (j->n < j->cap) {   /* keep the buffer a valid C string */
            const size_t room = j->cap - 1u - j->n;
            memcpy(j->buf + j->n, s, room);
            j->n = j->cap - 1u;
        }
        return;
    }
    memcpy(j->buf + j->n, s, len);
    j->n += len;
}

static void jfmt(jbuf *j, const char *fmt, ...) {
    if (j->n + 1u >= j->cap) return;
    va_list ap;
    va_start(ap, fmt);
    const int w = vsnprintf(j->buf + j->n, j->cap - j->n, fmt, ap);
    va_end(ap);
    if (w < 0) return;
    if ((size_t)w >= j->cap - j->n) j->n = j->cap - 1u;
    else j->n += (size_t)w;
}

/* Terminate a jbuf and return its length. jraw does not NUL-terminate, so
 * every dump that can end with a literal has to close the string itself. */
static size_t jdone(jbuf *j) {
    if (j->cap) j->buf[j->n < j->cap ? j->n : j->cap - 1u] = '\0';
    return j->n;
}

#define DUMP_TRUNC "\n[truncated: buffer too small]\n"

static const char *dump_src_name(unsigned src) {
    switch (src) {
    case DS4_PTRACE_SRC_POOL:  return "gpu-pool";
    case DS4_PTRACE_SRC_ARENA: return "host-arena";
    case DS4_PTRACE_SRC_SSD:   return "ssd";
    case DS4_PTRACE_SRC_CPU:   return "cpu";
    default:                   return "unknown";
    }
}

void ds4_profiler_format_bytes(char *out, size_t cap, uint64_t bytes) {
    if (!out || cap == 0) return;
    /* Two binary units only: GiB for device-scale numbers, MiB for
     * everything below. KB/MB decimal units invited confusion with the
     * GiB figures the engine allocates and with NVML's mixture of both. */
    const double gib = 1073741824.0;
    const double mib = 1048576.0;
    const int giga = (double)bytes >= gib;
    const double v = (double)bytes / (giga ? gib : mib);
    char frac[32];
    snprintf(frac, sizeof(frac), "%.3f", v);
    char *dot = strchr(frac, '.');
    if (dot) {
        char *e = frac + strlen(frac) - 1;
        while (e > dot && *e == '0') *e-- = '\0';
        if (e == dot) *e = '\0';
    }
    snprintf(out, cap, "%s %s", frac, giga ? "GiB" : "MiB");
}

static void dump_stage_meta(int id, char *key, size_t kcap,
                            char *label, size_t lcap,
                            char *cat, size_t ccap) {
    if (key && kcap) key[0] = '\0';
    if (label && lcap) label[0] = '\0';
    if (cat && ccap) cat[0] = '\0';
    LOCK();
    if (id >= 0 && id < g_stage_n) {
        if (key && kcap) snprintf(key, kcap, "%s", g_stages[id].key);
        if (label && lcap) snprintf(label, lcap, "%s", g_stages[id].label);
        if (cat && ccap) snprintf(cat, ccap, "%s", g_stages[id].category);
    }
    UNLOCK();
    if (label && lcap && !label[0]) snprintf(label, lcap, "stage %d", id);
    if (key && kcap && !key[0]) snprintf(key, kcap, "stage/%d", id);
}

/* Record text is sanitised when it is captured, but a dump may be piped into
 * a terminal or a prompt, so keep control bytes out of it anyway. */
static void dump_qtext(jbuf *o, const char *s) {
    jraw(o, "\"");
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        if (*p == '"' || *p == '\\') { char b[3] = { '\\', (char)*p, 0 }; jraw(o, b); }
        else if (*p < 0x20 || *p == 0x7f) jraw(o, " ");
        else { char b[2] = { (char)*p, 0 }; jraw(o, b); }
    }
    jraw(o, "\"");
}

static int rec_stage_cmp(const void *a, const void *b) {
    const ds4_prof_stage_use *x = *(const ds4_prof_stage_use *const *)a;
    const ds4_prof_stage_use *y = *(const ds4_prof_stage_use *const *)b;
    if (x->total_ns != y->total_ns) return x->total_ns < y->total_ns ? 1 : -1;
    return x->id < y->id ? -1 : x->id > y->id;
}

/* Wall time minus the sum of the measured stages: the part of the token the
 * boundaries did not cover. Negative rounding is clamped to zero. */
static double rec_explained_ms(const ds4_prof_record *r, double *unexplained_ms) {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < r->stage_n; i++) sum += r->stages[i].total_ns;
    const double ms = (double)sum / 1e6;
    if (unexplained_ms) {
        const double gap = r->ms - ms;
        *unexplained_ms = gap > 0.0 ? gap : 0.0;
    }
    return ms;
}

static void dump_expert_counts(const ds4_prof_expert_trace *x, int n,
                               uint64_t *pool, uint64_t *arena,
                               uint64_t *ssd, uint64_t *cpu) {
    uint64_t p = 0, a = 0, s = 0, c = 0;
    for (int i = 0; i < n; i++) {
        switch (x[i].source) {
        case DS4_PTRACE_SRC_POOL:  p++; break;
        case DS4_PTRACE_SRC_ARENA: a++; break;
        case DS4_PTRACE_SRC_SSD:   s++; break;
        default:                   c++; break;
        }
    }
    if (pool) *pool = p;
    if (arena) *arena = a;
    if (ssd) *ssd = s;
    if (cpu) *cpu = c;
}

size_t ds4_profiler_record_dump(uint64_t seq, char *buf, size_t buflen) {
    if (!buf || buflen == 0) return 0;
    buf[0] = '\0';
    ds4_prof_record r;
    if (!ds4_profiler_record_get(seq, &r)) {
        return (size_t)snprintf(buf, buflen, "no profiler record with seq %llu\n",
                                (unsigned long long)seq);
    }
    const int max_ev = 16384, max_x = 8192;
    ds4_prof_event *ev = malloc((size_t)max_ev * sizeof(*ev));
    ds4_prof_expert_trace *xs = malloc((size_t)max_x * sizeof(*xs));
    const int n_ev = ev ? ds4_profiler_record_events(seq, ev, max_ev) : 0;
    const int n_x = xs ? ds4_profiler_record_experts(seq, xs, max_x) : 0;

    jbuf o = { buf, buflen, 0 };
    char b1[32], b2[32], kb[48], lb[64], cb[24];
    double unexplained = 0.0;
    const double expl = rec_explained_ms(&r, &unexplained);
    const double units = r.n_tokens ? (double)r.n_tokens : 1.0;

    /* A chunk record has no token of its own and no piece text; naming one would
     * print the sentinel and an empty string. */
    if (r.kind == DS4_PREC_PREFILL_CHUNK) {
        jfmt(&o, "record %llu  %s  %.3f ms  %.3f ms/unit  %u units  pos %d\n",
             (unsigned long long)r.seq, ds4_profiler_record_kind_name(r.kind),
             r.ms, r.ms / units, r.n_tokens, r.pos);
    } else {
        jfmt(&o, "record %llu  %s  %.3f ms  %.3f ms/unit  %u unit%s  pos %d  token %u\n",
             (unsigned long long)r.seq, ds4_profiler_record_kind_name(r.kind),
             r.ms, r.ms / units, r.n_tokens, r.n_tokens == 1 ? "" : "s", r.pos,
             r.token);
        jraw(&o, "  text ");
        dump_qtext(&o, r.text);
        jraw(&o, "\n");
    }
    /* Stage totals are per-device wall clock, and decode splits work across the
     * GPUs, so overlapping stages can sum past the record: report the ratio
     * plainly instead of pretending the excess is unexplained time. */
    const double expl_pct = r.ms > 0.0 ? 100.0 * expl / r.ms : 0.0;
    jfmt(&o, "  stage time %.3f ms over a %.3f ms record (%.1f%%), %.3f ms unattributed\n",
         expl, r.ms, expl_pct, unexplained);
    if (expl_pct > 100.5 && r.stage_n > 0) {
        jraw(&o, "  (over 100% because stages on different devices overlap)\n");
    }
    {
        uint64_t p, a, s, c;
        dump_expert_counts(xs, n_x, &p, &a, &s, &c);
        /* The per-record buffers are capped, so say when the counts describe a
         * prefix: a prefill chunk routes far more experts than fit. */
        jfmt(&o, "  experts %d%s%u: gpu-pool %llu, host-arena %llu, ssd %llu, cpu %llu\n",
             n_x, n_x < (int)r.expert_n ? " of " : "", r.expert_n,
             (unsigned long long)p, (unsigned long long)a,
             (unsigned long long)s, (unsigned long long)c);
    }
    ds4_profiler_format_bytes(b1, sizeof(b1), r.ssd_read_bytes);
    ds4_profiler_format_bytes(b2, sizeof(b2), r.host_ram_used);
    jfmt(&o, "  ssd read %s  host ram %s  events %u%s%u\n", b1, b2, n_ev,
         n_ev < (int)r.event_n ? " of " : "", r.event_n);
    if (n_ev < (int)r.event_n)
        jraw(&o, "  (the event ring holds only the newest history; the rest of "
                  "this record's events were overwritten)\n");
    jfmt(&o, "  cpu %.1f%% of a core over the record (process), %.1f%% machine busy\n",
         r.end_ns > r.start_ns
             ? 100.0 * (double)r.proc_cpu_ns / (double)(r.end_ns - r.start_ns) : 0.0,
         r.sys_cpu_total_ns
             ? 100.0 * (double)r.sys_cpu_busy_ns / (double)r.sys_cpu_total_ns : 0.0);
    for (uint32_t i = 0; i < r.dev_n; i++) {
        const ds4_prof_rec_dev *d = &r.dev[i];
        char m0[32], m1[32];
        ds4_profiler_format_bytes(m0, sizeof(m0), d->mem_start);
        ds4_profiler_format_bytes(m1, sizeof(m1), d->mem_end);
        jfmt(&o, "  device %d  util %u%% -> %u%%  vram %s -> %s\n",
             d->device, d->util_start, d->util_end, m0, m1);
    }

    /* Stages, largest first: the order the eye wants, not the order they ran. */
    const ds4_prof_stage_use *sorted[DS4_PROF_REC_MAX_STAGES];
    const uint32_t ns = r.stage_n < DS4_PROF_REC_MAX_STAGES
        ? r.stage_n : DS4_PROF_REC_MAX_STAGES;
    for (uint32_t i = 0; i < ns; i++) sorted[i] = &r.stages[i];
    qsort(sorted, ns, sizeof(sorted[0]), rec_stage_cmp);
    jraw(&o, "  stages (largest first):\n");
    jraw(&o, "      total_ms    launch_ms     wait_ms   calls        bytes  share  category     key\n");
    const uint64_t sum_ns = (uint64_t)(expl * 1e6);
    for (uint32_t i = 0; i < ns; i++) {
        const ds4_prof_stage_use *u = sorted[i];
        dump_stage_meta(u->id, kb, sizeof(kb), lb, sizeof(lb), cb, sizeof(cb));
        ds4_profiler_format_bytes(b1, sizeof(b1), u->bytes);
        jfmt(&o, "  %11.4f  %11.4f  %11.4f  %6llu  %11s  %5.1f%%  %-11s  %s\n",
             (double)u->total_ns / 1e6, (double)u->encode_ns / 1e6,
             (double)u->wait_ns / 1e6, (unsigned long long)u->count, b1,
             sum_ns ? 100.0 * (double)u->total_ns / (double)sum_ns : 0.0, cb, kb);
    }

    /* Expert uses: grouped per layer so the routing of the record is readable
     * at a glance, and in selection order inside a layer. */
    if (n_x > 0) {
        /* One decode token routes ~6 experts per layer, a prefill chunk routes
         * hundreds; listing all of the latter would bury the routing shape, so
         * a run is shown up to the cap and its remainder is counted. */
        const int per_layer_cap = 12;
        jraw(&o, "  expert uses (layer: expert/source/src_gpu->dest_gpu):\n");
        int line = 0;
        for (int i = 0; i < n_x; ) {
            const uint16_t layer = xs[i].layer;
            int end = i;
            while (end < n_x && xs[end].layer == layer) end++;
            const int run = end - i;
            const int shown = run > per_layer_cap ? per_layer_cap : run;
            jfmt(&o, "%s    L%-3u:", line ? "\n" : "", layer);
            line++;
            for (int k = 0; k < shown; k++) {
                const ds4_prof_expert_trace *x = &xs[i + k];
                char sg[8], dg[8];
                if (x->src_gpu == 0xff) snprintf(sg, sizeof(sg), "host");
                else snprintf(sg, sizeof(sg), "g%u", x->src_gpu);
                if (x->dest_gpu == 0xff) snprintf(dg, sizeof(dg), "-");
                else snprintf(dg, sizeof(dg), "g%u", x->dest_gpu);
                jfmt(&o, " %u/%s/%s>%s", x->expert, dump_src_name(x->source), sg, dg);
            }
            if (run > shown) jfmt(&o, " +%d more", run - shown);
            i = end;
        }
        jraw(&o, "\n");
    }

    /* Events, in order: what happened between the boundaries. */
    if (n_ev > 0) {
        jraw(&o, "  events (t_us=end, kind, layer, expert, device, bytes, dur_us,"
                  " stage, launch_us):\n");
        for (int i = 0; i < n_ev; i++) {
            const ds4_prof_event *e = &ev[i];
            /* A stage row is one window with two owners: the CPU launch and
             * the body it waits for. Printing both is what lets a reader (or
             * the timeline) place them without guessing. */
            char stage[48] = "", cat[16] = "";
            if (e->kind == DS4_PEV_STAGE)
                dump_stage_meta(e->stage, stage, sizeof(stage), NULL, 0,
                                cat, sizeof(cat));
            jfmt(&o, "  %9u  %-14s L%-3u e%-4u d%-2u %10u %8.1f  %-24s %8.1f\n",
                 e->t_us, ds4_profiler_event_kind(e->kind), e->layer, e->expert,
                 e->device, e->bytes, (double)e->dur_ns / 1000.0, stage,
                 (double)e->enc_ns / 1000.0);
        }
    }
    free(ev);
    free(xs);
    const int cut = o.n + sizeof(DUMP_TRUNC) > o.cap;
    if (cut && o.cap > sizeof(DUMP_TRUNC)) {
        const size_t at = o.cap - sizeof(DUMP_TRUNC);
        memcpy(buf + at, DUMP_TRUNC, sizeof(DUMP_TRUNC) - 1u);
        o.n = o.cap - 1u;
    }
    return jdone(&o);
}

/* Newest-first list of live records, optionally filtered by kind. `kind` is a
 * DS4_PREC_* value, or -1 for every kind. */
size_t ds4_profiler_records_dump(char *buf, size_t buflen, int kind, int limit) {
    if (!buf || buflen == 0) return 0;
    buf[0] = '\0';
    ds4_prof_record_meta metas[DS4_PROF_REC_RING];
    const int n = ds4_profiler_record_list(metas, DS4_PROF_REC_RING);
    jbuf o = { buf, buflen, 0 };
    int shown = 0;
    for (int i = n - 1; i >= 0; i--) {
        if (kind >= 0 && (int)metas[i].kind != kind) continue;
        if (limit > 0 && shown >= limit) break;
        if (shown == 0) {
            jraw(&o, "   seq  kind              pos   units       ms  hot stage\n");
        }
        char lb[64], kb[48], cb[24];
        dump_stage_meta(metas[i].hot_stage, kb, sizeof(kb), lb, sizeof(lb),
                        cb, sizeof(cb));
        jfmt(&o, "  %4llu  %-14s %6d  %5u  %8.3f  %s\n",
             (unsigned long long)metas[i].seq,
             ds4_profiler_record_kind_name(metas[i].kind), metas[i].pos,
             metas[i].n_tokens, metas[i].ms, lb);
        shown++;
    }
    if (shown == 0) jraw(&o, "no profiler records match\n");
    else jfmt(&o, "%d record%s shown\n", shown, shown == 1 ? "" : "s");
    return jdone(&o);
}

/* ---- full report ---------------------------------------------------------
 * Everything the profiler knows, in the order it is read: how fast, where the
 * time went (split by record kind, never merged), what the expert tiers hold,
 * then the newest records and their full detail. This is the artifact a run
 * leaves behind (--profile-dump), so a reader never has to assemble the picture
 * from several probes.
 */
static void report_stage_table(jbuf *o, const ds4_prof_view *v, int kind,
                               double units, const char *unit_name) {
    /* The header shows the per-unit total; shares still compare against the
     * all-token aggregate, so they sum to 100% over the unit set. */
    double sum = 0.0;
    for (int i = 0; i < v->n_stages; i++) sum += v->stages[i].kind[kind].total_ms;
    const double total = units > 0.0 ? sum / units : sum;
    jfmt(o, "\nstages on %s (ms/%s, share of the %s total of %.2f ms):\n",
         ds4_profiler_record_kind_name(kind), unit_name, unit_name, total);
    jraw(o, "   ms/unit   launch     wait   shares  calls/unit        bytes  category     key\n");
    const double u = units > 0.0 ? units : 1.0;
    /* Selection sort by kind total, descending: the list is bounded (160) and
     * rebuilding it in place would need a second copy of every stage row. */
    char done[DS4_PROF_MAX_STAGES];
    memset(done, 0, sizeof(done));
    for (int n = 0; n < v->n_stages; n++) {
        int best = -1;
        for (int i = 0; i < v->n_stages; i++) {
            if (done[i] || v->stages[i].kind[kind].calls == 0) continue;
            if (best < 0 ||
                v->stages[i].kind[kind].total_ms > v->stages[best].kind[kind].total_ms) {
                best = i;
            }
        }
        if (best < 0) break;
        done[best] = 1;
        const ds4_prof_stage_view *s = &v->stages[best];
        const ds4_prof_stage_kind *k = &s->kind[kind];
        char b1[32];
        /* Per-unit bytes, like the ms and calls columns: the stage sums span
         * every recorded unit, so the raw total would read like a per-token
         * payload tens of GiB wide. */
        ds4_profiler_format_bytes(b1, sizeof(b1),
            u >= 1.0 ? (uint64_t)((double)k->bytes / u) : k->bytes);
        jfmt(o, "  %8.3f  %7.3f  %7.3f  %5.1f%%  %10.2f  %11s  %-11s  %s\n",
             k->total_ms / u, k->encode_ms / u, k->wait_ms / u,
             sum > 0.0 ? 100.0 * k->total_ms / sum : 0.0,
             (double)k->calls / u, b1, s->category, s->key);
    }
}

size_t ds4_profiler_report(char *buf, size_t buflen, int kind, int limit) {
    if (!buf || buflen == 0) return 0;
    buf[0] = '\0';
    ds4_prof_view v;
    memset(&v, 0, sizeof(v));
    (void)ds4_profiler_view(&v);
    const ds4_profiler_timing *t = &v.timing;
    jbuf o = { buf, buflen, 0 };

    jraw(&o, "ds4 profiler report\n");
    const double dtok = (double)t->tokens;
    const double ptok = (double)t->prefill_tokens;
    jfmt(&o, "  decode   %.2f t/s  %.2f ms/token  (%llu tokens)\n",
         ds4_prof_avg(&t->tokens_per_s),
         dtok > 0.0 ? t->per_token_ms.sum / dtok : 0.0,
         (unsigned long long)t->tokens);
    jfmt(&o, "  prefill  %.2f t/s  %.2f ms/token  (%llu tokens in %llu chunks)\n",
         ds4_prof_avg(&t->prefill_tokens_per_s),
         ptok > 0.0 ? t->prefill_ms.sum / ptok : 0.0,
         (unsigned long long)t->prefill_tokens,
         (unsigned long long)(t->prefill_chunks ? t->prefill_chunks
                                                : t->prefill_ms.n));
    /* The token total is split into CPU-driven and device-blocked parts; the
     * remainder is the gap the measured steps do not cover. */
    const double pt = dtok > 0.0 ? t->per_token_ms.sum / dtok : 0.0;
    const double hm = dtok > 0.0 ? t->host_ms.sum / dtok : 0.0;
    const double dw = dtok > 0.0 ? t->device_wait_ms.sum / dtok : 0.0;
    jfmt(&o, "  token split: host %.2f ms (%.1f%%), device wait %.2f ms (%.1f%%), "
             "other %.2f ms\n",
         hm, pt > 0.0 ? 100.0 * hm / pt : 0.0,
         dw, pt > 0.0 ? 100.0 * dw / pt : 0.0,
         pt - hm - dw > 0.0 ? pt - hm - dw : 0.0);
    /* The profiler's own slice of the host time, printed apart from the work it
     * measures: a 60 ms stage sum means something different when 5 ms of it is
     * the recording. */
    if (t->profiler_ms.n) {
        const double pf = dtok > 0.0 ? t->profiler_ms.sum / dtok : 0.0;
        jfmt(&o, "  profiler overhead: %.3f ms/token (%.1f%% of the host time)\n",
             pf, hm > 0.0 ? 100.0 * pf / hm : 0.0);
    }
    /* Stage capture ends the command stream at every boundary, so it serialises
     * the pipeline. Its share of the token is the price of the per-stage table,
     * and it is a different quantity from the recording cost above. */
    if (t->profiler_sync_ms.n) {
        const double ps = dtok > 0.0 ? t->profiler_sync_ms.sum / dtok : 0.0;
        jfmt(&o, "  stage capture: %.2f ms/token in device syncs (%.1f%% of the "
                 "token); profile %s, so lower it (TUI: p) for raw speed\n",
             ps, pt > 0.0 ? 100.0 * ps / pt : 0.0,
             ds4_profiler_profile_name(ds4_profiler_get_profile()));
    }
    for (int d = 0; d < v.dev_n; d++) {
        const ds4_prof_dev_state *s = &v.dev[d];
        char m0[32], m1[32];
        ds4_profiler_format_bytes(m0, sizeof(m0), s->mem_used);
        ds4_profiler_format_bytes(m1, sizeof(m1), s->mem_total);
        jfmt(&o, "  device %d  %-24s util %u%%  vram %s of %s\n",
             s->device, s->name, s->util_pct, m0, m1);
    }
    if (v.stats.host_arena_capacity_bytes) {
        char c0[32], c1[32], c2[32];
        ds4_profiler_format_bytes(c0, sizeof(c0), v.stats.host_arena_used_bytes);
        ds4_profiler_format_bytes(c1, sizeof(c1), v.stats.host_arena_capacity_bytes);
        ds4_profiler_format_bytes(c2, sizeof(c2), v.stats.host_expert_bytes);
        const uint64_t look = v.stats.host_arena_hits + v.stats.host_arena_misses;
        /* Pinned memory cannot be reclaimed, so the pin is sized once and
         * filled lazily: "reserved" is the cudaMallocHost size, "filled" is
         * what admissions and the preload actually put in it. Printing used
         * "of" capacity read as a short allocation, so name both numbers. */
        jfmt(&o, "  pinned host arena: %s reserved, %s filled (%.1f%%), "
                 "%llu experts of %llu (%s each, %.1f%% of routed experts)\n",
             c1, c0,
             v.stats.host_arena_capacity_bytes
                 ? 100.0 * (double)v.stats.host_arena_used_bytes /
                       (double)v.stats.host_arena_capacity_bytes : 0.0,
             (unsigned long long)v.stats.host_arena_experts,
             (unsigned long long)v.host.total_experts, c2,
             v.host.total_experts
                 ? 100.0 * (double)v.stats.host_arena_experts /
                       (double)v.host.total_experts : 0.0);
        jfmt(&o, "  arena lookups: %llu hits (%.1f%%), %llu misses; "
                 "%llu admissions, %llu evictions, %llu fetches of evicted "
                 "experts; admission %s\n",
             (unsigned long long)v.stats.host_arena_hits,
             look ? 100.0 * (double)v.stats.host_arena_hits / (double)look : 0.0,
             (unsigned long long)v.stats.host_arena_misses,
             (unsigned long long)v.stats.host_arena_admissions,
             (unsigned long long)v.stats.host_arena_evictions,
             (unsigned long long)v.stats.host_arena_evicted_fetches,
             v.stats.host_arena_admission ? "on" : "off");
        /* Free slots are claimed by the very next misses the pool cannot serve,
         * so a wide gap means the preload could not spend the budget (a finite
         * hotlist) and is being finished from live reads. Say which, or the
         * unused rest of the pin reads as a fill that stopped. */
        const uint64_t free_bytes =
            v.stats.host_arena_capacity_bytes > v.stats.host_arena_used_bytes
                ? v.stats.host_arena_capacity_bytes - v.stats.host_arena_used_bytes
                : 0;
        ds4_profiler_format_bytes(c2, sizeof(c2), free_bytes);
        jfmt(&o, "  arena free slots: %llu experts (%s), %s\n",
             (unsigned long long)(free_bytes /
                 (v.stats.host_expert_bytes ? v.stats.host_expert_bytes : 1)),
             c2,
             free_bytes == 0 ? "the pin is full, so an admission now evicts"
             : v.stats.host_arena_admission
                 ? "claimed by the next misses the pool cannot serve"
                 : "admission is off, so they stay free");
    } else {
        jraw(&o, "  expert arena: not configured\n");
    }

    /* GPU expert-slot pools: one per tier, filled by the router. The tier table
     * is what shows the cascade: which card holds what, and whether admissions
     * came from repeat requests instead of first sightings. */
    {
        const ds4_profiler_pool_stats *ps = ds4_profiler_expert_pool();
        if (ps->valid) {
            char tot[32], byt[32];
            ds4_profiler_format_bytes(tot, sizeof(tot), ps->bytes);
            const double hit = ps->hit_lookups
                ? 100.0 * (double)ps->hit_hits / (double)ps->hit_lookups : 0.0;
            jfmt(&o, "  gpu expert pool: %u slots (%u used, %u free) across %d "
                     "tier(s), %s VRAM, admit x%u, idle %u tokens\n",
                 ps->slots_cap, ps->slots_used, ps->slots_free, ps->n_tiers,
                 tot, ps->admit_streak, ps->idle_tokens);
            /* Hit rate over distinct-expert requests only: a pass asks the
             * pool once per (layer, expert) it still needs, so this count is
             * far below the pick count and one hit can cover many picks.
             * Bank-owned picks are served before the pool is consulted. */
            jfmt(&o, "  pool cascade: hit rate %.1f%% of %llu distinct-expert"
                     " requests (deduplicated per pass — not a per-pick rate;"
                     " a hit can cover many picks), %llu admissions, %llu "
                     "evictions, %llu idle demotions, %llu deferred first "
                     "sightings\n",
                 hit,
                 (unsigned long long)ps->hit_hits,
                 (unsigned long long)ps->hit_lookups,
                 (unsigned long long)ps->admissions,
                 (unsigned long long)ps->evictions,
                 (unsigned long long)ps->idle_demotions,
                 (unsigned long long)ps->deferred_first_sightings);
            jfmt(&o, "  pool ladder: victims 3-idle %llu, 2-idle %llu, 1-idle "
                     "%llu, %llu refused admissions\n",
                 (unsigned long long)ps->evictions_idle3,
                 (unsigned long long)ps->evictions_idle2,
                 (unsigned long long)ps->evictions_idle1,
                 (unsigned long long)ps->ladder_refused);
            for (int t = 0; t < ps->n_tiers; t++) {
                ds4_profiler_format_bytes(byt, sizeof(byt), ps->tier_bytes[t]);
                jfmt(&o, "    tier %d dev %d: %u slots, %s\n",
                     t, ps->tier_device[t], ps->tier_slots[t], byt);
            }
        } else {
            jraw(&o, "  gpu expert pool: not configured (experts stream per "
                     "token)\n");
        }
    }

    /* Speculative cycles: reported apart from ordinary tokens so a decode-rate
     * change is attributable to acceptance and verify cost. */
    {
        const ds4_profiler_spec_stats *ss = ds4_profiler_speculation();
        if (ss->valid && ss->cycles != 0) {
            const double acc = ss->proposed
                ? 100.0 * (double)ss->accepted / (double)ss->proposed : 0.0;
            const double per_cycle = ss->cycles
                ? (double)(ss->accepted + ss->cycles) / (double)ss->cycles : 0.0;
            jfmt(&o, "  speculation: %s, draft width %u, %llu cycles, "
                     "%llu proposed, %llu accepted (%.2f%%), %.3f tokens/cycle\n",
                 ss->dspark ? "DSpark" : "MTP", ss->draft_width,
                 (unsigned long long)ss->cycles,
                 (unsigned long long)ss->proposed,
                 (unsigned long long)ss->accepted, acc, per_cycle);
            jfmt(&o, "  speculation time (ms): propose %.3f, verify %.3f "
                     "(upload %.3f, layer %.3f, head %.3f, read %.3f), "
                     "cycle %.3f, target %.3f, saved %.3f\n",
                 ss->propose_ms, ss->verify_ms, ss->verify_upload_ms,
                 ss->verify_layer_ms, ss->verify_head_ms, ss->verify_read_ms,
                 ss->cycle_ms, ss->target_ms, ss->saved_ms);
            jfmt(&o, "  speculation skips: %llu scheduler, %llu no-draft, "
                     "%llu no-room, %llu invalid\n",
                 (unsigned long long)ss->scheduler_skips,
                 (unsigned long long)ss->no_draft,
                 (unsigned long long)ss->no_room,
                 (unsigned long long)ss->invalid_draft);
        }
    }

    report_stage_table(&o, &v, DS4_PREC_DECODE_TOKEN, dtok, "token");
    report_stage_table(&o, &v, DS4_PREC_PREFILL_CHUNK,
                       (double)(t->prefill_chunks ? t->prefill_chunks
                                                  : t->prefill_ms.n),
                       "chunk");

    /* Expert-locality section: what a 15-20% resident expert set could absorb,
     * measured on the router stream, with the static/recency split that says
     * whether the resident set should track frequency or a token window. */
    if (ds4_profiler_locality_enabled()) {
        jraw(&o, "\nexpert locality (DS4_EXPERT_METRICS):\n");
        static const char *lok_name[DS4_LOK_KINDS] =
            { "decode", "prefill", "verify" };
        for (int k = 0; k < DS4_LOK_KINDS; k++) {
            ds4_prof_locality L;
            ds4_profiler_locality_stats(k, &L);
            if (L.selections == 0) {
                jfmt(&o, "  %s: no rows observed (path unused this run)\n",
                     lok_name[k]);
                continue;
            }
            jfmt(&o, "  %s: %llu rows, %llu picks, %d layers, %u/%u experts\n",
                 lok_name[k],
                 (unsigned long long)L.rows,
                 (unsigned long long)L.selections,
                 (int)L.layers,
                 (unsigned)L.n_used, (unsigned)L.n_expert);
            jraw(&o, "    reuse within trailing k rows (L(k)): share of a row's picks "
                     "that appeared in the previous k rows of the same layer");
            for (int i = 0; i < 5; i++) jfmt(&o, " k%d %.1f%%", i + 1, L.lk[i]);
            jraw(&o, "\n    distinct experts per k-row window (union):");
            for (int i = 0; i < 5; i++) jfmt(&o, " k%d %.1f", i + 1, L.union_k[i]);
            jraw(&o, "\n");
            jfmt(&o, "    pick partition (per pick): static top-N only %.1f%%, "
                     "recent window only %.1f%%, both %.1f%%, neither %.1f%%; "
                     "static hit rate = first + both\n",
                 L.pct_freq_only, L.pct_recent_only, L.pct_both, L.pct_neither);
            jfmt(&o, "    resident-set simulators at caps %u/%u (%.0f%%/%.0f%% "
                     "of pool): static-top %.1f%%, lru %.1f%%/%.1f%% "
                     "(admissions %.1f/%.1f per 100 picks)\n",
                 L.caps[0], L.caps[1],
                 100.0 * L.caps[0] / (L.n_expert ? L.n_expert : 1),
                 100.0 * L.caps[1] / (L.n_expert ? L.n_expert : 1),
                 L.hits_static, L.hits_lru[0], L.hits_lru[1],
                 L.admissions_lru[0], L.admissions_lru[1]);
        }
        jraw(&o, "    reading: static-only + both = what a static hotlist holds; "
                 "recent-only is what only a per-window resident set adds\n");
    }

    jraw(&o, "\nrecords:\n");
    {
        char *list = malloc(64u * 1024u);
        if (list) {
            const size_t n = ds4_profiler_records_dump(list, 64u * 1024u, kind,
                                                      limit);
            if (o.n + n < o.cap) { memcpy(buf + o.n, list, n); o.n += n; }
            free(list);
        }
    }
    /* Full detail of each listed record, newest first, as long as it fits. */
    ds4_prof_record_meta metas[DS4_PROF_REC_RING];
    const int n = ds4_profiler_record_list(metas, DS4_PROF_REC_RING);
    char *sub = malloc(DS4_PROF_DUMP_CAP);
    int shown = 0;
    for (int i = n - 1; sub && i >= 0; i--) {
        if (kind >= 0 && (int)metas[i].kind != kind) continue;
        if (limit > 0 && shown >= limit) break;
        const size_t sn = ds4_profiler_record_dump(metas[i].seq, sub,
                                                   DS4_PROF_DUMP_CAP);
        if (o.n + sn + 2u >= o.cap) {
            jraw(&o, "\n[report truncated: raise the buffer to see more records]\n");
            break;
        }
        jraw(&o, "\n");
        memcpy(buf + o.n, sub, sn);
        o.n += sn;
        jraw(&o, "\n");
        shown++;
    }
    free(sub);
    return jdone(&o);
}

/* =========================================================================
 * Expert locality metrics (DS4_EXPERT_METRICS=1)
 * =========================================================================
 * A pure function of the router readbacks plus small per-layer histories; it
 * never touches the live cache, so the simulators cannot influence what they
 * measure. On one selection stream it scores resident-set policies:
 *
 *   static  - adaptive top-N by select frequency so far (per layer): a pick
 *             hits when fewer than N experts were chosen more often before it
 *   lru[2]  - recency LRU of cap N (per layer): hit when the expert's clock
 *             entry is non-zero; admission replaces the oldest clock
 *
 * Plus raw reuse facts: L(k), the share of a row's picks also picked in the
 * trailing k rows of the same layer, and union(k), the distinct experts the
 * trailing k rows plus this row need resident at that layer (what a set
 * serving a k-row sentence span must cover). Each pick is finally tagged
 * freq-only / recent-only / both / neither: the direct read on whether
 * recency residency adds anything beyond a static hotlist.
 *
 * O(loop) is N_expert per admission (eviction scan) and 2x6 window scans per
 * row; a decode row costs a few microseconds, a 1024-row prefill chunk tens
 * of milliseconds of host time -- diagnostic switch, off by default.
 */

#define DS4_LOC_MAX_LAYER   96
#define DS4_LOC_MAX_EXPERT  384
#define DS4_LOC_MAX_USED    8
#define DS4_LOC_ROWS        128   /* trailing-row ring per layer per kind */
#define DS4_LOC_KMAX        5

typedef struct {
    uint32_t pos;
    uint8_t  n;
    uint8_t  ids[DS4_LOC_MAX_USED];
} ds4_loc_row;

typedef struct {
    uint32_t freq[DS4_LOC_MAX_EXPERT];
    uint16_t rank[DS4_LOC_MAX_EXPERT];   /* ids sorted by freq desc (tie: history) */
    uint16_t rpos[DS4_LOC_MAX_EXPERT];   /* rpos[e]: e's position in rank[] */
    uint32_t stamp[2][DS4_LOC_MAX_EXPERT];  /* LRU clocks, per cap */
    uint32_t resident[2];                /* non-zero stamps, maintained */
    ds4_loc_row rows[DS4_LOC_ROWS];
    uint32_t rows_head, rows_count, seq;
} ds4_loc_layer;

typedef struct {
    ds4_loc_layer layer[DS4_LOC_MAX_LAYER];
    uint64_t selections, rows;
    uint64_t batch_seen;                 /* all batch rows offered, sampled or not */    uint64_t lk_num[DS4_LOC_KMAX], lk_den[DS4_LOC_KMAX];
    uint64_t un_k[DS4_LOC_KMAX], win_rows[DS4_LOC_KMAX];
    uint64_t freq_only, recent_only, both, neither;
    uint64_t hits_static;
    uint64_t lru_hits[2], lru_adm[2];
    uint32_t caps[2];
    uint16_t n_expert, n_used;
    uint16_t layers;
} ds4_loc_kind;

static ds4_loc_kind g_loc[DS4_LOK_KINDS];
static int g_loc_on = -1;       /* -1 = unset: read env once */
static int g_loc_caps_parsed;   /* env caps parsed on first use */
static uint16_t g_loc_caps[2] = { 36, 51 };

int ds4_profiler_locality_enabled(void) {
    /* Caps: the CUDA tier-1 hotlist size (36 = 14% of 256) and the
     * 20%-of-pool figure the residency idea targets (51 of 256). Parsed once,
     * before any force path so tests get the same default knob. */
    if (!g_loc_caps_parsed) {
        g_loc_caps_parsed = 1;
        const char *c = getenv("DS4_EXPERT_METRICS_CAPS");
        if (c && c[0]) {
            int a = 0, b = 0;
            if (sscanf(c, "%d,%d", &a, &b) == 2 && a > 0 && b > 0) {
                g_loc_caps[0] = (uint16_t)a;
                g_loc_caps[1] = (uint16_t)b;
            }
        }
    }
    if (g_loc_on < 0) {
        const char *v = getenv("DS4_EXPERT_METRICS");
        g_loc_on = (v && v[0] && v[0] != '0') ? 1 : 0;
    }
    return g_loc_on;
}

void ds4_profiler_set_locality_enabled(int on) {
    g_loc_on = on ? 1 : 0;
}

void ds4_profiler_reset_locality(void) {
    LOCK();
    for (int k = 0; k < DS4_LOK_KINDS; k++) memset(&g_loc[k], 0, sizeof(g_loc[k]));
    UNLOCK();
}

/* The trailing k rows of this layer, newest first. Returns how many exist. */
static uint32_t loc_back(ds4_loc_layer *L, uint32_t k, ds4_loc_row *out) {
    if (k >= L->rows_count || k >= DS4_LOC_KMAX) return 0;
    *out = L->rows[(L->rows_head + DS4_LOC_ROWS - 1 - k) % DS4_LOC_ROWS];
    return 1;
}

static void loc_note_row(ds4_loc_kind *K, uint32_t pos, uint16_t layer,
                         uint32_t n_expert, uint32_t n_used,
                         const int32_t *ids) {
    if (layer >= DS4_LOC_MAX_LAYER) return;
    if (n_expert > DS4_LOC_MAX_EXPERT || n_used == 0 || n_used > DS4_LOC_MAX_USED) return;
    ds4_loc_layer *L = &K->layer[layer];
    if (K->caps[0] == 0) { K->caps[0] = g_loc_caps[0]; K->caps[1] = g_loc_caps[1]; }
    if (K->layers <= layer) K->layers = (uint16_t)(layer + 1);
    K->n_expert = (uint16_t)n_expert;
    K->n_used = (uint16_t)n_used;

    /* -- reuse + union over the trailing window (k = 1..5) ---------------- --
     * Slots are the unit of both: L(k) counts each pick of this row that
     * any trailing row also picked; union(k) counts the distinct experts the
     * window (trailing + this row) needs resident at this layer. */
    for (uint32_t k = 1; k <= DS4_LOC_KMAX; k++) {
        ds4_loc_row w[DS4_LOC_KMAX];
        uint32_t have = 0;
        for (uint32_t r = 0; r < k; r++) have += loc_back(L, r, &w[r]);
        if (have < k) continue;                      /* window not full yet */
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < n_used; i++) {
            int hit = 0;
            for (uint32_t r = 0; r < k && !hit; r++)
                for (uint32_t j = 0; j < w[r].n && !hit; j++)
                    hit = (w[r].ids[j] == ids[i]);
            cnt += (uint32_t)hit;   /* a slot reused counts once, not per row */
        }
        uint8_t u[DS4_LOC_MAX_EXPERT / 8 + 1];
        memset(u, 0, sizeof(u));
        for (uint32_t i = 0; i < n_used; i++) u[ids[i] >> 3] |= (uint8_t)(1u << (ids[i] & 7));
        for (uint32_t r = 0; r < k; r++)
            for (uint32_t j = 0; j < w[r].n; j++) u[w[r].ids[j] >> 3] |= (uint8_t)(1u << (w[r].ids[j] & 7));
        uint32_t sz = 0;   /* union: distinct experts across window + this row */
        for (uint32_t b = 0; b < (n_expert + 7) / 8; b++)
            for (uint32_t bit = 0; bit < 8 && (b << 3) + bit < n_expert; bit++)
                sz += (u[b] >> bit) & 1u;
        K->lk_num[k - 1] += cnt;
        K->lk_den[k - 1] += n_used;
        K->un_k[k - 1] += sz;
        K->win_rows[k - 1]++;
    }

    /* -- per-pick tags + simulators --------------------------------------- *
     * Hot per-pick cost is what makes or breaks a diagnostic on the readback
     * path, so the simulators are incremental:
     *  - static top-N: rank[] keeps experts in freq order (stable ties);
     *    the hit test is one array read at the cap boundary, and moving the
     *    incremented expert is a short swap chain (rpos is maintained), not
     *    a 256-expert scan.
     *  - LRU: a resident counter per cap replaces the residency scan;
     *    the eviction scan runs only on a real miss. */
    const uint32_t now = ++L->seq;
    if (now == 1) {   /* first row of this layer: rank starts identity */
        for (uint32_t x = 0; x < n_expert; x++) {
            L->rank[x] = (uint16_t)x;
            L->rpos[x] = (uint16_t)x;
        }
    }
    for (uint32_t i = 0; i < n_used; i++) {
        const uint32_t e = (uint32_t)ids[i];
        if (e >= n_expert) continue;
        int recent = 0;
        for (uint32_t r = 0; r < L->rows_count && r < DS4_LOC_KMAX && !recent; r++) {
            ds4_loc_row w;
            if (!loc_back(L, r, &w)) break;
            for (uint32_t j = 0; j < w.n && !recent; j++) recent = (w.ids[j] == e);
        }
        /* static: hit iff fewer than cap experts have a strictly higher freq
         * before this pick. With rank[] descending, that is one read: the
         * element at the cap-1 boundary must be <= f. Exact old semantics
         * (ties generous to the picked expert), O(1). */
        const int static_hit = (L->freq[L->rank[K->caps[0] - 1]] <= L->freq[e]);
        if (static_hit) K->hits_static++;
        for (int c = 0; c < 2; c++) {
            if (L->stamp[c][e] != 0) K->lru_hits[c]++;
            else if (L->resident[c] < K->caps[c]) {
                L->stamp[c][e] = now;          /* cold fill: not churn */
                L->resident[c]++;
            } else {
                uint32_t oldest = UINT32_MAX, ox = 0;
                for (uint32_t x = 0; x < n_expert; x++) {
                    const uint32_t st = L->stamp[c][x];
                    if (st != 0 && st < oldest) { oldest = st; ox = x; }
                }
                L->stamp[c][ox] = 0;
                L->stamp[c][e] = now;
                K->lru_adm[c]++;               /* recency eviction churn */
            }
        }
        if (recent && static_hit) K->both++;
        else if (recent) K->recent_only++;
        else if (static_hit) K->freq_only++;
        else K->neither++;
        K->selections++;
    }
    for (uint32_t i = 0; i < n_used; i++) {          /* freq AFTER the tags */
        const uint32_t e = (uint32_t)ids[i];
        if (e >= n_expert) continue;
        L->freq[e]++;
        uint16_t p = L->rpos[e];               /* bubble e up past weaker ranks */
        while (p > 0 && L->freq[L->rank[p - 1]] < L->freq[e]) {
            L->rank[p] = L->rank[p - 1];
            L->rpos[L->rank[p]] = p;
            p--;
        }
        L->rank[p] = (uint16_t)e;
        L->rpos[e] = p;
    }

    /* -- commit the row last, so the trailing window excludes itself ------- */
    ds4_loc_row *row = &L->rows[L->rows_head];
    row->pos = pos;
    row->n = (uint8_t)n_used;
    for (uint32_t i = 0; i < n_used; i++) row->ids[i] = (uint8_t)ids[i];
    L->rows_head = (L->rows_head + 1) % DS4_LOC_ROWS;
    if (L->rows_count < DS4_LOC_ROWS) L->rows_count++;
    K->rows++;
}

int ds4_profiler_locality_recency(int kind, uint16_t layer, uint16_t expert) {
    if (!ds4_profiler_locality_enabled() || kind < 0 || kind >= DS4_LOK_KINDS)
        return 0;
    if (layer >= DS4_LOC_MAX_LAYER || (uint32_t)expert >= DS4_LOC_MAX_EXPERT)
        return 0;
    LOCK();
    const ds4_loc_kind *K = &g_loc[kind];
    const ds4_loc_layer *L = &K->layer[layer];
    /* The queried row is already committed (this pick built row 0), so the
     * previous use is somewhere at back-index >= 1. */
    int age = 0;
    for (uint32_t d = 1; d < DS4_LOC_ROWS && d < L->rows_count; d++) {
        const ds4_loc_row *r =
            &L->rows[(L->rows_head + DS4_LOC_ROWS - 1 - d) % DS4_LOC_ROWS];
        for (uint8_t i = 0; i < r->n; i++) {
            if (r->ids[i] == (uint8_t)expert) { age = (int)d; break; }
        }
        if (age) break;
    }
    UNLOCK();
    return age;
}

void ds4_profiler_locality_note(int kind, uint32_t pos0, uint32_t n_rows,
                                uint16_t layer, uint32_t n_expert,
                                uint32_t n_used, const int32_t *ids) {
    if (!ds4_profiler_locality_enabled() || kind < 0 || kind >= DS4_LOK_KINDS) return;
    if (!ids || n_rows == 0) return;
    /* A 1024-row prefill chunk at full precision costs tens of ms per chunk
     * on the encode path, so batch kinds beyond the sample floor take every
     * STRIDE-th row. The trailing ring then spans ~k*STRIDE rows, which
     * understates recency (conservative for this test). Decode keeps every
     * row: its full stream is the residency design's target. */
    const uint32_t stride = (kind == DS4_LOK_PREFILL && n_rows > 64) ? 8u : 1u;
    LOCK();
    ds4_loc_kind *K = &g_loc[kind];
    for (uint32_t r = 0; r < n_rows; r++) {
        if (stride > 1 && (K->batch_seen + r) % stride != 0) continue;
        loc_note_row(K, pos0 + r, layer, n_expert, n_used, ids + (size_t)r * n_used);
    }
    K->batch_seen += n_rows;
    UNLOCK();
}

void ds4_profiler_locality_stats(int kind, ds4_prof_locality *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    LOCK();
    const int lo = (kind == DS4_LOK_KINDS) ? 0 : kind;
    const int hi = (kind == DS4_LOK_KINDS) ? DS4_LOK_KINDS - 1 : kind;
    for (int k = lo; k <= hi; k++) {
        ds4_loc_kind *K = &g_loc[k];
        out->caps[0] = g_loc_caps[0];
        out->caps[1] = g_loc_caps[1];
        out->n_expert = K->n_expert;
        out->n_used = K->n_used;
        out->layers = K->layers;
        out->selections += K->selections;
        out->rows += K->rows;
        if (K->rows == 0) continue;
        for (int i = 0; i < DS4_LOC_KMAX; i++) {
            out->lk[i] = K->lk_den[i] ? 100.0 * (double)K->lk_num[i] / (double)K->lk_den[i] : 0.0;
            out->union_k[i] = K->win_rows[i] ? (double)K->un_k[i] / (double)K->win_rows[i] : 0.0;
        }
        const double sel = (double)K->selections;
        if (sel > 0) {
            out->pct_freq_only   = 100.0 * (double)K->freq_only / sel;
            out->pct_recent_only = 100.0 * (double)K->recent_only / sel;
            out->pct_both        = 100.0 * (double)K->both / sel;
            out->pct_neither     = 100.0 * (double)K->neither / sel;
            out->hits_static     = 100.0 * (double)K->hits_static / sel;
            for (int c = 0; c < 2; c++) {
                out->hits_lru[c]      = 100.0 * (double)K->lru_hits[c] / sel;
                out->admissions_lru[c] = 100.0 * (double)K->lru_adm[c] / sel;
            }
        }
    }
    UNLOCK();
}

size_t ds4_profiler_locality_dump_rows(char *buf, size_t buflen) {
    if (!buf || buflen == 0) return 0;
    buf[0] = 0;
    if (!ds4_profiler_locality_enabled()) return 0;
    /* Bounded tail splice: the ring holds the latest 128 rows per layer. */
    static const char *kname[DS4_LOK_KINDS] = { "decode", "prefill", "verify" };
    size_t n = (size_t)snprintf(buf, buflen, "kind,pos,layer,e0,e1,e2,e3,e4,e5\n");
    LOCK();
    for (int k = 0; k < DS4_LOK_KINDS; k++) {
        ds4_loc_kind *K = &g_loc[k];
        for (uint16_t l = 0; l < K->layers; l++) {
            const ds4_loc_layer *L = &K->layer[l];
            for (uint32_t i = 0; i < L->rows_count; i++) {
                const ds4_loc_row *r = &L->rows[(L->rows_head + DS4_LOC_ROWS - 1 - i) % DS4_LOC_ROWS];
                if (n + 96u >= buflen) goto done;
                n += (size_t)snprintf(buf + n, buflen - n, "%s,%u,%u", kname[k], r->pos, (unsigned)l);
                for (uint32_t j = 0; j < r->n; j++)
                    n += (size_t)snprintf(buf + n, buflen - n, ",%d", r->ids[j]);
                n += (size_t)snprintf(buf + n, buflen - n, "\n");
            }
        }
    }
done:
    UNLOCK();
    return n;
}
