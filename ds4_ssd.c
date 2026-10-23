#include "ds4_ssd.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif

static const uint64_t DS4_GIB = 1024ull * 1024ull * 1024ull;

/*
 * --expert-pool-size parser.
 *
 * The value is a comma-separated budget list from the best tier to the worst,
 * SSD excluded: GPU tiers in order, then the pinned RAM tier last. A token is
 * `auto` (size from the free memory left after the core allocations) or a
 * size in GiB (0 disables that tier's pool).
 *
 *   4 GPUs:  auto,auto,auto,auto,55GB   one token per tier
 *   4 GPUs:  auto,55GB                  all GPU pools auto, RAM 55 GB
 *   4 GPUs:  8GB,8GB                    tier0 8 GB, tiers1-3 8 GB, RAM auto
 *   2 GPUs:  12GB,6GB,55GB              tier0 12 GB, tier1 6 GB, RAM 55 GB
 *
 * When fewer GPU tokens than GPU tiers are given, the last GPU token extends
 * over the remaining tiers, which keeps the common "same pool on every card"
 * case short.
 */
bool ds4_parse_expert_pool_sizes(const char           *s,
                                 int                   n_gpu_tiers,
                                 ds4_expert_pool_sizes *out) {
    if (!s || !s[0] || !out || n_gpu_tiers < 1 ||
        n_gpu_tiers > DS4_EXPERT_POOL_MAX_TIERS) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    char buf[256];
    if (strlen(s) >= sizeof(buf)) return false;
    memcpy(buf, s, strlen(s) + 1);

    /* Split into tokens first: the assignment rule needs the count. */
    const char *tok[DS4_EXPERT_POOL_MAX_TIERS + 1];
    int ntok = 0;
    char *p = buf;
    while (p && *p) {
        if (ntok == (int)(sizeof(tok) / sizeof(tok[0]))) return false;
        char *comma = strchr(p, ',');
        if (comma) *comma = '\0';
        if (!p[0]) return false;                 /* empty token */
        tok[ntok++] = p;
        p = comma ? comma + 1 : NULL;
    }
    if (ntok < 1) return false;

    uint64_t bytes[DS4_EXPERT_POOL_MAX_TIERS + 1] = {0};
    bool     is_auto[DS4_EXPERT_POOL_MAX_TIERS + 1] = {false};
    for (int i = 0; i < ntok; i++) {
        if (!strcmp(tok[i], "auto")) {
            is_auto[i] = true;
        } else if (!strcmp(tok[i], "0")) {
            bytes[i] = 0;                        /* explicit off */
        } else if (!ds4_parse_gib_arg(tok[i], &bytes[i])) {
            return false;
        }
    }

    /* A single token names the RAM tier only: the GPU pools keep the auto
     * sizing, which is what "let every card size itself" has to mean. */
    if (ntok == 1) {
        out->ram_set = !is_auto[0];
        out->ram_bytes = is_auto[0] ? 0 : bytes[0];
        return true;
    }
    const int n_gpu_tok = ntok - 1;
    if (n_gpu_tok > n_gpu_tiers) return false;     /* too many GPU tokens */
    const int last = ntok - 1;
    out->ram_set = !is_auto[last];
    out->ram_bytes = is_auto[last] ? 0 : bytes[last];
    /* The first GPU token covers the leading tiers when the list is shorter
     * than the tier count, so one budget can mean "every card". */
    const int lead = n_gpu_tiers - n_gpu_tok + 1;
    for (int t = 0; t < n_gpu_tiers; t++) {
        const int src = t < lead ? 0 : t - lead + 1;
        if (is_auto[src]) {
            out->gpu_set[t] = false;               /* auto */
        } else {
            out->gpu_set[t] = true;
            out->gpu_bytes[t] = bytes[src];
        }
    }
    return true;
}

bool ds4_parse_gib_arg(const char *s, uint64_t *bytes) {
    if (bytes) *bytes = 0;
    if (!s || !s[0] || !bytes) return false;

    size_t len = strlen(s);
    if (len > 2 &&
        (s[len - 2] == 'g' || s[len - 2] == 'G') &&
        (s[len - 1] == 'b' || s[len - 1] == 'B')) {
        len -= 2;
    }
    if (len == 0) return false;
    for (size_t i = 0; i < len; i++) {
        if (!isdigit((unsigned char)s[i])) return false;
    }

    char numbuf[32];
    if (len >= sizeof(numbuf)) return false;
    memcpy(numbuf, s, len);
    numbuf[len] = '\0';

    errno = 0;
    unsigned long long v = strtoull(numbuf, NULL, 10);
    if (errno != 0 || v == 0 || v > UINT64_MAX / DS4_GIB) return false;

    *bytes = (uint64_t)v * DS4_GIB;
    return true;
}

bool ds4_parse_streaming_cache_experts_arg(const char *s,
                                           uint32_t   *experts,
                                           uint64_t   *bytes) {
    if (experts) *experts = 0;
    if (bytes) *bytes = 0;
    if (!s || !s[0] || !experts || !bytes) return false;

    const size_t len = strlen(s);
    if (len > 2 &&
        (s[len - 2] == 'g' || s[len - 2] == 'G') &&
        (s[len - 1] == 'b' || s[len - 1] == 'B')) {
        return ds4_parse_gib_arg(s, bytes);
    }

    for (size_t i = 0; i < len; i++) {
        if (!isdigit((unsigned char)s[i])) return false;
    }

    errno = 0;
    unsigned long v = strtoul(s, NULL, 10);
    if (errno != 0 || v == 0 || v > UINT32_MAX) return false;

    *experts = (uint32_t)v;
    return true;
}

uint32_t ds4_ssd_cache_experts_for_byte_budget(uint64_t bytes,
                                               uint64_t per_expert_bytes) {
    if (bytes == 0 || per_expert_bytes == 0) return 0;
    const uint64_t experts = bytes / per_expert_bytes;
    if (experts == 0 || experts > UINT32_MAX) return 0;
    return (uint32_t)experts;
}

static uint64_t ds4_ssd_auto_cache_percent(uint32_t default_percent) {
    const char *env = getenv("DS4_SSD_AUTO_CACHE_PCT");
    if (env && env[0]) {
        errno = 0;
        char *end = NULL;
        unsigned long v = strtoul(env, &end, 10);
        if (end != env && *end == '\0' && errno == 0 &&
            v >= 50 && v <= 95) {
            return (uint64_t)v;
        }
        fprintf(stderr,
                "ds4: invalid DS4_SSD_AUTO_CACHE_PCT=%s (want 50..95); "
                "using default\n",
                env);
    }
    /*
     * Decode on the ROCm streaming path is SSD-bandwidth bound: every routed
     * expert miss is a random NVMe read, so a larger resident expert cache is
     * the biggest decode-throughput lever.  BUT the expert cache lives in the
     * same physical RAM as the OS on a unified-memory APU, and transient
     * spikes (pinned read/upload staging, the prefill headroom, cache growth)
     * ride on top of the steady-state plan.  Pushing the split too high runs
     * the machine out of RAM and trips the Linux OOM killer.  80% was measured
     * safe here; opt into more only deliberately via DS4_SSD_AUTO_CACHE_PCT.
     */
    return default_percent;
}

bool ds4_ssd_auto_cache_plan(uint64_t            recommended_bytes,
                             uint32_t            default_percent,
                             uint64_t            model_limit_bytes,
                             uint64_t            non_routed_bytes,
                             uint64_t            per_expert_bytes,
                             uint64_t            max_model_experts,
                             ds4_ssd_cache_plan *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (recommended_bytes == 0 || per_expert_bytes == 0 ||
        default_percent < 50 || default_percent > 95) return false;

    const uint64_t pct = ds4_ssd_auto_cache_percent(default_percent);
    out->model_target_bytes =
        recommended_bytes > UINT64_MAX / pct ?
            UINT64_MAX : (recommended_bytes * pct) / 100ull;
    if (model_limit_bytes != 0 && out->model_target_bytes > model_limit_bytes)
        out->model_target_bytes = model_limit_bytes;
    if (out->model_target_bytes > non_routed_bytes) {
        out->cache_bytes = out->model_target_bytes - non_routed_bytes;
    }

    uint64_t cache_experts = out->cache_bytes / per_expert_bytes;
    if (cache_experts == 0) cache_experts = 1;
    if (max_model_experts != 0 && cache_experts > max_model_experts) {
        cache_experts = max_model_experts;
    }
    if (cache_experts > UINT32_MAX) cache_experts = UINT32_MAX;

    out->cache_experts = (uint32_t)cache_experts;
    out->effective_cache_bytes = cache_experts * per_expert_bytes;
    return out->cache_experts != 0;
}

bool ds4_ssd_memory_lock_acquire(ds4_ssd_memory_lock *lock,
                                 uint64_t             bytes) {
    if (!lock) return false;
    lock->ptr = NULL;
    lock->bytes = 0;
    if (bytes == 0) return true;
    if (bytes > (uint64_t)SIZE_MAX) {
        fprintf(stderr,
                "ds4: --simulate-used-memory is too large for this process\n");
        return false;
    }

    void *ptr = mmap(NULL,
                     (size_t)bytes,
                     PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS,
                     -1,
                     0);
    if (ptr == MAP_FAILED) {
        fprintf(stderr,
                "ds4: --simulate-used-memory mmap %.2f GiB failed: %s\n",
                (double)bytes / (double)DS4_GIB,
                strerror(errno));
        return false;
    }

    const long page_long = sysconf(_SC_PAGESIZE);
    const uint64_t page = page_long > 0 ? (uint64_t)page_long : 4096ull;
    const uint64_t chunk_bytes = 256ull * 1024ull * 1024ull;
    volatile unsigned char *p = (volatile unsigned char *)ptr;

    /*
     * Touch and lock in bounded chunks.  A single very large mlock() is harder
     * to diagnose when it fails and can create long uninterruptible VM work on
     * macOS; chunking mirrors the standalone diagnostic utility.
     */
    uint64_t locked = 0;
    for (uint64_t off = 0; off < bytes; off += chunk_bytes) {
        uint64_t len = bytes - off;
        if (len > chunk_bytes) len = chunk_bytes;

        for (uint64_t pos = off; pos < off + len; pos += page) {
            p[pos] = (unsigned char)(pos / page);
        }
        if (len != 0) p[off + len - 1u] = 1;

        if (mlock((void *)(p + off), (size_t)len) != 0) {
            fprintf(stderr,
                    "ds4: --simulate-used-memory mlock failed after %.2f/%.2f GiB: %s\n",
                    (double)locked / (double)DS4_GIB,
                    (double)bytes / (double)DS4_GIB,
                    strerror(errno));
            if (locked != 0) munlock(ptr, (size_t)locked);
            munmap(ptr, (size_t)bytes);
            return false;
        }
        locked += len;
    }

    lock->ptr = ptr;
    lock->bytes = bytes;
    fprintf(stderr,
            "ds4: simulated used memory: locked %.2f GiB before model load\n",
            (double)bytes / (double)DS4_GIB);
    return true;
}

void ds4_ssd_memory_lock_release(ds4_ssd_memory_lock *lock) {
    if (!lock || !lock->ptr || lock->bytes == 0) return;
    munlock(lock->ptr, (size_t)lock->bytes);
    munmap(lock->ptr, (size_t)lock->bytes);
    lock->ptr = NULL;
    lock->bytes = 0;
}
