#ifndef DS4_SSD_H
#define DS4_SSD_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    void *ptr;
    uint64_t bytes;
} ds4_ssd_memory_lock;

typedef struct {
    uint64_t model_target_bytes;
    uint64_t cache_bytes;
    uint64_t effective_cache_bytes;
    uint32_t cache_experts;
} ds4_ssd_cache_plan;

/* Tier budget list for --expert-pool-size: best GPU tier first, the last
 * token is the pinned RAM tier. One entry per GPU tier, `auto` when the list
 * does not name a tier. */
#define DS4_EXPERT_POOL_MAX_TIERS 16
typedef struct {
    uint64_t gpu_bytes[DS4_EXPERT_POOL_MAX_TIERS];
    bool     gpu_set[DS4_EXPERT_POOL_MAX_TIERS];  /* explicit token for tier */
    uint64_t ram_bytes;
    bool     ram_set;
} ds4_expert_pool_sizes;

bool ds4_parse_expert_pool_sizes(const char           *s,
                                 int                   n_gpu_tiers,
                                 ds4_expert_pool_sizes *out);

bool ds4_parse_gib_arg(const char *s, uint64_t *bytes);
bool ds4_parse_streaming_cache_experts_arg(const char *s,
                                           uint32_t   *experts,
                                           uint64_t   *bytes);

uint32_t ds4_ssd_cache_experts_for_byte_budget(uint64_t bytes,
                                               uint64_t per_expert_bytes);
bool ds4_ssd_auto_cache_plan(uint64_t            recommended_bytes,
                             uint32_t            default_percent,
                             uint64_t            model_limit_bytes,
                             uint64_t            non_routed_bytes,
                             uint64_t            per_expert_bytes,
                             uint64_t            max_model_experts,
                             ds4_ssd_cache_plan *out);

bool ds4_ssd_memory_lock_acquire(ds4_ssd_memory_lock *lock,
                                 uint64_t             bytes);
void ds4_ssd_memory_lock_release(ds4_ssd_memory_lock *lock);

#endif
