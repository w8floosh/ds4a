/* tests/test_expert_pool_size.c - unit tests for the --expert-pool-size
 * budget-list parser (ds4_ssd.c). Runs on any host: no model, no GPU. */
#include "../ds4_ssd.h"

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#define GIB (1024ull * 1024ull * 1024ull)

static int failed;

#define CHECK(name, cond)                                                    \
    do {                                                                     \
        if (cond) {                                                          \
            printf("ok %s\n", name);                                         \
        } else {                                                             \
            printf("FAIL %s\n", name);                                       \
            failed++;                                                        \
        }                                                                    \
    } while (0)

int main(void) {
    ds4_expert_pool_sizes s;

    /* One token per tier: GPUs in order, RAM last. */
    CHECK("2 GPUs + RAM, all explicit",
          ds4_parse_expert_pool_sizes("12GB,10GB,55GB", 2, &s) &&
          s.gpu_set[0] && s.gpu_bytes[0] == 12 * GIB &&
          s.gpu_set[1] && s.gpu_bytes[1] == 10 * GIB &&
          s.ram_set && s.ram_bytes == 55 * GIB);

    /* Fewer GPU tokens than tiers: the last GPU token covers the rest. */
    /* Fewer GPU tokens than tiers: the FIRST token covers the leading tiers. */
    CHECK("2 GPU tokens for 4 tiers extends the first",
          ds4_parse_expert_pool_sizes("auto,8GB,40GB", 4, &s) &&
          !s.gpu_set[0] && !s.gpu_set[1] && !s.gpu_set[2] &&
          s.gpu_set[3] && s.gpu_bytes[3] == 8 * GIB &&
          s.ram_set && s.ram_bytes == 40 * GIB);

    /* The documented short form: all GPU pools auto, RAM budget last. */
    CHECK("auto,55GB on 4 GPUs",
          ds4_parse_expert_pool_sizes("auto,55GB", 4, &s) &&
          !s.gpu_set[0] && !s.gpu_set[1] && !s.gpu_set[2] && !s.gpu_set[3] &&
          s.ram_set && s.ram_bytes == 55 * GIB);

    /* A single token is the RAM tier; GPU pools stay auto. */
    CHECK("single token is RAM only",
          ds4_parse_expert_pool_sizes("24GB", 2, &s) &&
          !s.gpu_set[0] && !s.gpu_set[1] &&
          s.ram_set && s.ram_bytes == 24 * GIB);

    /* 0 disables the tier it names, and is not the same as auto. */
    CHECK("0 disables a GPU tier",
          ds4_parse_expert_pool_sizes("0,auto,32GB", 2, &s) &&
          s.gpu_set[0] && s.gpu_bytes[0] == 0 &&
          !s.gpu_set[1] &&
          s.ram_set && s.ram_bytes == 32 * GIB);

    /* auto RAM keeps the host-memory default. */
    CHECK("auto RAM leaves the arena default",
          ds4_parse_expert_pool_sizes("8GB,auto", 1, &s) &&
          s.gpu_set[0] && s.gpu_bytes[0] == 8 * GIB && !s.ram_set);

    /* Rejections. */
    CHECK("reject too many GPU tokens",
          !ds4_parse_expert_pool_sizes("1GB,2GB,3GB,4GB", 2, &s));
    CHECK("reject empty token",
          !ds4_parse_expert_pool_sizes("8GB,,8GB", 2, &s));
    CHECK("reject garbage",
          !ds4_parse_expert_pool_sizes("8XB,8GB", 2, &s));
    CHECK("reject empty string",
          !ds4_parse_expert_pool_sizes("", 2, &s));

    if (failed) {
        printf("test_expert_pool_size: %d FAILED\n", failed);
        return 1;
    }
    printf("test_expert_pool_size: all tests passed\n");
    return 0;
}
