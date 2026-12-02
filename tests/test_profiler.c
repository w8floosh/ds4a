/* tests/test_profiler.c — telemetry contract.
 *
 * Runs with -DDS4_NO_GPU, so the backend reports zero devices; this covers the
 * engine-owned parts: host stats, timing accumulation, records, stage rows and
 * the bounded event history. */
#include "ds4_profiler.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;

static void check(int cond, const char *what) {
    if (!cond) {
        printf("FAIL: %s\n", what);
        fails++;
    }
}

int main(void) {
    /* Locality caps are env-parsed once, at the first report/enable call, so
     * this has to be set before anything below runs the profiler. */
    setenv("DS4_EXPERT_METRICS_CAPS", "2,36", 1);
    ds4_profiler_host_stats hs;
    memset(&hs, 0, sizeof(hs));
    hs.has_ssd = 1;
    hs.has_ram = 1;
    hs.total_experts = 11008;
    hs.expert_bytes = 6750000;
    hs.ram_experts = 1203;
    hs.ram_bytes = 1203ull * 6750000ull;
    hs.model_bytes = 80ull << 30;
    hs.kv_bytes = 600000000ull;
    hs.dense_n = 1;
    memcpy(hs.dense[0].name, "embedding", 10);
    hs.dense[0].bytes = 1ull << 30;
    ds4_profiler_set_host_stats(&hs);

    ds4_profiler_reset_timing();
    ds4_profiler_note_prefill(100.0, 41, 1);

    /* Detailed records: one token, two measured stages, one expert use. */
    ds4_profiler_reset_timing();
    ds4_profiler_set_record_enabled(1);
    ds4_profiler_set_stage_capture(1);
    check(ds4_profiler_token_begin_ex(DS4_PREC_DECODE_TOKEN, 42, 7, 1) == 1,
          "record opens");
    check(ds4_profiler_token_begin_ex(DS4_PREC_DECODE_TOKEN, 43, 8, 1) == 0,
          "nested record refused");
    ds4_profiler_record_text("hello", 5);
    ds4_profiler_note_stage("decode", "routed_moe", 3, 7, 1,
                            1200000, 200000, 900000, 6750000);
    ds4_profiler_note_stage("decode", "q_path", 3, 7, 1,
                            300000, 50000, 200000, 0);
    ds4_profiler_trace_expert(3, 77, DS4_PTRACE_SRC_SSD, 0xFF, 0, 6750000);
    ds4_profiler_trace_event(DS4_PEV_ROUTE, 3, 77, 0, 0);
    ds4_profiler_token_end(1);

    ds4_prof_record_meta rm[4];
    const int rn = ds4_profiler_record_list(rm, 4);
    check(rn == 1, "one record listed");
    check(rn == 1 && rm[0].token == 42 && rm[0].pos == 7, "record identity");
    check(rn == 1 && rm[0].n_tokens == 1, "record token count");
    check(rn == 1 && strstr(rm[0].text, "hello") != NULL, "record text");
    ds4_prof_record rec;
    check(ds4_profiler_record_get(rm[0].seq, &rec) == 1, "record get");
    check(rec.stage_n == 2, "two stage rows in record");
    check(rec.stage_n == 2 && rec.stages[0].total_ns == 1200000, "stage total");
    check(rec.stage_n == 2 && rec.stages[0].encode_ns == 200000, "stage launch");
    check(rec.stage_n == 2 && rec.stages[0].wait_ns == 900000, "stage wait");
    check(rec.expert_n == 1, "expert use recorded");
    check(rec.event_n >= 3, "events recorded");
    ds4_prof_expert_trace ex;
    check(ds4_profiler_record_experts(rec.seq, &ex, 1) == 1, "expert get");
    check(ex.layer == 3 && ex.expert == 77 && ex.source == DS4_PTRACE_SRC_SSD,
          "expert fields");
    ds4_prof_event ev[8];
    const int evn = ds4_profiler_record_events(rec.seq, ev, 8);
    check(evn >= 3, "event get");
    check(evn >= 1 && ev[0].rec_seq == rec.seq, "event record link");
    ds4_prof_view view;
    const int sn = ds4_profiler_view(&view);
    check(sn == 2, "two stage views");
    check(view.n_records == 1, "view records");
    check(view.stages[0].total_ms.n == 1, "stage stat sampled");
    check(view.stages[0].total_ms.last == 1.2, "stage ms");

    ds4_profiler_set_record_enabled(0);
    ds4_profiler_set_stage_capture(0);

    ds4_profiler_note_prefill(100.0, 41, 1);
    ds4_profiler_timing t;
    ds4_profiler_timing_snapshot(&t);
    check(t.prefill_ms.n == 1 && t.prefill_ms.last == 100.0, "prefill accum");
    check(t.prefill_tokens_per_s.last == 410.0, "prefill tokens/s");

    /* A record keeps its ordered events for as long as it stays in the record
     * ring. The event ring used to be far smaller than a token's event count
     * times the record ring, so every record older than ~40 tokens read as an
     * empty list while the record itself was still there. */
    {
        enum { RECS = 200, EV_PER_REC = 3000 };
        ds4_profiler_reset_timing();
        ds4_profiler_set_record_enabled(1);
        ds4_profiler_set_stage_capture(1);
        uint64_t first = 0;
        for (int i = 0; i < RECS; i++) {
            if (!ds4_profiler_token_begin_ex(DS4_PREC_DECODE_TOKEN, i, i, 1))
                break;
            for (int e = 0; e < EV_PER_REC; e++)
                ds4_profiler_note_stage("decode", "q_path", (uint32_t)(e % 43),
                                        i, 1, 100000, 50000, 0, 0);
            ds4_profiler_token_end(1);
            if (i == 0) {
                /* The list is oldest first, so the only record here is the one
                 * this loop has to still find its events on at the end. */
                ds4_prof_record_meta m;
                if (ds4_profiler_record_list(&m, 1) == 1) first = m.seq;
            }
        }
        ds4_prof_record r;
        check(ds4_profiler_record_get(first, &r) == 1, "oldest record kept");
        check(r.event_n >= EV_PER_REC, "oldest record counted its events");
        ds4_prof_event ev[8];
        check(ds4_profiler_record_events(first, ev, 8) == 8,
              "oldest record still has its ordered events");
        ds4_profiler_set_stage_capture(0);
        ds4_profiler_set_record_enabled(0);
        ds4_profiler_reset_timing();
    }

    /* Pool and speculative-cycle snapshots: the engine and the backend push
     * them, so the report has to carry them even when no device row exists.
     * They are what makes a decode-rate change attributable (cascade traffic,
     * acceptance, verify cost) instead of a mystery in the token rate. */
    {
        ds4_profiler_pool_stats ps;
        memset(&ps, 0, sizeof(ps));
        ps.valid = 1;
        ps.n_tiers = 2;
        ps.slots_cap = 300;
        ps.slots_used = 198;
        ps.slots_free = 102;
        ps.admit_streak = 2;
        ps.idle_tokens = 64;
        ps.admissions = 7;
        ps.evictions = 3;
        ps.idle_demotions = 2;
        ps.deferred_first_sightings = 41;
        ps.hit_lookups = 1000;
        ps.hit_hits = 500;
        ps.tier_device[0] = 0;
        ps.tier_slots[0] = 200;
        ps.tier_bytes[0] = 1ull << 30;
        ps.tier_device[1] = 1;
        ps.tier_slots[1] = 100;
        ps.tier_bytes[1] = 1ull << 29;
        ps.bytes = ps.tier_bytes[0] + ps.tier_bytes[1];
        ds4_profiler_set_expert_pool(&ps);
        const ds4_profiler_pool_stats *got = ds4_profiler_expert_pool();
        check(got->valid && got->slots_used == 198 && got->n_tiers == 2,
              "pool snapshot kept");

        ds4_profiler_spec_stats ss;
        memset(&ss, 0, sizeof(ss));
        ss.valid = 1;
        ss.dspark = 1;
        ss.draft_width = 5;
        ss.cycles = 10;
        ss.proposed = 50;
        ss.accepted = 30;
        ss.no_room = 1;
        ss.scheduler_skips = 2;
        ss.propose_ms = 3.5;
        ss.verify_ms = 40.0;
        ds4_profiler_set_speculation(&ss);
        const ds4_profiler_spec_stats *sgot = ds4_profiler_speculation();
        check(sgot->valid && sgot->accepted == 30 && sgot->draft_width == 5,
              "speculation snapshot kept");

        static char buf[4096];
        const size_t n = ds4_profiler_report(buf, sizeof(buf), -1, 0);
        check(n > 0, "report written");
        check(strstr(buf, "gpu expert pool: 300 slots") != NULL,
              "report names the pool slots");
        check(strstr(buf, "admit x2") != NULL, "report names the admit gate");
        check(strstr(buf, "tier 1 dev 1: 100 slots") != NULL,
              "report names each tier");
        check(strstr(buf, "DSpark, draft width 5, 10 cycles") != NULL,
              "report names the speculation");
        check(strstr(buf, "60.00%") != NULL, "report acceptance rate");
        ds4_profiler_set_expert_pool(NULL);
        ds4_profiler_set_speculation(NULL);
        check(!ds4_profiler_expert_pool()->valid &&
              !ds4_profiler_speculation()->valid,
              "snapshots cleared");
    }

    /* Expert-locality metrics: one selection stream, scored three ways
     * (static top-N, recency LRU, raw window reuse). 13 rows, one layer,
     * six distinct experts per row, six families. Hand-counted: 7 same-family
     * row pairs and 6 boundary pairs between trailing rows. */
    {
        ds4_profiler_set_locality_enabled(1);
        ds4_profiler_reset_locality();
        static const int groups[] =
            { 0, 0, 0, 10, 10, 20, 20, 30, 30, 40, 40, 50, 50 };
        int32_t ids[6];
        for (unsigned r = 0; r < sizeof(groups) / sizeof(groups[0]); r++) {
            for (int i = 0; i < 6; i++) ids[i] = (groups[r] + 1) + i;
            ds4_profiler_locality_note(DS4_LOK_DECODE, r, 1, 0, 256, 6, ids);
        }
        ds4_prof_locality L;
        ds4_profiler_locality_stats(DS4_LOK_DECODE, &L);
        check(L.selections == 78 && L.rows == 13, "locality counted the picks");
        /* L(k), per-slot hits over the trailing k rows: same-family windows
         * return all 6 slots, boundaries 0, and a slot reused in several
         * trailing rows counts once. Windows: L(1) 12 = 42/72. L(2) 11 =
         * 36/66. L(3) 10 = 30/60. */
        check(L.lk[0] > 58.30 && L.lk[0] < 58.35, "L(1) matches the hand count");
        check(L.lk[1] > 54.50 && L.lk[1] < 54.60, "L(2) matches the hand count");
        check(L.lk[2] > 49.90 && L.lk[2] < 50.10, "L(3) matches the hand count");
        /* union(k): distinct experts of trailing k + this row. k=1 windows
         * (12 full): 7 same-family (6) + 5 boundary (12) = 102/12 = 8.5. k=2
         * (11): 126/11 = 11.45. k=5 (8): 162/8 = 20.25. */
        check(L.union_k[0] > 8.45 && L.union_k[0] < 8.55,
              "k=1 window union matches the hand count");
        check(L.union_k[1] > 11.40 && L.union_k[1] < 11.50,
              "k=2 window union matches the hand count");
        check(L.union_k[4] > 20.20 && L.union_k[4] < 20.30,
              "k=5 window union matches the hand count");
        check(L.n_expert == 256 && L.n_used == 6 && L.layers == 1,
              "shape recorded");
        /* recency LRU at cap 36 holds every expert after first sight:
         * 78 picks - 6 first-sighting rows = 42 hits (53.85%), no churn. */
        check(L.hits_lru[1] > 53.0 && L.hits_lru[1] < 54.0,
              "LRU at cap 36 hits exactly its warm picks");
        check(L.admissions_lru[1] == 0.0,
              "cap 36 never evicts below 256 experts");
        /* cap 2 evicts on every family switch: 0 hits, 76 admissions */
        check(L.hits_lru[0] == 0.0 && L.admissions_lru[0] > 90.0,
              "cap 2 churns and misses what cap 36 held");
        /* partitions: freq-only = r0 (6), both = r1+r2 (12), the four
         * mid-family repeats are recent-only (30), boundary rows neither (30) */
        check(L.pct_freq_only > 7.68 && L.pct_freq_only < 7.71, "freq-only class");
        check(L.pct_both > 15.37 && L.pct_both < 15.40, "both class");
        check(L.pct_recent_only > 38.45 && L.pct_recent_only < 38.48,
              "recent-only picks isolated");
        check(L.pct_neither > 38.45 && L.pct_neither < 38.48,
              "boundary rows hit nothing");
        /* static top-2 by frequency so far holds exactly the first family's
         * three rows: 18 picks (23.08%) */
        check(L.hits_static > 22.5 && L.hits_static < 23.6,
              "static top-N warms up, not free");
        /* report and CSV splice render */
        static char buf[8192];
        const size_t n = ds4_profiler_report(buf, sizeof(buf), -1, 0);
        check(strstr(buf, "expert locality") != NULL, "report has the section");
        check(strstr(buf, "prefill: no rows observed") != NULL,
              "unused kinds say so");
        static char csv[64u * 1024u];
        check(ds4_profiler_locality_dump_rows(csv, sizeof(csv)) > 100,
              "selection CSV splice written");
        /* reset empties the state */
        ds4_profiler_reset_locality();
        ds4_profiler_locality_stats(DS4_LOK_KINDS, &L);
        check(L.selections == 0, "locality reset drops the samples");
        ds4_profiler_set_locality_enabled(0);
    }

    if (fails) {
        printf("test_profiler: %d failure(s)\n", fails);
        return 1;
    }
    printf("test_profiler: ok\n");
    return 0;
}
