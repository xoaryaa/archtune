#include <cstdio>
#include <cstdlib>

#include "parallel_trace.hpp"

static int failures = 0;

#define CHECK_EQ(got, want)                                                  \
    do {                                                                     \
        const unsigned long long g_ = (got), w_ = (want);                    \
        if (g_ != w_) {                                                      \
            std::printf("FAIL %s:%d  %s = %llu, want %llu\n",                \
                        __FILE__, __LINE__, #got, g_, w_);                   \
            failures++;                                                      \
        }                                                                    \
    } while (0)

static const CacheConfig small{4096, 4, 64};  // 16 sets, 16 words per line


// A private line goes I -> E on a read and E -> M on a write, with no
// bus traffic for the write.
void test_exclusive_then_silent_upgrade() {
    MesiSystem s(2, small);
    s.access(0, 0, false);
    CHECK_EQ(int(s.state(0, 0)), int(Mesi::E));
    s.access(0, 4, true);
    CHECK_EQ(int(s.state(0, 0)), int(Mesi::M));
    CHECK_EQ(s.stats().bus_rd, 1);
    CHECK_EQ(s.stats().bus_upgr, 0);
    CHECK_EQ(s.stats().misses(), 1);
}

// A second reader turns E into S on both sides, served cache to cache.
void test_two_readers_share() {
    MesiSystem s(2, small);
    s.access(0, 0, false);
    s.access(1, 0, false);
    CHECK_EQ(int(s.state(0, 0)), int(Mesi::S));
    CHECK_EQ(int(s.state(1, 0)), int(Mesi::S));
    CHECK_EQ(s.stats().cache_to_cache, 1);
    CHECK_EQ(s.stats().writebacks, 0);
    // Writing a shared line costs one upgrade and one invalidation.
    s.access(1, 0, true);
    CHECK_EQ(int(s.state(0, 0)), int(Mesi::I));
    CHECK_EQ(int(s.state(1, 0)), int(Mesi::M));
    CHECK_EQ(s.stats().bus_upgr, 1);
    CHECK_EQ(s.stats().invalidations, 1);
}

// Reading a line another core holds in M forces a write-back.
void test_read_of_modified_line_flushes() {
    MesiSystem s(2, small);
    s.access(0, 0, true);
    s.access(1, 0, false);
    CHECK_EQ(int(s.state(0, 0)), int(Mesi::S));
    CHECK_EQ(int(s.state(1, 0)), int(Mesi::S));
    CHECK_EQ(s.stats().writebacks, 1);
    CHECK_EQ(s.stats().bus_rdx, 1);
    CHECK_EQ(s.stats().bus_rd, 1);
}

// Two cores take turns writing their own word of one line, 10 times
// each. Only the first touch per core is cold; the other 18 misses
// are false sharing, each one invalidating the other core's copy.
void test_false_sharing_ping_pong() {
    MesiSystem s(2, small);
    for (int r = 0; r < 10; r++) {
        s.access(0, 0, true);
        s.access(1, 4, true);
    }
    CHECK_EQ(s.stats().cold, 2);
    CHECK_EQ(s.stats().false_share, 18);
    CHECK_EQ(s.stats().true_share, 0);
    CHECK_EQ(s.stats().invalidations, 19);
}

// The same with both cores on the same word is true sharing.
void test_true_sharing_ping_pong() {
    MesiSystem s(2, small);
    for (int r = 0; r < 10; r++) {
        s.access(0, 8, true);
        s.access(1, 8, true);
    }
    CHECK_EQ(s.stats().cold, 2);
    CHECK_EQ(s.stats().true_share, 18);
    CHECK_EQ(s.stats().false_share, 0);
}

// A reader whose words overlap the writer's is true sharing even if it
// also reads other words; one that misses them all is false sharing.
void test_word_ranges() {
    MesiSystem s(2, small);
    s.access(0, 0, false, 16);       // core 0 reads the whole line
    s.access(1, 12, true, 2);        // core 1 writes words 3 and 4
    s.access(0, 16, false, 4);       // words 4-7: needs word 4
    CHECK_EQ(s.stats().true_share, 1);
    s.access(1, 40, true);           // word 10
    s.access(0, 0, false, 3);        // words 0-2: untouched
    CHECK_EQ(s.stats().false_share, 1);
}

// Evicting a dirty line writes it back, and coming back to it is a
// replacement miss, not a coherence miss.
void test_eviction() {
    MesiSystem s(1, {256, 1, 64});   // 4 sets, direct mapped
    s.access(0, 0, true);
    s.access(0, 256, false);         // same set, evicts dirty line 0
    s.access(0, 0, false);
    CHECK_EQ(s.stats().writebacks, 1);
    CHECK_EQ(s.stats().cold, 2);
    CHECK_EQ(s.stats().replacement, 1);
    CHECK_EQ(s.stats().coherence(), 0);
}

// With one core, the MESI caches are just LRU caches: the split trace
// must give exactly the misses of the single-core model.
void test_one_core_matches_cache_sim() {
    const MatmulLayout m{64, 64};
    const CacheConfig cfg{8192, 4, 128};
    for (std::uint64_t tile : {4, 8, 16, 32}) {
        for (Split split : {Split::rows, Split::cols, Split::cols_cyclic}) {
            Cache ref(cfg);
            trace_matmul(ref, m, tile);
            MesiSystem s(1, cfg);
            run_parallel_matmul(s, m, tile, split);
            CHECK_EQ(s.stats().misses(), ref.stats().misses());
            CHECK_EQ(s.stats().cold, ref.stats().cold);
            CHECK_EQ(s.stats().accesses, ref.stats().accesses);
        }
    }
}

// Every split does all N^3 FMAs exactly once: B, C load and C store
// per FMA, and A once per (i, k, jj tile).
void test_work_is_partitioned() {
    const MatmulLayout m{64, 64};
    for (Split split : {Split::rows, Split::cols, Split::cols_cyclic}) {
        MesiSystem s(4, {8192, 4, 128});
        run_parallel_matmul(s, m, 8, split);
        CHECK_EQ(s.stats().accesses, 3ull * 64 * 64 * 64 + 64ull * 64 * 8);
    }
}

// Splitting by rows never shares a C line, and A and B are only read,
// so there is no coherence miss and no invalidation.
void test_rows_split_has_no_coherence_misses() {
    MesiSystem s(4, {8192, 4, 128});
    run_parallel_matmul(s, {64, 64}, 8, Split::rows);
    CHECK_EQ(s.stats().coherence(), 0);
    CHECK_EQ(s.stats().invalidations, 0);
}

// Cyclic column tiles of 8 floats put 4 cores on every 32-float C line.
// None of them ever needs another core's words, so all coherence
// misses are false sharing. Tiles of a whole line share nothing.
void test_cyclic_columns_false_share() {
    MesiSystem s8(4, {8192, 4, 128});
    run_parallel_matmul(s8, {64, 64}, 8, Split::cols_cyclic);
    CHECK_EQ(s8.stats().true_share, 0);
    CHECK_EQ(s8.stats().false_share > 0, true);

    MesiSystem s32(4, {8192, 4, 128});
    run_parallel_matmul(s32, {64, 64}, 32, Split::cols_cyclic);
    CHECK_EQ(s32.stats().coherence(), 0);
}

// The single-writer invariant holds after every access of a small
// multicore run with lots of sharing and evictions.
void test_invariant_during_run() {
    MesiSystem s(4, {1024, 2, 64});
    const MatmulLayout m{16, 16};
    std::vector<CoreTrace> t;
    for (int c = 0; c < 4; c++) t.emplace_back(m, 4, 64, Split::cols_cyclic, c, 4, 1);
    std::uint64_t bad = 0;
    for (bool any = true; any;) {
        any = false;
        for (int c = 0; c < 4; c++) {
            Access a;
            if (!t[c].next(a)) continue;
            s.access(c, a.addr, a.write, a.words, a.reps);
            bad += s.check_invariant();
            any = true;
        }
    }
    CHECK_EQ(bad, 0);
    CHECK_EQ(s.stats().false_share > 0, true);
}

int main() {
    test_exclusive_then_silent_upgrade();
    test_two_readers_share();
    test_read_of_modified_line_flushes();
    test_false_sharing_ping_pong();
    test_true_sharing_ping_pong();
    test_word_ranges();
    test_eviction();
    test_one_core_matches_cache_sim();
    test_work_is_partitioned();
    test_rows_split_has_no_coherence_misses();
    test_cyclic_columns_false_share();
    test_invariant_during_run();

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all MESI tests passed\n");
    return 0;
}
