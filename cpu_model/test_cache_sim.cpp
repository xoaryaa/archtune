#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "matmul_trace.hpp"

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


// Two lines that share a set keep evicting each other when direct mapped,
// and live together with 2 ways.
void test_conflict_vs_associativity() {
    Cache direct({1024, 1, 64});
    Cache two_way({1024, 2, 64});
    for (int i = 0; i < 10; i++) {
        for (std::uint64_t addr : {0, 1024}) {
            direct.access(addr, false);
            two_way.access(addr, false);
        }
    }
    CHECK_EQ(direct.stats().cold, 2);
    CHECK_EQ(direct.stats().conflict, 18);
    CHECK_EQ(direct.stats().capacity, 0);
    CHECK_EQ(two_way.stats().misses(), 2);
}

// Cycling through one line more than the cache holds is LRU's worst case:
// every access misses, and it is a capacity problem, not a conflict.
void test_capacity() {
    Cache c({512, 8, 64});
    for (int rep = 0; rep < 3; rep++) {
        for (std::uint64_t l = 0; l < 9; l++) c.access(l * 64, false);
    }
    CHECK_EQ(c.stats().cold, 9);
    CHECK_EQ(c.stats().capacity, 18);
    CHECK_EQ(c.stats().conflict, 0);
}

// The least recently USED line goes, not the oldest one.
void test_lru_order() {
    Cache c({128, 2, 64});
    c.access(0, false);
    c.access(64, false);
    c.access(0, false);     // 0 is recent again
    c.access(128, false);   // evicts 64
    c.access(0, false);     // still a hit
    CHECK_EQ(c.stats().misses(), 3);
    c.access(64, false);    // gone
    CHECK_EQ(c.stats().misses(), 4);
}

void test_writeback_reaches_next_level() {
    Cache l2({4096, 4, 64});
    Cache l1({64, 1, 64}, &l2);
    l1.access(0, true);
    l1.access(64, false);   // evicts dirty line 0
    l1.access(128, false);  // evicts clean line 1
    CHECK_EQ(l1.stats().writebacks, 1);
    CHECK_EQ(l2.stats().accesses, 4);  // 3 fills + 1 writeback
    CHECK_EQ(l2.stats().misses(), 3);
}

void test_bad_config_is_rejected() {
    bool threw = false;
    try {
        Cache c({1000, 3, 64});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK_EQ(threw, true);
}

// Grouping the j loop by cache line must not change any count.
void test_grouped_trace_matches_elementwise() {
    for (std::uint64_t N : {48, 64}) {
        for (std::uint64_t ld : {N, N + 5}) {
            for (std::uint64_t tile : {4, 7, 16, 64}) {
                Cache a({4096, 4, 64}), b({4096, 4, 64});
                trace_matmul(a, {N, ld}, tile);
                trace_matmul(b, {N, ld}, tile, 1);
                CHECK_EQ(a.stats().accesses, b.stats().accesses);
                CHECK_EQ(a.stats().cold, b.stats().cold);
                CHECK_EQ(a.stats().capacity, b.stats().capacity);
                CHECK_EQ(a.stats().conflict, b.stats().conflict);
                CHECK_EQ(a.stats().writebacks, b.stats().writebacks);
            }
        }
    }
}

// With a cache bigger than all three matrices only cold misses are left,
// one per line of the footprint.
void test_cold_misses_equal_footprint() {
    const std::uint64_t N = 64;
    Cache c({1 << 20, 16, 64});
    trace_matmul(c, {N, N}, 16);
    CHECK_EQ(c.stats().misses(), 3 * N * N * 4 / 64);
    CHECK_EQ(c.stats().accesses, 3 * N * N * N + N * N * (N / 16));
}

// A fully associative cache has no conflict misses by definition.
void test_fully_associative_has_no_conflicts() {
    Cache c({4096, 64, 64});
    trace_matmul(c, {64, 64}, 32);
    CHECK_EQ(c.stats().conflict, 0);
}

int main() {
    test_conflict_vs_associativity();
    test_capacity();
    test_lru_order();
    test_writeback_reaches_next_level();
    test_bad_config_is_rejected();
    test_grouped_trace_matches_elementwise();
    test_cold_misses_equal_footprint();
    test_fully_associative_has_no_conflicts();
    if (failures == 0) std::printf("all tests passed\n");
    return failures ? 1 : 0;
}
