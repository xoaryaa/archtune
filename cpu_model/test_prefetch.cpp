#include <cstdio>

#include "prefetch.hpp"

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


// A scan over 64 lines: only the first misses. Each prefetched line,
// when used, fetches the next one, so the last prefetch (line 64) is
// the only one never used.
void test_next_line_scan() {
    Cache l1({8192, 4, 64});
    PrefetchingL1 p(l1, {PrefetchKind::next_line, 1});
    for (std::uint64_t l = 0; l < 64; l++) p.access(site_b, l * 64, false);
    CHECK_EQ(l1.stats().misses(), 1);
    CHECK_EQ(l1.stats().pf_issued, 64);
    CHECK_EQ(l1.stats().pf_useful, 63);
}

// Walking down a column, 16 lines per step: next-line never helps.
// The stride table sets the stride at the 2nd access and is confident
// after the 4th, so 4 misses out of 10, and the last prefetch is unused.
void test_stride_column() {
    Cache a({65536, 8, 64}), b({65536, 8, 64});
    PrefetchingL1 nl(a, {PrefetchKind::next_line, 1});
    PrefetchingL1 st(b, {PrefetchKind::stride, 1});
    for (std::uint64_t r = 0; r < 10; r++) {
        nl.access(site_b, r * 16 * 64, false);
        st.access(site_b, r * 16 * 64, false);
    }
    CHECK_EQ(a.stats().misses(), 10);
    CHECK_EQ(a.stats().pf_useful, 0);
    CHECK_EQ(b.stats().misses(), 4);
    CHECK_EQ(b.stats().pf_issued, 7);
    CHECK_EQ(b.stats().pf_useful, 6);
}

// Each site trains its own entry, so two interleaved streams with
// different strides are both learnt. One entry for both would never
// see the same stride twice.
void test_stride_per_site() {
    Cache c({65536, 8, 64});
    PrefetchingL1 p(c, {PrefetchKind::stride, 1});
    for (std::uint64_t r = 0; r < 10; r++) {
        p.access(site_a, r * 64, false);                  // +1 line
        p.access(site_b, (1000 + 3 * r) * 64, false);     // +3 lines
    }
    CHECK_EQ(c.stats().misses(), 8);
    CHECK_EQ(c.stats().pf_useful, 12);
}

// Prefetching can add misses. One set, 2 ways, and two lines in use:
// without a prefetcher they fit. Next-line brings in a line nobody
// wants, which pushes the other useful line out, every time.
void test_pollution() {
    Cache a({128, 2, 64}), b({128, 2, 64});
    PrefetchingL1 none(a, {PrefetchKind::none, 1});
    PrefetchingL1 nl(b, {PrefetchKind::next_line, 1});
    for (int r = 0; r < 4; r++) {
        for (std::uint64_t l : {0, 10}) {
            none.access(site_a, l * 64, false);
            nl.access(site_a, l * 64, false);
        }
    }
    CHECK_EQ(a.stats().misses(), 2);
    CHECK_EQ(b.stats().misses(), 8);
    CHECK_EQ(b.stats().pf_useful, 0);
}

// A prefetched line already in the cache is not fetched again.
void test_prefetch_present_line() {
    Cache l2({65536, 8, 64});
    Cache l1({4096, 4, 64}, &l2);
    l1.access(0, false);
    CHECK_EQ(l1.prefetch(0), 0);
    CHECK_EQ(l1.prefetch(64), 1);
    CHECK_EQ(l1.stats().pf_issued, 1);
    CHECK_EQ(l2.stats().accesses, 2);
    CHECK_EQ(l1.access(64, false) == Cache::Result::prefetch_hit, 1);
    CHECK_EQ(l1.access(64, false) == Cache::Result::hit, 1);
}

// With no prefetcher the wrapper is the plain cache, on the matmul trace.
void test_none_matches_plain_cache() {
    for (std::uint64_t tile : {8, 16, 64}) {
        Cache a({4096, 4, 64}), b({4096, 4, 64});
        PrefetchingL1 p(b, {PrefetchKind::none, 1});
        trace_matmul(a, {64, 64}, tile);
        trace_matmul(p, {64, 64}, tile);
        CHECK_EQ(a.stats().accesses, b.stats().accesses);
        CHECK_EQ(a.stats().misses(), b.stats().misses());
        CHECK_EQ(a.stats().writebacks, b.stats().writebacks);
        CHECK_EQ(b.stats().pf_issued, 0);
    }
}

// Grouping the j loop by line must not change what the prefetchers
// see: repeats of a line are hits that train nothing. Unaligned rows
// (ld = 69) catch a prefetch reordering LRU inside a run.
void test_grouped_trace_matches_elementwise() {
    for (PrefetchKind kind : {PrefetchKind::next_line, PrefetchKind::stride})
    for (std::uint64_t degree : {1, 4}) {
        for (std::uint64_t ld : {64, 69}) {
            for (std::uint64_t tile : {4, 16, 64}) {
                Cache a({4096, 4, 64}), b({4096, 4, 64});
                PrefetchingL1 pa(a, {kind, degree}), pb(b, {kind, degree});
                trace_matmul(pa, {64, ld}, tile);
                trace_matmul(pb, {64, ld}, tile, 1);
                CHECK_EQ(a.stats().accesses, b.stats().accesses);
                CHECK_EQ(a.stats().misses(), b.stats().misses());
                CHECK_EQ(a.stats().pf_issued, b.stats().pf_issued);
                CHECK_EQ(a.stats().pf_useful, b.stats().pf_useful);
            }
        }
    }
}

int main() {
    test_next_line_scan();
    test_stride_column();
    test_stride_per_site();
    test_pollution();
    test_prefetch_present_line();
    test_none_matches_plain_cache();
    test_grouped_trace_matches_elementwise();
    if (failures == 0) std::printf("all prefetch tests passed\n");
    return failures ? 1 : 0;
}
