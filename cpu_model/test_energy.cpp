#include <cmath>
#include <cstdio>

#include "energy.hpp"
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

#define CHECK_NEAR(got, want, tol)                                           \
    do {                                                                     \
        const double g_ = (got), w_ = (want);                                \
        if (std::fabs(g_ - w_) > (tol)) {                                    \
            std::printf("FAIL %s:%d  %s = %g, want %g\n",                    \
                        __FILE__, __LINE__, #got, g_, w_);                   \
            failures++;                                                      \
        }                                                                    \
    } while (0)


// Flushing writes each dirty line back once, and only once.
void test_flush() {
    Cache l2({4096, 4, 64});
    Cache l1({256, 2, 64}, &l2);
    l1.access(0, true);
    l1.access(64, true);
    l1.access(128, false);
    l1.flush();
    CHECK_EQ(l1.stats().writebacks, 2);
    CHECK_EQ(l2.stats().accesses, 5);  // 3 fills + 2 writebacks
    l1.flush();
    CHECK_EQ(l1.stats().writebacks, 2);
}

// The sqrt fit goes through Horowitz's 8 KB and 32 KB points and is
// 13% above his 1 MB one.
void test_sram_fit() {
    CHECK_NEAR(sram_pj_per_64b(8192), 10.0, 1e-9);
    CHECK_NEAR(sram_pj_per_64b(32768), 20.0, 1e-9);
    CHECK_NEAR(sram_pj_per_64b(1 << 20), 113.137, 1e-3);

    const EnergyTable e = default_energy({128 * 1024, 8, 128}, {16384 * 1024, 16, 128});
    CHECK_NEAR(e.fma_pj, 4.6, 1e-9);
    CHECK_NEAR(e.l1_pj, 20.0, 1e-9);                       // 40 pJ / 64 bits, halved
    CHECK_NEAR(e.l2_line_pj, 16 * 10 * std::sqrt(2048.0), 1e-6);
    CHECK_NEAR(e.dram_line_pj, 16 * 2000.0, 1e-9);
}

// Per FMA: 1/nr loads of A, 1/mr of B, 2/tile of C.
void test_regblock_access_count() {
    const std::uint64_t N = 64;
    {
        Cache c({4096, 4, 64});
        trace_matmul_regblock(c, {N, N}, 16, 4, 4);
        CHECK_EQ(c.stats().accesses, 65536 + 65536 + 32768);
    }
    {
        Cache c({4096, 4, 64});
        trace_matmul_regblock(c, {N, N}, 16, 8, 4);
        CHECK_EQ(c.stats().accesses, 65536 + 32768 + 32768);
    }
    {
        // 1/8 + 1/8 + 2/64 = 0.28125 per FMA
        Cache c({4096, 4, 64});
        trace_matmul_regblock(c, {N, N}, 64, 8, 8);
        CHECK_EQ(c.stats().accesses, 73728);
    }
    {
        // Padded rows make B and C runs cross lines; splitting them
        // must not change the number of words.
        Cache c({4096, 4, 64});
        trace_matmul_regblock(c, {N, N + 5}, 16, 4, 4);
        CHECK_EQ(c.stats().accesses, 65536 + 65536 + 32768);
    }
}

// In a cache that holds everything, the register-blocked loop
// touches exactly the lines of the three matrices.
void test_regblock_footprint() {
    const std::uint64_t N = 64;
    Cache c({1 << 20, 16, 64});
    trace_matmul_regblock(c, {N, N}, 32, 4, 8);
    CHECK_EQ(c.stats().misses(), 3 * N * N * 4 / 64);
}

void test_bad_regblock_is_rejected() {
    bool threw = false;
    try {
        Cache c({4096, 4, 64});
        trace_matmul_regblock(c, {64, 64}, 16, 3, 4);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK_EQ(threw, true);
}

// N = 16 fits everywhere: 16 lines per matrix, each fetched once from
// DRAM, and C's 16 lines written back once at the end.
void test_traffic_small_matmul() {
    const std::uint64_t N = 16;
    Cache l2({1 << 20, 16, 64});
    Cache l1({1 << 16, 8, 64}, &l2);
    trace_matmul(l1, {N, N}, 8);
    const Traffic t = count_traffic(l1, l2, N * N * N);
    CHECK_EQ(t.l1_words, 3 * N * N * N + N * N * (N / 8));
    CHECK_EQ(t.reg, 4 * N * N * N + t.l1_words);
    CHECK_EQ(t.l2_lines, 48 + 16);
    CHECK_EQ(t.dram_lines, 48 + 16);
}

void test_energy_arithmetic() {
    Traffic t;
    t.fma = 10;
    t.reg = 20;
    t.l1_words = 30;
    t.l2_lines = 4;
    t.dram_lines = 2;
    const Energy e = energy_of(t, {1, 2, 3, 100, 1000});
    CHECK_NEAR(e.compute, 10, 1e-9);
    CHECK_NEAR(e.reg, 40, 1e-9);
    CHECK_NEAR(e.l1, 90, 1e-9);
    CHECK_NEAR(e.l2, 400, 1e-9);
    CHECK_NEAR(e.dram, 2000, 1e-9);
    CHECK_NEAR(e.total(), 2540, 1e-9);
    CHECK_NEAR(e.movement(), 2530, 1e-9);
}

int main() {
    test_flush();
    test_sram_fit();
    test_regblock_access_count();
    test_regblock_footprint();
    test_bad_regblock_is_rejected();
    test_traffic_small_matmul();
    test_energy_arithmetic();
    if (failures == 0) std::printf("all tests passed\n");
    return failures ? 1 : 0;
}
