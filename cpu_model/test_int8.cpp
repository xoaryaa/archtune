#include <climits>
#include <cmath>
#include <cstdio>

#include "int8.hpp"

static int failures = 0;

#define CHECK_EQ(got, want)                                                  \
    do {                                                                     \
        const long long g_ = (got), w_ = (want);                             \
        if (g_ != w_) {                                                      \
            std::printf("FAIL %s:%d  %s = %lld, want %lld\n",                \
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


// 31.75 / 127 is exactly 0.25, so every case here is exact.
void test_quantize() {
    const float s = int8_scale(31.75f);
    CHECK_NEAR(s, 0.25, 0);
    CHECK_EQ(quantize(1.0f, s), 4);
    CHECK_EQ(quantize(31.75f, s), 127);
    CHECK_EQ(quantize(0.125f, s), 1);     // halfway rounds away from zero
    CHECK_EQ(quantize(-0.125f, s), -1);
    CHECK_EQ(quantize(100.0f, s), 127);   // clamped
    CHECK_EQ(quantize(-100.0f, s), -127); // never -128
    CHECK_NEAR(int8_scale(0.0f), 1.0, 0); // all-zero input keeps a usable scale
}

// The largest int8 sum is 127^2 * N, and N = 133144 is the last
// size where it still fits in int32.
void test_int32_headroom() {
    CHECK_EQ(127LL * 127 * 133144 <= INT_MAX, 1);
    CHECK_EQ(127LL * 127 * 133145 > INT_MAX, 1);
    bool threw = false;
    try {
        matmul_int8({}, {}, 133145, Granularity::tensor);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK_EQ(threw, true);
}

// Integers with a 127 in every row of A and every column of B get
// scale 1 either way, so the int8 product is exact.
void test_integer_inputs_are_exact() {
    const std::uint64_t N = 8;
    std::vector<float> A(N * N), B(N * N);
    for (std::uint64_t r = 0; r < N; r++)
        for (std::uint64_t c = 0; c < N; c++) {
            A[r * N + c] = float(int((r * 37 + c * 11) % 255) - 127);
            B[r * N + c] = float(int((r * 53 + c * 29) % 255) - 127);
        }
    for (std::uint64_t r = 0; r < N; r++) A[r * N + r] = (r % 2) ? -127.0f : 127.0f;
    for (std::uint64_t c = 0; c < N; c++) B[c * N + c] = 127.0f;

    const auto ref = matmul_ikj<double>(A, B, N);
    for (Granularity g : {Granularity::tensor, Granularity::channel}) {
        const auto C = matmul_int8(A, B, N, g);
        CHECK_NEAR(error_of(C, ref).rel_fro, 0, 0);
    }
}

// With B = I, C is A as int8 sees it. One large row ruins the
// small row under a per-tensor scale, but not with one per row.
void test_outlier_row() {
    const std::uint64_t N = 2;
    const std::vector<float> A = {1.0f, -0.5f, 100.0f, 50.0f};
    const std::vector<float> I = {1.0f, 0.0f, 0.0f, 1.0f};

    const auto t = matmul_int8(A, I, N, Granularity::tensor);
    CHECK_NEAR(t[0], 100.0 / 127, 1e-5);   // 1.27 steps -> 1
    CHECK_NEAR(t[1], -100.0 / 127, 1e-5);  // -0.635 steps -> -1
    CHECK_NEAR(t[2], 100.0, 1e-4);
    CHECK_NEAR(t[3], 6400.0 / 127, 1e-4);  // 63.5 steps -> 64, 50.39

    const auto c = matmul_int8(A, I, N, Granularity::channel);
    CHECK_NEAR(c[0], 1.0, 1e-6);
    CHECK_NEAR(c[1], -64.0 / 127, 1e-6);   // -63.5 steps -> -64
    CHECK_NEAR(c[2], 100.0, 1e-4);
}

void test_reference_and_error() {
    const std::uint64_t N = 16;
    const std::vector<float> ones(N * N, 1.0f);
    const auto ref = matmul_ikj<double>(ones, ones, N);
    CHECK_NEAR(ref[0], 16, 0);
    CHECK_NEAR(error_of(matmul_ikj<float>(ones, ones, N), ref).rel_fro, 0, 0);
    CHECK_NEAR(error_of(matmul_int8(ones, ones, N, Granularity::tensor), ref).rel_fro, 0, 0);

    const ErrorStats e = error_of({1.0f, 2.0f}, {1.0, 1.0});
    CHECK_NEAR(e.rel_fro, 1 / std::sqrt(2.0), 1e-12);
    CHECK_NEAR(e.max_rel, 1.0, 1e-12);
}

void test_layout() {
    const Int8Layout m{16, 20};
    CHECK_EQ(m.a(1, 2), 22);
    CHECK_EQ(m.b(0, 0), 16384);            // A rounded up to a page
    CHECK_EQ(m.b(1, 3), 16384 + 23);
    CHECK_EQ(m.c(0, 1), 2 * 16384 + 4);    // C stays 4 bytes
    CHECK_EQ(m.c(1, 0), 2 * 16384 + 80);
}

// N = 16 fits everywhere. A and B are 256 bytes, 4 lines each, C is
// 16 lines and written back once. The access count is the same as
// for fp32; only the lines change.
void test_traffic_small_matmul() {
    const std::uint64_t N = 16;
    Cache l2({1 << 20, 16, 64});
    Cache l1({1 << 16, 8, 64}, &l2);
    trace_matmul(l1, Int8Layout{N, N}, 8);
    const Traffic t = count_traffic(l1, l2, N * N * N);
    CHECK_EQ(t.l1_words, 3 * N * N * N + N * N * (N / 8));
    CHECK_EQ(ikj_sites(N, 8).total(), t.l1_words);
    CHECK_EQ(t.l2_lines, 24 + 16);
    CHECK_EQ(t.dram_lines, 24 + 16);
}

// Grouped runs of 1-byte elements give the same misses as going
// element by element, padded rows included.
void test_grouped_runs_match() {
    for (std::uint64_t ld : {64, 69, 96}) {
        Cache a({2048, 2, 64}), b({2048, 2, 64});
        trace_matmul(a, Int8Layout{64, ld}, 16);
        trace_matmul(b, Int8Layout{64, ld}, 16, 1);
        CHECK_EQ(a.stats().misses(), b.stats().misses());
        CHECK_EQ(a.stats().accesses, b.stats().accesses);
    }
}

void test_regblock_sites() {
    const std::uint64_t N = 64;
    for (std::uint64_t ld : {64, 69}) {
        Cache c({4096, 4, 64});
        trace_matmul_regblock(c, Int8Layout{N, ld}, 16, 4, 8);
        CHECK_EQ(c.stats().accesses, regblock_sites(N, 16, 4, 8).total());
        CHECK_EQ(c.stats().accesses, 32768 + 65536 + 32768);
    }
    // Everything fits: 4 + 4 + 16 KB of lines, each fetched once.
    Cache c({1 << 20, 16, 64});
    trace_matmul_regblock(c, Int8Layout{N, N}, 32, 8, 8);
    CHECK_EQ(c.stats().misses(), (2 * N * N + 4 * N * N) / 64);
}

void test_energy_arithmetic() {
    Traffic t;
    t.fma = 10;
    t.l1_words = 60;
    t.l2_lines = 4;
    t.dram_lines = 2;
    const SiteCounts s{10, 20, 30};
    const Energy e = energy_int8(t, s, {1, 2, 3, 100, 1000});
    // L1: (30 * 8 + 30 * 32) / 32 = 37.5 words. Registers: 10 MACs
    // at 80 bits = 25 words, plus the 37.5 loaded or stored.
    CHECK_NEAR(e.compute, 10, 1e-9);
    CHECK_NEAR(e.l1, 112.5, 1e-9);
    CHECK_NEAR(e.reg, 125, 1e-9);
    CHECK_NEAR(e.l2, 400, 1e-9);
    CHECK_NEAR(e.dram, 2000, 1e-9);

    const EnergyTable e8 = int8_energy({128 * 1024, 8, 128}, {16384 * 1024, 16, 128});
    CHECK_NEAR(e8.fma_pj, 0.3, 1e-12);
    CHECK_NEAR(e8.l1_pj, 20.0, 1e-9);

    bool threw = false;
    try {
        energy_int8(t, {1, 1, 1}, e8);
    } catch (const std::logic_error&) {
        threw = true;
    }
    CHECK_EQ(threw, true);
}

int main() {
    test_quantize();
    test_int32_headroom();
    test_integer_inputs_are_exact();
    test_outlier_row();
    test_reference_and_error();
    test_layout();
    test_traffic_small_matmul();
    test_grouped_runs_match();
    test_regblock_sites();
    test_energy_arithmetic();
    if (failures == 0) std::printf("all int8 tests passed\n");
    return failures ? 1 : 0;
}
