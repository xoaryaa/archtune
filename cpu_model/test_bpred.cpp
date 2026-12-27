#include <cstdio>

#include "bpred.hpp"
#include "branch_trace.hpp"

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


// One branch that loops `trip` times (taken trip-1 times, then not
// taken), repeated `loops` times. Returns the mispredicts.
template <class P>
unsigned long long run_loop(P& p, unsigned trip, unsigned loops) {
    unsigned long long miss = 0;
    for (unsigned l = 0; l < loops; l++)
        for (unsigned t = 1; t <= trip; t++) miss += p.step(0x40, t < trip);
    return miss;
}

// Always taken: only the first one, against the weakly not-taken
// starting state, is wrong.
void test_bimodal_always_taken() {
    Bimodal p;
    unsigned long long miss = 0;
    for (int i = 0; i < 100; i++) miss += p.step(0x40, true);
    CHECK_EQ(miss, 1);
}

// A loop of 8, ten times: the first branch, then every exit.
void test_bimodal_loop() {
    Bimodal p;
    CHECK_EQ(run_loop(p, 8, 10), 1 + 10);
}

// Taken, not taken, taken, ... flips a 2-bit counter between 1 and 2,
// so a counter that starts at 1 gets every one of them wrong.
void test_bimodal_alternating() {
    Bimodal p;
    unsigned long long miss = 0;
    for (int i = 0; i < 100; i++) miss += p.step(0x40, i % 2 == 0);
    CHECK_EQ(miss, 100);
}

// With history, alternating is easy: two histories, one answer each.
void test_gshare_alternating() {
    Gshare p;
    for (int i = 0; i < 100; i++) p.step(0x40, i % 2 == 0);
    unsigned long long miss = 0;
    for (int i = 0; i < 100; i++) miss += p.step(0x40, i % 2 == 0);
    CHECK_EQ(miss, 0);
}

// 15 bits of history see the previous exit from every iteration of a
// loop of up to 16, so after warm-up gshare predicts every exit. In a
// loop of 32, the exit and the 16 iterations before it all see 15
// takens, share a counter, and the exit is wrong every time. A loop
// of 17 is worse: only its last two iterations share the counter,
// taken then not taken, and that pattern gets both wrong.
void test_gshare_history_length() {
    for (unsigned trip : {8u, 16u, 17u, 32u}) {
        Gshare p;
        run_loop(p, trip, 500);
        const unsigned long long miss = run_loop(p, trip, 100);
        CHECK_EQ(miss, trip <= 16 ? 0 : trip == 17 ? 200 : 100);
    }
}

// TAGE's 64-outcome table does the same up to a loop of 65. Past
// that, it can't see the previous exit either, and it falls back to
// one mispredict per exit, like bimodal.
void test_tage_history_length() {
    for (unsigned trip : {32u, 65u, 66u, 100u}) {
        Tage p;
        run_loop(p, trip, 500);
        CHECK_EQ(run_loop(p, trip, 100), trip <= 65 ? 0 : 100);
    }
}

void test_storage() {
    CHECK_EQ(Bimodal().storage_bits(), 8 * 1024);
    CHECK_EQ(Gshare().storage_bits(), 8 * 8 * 1024);
    CHECK_EQ(Tage().storage_bits(), 8 * 8 * 1024);
}


struct Count {
    unsigned long long n = 0, taken = 0, site[16] = {};
    void operator()(unsigned s, bool t) { n++; taken += t; site[s]++; }
};

// N = 32, tile 8, as written: one j branch per FMA (32^3), one k
// branch per 8 FMA, one i branch per 64, then 64 jj, 16 kk and 4 ii.
// Every loop exits once per run, so taken = n - runs.
void test_trace_scalar() {
    Count c;
    trace_branches(c, 32, 8, LoopShape::scalar);
    CHECK_EQ(c.site[br_j], 32768);
    CHECK_EQ(c.site[br_k], 4096);
    CHECK_EQ(c.site[br_i], 512);
    CHECK_EQ(c.n, 32768 + 4096 + 512 + 64 + 16 + 4);
    CHECK_EQ(c.n - c.taken, 4096 + 512 + 64 + 16 + 4 + 1);
}

// Compiled shape, tile 8: each of the 4096 (i, k, jj) does the n < 16
// check and 8 scalar iterations. Tile 32: the check, the alias check,
// 2 vector iterations and the remainder check, and no scalar loop.
void test_trace_clang() {
    Count c8, c32;
    trace_branches(c8, 32, 8, LoopShape::clang);
    CHECK_EQ(c8.site[br_short], 4096);
    CHECK_EQ(c8.site[br_rem], 32768);
    CHECK_EQ(c8.site[br_vec], 0);
    CHECK_EQ(c8.n, 4096 * 9 + 4096 + 512 + 64 + 16 + 4);

    trace_branches(c32, 32, 32, LoopShape::clang);
    CHECK_EQ(c32.site[br_vec], 2048);
    CHECK_EQ(c32.site[br_rem], 0);
    CHECK_EQ(c32.n, 1024 * 5 + 1024 + 32 + 1 + 1 + 1);
}

// Bimodal on the compiled loop, N = 32, tile 16. The j side always
// goes the same way: n < 16, alias and the one-iteration vector loop
// are never taken (right from the start), the remainder check always
// is (wrong once). The k loop is wrong on its first branch and at each
// of its 128 exits, the i loop on its first and 8 exits. jj, kk and ii
// run only twice (taken, not taken), and a 2-bit counter that starts
// at 1 gets that pattern always wrong: 8 + 4 + 2.
void test_bimodal_on_trace() {
    Bimodal p;
    unsigned long long miss = 0;
    trace_branches([&](unsigned s, bool t) { miss += p.step(s, t); }, 32, 16, LoopShape::clang);
    CHECK_EQ(miss, 1 + (1 + 128) + (1 + 8) + 8 + 4 + 2);
}

int main() {
    test_bimodal_always_taken();
    test_bimodal_loop();
    test_bimodal_alternating();
    test_gshare_alternating();
    test_gshare_history_length();
    test_tage_history_length();
    test_storage();
    test_trace_scalar();
    test_trace_clang();
    test_bimodal_on_trace();

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all branch predictor tests passed\n");
    return 0;
}
