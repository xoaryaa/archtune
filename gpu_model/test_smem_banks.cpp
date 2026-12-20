#include <cstdio>
#include <set>

#include "smem_banks.hpp"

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

// All 32 lanes, `stride` words apart.
static unsigned strided(unsigned stride) {
    WarpWords w;
    for (unsigned l = 0; l < LANES; l++) w[l] = l * stride;
    return access_cycles(w);
}


// The textbook cases: an odd stride visits every bank once, and each
// factor of 2 in the stride halves the number of banks used.
void test_strides() {
    CHECK_EQ(strided(0), 1);   // everyone reads one word: broadcast
    CHECK_EQ(strided(1), 1);
    CHECK_EQ(strided(3), 1);
    CHECK_EQ(strided(33), 1);
    CHECK_EQ(strided(2), 2);
    CHECK_EQ(strided(8), 8);
    CHECK_EQ(strided(32), 32);
}

// Two words in one bank cost 2 cycles however many lanes share them.
void test_only_distinct_words_count() {
    WarpWords w;
    for (unsigned l = 0; l < LANES; l++) w[l] = (l % 2) * 32;
    CHECK_EQ(access_cycles(w), 2);
}

// One 8x8 block is 2 warps. Each does 2 writes and 8 + 8 reads.
void test_smem_counts() {
    CHECK_EQ(trace_smem(8).insts(), 2 * (2 + 16));
    for (unsigned tile : {8, 16, 32}) CHECK_EQ(trace_smem(tile).conflicts(), 0);
}

// A 4-word load takes 4 neighbouring banks, so 32 lanes need 4 cycles
// at best, and lanes 8 words apart leave half of the banks idle.
void test_wide_loads() {
    WarpWords dense, sparse;
    for (unsigned l = 0; l < LANES; l++) {
        dense[l] = l * 4;
        sparse[l] = l * 8;
    }
    CHECK_EQ(access_cycles(dense, 4), 4);
    CHECK_EQ(access_cycles(sparse, 4), 8);
}

// By hand, for one step of regtile's k loop (8 warps, 64 one-word reads
// of each tile per warp):
//   A: a warp covers 2 thread rows, 64 words apart -> 2 words in one
//      bank -> 1 extra cycle per read.
//   B: a warp covers 16 thread columns, 8 words apart. That spans 128
//      words, so 4 words per bank -> 3 extra cycles per read.
//   Both writes are 32 consecutive words.
void test_regtile_plain() {
    const KernelTally t = trace_regtile(0, 1);
    CHECK_EQ(t.write_a.insts, 8 * 4);
    CHECK_EQ(t.write_b.insts, 8 * 4);
    CHECK_EQ(t.read_a.insts, 8 * 64);
    CHECK_EQ(t.read_b.insts, 8 * 64);
    CHECK_EQ(t.write_a.conflicts(), 0);
    CHECK_EQ(t.write_b.conflicts(), 0);
    CHECK_EQ(t.read_a.conflicts(), 8 * 64 * 1);
    CHECK_EQ(t.read_b.conflicts(), 8 * 64 * 3);
}

// With 1-word loads, 1 word of padding is enough to remove every conflict.
void test_regtile_pad1() {
    const KernelTally t = trace_regtile(1, 1);
    CHECK_EQ(t.insts(), trace_regtile(0, 1).insts());
    CHECK_EQ(t.conflicts(), 0);
}

// With 4-word loads there are 16 reads of each tile per warp. Padded by 4:
//   A: 2 rows x 4 words = 8 words in 8 banks -> 1 cycle.
//   B: 16 columns x 4 words = 64 words -> 2 cycles, the minimum.
void test_regtile_pad4_wide() {
    const KernelTally plain = trace_regtile(0, 4);
    const KernelTally pad = trace_regtile(4, 4);
    CHECK_EQ(plain.read_a.cycles, 8 * 16 * 2);
    CHECK_EQ(plain.read_b.cycles, 8 * 16 * 4);
    CHECK_EQ(pad.read_a.cycles, 8 * 16 * 1);
    CHECK_EQ(pad.read_b.cycles, 8 * 16 * 2);
    CHECK_EQ(pad.write_a.conflicts() + pad.write_b.conflicts(), 0);
}

// The kernel passes a per-thread base and a constant offset. That has to
// give the slot of the element it wants, for every thread.
void test_base_plus_offset() {
    for (unsigned pad : {0, 1, 4}) {
        for (unsigned t = 0; t < 16; t++) {
            for (unsigned i = 0; i < TM; i++) {
                for (unsigned k = 0; k < BK; k++) {
                    CHECK_EQ(smem_slot(t * TM * BK, i * BK + k, pad),
                             smem_slot((t * TM + i) * BK + k, pad));
                    CHECK_EQ(smem_slot(t * TN, k * BN + i, pad),
                             smem_slot(k * BN + t * TN + i, pad));
                }
            }
        }
    }
}

// The padded kernel is still correct: no two tile elements share a slot,
// the last one fits in the array the kernel declares, and every group of
// 4 words stays together on a 16-byte boundary.
void test_padded_layout_is_valid() {
    for (unsigned size : {BM * BK, BK * BN}) {
        std::set<unsigned> used;
        for (unsigned w = 0; w < size; w++) {
            const unsigned slot = smem_slot(w, 4);
            used.insert(slot);
            CHECK_EQ(slot % 4, w % 4);
        }
        CHECK_EQ(used.size(), size);
        CHECK_EQ(*used.rbegin() < smem_slot(size, 4), true);
    }
    CHECK_EQ(smem_slot(BM * BK, 4), 1152);
    CHECK_EQ(smem_slot(BM * BK, 0), 1024);
}

int main() {
    test_strides();
    test_only_distinct_words_count();
    test_wide_loads();
    test_smem_counts();
    test_regtile_plain();
    test_regtile_pad1();
    test_regtile_pad4_wide();
    test_base_plus_offset();
    test_padded_layout_is_valid();
    if (failures == 0) std::printf("all tests passed\n");
    return failures ? 1 : 0;
}
