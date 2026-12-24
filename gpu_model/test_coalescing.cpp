#include <cstdio>

#include "coalescing.hpp"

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

// All 32 lanes, `stride` words apart, starting `first` words in.
static Coalesced strided(unsigned stride, unsigned first = 0) {
    WarpAddrs a;
    for (unsigned l = 0; l < WARP; l++) a[l] = (first + l * stride) * WORD_BYTES;
    return coalesce(a);
}


void test_strides() {
    // 32 floats in a row: one 128-byte line, all four sectors.
    CHECK_EQ(strided(1).lines, 1);
    CHECK_EQ(strided(1).sectors, 4);
    // Everyone reads one word: one sector.
    CHECK_EQ(strided(0).words, 1);
    CHECK_EQ(strided(0).sectors, 1);
    // Every other float: 256 bytes, half of each sector wasted.
    CHECK_EQ(strided(2).lines, 2);
    CHECK_EQ(strided(2).sectors, 8);
    // 8 floats apart is a sector apart: every lane its own sector.
    CHECK_EQ(strided(8).lines, 8);
    CHECK_EQ(strided(8).sectors, 32);
    // A row apart (N = 128): every lane its own line.
    CHECK_EQ(strided(128).lines, 32);
    CHECK_EQ(strided(128).sectors, 32);
}

// Shifted by one float, 32 floats straddle two lines and five sectors.
void test_misaligned() {
    CHECK_EQ(strided(1, 1).lines, 2);
    CHECK_EQ(strided(1, 1).sectors, 5);
    CHECK_EQ(strided(1, 8).sectors, 4);  // a whole sector over: aligned again
    CHECK_EQ(strided(1, 8).lines, 2);
}

// One warp of naive at N=128, by hand. Per k, A is one word for the
// whole warp (1 sector) and B is a full line (4 sectors), then 4
// sectors of C: 128 * 5 + 4 = 644. Uncoalesced swaps it: A is 32 rows
// (32 sectors), B one word, and C 32 rows: 128 * 33 + 32 = 4256.
void test_naive_block() {
    const Traffic co = grid_traffic(kernel_by_name("naive"), 128, 1, 1);
    CHECK_EQ(co.insts, 32 * 257);
    CHECK_EQ(co.sectors, 32 * 644);
    CHECK_EQ(co.lines, 32 * (128 * 2 + 1));
    // Distinct sectors: 32 rows of A (16 sectors each), 128 rows of B
    // (4 sectors each), 32 rows of C (4 each).
    CHECK_EQ(co.misses, 32 * 16 + 128 * 4 + 32 * 4);
    CHECK_EQ(co.store_sectors, 32 * 4);

    const Traffic un = grid_traffic(kernel_by_name("naive_uncoalesced"), 128, 1, 1);
    CHECK_EQ(un.sectors, 32 * 4256);
    CHECK_EQ(un.lines, 32 * 4256);
    // The same data, so the same misses. Only C goes to L2 8x as often.
    CHECK_EQ(un.misses, co.misses);
    CHECK_EQ(un.load_misses, co.load_misses);
    CHECK_EQ(un.store_sectors, 32 * 32);
}

// smem32 at N=64: 4 blocks of 32 warps, 2 steps of k. Each load and
// store is one aligned row of 32 floats, 4 sectors. Nothing is read
// twice on one SM.
void test_smem32_n64() {
    const Traffic t = grid_traffic(kernel_by_name("smem32"), 64, 80);
    CHECK_EQ(t.sectors, 4 * 32 * (2 * 2 + 1) * 4);
    CHECK_EQ(t.misses, t.sectors);
    CHECK_EQ(t.l2_accesses(), t.sectors);
}

// smem8 at N=128: a warp covers 4 rows of 8 floats, 4 lines with one
// sector each. A block reads 8 rows of A and 8 columns of B, 128
// sectors each, and writes 8 sectors of C.
void test_smem8() {
    const Kernel k = kernel_by_name("smem8");
    const Traffic one = grid_traffic(k, 128, 1, 1);
    CHECK_EQ(one.lines, one.sectors);
    CHECK_EQ(one.sectors, 2 * 128 + 8);
    CHECK_EQ(one.misses, 2 * 128 + 8);

    // Blocks 0 and 16 are in the same column of the grid (16 wide), so
    // on one SM the second one finds its B already there.
    const Traffic same_col = grid_traffic(k, 128, 16, 17);
    CHECK_EQ(same_col.misses, 17 * 264 - 128);
    // On 17 SMs, blocks 0 and 16 are apart and nothing is shared.
    const Traffic apart = grid_traffic(k, 128, 17, 17);
    CHECK_EQ(apart.misses, 17 * 264);
}

// One store of regtile: 2 rows of 16 threads, each 8 floats from the
// next, so every lane writes its own sector, 4 lines per row.
void test_regtile_store() {
    unsigned seen = 0;
    block_accesses(kernel_by_name("regtile"), 128, 0, 0, [&](const WarpAddrs& a, bool store) {
        if (!store || seen++) return;
        CHECK_EQ(coalesce(a).sectors, 32);
        CHECK_EQ(coalesce(a).lines, 8);
    });
    CHECK_EQ(seen, 8 * 64);  // 8 warps, 64 outputs per thread
}

// Volta: 2048 threads and 32 blocks per SM, 96 KB of shared memory.
void test_resident_blocks() {
    CHECK_EQ(resident_blocks(kernel_by_name("naive"), 2048, 32, 98304), 2);
    CHECK_EQ(resident_blocks(kernel_by_name("smem8"), 2048, 32, 98304), 32);
    CHECK_EQ(resident_blocks(kernel_by_name("smem32"), 2048, 32, 98304), 2);
    CHECK_EQ(resident_blocks(kernel_by_name("naive"), 1024, 16, 65536), 1);
    CHECK_EQ(resident_blocks(kernel_by_name("smem16"), 1024, 16, 4096), 2);
}

int main() {
    test_strides();
    test_misaligned();
    test_naive_block();
    test_smem32_n64();
    test_smem8();
    test_regtile_store();
    test_resident_blocks();
    if (failures == 0) std::printf("all tests passed\n");
    return failures ? 1 : 0;
}
