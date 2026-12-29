#include <cmath>
#include <cstdio>

#include "roofline.hpp"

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

#define CHECK_NEAR(got, want)                                                \
    do {                                                                     \
        const double g_ = (got), w_ = (want);                                \
        if (std::fabs(g_ - w_) > 1e-9 * std::fabs(w_) + 1e-12) {            \
            std::printf("FAIL %s:%d  %s = %.12g, want %.12g\n",              \
                        __FILE__, __LINE__, #got, g_, w_);                   \
            failures++;                                                      \
        }                                                                    \
    } while (0)


void test_peak() {
    // 40 SMs x 64 lanes x 2 FLOP x 1.59 GHz.
    CHECK_NEAR(t4::peak_flops(), 40.0 * 64 * 2 * 1.59e9);
}

void test_resident_blocks() {
    // regtile: 131 registers x 32 lanes = 4192, rounded up to 4352 (17 x 256).
    // 65536 / 4352 = 15 warps, and a block is 8 warps: 1 block, though
    // threads (1024 / 256) would allow 4 and shared memory 8.
    CHECK_EQ(t4_resident_blocks(kernel_by_name("regtile")), 1);
    // naive: 49 x 32 = 1568 -> 1792, 36 warps by registers; 1024 threads allow 1 block.
    CHECK_EQ(t4_resident_blocks(kernel_by_name("naive")), 1);
    CHECK_EQ(t4_resident_blocks(kernel_by_name("smem32")), 1);
    // smem16: 256 threads, 4 by threads; registers would allow 6.
    CHECK_EQ(t4_resident_blocks(kernel_by_name("smem16")), 4);
    // smem8: 64 threads, 16 by threads and by the block limit.
    CHECK_EQ(t4_resident_blocks(kernel_by_name("smem8")), 16);
    CHECK_EQ(t4_resident_blocks(kernel_by_name("smem_rt8")), 16);
}

void test_dram_traffic_by_hand() {
    // smem32 at N=64: 2 x 2 blocks. A band is 32 rows x 64 floats = 8192 bytes,
    // and C is 64 x 64 x 4 = 16384 bytes.
    const Kernel k = kernel_by_name("smem32");
    const DramTraffic one = dram_traffic(k, 64, 1);
    CHECK_NEAR(one.no_sharing, 4 * 2 * 8192.0 + 16384);
    CHECK_NEAR(one.waves, one.no_sharing);          // one block per wave shares nothing
    CHECK_NEAR(one.compulsory, 3 * 16384.0);
    // Two blocks per wave: blocks 0 and 1 share their row of A, so 3 bands, twice.
    CHECK_NEAR(dram_traffic(k, 64, 2).waves, 6 * 8192.0 + 16384);
    // The whole grid in one wave reads each matrix exactly once.
    CHECK_NEAR(dram_traffic(k, 64, 4).waves, one.compulsory);
    // One wave step is 3 bands x 32 values of k x 4 bytes, here for 2 blocks.
    CHECK_NEAR(dram_traffic(k, 64, 2).wave_step_bytes, 3 * 32 * 32 * 4.0);
}

void test_no_sharing_matches_coalescing_model() {
    // "No sharing" must be what coalescing.hpp's L1 sends to L2 for one
    // block, times the number of blocks, plus C written back once.
    const unsigned N = 256;
    for (const char* name : {"naive_uncoalesced", "naive", "smem8", "smem16", "smem32", "regtile"}) {
        const Kernel k = kernel_by_name(name);
        const Traffic t = grid_traffic(k, N, 1, 1);
        const double blocks = double(grid_width(k, N)) * grid_width(k, N);
        const double want = blocks * t.load_misses * SECTOR_BYTES + double(N) * N * WORD_BYTES;
        CHECK_NEAR(dram_traffic(k, N, 1).no_sharing, want);
    }
}

void test_smem_cycles() {
    // smem<32>: per k, one 1-word read of B (1 cycle) and a quarter of a
    // broadcast 4-word read of A (1 cycle per 4 k), plus 2 writes per 32 k.
    CHECK_NEAR(smem_cycles_per_warp_fma(kernel_by_name("smem32")), 1.25 + 2.0 / 32);
    CHECK_NEAR(smem_cycles_per_warp_fma(kernel_by_name("smem8")), 1.25 + 2.0 / 8);
    // smem_rt: two 1-word reads per k.
    CHECK_NEAR(smem_cycles_per_warp_fma(kernel_by_name("smem_rt32")), 2 + 2.0 / 32);
    // regtile: 104 cycles per warp for 512 FMAs (README, bank conflict table).
    CHECK_NEAR(smem_cycles_per_warp_fma(kernel_by_name("regtile")), 104.0 / 512);
    CHECK_NEAR(smem_cycles_per_warp_fma(kernel_by_name("naive")), 0);
}

void test_ceilings() {
    // N=4096: 4096^3 / 32 warp FMAs, 2 per cycle per SM, 40 SMs at 1.59 GHz.
    const double fma = 4096.0 * 4096 * 4096 / 32 / 2 / (40 * 1.59e9);
    const Ceilings c = t4_ceilings(kernel_by_name("smem32"), 4096);
    CHECK_NEAR(c.fma, fma);
    CHECK_NEAR(c.smem, fma * 2 * (1.25 + 2.0 / 32));
    // 128 x 128 blocks of A and B bands: 1024 blocks x 2 x 128 x 4096 x 4 bytes, plus C.
    const Ceilings r = t4_ceilings(kernel_by_name("regtile"), 4096);
    CHECK_NEAR(r.dram_no_sharing, (1024 * 2 * 128 * 4096 * 4.0 + 4096.0 * 4096 * 4) / 320e9);
    CHECK_NEAR(r.bound(), r.fma);  // regtile's highest roof is the FMA one
}

int main() {
    test_peak();
    test_resident_blocks();
    test_dram_traffic_by_hand();
    test_no_sharing_matches_coalescing_model();
    test_smem_cycles();
    test_ceilings();
    if (failures == 0) std::printf("test_roofline: all passed\n");
    return failures == 0 ? 0 : 1;
}
