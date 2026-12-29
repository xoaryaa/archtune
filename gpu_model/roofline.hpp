#pragma once

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>

#include "coalescing.hpp"
#include "smem_banks.hpp"


// ============================================================
// A roofline for the T4, to ask which of the measured kernels are
// limited by memory.
//
// For each kernel and N this works out what it has to move and how
// long that takes at the T4's peak rates:
//   FMA      N^3 FMAs, 64 FP32 lanes per SM (2 warp FMAs per cycle)
//   DRAM     bytes between L2 and DRAM, at 320 GB/s
//   shared   bank cycles from smem_banks.hpp, 1 warp access per cycle
// The largest of these is the time the kernel could take if
// nothing else got in the way. The measured time divided by it says
// how far away from that the kernel is.
//
// DRAM traffic depends on how much the blocks share through L2, which
// depends on timing. So it comes as two estimates:
//   no sharing  every block reads its own rows of A and columns of B
//               from DRAM. Each block's own reuse stays on chip
//               (coalescing.hpp's L2 sectors).
//   waves       the blocks resident at once run in lockstep through k
//               and read everything they share from DRAM once. Blocks
//               of different waves share nothing.
// Real runs should land between them. A cache could beat "waves" if
// a later wave finds an A row the previous one left in L2, so it is
// an estimate, not a bound. Compulsory traffic (every matrix once)
// is the real floor.
//
// Blocks are dispatched in blockIdx order, x fastest, which is what
// the hardware does in practice but isn't documented.
//
// Not modelled: instruction issue, latency, barriers, the L1's own
// throughput, and clocks. The T4 is rated at 1590 MHz boost but can
// run slower under load, and the clock wasn't recorded during the
// timed runs. A lower clock would make every SM-side share below
// larger.
// ============================================================

namespace t4 {
constexpr unsigned SMS = 40;
constexpr double CLOCK_HZ = 1.59e9;
constexpr unsigned WARP_FMA_PER_CYCLE = 2;  // 64 FP32 lanes per SM
constexpr double DRAM_BYTES_PER_S = 320e9;
constexpr double L2_BYTES = 4.0 * 1024 * 1024;
// sm_75 limits per SM (CUDA occupancy calculator).
constexpr unsigned MAX_THREADS = 1024;
constexpr unsigned MAX_BLOCKS = 16;
constexpr unsigned REGISTERS = 65536;
constexpr unsigned REG_UNIT = 256;  // registers are given to a warp in units of 256
constexpr unsigned SMEM_BYTES = 65536;

constexpr double peak_flops() { return 2.0 * SMS * WARP * WARP_FMA_PER_CYCLE * CLOCK_HZ; }
}  // namespace t4

// Registers per thread from ptxas for sm_75 (nvcc 12.0.140, `make regs`).
// smem32's 42 matches the Nsight profile of the binary that ran on the T4.
inline unsigned registers_sm75(const std::string& name) {
    if (name == "regtile") return 131;
    if (name == "smem32") return 42;
    if (name == "smem16") return 39;
    if (name == "smem8") return 38;
    return 49;  // naive, naive_uncoalesced, smem_rt
}

// Blocks one SM holds at once: coalescing.hpp's limits plus registers.
inline unsigned t4_resident_blocks(const Kernel& k) {
    const unsigned warps = k.threads / WARP;
    const unsigned per_warp = (registers_sm75(k.name) * WARP + t4::REG_UNIT - 1) / t4::REG_UNIT * t4::REG_UNIT;
    const unsigned by_regs = t4::REGISTERS / per_warp / warps;
    return std::min(by_regs, resident_blocks(k, t4::MAX_THREADS, t4::MAX_BLOCKS, t4::SMEM_BYTES));
}

struct DramTraffic {
    double no_sharing = 0;   // bytes
    double waves = 0;
    double compulsory = 0;
    double wave_step_bytes = 0;  // largest working set of one wave for one tile of k
};

// Every kernel's block reads a tile-wide band of rows of A and of
// columns of B across all of k, and writes its tile of C once.
inline DramTraffic dram_traffic(const Kernel& k, unsigned N, unsigned blocks_per_wave) {
    const unsigned T = k.tile, gx = grid_width(k, N);
    const std::uint64_t blocks = std::uint64_t(gx) * gx;
    const double band = double(T) * N * WORD_BYTES;  // one block row of A or column of B
    const double c_bytes = double(N) * N * WORD_BYTES;
    const unsigned bk = k.name == "regtile" ? BK : T;  // k per step of the main loop

    DramTraffic d;
    d.compulsory = 3 * c_bytes;
    d.no_sharing = blocks * 2 * band + c_bytes;
    d.waves = c_bytes;
    for (std::uint64_t first = 0; first < blocks; first += blocks_per_wave) {
        std::set<unsigned> rows, cols;
        for (std::uint64_t b = first; b < std::min(blocks, first + blocks_per_wave); b++) {
            rows.insert(unsigned(b / gx));
            cols.insert(unsigned(b % gx));
        }
        const double bands = double(rows.size() + cols.size());
        d.waves += bands * band;
        d.wave_step_bytes = std::max(d.wave_step_bytes, bands * T * bk * WORD_BYTES);
    }
    return d;
}

// Shared-memory bank cycles per warp FMA instruction, with the load
// widths ptxas picks for sm_75 (results/lds_width_sm75.txt):
//   smem<T>   A[ty][k..k+3] in one 4-word load, B[k][tx] one word
//   smem_rt   one word each, ptxas can't prove the alignment
//   regtile   4-word loads of A and B
// Each k step also writes one word of A and one of B per thread.
inline double smem_cycles_per_warp_fma(const Kernel& k) {
    if (k.name.rfind("naive", 0) == 0) return 0;
    if (k.name == "regtile") {
        return double(trace_regtile(0, 4).cycles()) / (REGTILE_THREADS / LANES * TM * TN * BK);
    }
    const unsigned T = k.tile;
    if (k.name.rfind("smem_rt", 0) == 0) {
        return double(trace_smem(T).cycles()) / (T * T / LANES * T);
    }
    Tally t;
    for (unsigned warp = 0; warp < T * T; warp += LANES) {
        auto own = [&](unsigned tid) { return tid; };
        t.warp(warp, own);
        t.warp(warp, own);
        for (unsigned kk = 0; kk < T; kk += 4)
            t.warp(warp, [&](unsigned tid) { return tid / T * T + kk; }, 4);
        for (unsigned kk = 0; kk < T; kk++)
            t.warp(warp, [&](unsigned tid) { return kk * T + tid % T; });
    }
    return double(t.cycles) / (T * T / LANES * T);
}

// Seconds each resource needs at its peak rate.
struct Ceilings {
    double fma = 0, dram_no_sharing = 0, dram_waves = 0, smem = 0;
    double bound() const { return std::max({fma, dram_no_sharing, smem}); }
};

inline Ceilings t4_ceilings(const Kernel& k, unsigned N) {
    const double warp_fmas = double(N) * N * N / WARP;
    const double sm_cycles = t4::SMS * t4::CLOCK_HZ;
    const DramTraffic d = dram_traffic(k, N, t4::SMS * t4_resident_blocks(k));
    Ceilings c;
    c.fma = warp_fmas / t4::WARP_FMA_PER_CYCLE / sm_cycles;
    c.dram_no_sharing = d.no_sharing / t4::DRAM_BYTES_PER_S;
    c.dram_waves = d.waves / t4::DRAM_BYTES_PER_S;
    c.smem = warp_fmas * smem_cycles_per_warp_fma(k) / sm_cycles;
    return c;
}
