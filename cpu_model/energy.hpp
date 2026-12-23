#pragma once

#include <cmath>
#include <cstdint>

#include "cache_sim.hpp"


// ============================================================
// Energy of the matmul, counted from the cache model's traffic.
//
// Each level is charged for the data it delivers:
//
//   compute    one fp32 FMA per multiply-add
//   registers  4 per FMA (3 operand reads, 1 write), plus 1 per
//              L1 access (a load writes a register, a store
//              reads one)
//   L1         one 32-bit word per L1 access
//   L2         one line per L1 fill or L1 writeback
//   DRAM       one line per L2 fill or L2 writeback
//
// Writebacks include a final flush of both caches, so every store
// to C ends up in DRAM.
//
// Default costs are 45 nm figures from Horowitz, "Computing's
// energy problem" (ISSCC 2014): fp32 multiply 3.7 pJ + add 0.9 pJ,
// a 64-bit read from an 8 KB / 32 KB / 1 MB SRAM 10 / 20 / 100 pJ,
// DRAM 1.3-2.6 nJ per 64 bits (2 nJ used here). Those three SRAM
// points follow 10 pJ * sqrt(size / 8 KB) closely, and that fit
// gives the register file (1 KB assumed), the 128 KB L1 and the
// 16 MB L2. An M4 is built in a 3 nm process, so its absolute
// numbers are several times lower; the ratios between levels are
// what this is good for.
//
// Not modelled: leakage and clock power, instruction fetch and
// decode, SIMD (energy is charged per bit, so a 128-bit load costs
// four 32-bit ones), tag checks, the interconnect between L2 and
// DRAM, DRAM refresh and row activations.
// ============================================================

// Fit to Horowitz's three SRAM points, pJ per 64 bits.
inline double sram_pj_per_64b(double bytes) {
    return 10.0 * std::sqrt(bytes / 8192.0);
}

struct EnergyTable {
    double fma_pj;        // one fp32 multiply-add
    double reg_pj;        // one 32-bit register read or write
    double l1_pj;         // one 32-bit word read or written in L1
    double l2_line_pj;    // one line moved between L1 and L2
    double dram_line_pj;  // one line moved between L2 and DRAM
};

inline EnergyTable default_energy(const CacheConfig& l1, const CacheConfig& l2,
                                  double reg_file_bytes = 1024) {
    const double words64 = l1.line_bytes / 8.0;  // per line
    return {
        3.7 + 0.9,
        sram_pj_per_64b(reg_file_bytes) / 2,
        sram_pj_per_64b(double(l1.size_bytes)) / 2,
        sram_pj_per_64b(double(l2.size_bytes)) * words64,
        2000.0 * words64,
    };
}

struct Traffic {
    std::uint64_t fma = 0;
    std::uint64_t reg = 0;
    std::uint64_t l1_words = 0;
    std::uint64_t l2_lines = 0;
    std::uint64_t dram_lines = 0;
};

// Call after the trace has run. Flushes both caches.
inline Traffic count_traffic(Cache& l1, Cache& l2, std::uint64_t fma) {
    l1.flush();
    l2.flush();
    Traffic t;
    t.fma = fma;
    t.l1_words = l1.stats().accesses;
    t.reg = 4 * fma + t.l1_words;
    t.l2_lines = l1.stats().misses() + l1.stats().writebacks;
    t.dram_lines = l2.stats().misses() + l2.stats().writebacks;
    return t;
}

struct Energy {
    double compute = 0, reg = 0, l1 = 0, l2 = 0, dram = 0;  // pJ

    double total() const { return compute + reg + l1 + l2 + dram; }
    // Everything except the arithmetic itself.
    double movement() const { return total() - compute; }
};

inline Energy energy_of(const Traffic& t, const EnergyTable& e) {
    return {
        t.fma * e.fma_pj,
        t.reg * e.reg_pj,
        t.l1_words * e.l1_pj,
        t.l2_lines * e.l2_line_pj,
        t.dram_lines * e.dram_line_pj,
    };
}
