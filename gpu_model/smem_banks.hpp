#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>

#include "../cuda/smem_layout.hpp"


// ============================================================
// Shared-memory bank conflicts of the tiled kernels in
// cuda/matmul_gpu.cu.
//
// Shared memory has 32 banks of 4-byte words. A bank returns one
// word per cycle, and every lane that wants that same word gets it
// (broadcast). So a warp access takes as many cycles as the most
// DISTINCT words it needs from one bank, and anything past the
// first cycle is a conflict cycle.
//
// A lane loads `width` neighbouring words at once. GPGPU-Sim runs PTX,
// where every load in these kernels is 1 word. On a real GPU, ptxas
// merges most of them into 4-word loads (see lds_width.py).
//
// Each trace_ function repeats the index expressions of one
// kernel for every warp of one block, for one step of its k loop.
// Every block and every step does the same accesses, so the totals
// are one step multiplied out.
//
// Not modelled: timing. Conflict cycles are cycles the
// shared-memory unit is busy, not time added to the kernel. The
// 1-word case is checked against simulator logs. That a 4-word load
// follows the same one-word-per-bank rule is my assumption.
// ============================================================

constexpr unsigned LANES = 32;
constexpr unsigned BANKS = 32;

// First word each lane of a warp accesses.
using WarpWords = std::array<unsigned, LANES>;

inline unsigned access_cycles(const WarpWords& first, unsigned width = 1) {
    std::set<unsigned> words;
    for (unsigned f : first) {
        for (unsigned i = 0; i < width; i++) words.insert(f + i);
    }
    std::array<unsigned, BANKS> per_bank{};
    for (unsigned w : words) per_bank[w % BANKS]++;
    return *std::max_element(per_bank.begin(), per_bank.end());
}

struct Tally {
    std::uint64_t insts = 0;   // warp instructions
    std::uint64_t cycles = 0;  // cycles they keep the banks busy

    std::uint64_t conflicts() const { return cycles - insts; }

    // `word_of(tid)` is the first word thread tid accesses.
    template <class F>
    void warp(unsigned first_tid, F word_of, unsigned width = 1) {
        WarpWords words;
        for (unsigned l = 0; l < LANES; l++) words[l] = word_of(first_tid + l);
        insts++;
        cycles += access_cycles(words, width);
    }
};

struct KernelTally {
    Tally write_a, write_b, read_a, read_b;

    std::uint64_t insts() const {
        return write_a.insts + write_b.insts + read_a.insts + read_b.insts;
    }
    std::uint64_t cycles() const {
        return write_a.cycles + write_b.cycles + read_a.cycles + read_b.cycles;
    }
    std::uint64_t conflicts() const { return cycles() - insts(); }
};


// matmul_smem<TILE>, and matmul_smem_rt, which does the same accesses.
// As and Bs start at multiples of 32 words, so each can be traced from 0.
inline KernelTally trace_smem(unsigned tile) {
    KernelTally t;
    for (unsigned warp = 0; warp < tile * tile; warp += LANES) {
        auto own = [&](unsigned tid) { return tid; };  // [ty][tx]
        t.write_a.warp(warp, own);
        t.write_b.warp(warp, own);
        for (unsigned k = 0; k < tile; k++) {
            t.read_a.warp(warp, [&](unsigned tid) { return tid / tile * tile + k; });
            t.read_b.warp(warp, [&](unsigned tid) { return k * tile + tid % tile; });
        }
    }
    return t;
}

// matmul_regtile with the sizes main() launches. Neighbouring words are
// 4 values of k in A and 4 values of j in B.
constexpr unsigned BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
constexpr unsigned REGTILE_THREADS = BM * BN / (TM * TN);

inline KernelTally trace_regtile(unsigned pad, unsigned width) {
    constexpr unsigned STRIDE_A = REGTILE_THREADS / BK;
    constexpr unsigned STRIDE_B = REGTILE_THREADS / BN;

    KernelTally t;
    for (unsigned warp = 0; warp < REGTILE_THREADS; warp += LANES) {
        for (unsigned off = 0; off < BM; off += STRIDE_A) {
            t.write_a.warp(warp, [&](unsigned tid) {
                return smem_slot((tid / BK + off) * BK + tid % BK, pad);
            });
        }
        for (unsigned off = 0; off < BK; off += STRIDE_B) {
            t.write_b.warp(warp, [&](unsigned tid) {
                return smem_slot((tid / BN + off) * BN + tid % BN, pad);
            });
        }
        for (unsigned i = 0; i < TM; i++) {
            for (unsigned k = 0; k < BK; k += width) {
                t.read_a.warp(warp, [&](unsigned tid) {
                    const unsigned thread_row = tid / (BN / TN);
                    return smem_slot(thread_row * TM * BK, i * BK + k, pad);
                }, width);
            }
        }
        for (unsigned k = 0; k < BK; k++) {
            for (unsigned j = 0; j < TN; j += width) {
                t.read_b.warp(warp, [&](unsigned tid) {
                    const unsigned thread_col = tid % (BN / TN);
                    return smem_slot(thread_col * TN, k * BN + j, pad);
                }, width);
            }
        }
    }
    return t;
}
