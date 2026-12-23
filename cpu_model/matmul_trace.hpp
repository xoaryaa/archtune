#pragma once

#include <algorithm>
#include <cstdint>

#include "cache_sim.hpp"


// ============================================================
// Address trace of matmul_tiled<TILE>() from src/matmul.cpp.
//
// Same loop nest (ii, kk, jj tiles, then i-k-j). For each (i, k):
//
//   A[i][k]            one load, kept in a register for the j loop
//   B[k][j], C[i][j]   walked along j
//   C[i][j]            also stored
//
// The j loop only moves between two lines (one of B, one of C)
// until it crosses a line boundary, and with 2 or more ways they
// can't evict each other. So each such stretch is sent to the
// cache as one weighted access per array, which gives the same
// miss counts as going element by element (checked in the tests).
//
// `ld` is the allocated row length in floats. ld = N is what
// src/matmul.cpp does, ld > N pads every row.
// ============================================================

struct MatmulLayout {
    std::uint64_t N;
    std::uint64_t ld;

    std::uint64_t bytes() const {
        // Large allocations start on a page boundary (16 KB on macOS).
        const std::uint64_t page = 16384;
        return (N * ld * 4 + page - 1) / page * page;
    }
    std::uint64_t a(std::uint64_t i, std::uint64_t k) const { return (i * ld + k) * 4; }
    std::uint64_t b(std::uint64_t k, std::uint64_t j) const { return bytes() + (k * ld + j) * 4; }
    std::uint64_t c(std::uint64_t i, std::uint64_t j) const { return 2 * bytes() + (i * ld + j) * 4; }
};

// `max_run` caps how many j iterations are grouped. 1 = element by element.
inline void trace_matmul(Cache& l1, MatmulLayout m, std::uint64_t tile,
                         std::uint64_t max_run = UINT64_MAX) {
    const std::uint64_t N = m.N;
    const std::uint64_t line = l1.config().line_bytes;

    for (std::uint64_t ii = 0; ii < N; ii += tile)
    for (std::uint64_t kk = 0; kk < N; kk += tile)
    for (std::uint64_t jj = 0; jj < N; jj += tile) {
        const std::uint64_t i_end = std::min(ii + tile, N);
        const std::uint64_t k_end = std::min(kk + tile, N);
        const std::uint64_t j_end = std::min(jj + tile, N);

        for (std::uint64_t i = ii; i < i_end; i++)
        for (std::uint64_t k = kk; k < k_end; k++) {
            l1.access(m.a(i, k), false);

            std::uint64_t j = jj;
            while (j < j_end) {
                // Stop at whichever of B or C reaches its line end first.
                const std::uint64_t left_b = (line - m.b(k, j) % line) / 4;
                const std::uint64_t left_c = (line - m.c(i, j) % line) / 4;
                const std::uint64_t run =
                    std::min({left_b, left_c, j_end - j, max_run});

                l1.access(m.b(k, j), false, run);
                l1.access(m.c(i, j), true, 2 * run);  // load + store
                j += run;
            }
        }
    }
}


// `words` consecutive floats from `addr`, split where they cross a
// line, each piece sent as one weighted access.
inline void access_words(Cache& l1, std::uint64_t addr, std::uint64_t words,
                         bool write) {
    const std::uint64_t line = l1.config().line_bytes;
    while (words > 0) {
        const std::uint64_t run = std::min(words, (line - addr % line) / 4);
        l1.access(addr, write, run);
        addr += run * 4;
        words -= run;
    }
}

// ============================================================
// Register-blocked variant of the same tiled loop nest. This is
// NOT what src/matmul.cpp does yet; it is the "register-blocked
// microkernel" on the roadmap, modelled ahead of writing it.
//
// Inside each (ii, kk, jj) tile, an mr x nr block of C is loaded
// into registers, then for every k in the tile:
//
//   A[i..i+mr][k]      mr loads, one per row
//   B[k][j..j+nr]      nr loads along a row
//   mr * nr FMAs, all on registers
//
// and the block is stored once at the end of the tile. Per FMA
// that is 1/nr + 1/mr + 2/tile L1 accesses, against about 3 for
// the i-k-j loop, which loads and stores C on every FMA.
// ============================================================

inline void trace_matmul_regblock(Cache& l1, MatmulLayout m, std::uint64_t tile,
                                  std::uint64_t mr, std::uint64_t nr) {
    const std::uint64_t N = m.N;
    if (tile == 0 || mr == 0 || nr == 0 || N % tile || tile % mr || tile % nr) {
        throw std::invalid_argument("need tile | N, mr | tile and nr | tile");
    }

    for (std::uint64_t ii = 0; ii < N; ii += tile)
    for (std::uint64_t kk = 0; kk < N; kk += tile)
    for (std::uint64_t jj = 0; jj < N; jj += tile)
    for (std::uint64_t i = ii; i < ii + tile; i += mr)
    for (std::uint64_t j = jj; j < jj + tile; j += nr) {
        for (std::uint64_t r = 0; r < mr; r++) access_words(l1, m.c(i + r, j), nr, false);

        for (std::uint64_t k = kk; k < kk + tile; k++) {
            for (std::uint64_t r = 0; r < mr; r++) l1.access(m.a(i + r, k), false);
            access_words(l1, m.b(k, j), nr, false);
        }

        for (std::uint64_t r = 0; r < mr; r++) access_words(l1, m.c(i + r, j), nr, true);
    }
}
