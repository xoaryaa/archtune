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
