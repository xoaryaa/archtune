#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>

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
// `ld` is the allocated row length in elements. ld = N is what
// src/matmul.cpp does, ld > N pads every row.
//
// The traces take any layout with a(), b(), c() and the element
// sizes below; int8.hpp has one with 1-byte A and B.
// ============================================================

struct MatmulLayout {
    std::uint64_t N;
    std::uint64_t ld;

    static constexpr std::uint64_t ab_bytes = 4;  // element of A and B
    static constexpr std::uint64_t c_bytes = 4;   // element of C

    std::uint64_t bytes() const {
        // Large allocations start on a page boundary (16 KB on macOS).
        const std::uint64_t page = 16384;
        return (N * ld * 4 + page - 1) / page * page;
    }
    std::uint64_t a(std::uint64_t i, std::uint64_t k) const { return (i * ld + k) * 4; }
    std::uint64_t b(std::uint64_t k, std::uint64_t j) const { return bytes() + (k * ld + j) * 4; }
    std::uint64_t c(std::uint64_t i, std::uint64_t j) const { return 2 * bytes() + (i * ld + j) * 4; }
};

// The three memory instructions of the loop, standing in for their
// program counters. A plain Cache ignores them; the stride
// prefetcher in prefetch.hpp keeps one table entry per site.
enum Site : unsigned { site_a = 0, site_b = 1, site_c = 2 };

inline void touch(Cache& c, Site, std::uint64_t addr, bool write,
                  std::uint64_t count = 1) {
    c.access(addr, write, count);
}

// `max_run` caps how many j iterations are grouped. 1 = element by element.
// L1 is a Cache, or anything with config() and a touch() overload.
template <class L1, class Layout = MatmulLayout>
void trace_matmul(L1& l1, Layout m, std::uint64_t tile,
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
            touch(l1, site_a, m.a(i, k), false);

            std::uint64_t j = jj;
            while (j < j_end) {
                // Stop at whichever of B or C reaches its line end first.
                const std::uint64_t left_b = (line - m.b(k, j) % line) / m.ab_bytes;
                const std::uint64_t left_c = (line - m.c(i, j) % line) / m.c_bytes;
                const std::uint64_t run =
                    std::min({left_b, left_c, j_end - j, max_run});

                touch(l1, site_b, m.b(k, j), false, run);
                touch(l1, site_c, m.c(i, j), true, 2 * run);  // load + store

                // A prefetch issued by the first B or C access can land in
                // the other one's set. Element by element, both lines are
                // used again after it, so touch them once more (count 0)
                // to end the run with the same LRU order. A plain Cache
                // has no fills inside a run and doesn't need it.
                if constexpr (!std::is_same_v<L1, Cache>) {
                    if (run > 1) {
                        touch(l1, site_b, m.b(k, j), false, 0);
                        touch(l1, site_c, m.c(i, j), true, 0);
                    }
                }
                j += run;
            }
        }
    }
}


// `words` consecutive elements of `elem` bytes from `addr`, split
// where they cross a line, each piece sent as one weighted access.
inline void access_words(Cache& l1, std::uint64_t addr, std::uint64_t words,
                         bool write, std::uint64_t elem = 4) {
    const std::uint64_t line = l1.config().line_bytes;
    while (words > 0) {
        const std::uint64_t run = std::min(words, (line - addr % line) / elem);
        l1.access(addr, write, run);
        addr += run * elem;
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

template <class Layout = MatmulLayout>
void trace_matmul_regblock(Cache& l1, Layout m, std::uint64_t tile,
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
        for (std::uint64_t r = 0; r < mr; r++)
            access_words(l1, m.c(i + r, j), nr, false, m.c_bytes);

        for (std::uint64_t k = kk; k < kk + tile; k++) {
            for (std::uint64_t r = 0; r < mr; r++) l1.access(m.a(i + r, k), false);
            access_words(l1, m.b(k, j), nr, false, m.ab_bytes);
        }

        for (std::uint64_t r = 0; r < mr; r++)
            access_words(l1, m.c(i + r, j), nr, true, m.c_bytes);
    }
}
