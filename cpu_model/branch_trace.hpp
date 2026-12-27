#pragma once

#include <algorithm>
#include <cstdint>


// ============================================================
// Conditional branches of matmul_tiled<TILE>() from src/matmul.cpp,
// in the order the core executes them. Calls branch(pc, taken).
//
// Every loop is bottom-tested, as compilers emit them: a loop that
// runs t times has one branch at the bottom, taken t-1 times and
// not taken once. The guards that skip a loop that runs 0 times
// are left out, since every loop here runs at least once. The
// min() bounds compile to selects, not branches.
//
// Two shapes of the j loop:
//
//   scalar   the source as written: one branch per FMA.
//
//   clang    what clang 18 -O3 makes of it for aarch64 (make asm).
//            The code is the same for every TILE, because the trip
//            count min(jj + TILE, N) - jj depends on N, which is a
//            run-time argument of benchmark<TILE>(). Per (i, k):
//              n < 16 ?           go straight to the scalar loop
//              B and C overlap ?  run-time alias check, never true
//              vector loop        16 floats (4 fmla) per iteration
//              n % 16 == 0 ?      skip the scalar remainder
//              scalar loop        1 float (fmadd) per iteration
//            So tiles under 16 never use the vector loop.
//
// Branch ids stand in for PCs.
// ============================================================

enum class LoopShape { scalar, clang };

enum BranchSite : unsigned {
    br_ii = 1, br_kk, br_jj, br_i, br_k,
    br_j,          // scalar shape: the j loop
    br_short,      // clang: n < 16
    br_alias,      // clang: rows of B and C overlap
    br_vec,        // clang: vector loop
    br_rem_none,   // clang: no scalar remainder
    br_rem,        // clang: scalar remainder loop
};

// One bottom-of-loop branch: taken while the loop goes on.
template <class F>
inline void loop_branch(F& branch, unsigned site, std::uint64_t next, std::uint64_t end) {
    branch(site, next < end);
}

template <class F>
void trace_branches(F&& branch, std::uint64_t N, std::uint64_t tile, LoopShape shape) {
    for (std::uint64_t ii = 0; ii < N; ii += tile) {
        for (std::uint64_t kk = 0; kk < N; kk += tile) {
            for (std::uint64_t jj = 0; jj < N; jj += tile) {
                const std::uint64_t i_end = std::min(ii + tile, N);
                const std::uint64_t k_end = std::min(kk + tile, N);
                const std::uint64_t n = std::min(jj + tile, N) - jj;

                for (std::uint64_t i = ii; i < i_end; i++) {
                    for (std::uint64_t k = kk; k < k_end; k++) {
                        if (shape == LoopShape::scalar) {
                            for (std::uint64_t j = 0; j < n; j++) loop_branch(branch, br_j, j + 1, n);
                        } else {
                            std::uint64_t start = 0;
                            branch(br_short, n < 16);
                            if (n >= 16) {
                                branch(br_alias, false);
                                const std::uint64_t iters = n / 16;
                                for (std::uint64_t v = 0; v < iters; v++)
                                    loop_branch(branch, br_vec, v + 1, iters);
                                branch(br_rem_none, n % 16 == 0);
                                start = iters * 16;
                            }
                            for (std::uint64_t j = start; j < n; j++) loop_branch(branch, br_rem, j + 1, n);
                        }
                        loop_branch(branch, br_k, k + 1, k_end);
                    }
                    loop_branch(branch, br_i, i + 1, i_end);
                }
                loop_branch(branch, br_jj, jj + tile, N);
            }
            loop_branch(branch, br_kk, kk + tile, N);
        }
        loop_branch(branch, br_ii, ii + tile, N);
    }
}
