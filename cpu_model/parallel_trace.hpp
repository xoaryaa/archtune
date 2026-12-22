#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "matmul_trace.hpp"
#include "mesi.hpp"


// ============================================================
// The tiled matmul of src/matmul.cpp split over several cores.
//
// Each core runs the same ii, kk, jj loop nest, but only over the
// ii tiles and jj tiles it owns (all kk are done by every core, so
// no two cores ever add into the same C element):
//
//   rows          core t owns a contiguous block of ii tiles
//                 (like `#pragma omp parallel for` on the ii loop)
//   cols          core t owns a contiguous block of jj tiles
//   cols-cyclic   jj tiles are dealt out t, t+T, t+2T, ...
//                 (like `schedule(static, 1)` on the jj loop)
//
// Access stream per (i, k) is the one in matmul_trace.hpp: A[i][k]
// once, then B and C walked along j in runs that stop at a line
// end or the tile end (`max_run` caps them; 1 = element by element).
// ============================================================

enum class Split { rows, cols, cols_cyclic };

inline const char* split_name(Split s) {
    return s == Split::rows ? "rows" : s == Split::cols ? "cols" : "cols-cyclic";
}

struct Access {
    std::uint64_t addr;
    std::uint64_t words;
    std::uint64_t reps;
    bool write;
};

class CoreTrace {
public:
    CoreTrace(MatmulLayout m, std::uint64_t tile, std::uint64_t line_bytes,
              Split split, int core, int cores, std::uint64_t max_run = UINT64_MAX)
        : m_(m), tile_(tile), line_(line_bytes), max_run_(max_run) {
        const std::uint64_t tiles = (m.N + tile - 1) / tile;
        auto block = [&](std::vector<std::uint64_t>& v) {
            const std::uint64_t lo = tiles * core / cores, hi = tiles * (core + 1) / cores;
            for (std::uint64_t t = lo; t < hi; t++) v.push_back(t * tile);
        };
        auto all = [&](std::vector<std::uint64_t>& v) {
            for (std::uint64_t t = 0; t < tiles; t++) v.push_back(t * tile);
        };
        if (split == Split::rows) { block(ii_); all(jj_); }
        if (split == Split::cols) { all(ii_); block(jj_); }
        if (split == Split::cols_cyclic) {
            all(ii_);
            for (std::uint64_t t = core; t < tiles; t += cores) jj_.push_back(t * tile);
        }
        done_ = ii_.empty() || jj_.empty();
        if (!done_) start_tile();
    }

    // Next access of this core; false when it has no work left.
    bool next(Access& out) {
        while (!done_) {
            if (phase_ == Phase::A) {
                out = {m_.a(i_, k_), 1, 1, false};
                phase_ = Phase::B;
                j_ = jj();
                return true;
            }
            if (phase_ == Phase::B) {
                if (j_ >= j_end()) { next_ik(); continue; }
                const std::uint64_t left_b = (line_ - m_.b(k_, j_) % line_) / 4;
                const std::uint64_t left_c = (line_ - m_.c(i_, j_) % line_) / 4;
                run_ = std::min({left_b, left_c, j_end() - j_, max_run_});
                out = {m_.b(k_, j_), run_, 1, false};
                phase_ = Phase::C;
                return true;
            }
            out = {m_.c(i_, j_), run_, 2, true};  // load + store
            j_ += run_;
            phase_ = Phase::B;
            return true;
        }
        return false;
    }

private:
    enum class Phase { A, B, C };

    std::uint64_t ii() const { return ii_[ii_idx_]; }
    std::uint64_t jj() const { return jj_[jj_idx_]; }
    std::uint64_t i_end() const { return std::min(ii() + tile_, m_.N); }
    std::uint64_t k_end() const { return std::min(kk_ + tile_, m_.N); }
    std::uint64_t j_end() const { return std::min(jj() + tile_, m_.N); }

    void start_tile() { i_ = ii(); k_ = kk_; phase_ = Phase::A; }

    void next_ik() {
        phase_ = Phase::A;
        if (++k_ < k_end()) return;
        k_ = kk_;
        if (++i_ < i_end()) return;
        // Tile done: next jj, then next kk, then next ii (src/matmul.cpp order).
        if (++jj_idx_ == jj_.size()) {
            jj_idx_ = 0;
            kk_ += tile_;
            if (kk_ >= m_.N) {
                kk_ = 0;
                if (++ii_idx_ == ii_.size()) { done_ = true; return; }
            }
        }
        start_tile();
    }

    MatmulLayout m_;
    std::uint64_t tile_, line_, max_run_;
    std::vector<std::uint64_t> ii_, jj_;
    std::size_t ii_idx_ = 0, jj_idx_ = 0;
    std::uint64_t kk_ = 0, i_ = 0, k_ = 0, j_ = 0, run_ = 0;
    Phase phase_ = Phase::A;
    bool done_ = false;
};

// Runs all cores in lockstep: each core issues one access per turn,
// in core order, until every core is done. Real cores drift apart,
// so this is one plausible interleaving, not a bound.
inline void run_parallel_matmul(MesiSystem& sys, MatmulLayout m, std::uint64_t tile,
                                Split split, std::uint64_t max_run = UINT64_MAX) {
    std::vector<CoreTrace> traces;
    for (int c = 0; c < sys.cores(); c++) {
        traces.emplace_back(m, tile, sys.config().line_bytes, split, c, sys.cores(), max_run);
    }
    for (bool any = true; any;) {
        any = false;
        for (int c = 0; c < sys.cores(); c++) {
            Access a;
            if (!traces[c].next(a)) continue;
            sys.access(c, a.addr, a.write, a.words, a.reps);
            any = true;
        }
    }
}
