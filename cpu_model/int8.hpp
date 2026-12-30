#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "energy.hpp"
#include "matmul_trace.hpp"


// ============================================================
// INT8 matmul against fp32: accuracy, traffic and energy.
//
// Quantization is symmetric with one fp32 scale per group:
//
//   scale = max|x| / 127,   q = clamp(round(x / scale), -127, 127)
//
// -128 is left out, as in rtl/mac.sv's worst case that saves an
// accumulator bit. Products are summed exactly in int32 and C is
// rebuilt as scale_a * scale_b * sum. A scale can only be pulled
// out of the sum over k if it doesn't depend on k, so A gets one
// per tensor or per row and B one per tensor or per column.
//
// For traffic, A and B are stored as int8 and C as the int32 sums,
// because C is a running sum across k tiles and has to stay exact
// until the last one. The cache model replays the same loop nests
// as for fp32 with these element sizes.
//
// Energy follows energy.hpp, charged per bit: an int8 load costs a
// quarter of a 32-bit one in registers and L1. Each MAC reads two
// 8-bit operands and reads and writes a 32-bit sum. Compute is
// Horowitz's 45 nm 8-bit multiply (0.2 pJ) plus 32-bit add
// (0.1 pJ).
//
// Not modelled: quantizing A and B and rescaling C (O(N^2) work
// against O(N^3)), dot-product instructions that add four products
// before touching the sum, and the SIMD width.
// ============================================================

// The same address map as MatmulLayout with 1-byte A and B.
struct Int8Layout {
    std::uint64_t N;
    std::uint64_t ld;

    static constexpr std::uint64_t ab_bytes = 1;
    static constexpr std::uint64_t c_bytes = 4;

    static std::uint64_t pages(std::uint64_t bytes) {
        const std::uint64_t page = 16384;
        return (bytes + page - 1) / page * page;
    }
    std::uint64_t ab_size() const { return pages(N * ld * ab_bytes); }
    std::uint64_t a(std::uint64_t i, std::uint64_t k) const { return (i * ld + k) * ab_bytes; }
    std::uint64_t b(std::uint64_t k, std::uint64_t j) const {
        return ab_size() + (k * ld + j) * ab_bytes;
    }
    std::uint64_t c(std::uint64_t i, std::uint64_t j) const {
        return 2 * ab_size() + (i * ld + j) * c_bytes;
    }
};


// ---------- quantization and the int8 matmul ----------

inline float int8_scale(float max_abs) { return max_abs > 0 ? max_abs / 127.0f : 1.0f; }

inline std::int8_t quantize(float x, float scale) {
    const long q = std::lround(x / scale);
    return std::int8_t(std::clamp(q, -127L, 127L));
}

enum class Granularity { tensor, channel };  // channel: rows of A, columns of B

// Row-major N x N matrix. per_row picks rows (for A) or columns (for B).
inline std::vector<float> scales_of(const std::vector<float>& x, std::uint64_t N,
                                    Granularity g, bool per_row) {
    std::vector<float> max_abs(g == Granularity::tensor ? 1 : N, 0.0f);
    for (std::uint64_t r = 0; r < N; r++)
        for (std::uint64_t c = 0; c < N; c++) {
            float& m = max_abs[g == Granularity::tensor ? 0 : (per_row ? r : c)];
            m = std::max(m, std::fabs(x[r * N + c]));
        }
    for (float& m : max_abs) m = int8_scale(m);
    return max_abs;
}

// C = A * B through int8, i-k-j order like src/matmul.cpp.
inline std::vector<float> matmul_int8(const std::vector<float>& A,
                                      const std::vector<float>& B,
                                      std::uint64_t N, Granularity g) {
    // The largest sum is 127 * 127 * N, which must fit in int32.
    if (N > 133144) throw std::invalid_argument("int32 sum can overflow");

    const auto sa = scales_of(A, N, g, true);
    const auto sb = scales_of(B, N, g, false);
    auto s = [&](const std::vector<float>& v, std::uint64_t i) {
        return v.size() == 1 ? v[0] : v[i];
    };

    std::vector<std::int8_t> qa(N * N), qb(N * N);
    for (std::uint64_t r = 0; r < N; r++)
        for (std::uint64_t c = 0; c < N; c++) {
            qa[r * N + c] = quantize(A[r * N + c], s(sa, r));  // A by row
            qb[r * N + c] = quantize(B[r * N + c], s(sb, c));  // B by column
        }

    std::vector<std::int32_t> acc(N * N, 0);
    for (std::uint64_t i = 0; i < N; i++)
        for (std::uint64_t k = 0; k < N; k++) {
            const std::int32_t a = qa[i * N + k];
            for (std::uint64_t j = 0; j < N; j++) acc[i * N + j] += a * qb[k * N + j];
        }

    std::vector<float> C(N * N);
    for (std::uint64_t i = 0; i < N; i++)
        for (std::uint64_t j = 0; j < N; j++)
            C[i * N + j] = s(sa, i) * s(sb, j) * float(acc[i * N + j]);
    return C;
}

// The fp32 loop of src/matmul.cpp. Tiling doesn't change the order
// in which each C[i][j] adds its terms (k ascending), so neither
// does it change the rounding.
template <class T>
std::vector<T> matmul_ikj(const std::vector<float>& A, const std::vector<float>& B,
                          std::uint64_t N) {
    std::vector<T> C(N * N, T(0));
    for (std::uint64_t i = 0; i < N; i++)
        for (std::uint64_t k = 0; k < N; k++) {
            const T a = A[i * N + k];
            for (std::uint64_t j = 0; j < N; j++) C[i * N + j] += a * T(B[k * N + j]);
        }
    return C;
}

struct ErrorStats {
    double rel_fro;    // ||C - ref|| / ||ref||, Frobenius norms
    double max_rel;    // largest |C - ref| over the rms of ref
};

inline ErrorStats error_of(const std::vector<float>& C, const std::vector<double>& ref) {
    double err2 = 0, ref2 = 0, worst = 0;
    for (std::size_t i = 0; i < C.size(); i++) {
        const double d = double(C[i]) - ref[i];
        err2 += d * d;
        ref2 += ref[i] * ref[i];
        worst = std::max(worst, std::fabs(d));
    }
    if (ref2 == 0) return {std::sqrt(err2), worst};
    return {std::sqrt(err2 / ref2), worst / std::sqrt(ref2 / double(C.size()))};
}


// ---------- traffic and energy ----------

// The cache model counts L1 accesses but not by array, and int8
// needs them apart because A and B are narrower than C. Both loop
// nests make a fixed number per array (see matmul_trace.hpp).
struct SiteCounts {
    std::uint64_t a, b, c;  // C counts its load and its store
    std::uint64_t total() const { return a + b + c; }
};

inline SiteCounts ikj_sites(std::uint64_t N, std::uint64_t tile) {
    return {N * N * (N / tile), N * N * N, 2 * N * N * N};
}

inline SiteCounts regblock_sites(std::uint64_t N, std::uint64_t tile, std::uint64_t mr,
                                 std::uint64_t nr) {
    return {N * N * N / nr, N * N * N / mr, 2 * N * N * N / tile};
}

inline EnergyTable int8_energy(const CacheConfig& l1, const CacheConfig& l2) {
    EnergyTable e = default_energy(l1, l2);
    e.fma_pj = 0.2 + 0.1;
    return e;
}

// t from count_traffic(); its L1 and register counts are replaced
// by 32-bit equivalents of the bits actually moved.
inline Energy energy_int8(const Traffic& t, SiteCounts s, const EnergyTable& e) {
    if (s.total() != t.l1_words) throw std::logic_error("site counts don't match the trace");
    const double l1_words = ((s.a + s.b) * 8.0 + s.c * 32.0) / 32.0;
    const double reg_words = t.fma * (8.0 + 8.0 + 32.0 + 32.0) / 32.0 + l1_words;
    return {
        t.fma * e.fma_pj,
        reg_words * e.reg_pj,
        l1_words * e.l1_pj,
        t.l2_lines * e.l2_line_pj,
        t.dram_lines * e.dram_line_pj,
    };
}


// ---------- test data ----------

// splitmix64, so every platform draws the same matrices.
struct Rng {
    std::uint64_t s;
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return double(next() >> 11) * 0x1.0p-53; }  // [0, 1)
    double normal() {                                              // Box-Muller
        const double u = 1.0 - uniform(), v = uniform();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};
