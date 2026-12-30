#include <cstdio>
#include <cstdlib>

#include "int8.hpp"


// ============================================================
// INT8 against fp32 for the N x N matmul: how much accuracy it
// loses, then what it moves and what that costs in the energy
// model, next to the fp32 rows of energy_sweep.
//
//   ./int8_sweep [N] [ld]
//
// Caches as in energy_sweep: 128 KB 8-way L1, 16 MB 16-way L2,
// 128 B lines. All numbers are modelled or computed here, none is
// a timing.
// ============================================================

static void accuracy(std::uint64_t N) {
    std::printf("Error against an fp64 reference, N = %llu: relative Frobenius "
                "error / largest element error over the rms of C\n\n",
                (unsigned long long)N);
    std::printf("| data | fp32 | int8, one scale per tensor "
                "| int8, per row of A and column of B |\n");
    std::printf("|---|---:|---:|---:|\n");

    enum Kind { ones, uniform, normal, outlier_rows, outlier_cols };
    const char* names[] = {"all ones (src/matmul.cpp)", "uniform [-1, 1)", "normal",
                           "normal, 8 rows of A x20", "normal, 8 columns of A x20"};

    for (Kind kind : {ones, uniform, normal, outlier_rows, outlier_cols}) {
        Rng rng{42};
        std::vector<float> A(N * N), B(N * N);
        for (std::uint64_t i = 0; i < N * N; i++) {
            if (kind == ones) {
                A[i] = B[i] = 1.0f;
            } else if (kind == uniform) {
                A[i] = float(2 * rng.uniform() - 1);
                B[i] = float(2 * rng.uniform() - 1);
            } else {
                A[i] = float(rng.normal());
                B[i] = float(rng.normal());
            }
        }
        // Outliers every N/8 rows or columns, like the few large
        // channels that show up in neural-network activations.
        for (std::uint64_t r = 0; r < N; r++)
            for (std::uint64_t c = 0; c < N; c++) {
                const bool hit = (kind == outlier_rows && r % (N / 8) == 0) ||
                                 (kind == outlier_cols && c % (N / 8) == 0);
                if (hit) A[r * N + c] *= 20.0f;
            }

        const auto ref = matmul_ikj<double>(A, B, N);
        const ErrorStats f = error_of(matmul_ikj<float>(A, B, N), ref);
        const ErrorStats t = error_of(matmul_int8(A, B, N, Granularity::tensor), ref);
        const ErrorStats c = error_of(matmul_int8(A, B, N, Granularity::channel), ref);
        std::printf("| %s | %.1e / %.1e | %.2e / %.2e | %.2e / %.2e |\n", names[kind],
                    f.rel_fro, f.max_rel, t.rel_fro, t.max_rel, c.rel_fro, c.max_rel);
        std::fflush(stdout);
    }
}

static void energy(std::uint64_t N, std::uint64_t ld) {
    const CacheConfig l1_cfg{128 * 1024, 8, 128};
    const CacheConfig l2_cfg{16384 * 1024, 16, 128};
    const EnergyTable e32 = default_energy(l1_cfg, l2_cfg);
    const EnergyTable e8 = int8_energy(l1_cfg, l2_cfg);

    std::printf("\nN = %llu, ld = %llu, L1D 128 KB 8-way, L2 16 MB 16-way, 128 B lines\n",
                (unsigned long long)N, (unsigned long long)ld);
    std::printf("pJ: fp32 FMA %.2f, int8 MAC %.2f, register %.2f, L1 word %.2f, "
                "L2 line %.0f, DRAM line %.0f (modelled, 45 nm)\n\n",
                e32.fma_pj, e8.fma_pj, e32.reg_pj, e32.l1_pj, e32.l2_line_pj,
                e32.dram_line_pj);

    std::printf("| loop | tile | type | L1 conflict misses / 1000 FMA "
                "| L2 lines / 1000 FMA | DRAM MB | pJ/FMA: compute | registers | L1 "
                "| L2 | DRAM | total | fp32 / int8 |\n");
    std::printf("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

    auto run = [&](const char* name, std::uint64_t tile, std::uint64_t mr,
                   std::uint64_t nr) {
        if (N % tile) return;
        const double fma = double(N) * N * N;
        double total32 = 0;
        for (bool int8 : {false, true}) {
            Cache l2(l2_cfg);
            Cache l1(l1_cfg, &l2);
            if (mr == 0) {
                if (int8) trace_matmul(l1, Int8Layout{N, ld}, tile);
                else trace_matmul(l1, MatmulLayout{N, ld}, tile);
            } else {
                if (int8) trace_matmul_regblock(l1, Int8Layout{N, ld}, tile, mr, nr);
                else trace_matmul_regblock(l1, MatmulLayout{N, ld}, tile, mr, nr);
            }
            const std::uint64_t conflict = l1.stats().conflict;
            const Traffic t = count_traffic(l1, l2, N * N * N);
            const SiteCounts s = mr == 0 ? ikj_sites(N, tile) : regblock_sites(N, tile, mr, nr);
            const Energy en = int8 ? energy_int8(t, s, e8) : energy_of(t, e32);
            if (!int8) total32 = en.total();

            std::printf("| %s | %llu | %s | %.2f | %.2f | %.2f | %.2f | %.1f | %.1f "
                        "| %.1f | %.1f | %.1f | ",
                        name, (unsigned long long)tile, int8 ? "int8" : "fp32",
                        1000.0 * conflict / fma, 1000.0 * t.l2_lines / fma,
                        t.dram_lines * double(l1_cfg.line_bytes) / (1 << 20),
                        en.compute / fma, en.reg / fma, en.l1 / fma, en.l2 / fma,
                        en.dram / fma, en.total() / fma);
            if (int8) std::printf("%.1fx |\n", total32 / en.total());
            else std::printf(" |\n");
        }
        std::fflush(stdout);
    };

    for (std::uint64_t tile : {8, 16, 32, 64, 128}) run("i-k-j", tile, 0, 0);
    for (std::uint64_t tile : {32, 64, 128}) run("8x8 registers", tile, 8, 8);
}

int main(int argc, char* argv[]) {
    const std::uint64_t N = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 512;
    const std::uint64_t ld = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : N;
    if (N < 8 || N % 8 || ld < N) {
        std::fprintf(stderr, "need N a multiple of 8 and ld >= N\n");
        return 1;
    }
    accuracy(N);
    energy(N, ld);
    return 0;
}
