#include <cstdio>
#include <cstdlib>

#include "energy.hpp"
#include "matmul_trace.hpp"


// ============================================================
// Modelled energy per FMA of the tiled matmul, split by where it
// goes, for the i-k-j loop of src/matmul.cpp and for register-
// blocked versions of it.
//
//   ./energy_sweep [N] [ld] [l2_pj] [dram_pj]
//
// l2_pj and dram_pj replace the default cost per 64 bits (0 keeps
// it), to see which conclusions survive other assumptions. Caches
// as in tile_sweep: 128 KB 8-way L1, 16 MB 16-way L2, 128 B lines.
// ============================================================

int main(int argc, char* argv[]) {
    auto arg = [&](int i, double fallback) {
        return argc > i ? std::strtod(argv[i], nullptr) : fallback;
    };
    const std::uint64_t N = std::uint64_t(arg(1, 512));
    const std::uint64_t ld = std::uint64_t(arg(2, double(N)));
    const CacheConfig l1_cfg{128 * 1024, 8, 128};
    const CacheConfig l2_cfg{16384 * 1024, 16, 128};

    if (N == 0 || ld < N) {
        std::fprintf(stderr, "need N > 0 and ld >= N\n");
        return 1;
    }

    EnergyTable e = default_energy(l1_cfg, l2_cfg);
    const double words64 = l1_cfg.line_bytes / 8.0;
    if (arg(3, 0) > 0) e.l2_line_pj = arg(3, 0) * words64;
    if (arg(4, 0) > 0) e.dram_line_pj = arg(4, 0) * words64;

    std::printf("N = %llu, ld = %llu, L1D 128 KB 8-way, L2 16 MB 16-way, 128 B lines\n",
                (unsigned long long)N, (unsigned long long)ld);
    std::printf("pJ: FMA %.2f, register %.2f, L1 word %.2f, L2 line %.0f, "
                "DRAM line %.0f (modelled, 45 nm)\n\n",
                e.fma_pj, e.reg_pj, e.l1_pj, e.l2_line_pj, e.dram_line_pj);

    std::printf("| loop | tile | L1 words / FMA | L2 lines / 1000 FMA "
                "| DRAM lines / 1000 FMA | pJ/FMA: compute | registers | L1 | L2 "
                "| DRAM | total | movement / compute |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

    auto run = [&](const char* name, std::uint64_t tile, std::uint64_t mr,
                   std::uint64_t nr) {
        if (N % tile) return;
        Cache l2(l2_cfg);
        Cache l1(l1_cfg, &l2);
        if (mr == 0) {
            trace_matmul(l1, {N, ld}, tile);
        } else {
            trace_matmul_regblock(l1, {N, ld}, tile, mr, nr);
        }
        const double fma = double(N) * N * N;
        const Traffic t = count_traffic(l1, l2, N * N * N);
        const Energy en = energy_of(t, e);
        std::printf("| %s | %llu | %.3f | %.2f | %.3f | %.1f | %.1f | %.1f | %.1f "
                    "| %.1f | %.1f | %.1fx |\n",
                    name, (unsigned long long)tile, t.l1_words / fma,
                    1000.0 * t.l2_lines / fma, 1000.0 * t.dram_lines / fma,
                    en.compute / fma, en.reg / fma, en.l1 / fma, en.l2 / fma,
                    en.dram / fma, en.total() / fma, en.movement() / en.compute);
        std::fflush(stdout);
    };

    for (std::uint64_t tile : {8, 16, 32, 64, 128}) run("i-k-j", tile, 0, 0);
    for (std::uint64_t tile : {32, 64, 128}) run("4x4 registers", tile, 4, 4);
    for (std::uint64_t tile : {32, 64, 128}) run("8x8 registers", tile, 8, 8);
    return 0;
}
