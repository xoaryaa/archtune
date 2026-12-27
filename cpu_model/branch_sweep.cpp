#include <cstdio>
#include <cstdlib>

#include "bpred.hpp"
#include "branch_trace.hpp"


// ============================================================
// Conditional branches and mispredicts of the tiled matmul, per
// tile size, for the j loop as written and as clang compiles it.
//
//   ./branch_sweep [N]
//
// All counts are simulated, per 1000 FMA. Predictors as in bpred.hpp:
// bimodal 1 KB, gshare 8 KB (15-bit history), TAGE 8 KB.
// ============================================================

int main(int argc, char* argv[]) {
    const std::uint64_t N = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 512;
    if (N == 0) {
        std::fprintf(stderr, "need N > 0\n");
        return 1;
    }

    std::printf("N = %llu, counts per 1000 FMA (simulated)\n"
                "bimodal 1 KB, gshare 8 KB with 15 bits of history, TAGE 8 KB\n\n",
                (unsigned long long)N);
    std::printf("| j loop | tile | branches | bimodal | gshare | TAGE |\n");
    std::printf("|---|---:|---:|---:|---:|---:|\n");

    const double fma = double(N) * N * N;
    for (LoopShape shape : {LoopShape::scalar, LoopShape::clang}) {
        for (std::uint64_t tile = 4; tile <= 256 && tile <= N; tile *= 2) {
            Bimodal bim;
            Gshare gsh;
            Tage tage;
            unsigned long long n = 0, mb = 0, mg = 0, mt = 0;
            trace_branches(
                [&](unsigned pc, bool taken) {
                    n++;
                    mb += bim.step(pc, taken);
                    mg += gsh.step(pc, taken);
                    mt += tage.step(pc, taken);
                },
                N, tile, shape);

            std::printf("| %s | %llu | %.1f | %.2f | %.2f | %.2f |\n",
                        shape == LoopShape::scalar ? "as written" : "clang aarch64",
                        (unsigned long long)tile, 1000.0 * n / fma, 1000.0 * mb / fma,
                        1000.0 * mg / fma, 1000.0 * mt / fma);
        }
    }
    return 0;
}
