#include <cstdio>
#include <cstdlib>

#include "parallel_trace.hpp"


// ============================================================
// The tiled matmul on 4 cores with MESI-coherent private L1s, for
// each way of splitting the work and each tile size.
//
//   ./coherence_sweep [N] [cores] [max_run]
//
// L1 per core: 128 KB, 8-way, 128-byte lines, like the single-core
// model (an M4 has 4 performance cores; 8-way is an assumption).
// Apple doesn't document its coherence protocol; MESI on a snooping
// bus is the textbook stand-in.
// ============================================================

int main(int argc, char* argv[]) {
    auto arg = [&](int i, std::uint64_t fallback) {
        return argc > i ? std::strtoull(argv[i], nullptr, 10) : fallback;
    };
    const std::uint64_t N = arg(1, 512);
    const int cores = int(arg(2, 4));
    const std::uint64_t max_run = arg(3, UINT64_MAX);
    const CacheConfig l1{128 * 1024, 8, 128};

    std::printf("N = %llu, %d cores, L1D %llu KB %llu-way per core, %llu B lines, "
                "lockstep, j runs %s\n\n",
                (unsigned long long)N, cores, (unsigned long long)l1.size_bytes / 1024,
                (unsigned long long)l1.ways, (unsigned long long)l1.line_bytes,
                max_run == 1 ? "element by element" : "up to a line");

    std::printf("| split | tile | L1 misses per 1000 FMA | cold + replacement "
                "| false sharing | true sharing | invalidations | bus transactions "
                "per 1000 FMA |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

    const double fma = double(N) * N * N;
    for (Split split : {Split::rows, Split::cols, Split::cols_cyclic}) {
        for (std::uint64_t tile = 4; tile <= 128; tile *= 2) {
            MesiSystem sys(cores, l1);
            run_parallel_matmul(sys, {N, N}, tile, split, max_run);
            const CoherenceStats& s = sys.stats();
            std::printf("| %s | %llu | %.2f | %llu | %llu | %llu | %llu | %.2f |\n",
                        split_name(split), (unsigned long long)tile,
                        1000.0 * s.misses() / fma,
                        (unsigned long long)(s.cold + s.replacement),
                        (unsigned long long)s.false_share,
                        (unsigned long long)s.true_share,
                        (unsigned long long)s.invalidations,
                        1000.0 * s.bus() / fma);
        }
    }
    return 0;
}
