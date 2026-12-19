#include <cstdio>
#include <cstdlib>
#include <string>

#include "matmul_trace.hpp"


// ============================================================
// Simulated cache misses of the tiled matmul, per tile size.
//
//   ./tile_sweep [N] [ld] [l1_kb] [l1_ways] [line] [l2_kb] [l2_ways]
//
// Defaults are an Apple M4 performance core: 128 KB L1D, 128-byte
// lines, 16 MB shared L2. Apple doesn't publish associativity, so
// 8-way L1 and 16-way L2 are assumptions.
// ============================================================

int main(int argc, char* argv[]) {
    auto arg = [&](int i, std::uint64_t fallback) {
        return argc > i ? std::strtoull(argv[i], nullptr, 10) : fallback;
    };

    const std::uint64_t N = arg(1, 512);
    const std::uint64_t ld = arg(2, N);
    const std::uint64_t line = arg(5, 128);
    const CacheConfig l1_cfg{arg(3, 128) * 1024, arg(4, 8), line};
    const CacheConfig l2_cfg{arg(6, 16384) * 1024, arg(7, 16), line};

    if (N == 0 || ld < N) {
        std::fprintf(stderr, "need N > 0 and ld >= N\n");
        return 1;
    }

    std::printf("N = %llu, ld = %llu, L1D %llu KB %llu-way (%llu sets), "
                "L2 %llu KB %llu-way, %llu B lines\n\n",
                (unsigned long long)N, (unsigned long long)ld,
                (unsigned long long)l1_cfg.size_bytes / 1024,
                (unsigned long long)l1_cfg.ways,
                (unsigned long long)l1_cfg.sets(),
                (unsigned long long)l2_cfg.size_bytes / 1024,
                (unsigned long long)l2_cfg.ways, (unsigned long long)line);

    std::printf("| tile | B tile (KB) | L1 misses | per 1000 FMA | cold | capacity "
                "| conflict | L2 misses |\n");
    std::printf("|---:|---:|---:|---:|---:|---:|---:|---:|\n");

    for (std::uint64_t tile = 4; tile <= N; tile *= 2) {
        Cache l2(l2_cfg);
        Cache l1(l1_cfg, &l2);
        trace_matmul(l1, {N, ld}, tile);

        const CacheStats& s = l1.stats();
        const double fma = double(N) * N * N;
        std::printf("| %llu | %.2f | %llu | %.2f | %llu | %llu | %llu | %llu |\n",
                    (unsigned long long)tile, tile * tile * 4 / 1024.0,
                    (unsigned long long)s.misses(), 1000.0 * s.misses() / fma,
                    (unsigned long long)s.cold, (unsigned long long)s.capacity,
                    (unsigned long long)s.conflict,
                    (unsigned long long)l2.stats().misses());
    }
    return 0;
}
