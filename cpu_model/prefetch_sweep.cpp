#include <cstdio>
#include <cstdlib>

#include "prefetch.hpp"


// ============================================================
// Simulated L1 misses of the tiled matmul with and without a
// prefetcher, per tile size.
//
//   ./prefetch_sweep [N] [ld]
//
// Caches as in tile_sweep: 128 KB 8-way L1, 16 MB 16-way L2,
// 128 B lines. coverage = share of the no-prefetch misses that
// are gone (negative if the prefetcher adds misses), accuracy =
// share of prefetched lines that were used before being evicted.
// ============================================================

int main(int argc, char* argv[]) {
    auto arg = [&](int i, std::uint64_t fallback) {
        return argc > i ? std::strtoull(argv[i], nullptr, 10) : fallback;
    };
    const std::uint64_t N = arg(1, 512);
    const std::uint64_t ld = arg(2, N);
    const CacheConfig l1_cfg{128 * 1024, 8, 128};
    const CacheConfig l2_cfg{16384 * 1024, 16, 128};

    if (N == 0 || ld < N) {
        std::fprintf(stderr, "need N > 0 and ld >= N\n");
        return 1;
    }

    struct Option {
        const char* name;
        PrefetchConfig cfg;
    };
    const Option options[] = {
        {"none", {PrefetchKind::none, 1}},
        {"next-line, degree 1", {PrefetchKind::next_line, 1}},
        {"next-line, degree 4", {PrefetchKind::next_line, 4}},
        {"stride, degree 1", {PrefetchKind::stride, 1}},
        {"stride, degree 4", {PrefetchKind::stride, 4}},
    };

    std::printf("N = %llu, ld = %llu, L1D 128 KB 8-way, L2 16 MB 16-way, 128 B lines\n"
                "prefetches arrive instantly, so coverage is an upper bound\n\n",
                (unsigned long long)N, (unsigned long long)ld);
    std::printf("| tile | prefetcher | L1 misses / 1000 FMA | coverage | accuracy "
                "| L2 accesses / 1000 FMA |\n");
    std::printf("|---:|---|---:|---:|---:|---:|\n");

    const double fma = double(N) * N * N;
    for (std::uint64_t tile = 4; tile <= 256 && tile <= N; tile *= 2) {
        double base = 0;
        for (const Option& o : options) {
            Cache l2(l2_cfg);
            Cache l1(l1_cfg, &l2);
            PrefetchingL1 pl1(l1, o.cfg);
            trace_matmul(pl1, {N, ld}, tile);
            l1.flush();

            const CacheStats& s = l1.stats();
            const double misses = double(s.misses());
            if (o.cfg.kind == PrefetchKind::none) base = misses;

            std::printf("| %llu | %s | %.2f | ", (unsigned long long)tile, o.name,
                        1000.0 * misses / fma);
            if (o.cfg.kind == PrefetchKind::none) {
                std::printf("- | - | ");
            } else {
                std::printf("%.0f%% | %.0f%% | ", 100.0 * (base - misses) / base,
                            s.pf_issued ? 100.0 * s.pf_useful / s.pf_issued : 0.0);
            }
            std::printf("%.2f |\n", 1000.0 * l2.stats().accesses / fma);
        }
    }
    return 0;
}
