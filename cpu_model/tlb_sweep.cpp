#include <cstdio>
#include <cstdlib>

#include "tlb.hpp"


// ============================================================
// Simulated TLB misses and page walks of the tiled matmul, per
// tile size and page size.
//
//   ./tlb_sweep [N] [ld] [l1tlb_entries] [l1tlb_ways] [l2tlb_entries] [l2tlb_ways]
//
// Caches as in tile_sweep: 128 KB 8-way L1, 16 MB 16-way L2,
// 128 B lines. Apple doesn't document the M4's TLBs, so the
// default 128-entry 4-way L1 DTLB and 2048-entry 8-way L2 TLB are
// stand-ins of the usual size for a big core, not M4 numbers.
// ============================================================

int main(int argc, char* argv[]) {
    auto arg = [&](int i, std::uint64_t fallback) {
        return argc > i ? std::strtoull(argv[i], nullptr, 10) : fallback;
    };
    const std::uint64_t N = arg(1, 512);
    const std::uint64_t ld = arg(2, N);
    const TlbConfig l1_tlb{arg(3, 128), arg(4, 4)};
    const TlbConfig l2_tlb{arg(5, 2048), arg(6, 8)};
    const CacheConfig l1_cfg{128 * 1024, 8, 128};
    const CacheConfig l2_cfg{16384 * 1024, 16, 128};

    if (N == 0 || ld < N) {
        std::fprintf(stderr, "need N > 0 and ld >= N\n");
        return 1;
    }

    std::printf("N = %llu, ld = %llu, L1 DTLB %llu entries %llu-way, "
                "L2 TLB %llu entries %llu-way\n"
                "L1D 128 KB 8-way, L2 16 MB 16-way, 128 B lines; "
                "PTE reads go to the L2, no page-walk cache\n\n",
                (unsigned long long)N, (unsigned long long)ld,
                (unsigned long long)l1_tlb.entries, (unsigned long long)l1_tlb.ways,
                (unsigned long long)l2_tlb.entries, (unsigned long long)l2_tlb.ways);
    std::printf("| tile | page | pages touched | L1 DTLB misses / 1000 FMA "
                "| walks / 1000 FMA | PTE reads missing L2 | L1D misses / 1000 FMA |\n");
    std::printf("|---:|---|---:|---:|---:|---:|---:|\n");

    const double fma = double(N) * N * N;
    for (std::uint64_t tile = 4; tile <= 256 && tile <= N; tile *= 2) {
        for (const PageConfig& page : {page_4k, page_16k, page_2m}) {
            Cache l2(l2_cfg);
            Cache l1(l1_cfg, &l2);
            TranslatingL1 t(l1, l2, page, l1_tlb, l2_tlb);
            trace_matmul(t, {N, ld}, tile);

            const TlbStats& s = t.stats();
            std::printf("| %llu | %s | %llu | %.3f | %.4f | %llu | %.2f |\n",
                        (unsigned long long)tile, page.name,
                        (unsigned long long)s.cold_walks,
                        1000.0 * s.l1_misses / fma, 1000.0 * s.walks / fma,
                        (unsigned long long)s.walk_l2_misses,
                        1000.0 * l1.stats().misses() / fma);
        }
    }
    return 0;
}
