#include <cstdio>
#include <cstdlib>

#include "interconnect.hpp"


// ============================================================
// The 4-core matmul with the L1 misses carried by an ideal fabric,
// a shared bus or a crossbar, for a few splits and tile sizes.
//
//   ./interconnect_sweep [N] [mshrs] [L2 latency] [bytes per cycle]
//
// L1 per core as in coherence_sweep: 128 KB, 8-way, 128-byte lines.
// L2: 8 banks. The core speeds are 1, 4 and 16 FMA per cycle; 16 is
// what four 128-bit FMA pipes can do. None of the fabric numbers
// are Apple's (it doesn't publish them), so this is about how the
// fabrics compare, not what an M4 does.
//
// An ideal fetch takes 21 cycles with the defaults. Miss counts are
// given per fabric because timing changes how the cores interleave,
// and with false sharing that changes the misses.
//
// "slowdown" is cycles over the busiest core's FMAs / rate, so 1.00
// means the misses cost nothing. "busy" is the busiest port's share
// of the cycles (the bus, or one crossbar port).
// ============================================================

struct Case {
    Split split;
    std::uint64_t tile, ld;
};

int main(int argc, char* argv[]) {
    auto arg = [&](int i, std::uint64_t fallback) {
        return argc > i ? std::strtoull(argv[i], nullptr, 10) : fallback;
    };
    const std::uint64_t N = arg(1, 512);
    FabricConfig fc;
    const std::uint64_t mshrs = arg(2, 1);
    fc.l2_latency = arg(3, fc.l2_latency);
    fc.width_bytes = arg(4, fc.width_bytes);
    const CacheConfig l1{128 * 1024, 8, 128};
    const int cores = 4;

    std::printf("N = %llu, %d cores, L1D %llu KB %llu-way, %llu B lines, %llu MSHR(s) per core\n"
                "L2 %llu banks, %llu cycles, %llu B per cycle per port "
                "(a line is %llu cycles of data), simulated\n\n",
                (unsigned long long)N, cores, (unsigned long long)l1.size_bytes / 1024,
                (unsigned long long)l1.ways, (unsigned long long)l1.line_bytes,
                (unsigned long long)mshrs, (unsigned long long)fc.banks,
                (unsigned long long)fc.l2_latency, (unsigned long long)fc.width_bytes,
                (unsigned long long)fc.data_cycles());

    const Case cases[] = {
        {Split::rows, 8, N},
        {Split::rows, 16, N},
        {Split::rows, 64, N},
        {Split::rows, 128, N},
        {Split::rows, 128, N + 32},
        {Split::cols_cyclic, 8, N},
        {Split::cols_cyclic, 16, N},
    };
    std::printf("| split | tile | ld | FMA/cycle | misses per 1000 FMA: ideal | bus "
                "| crossbar | slowdown: ideal | bus | crossbar | bus busy | crossbar busy "
                "| fetch latency: bus | crossbar |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

    const double fma = double(N) * N * N;
    for (const Case& k : cases) {
        for (std::uint64_t rate : {1, 4, 16}) {
            double miss[3], slow[3], busy[3], lat[3];
            int f = 0;
            for (Fabric fab : {Fabric::ideal, Fabric::bus, Fabric::crossbar}) {
                MesiSystem sys(cores, l1);
                Interconnect net(fab, cores, fc);
                const TimedStats s =
                    run_timed_matmul(sys, net, {N, k.ld}, k.tile, k.split, rate, mshrs);
                slow[f] = double(s.cycles) / s.compute_cycles;
                busy[f] = double(net.max_busy()) / s.cycles;
                lat[f] = s.avg_latency(net);
                miss[f] = 1000.0 * sys.stats().misses() / fma;  // timing moves it
                f++;
            }
            std::printf("| %s | %llu | %llu | %llu | %.2f | %.2f | %.2f | %.2f | %.2f "
                        "| %.2f | %.0f%% | %.0f%% | %.1f | %.1f |\n",
                        split_name(k.split), (unsigned long long)k.tile,
                        (unsigned long long)k.ld, (unsigned long long)rate,
                        miss[0], miss[1], miss[2], slow[0], slow[1], slow[2],
                        100 * busy[1], 100 * busy[2], lat[1], lat[2]);
        }
    }
    return 0;
}
