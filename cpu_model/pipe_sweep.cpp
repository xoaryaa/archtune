#include <cstdio>
#include <cstdlib>
#include <fstream>

#include "bpred.hpp"
#include "pipeline.hpp"


// ============================================================
// Cycles per FMA of the tiled matmul on a 5-stage in-order
// pipeline (pipeline.hpp), running the code clang 18 emits for an
// Apple core (asm/, from `make jloop`).
//
//   ./pipe_sweep [N]
//
// Four pipelines:
//   base      forwarding, FP latency 1, gshare 8 KB, 2-cycle mispredict
//   no fwd    base without forwarding
//   FP 4      base with a 4-cycle pipelined FP unit
//   not-taken base with predict-not-taken instead of gshare
// All counts are simulated and assume every access hits the L1.
//
// At N = 512 it also sets the instruction counts against the times
// measured on the M4 for the version with the tile hard-coded
// (README section 1): the rate at which a core would have had to run
// this code to finish in that time.
// ============================================================

struct Measured { std::uint64_t tile; double ms; };
static const Measured m4_mean_ms[] = {{8, 5.062}, {16, 8.698}, {32, 6.728}, {64, 10.467}, {128, 11.211}};

template <class Pred>
PipeStats simulate(const Blocks& b, std::uint64_t N, std::uint64_t tile, PipeConfig cfg, Pred& pred) {
    InOrderPipe<Pred> pipe(cfg, pred);
    run_matmul(pipe, b, N, tile);
    return pipe.stats();
}

int main(int argc, char* argv[]) {
    const std::uint64_t N = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 512;
    if (N == 0) {
        std::fprintf(stderr, "need N > 0\n");
        return 1;
    }
    std::ifstream f8("asm/jloop_tile8.s"), f16("asm/jloop_tile16.s");
    if (!f8 || !f16) {
        std::fprintf(stderr, "run from cpu_model/: needs asm/jloop_tile8.s and asm/jloop_tile16.s\n");
        return 1;
    }
    const Blocks code8 = parse_blocks(f8), code16 = parse_blocks(f16);

    std::printf("N = %llu, 5-stage in-order pipeline, all L1 hits (simulated)\n"
                "per FMA unless marked; stalls are for the FP 4 pipeline\n\n",
                (unsigned long long)N);
    std::printf("| tile | instructions | cycles: base | no fwd | FP 4 | not-taken "
                "| stalls: load-use | FP | branch |\n");
    std::printf("|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");

    const double fma = double(N) * N * N;
    std::uint64_t insts[257] = {};
    for (std::uint64_t tile = 4; tile <= 256 && tile <= N; tile *= 2) {
        const Blocks& code = tile < 16 ? code8 : code16;
        Gshare g1, g2, g3;
        NotTakenPredictor nt;
        const PipeStats base = simulate(code, N, tile, {true, 1, 2}, g1);
        const PipeStats nofwd = simulate(code, N, tile, {false, 1, 2}, g2);
        const PipeStats fp4 = simulate(code, N, tile, {true, 4, 2}, g3);
        const PipeStats ntk = simulate(code, N, tile, {true, 1, 2}, nt);
        if (base.fmas != N * N * N) {
            std::fprintf(stderr, "tile %llu: %llu FMAs, want %llu\n", (unsigned long long)tile,
                         (unsigned long long)base.fmas, (unsigned long long)(N * N * N));
            return 1;
        }
        insts[tile] = base.insts;
        std::printf("| %llu | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %.3f | %.3f |\n",
                    (unsigned long long)tile, base.insts / fma, base.cycles / fma, nofwd.cycles / fma,
                    fp4.cycles / fma, ntk.cycles / fma, fp4.stall_load / fma, fp4.stall_fp / fma,
                    fp4.stall_branch / fma);
        if (fp4.stall_waw || fp4.stall_alu)
            std::printf("  (tile %llu also has %llu WAW and %llu integer stall cycles)\n",
                        (unsigned long long)tile, (unsigned long long)fp4.stall_waw,
                        (unsigned long long)fp4.stall_alu);
    }

    if (N != 512) return 0;
    std::printf("\nthis code against the M4 times measured with the tile hard-coded\n\n");
    std::printf("| tile | measured mean (ms) | instructions (millions) | instructions per ns |\n");
    std::printf("|---:|---:|---:|---:|\n");
    for (const Measured& m : m4_mean_ms)
        std::printf("| %llu | %.3f | %.0f | %.1f |\n", (unsigned long long)m.tile, m.ms,
                    insts[m.tile] / 1e6, insts[m.tile] / (m.ms * 1e6));
    return 0;
}
