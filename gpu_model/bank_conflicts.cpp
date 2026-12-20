#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "smem_banks.hpp"


// ============================================================
//   ./bank_conflicts <path to cuda/sim/out>
//
// 1. Predicts shared-memory instructions and bank conflicts for every
//    tiled kernel that has a GPGPU-Sim log, and compares with the log.
// 2. Shared-memory cycles of regtile by access, for each padding and
//    load width.
//
// Exits with 1 if any prediction differs from its log.
// ============================================================

namespace fs = std::filesystem;
using ull = unsigned long long;

// Last "key = value" in a log. Each log holds one kernel launch.
static ull last_value(const fs::path& log, const std::string& key) {
    std::ifstream in(log);
    std::string line, value;
    while (std::getline(in, line)) {
        if (line.rfind(key + " = ", 0) == 0) value = line.substr(key.size() + 3);
    }
    if (value.empty()) {
        std::fprintf(stderr, "%s not found in %s\n", key.c_str(), log.c_str());
        std::exit(1);
    }
    return std::stoull(value);
}

static bool compare_with_logs(const fs::path& out_dir) {
    std::vector<fs::path> logs;
    for (const auto& e : fs::recursive_directory_iterator(out_dir)) {
        const std::string name = e.path().stem().string();
        if (e.path().extension() != ".log") continue;
        if (name.rfind("regtile", 0) == 0 || name.rfind("smem", 0) == 0) logs.push_back(e.path());
    }
    std::sort(logs.begin(), logs.end());

    std::printf("| log | shared-memory insts, model | simulator "
                "| conflict cycles, model | simulator | |\n");
    std::printf("|---|---:|---:|---:|---:|---|\n");

    bool all_match = !logs.empty();
    for (const fs::path& log : logs) {
        const std::string name = log.stem().string();
        const ull N = std::stoull(log.parent_path().filename().string().substr(1));

        KernelTally step;
        ull blocks, steps;
        if (name.rfind("regtile", 0) == 0) {
            step = trace_regtile(name == "regtile_pad" ? 4 : 0, 1);
            blocks = (N / BM) * (N / BN);
            steps = N / BK;
        } else {
            const ull tile = std::stoull(name.substr(name.find_first_of("0123456789")));
            step = trace_smem(tile);
            blocks = (N / tile) * (N / tile);
            steps = N / tile;
        }

        // The simulator counts instructions per thread, not per warp.
        const ull insts = step.insts() * blocks * steps * LANES;
        const ull conflicts = step.conflicts() * blocks * steps;
        const ull sim_insts = last_value(log, "gpgpu_n_shmem_insn");
        const ull sim_conflicts = last_value(log, "gpgpu_n_shmem_bkconflict");
        const bool match = insts == sim_insts && conflicts == sim_conflicts;
        all_match = all_match && match;

        std::printf("| %s | %llu | %llu | %llu | %llu | %s |\n",
                    fs::relative(log, out_dir).c_str(), insts, sim_insts,
                    conflicts, sim_conflicts, match ? "match" : "DIFFERENT");
    }
    return all_match;
}

static void print_layout(unsigned pad, unsigned width) {
    const KernelTally t = trace_regtile(pad, width);
    const ull warps = REGTILE_THREADS / LANES;
    std::printf("| %u | %u | %llu | %llu | %llu | %llu | %llu | %llu |\n", pad, width,
                ull(t.insts() / warps),
                ull((t.write_a.cycles + t.write_b.cycles) / warps),
                ull(t.read_a.cycles / warps), ull(t.read_b.cycles / warps),
                ull(t.cycles() / warps), ull(t.conflicts() / warps));
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <path to cuda/sim/out>\n", argv[0]);
        return 1;
    }

    const bool ok = compare_with_logs(argv[1]);

    std::printf("\nregtile, one warp, one step of the k loop (8 values of k), "
                "in shared-memory cycles:\n\n");
    std::printf("| pad (words) | load width (words) | accesses | writes | read A "
                "| read B | total | of which conflicts |\n");
    std::printf("|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (unsigned pad : {0, 1, 4}) {
        for (unsigned width : {1, 4}) {
            // 4-word loads need 16-byte alignment
            if (pad % width == 0) print_layout(pad, width);
        }
    }

    // 64 FP32 lanes per SM (Volta, Turing) finish 2 warp FMAs per cycle.
    std::printf("\nFMAs in the same step: %u per warp, %u cycles at 2 warps per cycle\n",
                BK * TM * TN, BK * TM * TN / 2);

    if (!ok) std::fprintf(stderr, "model and simulator logs differ\n");
    return ok ? 0 : 1;
}
