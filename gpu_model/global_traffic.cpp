#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "coalescing.hpp"


// ============================================================
//   ./global_traffic <path to cuda/sim/out>
//
// 1. Predicts L1 accesses, L1 misses and L2 accesses of global
//    memory for every GPGPU-Sim log, and compares with the log.
//    Misses are only checked where every block of the grid is
//    resident at once (see coalescing.hpp).
// 2. The same counts per FMA at N=4096, the size measured on the T4,
//    for one block: L2 traffic as if each block's own reuse stays in
//    L1 and nothing is shared between blocks.
//
// Exits with 1 if any checked prediction differs from its log.
// ============================================================

namespace fs = std::filesystem;
using ull = unsigned long long;

// Last "key = value" in a log, or the value of a "-key value" option.
static std::string find_value(const fs::path& log, const std::string& key, bool option) {
    std::ifstream in(log);
    std::string line, value;
    const std::string prefix = option ? "-" + key + " " : key + " = ";
    while (std::getline(in, line)) {
        const auto start = line.find_first_not_of(" \t");
        if (start == std::string::npos || line.compare(start, prefix.size(), prefix) != 0) continue;
        value = line.substr(start + prefix.size());
        value = value.substr(value.find_first_not_of(' '));
        if (option) break;  // options are printed once, at the top
    }
    if (value.empty()) {
        std::fprintf(stderr, "%s not found in %s\n", key.c_str(), log.c_str());
        std::exit(1);
    }
    return value;
}

static ull stat(const fs::path& log, const std::string& key) {
    return std::stoull(find_value(log, key, false));
}
static ull option(const fs::path& log, const std::string& key) {
    return std::stoull(find_value(log, key, true));
}

static bool compare_with_logs(const fs::path& out_dir) {
    std::vector<fs::path> logs;
    for (const auto& e : fs::recursive_directory_iterator(out_dir)) {
        if (e.path().extension() == ".log") logs.push_back(e.path());
    }
    std::sort(logs.begin(), logs.end());

    std::printf("| log | L1 accesses, model | simulator | L1 misses, model | simulator "
                "| L2 accesses, model | simulator | |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---|\n");

    bool all_match = !logs.empty();
    for (const fs::path& log : logs) {
        const Kernel k = kernel_by_name(log.stem().string());
        const unsigned N = std::stoul(log.parent_path().filename().string().substr(1));
        const unsigned sms = option(log, "gpgpu_n_clusters") * option(log, "gpgpu_n_cores_per_cluster");
        const unsigned per_sm = resident_blocks(k, option(log, "gpgpu_shader_core_pipeline"),
                                                option(log, "gpgpu_shader_cta"),
                                                option(log, "gpgpu_shmem_size"));
        const ull blocks = ull(grid_width(k, N)) * grid_width(k, N);
        const bool all_resident = blocks <= ull(sms) * per_sm;

        const Traffic t = grid_traffic(k, N, sms);
        const ull sim_acc = stat(log, "L1D_total_cache_accesses");
        const ull sim_miss = stat(log, "L1D_total_cache_misses");
        const ull sim_l2 = stat(log, "L2_total_cache_accesses");

        // Accesses never depend on timing. Misses only when nothing is evicted.
        bool match = t.sectors == sim_acc;
        if (all_resident) match = match && t.misses == sim_miss && t.l2_accesses() == sim_l2;
        all_match = all_match && match;

        std::printf("| %s | %llu | %llu | %llu | %llu | %llu | %llu | %s |\n",
                    fs::relative(log, out_dir).c_str(), ull(t.sectors), sim_acc,
                    ull(t.misses), sim_miss, ull(t.l2_accesses()), sim_l2,
                    !match ? "DIFFERENT" : all_resident ? "match" : "accesses match");
    }
    return all_match;
}

static void per_fma_table(unsigned N) {
    std::printf("\nN = %u, one block, counts per 1000 FMA:\n\n", N);
    std::printf("| kernel | lines per warp inst | sectors per warp inst "
                "| L1 lines | L1 sectors | L2 sectors | bytes used / bytes moved |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|\n");
    for (const char* name : {"naive_uncoalesced", "naive", "smem8", "smem16", "smem32", "regtile"}) {
        const Kernel k = kernel_by_name(name);
        const Traffic t = grid_traffic(k, N, 1, 1);
        const double fma = double(k.tile) * k.tile * N / 1000.0;
        const double used = double(t.words) * WORD_BYTES;
        std::printf("| %s | %.2f | %.2f | %.1f | %.1f | %.2f | %.2f |\n", name,
                    double(t.lines) / t.insts, double(t.sectors) / t.insts,
                    t.lines / fma, t.sectors / fma, t.l2_accesses() / fma,
                    used / (double(t.sectors) * SECTOR_BYTES));
    }
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <path to cuda/sim/out>\n", argv[0]);
        return 1;
    }
    const bool ok = compare_with_logs(argv[1]);
    per_fma_table(4096);
    if (!ok) std::fprintf(stderr, "model and simulator logs differ\n");
    return ok ? 0 : 1;
}
