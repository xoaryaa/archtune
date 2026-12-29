#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "roofline.hpp"


// ============================================================
//   ./roofline <path to cuda/results/t4>
//
// Reads the measured T4 medians at N=4096 (t4_n4096.txt) and the
// Nsight metrics of smem32 (smem32.csv), and prints
// 1. what each kernel has to move at N=4096, and the time that takes
//    at the T4's peak rates, next to the measured time,
// 2. the Nsight DRAM bytes of smem32 at N=2048 against the two
//    traffic estimates,
// 3. how much of the naive kernels' L1 traffic must have been served
//    on chip, given how fast they ran.
// Everything except the measured columns is modelled.
// ============================================================

static std::map<std::string, double> read_medians(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "can't read %s\n", path.c_str());
        std::exit(1);
    }
    std::map<std::string, double> ms;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string name;
        double median;
        if (s >> name >> median) ms[name] = median;
    }
    return ms;
}

// dram__bytes_read.sum (GB) from the Nsight CSV: a header row, a units row, one data row.
static double nsight_dram_gb(const std::string& path) {
    std::ifstream in(path);
    std::string header, units, data;
    std::getline(in, header);
    std::getline(in, units);
    std::getline(in, data);
    auto fields = [](const std::string& row) {
        std::vector<std::string> f;
        std::string cur;
        bool quoted = false;
        for (char c : row) {
            if (c == '"') quoted = !quoted;
            else if (c == ',' && !quoted) { f.push_back(cur); cur.clear(); }
            else cur += c;
        }
        f.push_back(cur);
        return f;
    };
    const auto h = fields(header), u = fields(units), d = fields(data);
    for (size_t i = 0; i < h.size() && i < d.size(); i++) {
        if (h[i] == "dram__bytes_read.sum") {
            if (u[i] != "Gbyte") break;
            return std::stod(d[i]);
        }
    }
    std::fprintf(stderr, "no dram__bytes_read.sum in Gbyte in %s\n", path.c_str());
    std::exit(1);
}

static const char* KERNELS[] = {"naive_uncoalesced", "naive", "smem8", "smem16", "smem32",
                                "smem_rt8", "smem_rt16", "smem_rt32", "regtile"};

static void roofline_table(const std::map<std::string, double>& ms, unsigned N) {
    const double flops = 2.0 * N * N * N;
    std::printf("T4 peaks: %.2f TFLOP/s FP32 at %.0f MHz, %.0f GB/s DRAM, ridge at %.1f FLOP per DRAM byte\n\n",
                t4::peak_flops() / 1e12, t4::CLOCK_HZ / 1e6, t4::DRAM_BYTES_PER_S / 1e9,
                t4::peak_flops() / t4::DRAM_BYTES_PER_S);

    std::printf("N = %u, what each kernel moves (modelled):\n\n", N);
    std::printf("| kernel | blocks per SM | smem cycles per warp FMA | DRAM GB, compulsory "
                "| waves | no sharing | FLOP per DRAM byte, no sharing | largest wave step (KB) |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");
    for (const char* name : KERNELS) {
        const Kernel k = kernel_by_name(name);
        const unsigned per_sm = t4_resident_blocks(k);
        const DramTraffic d = dram_traffic(k, N, t4::SMS * per_sm);
        std::printf("| %s | %u | %.3f | %.2f | %.2f | %.2f | %.1f | %.0f |\n", name, per_sm,
                    smem_cycles_per_warp_fma(k), d.compulsory / 1e9, d.waves / 1e9,
                    d.no_sharing / 1e9, flops / d.no_sharing, d.wave_step_bytes / 1024);
    }

    std::printf("\nN = %u, time at peak rate (modelled) against the measured median:\n\n", N);
    std::printf("| kernel | measured ms | %% of FP32 peak | FMA ms | DRAM ms, waves | no sharing "
                "| shared ms | measured / largest | DRAM bandwidth used | shared busy |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (const char* name : KERNELS) {
        if (!ms.count(name)) continue;
        const double t = ms.at(name) / 1e3;
        const Ceilings c = t4_ceilings(kernel_by_name(name), N);
        std::printf("| %s | %.1f | %.1f%% | %.1f | %.1f | %.1f | %.1f | %.1f | %.0f-%.0f%% | %.0f%% |\n",
                    name, t * 1e3, 100 * flops / t / t4::peak_flops(), c.fma * 1e3,
                    c.dram_waves * 1e3, c.dram_no_sharing * 1e3, c.smem * 1e3, t / c.bound(),
                    100 * c.dram_waves / t, 100 * c.dram_no_sharing / t, 100 * c.smem / t);
    }
    if (ms.count("cublas")) {
        const double t = ms.at("cublas") / 1e3;
        std::printf("| cublas | %.1f | %.1f%% | %.1f | | | | | | |\n", t * 1e3,
                    100 * flops / t / t4::peak_flops(), t4_ceilings(kernel_by_name("regtile"), N).fma * 1e3);
    }
}

static void nsight_check(double measured_gb, unsigned N) {
    const Kernel k = kernel_by_name("smem32");
    const DramTraffic d = dram_traffic(k, N, t4::SMS * t4_resident_blocks(k));
    const double reads_waves = (d.waves - double(N) * N * WORD_BYTES) / 1e9;
    const double reads_none = (d.no_sharing - double(N) * N * WORD_BYTES) / 1e9;
    std::printf("\nsmem32, N = %u, DRAM bytes read:\n\n", N);
    std::printf("| compulsory (GB) | waves | Nsight, measured | no sharing | measured within estimates |\n");
    std::printf("|---:|---:|---:|---:|---|\n");
    std::printf("| %.3f | %.3f | %.3f | %.3f | %s |\n", 2.0 * N * N * WORD_BYTES / 1e9, reads_waves,
                measured_gb, reads_none,
                reads_waves <= measured_gb && measured_gb <= reads_none ? "yes" : "NO");
}

// If every L1 load sector came from DRAM, the run would need this
// much DRAM bandwidth. Anything above 100% must have hit on chip.
static void on_chip_floor(const std::map<std::string, double>& ms, unsigned N) {
    std::printf("\nN = %u, L1 load sectors against what DRAM could deliver in the measured time:\n\n", N);
    std::printf("| kernel | L1 load sectors (GB) | DRAM could deliver (GB) | at least this share served on chip |\n");
    std::printf("|---|---:|---:|---:|\n");
    for (const char* name : {"naive_uncoalesced", "naive"}) {
        const Kernel k = kernel_by_name(name);
        const Traffic one = grid_traffic(k, N, 1, 1);
        const double blocks = double(grid_width(k, N)) * grid_width(k, N);
        const double l1 = blocks * double(one.sectors - one.store_sectors) * SECTOR_BYTES;
        const double dram = t4::DRAM_BYTES_PER_S * ms.at(name) / 1e3;
        std::printf("| %s | %.0f | %.0f | %.0f%% |\n", name, l1 / 1e9, dram / 1e9,
                    std::max(0.0, 100 * (1 - dram / l1)));
    }
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <path to cuda/results/t4>\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    const auto ms4096 = read_medians(dir + "/t4_n4096.txt");
    roofline_table(ms4096, 4096);
    nsight_check(nsight_dram_gb(dir + "/smem32.csv"), 2048);
    on_chip_floor(ms4096, 4096);
    return 0;
}
