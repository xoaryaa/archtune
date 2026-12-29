#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>


// ============================================================
// Global-memory coalescing of the kernels in cuda/matmul_gpu.cu.
//
// The L1 of Volta and Turing has 128-byte lines split into four
// 32-byte sectors. The coalescer turns one warp instruction into
// one request per distinct line the 32 lanes touch, and moves only
// the sectors that some lane needs. So a warp access costs
//   lines   = tag lookups in L1
//   sectors = 32-byte pieces moved between L1 and L2
// Lanes that want the same word share it (broadcast).
//
// Each block_ function repeats the global index expressions of one
// kernel for every warp of one block, in program order. Every
// thread does one 4-byte load or store at a time, as in the PTX
// GPGPU-Sim runs.
//
// In the simulator's L1 the first access to a sector on an SM is a
// miss and every later one a hit, loads and stores alike. Stores
// are write-through, so every store sector also goes to L2.
//
// Not modelled: timing, eviction and the order of accesses. Misses
// are first touches, so they are exact only while an SM never has
// to evict, which holds when all blocks of the grid are resident
// at once and the data fits in L1. Blocks are dealt out to SMs
// round-robin, block b on SM b % SMs, which is what GPGPU-Sim does
// when they all fit.
// ============================================================

constexpr unsigned WARP = 32;
constexpr unsigned LINE_BYTES = 128;
constexpr unsigned SECTOR_BYTES = 32;
constexpr unsigned WORD_BYTES = 4;

// A, B and C are separate allocations, far apart and line aligned.
constexpr std::uint64_t BASE_A = 0;
constexpr std::uint64_t BASE_B = 1ull << 34;
constexpr std::uint64_t BASE_C = 2ull << 34;

using WarpAddrs = std::array<std::uint64_t, WARP>;  // byte address per lane

struct Coalesced {
    unsigned words = 0;    // distinct 4-byte words the lanes want
    unsigned lines = 0;
    unsigned sectors = 0;
};

inline Coalesced coalesce(const WarpAddrs& addr) {
    std::array<std::uint64_t, WARP> words, lines, sectors;
    for (unsigned l = 0; l < WARP; l++) {
        words[l] = addr[l] / WORD_BYTES;
        lines[l] = addr[l] / LINE_BYTES;
        sectors[l] = addr[l] / SECTOR_BYTES;
    }
    std::sort(words.begin(), words.end());
    std::sort(lines.begin(), lines.end());
    std::sort(sectors.begin(), sectors.end());
    Coalesced c;
    c.words = unsigned(std::unique(words.begin(), words.end()) - words.begin());
    c.lines = unsigned(std::unique(lines.begin(), lines.end()) - lines.begin());
    c.sectors = unsigned(std::unique(sectors.begin(), sectors.end()) - sectors.begin());
    return c;
}

// The kernels main() launches, with their launch shape.
struct Kernel {
    std::string name;
    unsigned tile = 32;          // block tile (smem*), 32 for naive*, 128 for regtile
    unsigned threads = 1024;     // per block
    unsigned smem_bytes = 0;     // per block
};

inline Kernel kernel_by_name(const std::string& name) {
    Kernel k{name};
    if (name.rfind("smem", 0) == 0) {
        k.tile = std::stoul(name.substr(name.find_first_of("0123456789")));
        k.threads = k.tile * k.tile;
        k.smem_bytes = 2 * k.tile * k.tile * WORD_BYTES;
    } else if (name.rfind("regtile", 0) == 0) {
        k.tile = 128;
        k.threads = 256;
        k.smem_bytes = 2 * 128 * 8 * WORD_BYTES;  // padding left out, it is small
    }
    return k;
}

inline unsigned grid_width(const Kernel& k, unsigned N) { return N / k.tile; }

// Calls f(addrs, is_store) for every global warp instruction of
// block (bx, by), warp by warp. Requires N to be a multiple of the tile.
template <class F>
void block_accesses(const Kernel& k, unsigned N, unsigned bx, unsigned by, F f) {
    auto a = [&](std::uint64_t r, std::uint64_t c) { return BASE_A + (r * N + c) * WORD_BYTES; };
    auto b = [&](std::uint64_t r, std::uint64_t c) { return BASE_B + (r * N + c) * WORD_BYTES; };
    auto c = [&](std::uint64_t r, std::uint64_t col) { return BASE_C + (r * N + col) * WORD_BYTES; };
    WarpAddrs ad;

    if (k.name == "naive" || k.name == "naive_uncoalesced") {
        // 32x32 threads; warp w is threadIdx.y == w, lane is threadIdx.x.
        const bool coalesced = k.name == "naive";
        for (unsigned w = 0; w < 32; w++) {
            auto row = [&](unsigned l) { return coalesced ? by * 32 + w : bx * 32 + l; };
            auto col = [&](unsigned l) { return coalesced ? bx * 32 + l : by * 32 + w; };
            for (unsigned kk = 0; kk < N; kk++) {
                for (unsigned l = 0; l < WARP; l++) ad[l] = a(row(l), kk);
                f(ad, false);
                for (unsigned l = 0; l < WARP; l++) ad[l] = b(kk, col(l));
                f(ad, false);
            }
            for (unsigned l = 0; l < WARP; l++) ad[l] = c(row(l), col(l));
            f(ad, true);
        }
    } else if (k.name.rfind("smem", 0) == 0) {
        // smem<T> and smem_rt: T x T threads, tid = ty * T + tx.
        const unsigned T = k.tile;
        for (unsigned w = 0; w < T * T; w += WARP) {
            auto tx = [&](unsigned l) { return (w + l) % T; };
            auto ty = [&](unsigned l) { return (w + l) / T; };
            for (unsigned t = 0; t < N; t += T) {
                for (unsigned l = 0; l < WARP; l++) ad[l] = a(by * T + ty(l), t + tx(l));
                f(ad, false);
                for (unsigned l = 0; l < WARP; l++) ad[l] = b(t + ty(l), bx * T + tx(l));
                f(ad, false);
            }
            for (unsigned l = 0; l < WARP; l++) ad[l] = c(by * T + ty(l), bx * T + tx(l));
            f(ad, true);
        }
    } else {
        // regtile: BM = BN = 128, BK = 8, TM = TN = 8, 256 threads.
        for (unsigned w = 0; w < 256; w += WARP) {
            for (unsigned bk = 0; bk < N; bk += 8) {
                for (unsigned off = 0; off < 128; off += 32) {      // STRIDE_A = 256 / 8
                    for (unsigned l = 0; l < WARP; l++)
                        ad[l] = a(by * 128 + (w + l) / 8 + off, bk + (w + l) % 8);
                    f(ad, false);
                }
                for (unsigned off = 0; off < 8; off += 2) {         // STRIDE_B = 256 / 128
                    for (unsigned l = 0; l < WARP; l++)
                        ad[l] = b(bk + (w + l) / 128 + off, bx * 128 + (w + l) % 128);
                    f(ad, false);
                }
            }
            for (unsigned i = 0; i < 8; i++) {
                for (unsigned j = 0; j < 8; j++) {
                    for (unsigned l = 0; l < WARP; l++) {
                        const unsigned thread_row = (w + l) / 16, thread_col = (w + l) % 16;
                        ad[l] = c(by * 128 + thread_row * 8 + i, bx * 128 + thread_col * 8 + j);
                    }
                    f(ad, true);
                }
            }
        }
    }
}

// What the L1s of the whole GPU see.
struct Traffic {
    std::uint64_t insts = 0;          // warp instructions, loads and stores
    std::uint64_t words = 0;          // distinct words wanted, summed over instructions
    std::uint64_t lines = 0;          // tag lookups
    std::uint64_t sectors = 0;        // L1 accesses, as GPGPU-Sim counts them
    std::uint64_t misses = 0;         // first touches of a sector on an SM
    std::uint64_t load_misses = 0;
    std::uint64_t store_sectors = 0;  // written through to L2
    std::uint64_t max_sm_sectors = 0; // largest footprint of one SM

    std::uint64_t l2_accesses() const { return load_misses + store_sectors; }
};

// The first `blocks` blocks of the grid (0 = all of them), block b on
// SM b % sms, no eviction.
inline Traffic grid_traffic(const Kernel& k, unsigned N, unsigned sms, unsigned blocks = 0) {
    const unsigned gx = grid_width(k, N);
    if (blocks == 0) blocks = gx * gx;
    std::vector<std::unordered_set<std::uint64_t>> seen(sms);
    Traffic t;
    for (unsigned b = 0; b < blocks; b++) {
        auto& sm = seen[b % sms];
        block_accesses(k, N, b % gx, b / gx, [&](const WarpAddrs& ad, bool store) {
            const Coalesced c = coalesce(ad);
            t.insts++;
            t.words += c.words;
            t.lines += c.lines;
            t.sectors += c.sectors;
            if (store) t.store_sectors += c.sectors;
            std::array<std::uint64_t, WARP> s;
            for (unsigned l = 0; l < WARP; l++) s[l] = ad[l] / SECTOR_BYTES;
            std::sort(s.begin(), s.end());
            for (unsigned l = 0; l < WARP; l++) {
                if (l > 0 && s[l] == s[l - 1]) continue;
                if (sm.insert(s[l]).second) {
                    t.misses++;
                    if (!store) t.load_misses++;
                }
            }
        });
    }
    for (const auto& sm : seen) t.max_sm_sectors = std::max<std::uint64_t>(t.max_sm_sectors, sm.size());
    return t;
}

// Blocks one SM can hold at once, from the launch shape alone
// (registers are left out here; t4_resident_blocks in roofline.hpp adds
// them, and on sm_75 they hold regtile to 1 block per SM).
inline unsigned resident_blocks(const Kernel& k, unsigned max_threads, unsigned max_blocks,
                                unsigned smem_per_sm) {
    unsigned n = std::min(max_blocks, max_threads / k.threads);
    if (k.smem_bytes > 0) n = std::min(n, smem_per_sm / k.smem_bytes);
    return n;
}
