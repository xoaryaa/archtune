#pragma once

#include <cstdint>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#include "matmul_trace.hpp"


// ============================================================
// Address translation for the matmul trace: a two-level TLB and a
// radix page-table walker, in front of the L1 data cache.
//
// Every load and store looks up the L1 DTLB. A miss looks up the
// L2 TLB, and a miss there walks the page table: one 8-byte PTE
// read per level, root first. The walker reads PTEs from the L2
// cache, so a walk costs L2 hits, or DRAM accesses when the PTE
// line isn't there. Both TLBs are set-associative with true LRU
// and fill on a miss (the L2 TLB is not kept inclusive).
//
// Page tables, 48-bit virtual addresses, 8-byte PTEs:
//
//   4 KB pages    4 levels of 9 bits   (x86-64, ARMv8 4K granule)
//   16 KB pages   4 levels of 11 bits  (ARMv8 16K granule, macOS)
//   2 MB pages    3 levels of 9 bits   (a 4 KB tree that stops one
//                                       level early at a block entry)
//
// Assumptions and what is not modelled:
//   - Virtual = physical, so the data caches see the same addresses
//     as without translation and their misses don't change.
//   - The tables of each level are laid out back to back in address
//     order. Real tables are scattered pages, but a table is itself
//     page-aligned, so which PTEs share a cache line is the same.
//   - No page-walk cache: every walk reads all levels. Real cores
//     cache the upper levels, so walk reads are an upper bound.
//   - One page size per run, and the same number of TLB entries for
//     any page size. No ASIDs, no misses in flight, no cycles.
// ============================================================

struct PageConfig {
    const char* name;
    std::uint64_t page_bytes;
    unsigned levels;
    unsigned bits_per_level;

    unsigned offset_bits() const {
        unsigned b = 0;
        while ((std::uint64_t(1) << b) < page_bytes) b++;
        return b;
    }
};

inline constexpr PageConfig page_4k{"4 KB", 4096, 4, 9};
inline constexpr PageConfig page_16k{"16 KB", 16384, 4, 11};
inline constexpr PageConfig page_2m{"2 MB", 2 * 1024 * 1024, 3, 9};

// Where the page tables live, far above any matrix.
inline constexpr std::uint64_t page_table_base = std::uint64_t(1) << 40;
inline constexpr std::uint64_t page_table_level_gap = std::uint64_t(1) << 36;

// Address of the PTE that a walk for `va` reads at `level` (0 = root).
// The index into all tables of that level is va >> shift.
inline std::uint64_t pte_addr(const PageConfig& p, unsigned level, std::uint64_t va) {
    const unsigned shift = p.offset_bits() + p.bits_per_level * (p.levels - 1 - level);
    return page_table_base + level * page_table_level_gap + (va >> shift) * 8;
}


struct TlbConfig {
    std::uint64_t entries;
    std::uint64_t ways;

    std::uint64_t sets() const { return entries / ways; }
};

// Set-associative TLB of virtual page numbers, true LRU.
class Tlb {
public:
    explicit Tlb(TlbConfig cfg) : cfg_(cfg) {
        if (cfg.ways == 0 || cfg.sets() == 0 || cfg.sets() * cfg.ways != cfg.entries) {
            throw std::invalid_argument("entries must equal sets * ways");
        }
        entries_.resize(cfg.entries);
    }

    // Returns true on a hit. On a miss the page replaces the least
    // recently used entry of its set.
    bool access(std::uint64_t vpn) {
        ++clock_;
        Entry* set = &entries_[(vpn % cfg_.sets()) * cfg_.ways];
        Entry* victim = set;
        for (std::uint64_t w = 0; w < cfg_.ways; w++) {
            if (set[w].valid && set[w].vpn == vpn) {
                set[w].last_use = clock_;
                return true;
            }
            if (set[w].last_use < victim->last_use) victim = &set[w];
        }
        *victim = Entry{vpn, clock_, true};
        return false;
    }

private:
    struct Entry {
        std::uint64_t vpn = 0;
        std::uint64_t last_use = 0;
        bool valid = false;
    };

    TlbConfig cfg_;
    std::uint64_t clock_ = 0;
    std::vector<Entry> entries_;
};


struct TlbStats {
    std::uint64_t accesses = 0;        // loads and stores translated
    std::uint64_t l1_misses = 0;       // L1 DTLB misses
    std::uint64_t walks = 0;           // L2 TLB misses
    std::uint64_t cold_walks = 0;      // first touch of a page
    std::uint64_t walk_reads = 0;      // PTE reads, one per level
    std::uint64_t walk_l2_misses = 0;  // PTE reads that missed the L2 cache
};

// L1 data cache with translation in front. trace_matmul() drives it
// through the touch() overload below, like PrefetchingL1.
class TranslatingL1 {
public:
    TranslatingL1(Cache& l1, Cache& l2, PageConfig page, TlbConfig l1_tlb,
                  TlbConfig l2_tlb)
        : l1_(l1), l2_(l2), page_(page), l1_tlb_(l1_tlb), l2_tlb_(l2_tlb) {}

    // `count` back-to-back accesses to one line. A line never crosses
    // a page, so only the first can miss in the TLB.
    void access(std::uint64_t addr, bool write, std::uint64_t count = 1) {
        translate(addr, count);
        l1_.access(addr, write, count);
    }

    const CacheConfig& config() const { return l1_.config(); }
    const TlbStats& stats() const { return stats_; }

private:
    void translate(std::uint64_t addr, std::uint64_t count) {
        stats_.accesses += count;
        const std::uint64_t vpn = addr / page_.page_bytes;
        if (l1_tlb_.access(vpn)) return;
        stats_.l1_misses++;
        if (l2_tlb_.access(vpn)) return;

        stats_.walks++;
        if (seen_.insert(vpn).second) stats_.cold_walks++;
        for (unsigned level = 0; level < page_.levels; level++) {
            stats_.walk_reads++;
            if (l2_.access(pte_addr(page_, level, addr), false) == Cache::Result::miss) {
                stats_.walk_l2_misses++;
            }
        }
    }

    Cache& l1_;
    Cache& l2_;
    PageConfig page_;
    Tlb l1_tlb_;
    Tlb l2_tlb_;
    TlbStats stats_;
    std::unordered_set<std::uint64_t> seen_;
};

inline void touch(TranslatingL1& t, Site, std::uint64_t addr, bool write,
                  std::uint64_t count = 1) {
    t.access(addr, write, count);
}
