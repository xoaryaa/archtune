#include <cstdio>

#include "tlb.hpp"

static int failures = 0;

#define CHECK_EQ(got, want)                                                  \
    do {                                                                     \
        const unsigned long long g_ = (got), w_ = (want);                    \
        if (g_ != w_) {                                                      \
            std::printf("FAIL %s:%d  %s = %llu, want %llu\n",                \
                        __FILE__, __LINE__, #got, g_, w_);                   \
            failures++;                                                      \
        }                                                                    \
    } while (0)

static const TlbConfig big_l1_tlb{128, 4}, big_l2_tlb{2048, 8};


// 4 entries, 2 ways: pages 0, 2 and 4 all map to set 0.
void test_tlb_lru() {
    Tlb t({4, 2});
    CHECK_EQ(t.access(0), 0);
    CHECK_EQ(t.access(2), 0);
    CHECK_EQ(t.access(0), 1);
    CHECK_EQ(t.access(4), 0);   // evicts 2, the least recent
    CHECK_EQ(t.access(0), 1);
    CHECK_EQ(t.access(2), 0);   // evicts 4
    CHECK_EQ(t.access(1), 0);   // set 1, doesn't disturb set 0
    CHECK_EQ(t.access(0), 1);
    CHECK_EQ(t.access(4), 0);
}

// Indices worked out by hand from the bit fields of the address.
void test_pte_addr() {
    const std::uint64_t base = page_table_base, gap = page_table_level_gap;
    // 4 KB: fields 1 | 2 | 3 | 4 | offset 5
    const std::uint64_t va = (1ull << 39) + (2ull << 30) + (3ull << 21) + (4ull << 12) + 5;
    CHECK_EQ(pte_addr(page_4k, 0, va), base + 1 * 8);
    CHECK_EQ(pte_addr(page_4k, 1, va), base + gap + (512 + 2) * 8);
    CHECK_EQ(pte_addr(page_4k, 2, va), base + 2 * gap + (512 * 512 + 2 * 512 + 3) * 8);
    CHECK_EQ(pte_addr(page_4k, 3, va), base + 3 * gap + (va >> 12) * 8);
    // A 2 MB page is the same tree, ending at the level-2 entry.
    CHECK_EQ(pte_addr(page_2m, 0, va), pte_addr(page_4k, 0, va));
    CHECK_EQ(pte_addr(page_2m, 2, va), pte_addr(page_4k, 2, va));
    // 16 KB: the root takes bits 47 and up, level 1 bits 36-46.
    CHECK_EQ(pte_addr(page_16k, 0, 5ull << 36), base);
    CHECK_EQ(pte_addr(page_16k, 1, 5ull << 36), base + gap + 5 * 8);
    CHECK_EQ(pte_addr(page_16k, 3, 5ull << 14), base + 3 * gap + 5 * 8);
    CHECK_EQ(page_16k.offset_bits(), 14);
    CHECK_EQ(page_2m.offset_bits(), 21);
}

// Reading 64 KB once, line by line. 4 KB pages: 16 walks of 4 reads.
// The three upper PTEs are the same for every page and miss the L2
// only on the first walk. The 16 leaf PTEs are 128 B, one line: one
// more miss. 16 KB pages: 4 walks, and the 4 leaf PTEs share a line.
// 2 MB: a single walk of 3 reads, all cold.
void test_scan_walks() {
    struct Want {
        PageConfig page;
        unsigned walks, reads, l2_misses;
    };
    for (const Want& w : {Want{page_4k, 16, 64, 4}, Want{page_16k, 4, 16, 4},
                          Want{page_2m, 1, 3, 3}}) {
        Cache l2({1 << 20, 8, 128});
        Cache l1({32768, 8, 128}, &l2);
        TranslatingL1 t(l1, l2, w.page, big_l1_tlb, big_l2_tlb);
        for (std::uint64_t a = 0; a < 65536; a += 128) t.access(a, false, 32);
        CHECK_EQ(t.stats().accesses, 65536 / 4);
        CHECK_EQ(t.stats().l1_misses, w.walks);
        CHECK_EQ(t.stats().walks, w.walks);
        CHECK_EQ(t.stats().cold_walks, w.walks);
        CHECK_EQ(t.stats().walk_reads, w.reads);
        CHECK_EQ(t.stats().walk_l2_misses, w.l2_misses);
    }
}

// Three pages in turn through a 2-entry L1 DTLB: LRU misses every
// time, but the 8-entry L2 TLB holds all three, so only 3 walks.
void test_l2_tlb_catches_l1_misses() {
    Cache l2({1 << 20, 8, 128});
    Cache l1({32768, 8, 128}, &l2);
    TranslatingL1 t(l1, l2, page_4k, {2, 2}, {8, 2});
    for (int round = 0; round < 3; round++) {
        for (std::uint64_t p = 0; p < 3; p++) t.access(p * 4096, false);
    }
    CHECK_EQ(t.stats().l1_misses, 9);
    CHECK_EQ(t.stats().walks, 3);
}

// N = 64: each matrix is 16 KB, page-aligned, 48 KB in all. With
// TLBs that hold everything, the walks are one per page: 12 pages
// of 4 KB, 3 of 16 KB, 1 of 2 MB.
void test_matmul_cold_walks() {
    struct Want {
        PageConfig page;
        unsigned pages;
    };
    for (const Want& w : {Want{page_4k, 12}, Want{page_16k, 3}, Want{page_2m, 1}}) {
        for (std::uint64_t tile : {4, 16, 64}) {
            Cache l2({1 << 20, 8, 128});
            Cache l1({32768, 8, 128}, &l2);
            TranslatingL1 t(l1, l2, w.page, big_l1_tlb, big_l2_tlb);
            trace_matmul(t, {64, 64}, tile);
            CHECK_EQ(t.stats().walks, w.pages);
            CHECK_EQ(t.stats().cold_walks, w.pages);
            // B and C (load + store) every FMA, A once per (i, k) per jj tile.
            CHECK_EQ(t.stats().accesses, 64 * 64 * (3 * 64 + 64 / tile));
        }
    }
}

// Translation must not change the data cache's misses (virtual =
// physical), and grouping the j loop by line must not change the
// TLB's counts. Small TLBs so that there are misses to compare.
void test_trace_consistency() {
    for (const PageConfig& page : {page_4k, page_16k})
    for (std::uint64_t ld : {64, 69})
    for (std::uint64_t tile : {4, 16, 64}) {
        Cache plain({4096, 4, 64});
        Cache l2a({1 << 20, 8, 64}), l2b({1 << 20, 8, 64});
        Cache a({4096, 4, 64}, &l2a), b({4096, 4, 64}, &l2b);
        TranslatingL1 ta(a, l2a, page, {4, 2}, {8, 2});
        TranslatingL1 tb(b, l2b, page, {4, 2}, {8, 2});
        trace_matmul(plain, {64, ld}, tile);
        trace_matmul(ta, {64, ld}, tile);
        trace_matmul(tb, {64, ld}, tile, 1);
        CHECK_EQ(a.stats().misses(), plain.stats().misses());
        CHECK_EQ(a.stats().accesses, plain.stats().accesses);
        CHECK_EQ(ta.stats().accesses, tb.stats().accesses);
        CHECK_EQ(ta.stats().l1_misses, tb.stats().l1_misses);
        CHECK_EQ(ta.stats().walks, tb.stats().walks);
        CHECK_EQ(ta.stats().walk_l2_misses, tb.stats().walk_l2_misses);
    }
}

int main() {
    test_tlb_lru();
    test_pte_addr();
    test_scan_walks();
    test_l2_tlb_catches_l1_misses();
    test_matmul_cold_walks();
    test_trace_consistency();
    if (failures == 0) std::printf("all tlb tests passed\n");
    return failures ? 1 : 0;
}
