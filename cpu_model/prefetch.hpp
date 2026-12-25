#pragma once

#include <cstdint>
#include <stdexcept>

#include "cache_sim.hpp"
#include "matmul_trace.hpp"


// ============================================================
// L1 data prefetchers, to see which of the tiled matmul's misses
// a prefetcher could hide.
//
//   next_line  tagged next-line (Smith, 1982). A demand miss on
//              line L, or the first demand hit on a line that was
//              prefetched, fetches L+1 .. L+degree. It needs no
//              table, and it only follows streams that go up by one
//              line at a time.
//
//   stride     reference prediction table (Chen and Baer, 1995).
//              One entry per load/store site: the last line it
//              touched, the stride between its last two lines, and
//              a 2-bit confidence. Once the same stride is seen
//              twice in a row, each access fetches line + d*stride
//              for d = 1 .. degree.
//
// Both see every demand access, line by line, as the trace sends it.
// Prefetches go to the L1 as the most recent way of their set, and
// are fetched from the L2 like a miss.
//
// Not modelled: time. A prefetch arrives at once, so a covered miss
// is one a prefetcher with enough lead time would hide; a real one
// can be late. Also no limit on prefetches in flight, no page
// boundary checks, and no throttling when accuracy drops.
// ============================================================

enum class PrefetchKind { none, next_line, stride };

struct PrefetchConfig {
    PrefetchKind kind = PrefetchKind::none;
    std::uint64_t degree = 1;
};


class PrefetchingL1 {
public:
    PrefetchingL1(Cache& l1, PrefetchConfig cfg) : l1_(l1), cfg_(cfg) {
        if (cfg.kind != PrefetchKind::none && cfg.degree == 0) {
            throw std::invalid_argument("degree must be at least 1");
        }
    }

    void access(Site site, std::uint64_t addr, bool write, std::uint64_t count = 1) {
        const std::uint64_t line_bytes = l1_.config().line_bytes;
        const std::uint64_t line = addr / line_bytes;
        const Cache::Result r = l1_.access(addr, write, count);

        if (cfg_.kind == PrefetchKind::next_line) {
            if (r == Cache::Result::hit) return;
            for (std::uint64_t d = 1; d <= cfg_.degree; d++) {
                l1_.prefetch((line + d) * line_bytes);
            }
        } else if (cfg_.kind == PrefetchKind::stride) {
            Entry& e = table_[site];
            if (!e.valid) {
                e = Entry{line, 0, 0, true};
                return;
            }
            // Same line again, as when the next k stays on the same
            // line of A or C: nothing to learn.
            if (line == e.last) return;

            const std::int64_t delta = std::int64_t(line - e.last);
            if (delta == e.stride) {
                if (e.conf < 3) e.conf++;
            } else if (e.conf > 0) {
                e.conf--;
            } else {
                e.stride = delta;
            }
            e.last = line;

            if (e.conf >= 2) {
                for (std::uint64_t d = 1; d <= cfg_.degree; d++) {
                    const std::int64_t target = std::int64_t(line) + std::int64_t(d) * e.stride;
                    if (target >= 0) l1_.prefetch(std::uint64_t(target) * line_bytes);
                }
            }
        }
    }

    const CacheConfig& config() const { return l1_.config(); }
    const CacheStats& stats() const { return l1_.stats(); }

private:
    struct Entry {
        std::uint64_t last = 0;
        std::int64_t stride = 0;
        unsigned conf = 0;
        bool valid = false;
    };

    Cache& l1_;
    PrefetchConfig cfg_;
    Entry table_[3];   // one per Site
};

inline void touch(PrefetchingL1& c, Site site, std::uint64_t addr, bool write,
                  std::uint64_t count = 1) {
    c.access(site, addr, write, count);
}
