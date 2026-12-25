#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>


// ============================================================
// Set-associative cache: true LRU, write-back, write-allocate.
//
// Every miss is put in one of the "3C" classes:
//
//   cold      first time this line is ever touched
//   capacity  a fully associative LRU cache of the same size
//             would have missed too
//   conflict  the fully associative cache would have hit, so the
//             miss is caused by too many lines sharing one set
//
// prefetch() fills a line without a demand access, for the
// prefetchers in prefetch.hpp. It doesn't touch the fully
// associative shadow, so with a prefetcher on, only the total
// miss count is meaningful, not the split into classes.
//
// Not modelled: MSHRs, store buffers, replacement policies other
// than LRU. This counts misses, not cycles.
// ============================================================

struct CacheConfig {
    std::uint64_t size_bytes;
    std::uint64_t ways;
    std::uint64_t line_bytes;

    std::uint64_t lines() const { return size_bytes / line_bytes; }
    std::uint64_t sets() const { return lines() / ways; }
};

struct CacheStats {
    std::uint64_t accesses = 0;
    std::uint64_t cold = 0;
    std::uint64_t capacity = 0;
    std::uint64_t conflict = 0;
    std::uint64_t writebacks = 0;
    std::uint64_t pf_issued = 0;   // prefetch fills
    std::uint64_t pf_useful = 0;   // of those, later hit by a demand access

    std::uint64_t misses() const { return cold + capacity + conflict; }
};


// Fully associative LRU cache, used only to tell capacity misses
// from conflict misses.
class FullyAssociativeLRU {
public:
    explicit FullyAssociativeLRU(std::uint64_t lines) : capacity_(lines) {
        where_.reserve(2 * lines);
    }

    // Returns true on a hit. Either way the line becomes most recent.
    bool touch(std::uint64_t line) {
        auto it = where_.find(line);
        if (it != where_.end()) {
            order_.splice(order_.begin(), order_, it->second);
            return true;
        }
        if (order_.size() == capacity_) {
            where_.erase(order_.back());
            order_.pop_back();
        }
        order_.push_front(line);
        where_[line] = order_.begin();
        return false;
    }

private:
    std::uint64_t capacity_;
    std::list<std::uint64_t> order_;
    std::unordered_map<std::uint64_t, std::list<std::uint64_t>::iterator> where_;
};


class Cache {
public:
    // `next` is the level that serves this cache's misses (or nullptr).
    explicit Cache(CacheConfig cfg, Cache* next = nullptr)
        : cfg_(cfg), next_(next), shadow_(cfg.lines()) {
        if (cfg.ways == 0 || cfg.line_bytes == 0 || cfg.sets() == 0 ||
            cfg.sets() * cfg.ways * cfg.line_bytes != cfg.size_bytes) {
            throw std::invalid_argument("size must equal sets * ways * line");
        }
        ways_.resize(cfg.lines());
    }

    enum class Result { hit, miss, prefetch_hit };

    // `count` back-to-back accesses to one line. Only the first can
    // miss, the rest are hits. prefetch_hit is the first demand hit
    // on a line that a prefetch brought in.
    Result access(std::uint64_t addr, bool write, std::uint64_t count = 1) {
        const std::uint64_t line = addr / cfg_.line_bytes;
        const bool shadow_hit = shadow_.touch(line);

        stats_.accesses += count;
        ++clock_;

        Way* set = &ways_[(line % cfg_.sets()) * cfg_.ways];
        Way* victim = set;

        for (std::uint64_t w = 0; w < cfg_.ways; w++) {
            if (set[w].valid && set[w].line == line) {
                set[w].last_use = clock_;
                set[w].dirty |= write;
                if (set[w].prefetched) {
                    set[w].prefetched = false;
                    stats_.pf_useful++;
                    return Result::prefetch_hit;
                }
                return Result::hit;
            }
            // Invalid ways have last_use = 0, so they are filled first.
            if (set[w].last_use < victim->last_use) {
                victim = &set[w];
            }
        }

        if (seen_.insert(line).second) {
            stats_.cold++;
        } else if (shadow_hit) {
            stats_.conflict++;
        } else {
            stats_.capacity++;
        }

        fill(victim, line, write, false);
        return Result::miss;
    }

    // Bring a line in ahead of use, as the most recent way of its set.
    // Returns false, and does nothing, if the line is already here.
    bool prefetch(std::uint64_t addr) {
        const std::uint64_t line = addr / cfg_.line_bytes;
        Way* set = &ways_[(line % cfg_.sets()) * cfg_.ways];
        Way* victim = set;
        for (std::uint64_t w = 0; w < cfg_.ways; w++) {
            if (set[w].valid && set[w].line == line) return false;
            if (set[w].last_use < victim->last_use) victim = &set[w];
        }
        ++clock_;
        seen_.insert(line);
        stats_.pf_issued++;
        fill(victim, line, false, true);
        return true;
    }

    // Write every dirty line back to the next level, as at the end of
    // a program, so that all stores are counted as traffic.
    void flush() {
        for (Way& w : ways_) {
            if (w.valid && w.dirty) {
                stats_.writebacks++;
                w.dirty = false;
                if (next_) next_->access(w.line * cfg_.line_bytes, true);
            }
        }
    }

    const CacheStats& stats() const { return stats_; }
    const CacheConfig& config() const { return cfg_; }

private:
    struct Way {
        std::uint64_t line = 0;
        std::uint64_t last_use = 0;
        bool valid = false;
        bool dirty = false;
        bool prefetched = false;   // filled by prefetch(), not used yet
    };

    void fill(Way* victim, std::uint64_t line, bool write, bool prefetched) {
        if (victim->valid && victim->dirty) {
            stats_.writebacks++;
            if (next_) next_->access(victim->line * cfg_.line_bytes, true);
        }
        if (next_) next_->access(line * cfg_.line_bytes, false);
        *victim = Way{line, clock_, true, write, prefetched};
    }

    CacheConfig cfg_;
    Cache* next_;
    CacheStats stats_;
    std::uint64_t clock_ = 0;
    std::vector<Way> ways_;
    FullyAssociativeLRU shadow_;
    std::unordered_set<std::uint64_t> seen_;
};
