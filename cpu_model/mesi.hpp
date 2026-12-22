#pragma once

#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cache_sim.hpp"


// ============================================================
// Private L1 caches kept coherent with MESI over a snooping bus.
//
// Each core has a set-associative, true-LRU, write-back L1 (same
// replacement as cache_sim.hpp). Lines are in one of
//
//   I  not present
//   S  clean, other caches may also have it
//   E  clean, no other cache has it (a later write needs no bus)
//   M  dirty, no other cache has it
//
// Bus transactions are atomic and seen by every other cache:
//
//   BusRd    read miss. An M copy is written back and supplies the
//            data, and every E/M copy drops to S.
//   BusRdX   write miss. Every other copy is invalidated.
//   BusUpgr  write hit on S. Every other copy is invalidated.
//
// Misses are split into
//
//   cold         this core has never had the line
//   replacement  this core evicted it (capacity or conflict)
//   true share   another core invalidated it by writing a word that
//                this access uses
//   false share  another core invalidated it, but only by writing
//                other words of the line
//
// Not modelled: timing, the shared L2 (a miss not served by another
// cache goes to "memory"), directories or snoop filters, write
// buffers, and transient states. A load followed by a store to the
// same line is one read-for-ownership (BusRdX), not BusRd + BusUpgr.
// ============================================================

enum class Mesi : std::uint8_t { I, S, E, M };

struct CoherenceStats {
    std::uint64_t accesses = 0;
    std::uint64_t cold = 0;
    std::uint64_t replacement = 0;
    std::uint64_t true_share = 0;
    std::uint64_t false_share = 0;

    std::uint64_t bus_rd = 0;
    std::uint64_t bus_rdx = 0;
    std::uint64_t bus_upgr = 0;
    std::uint64_t invalidations = 0;   // copies killed in other caches
    std::uint64_t cache_to_cache = 0;  // misses served by another L1
    std::uint64_t writebacks = 0;      // M evictions + M copies flushed by BusRd

    std::uint64_t misses() const { return cold + replacement + true_share + false_share; }
    std::uint64_t coherence() const { return true_share + false_share; }
    std::uint64_t bus() const { return bus_rd + bus_rdx + bus_upgr; }
};

class MesiSystem {
public:
    static constexpr std::uint64_t kWord = 4;  // one float

    MesiSystem(int cores, CacheConfig cfg) : cfg_(cfg), cores_(cores) {
        if (cores < 1 || cfg.ways == 0 || cfg.line_bytes % kWord != 0 ||
            cfg.sets() == 0 ||
            cfg.sets() * cfg.ways * cfg.line_bytes != cfg.size_bytes) {
            throw std::invalid_argument("bad core count or cache geometry");
        }
        for (Core& c : cores_) c.ways.resize(cfg.lines());
    }

    // Core `core` touches `words` consecutive words starting at `addr`
    // (all in one line), each `reps` times, back to back. Only the
    // first touch can miss.
    void access(int core, std::uint64_t addr, bool write,
                std::uint64_t words = 1, std::uint64_t reps = 1) {
        const std::uint64_t line = addr / cfg_.line_bytes;
        const std::uint64_t word0 = (addr % cfg_.line_bytes) / kWord;
        if (word0 + words > cfg_.line_bytes / kWord) {
            throw std::invalid_argument("access crosses a line");
        }
        Core& me = cores_[core];
        stats_.accesses += words * reps;
        ++clock_;

        Way* way = find(me, line);
        if (way) {
            way->last_use = clock_;
            if (write && way->state == Mesi::S) {
                stats_.bus_upgr++;
                invalidate_others(core, line);
            }
            if (write) way->state = Mesi::M;  // E -> M needs no bus
        } else {
            classify_miss(core, line, word0, words);
            way = fill(me, line, write ? bus_rdx(core, line) : bus_rd(core, line));
        }
        if (write) {
            Written& w = written_[line];
            if (w.empty()) w.resize(cfg_.line_bytes / kWord);
            for (std::uint64_t i = word0; i < word0 + words; i++) w[i] = {clock_, core};
        }
    }

    Mesi state(int core, std::uint64_t addr) const {
        const Way* w = find(cores_[core], addr / cfg_.line_bytes);
        return w ? w->state : Mesi::I;
    }

    // Single writer: a line in M or E is in no other cache.
    // Returns the number of lines that break it (0 if coherent).
    std::uint64_t check_invariant() const {
        std::unordered_map<std::uint64_t, std::pair<int, int>> seen;  // line -> (copies, owners)
        for (const Core& c : cores_) {
            for (const Way& w : c.ways) {
                if (w.state == Mesi::I) continue;
                auto& s = seen[w.line];
                s.first++;
                s.second += (w.state == Mesi::M || w.state == Mesi::E);
            }
        }
        std::uint64_t bad = 0;
        for (auto& [line, s] : seen) bad += (s.second > 1 || (s.second == 1 && s.first > 1));
        return bad;
    }

    const CoherenceStats& stats() const { return stats_; }
    const CacheConfig& config() const { return cfg_; }
    int cores() const { return int(cores_.size()); }

private:
    struct Way {
        std::uint64_t line = 0;
        std::uint64_t last_use = 0;
        Mesi state = Mesi::I;
    };
    struct Core {
        std::vector<Way> ways;
        std::unordered_set<std::uint64_t> seen;                  // lines ever held
        std::unordered_map<std::uint64_t, std::uint64_t> lost;   // line -> time invalidated
    };
    struct Write { std::uint64_t time = 0; int core = -1; };
    using Written = std::vector<Write>;  // last write to each word of a line

    Way* set_of(Core& c, std::uint64_t line) const {
        return &c.ways[(line % cfg_.sets()) * cfg_.ways];
    }
    Way* find(Core& c, std::uint64_t line) const {
        Way* set = set_of(c, line);
        for (std::uint64_t w = 0; w < cfg_.ways; w++) {
            if (set[w].state != Mesi::I && set[w].line == line) return &set[w];
        }
        return nullptr;
    }
    const Way* find(const Core& c, std::uint64_t line) const {
        return find(const_cast<Core&>(c), line);
    }

    void classify_miss(int core, std::uint64_t line, std::uint64_t word0,
                       std::uint64_t words) {
        Core& me = cores_[core];
        auto lost = me.lost.find(line);
        if (lost != me.lost.end()) {
            // True sharing if another core wrote one of our words since
            // the write that killed our copy (that write included).
            bool needed = false;
            auto w = written_.find(line);
            for (std::uint64_t i = word0; w != written_.end() && i < word0 + words; i++) {
                const Write& last = w->second[i];
                needed |= (last.core != core && last.time >= lost->second);
            }
            (needed ? stats_.true_share : stats_.false_share)++;
            me.lost.erase(lost);
        } else if (me.seen.insert(line).second) {
            stats_.cold++;
        } else {
            stats_.replacement++;
        }
    }

    // Returns the state the requester gets.
    Mesi bus_rd(int core, std::uint64_t line) {
        stats_.bus_rd++;
        bool shared = false;
        for (int c = 0; c < cores(); c++) {
            Way* w = c == core ? nullptr : find(cores_[c], line);
            if (!w) continue;
            if (w->state == Mesi::M) stats_.writebacks++;
            w->state = Mesi::S;
            shared = true;
        }
        if (shared) stats_.cache_to_cache++;
        return shared ? Mesi::S : Mesi::E;
    }

    Mesi bus_rdx(int core, std::uint64_t line) {
        stats_.bus_rdx++;
        if (invalidate_others(core, line)) stats_.cache_to_cache++;
        return Mesi::M;
    }

    // Returns the number of copies killed.
    int invalidate_others(int core, std::uint64_t line) {
        int killed = 0;
        for (int c = 0; c < cores(); c++) {
            Way* w = c == core ? nullptr : find(cores_[c], line);
            if (!w) continue;
            // A dirty copy moves to the requester; no memory write.
            w->state = Mesi::I;
            cores_[c].lost[line] = clock_;
            killed++;
        }
        stats_.invalidations += killed;
        return killed;
    }

    Way* fill(Core& me, std::uint64_t line, Mesi state) {
        Way* set = set_of(me, line);
        Way* victim = set;
        for (std::uint64_t w = 0; w < cfg_.ways; w++) {
            // Invalid ways count as least recent, so they are filled first.
            const std::uint64_t use = set[w].state == Mesi::I ? 0 : set[w].last_use;
            const std::uint64_t best = victim->state == Mesi::I ? 0 : victim->last_use;
            if (use < best) victim = &set[w];
        }
        if (victim->state == Mesi::M) stats_.writebacks++;
        *victim = Way{line, clock_, state};
        return victim;
    }

    CacheConfig cfg_;
    std::vector<Core> cores_;
    CoherenceStats stats_;
    std::uint64_t clock_ = 0;
    std::unordered_map<std::uint64_t, Written> written_;
};
