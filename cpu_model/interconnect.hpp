#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "parallel_trace.hpp"


// ============================================================
// What carries the L1 misses of the 4-core matmul to a shared L2.
//
// mesi.hpp says which accesses miss and what bus transactions they
// cause, but not how long they take. Here every core runs its part
// of the loop nest at a fixed rate of FMAs per cycle, and each L1
// miss becomes a message that has to cross one of three fabrics to
// a banked L2 and come back with the line:
//
//   ideal     no contention: every fetch takes 1 + L2 latency +
//             line / width cycles
//   bus       one shared, split-transaction bus. The request (1
//             cycle), the data coming back (line / width cycles)
//             and every writeback all queue for the same wires
//   crossbar  each L2 bank has its own input port and each core its
//             own return port, so two messages only wait for each
//             other if they go to the same bank or the same core
//
// Lines are interleaved over the banks (bank = line % banks). The
// L2 is fully pipelined and always hits: at N=512 all three
// matrices fit in it, so a cold miss costs the same as any other.
//
// Each port is a list of reserved cycles. A message takes the first
// free stretch long enough for it at or after the cycle it gets
// there, so whoever arrives first is served first, and a later
// message can still use a gap that an earlier one left.
//
// A core may have `mshrs` misses in flight. It goes on computing
// after a miss and only stops when all of them are in flight, until
// the oldest one comes back. With 1 that is a blocking cache. With
// more it is optimistic: nothing waits for the data it missed on.
//
// Not modelled: directories. A crossbar can't snoop, so a real one
// needs a directory at the L2, which forwards a miss to the core
// that owns the line and sends invalidations as messages. Here
// those cost nothing on either fabric, which flatters the crossbar
// for coherence misses. Also not modelled: DRAM, the core pipeline
// (an L1 hit costs nothing beyond its FMAs), store buffers and
// prefetchers.
// ============================================================

enum class Fabric { ideal, bus, crossbar };

inline const char* fabric_name(Fabric f) {
    return f == Fabric::ideal ? "ideal" : f == Fabric::bus ? "bus" : "crossbar";
}

struct FabricConfig {
    std::uint64_t line_bytes = 128;
    std::uint64_t width_bytes = 32;   // per port per cycle
    std::uint64_t l2_latency = 16;    // cycles from request to data ready
    std::uint64_t banks = 8;

    std::uint64_t data_cycles() const { return line_bytes / width_bytes; }
};

// Busy stretches [start, end) of one port, sorted and not overlapping.
class Port {
public:
    // Earliest start >= `earliest` with `len` free cycles; reserves them.
    std::uint64_t reserve(std::uint64_t earliest, std::uint64_t len) {
        std::uint64_t start = earliest;
        std::size_t pos = 0;
        for (; pos < busy_.size(); pos++) {
            const auto [s, e] = busy_[pos];
            if (e <= start) continue;
            if (s >= start + len) break;
            start = e;
        }
        busy_.insert(busy_.begin() + pos, {start, start + len});
        busy_cycles_ += len;
        return start;
    }
    // Forget stretches that end by `now`; nothing will ask for them.
    void prune(std::uint64_t now) {
        std::size_t n = 0;
        while (n < busy_.size() && busy_[n].second <= now) n++;
        busy_.erase(busy_.begin(), busy_.begin() + n);
    }
    std::uint64_t busy_cycles() const { return busy_cycles_; }

private:
    std::vector<std::pair<std::uint64_t, std::uint64_t>> busy_;
    std::uint64_t busy_cycles_ = 0;
};

class Interconnect {
public:
    Interconnect(Fabric f, int cores, FabricConfig cfg) : f_(f), cfg_(cfg) {
        if (cfg.banks == 0 || cfg.width_bytes == 0 || cfg.line_bytes % cfg.width_bytes) {
            throw std::invalid_argument("bad fabric config");
        }
        // bus: port 0 only. crossbar: bank inputs, then core returns.
        ports_.resize(f == Fabric::crossbar ? cfg.banks + cores : 1);
    }

    // A miss (with_data) or an upgrade (just an ack) sent by `core` at
    // cycle `t`. Returns the cycle the reply has fully arrived.
    std::uint64_t fetch(int core, std::uint64_t line, std::uint64_t t, bool with_data) {
        const std::uint64_t reply = with_data ? cfg_.data_cycles() : 1;
        std::uint64_t done;
        if (f_ == Fabric::ideal) {
            done = t + 1 + cfg_.l2_latency + reply;
        } else {
            const std::uint64_t sent = to_bank(line).reserve(t, 1) + 1;
            done = to_core(core).reserve(sent + cfg_.l2_latency, reply) + reply;
        }
        latency_ += done - t;
        return done;
    }

    // A dirty line going back to its bank: a header and the data.
    // Nobody waits for it, but it takes up the port.
    void writeback(std::uint64_t line, std::uint64_t t) {
        if (f_ != Fabric::ideal) to_bank(line).reserve(t, 1 + cfg_.data_cycles());
    }

    void prune(std::uint64_t now) {
        for (Port& p : ports_) p.prune(now);
    }

    // Busiest port's reserved cycles (the bus, or one crossbar port).
    std::uint64_t max_busy() const {
        std::uint64_t m = 0;
        for (const Port& p : ports_) m = std::max(m, p.busy_cycles());
        return m;
    }
    std::uint64_t total_latency() const { return latency_; }
    const FabricConfig& config() const { return cfg_; }
    Fabric fabric() const { return f_; }

private:
    Port& to_bank(std::uint64_t line) {
        return ports_[f_ == Fabric::crossbar ? line % cfg_.banks : 0];
    }
    Port& to_core(int core) {
        return ports_[f_ == Fabric::crossbar ? cfg_.banks + core : 0];
    }

    Fabric f_;
    FabricConfig cfg_;
    std::vector<Port> ports_;
    std::uint64_t latency_ = 0;
};


struct TimedStats {
    std::uint64_t cycles = 0;         // until the last core is done
    std::uint64_t fetches = 0;        // BusRd + BusRdX
    std::uint64_t upgrades = 0;       // BusUpgr
    std::uint64_t writebacks = 0;
    std::uint64_t compute_cycles = 0; // busiest core's FMAs / rate
    std::vector<std::uint64_t> core_cycles;

    double avg_latency(const Interconnect& net) const {
        const std::uint64_t n = fetches + upgrades;
        return n ? double(net.total_latency()) / n : 0.0;
    }
};

// Runs the split matmul on `sys` with timing from `net`. The core
// that is furthest behind always goes next, so MESI sees the
// accesses in the order of their cycles, and messages are sent to
// the fabric in that order too.
inline TimedStats run_timed_matmul(MesiSystem& sys, Interconnect& net, MatmulLayout m,
                                   std::uint64_t tile, Split split,
                                   std::uint64_t fma_per_cycle, std::uint64_t mshrs) {
    const int cores = sys.cores();
    const FabricConfig& fc = net.config();
    // A victim sits in the same L1 set as the line that evicted it, so
    // it is in the same bank if the bank count divides the set count.
    if (fc.line_bytes != sys.config().line_bytes || sys.config().sets() % fc.banks ||
        fma_per_cycle == 0 || mshrs == 0) {
        throw std::invalid_argument("fabric and L1 don't match");
    }
    struct Core {
        CoreTrace trace;
        std::uint64_t time = 0, fma = 0, carry = 0;
        std::vector<std::uint64_t> in_flight;  // completion cycles
        bool done = false;
    };
    std::vector<Core> cs;
    for (int c = 0; c < cores; c++) {
        cs.push_back({CoreTrace(m, tile, fc.line_bytes, split, c, cores), 0, 0, 0, {}, false});
    }

    TimedStats st;
    for (;;) {
        int c = -1;
        for (int i = 0; i < cores; i++) {
            if (!cs[i].done && (c < 0 || cs[i].time < cs[c].time)) c = i;
        }
        if (c < 0) break;
        Core& me = cs[c];
        net.prune(me.time);  // no core is earlier, so no message either

        Access a;
        if (!me.trace.next(a)) {
            for (std::uint64_t t : me.in_flight) me.time = std::max(me.time, t);
            me.done = true;
            continue;
        }
        const CoherenceStats before = sys.stats();
        sys.access(c, a.addr, a.write, a.words, a.reps);
        const CoherenceStats& after = sys.stats();
        const std::uint64_t line = a.addr / fc.line_bytes;

        for (std::uint64_t w = before.writebacks; w < after.writebacks; w++) {
            net.writeback(line, me.time);
            st.writebacks++;
        }
        const bool miss = after.bus_rd + after.bus_rdx > before.bus_rd + before.bus_rdx;
        const bool upgr = after.bus_upgr > before.bus_upgr;
        if (miss || upgr) {
            (miss ? st.fetches : st.upgrades)++;
            me.in_flight.push_back(net.fetch(c, line, me.time, miss));
            if (me.in_flight.size() == mshrs) {
                auto oldest = std::min_element(me.in_flight.begin(), me.in_flight.end());
                me.time = std::max(me.time, *oldest);
                me.in_flight.erase(oldest);
            }
        }
        // Each B word is one FMA; the A and C accesses ride along.
        if (!a.write && a.addr >= m.bytes() && a.addr < 2 * m.bytes()) {
            me.fma += a.words;
            me.carry += a.words;
            me.time += me.carry / fma_per_cycle;
            me.carry %= fma_per_cycle;
        }
    }
    for (const Core& me : cs) {
        st.core_cycles.push_back(me.time);
        st.cycles = std::max(st.cycles, me.time);
        st.compute_cycles = std::max(st.compute_cycles, me.fma / fma_per_cycle);
    }
    return st;
}
