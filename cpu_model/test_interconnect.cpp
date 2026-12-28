#include <cstdio>
#include <cstdlib>

#include "interconnect.hpp"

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

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
            failures++;                                                      \
        }                                                                    \
    } while (0)

// Defaults: 1 request cycle, 16 cycles of L2, 128 B / 32 B = 4 data cycles.
static const FabricConfig fc;


// A port gives each message the first free stretch that is long enough.
void test_port_first_fit() {
    Port p;
    CHECK_EQ(p.reserve(0, 4), 0);    // [0, 4)
    CHECK_EQ(p.reserve(10, 2), 10);  // [10, 12)
    CHECK_EQ(p.reserve(0, 3), 4);    // fits in the gap: [4, 7)
    CHECK_EQ(p.reserve(5, 5), 12);   // [7, 10) is too short
    CHECK_EQ(p.reserve(7, 3), 7);    // but this one fits it exactly
    CHECK_EQ(p.busy_cycles(), 17);
    p.prune(12);                     // only [12, 17) is left
    CHECK_EQ(p.reserve(12, 1), 17);
    CHECK_EQ(p.busy_cycles(), 18);
}

// No contention: request + L2 + data, or request + L2 + ack.
void test_ideal_latency() {
    Interconnect net(Fabric::ideal, 4, fc);
    CHECK_EQ(net.fetch(0, 0, 100, true), 121);
    CHECK_EQ(net.fetch(1, 0, 100, true), 121);   // nobody waits
    CHECK_EQ(net.fetch(2, 5, 100, false), 118);  // upgrade: 1-cycle ack
    CHECK_EQ(net.total_latency(), 21 + 21 + 18);
}

// Two misses at cycle 0 to different banks. The bus takes the second
// request at cycle 1, and its line has to wait for the first one's
// data, [17, 21), so it arrives at 25. The crossbar has separate
// ports for both, so both lines arrive at 21.
void test_bus_vs_crossbar_two_banks() {
    Interconnect bus(Fabric::bus, 2, fc);
    CHECK_EQ(bus.fetch(0, 0, 0, true), 21);
    CHECK_EQ(bus.fetch(1, 1, 0, true), 25);
    CHECK_EQ(bus.max_busy(), 10);

    Interconnect xbar(Fabric::crossbar, 2, fc);
    CHECK_EQ(xbar.fetch(0, 0, 0, true), 21);
    CHECK_EQ(xbar.fetch(1, 1, 0, true), 21);
    CHECK_EQ(xbar.max_busy(), 4);  // each core's return port
}

// On the crossbar, two misses only collide on a shared bank (the
// request waits a cycle) or a shared core (the data waits).
void test_crossbar_conflicts() {
    Interconnect a(Fabric::crossbar, 2, fc);
    CHECK_EQ(a.fetch(0, 3, 0, true), 21);
    CHECK_EQ(a.fetch(1, 3 + fc.banks, 0, true), 22);  // same bank, other core

    Interconnect b(Fabric::crossbar, 2, fc);
    CHECK_EQ(b.fetch(0, 0, 0, true), 21);
    CHECK_EQ(b.fetch(0, 1, 0, true), 25);  // other bank, same core
}

// A writeback holds the bus for a header and a line, [0, 5), so a
// miss at cycle 0 sends its request at 5 and gets its line at 26.
// On the crossbar it only blocks its own bank's input.
void test_writeback_takes_the_bus() {
    Interconnect bus(Fabric::bus, 1, fc);
    bus.writeback(0, 0);
    CHECK_EQ(bus.fetch(0, 1, 0, true), 26);

    Interconnect xbar(Fabric::crossbar, 1, fc);
    xbar.writeback(0, 0);
    CHECK_EQ(xbar.fetch(0, 1, 0, true), 21);  // bank 1
    CHECK_EQ(xbar.fetch(0, 8, 0, true), 26);  // bank 0: request at 5, data [22, 26)
}

// A split-transaction bus is free between a request and its data, so
// a writeback sent in between fits in that gap and delays nobody.
void test_bus_fills_gaps() {
    Interconnect bus(Fabric::bus, 2, fc);
    CHECK_EQ(bus.fetch(0, 0, 0, true), 21);  // [0, 1) and [17, 21)
    bus.writeback(5, 2);                     // [2, 7)
    CHECK_EQ(bus.fetch(1, 1, 3, true), 28);  // request waits until 7, data [24, 28)
    CHECK_EQ(bus.max_busy(), 15);
}

// One core with an ideal fabric and a blocking L1: every miss adds
// exactly 21 cycles to the FMA time, and MESI sees the same misses
// as the untimed lockstep run.
void test_one_core_ideal_is_compute_plus_latency() {
    const CacheConfig l1{8 * 1024, 4, 128};  // small enough to miss a lot
    for (std::uint64_t rate : {1, 4, 16}) {
        MesiSystem sys(1, l1);
        Interconnect net(Fabric::ideal, 1, fc);
        const TimedStats s = run_timed_matmul(sys, net, {64, 64}, 16, Split::rows, rate, 1);
        CHECK_EQ(s.fetches, sys.stats().misses());
        CHECK_EQ(s.upgrades, 0);
        CHECK_EQ(s.compute_cycles, 64 * 64 * 64 / rate);
        CHECK_EQ(s.cycles, 64 * 64 * 64 / rate + 21 * s.fetches);

        MesiSystem untimed(1, l1);
        run_parallel_matmul(untimed, {64, 64}, 16, Split::rows);
        CHECK_EQ(sys.stats().misses(), untimed.stats().misses());
    }
}

// Split by rows, no core touches another's lines, so on the ideal
// fabric the cores are independent: their cycles add up to all the
// FMAs / rate plus 21 per miss.
void test_rows_split_ideal_adds_up() {
    const CacheConfig l1{8 * 1024, 4, 128};
    MesiSystem sys(4, l1);
    Interconnect net(Fabric::ideal, 4, fc);
    const TimedStats s = run_timed_matmul(sys, net, {64, 64}, 16, Split::rows, 4, 1);
    std::uint64_t sum = 0;
    for (std::uint64_t c : s.core_cycles) sum += c;
    CHECK_EQ(s.upgrades, 0);
    CHECK_EQ(sys.stats().coherence(), 0);
    CHECK_EQ(sum, 64 * 64 * 64 / 4 + 21 * s.fetches);
    CHECK_EQ(s.compute_cycles, 64 * 64 * 64 / 4 / 4);
}

// With many misses in flight and no time spent on FMAs, the bus is
// the only limit: it is busy 5 cycles per line moved, and almost
// all the time. The crossbar moves the same lines in fewer cycles.
void test_bus_saturates_with_mshrs() {
    const CacheConfig l1{8 * 1024, 4, 128};
    MesiSystem sys(4, l1);
    Interconnect bus(Fabric::bus, 4, fc);
    const TimedStats s =
        run_timed_matmul(sys, bus, {64, 64}, 16, Split::rows, 1u << 20, 16);
    CHECK_EQ(bus.max_busy(), 5 * (s.fetches + s.writebacks));
    CHECK(s.cycles >= bus.max_busy());
    CHECK(s.cycles < bus.max_busy() * 1.05);

    MesiSystem sys2(4, l1);
    Interconnect xbar(Fabric::crossbar, 4, fc);
    const TimedStats x =
        run_timed_matmul(sys2, xbar, {64, 64}, 16, Split::rows, 1u << 20, 16);
    CHECK_EQ(x.fetches, s.fetches);  // rows: no sharing, so timing can't move misses
    CHECK(x.cycles * 2 < s.cycles);
}

int main() {
    test_port_first_fit();
    test_ideal_latency();
    test_bus_vs_crossbar_two_banks();
    test_crossbar_conflicts();
    test_writeback_takes_the_bus();
    test_bus_fills_gaps();
    test_one_core_ideal_is_compute_plus_latency();
    test_rows_split_ideal_adds_up();
    test_bus_saturates_with_mshrs();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all interconnect tests passed\n");
    return 0;
}
