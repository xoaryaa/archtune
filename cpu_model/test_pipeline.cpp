#include <cstdio>
#include <fstream>
#include <sstream>

#include "bpred.hpp"
#include "branch_trace.hpp"
#include "pipeline.hpp"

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

using Pipe = InOrderPipe<PerfectPredictor>;

Blocks blocks_of(const char* text) {
    std::istringstream is(text);
    return parse_blocks(is);
}

// Cycles for a straight run of instructions.
PipeStats run(const char* text, PipeConfig cfg = {}) {
    PerfectPredictor p;
    Pipe pipe(cfg, p);
    pipe.run_block(blocks_of(text).at("entry"));
    return pipe.stats();
}

void test_parse() {
    Inst a = parse_inst("ldp\tq1, q2, [x5, #32]");
    CHECK(a.op == OpClass::load);
    CHECK(a.dst == (std::vector<int>{33, 34}));
    CHECK(a.src == (std::vector<int>{5}));

    Inst b = parse_inst("str\ts0, [x28, x5]");
    CHECK(b.op == OpClass::store);
    CHECK(b.st_data == (std::vector<int>{32}));
    CHECK(b.src == (std::vector<int>{28, 5}));
    CHECK(b.dst.empty());

    Inst c = parse_inst("fmla\tv5.4s, v1.4s, v0.4s");
    CHECK(c.op == OpClass::fp);
    CHECK(c.dst == (std::vector<int>{37}));
    CHECK(c.src == (std::vector<int>{33, 32, 37}));  // accumulates into v5
    CHECK_EQ(c.fmas, 4);
    CHECK_EQ(parse_inst("fmadd\ts0, s0, s1, s2").fmas, 1);

    Inst d = parse_inst("csinc\tw27, w7, wzr, hs");
    CHECK(d.dst == (std::vector<int>{27}));
    CHECK(d.src == (std::vector<int>{7, reg_flags}));

    CHECK(parse_inst("b.lo\t.LBB_18").src == (std::vector<int>{reg_flags}));
    CHECK(parse_inst("b.lo\t.LBB_18").op == OpClass::cond_branch);
    CHECK(parse_inst("tbnz\tw27, #0, .LBB_18").src == (std::vector<int>{27}));
    CHECK(parse_inst("b\t.LBB_12").op == OpClass::jump);
    CHECK(parse_inst("ld1r\t{ v0.4s }, [x17]").dst == (std::vector<int>{32}));
    CHECK(parse_inst("subs\tx27, x27, #16").dst == (std::vector<int>{27, reg_flags}));
    CHECK(parse_inst("cmp\tx25, #16").dst == (std::vector<int>{reg_flags}));
    CHECK(parse_inst("ldur\tx12, [x29, #-120]").src == (std::vector<int>{29}));
    CHECK(parse_inst("ldr\tx14, [sp, #8]").src == (std::vector<int>{31}));
}

// n independent instructions: n cycles plus 4 to fill and drain.
void test_no_hazards() {
    PipeStats s = run("add x1, x1, #1\nadd x2, x2, #1\nadd x3, x3, #1\nadd x4, x4, #1\n");
    CHECK_EQ(s.cycles, 4 + 4);
    CHECK_EQ(s.insts, 4);
}

// Back-to-back dependent integer ops: free with forwarding, 2
// cycles each without (wait for WB, read in ID).
void test_alu_chain() {
    const char* chain = "add x1, x0, #1\nadd x2, x1, #1\nadd x3, x2, #1\n";
    CHECK_EQ(run(chain).cycles, 3 + 4);
    PipeStats s = run(chain, {false, 1, 2});
    CHECK_EQ(s.stall_alu, 4);
    CHECK_EQ(s.cycles, 3 + 4 + 4);
}

// Load-use: 1 cycle with forwarding, 2 without; none with an
// independent instruction in between.
void test_load_use() {
    CHECK_EQ(run("ldr x1, [x2]\nadd x3, x1, #1\n").stall_load, 1);
    CHECK_EQ(run("ldr x1, [x2]\nadd x3, x1, #1\n", {false, 1, 2}).stall_load, 2);
    CHECK_EQ(run("ldr x1, [x2]\nadd x4, x4, #1\nadd x3, x1, #1\n").stall_load, 0);
    // A store needs its data in MEM, so a loaded value goes straight on.
    CHECK_EQ(run("ldr s0, [x1]\nstr s0, [x2]\n").stall_load, 0);
}

// FP latency 4: a dependent FP op waits 3 cycles, a store of the
// result 2 (it needs the data one stage later).
void test_fp_latency() {
    PipeConfig l4{true, 4, 2};
    CHECK_EQ(run("fmadd s0, s1, s2, s3\nfadd s4, s0, s1\n", l4).stall_fp, 3);
    CHECK_EQ(run("fmadd s0, s1, s2, s3\nstr s0, [x1]\n", l4).stall_fp, 2);
    CHECK_EQ(run("fmadd s0, s1, s2, s3\nstr s0, [x1]\n").stall_fp, 0);
    // Last write-back at EX + L + 1 = 2 + 5.
    CHECK_EQ(run("fmadd s0, s1, s2, s3\n", l4).cycles, 8);
}

// WAW: a load into s0 right behind a 4-cycle fmadd into s0 must not
// write back first. fmadd WB at t+5, so the load (WB at EX+2) can't
// enter EX before t+4: 3 stall cycles.
void test_waw() {
    PipeStats s = run("fmadd s0, s1, s2, s3\nldr s0, [x1]\n", {true, 4, 2});
    CHECK_EQ(s.stall_waw, 3);
    CHECK_EQ(s.stall_fp, 0);
}

// A loop of 10 under predict-not-taken: 9 taken branches wrong, 2
// cycles each.
void test_mispredict() {
    Blocks b = blocks_of("loop:\nsubs x1, x1, #1\nb.ne loop\n");
    NotTakenPredictor p;
    InOrderPipe<NotTakenPredictor> pipe({}, p);
    for (int i = 0; i < 10; i++) pipe.run_block(b.at("loop"), i < 9);
    PipeStats s = pipe.stats();
    CHECK_EQ(s.cond_branches, 10);
    CHECK_EQ(s.mispredicts, 9);
    CHECK_EQ(s.stall_branch, 18);
    CHECK_EQ(s.cycles, 20 + 18 + 4);
}

// Steady-state cycles per iteration of one of clang's loops: the
// difference between 200 and 100 iterations, over 100.
unsigned long long cycles_per_iter(const std::vector<Inst>& loop, PipeConfig cfg) {
    auto cycles = [&](int iters) {
        PerfectPredictor p;
        Pipe pipe(cfg, p);
        for (int i = 0; i < iters; i++) pipe.run_block(loop, i + 1 < iters);
        return pipe.stats().cycles;
    };
    return (cycles(200) - cycles(100)) / 100;
}

Blocks load(const char* path) {
    std::ifstream f(path);
    if (!f) std::printf("FAIL cannot open %s\n", path), failures++;
    return parse_blocks(f);
}

// The two inner loops, checked by hand against the listing:
//   scalar (LBB_18): 9 instructions, fmadd waits 1 for ldr s2; with
//   L = 4 the str waits 2 more for the fmadd.
//   vector (LBB_16, tile >= 16): 16 instructions, no stall at L = 1;
//   with L = 4 the second stp waits 1 for the last fmla.
void test_clang_loops() {
    Blocks t16 = load("asm/jloop_tile16.s");
    Blocks t8 = load("asm/jloop_tile8.s");
    CHECK_EQ(t16.at("LBB_18").size(), 10);  // 9 + the b after the loop
    CHECK_EQ(cycles_per_iter(t16.at("LBB_18"), {}), 10);
    CHECK_EQ(cycles_per_iter(t16.at("LBB_18"), {true, 4, 2}), 12);
    CHECK_EQ(cycles_per_iter(t8.at("LBB_18"), {}), 10);
    CHECK_EQ(cycles_per_iter(t16.at("LBB_16"), {}), 16);
    CHECK_EQ(cycles_per_iter(t16.at("LBB_16"), {true, 4, 2}), 17);
    // tile 8's copy uses subs instead of sub + cmp.
    CHECK_EQ(cycles_per_iter(t8.at("LBB_16"), {}), 15);
}

// The walk does every FMA once, and its conditional branches are
// those of branch_trace.hpp's clang shape minus the ii, kk, jj loops.
void test_matmul_walk() {
    for (unsigned tile : {4u, 8u, 16u, 48u}) {
        const std::uint64_t N = 96;
        Blocks b = load(tile < 16 ? "asm/jloop_tile8.s" : "asm/jloop_tile16.s");
        PerfectPredictor p;
        Pipe pipe({}, p);
        run_matmul(pipe, b, N, tile);
        unsigned long long want = 0;
        trace_branches([&](unsigned site, bool) { want += site != br_ii && site != br_kk && site != br_jj; },
                       N, tile, LoopShape::clang);
        CHECK_EQ(pipe.stats().fmas, N * N * N);
        CHECK_EQ(pipe.stats().cond_branches, want);
    }
}

int main() {
    test_parse();
    test_no_hazards();
    test_alu_chain();
    test_load_use();
    test_fp_latency();
    test_waw();
    test_mispredict();
    test_clang_loops();
    test_matmul_walk();
    if (failures) {
        std::printf("%d pipeline check(s) failed\n", failures);
        return 1;
    }
    std::printf("all pipeline tests passed\n");
    return 0;
}
