#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>


// ============================================================
// Timing model of a classic 5-stage in-order pipeline (IF ID EX
// MEM WB), run on the AArch64 instructions clang emits for the
// matmul's inner loops (asm/). It asks one question: if a simple
// core ran this exact code, how many cycles per FMA would each tile
// size cost, and where would the stalls come from?
//
// One instruction enters EX per cycle, in program order, unless an
// operand isn't ready. Times below are EX cycles; a producer that
// enters EX at cycle t makes its result usable by a consumer's EX
// at:
//
//                  forwarding     no forwarding (read in ID after WB)
//   integer op     t + 1          t + 3
//   load           t + 2          t + 3
//   FP op          t + L          t + L + 2
//
// so with forwarding the only stalls are load-use (1 cycle) and FP
// results (L - 1 cycles). L is the FP latency: 1 is the textbook
// pipeline, where FP runs in one EX cycle like integer; L > 1 is a
// pipelined FP unit that takes one new op per cycle. A store needs
// its data only in MEM, one cycle after EX, if forwarding is on.
// A later write to a register must not reach WB before an earlier
// one (WAW); FP ops may finish after younger integer ops.
//
// Branches resolve in EX. A mispredicted conditional branch flushes
// IF and ID: `mispredict_penalty` cycles. Correctly predicted taken
// branches and unconditional `b` cost nothing (a perfect BTB).
//
// Not modelled: cache misses (every load and store hits the L1 in
// its one MEM cycle), instruction fetch, register-file write ports,
// and the ld/st pair instructions' width: ldp and stp take one slot
// each, as if the L1 port were 32 bytes wide. Integer multiply is a
// 1-cycle integer op. The M4 is a wide out-of-order core, so this
// is a lower bound on what the code asks of a core, not a model of
// the M4.
// ============================================================

enum class OpClass { alu, load, store, fp, cond_branch, jump };

// Registers: x0-x30 / w0-w30 are 0-30, sp 31, v/q/s/d 0-31 are
// 32-63, the NZCV flags 64.
constexpr int reg_flags = 64;
constexpr int num_regs = 65;

struct Inst {
    OpClass op = OpClass::alu;
    std::vector<int> dst;
    std::vector<int> src;       // needed in EX
    std::vector<int> st_data;   // store data, needed in MEM
    unsigned fmas = 0;          // FP multiply-adds done (4 for fmla .4s)
    unsigned pc = 0;
    std::string text;
};

namespace asm_detail {

inline std::vector<int> regs_in(const std::string& s) {
    static const std::regex re(R"((?:^|[^\w.])([xwvqsd])(\d+)\b|\bsp\b)");
    std::vector<int> out;
    for (auto it = std::sregex_iterator(s.begin(), s.end(), re); it != std::sregex_iterator(); ++it) {
        const auto& m = *it;
        if (!m[1].matched) { out.push_back(31); continue; }
        const int n = std::stoi(m[2].str());
        const char c = m[1].str()[0];
        out.push_back(c == 'x' || c == 'w' ? n : 32 + n);
    }
    return out;
}

// Split operands on top-level commas (not inside [] or {}).
inline std::vector<std::string> split_operands(const std::string& s) {
    std::vector<std::string> out(1);
    int depth = 0;
    for (char c : s) {
        if (c == '[' || c == '{') depth++;
        if (c == ']' || c == '}') depth--;
        if (c == ',' && depth == 0) out.emplace_back();
        else out.back() += c;
    }
    return out;
}

inline bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

}  // namespace asm_detail

// Parse one instruction. Only the operand roles matter: which
// registers it writes, which it reads, and when.
inline Inst parse_inst(const std::string& line, unsigned pc = 0) {
    using namespace asm_detail;
    Inst in;
    in.pc = pc;
    std::istringstream ss(line);
    std::string mn;
    ss >> mn;
    std::string rest;
    std::getline(ss, rest);
    in.text = mn + rest;
    const auto ops = split_operands(rest);

    auto regs_from = [&](size_t a, size_t b) {
        std::vector<int> r;
        for (size_t i = a; i < b && i < ops.size(); i++)
            for (int x : regs_in(ops[i])) r.push_back(x);
        return r;
    };
    size_t mem = ops.size();  // first operand that is an address
    for (size_t i = 0; i < ops.size(); i++)
        if (ops[i].find('[') != std::string::npos) { mem = i; break; }

    if (starts(mn, "b.") || mn == "cbz" || mn == "cbnz" || mn == "tbz" || mn == "tbnz") {
        in.op = OpClass::cond_branch;
        in.src = regs_from(0, ops.size());
        if (starts(mn, "b.")) in.src.push_back(reg_flags);
    } else if (mn == "b") {
        in.op = OpClass::jump;
    } else if (starts(mn, "ld")) {
        in.op = OpClass::load;
        in.dst = regs_from(0, mem);
        in.src = regs_from(mem, ops.size());
    } else if (starts(mn, "st")) {
        in.op = OpClass::store;
        in.st_data = regs_from(0, mem);
        in.src = regs_from(mem, ops.size());
    } else if (mn == "cmp" || mn == "cmn" || mn == "tst" || mn == "ccmp" || mn == "fcmp") {
        in.dst = {reg_flags};
        in.src = regs_from(0, ops.size());
        if (mn == "ccmp") in.src.push_back(reg_flags);
    } else {
        // dst, src... ; fmla/fmls also read their destination.
        const bool fp = mn[0] == 'f';
        in.op = fp ? OpClass::fp : OpClass::alu;
        in.dst = regs_from(0, 1);
        in.src = regs_from(1, ops.size());
        if (mn == "fmla" || mn == "fmls") in.src.push_back(in.dst.at(0));
        if (mn == "fmla") in.fmas = rest.find(".4s") != std::string::npos ? 4 : 1;
        if (mn == "fmadd") in.fmas = 1;
        if (mn == "subs" || mn == "adds" || mn == "ands") in.dst.push_back(reg_flags);
        if (starts(mn, "cs") || mn == "cinc" || mn == "cset" || mn == "csetm")
            in.src.push_back(reg_flags);
    }
    return in;
}

// Basic blocks by label. `.LBB_16:` opens block "LBB_16"; each
// instruction gets a distinct pc (its line number).
inline std::map<std::string, std::vector<Inst>> parse_blocks(std::istream& is) {
    std::map<std::string, std::vector<Inst>> blocks;
    std::string line, cur = "entry";
    unsigned pc = 0;
    while (std::getline(is, line)) {
        pc++;
        line = line.substr(0, line.find("//"));
        const auto a = line.find_first_not_of(" \t");
        if (a == std::string::npos) continue;
        line = line.substr(a);
        if (line.back() == ':') {
            cur = line.substr(line[0] == '.' ? 1 : 0, line.size() - (line[0] == '.' ? 2 : 1));
            continue;
        }
        blocks[cur].push_back(parse_inst(line, pc));
    }
    return blocks;
}


struct PipeConfig {
    bool forwarding = true;
    unsigned fp_latency = 1;
    unsigned mispredict_penalty = 2;
};

struct PipeStats {
    std::uint64_t insts = 0, fmas = 0, cycles = 0;
    std::uint64_t cond_branches = 0, mispredicts = 0;
    // Stall cycles, by what the stalled instruction waited for.
    std::uint64_t stall_load = 0, stall_fp = 0, stall_alu = 0, stall_waw = 0, stall_branch = 0;
};

// Pred has bool step(pc, taken) returning true on a mispredict, as
// the predictors in bpred.hpp do.
struct PerfectPredictor { bool step(std::uint64_t, bool) { return false; } };
struct NotTakenPredictor { bool step(std::uint64_t, bool taken) { return taken; } };

template <class Pred>
class InOrderPipe {
public:
    InOrderPipe(PipeConfig cfg, Pred& pred) : cfg_(cfg), pred_(pred) {}

    // Returns the EX cycle the instruction got.
    std::uint64_t issue(const Inst& in, bool taken = false) {
        const std::uint64_t t0 = next_ex_;
        std::uint64_t t = t0;
        OpClass cause = OpClass::jump;  // jump = no stall
        bool waw = false;
        auto need = [&](std::uint64_t at, int r) {
            if (at > t) { t = at; cause = producer_[r]; waw = false; }
        };
        for (int r : in.src) need(cfg_.forwarding ? ready_[r] : wb_[r] + 1, r);
        for (int r : in.st_data)
            need(cfg_.forwarding ? (ready_[r] > 0 ? ready_[r] - 1 : 0) : wb_[r] + 1, r);
        const std::uint64_t wb_off = in.op == OpClass::fp ? cfg_.fp_latency + 1 : 2;
        for (int r : in.dst)
            if (wb_[r] + 1 > t + wb_off) { t = wb_[r] + 1 - wb_off; waw = true; }

        const std::uint64_t stall = t - t0;
        if (waw) s_.stall_waw += stall;
        else if (cause == OpClass::load) s_.stall_load += stall;
        else if (cause == OpClass::fp) s_.stall_fp += stall;
        else if (cause == OpClass::alu) s_.stall_alu += stall;

        const std::uint64_t lat = in.op == OpClass::fp ? cfg_.fp_latency : in.op == OpClass::load ? 2 : 1;
        for (int r : in.dst) {
            ready_[r] = t + lat;
            wb_[r] = t + wb_off;
            producer_[r] = in.op;
        }
        last_wb_ = std::max(last_wb_, t + wb_off);
        next_ex_ = t + 1;

        if (in.op == OpClass::cond_branch) {
            s_.cond_branches++;
            if (pred_.step(in.pc, taken)) {
                s_.mispredicts++;
                s_.stall_branch += cfg_.mispredict_penalty;
                next_ex_ += cfg_.mispredict_penalty;
            }
        }
        s_.insts++;
        s_.fmas += in.fmas;
        return t;
    }

    // Run a basic block up to and including its conditional branch,
    // which goes `taken`; if not taken, the rest of the block too.
    void run_block(const std::vector<Inst>& blk, bool taken = false) {
        for (const Inst& in : blk) {
            issue(in, taken);
            if (in.op == OpClass::cond_branch && taken) return;
        }
    }

    // First instruction is in IF at cycle 0, so EX at cycle 2; the
    // run ends when the last write-back is done.
    PipeStats stats() const {
        PipeStats s = s_;
        s.cycles = s.insts ? last_wb_ + 1 : 0;
        return s;
    }

private:
    PipeConfig cfg_;
    Pred& pred_;
    std::uint64_t next_ex_ = 2, last_wb_ = 0;
    std::uint64_t ready_[num_regs] = {}, wb_[num_regs] = {};
    OpClass producer_[num_regs] = {};
    PipeStats s_;
};


// ============================================================
// The loop nest of matmul_tiled<TILE>() from src/matmul.cpp, walked
// through clang's blocks (asm/jloop_tile*.s, from `make jloop`):
//
//   LBB_11        i loop: set up row pointers      (ends in b LBB_13)
//   LBB_13        k loop: n < 16 ?                  -> LBB_18
//   LBB_14        rows of B and C overlap ?         never
//   LBB_15        broadcast A[i][k] into v0
//   LBB_16        vector loop, 16 floats            taken while more
//   LBB_17        n % 16 == 0 ?                     -> LBB_12
//   LBB_18        scalar loop, 1 float              taken while more,
//                 then b LBB_12
//   LBB_12        k loop latch                      taken when done
//   LBB_10        i loop latch                      taken when done
//
// The same shape as LoopShape::clang in branch_trace.hpp. The ii,
// kk and jj loops above them run no instructions here; the jj
// loop's two blocks are about 50 instructions per tile^3 FMAs.
// ============================================================

using Blocks = std::map<std::string, std::vector<Inst>>;

template <class Pipe>
void run_matmul(Pipe& pipe, const Blocks& b, std::uint64_t N, std::uint64_t tile) {
    const auto& i_head = b.at("LBB_11");
    const auto& k_head = b.at("LBB_13");
    const auto& alias = b.at("LBB_14");
    const auto& bcast = b.at("LBB_15");
    const auto& vec = b.at("LBB_16");
    const auto& rem_check = b.at("LBB_17");
    const auto& scalar = b.at("LBB_18");
    const auto& k_latch = b.at("LBB_12");
    const auto& i_latch = b.at("LBB_10");

    for (std::uint64_t ii = 0; ii < N; ii += tile)
        for (std::uint64_t kk = 0; kk < N; kk += tile)
            for (std::uint64_t jj = 0; jj < N; jj += tile) {
                const std::uint64_t i_end = std::min(ii + tile, N);
                const std::uint64_t k_end = std::min(kk + tile, N);
                const std::uint64_t n = std::min(jj + tile, N) - jj;
                for (std::uint64_t i = ii; i < i_end; i++) {
                    pipe.run_block(i_head);
                    for (std::uint64_t k = kk; k < k_end; k++) {
                        pipe.run_block(k_head, n < 16);
                        std::uint64_t start = 0;
                        if (n >= 16) {
                            pipe.run_block(alias, false);
                            pipe.run_block(bcast);
                            const std::uint64_t iters = n / 16;
                            for (std::uint64_t v = 0; v < iters; v++) pipe.run_block(vec, v + 1 < iters);
                            pipe.run_block(rem_check, n % 16 == 0);
                            start = iters * 16;
                        }
                        for (std::uint64_t j = start; j < n; j++) pipe.run_block(scalar, j + 1 < n);
                        pipe.run_block(k_latch, k + 1 == k_end);
                    }
                    pipe.run_block(i_latch, i + 1 == i_end);
                }
            }
}
