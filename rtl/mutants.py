#!/usr/bin/env python3
"""
Test the testbench: put one known bug at a time into a design and count
how many random seeds notice it.

    python3 mutants.py [mac|systolic|cache] [seeds]   # default mac, 10 seeds

`uniform` is random data with every int8 value equally likely. `full` adds
corner-heavy data, directed worst cases and resets.
Exits with 1 if `full` ever misses a bug, or if the correct design fails.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (what is wrong, correct text, broken text)
MAC_MUTANTS = [
    ("none (correct design)", "", ""),
    ("a is read as unsigned",
     "prod_q  <= a * b;", "prod_q  <= $signed({1'b0, a}) * b;"),
    ("product is 15 bits instead of 16",
     "logic signed [15:0]      prod_q;", "logic signed [14:0]      prod_q;"),
    ("accumulator is 27 bits instead of 32",
     "logic signed [ACC_W-1:0] acc_q;", "logic signed [26:0]      acc_q;"),
    ("accumulator is 24 bits instead of 32",
     "logic signed [ACC_W-1:0] acc_q;", "logic signed [23:0]      acc_q;"),
    ("in_first is ignored",
     "first_q ? ACC_W'(prod_q) : ", ""),
    ("in_first only works right after in_last",
     "first_q <= in_first;", "first_q <= in_first && last_q;"),
    ("gaps are not ignored",
     "if (valid_q) acc_q", "acc_q"),
    ("in_last counts even when in_valid is low",
     "valid_q && last_q;", "last_q;"),
    ("out_valid is one cycle early",
     "rst_n && valid_q && last_q;", "rst_n && in_valid && in_last;"),
    ("reset misses the stage 1 valid bit",
     "valid_q <= rst_n && in_valid;", "valid_q <= in_valid;"),
    ("reset misses out_valid",
     "out_valid <= rst_n && ", "out_valid <= "),
]

# All in systolic.sv. The array is built from mac.sv, so these are bugs
# in how the PEs are wired, not in a PE.
SYSTOLIC_MUTANTS = [
    ("none (correct design)", "", ""),
    ("B is not skewed, only passed down",
     "assign b_in[i][j] = sr[i + j - 1];",
     "assign b_in[i][j] = (i == 0) ? b[j] : sr[(i == 0) ? 0 : i - 1];"),
    ("A is broadcast along the row, no hop registers",
     "assign w_in[i][j] = sr[i + j - 1];",
     "assign w_in[i][j] = (i == 0) ? port : sr[(i == 0) ? 0 : i - 1];"),
    ("in_first is lost after the first column",
     "assign w_in[i][j] = sr[i + j - 1];",
     "assign w_in[i][j] = {sr[i + j - 1].valid, j == 0 && sr[i + j - 1].first,"
     " sr[i + j - 1].last, sr[i + j - 1].a};"),
    ("results come out transposed",
     ".out_sum  (out_sum[i][j])", ".out_sum  (out_sum[j][i])"),
    ("reset misses the valid bits in flight",
     "if (!rst_n) for (int d = 0; d < D; d++) sr[d].valid <= 1'b0;", ""),
    ("reset clears only the first register of each row",
     "for (int d = 0; d < D; d++) sr[d].valid", "for (int d = 0; d < 1; d++) sr[d].valid"),
]

# All in dm_cache.sv.
CACHE_MUTANTS = [
    ("none (correct design)", "", ""),
    ("a store hit doesn't set dirty",
     "dirty[idx] <= 1'b1;", ""),
    ("a refill doesn't clear dirty",
     "dirty[idx] <= 1'b0;", ""),
    ("a hit doesn't check the valid bit",
     "hit  = valid[idx] && tags[idx] == tag;", "hit  = tags[idx] == tag;"),
    ("an invalid line can be written back",
     "valid[idx] && dirty[idx] ? WRITEBACK", "dirty[idx] ? WRITEBACK"),
    ("the write-back goes to the new line's address",
     "? {tags[idx], idx, OFF_W'(0)}", "? {tag, idx, OFF_W'(0)}"),
    ("a store hit writes word 0 of the line",
     "lines[idx][32*word +: 32] <= wdata_q;", "lines[idx][31:0] <= wdata_q;"),
    ("the index is one bit too high",
     "idx  = addr_q[OFF_W +: IDX_W];", "idx  = addr_q[OFF_W + 1 +: IDX_W];"),
    ("the refill doesn't wait for the write-back ack",
     "if (sent && mem_resp_valid) begin\n                        sent  <= 1'b0;\n"
     "                        state <= ALLOCATE;",
     "if (sent) begin\n                        sent  <= 1'b0;\n"
     "                        state <= ALLOCATE;"),
    ("a new request is taken during a miss",
     "req_ready  = state == IDLE || done;", "req_ready  = state == IDLE || state == COMPARE;"),
    ("reset misses the memory-request flag",
     "valid <= '0;\n            sent  <= 1'b0;", "valid <= '0;"),
]

# design: (mutated file, testbench top, other sources, mutants)
DESIGNS = {
    "mac": ("mac.sv", "mac_tb", ["tb/mac_tb.sv"], MAC_MUTANTS),
    "systolic": ("systolic.sv", "systolic_tb",
                 ["tb/systolic_tb.sv", "mac.sv", "tb/systolic_ref.cpp"],
                 SYSTOLIC_MUTANTS),
    "cache": ("dm_cache.sv", "dm_cache_tb",
              ["tb/dm_cache_tb.sv", "tb/dm_cache_ref.cpp"], CACHE_MUTANTS),
}


def build(design, source, directory):
    name, top, others, _ = DESIGNS[design]
    (directory / name).write_text(source)
    subprocess.run(
        ["verilator", "--binary", "--timing", "-Wno-lint", "-Wno-style",
         "--x-initial", "unique", "--top-module", top, "--Mdir", "obj", name]
        + [str(HERE / f) for f in others],
        cwd=directory, check=True, capture_output=True)
    return directory / "obj" / f"V{top}"


def fails(binary, test, seed):
    run = subprocess.run(
        [binary, f"+test={test}", f"+verilator+seed+{seed}",
         "+verilator+rand+reset+2"],
        cwd=binary.parent, capture_output=True, text=True)
    # Anything but a clean pass or a testbench failure is a broken setup.
    assert " results checked, " in run.stdout, run.stdout + run.stderr
    return run.returncode != 0


def main():
    args = sys.argv[1:]
    design = args.pop(0) if args and args[0] in DESIGNS else "mac"
    seeds = int(args[0]) if args else 10
    name, _, _, mutants = DESIGNS[design]
    good = (HERE / name).read_text()
    ok = True

    print(f"runs that fail, out of {seeds} seeds\n")
    print("| bug | uniform | full |")
    print("|---|---:|---:|")
    for bug, old, new in mutants:
        assert not old or good.count(old) == 1, f"can't place: {bug}"
        with tempfile.TemporaryDirectory() as tmp:
            binary = build(design, good.replace(old, new) if old else good,
                           Path(tmp))
            uniform, full = (sum(fails(binary, test, s + 1) for s in range(seeds))
                             for test in ("uniform", "full"))
        print(f"| {bug} | {uniform} | {full} |", flush=True)
        ok &= full == (seeds if old else 0)
        ok &= bool(old) or uniform == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
