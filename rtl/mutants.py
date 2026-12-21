#!/usr/bin/env python3
"""
Test the testbench: put one known bug at a time into mac.sv and count how
many random seeds notice it.

    python3 mutants.py [seeds]      # default 10

`uniform` is random data with every int8 value equally likely. `full` adds
corner-heavy data, directed worst cases and a reset in the middle.
Exits with 1 if `full` ever misses a bug, or if the correct design fails.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (what is wrong, correct text, broken text)
MUTANTS = [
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


def build(source, directory):
    (directory / "mac.sv").write_text(source)
    subprocess.run(
        ["verilator", "--binary", "--timing", "-Wno-lint", "-Wno-style",
         "--x-initial", "unique", "--top-module", "mac_tb", "--Mdir", "obj",
         str(HERE / "tb" / "mac_tb.sv"), "mac.sv"],
        cwd=directory, check=True, capture_output=True)
    return directory / "obj" / "Vmac_tb"


def fails(binary, test, seed):
    run = subprocess.run(
        [binary, f"+test={test}", f"+verilator+seed+{seed}",
         "+verilator+rand+reset+2"],
        cwd=binary.parent, capture_output=True, text=True)
    # Anything but a clean pass or a testbench failure is a broken setup.
    assert " results checked, " in run.stdout, run.stdout + run.stderr
    return run.returncode != 0


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    good = (HERE / "mac.sv").read_text()
    ok = True

    print(f"runs that fail, out of {seeds} seeds\n")
    print("| bug | uniform | full |")
    print("|---|---:|---:|")
    for name, old, new in MUTANTS:
        assert not old or good.count(old) == 1, f"can't place: {name}"
        with tempfile.TemporaryDirectory() as tmp:
            binary = build(good.replace(old, new) if old else good, Path(tmp))
            uniform, full = (sum(fails(binary, test, s + 1) for s in range(seeds))
                             for test in ("uniform", "full"))
        print(f"| {name} | {uniform} | {full} |", flush=True)
        ok &= full == (seeds if old else 0)
        ok &= bool(old) or uniform == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
