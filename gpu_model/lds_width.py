#!/usr/bin/env python3
"""
Count shared-memory loads in the machine code of each CUDA kernel, by width.

    python3 lds_width.py [arch]      # default sm_75 (T4). Needs nvcc, not a GPU.

GPGPU-Sim executes PTX, where every shared-memory load in these kernels
reads one float. ptxas then merges neighbouring loads, so the real GPU
runs something different. These are static counts: every shared-memory
load and FMA is in an unrolled loop, so their ratio is what matters.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "cuda" / "matmul_gpu.cu"


def kernel_name(symbol):
    """_Z11matmul_smemILi32EEv... -> smem<32>"""
    base = re.match(r"_Z\d+matmul_([a-z_]+?)(ILi|PK)", symbol)
    args = re.findall(r"Li(\d+)E", symbol)
    return base[1] + (f"<{','.join(args)}>" if args else "")


def main():
    arch = sys.argv[1] if len(sys.argv) > 1 else "sm_75"
    with tempfile.TemporaryDirectory() as tmp:
        cubin = f"{tmp}/kernels.cubin"
        subprocess.run(["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-cubin",
                        "-o", cubin, str(SOURCE)], check=True)
        sass = subprocess.run(["cuobjdump", "-sass", cubin], check=True,
                              capture_output=True, text=True).stdout
    version = subprocess.run(["nvcc", "--version"], check=True,
                             capture_output=True, text=True).stdout
    release = re.search(r"V([\d.]+)", version)[1]

    print(f"{arch}, nvcc {release}, static instruction counts\n")
    print("| kernel | 1-word loads | 4-word loads | FMAs | loads per FMA |")
    print("|---|---:|---:|---:|---:|")

    rows = []
    for part in sass.split("Function : ")[1:]:
        ops = re.findall(r"\b(LDS|FFMA)([.\w]*)", part)
        widths = [int(m[1]) if (m := re.search(r"\.(64|96|128)\b", mod)) else 32
                  for op, mod in ops if op == "LDS"]
        assert set(widths) <= {32, 128}, widths
        if widths:
            fma = sum(op == "FFMA" for op, _ in ops)
            rows.append((kernel_name(part.split()[0]), widths.count(32),
                         widths.count(128), fma, len(widths) / fma))
    for name, one, four, fma, ratio in sorted(rows):
        print(f"| {name} | {one} | {four} | {fma} | {ratio:.3f} |")


if __name__ == "__main__":
    main()
