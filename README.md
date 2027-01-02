# ArchTune

ArchTune is a study of how implementation choices in matrix multiplication interact with the hardware underneath them: cache tiling on a CPU, then nine CUDA GEMM kernels run on a real NVIDIA GPU and on a cycle-level GPU simulator. It now also goes down to the hardware that does the multiply-adds.

The main thing I've learned is that performance is much less predictable than "better locality = faster", and that a simulator and real silicon can disagree about how much an optimization is worth.

## Key results

- **Register tiling reaches 73% of cuBLAS on an NVIDIA T4** (2.88 TFLOP/s at N=4096, 82% of cuBLAS at N=2048). It is 3.6× faster than the best shared-memory kernel.
- **The simulator ranked that same kernel as the slowest tiled kernel.** At the small size I could afford to simulate (N=256), it had only 4 blocks for 30 SMs. The poor result came from grid starvation, not from the kernel design.
- **Simulator and hardware disagree on magnitudes.** On the T4, uncoalesced loads cost 7.5× (4.0× simulated) and runtime tile sizes cost 16–37% (8–12% simulated), while shared-memory tiling gained only 1.7× (3.2× simulated).
- **Higher IPC doesn't mean faster.** In simulation, the runtime-tile kernels had higher IPC than the compile-time ones and were still slower, because they execute extra index math and loop overhead.

## Repository layout

```text
src/matmul.cpp            CPU tiled matmul (512×512, fp32)
cpu_model/                cache simulator that replays the CPU matmul's memory accesses, on one core and on four, with L1 prefetchers, TLBs, branch predictors, a 5-stage pipeline running clang's code, a bus and crossbar to L2, and an energy model on top, for fp32 and int8
cuda/matmul_gpu.cu        10 CUDA GEMM kernels + cuBLAS baseline and correctness checks
cuda/smem_layout.hpp      shared-memory padding, used by the kernels and by gpu_model/
cuda/Makefile             build (ARCH=native, or e.g. sm_75 for a T4)
cuda/profile.sh           Nsight Compute report + metrics CSV per kernel
cuda/sim/run_sim.sh       run kernels on GPGPU-Sim inside the Accel-Sim container
cuda/sim/parse_sim.py     turn simulator logs into a table
cuda/sim/out/             raw simulator logs (RTX 2060 and V100 configs)
gpu_model/                shared-memory bank conflict and global-memory coalescing models, checked against the simulator logs, and a T4 roofline from the measured times
rtl/                      SystemVerilog int8 multiply-accumulate unit, a 4×4 systolic array built from it, a direct-mapped cache controller, and their testbenches
```

---

## 1. CPU: tiled matmul on Apple M4

A 512×512 fp32 matrix multiply with cache tiling (i-k-j order inside each tile), timed as 30 runs after 5 warmup runs per configuration.

### Tile size hard-coded in the source

For this version, the tile size was hard-coded and the program recompiled for each value.

| Tile size | Mean (ms) | Median (ms) | Std dev (ms) |
|---:|---:|---:|---:|
| 8   | 5.062 | 5.086 | 0.121 |
| 16  | 8.698 | 8.758 | 0.333 |
| 32  | 6.728 | 7.150 | 1.173 |
| 64  | 10.467 | 10.480 | 0.477 |
| 128 | 11.211 | 11.186 | 0.707 |

Tile size 8 was fastest at 5.06 ms (≈53 GFLOP/s). The latency did not follow a clean trend as the tile size grew, even though I expected it to come down mostly to cache behavior.

### Tile size chosen on the command line

I then changed the program to take the tile size as an argument (`./benchmarks/matmul 256`). In that version, tile size 256 gave the lowest latency, so the "best" tile size changed between the two versions.

**Caveat on the cause.** In the current `src/matmul.cpp`, the command-line value goes through a `switch` that calls `benchmark<TILE>()`, so the inner loops are still compiled separately for each tile size, with the tile as a compile-time constant. That means the two versions do not differ in compile-time vs runtime specialization, and that can't be what explains the different best tile. The cause is still open. It could be differences between the two builds, or measurement noise (tile 32 has a 1.17 ms standard deviation). The template doesn't specialize much, either: in clang's aarch64 output (`make asm` in `cpu_model/`), the j loop is the same code for every tile, because its trip count also depends on N, which `benchmark<TILE>()` takes at run time. The first version had N fixed in the source as well, so it may have compiled to quite different code. To actually test runtime specialization, the next step is a version where the tile is a plain `int` parameter, built and timed under identical conditions.

### Does the cache explain it?

`cpu_model/` is a small set-associative cache simulator (LRU, write-back, two levels). It replays the exact loop nest of `src/matmul.cpp` and splits L1 misses into cold, capacity and conflict. The table uses an M4 performance core's 128 KB L1D with 128-byte lines. Apple doesn't publish the associativity, so 8-way is my assumption.

| Tile | Measured mean (ms) | Simulated L1 misses per 1000 FMA | of which conflict | same, rows padded to 544 floats |
|---:|---:|---:|---:|---:|
| 8   | 5.062  | 4.03  | 0%  | 4.03 |
| 16  | 8.698  | 2.08  | 0%  | 2.08 |
| 32  | 6.728  | 2.09  | 5%  | 1.63 |
| 64  | 10.467 | 8.78  | 88% | 1.04 |
| 128 | 11.211 | 31.74 | 98% | 0.73 |

- **Tiles 64 and 128 fit in L1 by size but not by set.** A row of 512 floats is 2048 bytes, so rows of B that are 8 apart land in the same sets. A 128×128 tile is only 64 KB, but it needs 16 lines in each of the 32 sets it touches, and there are 8 ways. These are also the two slowest tiles I measured.
- **Padding each row by 32 floats removes every conflict miss** in the model, and tile 128 goes from the most misses in the table to the fewest. I haven't timed the padded version on the M4 yet.
- **L1 misses do not explain why tile 8 wins.** Tile 16 has half as many misses and was measured 1.7× slower. Something the model leaves out has to account for that. Prefetching doesn't (next section), which leaves the core: vectorization and loop overhead of the short inner loop.
- **DRAM traffic isn't a factor at N=512.** All three matrices (3 MB) fit in the 16 MB L2, so every tile size has the same 24,576 L2 misses, all cold.

```bash
cd cpu_model
make test                    # simulator checks
make results                 # regenerate results/*.txt
./tile_sweep 512 544         # N, row length; then L1 KB, ways, line, L2 KB, ways
```

### With a prefetcher

The M4 certainly prefetches, so the miss counts above are what its prefetchers start from, not what the core sees. `cpu_model/prefetch.hpp` adds two textbook L1 prefetchers to the model. Next-line fetches the following line on every miss, and again on the first use of a line it brought in. Stride keeps a table entry for each of the loop's three memory instructions, and once one of them moves by the same number of lines twice in a row, it fetches the next line along that stride. Simulated L1 misses per 1000 FMA, degree 1 (one line ahead):

| tile | no prefetcher | next-line | stride | L2 accesses per 1000 FMA, none → next-line |
|---:|---:|---:|---:|---:|
| 8 | 4.03 | 0.22 | 0.02 | 4.09 → 4.09 |
| 16 | 2.08 | 0.13 | 0.03 | 2.14 → 2.14 |
| 64 | 8.78 | 4.27 | 4.48 | 9.27 → 11.68 |
| 128 | 31.74 | 7.93 | 7.93 | 31.98 → 39.92 |
| 64, rows padded to 544 | 1.04 | 0.11 | 1.04 | 1.53 → 1.65 |
| 128, rows padded to 544 | 0.73 | 0.18 | 0.15 | 0.98 → 1.16 |

- **Up to tile 16, the misses are streams, and either prefetcher removes 94–100% of them**, with at least 95% of prefetched lines used and at most 7% more L2 traffic. Each tile walks across a few rows of B that don't stay in L1, one line after the next.
- **That makes tile 8 harder to explain, not easier.** With a prefetcher, both tile 8 and tile 16 are under 0.25 misses per 1000 FMA. If the M4's prefetchers are anywhere near this good, the L1 can't be what made tile 16 1.7× slower.
- **Prefetching doesn't fix conflict misses.** Unpadded tile 128 still has 7.93 misses, 11× the padded loop with no prefetcher at all, and moves 25% more lines from L2. Fetching 4 lines ahead instead of 1 doubles the L2 traffic and removes no more misses.
- **The stride prefetcher can miss a simple pattern.** With padded rows and tile 64, each row of the B tile is 2 lines, so the B load moves +1 line, then +16 to the next row, then +1 again. It never sees the same stride twice in a row and never fetches anything, while next-line removes 89%. That is one reason real cores run more than one kind of prefetcher.

Prefetches arrive instantly in the model, so these are upper bounds: a real prefetcher can be too late. The model also has no limit on prefetches in flight. Apple doesn't document the M4's prefetchers, so these are stand-ins, not a model of them.

```bash
cd cpu_model
./prefetch_sweep 512 544     # N, row length; takes about a minute
```

### On four cores: false sharing

The M4 has four performance cores, so the obvious next step is a threaded matmul. Before writing one, I modelled it. `cpu_model/mesi.hpp` gives each core its own L1 (same geometry as above) and keeps them coherent with MESI on a snooping bus. `parallel_trace.hpp` splits the loop nest between the cores in three ways and runs them in lockstep. No core ever adds into another core's C elements, so there are no data races in any of them.

Simulated L1 misses per 1000 FMA, summed over the four cores:

| split | tile 8 | tile 16 | tile 32 | tile 64 |
|---|---:|---:|---:|---:|
| one core (table above) | 4.03 | 2.08 | 2.09 | 8.78 |
| rows: each core gets a block of `ii` tiles | 4.03 | 2.08 | 2.09 | 8.78 |
| columns: each core gets a block of `jj` tiles | 4.21 | 2.26 | 2.25 | 8.92 |
| columns dealt out one tile at a time | 141–1016 | 67–1004 | 2.25 | 8.92 |

- **Splitting by rows costs nothing in the model.** The four cores together have exactly the misses of the single-core run. A and B are only read, and no two cores write the same line of C, so nothing is ever invalidated.
- **Dealing out column tiles one at a time breaks the tile that was fastest on one core.** This is what OpenMP's `schedule(static, 1)` on the `jj` loop does. A tile of 8 floats is a quarter of a 128-byte line, so four cores write into every line of C. Every one of those coherence misses is false sharing: no core ever reads a word another core wrote. The range depends on whether a core keeps the line for a run of 8 elements before the next core takes it, or loses it after every element.
- **The same split also wastes three quarters of every B line.** Leaving coherence out, cyclic tile 8 still has 4× the misses of rows (2,162,688 vs 540,672), because each core fetches whole lines of B and uses 8 of their 32 floats.
- **From tile 32 up, a tile covers whole lines,** and the cyclic split is as good as the block one. So on more than one core, either split by rows or keep column tiles at least one cache line wide.

The model counts misses and bus transactions, not time. The next section adds cycles, but not milliseconds. Apple doesn't document its coherence protocol, and MESI on a bus is the textbook stand-in for it.

```bash
cd cpu_model
./coherence_sweep 512 4      # N, cores; add 1 for element-by-element interleaving
```

### Getting the misses to L2: bus or crossbar

The coherence model has no time in it. `cpu_model/interconnect.hpp` adds some: each core runs its part of the loop nest at a fixed number of FMAs per cycle, and every L1 miss has to reach a shared L2 with 8 banks and come back. It compares three fabrics. On an ideal one every fetch takes 21 cycles (1 to send, 16 in the L2, 4 for a 128-byte line at 32 bytes per cycle). On a split-transaction bus, all requests, lines and writebacks share one set of wires. A crossbar gives each bank its own input and each core its own return port. A core can have 1 miss in flight (a blocking L1) or 8.

Simulated cycles over FMA time (1.00 means the misses cost nothing), 4 cores split by rows, 16 FMA per cycle per core:

| tile | misses per 1000 FMA | 1 miss in flight: ideal | bus | crossbar | 8 in flight: ideal | bus | crossbar |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4.03 | 2.35 | 2.62 | 2.36 | 1.14 | 1.40 | 1.14 |
| 16 | 2.08 | 1.70 | 1.80 | 1.70 | 1.05 | 1.12 | 1.08 |
| 64 | 8.78 | 3.95 | 5.02 | 3.99 | 1.01 | 2.97 | 1.03 |
| 128 | 31.74 | 11.66 | 16.79 | 11.68 | 1.46 | 10.23 | 2.03 |
| 128, rows padded to 544 | 0.73 | 1.25 | 1.31 | 1.27 | 1.00 | 1.08 | 1.01 |

- **With a blocking L1, latency costs more than the fabric.** Tile 16 takes 1.70× its FMA time even when no message ever waits, and the bus adds 6% on top of that. Four cores with one miss each can't keep a bus busy more than about 60% of the time, so it never saturates.
- **With 8 misses in flight, the latency is hidden and bandwidth is what's left.** The bus then runs at its limit, 5 cycles per line for all four cores: at tile 128, 0.0317 misses per FMA × 16 FMA × 4 cores × 5 cycles = 10.2, and the run takes 10.23×. The crossbar's limit is each core's own return port, 4 cycles per line for one core's misses, which is 2.03, exactly what it takes.
- **Padding does more than a better fabric.** Padded tile 128 on the bus (1.08×) is faster than unpadded tile 128 on the crossbar (2.03×). Conflict misses are what make the fabric matter at all. At 1 FMA per cycle, the bus is never more than 1% slower than the crossbar on a rows split.
- **False sharing does cost time.** At 1 FMA per cycle with a blocking L1, dealing out tile-8 columns one at a time takes 3.96× its FMA time on the ideal fabric (4.65× on the bus), against 1.08× for the rows split. Past that, the comparison breaks down. Timing changes how the cores interleave, and with it the misses: with 8 in flight, the same split has 141 misses per 1000 FMA on the ideal fabric and 32 on the bus.

The fabric numbers (32-byte ports, a 16-cycle L2, 8 banks) are my choices, not Apple's, so this compares fabrics, not an M4. Not modelled: the directory a real crossbar needs for coherence (forwarded misses and invalidations cost nothing here, which flatters it under false sharing), DRAM, and the core pipeline (an L1 hit costs nothing beyond its FMA). With 8 in flight a core never waits for the line it just missed on, so that column is optimistic.

```bash
cd cpu_model
./interconnect_sweep 512 8   # N, misses in flight; then L2 latency, bytes per cycle. About 90 s
```

### Where the energy goes

`cpu_model/energy.hpp` turns the cache model's traffic into energy. Each FMA, register access and L1 word gets a cost, and so does every line moved to or from L2 and DRAM. The costs are 45 nm figures from Horowitz (ISSCC 2014). I sized the register file, L1 and L2 with a square-root fit to his SRAM numbers, which puts an L2 access at 4.5× his 1 MB figure. An M4 is built in 3 nm, so the absolute picojoules are too high and only the ratios mean anything. All of these are modelled, not measured.

I also modelled a register-blocked loop that `src/` doesn't have yet. An 8×8 block of C stays in registers for a whole tile, and each step of k loads 8 values of A and 8 of B for 64 FMAs.

Modelled pJ per FMA at N=512:

| loop | tile | L1 accesses per FMA | L1 | L2 | total |
|---|---:|---:|---:|---:|---:|
| i-k-j (`src/matmul.cpp`) | 8 | 3.13 | 62.5 | 29.6 | 117.1 |
| i-k-j | 16 | 3.06 | 61.2 | 15.5 | 101.6 |
| i-k-j | 128 | 3.01 | 60.2 | 231.6 | 316.5 |
| i-k-j, rows padded to 544 | 128 | 3.01 | 60.2 | 7.1 | 92.0 |
| 8×8 in registers | 32 | 0.31 | 6.2 | 16.5 | 42.8 |
| 8×8 in registers, rows padded | 128 | 0.27 | 5.3 | 7.1 | 32.3 |

- **The arithmetic is 4.6 pJ of about 100.** In the i-k-j loop, moving data costs about 20× the multiply-adds. The largest part is L1: every FMA loads B and C and stores C, so it makes 3 L1 accesses whatever the tile size. Tiling only changes the L2 part.
- **The fastest tile on the M4 isn't the most efficient one in the model.** Tile 8 uses 15% more energy than tile 16, almost all of it in L2 traffic from twice the misses.
- **Conflict misses cost energy as well as time.** Unpadded tile 128 needs 3.4× the energy of the padded one, almost all of it in L2.
- **Register blocking is the bigger lever.** It cuts L1 accesses 10×, and at tile 32 it needs 2.4× less energy than the best i-k-j tile. With padded rows at tile 128 it is 2.8× below the padded i-k-j loop. This is the same step as `regtile` on the GPU, which cut shared-memory loads from 1.25 to 0.06 per FMA. Without padding it needs small tiles. For each 8 columns it walks B down a whole tile of rows, and with 2 KB rows those lines fall into only 8 sets, so at tile 128 the total goes back up to 158 pJ.
- **The order holds with a cheaper L2.** With Horowitz's 1 MB figure (100 pJ per 64 bits), tile 16 is still the best i-k-j tile (89.6 pJ, tile 8 is 5% above it) and 8×8 at tile 32 is still about 3× lower (29.9 pJ).

DRAM is the same 7.8 pJ per FMA everywhere, because at N=512 every line is read once and C is written back once. The model leaves out leakage, which grows with run time. Tile 8 ran 1.7× faster than tile 16 on the M4, so with leakage it could still come out ahead on total energy.

```bash
cd cpu_model
./energy_sweep 512 544       # N, row length; then L2 and DRAM pJ per 64 bits to override
```

### INT8 instead of fp32

`cpu_model/int8.hpp` runs the same matmul through int8: A and B are rounded to [-127, 127] with one fp32 scale per tensor, or one per row of A and column of B, the products are summed exactly in int32, and C is scaled back. For the energy model A and B are stored as bytes, C as the int32 sums, and an int8 MAC costs 0.3 pJ (Horowitz's 8-bit multiply and 32-bit add) instead of 4.6.

Error against an fp64 product at N=512, relative (Frobenius), computed:

| data | fp32 | int8, one scale | int8, per row / column |
|---|---:|---:|---:|
| all ones (what `src/matmul.cpp` uses) | 0 | 0 | 0 |
| uniform in [-1, 1) | 4.1e-7 | 0.56% | 0.55% |
| normal | 4.1e-7 | 1.56% | 1.05% |
| normal, 8 rows of A ×20 | 4.1e-7 | 6.26% | 1.04% |
| normal, 8 columns of A ×20 | 4.3e-7 | 6.37% | 3.25% |

Modelled pJ per multiply-add, same caches as above:

| loop | tile | fp32 | int8 | fp32 / int8 | int8 L1 part |
|---|---:|---:|---:|---:|---:|
| i-k-j | 16 | 101.6 | 63.4 | 1.6× | 45.3 |
| i-k-j | 128 | 316.5 | 62.9 | 5.0× | 45.0 |
| i-k-j, rows padded to 544 | 128 | 92.0 | 63.3 | 1.5× | 45.0 |
| 8×8 in registers | 32 | 42.8 | 15.1 | 2.8× | 2.5 |
| 8×8 in registers, rows padded | 128 | 32.3 | 15.9 | 2.0× | 1.6 |

- **The arithmetic gets 15× cheaper, the loop only 1.6×.** The i-k-j loop still loads and stores a 32-bit C on every MAC, so L1 only drops from 61 to 45 pJ and becomes 71% of the total. DRAM traffic drops from 4.0 to 2.5 MB, not 4×, because C is 1 MB read and 1 MB written back either way. C has to stay 32-bit until the last k tile.
- **Register blocking matters more with int8.** With the 8×8 block in registers int8 reaches 15.1 pJ, half the best fp32 loop. Of that only 0.3 pJ is the MAC, so moving data costs 49× the arithmetic, against 8× for fp32 at the same tile. It is the same reason the systolic array keeps C inside the PEs.
- **Smaller elements remove the conflict misses.** An int8 row of B is 512 bytes, so the rows that share sets are 32 apart instead of 8, and an unpadded 128-wide tile has 0.02 conflict misses per 1000 MACs against 31 for fp32. Int8 doesn't need the padding.
- **Scales only help along the dimensions that aren't summed.** A per-row scale isolates rows with outliers (6.3% → 1.0%), but outlier columns of A lie along k, inside the sum, so every row's scale is set by them and the error stays 3× that of plain normal data. Fixing that needs a scale inside the sum, or the outlier columns kept in higher precision.

The data are random with a fixed seed, so the errors are computed, not measured on any real network's weights. The energy figures have the same 45 nm caveats as the fp32 ones, and leave out quantizing A and B (O(N²) work) and dot-product instructions that add four products before touching the sum. Nothing here was timed.

```bash
cd cpu_model
./int8_sweep 512 544         # N, row length; about 10 s
```

### Branches

`cpu_model/bpred.hpp` has three textbook direction predictors: bimodal (one 2-bit counter per branch, 1 KB), gshare (counters indexed by PC xor 15 bits of global history, 8 KB) and a small TAGE (a bimodal base and four tagged tables with 5 to 64 bits of history, 8 KB). `branch_trace.hpp` feeds them the conditional branches of the loop nest in order. For the j loop I followed what clang 18 makes of `src/matmul.cpp` for an Apple core (`make asm`): a vector loop that does 16 floats per iteration with 4 `fmla`, a scalar loop for whatever is left, and a check that skips straight to the scalar loop when the j loop is shorter than 16.

Simulated, per 1000 FMA, at N=512:

| tile | conditional branches | bimodal mispredicts | gshare | TAGE |
|---:|---:|---:|---:|---:|
| 8 | 1267.6 | 142.61 | 17.61 | 17.61 |
| 16 | 316.7 | 4.16 | 4.16 | 4.16 |
| 32 | 188.5 | 63.51 | 1.01 | 1.01 |
| 64 | 125.2 | 15.87 | 0.25 | 0.25 |
| 128 | 93.8 | 7.87 | 0.06 | 0.06 |

- **Tile 8 never reaches the vector loop.** 8 floats is less than one vector iteration, so every FMA goes through the scalar loop, with its own `fmadd`, three loads (A[i][k] again every time), a store and a branch. Tile 16 runs the vector loop once per (i, k) and executes 4× fewer branches.
- **Branches point the same way as misses.** Tile 8 mispredicts more than tile 16 under all three predictors. Gshare and TAGE learn its j loop exits, but not its k loop exits, which are 80 branches apart, beyond even TAGE's 64 bits of history. So nothing in the model favours tile 8 in this code. The 5.06 ms I measured for tile 8 came from the first version, the one with N fixed, which is one more reason to compare what the compiler made of the two.
- **History length decides which loops get learnt.** In the tests, gshare predicts every exit of a lone loop of up to 16 iterations and TAGE up to 65, one more than their history. Past that, every exit is mispredicted, as with bimodal. With the j loop as written, one branch per FMA (`results/branch_n512.txt`), that is where TAGE earns its size: at tile 64 it makes 0.25 mispredicts per 1000 FMA, and gshare 15.87.
- **Bimodal's worst case is a loop of two.** At tile 32 the vector loop runs twice, taken then not taken, which moves a 2-bit counter between its two weak states so that both are wrong. That costs 15× as many mispredicts as tile 16. Any history at all fixes it.

The model counts mispredicts, not cycles. Apple doesn't document the M4's predictors, so these are stand-ins. The code shape comes from clang 18 for aarch64 Linux with `-mcpu=apple-m3` (the newest Apple core it knows), not from the Apple clang build I timed, and it leaves out the guards around the outer loops.

```bash
cd cpu_model
./branch_sweep 512           # N; takes under a minute
make asm                     # the compiled j loop (needs clang and the aarch64 C++ headers)
```

### On a simple pipeline

Misses and mispredicts leave out the plainest cost, the instructions themselves. `cpu_model/pipeline.hpp` is a timing model of a classic 5-stage in-order pipeline (IF, ID, EX, MEM, WB): one instruction per cycle, forwarding, branches resolved in EX with a 2-cycle flush, and gshare from the section above. It runs the actual instructions clang 18 emits for the i, k and j loops (`cpu_model/asm/`, taken from the `make asm` output), so the load-use and FP hazards are the ones in the real code. Every access hits the L1. Simulated, per FMA, at N=512:

| tile | instructions | cycles | without forwarding | FP latency 4 | predict not-taken | load-use stalls, FP 4 | FP stalls, FP 4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 10.83 | 11.97 | 21.80 | 13.97 | 13.97 | 1.109 | 2.000 |
| 16 | 2.64 | 2.68 | 4.45 | 2.74 | 2.81 | 0.027 | 0.062 |
| 32 | 1.79 | 1.79 | 2.94 | 1.86 | 1.92 | 0.007 | 0.062 |
| 64 | 1.38 | 1.39 | 2.24 | 1.45 | 1.51 | 0.002 | 0.062 |
| 128 | 1.19 | 1.19 | 1.89 | 1.25 | 1.32 | 0.000 | 0.062 |

- **On a simple core, tile 8 is by far the slowest.** Its scalar loop is 9 instructions per FMA (three loads, the `fmadd`, a store and four of loop control), and the `fmadd` waits a cycle for the last load. From tile 16 up, one vector iteration does 16 FMAs in 16 instructions, and most of what's left is the set-up for each (i, k): 24 instructions, 9 of them the run-time check that B and C don't overlap. That is why bigger tiles keep getting cheaper in this model.
- **Four accumulators hide the FP latency, one can't.** With a 4-cycle pipelined FP unit, the vector loop's four independent `fmla` cost one stall per 16 FMAs, while the scalar loop's store waits 2 cycles for its `fmadd` on every FMA. Forwarding matters more than either: without it, tile 8 takes 21.80 cycles per FMA.
- **The 5.06 ms I measured for tile 8 can't have come from this code.** Tile 8 runs 1,453 million instructions, so finishing in 5.06 ms needs 287 instructions per ns, more than 57 per cycle even at 5 GHz, and 7× the rate tiles 16 to 128 would need (14 to 41 per ns, `results/pipe_n512.txt`). Those times are from the first version, with N and the tile fixed in the source, so the compiler must have made far fewer instructions per FMA for tile 8 there. My guess is a fully unrolled j loop of two `fmla`. Compiling that version and running it through this model is the next step on the roadmap.

The M4 is a wide out-of-order core, so these cycle counts aren't predictions for it. They are what the code asks of the simplest core that runs it. Instructions per FMA don't depend on the core, and those carry over. The model leaves out cache misses, instruction fetch, register-file write ports and the ii, kk and jj loops (about 50 instructions per tile³ FMAs), and it treats each `ldp` and `stp` as one access. The FP latency of 4 is my assumption, and integer multiplies take 1 cycle.

```bash
cd cpu_model
./pipe_sweep 512             # N; takes under two minutes
make jloop                   # re-extract asm/ from clang's output (same toolchain as make asm)
```

### Address translation

Every load and store also needs its address translated, so I checked whether the TLB could explain any of the timings. `cpu_model/tlb.hpp` puts a two-level TLB and a radix page-table walker in front of the L1 model, for 4 KB pages (4 levels), 16 KB pages (4 levels, what macOS uses on Apple silicon) and 2 MB pages (3 levels). The walker reads one 8-byte PTE per level from the L2, with no page-walk cache. Apple doesn't document the M4's TLBs, so the 128-entry 4-way L1 DTLB and 2048-entry 8-way L2 TLB are stand-ins. Simulated L1 DTLB misses per 1000 FMA:

| tile | N=512, 4 KB pages | N=512, 16 KB | N=1024, 4 KB | N=1024, 16 KB |
|---:|---:|---:|---:|---:|
| 4 | 0.248 | 0.001 | 0.246 | 0.062 |
| 8 | 0.126 | 0.001 | 0.124 | 0.031 |
| 16 | 0.065 | 0.001 | 0.063 | 0.016 |
| 64 | 0.019 | 0.001 | 0.504 | 0.004 |
| 128 | 0.069 | 0.001 | 0.618 | 0.002 |
| 256 | 0.110 | 0.001 | 3.937 | 0.009 |

- **With 16 KB pages, translation is not a factor at N=512.** The three matrices are 192 pages, and the only L1 DTLB misses are the first touch of each one: 0.001 per 1000 FMA, against 2 to 32 L1D misses. So the TLB is not what makes tile 16 slower than tile 8, or tiles 64 and 128 the slowest.
- **With 4 KB pages, small tiles would stream B through the TLB.** B alone is 256 pages of 4 KB, twice the 512 KB the L1 DTLB can map, and every row of tiles walks across all of it. Up to tile 64, the misses halve each time the tile doubles.
- **At N=1024 with 4 KB pages, tile 256 misses on every row of B.** A row is then exactly one page, so a 256-row B tile needs 256 entries and the L1 DTLB has 128: 3.94 misses per 1000 FMA, about one per (i, k). 16 KB pages bring that down to 0.009.
- **Every page walk was a cold one.** Even at N=1024 with 4 KB pages, 3,072 pages and more than the L2 TLB holds, the pages a tile block uses fit in the L2 TLB, which catches all the L1 DTLB misses. The walks themselves are cheap: 16 leaf PTEs share a 128-byte line, so at N=512 the 768 walks of 4 levels make 51 PTE reads that miss the L2. 2 MB pages leave nothing to miss beyond the first touch of 2 pages (6 at N=1024).

The model treats virtual addresses as physical, so its L1D misses are exactly the ones above. It counts misses, not cycles, and has no misses in flight.

```bash
cd cpu_model
./tlb_sweep 512              # N, row length, then L1 DTLB entries, ways, L2 TLB entries, ways
```

### Build and run

```bash
clang++ -O3 -std=c++17 src/matmul.cpp -o benchmarks/matmul   # use the same flags for every comparison
./benchmarks/matmul 8        # supported: 4 8 16 32 64 128 256
```

---

## 2. CUDA: ten GEMM kernels

`cuda/matmul_gpu.cu` implements the kernels below. On a GPU, every result is checked against cuBLAS, and cuBLAS itself is spot-checked against a CPU double-precision dot product. Inputs are random in [-1, 1].

| kernel | idea |
|---|---|
| `naive_uncoalesced` | one thread per output, but `threadIdx.x` walks rows, so warp loads are strided |
| `naive` | the only change: `threadIdx.x` walks columns, so loads are coalesced |
| `smem8/16/32` | shared-memory tiling, tile size as a **template parameter** (compile time) |
| `smem_rt8/16/32` | the same kernel with the tile size taken from `blockDim` (**runtime**) |
| `regtile` | 128×128 block tile, BK=8, each thread computes 8×8 outputs held in registers |
| `regtile_pad` | `regtile` with padded shared-memory tiles (new, not run on a GPU or in the simulator yet, see section 5) |
| `cublas` | vendor baseline |

The `smem` vs `smem_rt` pair is a direct test of compile-time vs runtime tile size on the GPU, where the template version really does fix the loop bounds at compile time.

```bash
cd cuda
make ARCH=sm_75              # T4; or sm_80 (A100), sm_89 (L4/L40S), sm_90 (H100); default: native
./matmul_gpu                 # all kernels, N=4096
./matmul_gpu 2048 smem32     # one kernel at one size
./profile.sh 2048 smem32     # Nsight Compute report + metrics CSV -> reports/
```

---

## 3. Measured on an NVIDIA T4

**Setup:** Tesla T4 (Turing, sm_75, 40 SMs, ~320 GB/s DRAM, 8.1 TFLOP/s FP32 peak) on Google Colab, built with `make ARCH=sm_75`. Median of 30 timed runs after 5 warmups, timed with CUDA events. Every kernel's output matched cuBLAS.

| kernel | N=4096 (ms) | GFLOP/s | % cuBLAS | % cuBLAS at N=2048 |
|---|---:|---:|---:|---:|
| cublas | 34.8 | 3,945 | 100.0% | 100.0% |
| regtile | 47.7 | 2,880 | **73.0%** | **82.1%** |
| smem32 | 173.0 | 795 | 20.1% | 22.4% |
| smem_rt32 | 237.7 | 578 | 14.7% | 16.5% |
| smem16 | 279.7 | 491 | 12.5% | 13.8% |
| naive | 297.5 | 462 | 11.7% | 14.5% |
| smem_rt16 | 354.1 | 388 | 9.8% | 10.8% |
| smem8 | 482.1 | 285 | 7.2% | 8.6% |
| smem_rt8 | 559.1 | 246 | 6.2% | 7.0% |
| naive_uncoalesced | 2,226.7 | 62 | 1.6% | 1.8% |

What this shows:

- **Register tiling is the step that matters.** At N=4096 there are 1,024 blocks of 128×128, enough to fill all 40 SMs. `regtile` is 3.6× faster than `smem32`. cuBLAS reaches about 49% of FP32 peak and `regtile` about 36%.
- **Coalescing costs 7.5×.** Changing only which index `threadIdx.x` walks takes the naive kernel from 2,227 ms to 297 ms.
- **Runtime tile sizes cost 16–37%**, and the cost grows with tile size (tile 8: 16%, 16: 27%, 32: 37%).
- **Small shared-memory tiles barely help, or hurt.** `smem16` is only 6% faster than `naive`, and `smem8` is slower than `naive`. In the simulator I can see why (section 5): a 32×32 block of `naive` threads already gets the reuse of a 32×32 tile from L1, so `smem16` and `smem8` read more from L2 than `naive` does, not less (1.9× and 2.4× in the simulator at N=128, 2× and 4× in the model at N=4096). Profiling `naive` on the T4 would check that its L1 does the same.
- **Numerics.** At N=4096 every kernel matched cuBLAS exactly. At N=2048 all of them differ from cuBLAS by the same 1.83e-4. The likely explanation is that all my kernels sum along k in the same order, while cuBLAS picks a different algorithm at that size.

### Nsight Compute: smem32 at N=2048

| metric | value |
|---|---:|
| registers / thread | 42 |
| achieved occupancy | ~100% |
| shared-memory bank conflicts | 0 |
| SM throughput | 75% of peak |
| memory throughput | 75% of peak |

Occupancy and bank conflicts are not what limits `smem32`. The profile is consistent with a heavy load of shared-memory instructions, with 1.25 shared-memory loads per FMA in the machine code (see section 5). That is exactly what register tiling reduces, to 0.06, and `regtile` is the next row up in the table.

Nsight locks GPU clocks while profiling, so its kernel duration (42 ms) is longer than the event-timed median (22.4 ms). Use the event timings for speed and Nsight for the reasons behind it.

---

## 4. Simulated with GPGPU-Sim

Before I had access to an NVIDIA GPU, I ran the kernels on **GPGPU-Sim v4.2.1**, a cycle-level NVIDIA GPU simulator, in the Accel-Sim Docker image under x86 emulation. The main config was the **RTX 2060** (Turing, 30 SMs, 1365 MHz), with an earlier V100 run. Every kernel's output was checked against a CPU reference.

```bash
cd cuda
docker run --platform linux/amd64 --rm -e CONFIG=SM75_RTX2060 \
    -v "$PWD":/work -v accelsim:/accel-sim accelsim/ubuntu-18.04_cuda-11 \
    bash /work/sim/run_sim.sh 256 naive smem16 smem32 smem_rt16 smem_rt32 regtile
python3 sim/parse_sim.py sim/out/SM75_RTX2060/N256
```

At N=256, the six kernels took about 31 minutes of simulation in total.

| kernel | cycles | GFLOP/s | IPC | occupancy % | L2 accesses | smem bank conflicts |
|---|---:|---:|---:|---:|---:|---:|
| naive | 285,417 | 160 | 346.5 | 99.9 | 137,984 | 0 |
| smem16 | 97,810 | 468 | 959.5 | 98.8 | 227,840 | 0 |
| smem32 | 89,020 | 515 | 824.5 | 99.9 | 139,264 | 0 |
| smem_rt16 | 109,751 | 417 | 1183.5 | 96.8 | 228,672 | 0 |
| smem_rt32 | 96,078 | 477 | 1128.2 | 99.9 | 139,264 | 0 |
| regtile | 269,158 | 170 | 83.2 | 25.0 | 98,304 | 262,144 |

What this shows:

- **Shared-memory tiling: 3.2× fewer cycles** than naive (`smem32`).
- **Runtime tile sizes take 8–12% more cycles** (tile 32: 8%, tile 16: 12%), despite *higher* IPC. They execute more instructions, the index math and loop overhead that the template versions unroll away.
- **`regtile` is starved at this size.** 128×128 block tiles over a 256×256 matrix give only 4 blocks for 30 SMs, hence 25% occupancy. It also shows 262K shared-memory bank conflicts. I first put these down to the A-tile reads, but three quarters of them are on B (section 5).
- A V100 run at N=128 showed the coalescing effect: `naive_uncoalesced` took **4.0× more cycles** than `naive` (142K vs 36K).

The simulator preloads copied data into L2, and at these sizes the matrices fit in L2, so L2 accesses are the useful traffic measure here, not DRAM traffic.

---

## 5. Simulator vs hardware

| effect | GPGPU-Sim | T4 (N=4096) |
|---|---|---|
| uncoalesced vs coalesced naive | 4.0× more cycles (V100, N=128) | **7.5× slower** |
| smem32 vs naive | 3.2× fewer cycles | **1.7× faster** |
| runtime vs compile-time tile size | 8–12% more cycles | **16–37% slower** |
| regtile | slowest tiled kernel (grid-starved) | **fastest kernel, 73% of cuBLAS** |

These are comparisons of trends, not matched experiments. The simulated runs used small matrices (N=256 and N=128) and different GPU models (RTX 2060, V100), because cycle-level simulation is slow. The direction of each effect held on real hardware, but the sizes did not. The simulator overstated the benefit of shared-memory tiling, understated the costs of uncoalesced access and runtime tile sizes, and could not show `regtile`'s real performance at a size it could afford to run.

### Bank conflicts: the simulator runs a different program

`gpu_model/` replays the shared-memory index math of the tiled kernels, warp by warp, and counts how many lanes want different words from the same one of the 32 banks. It reproduces the instruction and conflict counters of all 13 simulator logs of tiled kernels exactly, including the 262,144 conflicts of `regtile`.

But GPGPU-Sim executes PTX, where each of these loads reads one float. For a real GPU, `ptxas` merges four neighbouring loads into one 16-byte load when it can prove the address is aligned. Both cases for `regtile`, per warp and per 8 values of k, in modelled cycles the shared-memory unit is busy:

| padding | as simulated (1-word loads) | as compiled for the T4 (4-word loads) |
|---|---:|---:|
| none (`regtile`) | 392 | 104 |
| 1 word after every 32 | 136 | can't be aligned |
| 4 words after every 32 (`regtile_pad`) | 200 | **56** |

- **The conflicts are mostly on B.** A warp reads B 8 words apart across a whole 128-word row, so 4 words land in each bank it uses. On A it is only 2. Padding just A, which was my plan, would have left 75% of them.
- **The best padding in the simulator is the wrong one for the GPU.** One word removes every conflict for 1-word loads, but it breaks the 16-byte alignment. Four words keep all 32 wide loads.
- **I expect a small gain on the T4.** The same step has 512 FMAs per warp, which is 256 cycles on an SM with 64 FP32 lanes. Shared memory needs more than that as simulated (392), but less as compiled (104), even without padding.
- **It may also be part of why runtime tiles cost more on the T4.** `smem32` compiles to 1.25 shared-memory loads per FMA and `smem_rt` to 2, because only the compile-time version gets wide loads. In PTX both do 2, so the simulator can't see this.

The model counts bank cycles, not run time, and it assumes a 4-word load follows the same one-word-per-bank rule. The load widths come from nvcc 12.0, which may not be the version that built the T4 binary.

```bash
cd gpu_model
make test                    # unit tests + comparison with the simulator logs
make results                 # regenerate results/bank_conflicts.txt
make sass                    # load widths from the machine code (needs nvcc, not a GPU)
```

### Global memory: what coalescing and the L1 really save

`gpu_model/coalescing.hpp` does the same for global memory. It replays each kernel's global loads and stores warp by warp and counts the 128-byte lines and 32-byte sectors each one touches. It reproduces the L1 access counts of all 16 simulator logs exactly, and the L1 misses and L2 accesses of the 11 logs where the whole grid is resident at once. In 3 of the other 5 the simulator has fewer misses than the model (1% fewer for `naive`, 13% for `smem16`), because a later block on an SM finds some of what an earlier one left in L1. That depends on timing, which the model leaves out.

- **Uncoalesced loads don't read more data, they make more requests.** At N=128 both naive kernels have exactly 18,432 L1 misses. The uncoalesced one makes 6.6× as many sector requests and 16.5× as many line lookups, and writes C to L2 in 8× as many pieces. The T4's 7.5× sits between those two ratios, and the simulator's 4.0× is below both.
- **`naive` is already tiled, by the L1.** All 32 warps of a 32×32 block read the same 32 columns of B, and each warp reads one row of A, 8 values of k per sector. That is exactly the data a 32×32 shared-memory tile loads, so in the simulator `naive` and `smem32` have the same L2 accesses (18,432 each at N=128, and 137,984 vs 139,264 at N=256). Smaller tiles add traffic: `smem16` has 1.9× and `smem8` 2.4× as much as `naive` at N=128.
- **`smem8`'s L1 hits in the simulator are a coincidence.** A block never reads the same sector twice, so every access should miss. But the 16-wide grid divides the V100's 80 SMs, so blocks 80 apart land on the same SM in the same column and share B. That saves a third of its misses.

At N=4096, per 1000 FMA, for one block (L2 sectors assume a block's own reuse stays in L1 and nothing is shared between blocks):

| kernel | L1 line lookups | L1 sectors | L2 sectors | T4 time, measured (ms) |
|---|---:|---:|---:|---:|
| naive_uncoalesced | 1031.5 | 1031.5 | 8.06 | 2,226.7 |
| naive | 62.5 | 156.3 | 7.84 | 297.5 |
| smem8 | 31.3 | 31.3 | 31.28 | 482.1 |
| smem16 | 7.8 | 15.7 | 15.66 | 279.7 |
| smem32 | 2.0 | 7.8 | 7.84 | 173.0 |
| regtile | 1.3 | 2.2 | 2.20 | 47.7 |

So what `smem32` saves over `naive` is L1 requests, 31× fewer line lookups, not L2 traffic. Neither count alone puts the T4 times in order, though. `smem8` makes half as many L1 lookups as `naive` and is still 1.6× slower, but it also reads 4× as much from L2 and waits at two `__syncthreads()` for every 8 FMAs. Shared-memory instructions aren't in this table either (the bank conflict model above counts them). Sorting out which of these limits each kernel needs a profile on the T4.

The model assumes one 4-byte access per thread, as in the PTX the simulator runs, and doesn't model eviction, timing or DRAM. Whether the T4's L1 keeps a block's reuse at N=4096 depends on how far its warps drift apart in k, which the model can't tell.

```bash
cd gpu_model
./global_traffic ../cuda/sim/out   # comparison with the logs, then the N=4096 table
```

### Roofline: is any kernel memory-bound?

`gpu_model/roofline.cpp` takes the measured T4 medians and works out how long each kernel would take at the T4's peak rates: FMAs at 8.14 TFLOP/s (1590 MHz boost), DRAM at 320 GB/s, and shared memory at one bank access per SM per cycle, using the load widths ptxas picked. DRAM traffic depends on how much blocks share through the 4 MB L2, so it comes as two estimates. With no sharing, every block reads its own rows of A and columns of B from DRAM. With waves, all the blocks resident at once share everything they read, and nothing carries over to the next wave. How many blocks fit on an SM comes from ptxas's register counts.

N=4096, milliseconds at peak rate (modelled) against the measured median:

| kernel | measured | FMA | DRAM, waves – no sharing | shared memory | measured / largest | DRAM bandwidth that implies |
|---|---:|---:|---:|---:|---:|---:|
| naive_uncoalesced | 2,226.7 | 16.9 | 27.9 – 53.9 | 0 | 41.3 | 1–2% |
| naive | 297.5 | 16.9 | 27.9 – 53.9 | 0 | 5.5 | 9–18% |
| smem8 | 482.1 | 16.9 | 86.5 – 215.0 | 50.6 | 2.2 | 18–45% |
| smem32 | 173.0 | 16.9 | 27.9 – 53.9 | 44.3 | 3.2 | 16–31% |
| smem_rt32 | 237.7 | 16.9 | 27.9 – 53.9 | 69.6 | 3.4 | 12–23% |
| regtile | 47.7 | 16.9 | 5.9 – 13.6 | 6.9 | 2.8 | 12–29% |

- **On the roofline they look memory-bound, but none of them is.** Every kernel except `regtile` sits left of the ridge at 25.4 FLOP per DRAM byte: a 32-wide tile does 8 FLOP per byte if blocks share nothing, an 8-wide one 2. That only says DRAM could limit them. Even with no sharing at all, the most any of them would use is 45% of DRAM bandwidth (`smem8`), and every kernel takes at least 2.2× as long as its largest ceiling. What holds them back isn't on the roofline: latency, barriers and instruction issue. The two stall counters in the `smem32` profile point the same way, waiting on global loads and at `__syncthreads()`.
- **The measured DRAM bytes land between the two estimates.** Nsight counted 1.63 GB read from DRAM for `smem32` at N=2048. The model puts it between 1.11 GB (waves) and 2.15 GB (no sharing), so the L2 caught about half of what the blocks could have shared. Reading each matrix once would be 0.034 GB, 49× less.
- **The timings prove `naive` gets its reuse on chip.** If every L1 load sector came from DRAM, `naive` would need 344 GB in 297 ms, 3.6× what 320 GB/s delivers in that time, so at least 72% of them must have hit in L1 or L2 (69% for `naive_uncoalesced`). The 41× gap of `naive_uncoalesced` is in requests, 16.5 line lookups per warp instruction, and no roof here counts those.
- **Shared memory is the nearest roof for the tiled kernels, and it's still far off.** `smem32` needs 1.31 bank cycles per warp FMA, so its banks alone take 2.6× the FMA time, but they would be busy only 26% of the measured time. `smem_rt32` needs 2.06 cycles, because its loads are one word wide.
- **`regtile` runs one block per SM on the T4 as well, for a different reason.** ptxas gives it 131 registers per thread, so an SM holds 8 of its warps (25% occupancy), where threads alone would allow 32. In the simulator it was 25% because the grid was too small. Its highest roof is FMA, and it reaches 35% of it (cuBLAS 48.5%). With 2 warps per scheduler, hiding latency is up to the instructions inside each warp. The model can't say whether that is what limits it. A profile can.

The peaks are datasheet numbers, not measured, and the T4's clock during the timed runs wasn't recorded. If it ran below 1590 MHz, every SM-side share above is larger. Not modelled: instruction issue, latency, the L1's and the L2's own bandwidth, and the order in which blocks are dispatched (I assumed blockIdx order). The register counts come from nvcc 12.0 for sm_75. For `smem32` that gives 42, the same as the Nsight profile of the binary that ran.

```bash
cd gpu_model
./roofline ../cuda/results/t4     # all kernels, also in results/roofline_t4.txt
make regs                         # registers per thread (needs nvcc, not a GPU)
```

---

## 6. In hardware: an int8 MAC, a systolic array and a cache

`rtl/mac.sv` is the inner loop of the matmul as a circuit: a two-stage pipeline that takes one int8 pair per cycle and returns the int32 dot product two cycles after the last pair. Integers make this simple. The feedback loop is a single adder, so the next pair can always be added on the next cycle. An fp32 adder usually takes several cycles, which is why fast fp32 loops keep several partial sums.

**How wide does the accumulator have to be?** From the testbench at k = 4096, the largest N in section 3:

| data | largest sum (absolute) | bits needed |
|---|---:|---:|
| uniform random int8 | 1,033,973 | 21 |
| worst case, values in [-127, 127] | 66,064,384 | 27 |
| worst case, values in [-128, 127] | 67,108,864 | 28 |

- **Leaving out -128 saves a bit.** (-128)² × 4096 is exactly 2^26, one more than a 27-bit accumulator can hold.
- **Random tests can't tell a 24-bit accumulator from a 32-bit one.** I put 11 bugs into the MAC, one at a time, and ran each with 10 seeds. Uniform random data never caught an accumulator cut to 27 or even 24 bits. The directed worst cases caught both every time.
- **The bugs also found a hole in my testbench.** A missing reset on the first stage passed every test at first, because I never held `in_valid` high during reset. With that case added, all 11 bugs are caught on all 10 seeds.

The testbench predicts the value and the cycle of every result from the input pins, and fails if a coverage bin is never hit. This is simulation only. I haven't synthesized the MAC, so I can't say anything about its area or clock speed yet.

### Sixteen MACs: a 4×4 systolic array

`rtl/systolic.sv` puts 16 copies of the MAC in a grid. Each cycle it takes one column of A and one row of B. A moves one PE to the right per cycle and B one PE down, with row i and column j skewed by i and j cycles, so A[i][k] and B[k][j] meet in PE(i,j). Each PE keeps its own C[i][j] (output-stationary).

- **Reuse is the point.** 8 int8 inputs per cycle feed 16 MACs, 0.5 inputs per MAC against 2 for a lone MAC. It is the same step as the 8×8 register block in the energy table and `regtile` on the GPU, but each value only moves to the next PE instead of being read from a register file.
- **C never moves until it is done.** In the i-k-j loop, C is loaded and stored on every FMA, 2 of its 3 L1 accesses. Here a k-tiled loop just goes on without `in_first`, and the partial sums stay in the PEs.
- **Fill and drain take 8 cycles, and only overlapping tiles hide them.** A tile's last result comes out 8 cycles after its last input (2 in the MAC, 6 crossing the array). From the RTL simulation, 16 tiles, share of MAC-cycles doing work:

| k per tile | next tile starts right after the last input | next tile waits for the drain |
|---:|---:|---:|
| 8 | 94.1% | 50.0% |
| 32 | 98.5% | 80.0% |
| 128 | 99.6% | 94.1% |
| 512 | 99.9% | 98.5% |

The drained column is exactly k / (k + 8), and back to back only the first fill is lost, so the RTL has no hidden bubbles. For a 512×512 matmul each 4×4 tile of C has k = 512, and even waiting costs only 1.5%. It matters for short dot products: at k = 8 a waiting array would sit idle half the time. Overlap is free here because every PE has its own output port (16 × 32 wires). Arrays that shift C out through the PEs to save those wires have to stall or keep a second set of accumulators.

The testbench hands every column of A and row of B to a C++ golden model through DPI. The model is the plain triple-loop sum in 64 bits and knows nothing about skew or timing. The testbench cuts the sum to the accumulator width and expects each result 2 + i + j cycles after `in_last`, in its own PE. I put 6 wiring bugs into the array (B not skewed, A broadcast without hop registers, `in_first` lost after column 0, transposed outputs, two reset bugs), and every run caught every one, even with uniform random data only. Unlike the MAC's bugs, these break every tile. The hard cases (accumulator width, reset of the first stage) live inside the PE, which the MAC testbench already covers.

Not modelled: whatever feeds A and B at 8 bytes per cycle, backpressure, and synthesis, so again no area or clock speed.

### The cache in hardware: a direct-mapped controller

`rtl/dm_cache.sv` is the textbook cache FSM: compare the tag, write the old line back if it is dirty, read the new one, compare again. It is direct-mapped, write-back and write-allocate, handles one miss at a time, and hits go one per cycle. That is the policy of `cpu_model/cache_sim.hpp` with one way, and the testbench uses that model itself, through DPI, as its reference: for every access it says whether the RTL has to hit, refill, or write back first. A shadow memory checks every load and every word of every line written back, and every answer has to come on an exact cycle, while the memory model answers in 1 to 8 cycles and stalls at random.

I ran the loop nest of `src/matmul.cpp` through it at N = 32, on a 1 KB cache with 16-byte lines and a memory that answers in 20 cycles. The 8-way columns are `cache_sim.hpp` on the same accesses, same size. Simulated, from `rtl/results/dm_cache.txt`:

| tile | misses, ld = 32 | 8-way | cycles per FMA | misses, ld = 36 | 8-way | cycles per FMA |
|---:|---:|---:|---:|---:|---:|---:|
| 4  | 14,380 | 4,352 | 17.00 | 7,926  | 3,756 | 10.60 |
| 8  | 13,060 | 9,844 | 15.59 | 8,135  | 2,556 | 10.52 |
| 16 | 17,928 | 9,216 | 18.54 | 11,724 | 7,724 | 12.75 |
| 32 | 17,476 | 8,704 | 18.08 | 12,885 | 8,704 | 13.54 |

- **The RTL agrees with the model on every access, and its time adds up exactly:** 1 cycle per access, 22 more per miss (compare, request, 20 cycles of memory) and 21 more per write-back. The testbench checks that sum on every run. With three accesses per FMA, about 3 cycles per FMA is the floor; the direct-mapped cache takes 10.5 to 18.5.
- **Without ways, C turns into write-backs.** At ld = 32 a row is 128 bytes, the cache holds 8 rows, and A, B and C all start on a 16 KB page. So B[k][j] and C[i][j] share a set whenever k − i is a multiple of 8, and then every element costs two misses and a write-back of C. At tile 32 that is 5,180 write-backs against 248 with 8 ways, and at tile 4 about a quarter of all cycles. Padding rows to 36 floats shifts each row 16 bytes, one set, further along, which ends that case at N = 32: misses drop by 26–45% and cycles per FMA by 25–38%. It is the same fix as 544 in the 8-way L1 above, but here it matters at every tile.
- **Fewer misses isn't fewer cycles, and the best tile moves with the ways.** At ld = 36, tile 4 has fewer misses than tile 8 and is still slower, because it loads A twice as often and writes back more. At ld = 32 the fewest misses are at tile 8 direct-mapped and at tile 4 with 8 ways, for the same code and data.
- **Random traffic misses the reset bugs again.** I put 10 bugs into the controller (`make mutants`, 10 seeds each). Random loads and stores caught 8 of them every time, but never a hit that ignores the valid bit: after power-up the tags are random and never match, and only a reset in the middle of traffic leaves real tags behind. A reset that forgets the memory-request flag was caught on 6 seeds of 10. With resets during misses added, all 10 bugs are caught on every seed.

Not modelled: byte stores, more than one miss in flight, SRAM read latency, and a real DRAM, which is a fixed 20 cycles here.

```bash
cd rtl
make test                    # lint + all testbenches, the MAC and array at 32, 28 and 20 bits (needs Verilator 5)
make mutants                 # the injected bugs, takes a few minutes
make results                 # regenerate results/*.txt
```

---

## 7. Next steps

- **regtile:** run `regtile_pad` on the T4 and profile both versions with Nsight, to check the prediction that bank conflicts cost little there.
- **regtile occupancy:** profile `regtile` on the T4 for achieved occupancy and stall reasons, to see whether 8 warps per SM is what holds it at 35% of peak.
- **naive vs small tiles:** profile `naive`, `smem8` and `smem16` on the T4 and compare their L1 requests and L2 traffic with the coalescing model, to see which one limits each kernel.
- **CPU conflict misses:** time the matmul on the M4 with padded rows, to check the cache model's prediction for tiles 64 and 128.
- **CPU threads:** time a 4-thread matmul on the M4, split by rows and by cyclic columns, to check the false-sharing prediction.
- **CPU register blocking:** write the 8×8 register-blocked loop in `src/` and time it on the M4 against the i-k-j loop.
- **CPU:** write a true runtime-tile version (the tile as a plain `int`), build both versions with identical flags, and compare their timings and assembly.
- **Closing the gap to cuBLAS:** vectorized `float4` loads and double buffering, then a tensor-core (WMMA, FP16/BF16) version.
- **Matched comparison:** run the simulator and the T4 at the same N, to compare simulator and hardware like for like.

The longer plan is in [ROADMAP.md](ROADMAP.md).
