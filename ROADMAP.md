# Roadmap

One workload, matrix multiply, followed down through the stack: CPU core, memory system, GPU, and finally the hardware that does the multiply-adds. Each step is a model or a piece of hardware small enough to read in one sitting, with tests.

## CPU memory hierarchy

- [x] set-associative cache model with cold / capacity / conflict misses, driven by the matmul trace
- [ ] pack the B tile into a contiguous buffer, in the model and in `src/`, and compare with row padding
- [x] stride and next-line prefetchers: coverage, accuracy, and which tile sizes they help
- [ ] prefetch timeliness: issue-to-use distance against L2 latency, once the core model has time in it
- [x] TLB and page-table walk model: 4 KB vs 16 KB vs 2 MB pages
- [ ] virtually indexed L1: why a 128 KB 8-way L1D needs 16 KB pages to avoid aliases, and what it costs with 4 KB pages
- [ ] replacement policies: LRU vs tree-PLRU vs RRIP
- [ ] DRAM model: banks, row-buffer hits, open vs closed page

## CPU core

- [x] 5-stage pipeline timing model: hazards, forwarding, load-use stalls on the matmul inner loop
- [x] branch predictors: bimodal, gshare, and a small TAGE on tiled-loop branches
- [ ] out-of-order core model: ROB, issue width, MSHRs, and what limits the FMA loop
- [ ] true runtime-tile version of the CPU matmul, compared with the template version in timing and assembly
- [ ] compiled j loop of the first version (N and tile fixed in the source) against the current template version, per tile, then time an N-fixed build on the M4
- [ ] register-blocked SIMD microkernel in `src/` (8×8 is modelled in `cpu_model/`), timed on the M4 against the i-k-j loop

## Multicore and SoC

- [x] MESI coherence for multithreaded matmul, including false sharing on C
- [ ] threaded matmul in `src/`, timed on the M4 split by rows vs cyclic columns (needs the M4)
- [x] interconnect model: shared bus vs crossbar under matmul traffic, with blocking and non-blocking L1s
- [ ] mesh interconnect: hop latency and link contention at 16 cores, next to the bus and crossbar
- [ ] directory coherence for the crossbar: forwarded misses and invalidation messages under false sharing
- [ ] shared memory bandwidth contention between a CPU and a GPU client

## GPU

- [x] T4 roofline from the measured results: which kernels are memory-bound
- [x] coalescing model: lines and sectors per warp for every kernel, checked against the simulator's L1 and L2 counters
- [ ] SIMT model: warp scheduling (round-robin vs greedy-then-oldest) and divergence
- [x] shared-memory bank conflict model for `regtile`, and a padding fix
- [ ] measure `regtile_pad` against `regtile` on the T4 (needs a GPU)

## Digital design and verification

- [x] SystemVerilog int8 MAC unit with a self-checking testbench and injected bugs
- [ ] synthesize the MAC with Yosys: area against accumulator width, wrapping vs saturating
- [ ] parameterized synchronous FIFO with assertions and randomized stimulus
- [x] 4x4 systolic array, checked bit-exact against a C++ golden model
- [ ] weight-stationary version of the array: SRAM reads and writes per MAC against output-stationary for the N=512 matmul
- [x] direct-mapped cache controller FSM, checked against the cache model
- [ ] 2-way version of the controller with a hit-under-miss MSHR: how many of the matmul's miss cycles it hides
- [ ] functional coverage and a regression script for all testbenches
- [ ] int8 dot-product unit (four products per accumulator update, like `sdot`) against the MAC: adder tree, and accumulator reads and writes per product

## Power and performance

- [x] energy per FMA: register, L1, L2 and DRAM access counts from the cache model
- [ ] DVFS model: best frequency for a memory-bound vs a compute-bound kernel
- [x] INT8 matmul: accuracy, bandwidth and energy against fp32
