CXX ?= c++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra

all: tile_sweep coherence_sweep energy_sweep prefetch_sweep branch_sweep interconnect_sweep int8_sweep tlb_sweep

tile_sweep: tile_sweep.cpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_cache_sim: test_cache_sim.cpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

coherence_sweep: coherence_sweep.cpp parallel_trace.hpp mesi.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_mesi: test_mesi.cpp parallel_trace.hpp mesi.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

energy_sweep: energy_sweep.cpp energy.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_energy: test_energy.cpp energy.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

prefetch_sweep: prefetch_sweep.cpp prefetch.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_prefetch: test_prefetch.cpp prefetch.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

branch_sweep: branch_sweep.cpp bpred.hpp branch_trace.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_bpred: test_bpred.cpp bpred.hpp branch_trace.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

interconnect_sweep: interconnect_sweep.cpp interconnect.hpp parallel_trace.hpp mesi.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_interconnect: test_interconnect.cpp interconnect.hpp parallel_trace.hpp mesi.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

int8_sweep: int8_sweep.cpp int8.hpp energy.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_int8: test_int8.cpp int8.hpp energy.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

tlb_sweep: tlb_sweep.cpp tlb.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_tlb: test_tlb.cpp tlb.hpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: test_cache_sim test_mesi test_energy test_prefetch test_bpred test_interconnect test_int8 test_tlb
	./test_cache_sim
	./test_mesi
	./test_energy
	./test_prefetch
	./test_bpred
	./test_interconnect
	./test_int8
	./test_tlb

# Regenerate the tables quoted in the README. The element-by-element
# coherence run takes a few minutes, the interconnect runs about 90 s each,
# the N=1024 TLB run about five minutes.
results: tile_sweep coherence_sweep energy_sweep prefetch_sweep branch_sweep interconnect_sweep int8_sweep tlb_sweep
	mkdir -p results
	./tile_sweep 512 512 > results/m4_n512_ld512.txt
	./tile_sweep 512 544 > results/m4_n512_ld544.txt
	./coherence_sweep 512 4 > results/mesi_4core_n512.txt
	./coherence_sweep 512 4 1 > results/mesi_4core_n512_elem.txt
	./energy_sweep 512 512 > results/energy_n512.txt
	./energy_sweep 512 544 > results/energy_n512_ld544.txt
	./energy_sweep 512 512 100 > results/energy_n512_l2_100pj.txt
	./prefetch_sweep 512 512 > results/prefetch_n512.txt
	./prefetch_sweep 512 544 > results/prefetch_n512_ld544.txt
	./branch_sweep 512 > results/branch_n512.txt
	./interconnect_sweep 512 1 > results/interconnect_n512_mshr1.txt
	./interconnect_sweep 512 8 > results/interconnect_n512_mshr8.txt
	./int8_sweep 512 512 > results/int8_n512.txt
	./int8_sweep 512 544 > results/int8_n512_ld544.txt
	./tlb_sweep 512 > results/tlb_n512.txt
	./tlb_sweep 1024 > results/tlb_n1024.txt

# The j loop as clang compiles src/matmul.cpp for an Apple core, which
# is what branch_trace.hpp follows. Needs clang and the aarch64 C++
# headers (Ubuntu: g++-aarch64-linux-gnu), not a Mac. Prints, for each
# benchmark<TILE>, its 4-wide fmla, its scalar fmadd and its n < 16
# checks: one of each per copy of the loop.
asm:
	clang++ --target=aarch64-linux-gnu -mcpu=apple-m3 -O3 -std=c++17 -S ../src/matmul.cpp -o matmul_aarch64.s
	awk '/^_Z9benchmarkILi[0-9]+E.*:/ { match($$0, /ILi[0-9]+E/); t = substr($$0, RSTART + 3, RLENGTH - 4); order[++n] = t } \
	     /^_ZSt/ { t = "" } \
	     t && /\tfmla\tv[0-9]+\.4s/ { v[t]++ } \
	     t && /\tfmadd\ts[0-9]/ { s[t]++ } \
	     t && /\tcmp\tx[0-9]+, #16$$/ { g[t]++ } \
	     END { for (i = 1; i <= n; i++) { t = order[i]; printf "tile %3s: %2d fmla, %d fmadd, %d checks n < 16\n", t, v[t], s[t], g[t] } }' matmul_aarch64.s

clean:
	rm -f tile_sweep test_cache_sim coherence_sweep test_mesi energy_sweep test_energy prefetch_sweep test_prefetch branch_sweep test_bpred interconnect_sweep test_interconnect int8_sweep test_int8 tlb_sweep test_tlb matmul_aarch64.s

.PHONY: all test results asm clean
