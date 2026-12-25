CXX ?= c++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra

all: tile_sweep coherence_sweep energy_sweep prefetch_sweep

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

test: test_cache_sim test_mesi test_energy test_prefetch
	./test_cache_sim
	./test_mesi
	./test_energy
	./test_prefetch

# Regenerate the tables quoted in the README. The element-by-element
# coherence run takes a few minutes.
results: tile_sweep coherence_sweep energy_sweep prefetch_sweep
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

clean:
	rm -f tile_sweep test_cache_sim coherence_sweep test_mesi energy_sweep test_energy prefetch_sweep test_prefetch

.PHONY: all test results clean
