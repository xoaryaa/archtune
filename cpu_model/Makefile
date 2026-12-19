CXX ?= c++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra

all: tile_sweep

tile_sweep: tile_sweep.cpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_cache_sim: test_cache_sim.cpp matmul_trace.hpp cache_sim.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test: test_cache_sim
	./test_cache_sim

# Regenerate the tables quoted in the README.
results: tile_sweep
	mkdir -p results
	./tile_sweep 512 512 > results/m4_n512_ld512.txt
	./tile_sweep 512 544 > results/m4_n512_ld544.txt

clean:
	rm -f tile_sweep test_cache_sim

.PHONY: all test results clean
