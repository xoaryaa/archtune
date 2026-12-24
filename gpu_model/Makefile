CXX ?= c++
CXXFLAGS = -O2 -std=c++17 -Wall -Wextra

HEADERS = smem_banks.hpp ../cuda/smem_layout.hpp

all: bank_conflicts global_traffic

bank_conflicts: bank_conflicts.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ $<

test_smem_banks: test_smem_banks.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ $<

global_traffic: global_traffic.cpp coalescing.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_coalescing: test_coalescing.cpp coalescing.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# Unit tests, then the comparisons with every simulator log.
test: test_smem_banks bank_conflicts test_coalescing global_traffic
	./test_smem_banks
	./bank_conflicts ../cuda/sim/out > /dev/null
	./test_coalescing
	./global_traffic ../cuda/sim/out > /dev/null

# Regenerate the tables quoted in the README. The second one needs nvcc.
results: bank_conflicts global_traffic
	mkdir -p results
	./bank_conflicts ../cuda/sim/out > results/bank_conflicts.txt
	./global_traffic ../cuda/sim/out > results/global_traffic.txt

sass: lds_width.py ../cuda/matmul_gpu.cu ../cuda/smem_layout.hpp
	mkdir -p results
	python3 lds_width.py sm_75 > results/lds_width_sm75.txt

clean:
	rm -f bank_conflicts test_smem_banks global_traffic test_coalescing

.PHONY: all test results sass clean
