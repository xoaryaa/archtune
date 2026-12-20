CXX ?= c++
CXXFLAGS = -O2 -std=c++17 -Wall -Wextra

HEADERS = smem_banks.hpp ../cuda/smem_layout.hpp

all: bank_conflicts

bank_conflicts: bank_conflicts.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ $<

test_smem_banks: test_smem_banks.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ $<

# Unit tests, then the comparison with every simulator log.
test: test_smem_banks bank_conflicts
	./test_smem_banks
	./bank_conflicts ../cuda/sim/out > /dev/null

# Regenerate the tables quoted in the README. The second one needs nvcc.
results: bank_conflicts
	mkdir -p results
	./bank_conflicts ../cuda/sim/out > results/bank_conflicts.txt

sass: lds_width.py ../cuda/matmul_gpu.cu ../cuda/smem_layout.hpp
	mkdir -p results
	python3 lds_width.py sm_75 > results/lds_width_sm75.txt

clean:
	rm -f bank_conflicts test_smem_banks

.PHONY: all test results sass clean
