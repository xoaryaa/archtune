CXX ?= c++
CXXFLAGS = -O2 -std=c++17 -Wall -Wextra

HEADERS = smem_banks.hpp ../cuda/smem_layout.hpp

all: bank_conflicts global_traffic roofline

bank_conflicts: bank_conflicts.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ $<

test_smem_banks: test_smem_banks.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ $<

global_traffic: global_traffic.cpp coalescing.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

test_coalescing: test_coalescing.cpp coalescing.hpp
	$(CXX) $(CXXFLAGS) -o $@ $<

roofline: roofline.cpp roofline.hpp coalescing.hpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ $<

test_roofline: test_roofline.cpp roofline.hpp coalescing.hpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ $<

# Unit tests, then the comparisons with every simulator log.
test: test_smem_banks bank_conflicts test_coalescing global_traffic test_roofline
	./test_smem_banks
	./bank_conflicts ../cuda/sim/out > /dev/null
	./test_coalescing
	./global_traffic ../cuda/sim/out > /dev/null
	./test_roofline

# Regenerate the tables quoted in the README. The second one needs nvcc.
results: bank_conflicts global_traffic roofline
	mkdir -p results
	./bank_conflicts ../cuda/sim/out > results/bank_conflicts.txt
	./global_traffic ../cuda/sim/out > results/global_traffic.txt
	./roofline ../cuda/results/t4 > results/roofline_t4.txt

sass: lds_width.py ../cuda/matmul_gpu.cu ../cuda/smem_layout.hpp
	mkdir -p results
	python3 lds_width.py sm_75 > results/lds_width_sm75.txt

# Registers per thread, which roofline.hpp uses for occupancy. Needs nvcc.
regs: ../cuda/matmul_gpu.cu ../cuda/smem_layout.hpp
	mkdir -p results
	nvcc -O3 -std=c++17 -arch=sm_75 -cubin -Xptxas -v -o /dev/null ../cuda/matmul_gpu.cu 2>&1 \
		| grep -E "Compiling entry|registers" | paste - - \
		| sed -E "s/.*function '([^']+)'.*Used ([0-9]+) registers.*/\2 \1/" \
		| c++filt > results/regs_sm75.txt

clean:
	rm -f bank_conflicts test_smem_banks global_traffic test_coalescing roofline test_roofline

.PHONY: all test results sass regs clean
