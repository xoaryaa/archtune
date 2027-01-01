VERILATOR ?= verilator
PYTHON ?= python3
SEED ?= 1

# The design has to pass every lint check, the testbench doesn't.
# Flops start out random, so a missing reset shows up.
VFLAGS = --binary --timing -Wno-lint -Wno-style --x-initial unique
RUN = +verilator+seed+$(SEED) +verilator+rand+reset+2

all: test

lint:
	$(VERILATOR) --lint-only -Wall mac.sv
	$(VERILATOR) --lint-only -Wall --top-module systolic systolic.sv mac.sv
	$(VERILATOR) --lint-only -Wall dm_cache.sv

build/w%/Vmac_tb: mac.sv tb/mac_tb.sv
	mkdir -p build
	$(VERILATOR) $(VFLAGS) --top-module mac_tb -GACC_W=$* --Mdir build/w$* tb/mac_tb.sv mac.sv > /dev/null

# The golden model is C++, called from the testbench through DPI.
build/sys%/Vsystolic_tb: systolic.sv mac.sv tb/systolic_tb.sv tb/systolic_ref.cpp
	mkdir -p build
	$(VERILATOR) $(VFLAGS) --top-module systolic_tb -GACC_W=$* --Mdir build/sys$* \
		tb/systolic_tb.sv systolic.sv mac.sv $(CURDIR)/tb/systolic_ref.cpp > /dev/null

# The reference is cpu_model/cache_sim.hpp, also through DPI.
build/cache/Vdm_cache_tb: dm_cache.sv tb/dm_cache_tb.sv tb/dm_cache_ref.cpp ../cpu_model/cache_sim.hpp
	mkdir -p build
	$(VERILATOR) $(VFLAGS) --top-module dm_cache_tb --Mdir build/cache \
		tb/dm_cache_tb.sv dm_cache.sv $(CURDIR)/tb/dm_cache_ref.cpp > /dev/null

# 32 bits is the real design. 28 is the smallest that is always right for
# k = 4096, and 20 makes the sums wrap often.
test: lint build/w32/Vmac_tb build/w28/Vmac_tb build/w20/Vmac_tb \
      build/sys32/Vsystolic_tb build/sys28/Vsystolic_tb build/sys20/Vsystolic_tb \
      build/cache/Vdm_cache_tb
	./build/w32/Vmac_tb $(RUN)
	./build/w28/Vmac_tb $(RUN)
	./build/w20/Vmac_tb $(RUN)
	./build/sys32/Vsystolic_tb $(RUN)
	./build/sys28/Vsystolic_tb $(RUN)
	./build/sys20/Vsystolic_tb $(RUN)
	./build/cache/Vdm_cache_tb $(RUN)

# Put known bugs into a design and count how many runs notice.
mutants:
	$(PYTHON) mutants.py mac
	$(PYTHON) mutants.py systolic
	$(PYTHON) mutants.py cache

results: test
	mkdir -p results
	$(PYTHON) mutants.py mac > results/mac_mutants.txt
	$(PYTHON) mutants.py systolic > results/systolic_mutants.txt
	$(PYTHON) mutants.py cache > results/cache_mutants.txt
	./build/w32/Vmac_tb $(RUN) | grep -v '^- ' > results/mac_w32.txt
	./build/sys32/Vsystolic_tb $(RUN) | grep -v '^- ' > results/systolic_w32.txt
	./build/cache/Vdm_cache_tb $(RUN) | grep -v '^- ' > results/dm_cache.txt

clean:
	rm -rf build

.PHONY: all lint test mutants results clean
