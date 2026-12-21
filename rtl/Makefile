VERILATOR ?= verilator
PYTHON ?= python3
SEED ?= 1

# The design has to pass every lint check, the testbench doesn't.
# Flops start out random, so a missing reset shows up.
VFLAGS = --binary --timing -Wno-lint -Wno-style --x-initial unique --top-module mac_tb
RUN = +verilator+seed+$(SEED) +verilator+rand+reset+2

all: test

lint:
	$(VERILATOR) --lint-only -Wall mac.sv

build/w%/Vmac_tb: mac.sv tb/mac_tb.sv
	mkdir -p build
	$(VERILATOR) $(VFLAGS) -GACC_W=$* --Mdir build/w$* tb/mac_tb.sv mac.sv > /dev/null

# 32 bits is the real design. 28 is the smallest that is always right for
# k = 4096, and 20 makes the sums wrap often.
test: lint build/w32/Vmac_tb build/w28/Vmac_tb build/w20/Vmac_tb
	./build/w32/Vmac_tb $(RUN)
	./build/w28/Vmac_tb $(RUN)
	./build/w20/Vmac_tb $(RUN)

# Put known bugs into mac.sv and count how many runs notice.
mutants:
	$(PYTHON) mutants.py

results: test
	mkdir -p results
	$(PYTHON) mutants.py > results/mac_mutants.txt
	./build/w32/Vmac_tb $(RUN) | grep -v '^- ' > results/mac_w32.txt

clean:
	rm -rf build

.PHONY: all lint test mutants results clean
