# RTL tests. Run: make -C Platform/hw/tb
#   tb_npu_ctrl, tb_npu_load, tb_npu_gemm  Icarus Verilog unit tests
#   tb_npu_requant                         the mode 1 requant pipeline, element
#                                          by element against the emulator
#                                          (tools/requant_vectors)
#   tb_npu_vectors                         the real driver's instruction trace,
#                                          checked bit-exactly against the
#                                          software emulator (tools/npu_vectors)
# tb_npu_vectors runs on Verilator (about 100x faster here). Without
# Verilator it falls back to Icarus on the --quick vector subset.
SRCS := ../srcs/NPU.v $(filter-out ../srcs/NPU.v,$(wildcard ../srcs/npu_*.v))
MODELS := $(filter-out tb_%.v,$(wildcard *.v))
BUILD ?= build
TESTS := tb_npu_ctrl tb_npu_load tb_npu_gemm
TOOLS := ../../../tools
VEC := $(BUILD)/vectors
GEN := $(TOOLS)/build/npu_vectors
VERILATOR ?= $(shell command -v verilator 2>/dev/null)

.PHONY: all clean vectors FORCE
all: $(TESTS:%=$(BUILD)/%.log) $(BUILD)/tb_npu_requant.log $(BUILD)/tb_npu_vectors.log

$(BUILD)/%.vvp: %.v $(SRCS) | $(BUILD)
	iverilog -g2012 -o $@ $< $(SRCS) $(MODELS)

$(BUILD)/%.log: $(BUILD)/%.vvp
	vvp -n $< | tee $@
	@grep -q ": PASS" $@

# ---- requant pipeline ----
RQGEN := $(TOOLS)/build/requant_vectors
$(RQGEN): FORCE
	$(MAKE) -s -C $(TOOLS) build/requant_vectors

$(BUILD)/requant_vectors.txt: $(RQGEN) | $(BUILD)
	$(RQGEN) $@ 300000

$(BUILD)/tb_npu_requant.log: tb_npu_requant.v ../srcs/npu_requant.v $(BUILD)/requant_vectors.txt
	iverilog -g2012 -o $(BUILD)/tb_npu_requant.vvp tb_npu_requant.v ../srcs/npu_requant.v
	vvp -n $(BUILD)/tb_npu_requant.vvp +vec=$(BUILD)/requant_vectors.txt | tee $@
	@grep -q ": PASS" $@

# ---- emulator-generated vectors ----
$(GEN): FORCE
	$(MAKE) -s -C $(TOOLS) build/npu_vectors

ifeq ($(VERILATOR),)
VEC_ARGS := --quick
else
VEC_ARGS :=
endif

$(VEC)/vec_ops.hex: $(GEN) | $(BUILD)
	mkdir -p $(VEC)
	$(GEN) $(VEC) $(VEC_ARGS)

vectors: $(VEC)/vec_ops.hex

ifeq ($(VERILATOR),)
$(BUILD)/tb_npu_vectors.log: tb_npu_vectors.v $(SRCS) $(MODELS) $(VEC)/vec_ops.hex
	iverilog -g2012 -I$(VEC) -o $(BUILD)/tb_npu_vectors.vvp tb_npu_vectors.v $(SRCS) $(MODELS)
	vvp -n $(BUILD)/tb_npu_vectors.vvp +vecdir=$(VEC) | tee $@
	@grep -q ": PASS" $@
else
$(BUILD)/vtb/Vtb_npu_vectors: tb_npu_vectors.v $(SRCS) $(MODELS) $(VEC)/vec_ops.hex
	$(VERILATOR) --binary --timing -O3 -j 0 -Wno-fatal -Wno-lint -Wno-style -Wno-TIMESCALEMOD \
		-I$(VEC) -Mdir $(BUILD)/vtb --top-module tb_npu_vectors \
		tb_npu_vectors.v $(SRCS) $(MODELS) > $(BUILD)/vtb.log 2>&1 || (cat $(BUILD)/vtb.log; false)

$(BUILD)/tb_npu_vectors.log: $(BUILD)/vtb/Vtb_npu_vectors
	$< +vecdir=$(VEC) | tee $@
	@grep -q ": PASS" $@
endif

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
