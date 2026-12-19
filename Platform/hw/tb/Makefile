# RTL unit tests (Icarus Verilog). Run: make -C Platform/hw/tb
SRCS := ../srcs/NPU.v $(filter-out ../srcs/NPU.v,$(wildcard ../srcs/npu_*.v))
BUILD ?= build
TESTS := tb_npu_ctrl tb_npu_load tb_npu_gemm

.PHONY: all clean
all: $(TESTS:%=$(BUILD)/%.log)

$(BUILD)/%.vvp: %.v $(SRCS) | $(BUILD)
	iverilog -g2012 -o $@ $< $(SRCS) $(filter-out tb_%.v,$(wildcard *.v))

$(BUILD)/%.log: $(BUILD)/%.vvp
	vvp -n $< | tee $@
	@grep -q ": PASS" $@

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
