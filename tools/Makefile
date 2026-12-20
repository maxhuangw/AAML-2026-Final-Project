CXXFLAGS ?= -O2 -Wall -Wextra
BUILD_DIR ?= build
MODEL ?= ../Platform/sw/models/bert_medium_int8.tflite
TFLM := ../tflite-micro
PROJECT := ../Platform/sw/project

.DEFAULT_GOAL := check
.PHONY: check model-ops vectors requant-vectors model-check

APP := ../Platform/sw/app

check: $(BUILD_DIR)/gemm_reference_check $(BUILD_DIR)/npu_emulator_check
	"$(BUILD_DIR)/gemm_reference_check"
	"$(BUILD_DIR)/npu_emulator_check"

model-ops: $(BUILD_DIR)/inspect_model_ops
	@"$<" "$(MODEL)"

$(BUILD_DIR):
	mkdir -p "$@"

$(BUILD_DIR)/gemm_reference_check: gemm_reference_check.cc $(PROJECT)/gemm_reference.cc $(PROJECT)/gemm_reference.h | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++11 -I$(PROJECT) $(filter %.cc,$^) -o "$@"

$(BUILD_DIR)/inspect_model_ops: inspect_model_ops.cc $(TFLM)/tensorflow/lite/schema/schema_generated.h | $(BUILD_DIR)
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++11 -I$(TFLM) -isystem $(TFLM)/third_party/flatbuffers/include $< -o "$@"

$(BUILD_DIR)/npu_emulator_check: npu_emulator_check.cc $(PROJECT)/npu_emulator.cc $(PROJECT)/npu_emulator.h $(PROJECT)/npu_isa.h $(PROJECT)/npu_gemm.cc $(PROJECT)/npu_gemm.h $(PROJECT)/gemm_reference.cc $(APP)/software_cfu.cc | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -I$(PROJECT) -I$(APP) -isystem $(TFLM) -isystem $(TFLM)/third_party/gemmlowp -isystem $(TFLM)/third_party/flatbuffers/include $(filter %.cc,$^) -o "$@"

# RTL test vectors: the real driver (npu_gemm.cc) run on the emulator.
# Used by Platform/hw/tb (tb_npu_vectors).
vectors: $(BUILD_DIR)/npu_vectors

$(BUILD_DIR)/npu_vectors: npu_vectors.cc $(PROJECT)/npu_emulator.cc $(PROJECT)/npu_emulator.h $(PROJECT)/npu_isa.h $(PROJECT)/npu_gemm.cc $(PROJECT)/npu_gemm.h | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -I$(PROJECT) -I$(APP) -isystem $(TFLM) -isystem $(TFLM)/third_party/gemmlowp -isystem $(TFLM)/third_party/flatbuffers/include $(filter %.cc,$^) -o "$@"

# Requant pipeline vectors (npu_requant.v), from the emulator's integer steps.
requant-vectors: $(BUILD_DIR)/requant_vectors

$(BUILD_DIR)/requant_vectors: requant_vectors.cc $(PROJECT)/npu_emulator.cc $(PROJECT)/npu_emulator.h | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -I$(PROJECT) $(filter %.cc,$^) -o "$@"

# Full model on the host: original TFLM kernels vs the fused paths
# (layernorm_fusion, attention_fusion), compared byte for byte.
#   make model-check                 public inputs only
#   make model-check RANDOM=60       plus 60 random inputs
RANDOM ?= 0
MODEL_CHECK_DIR := $(abspath $(BUILD_DIR))/model_check

model-check:
	$(MAKE) -C ../Platform/sw prepare-src BUILD_DIR="$(MODEL_CHECK_DIR)"
	$(MAKE) -f model_check.mk SRC="$(MODEL_CHECK_DIR)/src" -j$$(nproc)
	"$(MODEL_CHECK_DIR)/model_check" "$(MODEL)" $(RANDOM)
