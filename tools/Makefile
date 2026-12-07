CXXFLAGS ?= -O2 -Wall -Wextra
BUILD_DIR ?= build
MODEL ?= ../Platform/sw/models/bert_medium_int8.tflite
TFLM := ../tflite-micro
PROJECT := ../Platform/sw/project

.DEFAULT_GOAL := check
.PHONY: check model-ops

check: $(BUILD_DIR)/gemm_reference_check
	"$<"

model-ops: $(BUILD_DIR)/inspect_model_ops
	@"$<" "$(MODEL)"

$(BUILD_DIR):
	mkdir -p "$@"

$(BUILD_DIR)/gemm_reference_check: gemm_reference_check.cc $(PROJECT)/gemm_reference.cc $(PROJECT)/gemm_reference.h | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++11 -I$(PROJECT) $(filter %.cc,$^) -o "$@"

$(BUILD_DIR)/inspect_model_ops: inspect_model_ops.cc $(TFLM)/tensorflow/lite/schema/schema_generated.h | $(BUILD_DIR)
	@$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++11 -I$(TFLM) -isystem $(TFLM)/third_party/flatbuffers/include $< -o "$@"
