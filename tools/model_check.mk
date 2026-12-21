# Host build of the full model for model_check (see model_check.cc).
# Invoked by `make model-check` after Platform/sw `prepare-src` has copied
# TFLM plus tflm_patches into $(SRC).
SRC ?= build/model_check/src
OBJ := $(dir $(SRC))obj
SW := ../Platform/sw
CXX ?= g++
CXXFLAGS := -O2 -std=c++17 -w -DCFU_SOFTWARE_DEFINED \
            -I$(SW) -I$(SW)/app -I$(SW)/project -I$(SRC) \
            -I$(SRC)/third_party/flatbuffers/include \
            -I$(SRC)/third_party/gemmlowp -I$(SRC)/third_party/ruy

# Same filter as Platform/sw/Makefile, applied to paths relative to $(SRC)
# (this directory itself lives under tools/).
TFLM_REL := $(shell cd $(SRC) 2>/dev/null && find . -name "*.cc" -o -name "*.c" | \
              grep -vE "_test.cc|_benchmark.cc|arc_mli|ethosu|/tools/|/examples/|fft2d|debug_log.cc")
TFLM_SRCS := $(patsubst ./%,$(SRC)/%,$(TFLM_REL)) $(SRC)/third_party/fft2d/fft4g.c
TFLM_OBJS := $(patsubst $(SRC)/%,$(OBJ)/tflm/%.o,$(TFLM_SRCS))

APP_SRCS := $(SW)/app/model_io.cc $(SW)/app/software_cfu.cc \
            $(SW)/project/tflm_ops.cc $(SW)/project/layernorm_fusion.cc \
            $(SW)/project/attention_fusion.cc $(SW)/project/add_table.cc $(SW)/project/transpose_fast.cc $(SW)/project/transpose_view.cc $(SW)/project/npu_gemm.cc \
            $(SW)/project/npu_emulator.cc $(SW)/project/gemm_reference.cc \
            $(SW)/models/bert_stream_fe_profile.cc model_check.cc
APP_OBJS := $(patsubst %.cc,$(OBJ)/app/%.o,$(notdir $(APP_SRCS)))
vpath %.cc $(SW)/app $(SW)/project $(SW)/models .

$(dir $(SRC))model_check: $(TFLM_OBJS) $(APP_OBJS)
	$(CXX) -o $@ $^

$(OBJ)/tflm/%.cc.o: $(SRC)/%.cc
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ)/tflm/%.c.o: $(SRC)/%.c
	@mkdir -p $(dir $@)
	@$(CC) -O2 -w -I$(SRC) -c $< -o $@

$(OBJ)/app/%.o: %.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@
