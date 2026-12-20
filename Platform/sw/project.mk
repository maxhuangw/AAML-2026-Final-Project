# Build settings for grading: BERT-Medium model, bert_stream_fe profile.
# Tracked with `git add -f` (the template's .gitignore excludes project.mk),
# so a fresh clone builds with `make prog && make run` as is.

MODEL_DIR := models
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000

TARGET_PREFIX := riscv64-unknown-elf
USE_SOFTWARE_CFU := 0
