# Final Project: BERT-Medium Accelerator

這個 repo 以 AAML 2026 官方模板為基礎，在 Arty A7 上用共用 GEMM 加速 BERT-Medium 的兩個 INT8 算子。硬體端負責 NPU、AXI 資料搬移與 cache coherence。軟體端負責 TFLM 接線、packing、量化與量測。課程的建置、燒錄及選單入口都在 [Platform](Platform/)。

## 開始開發

- [兩人分工、時程與驗收（PDF）](docs/project-plan.pdf)
- [GEMM 介面與整合順序](docs/gemm-interface.md)
- [**最後衝刺方向與分工（12/19–12/24）**](docs/direction.md)
- [NPU 指令與資料格式（軟硬體合約）](docs/npu-isa.md)
- [預設模型的算子與量化參數](docs/model-operators.tsv)

從 repo 根目錄執行下列指令。主機工具使用模板內附的 FlatBuffers 和 TFLite schema，只需標準 C++ 編譯器。

```sh
make -C tools check
make -s -C tools model-ops
```

第一次建置韌體時，將範例設定複製成自己的 `Platform/sw/project.mk`。範例會選擇預設 BERT 模型、現有的 `bert_stream_fe` profile 和 8,000,000-byte tensor arena。請先將課程提供的 RISC-V toolchain 放入 PATH。

```sh
cp Platform/sw/project.mk.example Platform/sw/project.mk
make -C Platform sw_build
```

有 Vivado 和 Arty A7 時，依課程流程執行 `make -C Platform prog`、`make -C Platform run`，再從主選單選 `t` 進行模型驗證。助教會帶入預設模型設定。若團隊之後加入評測必需的自訂編譯設定，再以 `git add -f Platform/sw/project.mk` 將設定納入 repo。

## 實作入口

- 硬體從 [NPU.v](Platform/hw/srcs/NPU.v) 開始。先用 [GEMM 介面](docs/gemm-interface.md) 的小矩陣驗證正負值、尾塊與整個 K 的累加。
- 軟體的 CPU 參考在 [gemm_reference.h](Platform/sw/project/gemm_reference.h) 與 [gemm_reference.cc](Platform/sw/project/gemm_reference.cc)。FC、BMM 的 INT8 路徑共用 [NPU driver](Platform/sw/project/npu_gemm.cc)。Driver 依 v1 合約處理 packing、cache 維護和 INT32 累加，CPU 沿用 TFLM 的 bias 與 requantization。
- TFLM 的實作補丁放在 [Platform/sw/tflm_patches](Platform/sw/tflm_patches/)。每次整合要驗證真正執行的 INT8 dispatch 和原 runner 的輸出。

[官方專案規格](https://nycu-caslab.github.io/AAML2026/project/final_project.html)

## Additional Comment

目前採用官方預設 BERT 模型。開發軟體時可用以下指令建置 emulator 版，與硬體版使用不同的建置目錄。

```sh
make -C Platform/sw PROJECT_CONFIG=project.mk.example USE_SOFTWARE_CFU=1 BUILD_DIR="$PWD/Platform/build/sw-emulator"
```

硬體版用 `USE_SOFTWARE_CFU=0`，需要支援 v1 GEMM 指令的 NPU。遇到不支援的尺寸或 NPU 回傳錯誤時，kernel 會重新用原本的 TFLM 參考實作計算。

## Result

TinyRISC-V SoC Platform
=======================
 l: Lab menu
 t: TFLM inference, verification, and cycles
 p: Performance counter tests
 i: System info
main> t

Running TFLM inference, verification, and cycles

=== TFLM Functional Verification ===
Model: bert_medium_int8.tflite (42311176 bytes)
Tensor arena: 8000000 bytes
Profile: bert_medium_classifier
Input profile: public text fixtures
Output profile: golden outputs check, tolerance=0.000100
Samples: 5

========== Running Test Case 0 ==========
Loading attention mask for public_test_0...
Loading input IDs for public_test_0...
Running inference...
Inference complete.
Output type: 1
Output bytes: 8
33Output[0]: Actual=0.0, Golden=0.0 [PASS]
00Output[1]: Actual=0., Golden=0. [PASS]
[Status] public_test_0: ALL OUTPUTS PASS.

Cycles: 3499654237
Time (65000000 Hz): 53840 ms

========== Running Test Case 1 ==========
Loading attention mask for public_test_1...
Loading input IDs for public_test_1...
Running inference...
Inference complete.
Output type: 1
Output bytes: 8
55Output[0]: Actual=0., Golden=0. [PASS]
22Output[1]: Actual=0., Golden=0. [PASS]
[Status] public_test_1: ALL OUTPUTS PASS.

Cycles: 3500576829
Time (65000000 Hz): 53855 ms

========== Running Test Case 2 ==========
Loading attention mask for public_test_2...
Loading input IDs for public_test_2...
Running inference...
Inference complete.
Output type: 1
Output bytes: 8
43Output[0]: Actual=0.0, Golden=0.0 [PASS]
22Output[1]: Actual=0.0, Golden=0.0 [PASS]
[Status] public_test_2: ALL OUTPUTS PASS.

Cycles: 3499191848
Time (65000000 Hz): 53833 ms

========== Running Test Case 3 ==========
Loading attention mask for public_test_3...
Loading input IDs for public_test_3...
Running inference...
Inference complete.
Output type: 1
Output bytes: 8
99Output[0]: Actual=0.0, Golden=0.0 [PASS]
88Output[1]: Actual=0., Golden=0. [PASS]
[Status] public_test_3: ALL OUTPUTS PASS.

Cycles: 3496943206
Time (65000000 Hz): 53799 ms

========== Running Test Case 4 ==========
Loading attention mask for public_test_4...
Loading input IDs for public_test_4...
Running inference...
Inference complete.
Output type: 1
Output bytes: 8
11Output[0]: Actual=0.0, Golden=0.0 [PASS]
22Output[1]: Actual=0., Golden=0. [PASS]
[Status] public_test_4: ALL OUTPUTS PASS.

Cycles: 3489465007
Time (65000000 Hz): 53684 ms

========== Summary ==========
Total PASS: 5
Total FAIL: 0

Total for 5 samples:
Cycles: 17485831127
Time (65000000 Hz): 269012 ms
