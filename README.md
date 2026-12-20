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

repo 已附 [Platform/sw/project.mk](Platform/sw/project.mk)（以 `git add -f` 加入，因為模板的 `.gitignore` 排除這個檔案）。它選擇預設 BERT 模型、`bert_stream_fe` profile 和 8,000,000-byte tensor arena，所以 clone 後不需要再複製設定。請先將課程提供的 RISC-V toolchain 放入 PATH。`project.mk.example` 是模板原版，保留不動。

```sh
make -C Platform sw_build
```

有 Vivado 和 Arty A7 時，依課程流程執行 `make -C Platform prog`、`make -C Platform run`，再從主選單選 `t` 進行模型驗證。

## 實作入口

- 硬體從 [NPU.v](Platform/hw/srcs/NPU.v) 開始。先用 [GEMM 介面](docs/gemm-interface.md) 的小矩陣驗證正負值、尾塊與整個 K 的累加。
- 軟體的 CPU 參考在 [gemm_reference.h](Platform/sw/project/gemm_reference.h) 與 [gemm_reference.cc](Platform/sw/project/gemm_reference.cc)。FC、BMM 的 INT8 路徑共用 [NPU driver](Platform/sw/project/npu_gemm.cc)。Driver 依 v1 合約處理 packing、cache 維護和 INT32 累加，CPU 沿用 TFLM 的 bias 與 requantization。
- TFLM 的實作補丁放在 [Platform/sw/tflm_patches](Platform/sw/tflm_patches/)。每次整合要驗證真正執行的 INT8 dispatch 和原 runner 的輸出。

[官方專案規格](https://nycu-caslab.github.io/AAML2026/project/final_project.html)

## Additional Comment

目前採用官方預設 BERT 模型。建置設定在 repo 內的 `Platform/sw/project.mk`（BERT、`bert_stream_fe`、tensor arena 8,000,000），clone 後直接 `make prog && make run` 即可。開發軟體時可用以下指令建置 emulator 版，與硬體版使用不同的建置目錄。

```sh
make -C Platform/sw USE_SOFTWARE_CFU=1 BUILD_DIR="$PWD/Platform/build/sw-emulator"
```

硬體版用 `USE_SOFTWARE_CFU=0`，需要支援 v1 GEMM 指令的 NPU。遇到不支援的尺寸或 NPU 回傳錯誤時，kernel 會重新用原本的 TFLM 參考實作計算。

**對模板 linker script 的修正**：[Platform/sw/runtime/linker.ld](Platform/sw/runtime/linker.ld) 把 `.sbss`（≤ 8 bytes 的未初始化全域變數）放進 `.bss`，讓 crt0 開機時一起清成 0。模板原本只清 `.bss`，`.sbss` 裡的變數初值會是 DDR 中上一個程式的殘留值。記憶體配置不變：DDR 起點與大小、stack、heap 都和模板相同。
