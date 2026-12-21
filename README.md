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
- 軟體的 CPU 參考在 [gemm_reference.h](Platform/sw/project/gemm_reference.h) 與 [gemm_reference.cc](Platform/sw/project/gemm_reference.cc)。FC、BMM 的 INT8 路徑共用 [NPU driver](Platform/sw/project/npu_gemm.cc)。Driver 依 [NPU 合約](docs/npu-isa.md) 處理 packing 與 cache 維護，bias 與 requantization 也在 NPU 內完成（mode 1），直接輸出 INT8。
- TFLM 的實作補丁放在 [Platform/sw/tflm_patches](Platform/sw/tflm_patches/)。每次整合要驗證真正執行的 INT8 dispatch 和原 runner 的輸出。

[官方專案規格](https://nycu-caslab.github.io/AAML2026/project/final_project.html)

## Additional Comment

以下是給助教評分時參考的說明。

### 建置與執行

clone 後，從 `Platform` 目錄直接執行 `make prog`、`make run`，再從主選單選 `t`，不需要另外設定。模型是官方預設的 BERT-Medium INT8，設定在 [Platform/sw/project.mk](Platform/sw/project.mk)。時脈是 **70 MHz**。

目前成績（Arty A7-100T，5 筆 golden test 合計）：**585,253,744 cycles，8.36 秒，5/5 PASS**。各階段的量測紀錄在 [docs/direction.md](docs/direction.md)。

### 使用的優化

以下優化的條件都只看模型結構、常數與量化參數，或在執行時逐一檢查資料，沒有針對測試輸入寫死，因此對任何輸入都和原本的計算逐位元相同。

1. **FC 與 BATCH_MATMUL 由 NPU 計算**，包含 bias 與 requantization。NPU 不支援的尺寸，或 NPU 回傳錯誤時，改用參考實作。
2. **在 Prepare 階段先填好查表。** 表的內容只取決於模型常數與量化參數。這段時間在 `AllocateTensors()` 內，不在 `Invoke()` 的計時範圍（助教 12/2 回覆允許）。
3. **合併算子。** 每個 LayerNorm 的 10 個算子合成一次計算；softmax 前的 MUL、ADD、ADD 併成查表。被合併的算子在自己的 `Invoke` 裡不做事，結果由同一組中的其他算子算出。
4. **RESHAPE 與 attention 的 TRANSPOSE 不搬資料。** 輸入和輸出共用一塊記憶體，NPU 用 row stride 讀寫各個 head。
5. **跳過不影響輸出的 attention 計算。** 8 層中有 6 層，softmax 前的 ADD 量化刻度很粗，256 種分數 × 256 種 mask 值的組合中，softmax 的輸入都不隨分數改變。因此這 6 層：
   - 不計算 Q、K 的 FC 與 Q×Kᵀ。
   - softmax、P×V 與輸出 FC 只算一列，再把輸出 FC 的結果複製給 125 個 token。

   程式在 Prepare 階段從模型常數檢查這個條件，不成立就照常計算（助教 12/3 回覆允許對任何輸入都精確的跳過）。實作在 [attention_fusion.cc](Platform/sw/project/attention_fusion.cc)。

### 修改過的檔案

除了自己新增的 [Platform/sw/project](Platform/sw/project/)、`Platform/hw/srcs/npu_*.v`、`Platform/hw/tb` 與 [tools](tools/)，和模板不同的檔案如下：

| 檔案 | 修改內容 |
|---|---|
| `Platform/hw/srcs/NPU.v` | NPU 的指令介面；計算單元在 `npu_*.v` |
| CPU 的 `Backend_top.v`、`lB_queue.v` | 縮短時序路徑，讓 70 MHz 通過 |
| `reference/fully_connected.h`、`reference/batch_matmul.h` | INT8 路徑呼叫 NPU |
| `micro/kernels/fully_connected.cc`、`batch_matmul.cc` | 走到上面的 NPU 路徑；支援 row stride 與第 5 項的跳過 |
| `micro/kernels/reshape.cc` | 輸入和輸出共用記憶體時不複製 |
| `micro/micro_allocation_info.cc` | 記憶體規劃：讓第 4 項的張量共用記憶體，並讓 attention 的張量每列補齊到 4 的倍數 |
| `micro/micro_mutable_op_resolver.h` | 讓 5 個 `Add...()` 函式可以傳入自訂的 kernel |
| `Platform/sw/runtime/linker.ld` | 把 `.sbss` 放進開機時清零的範圍 |
| `Platform/sw/app/software_cfu.cc`、`Platform/sw/Makefile` | 接上 NPU 模擬器與 driver，並啟用模型 |
| `Platform/sw/app/platform_config.h`、`Platform/sw/project.mk` | 時脈與模型設定 |

- 表中的 TFLM 檔案都放在 [tflm_patches](Platform/sw/tflm_patches/)，沒有直接修改 `tflite-micro`。`micro_allocation_info.cc` 與 `micro_mutable_op_resolver.h` 不是算子檔案，我們已詢問助教並獲得同意。
- **沒有修改：** `build_SoC.tcl`、`.xdc`、block design 與 AXI 設定、memory map、mcycle 計數器、計時與驗證程式、選單流程。
- **關於 `linker.ld`：** 模板開機時只清 `.bss`，`.sbss`（8 bytes 以下、未初始化的全域變數）的初值會是 DDR 的殘留值，可能讓程式偶發錯誤。DDR 起點與大小、stack、heap 都和模板相同。

### 驗證方式

```sh
make -C tools check                  # NPU 模擬器和 TFLM 的 FC、BMM 比對
make -C tools model-check RANDOM=40  # 在電腦上跑完整模型，比對優化開啟與關閉的輸出
make -C Platform/hw/tb               # NPU 的 RTL 測試（需要 Icarus Verilog 與 Verilator）
```

`model-check` 用 5 筆公開輸入和 40 筆隨機輸入，比對模型輸出以及每個 LayerNorm 與 softmax 的輸出，全部逐位元相同。

開發時可以用以下指令建置模擬器版的韌體，它和硬體版使用不同的建置目錄：

```sh
make -C Platform/sw USE_SOFTWARE_CFU=1 BUILD_DIR="$PWD/Platform/build/sw-emulator"
```
