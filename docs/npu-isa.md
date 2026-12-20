# NPU 指令與資料格式（軟硬體合約）

狀態：**草案 v2，2026/12/19（v1 為 12/13），由硬體組員提出，等待軟體組員確認。** v2 以拚延遲排名為目標修訂，改動見第 8 節。 確認後兩邊都照這份實作。任何修改都要先改這份文件。

這份文件取代 [gemm-interface.md](gemm-interface.md) 中「正式 NPU 指令、對齊、packing……由兩人確認後再寫入 driver」那一段。數學定義仍然依照 gemm-interface.md 和 TFLM reference。

## 1. 設計方向（依助教回覆）

- AXI 寬度固定 32-bit，不能改，所以**瓶頸在搬資料，不在算力**。NPU 的目標是每個權重 byte 只讀一次，並在 NPU 內 requant，直接輸出 INT8。這樣寫回的資料量比 INT32 少 4 倍，CPU 也省下 requant 的時間。
- 硬體自行加上 zero-point offset，軟體不需要做 `−zA·ΣB` 這類補償。
- 允許在 Prepare 階段重排權重、預算 requant 表，但要寫進 README。
- 允許自訂模型、kernel fusion、數學等價的跳過。這些由軟體決定，NPU 介面不受影響。
- NPU 和 CPU 用同一個時脈。不能改 `build_SoC.tcl`、`.xdc`、AXI 設定、memory map。
- **要拚排名，mode 1（NPU 內 requant）是主要路徑。** 粗估 CPU 做 requant 需要 2–3 億 cycles，比 NPU 計算本身還多。mode 0 只留給除錯和比對。
- **coherence 不是瓶頸**（每筆推論估計 < 1M cycles），所以用最簡單、最不會出錯的做法，見第 5 節。

## 2. 指令編碼

全部使用 CUSTOM-0（opcode `0x0B`），由 `(funct3, funct7)` 共同決定操作。
`cfu_raw_op(funct3, funct7, rs1, rs2)` 傳入兩個操作數，`rd` 接收回傳值。
下表以外的組合由 NPU 回傳 `BAD_OP`。其中 `0x45`–`0x4F` 保留給未來擴充。
舊版 GEMM 把所有操作編在 `funct7=0x40`。採用下表後，韌體和 bitstream 必須一起更新。

| funct3 | funct7 | 名稱 | rs1 | rs2 | 回傳值 |
|---:|---:|---|---|---|---|
| 0 | `0x05` | Scalar platform test | 測試值 A | 測試值 B | `(A + B + 5) mod 2^32` |
| 1 | `0x40` | `SET_SHAPE` | M | 高 16 bits 為 N，低 16 bits 為 K | 0 |
| 2 | `0x40` | `SET_A` | A 起始位址 | lda（bytes） | 0 |
| 2 | `0x41` | `SET_B` | B 起始位址 | ldb（bytes） | 0 |
| 2 | `0x42` | `SET_C` | C 起始位址 | ldc（bytes） | 0 |
| 3 | `0x40` | `SET_OFFSET` | a_offset（−zA） | b_offset（−zB） | 0，超出 [−128, 128] 時回傳 `BAD_ARG` |
| 4 | `0x40` | `SET_QUANT` | 量化表位址 | `{act_max[31:24], act_min[23:16], flags[15:8], out_zp[7:0]}` | 0 |
| 5 | `0x43` | `START` | mode 0 = 原始 INT32，mode 1 = requantized INT8 | 未使用 | 0 表示已啟動 |
| 5 | `0x44` | `WAIT` | 0 = 阻塞，1 = 查詢，2/3/4 = cycles | 未使用 | 見下方說明 |

- 設定暫存器 reset 後全為 0，之後會**一直保留**到下一次覆寫。例如 BMM 的 8 個 head，每次只要重設 A/B/C 位址再 `START`。
- `START` 送出後，NPU 就在背景工作，CPU 可以先做別的事。用 `WAIT(0)` 等待完成，它會回傳最終狀態。
- `START` 被拒絕時，後續的 `WAIT(0/1)` 會回傳同一個錯誤碼。
- `WAIT(1)` 不會等待：bit31 = 1 表示還在忙；bit31 = 0 時，低位元就是最終狀態。
- `WAIT(2/3/4)` 回傳上一次執行花在**載入、計算、寫回**的 cycles，給 profiling 用。硬體的切法：載入 = 讀 A；計算 = 讀 B 並計算，寫回和計算同時進行，寫回跟不上時 MAC 會停下來，這段也算在計算裡；寫回 = 計算結束後，等最後一批 C 寫完並收到回應的尾段。三者相加約等於 `START` 到完成的總 cycles。
- NPU 忙碌中又收到 `SET_*` 或 `START`，會回傳 `BUSY`，而且不會改變任何設定。

### 錯誤碼

| 值 | 名稱 | 意義 |
|---|---|---|
| 0 | `OK` | 成功 |
| 1 | `BUSY` | NPU 還在執行 |
| 2 | `BAD_SHAPE` | M/N/K 是 0，或超過上限 |
| 3 | `BAD_ALIGN` | 位址或 stride 沒有 4-byte 對齊 |
| 4 | `BAD_OP` | 指令編碼、mode 或 WAIT selector 不支援 |
| 5 | `AXI_ERR` | RRESP 或 BRESP 不是 OKAY；C 的內容要丟棄 |
| 6 | `BAD_ARG` | offset 超出範圍；stride 小於一列的長度；mode 1 的 requant 參數不合法 |

## 3. 資料格式

**A 和 B 都採「K 連續」排列**：每一列就是 K 個連續的 INT8。

| 矩陣 | 邏輯形狀 | 位址 | 型別 |
|---|---|---|---|
| A | [M, K] | `A + m*lda + k` | int8 |
| B | [N, K]（也就是 Bᵀ） | `B + n*ldb + k` | int8 |
| C，mode 0 | [M, N] | `C + m*ldc + 4*n` | int32 |
| C，mode 1 | [M, N] | `C + m*ldc + n` | int8 |

- **對齊**：A、B、C、requant 表的位址，以及 lda、ldb、ldc，都必須是 4 的倍數。K、M、N 不需要是 4 的倍數，硬體會處理尾塊。
- **上限**：1 ≤ M ≤ 128，1 ≤ N ≤ 4096，1 ≤ K ≤ 2048。
- **stride 下限**：lda ≥ K，ldb ≥ K，ldc ≥ N×4（mode 0）或 N（mode 1），否則回傳 `BAD_ARG`。列與列之間的空白 bytes 不會被寫入。
- **範圍不可重疊**：C 不能和 A、B、requant 表重疊。從 `START` 到 `WAIT` 回傳 `OK` 之前，CPU 不能寫入 A/B/表格，也不能讀寫 C。

### 和模型算子的對應

| 算子 | A | B（[N,K]） | 軟體要做的事 |
|---|---|---|---|
| FC | 輸入 [125, K] | 權重 [N, K]，本來就是這個排列 | 不需要轉置。可以在 Prepare 預排權重（之後再討論 tile 順序） |
| BMM Q×Kᵀ（adj_y=1） | Q 的單一 head [125, 64] | K 的單一 head [125, 64] | 不需要轉置。8 個 head 各呼叫一次 |
| BMM P×V（adj_y=0） | P [125, 125] | Vᵀ [64, 125] | P 每列是 125 bytes，**沒有 4-byte 對齊**，要用 stride 128 存放。V 要轉置成 [64,125]，並以 ldb=128 存放。兩者的建議做法見下方 |
| **V 的 FC，直接輸出 Vᵀ** | 權重 Wv [512, 512]，分 4 次，每次 M=128 列 | 輸入 X [125, 512] | 設 `PER_CHANNEL \| PER_ROW`，ldc=128。輸出直接是 Vᵀ [512, 125]（每個 head 是連續的 64 列），**完全不需要 CPU 轉置**。已用主機測試驗證 |

**和 TFLM BMM reference 的對應（已用主機測試驗證）：** `reference_ops::BatchMatMul` 內部的 lhs 存成 [rows,K]，rhs 存成 [cols,K]，輸出存成 [cols,rows]。對應到 NPU 是：
- A = 它的 rhs，B = 它的 lhs
- M = cols，N = rows，ldc = rows
- a_offset = `params.input_offset`，b_offset = `params.weights_offset`

**P 的 stride 128**：建議讓 softmax kernel 直接把輸出寫成每列 128 bytes，就不用另外複製。

## 4. 數學定義（要和 TFLM 逐位元一致）

```
acc[m][n] = Σ_k (A[m][k] + a_offset) * (B[n][k] + b_offset)     // int32
```

- **mode 0**：C = acc。bias、requant、output zp、clamp 都由 CPU 處理，沿用目前的 TFLM 路徑。
- **mode 1**：每個元素依序計算：
  ```
  x = acc + bias[n]
  x = MultiplyByQuantizedMultiplier(x, mult[n], shift[n])   // TFLM 的 double rounding 版本
  x = x + out_zp
  C = clamp(x, act_min, act_max)  → int8
  ```
  這必須和 `tflite-micro/tensorflow/lite/kernels/internal/common.h` 在**沒有定義** `TFLITE_SINGLE_ROUNDING` 時的行為逐位元相同。RTL 請照 `npu_requant_multiply()`（[npu_emulator.cc](../Platform/sw/project/npu_emulator.cc)）的整數步驟實作。

requant 參數限制：mult ≥ 0，shift 在 [−31, 30]，act_min ≤ act_max。模擬器會檢查這些限制並回傳 `BAD_ARG`，好抓出 driver 的錯誤；硬體不一定會檢查。

**requant 表**的每一項有 12 bytes：`{int32 bias, int32 mult, int32 shift}`，shift 沿用 TFLM 慣例（正數代表左移）。
- `flags` 的 bit0 = 1：per-channel，表格有 N 項，用於 FC。
- `flags` 的 bit0 = 0：per-tensor，只讀第 0 項，用於 BMM（bias 填 0）。
- `flags` 的 bit1 = 1（要和 bit0 一起設）：**per-row**，表格有 M 項，第 m 列用第 m 項。用於上面的「V 的 FC 輸出 Vᵀ」：A 是權重，所以 channel 在 M 方向。

表格在 Prepare 階段建好一次就好。

## 5. Cache coherence：留在 CPU，但改用整個 cache 一次寫回

**結論：v2 不把 coherence 搬進 NPU。** CPU 裡已經有現成的硬體可以用：`fence.i` 會讓 D-cache（512 sets × 2 ways，32 KB）用硬體逐一掃描，把所有 dirty line 寫回 DDR（`MEM.v` 的 `dcache_clean_all_o` → `dcache_pro.v` 的 `CL_SCAN` 狀態）。driver 依下列步驟操作：

1. `START` 之前：執行**一次 `fence.i`**。A、B、requant 表、C 裡任何 dirty 的資料都會寫回 DDR，之後 cache 裡只剩 clean line。一次大約 512 cycles 加上實際的 dirty 寫回，不再需要逐條 `cbo_clean`。
2. `START` 到 `WAIT` 回傳之間：CPU **不能讀寫 C**，也不能寫 A、B、表格。其他記憶體可以照常使用，所以 CPU 可以利用這段時間做別的事。
3. `WAIT` 回傳 `OK` 之後：對 C 的範圍逐條 `cbo_invalidate`，丟掉 cache 裡舊的 clean line，然後才可以讀 C。mode 1 輸出 INT8，條數比 INT32 少 4 倍。

**為什麼不搬進 NPU**：
- 估計每筆推論的 coherence 成本 < 1M cycles，而 requant 是 2–3 億，coherence 不是瓶頸。
- Lab 5 的 NpuCoherence 會在 DMA 期間讓 CPU 一直停住，CPU 就沒辦法和 NPU 同時工作，反而更慢。
- 讓 NPU 寫入時自動 invalidate D-cache，需要修改 CPU 的 cache RTL。只剩 5 天，風險太高。

**上板前要先驗證**：寫一個小測試，CPU 寫入 A → `fence.i` → NPU 讀取，確認 NPU 讀到的是新資料。另外要確認工具鏈能組譯 `fence.i`（rv32im 加上 GCC 10 應該可以）。

## 6. 時程與分工

| 日期 | 硬體 | 軟體 |
|---|---|---|
| 12/20 | NPU.v mode 0 通過模擬並上板，一個 FC 比對正確 | driver（`fence.i` + START/WAIT + invalidate C）；FC、BMM 都接上 NPU，先在模擬器上通過 golden |
| 12/21 | **mode 1（requant）**、per-row flag；通過模擬並上板 | 改用 mode 1：Prepare 建 requant 表；V 的 FC 直接輸出 Vᵀ；softmax 輸出 stride 128 |
| 12/22 | 五筆 golden 通過、timing 通過 → **打 tag 凍結** | 量測 Invoke() 和各算子的 cycles，找出 CPU 端剩下的瓶頸 |
| 12/23 | 時序有餘裕才拉高時脈（5 MHz 一步） | [CLS] 跳過等優化，每項都要重跑 golden；乾淨 checkout 重跑 |

mode 1 在 12/22 前不穩定的話，就用 mode 0 的版本交件。mode 0 已經足夠通過 BASIC。

**軟體模擬器（已完成）**：
- 指令常數在 [npu_isa.h](../Platform/sw/project/npu_isa.h)，driver 請 include 這個檔案，不要自己再定義一份。
- 模擬器在 [npu_emulator.cc](../Platform/sw/project/npu_emulator.cc)。`software_cfu_raw()` 將 NPU 指令群組的 funct3 與 funct7 一起交給它解碼。
- 在 `project.mk` 設定 `USE_SOFTWARE_CFU := 1`，driver 就會跑在模擬器上；改回 0 就會用真的 NPU，driver 不需要修改。
- 模擬器沒有 cycle 模型：`START` 當下就算完，`WAIT(2/3/4)` 回傳 0。
- `make -C tools check` 會用 TFLM 自己的 `FullyConnectedPerChannel`、`BatchMatMul`、`MultiplyByQuantizedMultiplier` 當 golden 驗證模擬器，CI 每次 push 都會跑。

建議的 driver 介面，由軟體組員決定最後版本：

```c
int npu_gemm_start(const NpuGemmDesc* d);  // 送出 SET_* 和 START，回傳錯誤碼
int npu_gemm_wait(void);                    // 送出 WAIT(0)，並對 C 做 cbo_invalidate
// npu_gemm_start() 開頭先執行 fence.i
```

## 7. 待軟體組員確認

1. P×V 的 repack（P 改成 stride 128、V 轉置）放在 BMM kernel 裡做，可以嗎？還是希望 v1 就由硬體支援未對齊？
2. 模型的 FC 權重 scale 是 per-channel（512 或 2048 個）。請確認模板實際走的是 per-channel 的 multiplier/shift，requant 表才會對。
3. mode 1 的公式是否和 FC、BMM 兩條 TFLM 路徑完全相同（包括 bias 型別和 clamp 範圍）？
4. 你希望 driver 用同步介面，還是 start/wait 分開？分開的話，CPU 可以在 NPU 計算時先處理上一塊的資料。

## 8. v2 修改摘要（2026/12/19）

1. mode 1 改為主要路徑，mode 0 只用來除錯。
2. 新增 `SET_QUANT` flags bit1 `PER_ROW`，讓 V 的 FC 直接輸出 Vᵀ，省掉 CPU 轉置。
3. coherence 改成「START 前執行一次 `fence.i`，WAIT 後 invalidate C」，不再逐條 `cbo_clean`。
4. GEMM 使用 funct7 `0x40`–`0x44` 的指定組合，`0x45`–`0x4F` 保留給之後的指令群組。
5. 時程改成 12/22 凍結。
