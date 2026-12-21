# 最後衝刺方向（2026/12/19 – 12/24）

我們的目標是**衝延遲排名**。介面細節見 [npu-isa.md](npu-isa.md) v2。

## 原則：先保住 80 分，再衝 20 分

- 分數 = BASIC × (80 + 排名分 + 報告)。排名分最多 20 分；BASIC 沒過就是 0 分。
- **每做出一個「五筆 golden 通過 + timing slack ≥ 0」的版本，就打 git tag**（`v1-basic`、`v2-requant`……）。
- 後面的優化只要讓 golden 或 timing 失敗，就退回上一個 tag，不在截止前硬修。
- 12/22 晚上鎖定交件版本，12/23 只從乾淨的 checkout 重跑和準備簡報。

## 時間會花在哪裡（粗估，待實測）

| 部分 | NPU 做好之後 |
|---|---|
| FC + BMM 乘加（31.5 億 MAC） | 256 MAC/cycle 約 1200 萬 cycles；32-bit AXI 搬權重的下限約 600 萬 |
| CPU requant | 留在 CPU 約 2–3 億 → 改用 mode 1（NPU 內 requant）後為 0 |
| coherence | 每筆推論估計不到 100 萬（`fence.i` + invalidate C） |
| **CPU 的其他算子**（softmax、LayerNorm、ADD、GELU…） | **不會被 NPU 加速，很可能是最大的瓶頸，數字未知** |

## 第一件事：逐算子 profiling（軟體，今天）

模板只印總 cycles。請在每個算子的 Invoke 前後讀 mcycle，**依算子類型加總**，用純軟體版本上板跑 1 筆（約 13 分鐘）。

非 FC/BMM 的算子不會被 NPU 改變，所以現在量到的數字，就是之後真正要對付的瓶頸。結果請貼到本文件最後的「量測紀錄」。

## 四個加速方向（依效益排序）

1. **NPU 做到 AXI 頻寬上限（硬體）**
   - A（125 列 activation）整塊放在 BRAM 不動，權重每個 byte 只讀一次。
   - 目標 128 列 × 2 權重 = 256 MAC/cycle，用 DSP 一次算兩個 INT8 乘法。
   - AXI 用長 burst，讀權重和計算重疊。
   - mode 1：NPU 內 requant，直接輸出 INT8。
2. **數學等價的跳過（軟體，助教已同意）**
   - 最後一層只算 [CLS]（第 0 列）。
   - 執行時偵測到 softmax 輸出恆為常數的層，跳過只供給它的 Q/K FC 和 Q×Kᵀ，P×V 只算一列再複製。
   - 每一項都要對任意輸入完全等價，並寫進 README。
3. **加速最慢的 CPU 算子**：依 profiling 結果，用保留的 funct7 `0x45` 做硬體（例如 softmax 或 LayerNorm）。
4. **提高時脈**：排名依毫秒計算。時脈以 5 MHz 為一步，助教允許改 CPU 的 RTL 來修時序，但不能改 `build_SoC.tcl` 和 `.xdc`。

## 分工與時程

| 日期 | 硬體（roundspring2003） | 軟體（maxhuangw） |
|---|---|---|
| 12/19 | 寫 NPU.v（A 放 BRAM、權重串流），mode 0 先通過模擬 | **逐算子 profiling**；driver 在模擬器（`USE_SOFTWARE_CFU := 1`）上通過 golden |
| 12/20 | 上板；FC + BMM 通過 golden、timing 通過 → **tag `v1-basic`** | 接上真的 NPU，五筆 golden |
| 12/21 | mode 1 + PER_ROW + 256 MAC + 長 burst → tag `v2-requant` | requant 表、V 的 FC 直接輸出 Vᵀ、softmax 輸出 stride 128；跳過優化 |
| 12/22 | 依 profiling 二選一：加速 CPU 算子，或拉高時脈 → **鎖定交件版本** | 整合、五筆 golden、量測表 |
| 12/23 | 乾淨 checkout 燒錄、確認 bitstream 與 timing | README（Prepare 前處理、跳過優化、自訂設定）、簡報 |
| 12/24 | 10:00 前交 E3；10:00 後 repo 轉公開；10:10 報告 | 同左 |

**停損點**：12/20 晚上 `v1-basic` 還沒做出來，就取消方向 3 和 4，只做 mode 1 與跳過優化。

## 協作規則

- 介面要改，先改 [npu-isa.md](npu-isa.md)，再改程式。
- 只 push 到 `main`。每次 push，Actions 會跑 `make -C tools check`，並在 issue #1 @ 對方。
- 有進度就 push，不要累積在本機，對方才看得到。

## 量測紀錄

| 日期 | commit / tag | 時脈 | 每筆 cycles | 每筆 ms | 備註 |
|---|---|---|---|---|---|
| 官方範例 | 純軟體 | 65 MHz | 約 526 億 | 約 809,780 | 模板 README |
| 2026-12-19 | v1-basic | 65 MHz | 約 41.1 億（5 筆合計 20,546,673,810） | 約 63,200 | 上板 5/5 PASS；FC + BMM 用 NPU（mode 0）；WNS +0.016 ns（CPU 路徑），NPU 最差 +0.561 ns；SoC LUT 60.5%、BRAM 83/135、DSP 132/240 |
| 2026-12-20 | f7c5c73 + 方案 A（未 commit 的試驗） | 70 MHz | 約 42.8 億（5 筆合計 21,414,470,646） | 約 61,184 | 上板 5/5 PASS；仍是 mode 0；WNS +0.176 ns。cycles +4.2%，時間 −3.2% |
| 2026-12-20 | 方案 A + 70 MHz + driver mode 1（bf1325c） | 70 MHz | 約 36.5 億（5 筆合計 18,254,912,297） | 約 52,157 | 上板 5/5 PASS；FC + BMM 都走 mode 1，P×V 轉置併入打包；WNS +0.176 ns、WHS +0.007 ns；LUT 61.6%、BRAM 92/135、DSP 136/240。和 v1-basic 比時間 −17.5% |
| 2026-12-20 | LayerNorm 合成（10 個算子 → 1 次計算） | 70 MHz | 約 28.5 億（5 筆合計 14,247,126,532） | 約 40,706 | 上板 5/5 PASS；17 個 LayerNorm 全部合成，電腦上 65 筆輸入 × 17 個 LayerNorm 逐位元相同；LayerNorm 16.96 億 → 8.87 億 cycles／筆。和 v1-basic 比時間 −35.6% |
| 2026-12-20 | 新 ISA（453de7a）+ LayerNorm 第二輪 + softmax 合成 | 70 MHz | 約 13.3 億（5 筆合計 6,631,849,410） | 約 18,948 | 上板 5/5 PASS（連續 3 次）；softmax 的 exp 改查表，softmax 前的 MUL→ADD→ADD 併成每個 mask 值一張 256 格的表；電腦上 65 筆輸入 × 8 個 softmax 逐位元相同，softmax 單元測試 4000 組參數 0 差異；新 ISA bitstream WNS +0.115 ns、WHS +0.011 ns。第一次上板曾在第 1 筆停在 gemmlowp assert `exponent >= 0`，同一個 binary 之後重跑都通過，原因未查明。和 v1-basic 比時間 −70.0% |
| 2026-12-21 | LayerNorm 查表（本機試驗，併入下一列） | 70 MHz | 約 7.8 億（5 筆合計 3,906,792,803） | 約 11,162 | 上板 5/5 PASS；LayerNorm 每個逐元素步驟改成 256×256 查表 |
| 2026-12-21 | LayerNorm 查表 + residual ADD 查表 + NPU WAIT 改輪詢 | 70 MHz | 約 6.6 億（5 筆合計 3,285,900,251） | 約 9,388 | 上板 5/5 PASS（連續 2 次，cycles 幾乎相同）；17 個 ADD 改成每節點一張 256×256 表，電腦上 17 張表 × 65536 格和 TFLM `AddFunc` 逐格比對 0 差異。加入 ADD 表後，用阻塞 `WAIT(0)` 的韌體 3 次都卡在第一個 FC；改用 `WAIT(1)` 輪詢後 3 次都通過。原因可能和程式碼的位址排列有關，尚未在 RTL 確認。和 v1-basic 比時間 −85.1% |
| 2026-12-21 | 修正 linker.ld：`.sbss` 開機時清零 | 70 MHz | 約 6.6 億（5 筆合計 3,285,461,071） | 約 9,387 | 上板 5/5 PASS ×2；之前 profile 版每次都卡在第 1 筆，修正後 5/5 PASS。原因：模板 linker.ld 沒把 `.sbss` 放進清零範圍，`g_used`、`g_table_count` 等小變數的初值是 DDR 殘值。RISC-V 指令模擬器中，記憶體預填 0x01/0x5a/0xff/0x82 時，修正前崩潰，修正後全部通過。之前偶發的 assert 和重置也是同一原因。上一列的「輪詢修好卡死」判斷有誤：那只是換了排列 |
| 2026-12-21 | LayerNorm 輸出拆兩趟 + attention 分數去掉除法 | 70 MHz | 約 4.7 億（5 筆合計 2,335,573,929；第 1 筆 5.8 億，之後每筆約 4.35 億） | 約 6,673 | 上板 5/5 PASS ×2；LayerNorm 輸出先逐欄算出 s 與 c 並建好表，再對每個元素做 2 次查表；attention 分數改成雙層迴圈，每欄的表指標事先算好，不再對每個元素做 `i % depth`。電腦上 model-check 45 筆輸入逐位元相同；RISC-V 模擬器指令數 12.97 億 → 9.87 億。和 v1-basic 比時間 −89.4% |
| 2026-12-21 | TRANSPOSE 改成整段 memcpy | 70 MHz | 約 4.46 億（5 筆合計 2,228,698,779） | 約 6,368 | 上板 5/5 PASS ×2；最後一維不動的 transpose（attention 拆 head）每 64 bytes 一次 memcpy，其餘交回 TFLM 原版。transpose 每筆約 3,350 萬 → 約 1,250 萬 cycles |
| 2026-12-21 | BMM 的打包與輸出複製改用 word 搬移 | 70 MHz | 約 4.34 億（5 筆合計 2,168,318,201） | 約 6,195 | 上板 5/5 PASS ×2；量測發現 BMM 每筆 3,565 萬 cycles 中，NPU 計算只佔一小部分，約 3,000 萬花在三個逐 byte 複製：P×V 打包 P（1,187 萬）、轉置 V（681 萬）、QK 輸出搬回每列 125 bytes（1,157 萬）。原因是 newlib `memcpy` 在兩邊對齊不同時一次只搬 1 byte。改成用對齊 word 讀取再移位拼接，V 的轉置改成 4×4 區塊。BMM 每筆 3,565 萬 → 2,537 萬 cycles。主機上 22 萬組長度／對齊組合和逐 byte 寫法完全相同 |
| 2026-12-21 | LayerNorm 輸出：相同 (rs, m) 的列共用第一趟 | 70 MHz | 約 3.84 億（5 筆合計 1,919,734,639） | 約 5,485 | 上板 5/5 PASS ×2；第一趟（每欄的 s、c）只取決於該列的 rs 和 m。模型上 10,625 列中只有 36% 的 (rs, m) 不重複，所以先依 (rs, m) 排序列的處理順序，相同的只做一次第一趟。model-check（含 FUSED_FIRST、ARENA_FILL=0x5a）逐位元相同；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-21 | 時脈改回 65 MHz | **65 MHz** | 約 3.83 億（5 筆合計 1,914,281,214） | 約 5,890 | 上板 5/5 PASS ×2，5 筆共 29.45 s；2025.1 post-route WNS +0.146 ns、WHS +0.010 ns。改回的原因：`make prog` 會在助教電腦上重新合成，而 repo 的 block design 是 2024.1 格式；隊友用 2024.1 build 70 MHz 得到 WNS −0.110 ns（CPU branch redirect → instruction queue），65 MHz 則是 WNS +0.044 ns、通過 |
| 2026-12-21 | residual ADD 與 softmax 的內層迴圈精簡 | 65 MHz | 約 3.52 億（5 筆合計 1,758,184,117） | 約 5,410 | 上板 5/5 PASS ×2，5 筆共 27.05 s；ADD 查表：表的基底指標先算好、一次處理 4 個元素，每元素 18 → 約 11 條指令。softmax：加總用事先偏移好的表指標，輸出把「列編號」和輸出 byte 併成一個 32-bit 數，一次讀取就能檢查並取得結果，三個迴圈都一次 4 個元素，每元素約 27 → 約 18 條指令。model-check（RANDOM=40，含 FUSED_FIRST、ARENA_FILL=0x5a）逐位元相同；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-21 | LayerNorm 迴圈精簡 + ADD/SUB 類查表改用門檻值填表 | 65 MHz | 約 3.31 億（5 筆合計 1,656,605,198；第 1 筆 4.19 億，之後約 3.0–3.2 億） | 約 5,097 | 上板 5/5 PASS ×2，5 筆共 25.49 s；LayerNorm 輸出第二趟改存「表列位移」並一次處理 4 個元素，統計迴圈也一次 4 個元素（−3.0%）。y、c、變異數三種表：輸入 2 的縮放值每張表只算一次；輸出 requant 對總和單調不減，所以先算出 255 個門檻值（由上一個間距預測、再逐步修正，失敗時退回二分搜尋），填表時沿著 x 走門檻即可（−2.9%）。MUL 表試過同樣做法，但斜率大、走門檻比直接算慢，已撤回。model-check 新增逐格比對：已填的 126 萬格和 TFLM 公式 0 差異；把門檻全部偏移的突變會被抓到 |
| 2026-12-21 | 門檻值改存 int32 + attention 分數併入 softmax 逐列處理 | 65 MHz | 約 3.18 億（5 筆合計 1,591,499,707；第 1 筆 3.81 億，之後約 2.9–3.1 億） | 約 4,897 | 上板 5/5 PASS ×2，5 筆共 24.48 s；門檻值：先算出每張表實際的輸出範圍，範圍內的門檻都在 int32 內，填表只做 32-bit 比較（−2.3%，第 1 筆 4.19 → 3.86 億）。attention 分數不再寫出 1 MB 的中間結果，softmax 讀每一列時才查表放進 125 bytes 的暫存（−1.6%）；softmax 輸出若可能蓋到還沒讀的分數列就退回舊做法，主機上 40 次 softmax 都走新路徑（輸出緩衝區和分數重疊、起點不晚於分數）且逐位元相同。MUL 表改 int32 門檻再試一次，指令數不變，未採用 |
| 2026-12-21 | RESHAPE 不複製 + LayerNorm 直接寫到輸出 | 65 MHz | 約 2.99 億（5 筆合計 1,493,465,637） | 約 4,595 | 上板 5/5 PASS ×2，5 筆共 22.98 s（−6.2%）；RESHAPE：記憶體規劃把輸入的保留時間延長到輸出用完，輸出直接指向輸入，33 個全部不用複製（`tflm_patches` 的 `micro_allocation_info.cc`、`reshape.cc`）。LayerNorm：延後到最後的 ADD 才計算，直接寫進輸出，17 個全部走新路徑；中間被跳過的算子不寫任何東西，算子不相鄰或緩衝區重疊不安全時退回舊做法。新舊程式 45 筆輸入直接比對，輸出與 LayerNorm、softmax 結果逐位元相同；model-check RANDOM=20 PASS；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-21 | LayerNorm、attention 分數、residual ADD 的內層迴圈再精簡 | 65 MHz | 約 2.73 億（5 筆合計 1,367,209,516；第 1 筆 3.52 億，之後約 2.45–2.62 億） | 約 4,207 | 上板 5/5 PASS ×2，5 筆共 21.03 s（−8.5%）；LayerNorm：第一趟拆成「s 只看 rs」和「c 看 (rs, m)」兩段，rs 沒變就不重算 s；每欄狀態用 2-byte 的表列位移，不用 4-byte 指標（指標版指令較少，但 D-cache miss 多 143 萬次，上板反而慢 5.5%）。attention 分數一次查 4 個，並順便找出該列最大值，softmax 不必再掃一遍。residual ADD：第 1 筆推論時就把整張表填滿（每格約 13 條指令），之後不用逐列檢查；一次讀寫 4 bytes。新舊程式 45 筆輸入的輸出與 LayerNorm、softmax 結果逐位元相同；model-check RANDOM=40（含 FUSED_FIRST、ARENA_FILL=0x5a）PASS，ADD 表 111 萬格和 TFLM 公式 0 差異；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-21 | LayerNorm 的 MUL 表改由 NPU 填，其餘表填得更快 | 65 MHz | 約 2.61 億（5 筆合計 1,304,717,871；第 1 筆 3.09 億，之後約 2.42–2.56 億） | 約 4,015 | 上板 5/5 PASS ×2，5 筆共 20.07 s（−4.6%）；LayerNorm 的三種 MUL 表（s、b、a）就是 K=1 的矩陣乘法，requant 也相同，所以 51 張表（每張 256×256）都由 NPU 一次算完，NPU 不接受參數時退回 CPU 逐列填。ADD/SUB/平方差的中間值超過 int8，仍由 CPU 填，邊界用哨兵值取代檢查，每格約 30 → 約 15 條指令；這段程式和 residual ADD 共用（`requant_thresholds.h`）。板子上逐格比對 NPU 填的 334 萬格和 CPU 公式，0 差異；主機上所有 LayerNorm 表 0 差異；新舊程式 45 筆輸入逐位元相同；model-check RANDOM=40（含 FUSED_FIRST、ARENA_FILL=0x5a）PASS；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-21 | LayerNorm 的 MEAN 改用定點數、RSQRT 改查表 | 65 MHz | 約 2.49 億（5 筆合計 1,242,774,128；第 1 筆 2.97 億，之後約 2.29–2.43 億） | 約 3,824 | 上板 5/5 PASS ×2，5 筆共 19.12 s（−4.7%）；MEAN：TFLM 用浮點算平均再取整，CPU 沒有浮點單元，每次約 760 條指令。改用 64-bit 定點數算取整前的值，只有離取整邊界太近時才跑原本的浮點公式（各節點約 0.1–10% 的總和）；邊界寬度依每個節點的偏移量從浮點誤差上限算出，主機上實測誤差最多約為寬度的 1/4。主機上 34 個 MEAN 節點所有可能的總和（444 萬種）和浮點公式 0 差異。RSQRT：輸出只看一個 byte，每個值第一次出現時用 TFLM 公式算好存進 256 格的表；17 個節點所有合法輸入和原版 kernel 0 差異。新舊程式 45 筆輸入逐位元相同；model-check RANDOM=40（含 FUSED_FIRST、ARENA_FILL=0x5a）PASS；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-22 | attention 的 TRANSPOSE 不搬資料 | 65 MHz | 約 2.30 億（5 筆合計 1,152,169,883；第 1 筆 2.78 億，之後約 2.11–2.25 億） | 約 3,545 | 上板 5/5 PASS ×2，5 筆共 17.73 s（−7.3%）；拆 head 與合 head 的 32 個 TRANSPOSE 全部省掉：輸入和輸出共用一塊記憶體，固定存 [token, head, 64] 的排列，NPU 用列距（stride 512）直接讀寫第 h 個 head。由記憶體規劃（`micro_allocation_info.cc`）依 `transpose_view.cc` 的條件決定；不符合條件的 TRANSPOSE 照舊。V 的轉置打包改成一次處理 4 列，避免列距 512 時 D-cache 互相擠掉。model-check 關閉加速時仍用 TFLM 原版真的轉置，作為獨立對照；RANDOM=40（含 FUSED_FIRST、ARENA_FILL=0x5a）PASS。隨機 4,000 組大小／列距／對齊的 GEMM 和逐元素公式 0 差異，列與列之間的 byte 也沒被改到。新舊程式 45 筆輸入逐位元相同；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-22 | attention 分數與 softmax 輸出每列補齊到 128 bytes | 65 MHz | 約 2.13 億（5 筆合計 1,067,355,646；第 1 筆 2.62 億，之後約 1.94–2.08 億） | 約 3,284 | 上板 5/5 PASS ×2，5 筆共 16.42 s（−7.4%）；這兩個張量每列 125 bytes，但 NPU 的列距必須是 4 的倍數，以前 CPU 要把分數從 128 搬回 125、再把 softmax 輸出從 125 搬成 128。現在記憶體規劃多留空間，NPU 直接寫出每列 128 bytes 的分數，softmax 也直接寫成 128，NPU 直接讀。只在融合的 attention 路徑使用，其餘情況照舊緊密排列。model-check RANDOM=40（含 FUSED_FIRST、ARENA_FILL=0x5a）PASS；AddressSanitizer／UBSan 檢查改動的檔案 0 錯誤；新舊程式 45 筆輸入逐位元相同；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-22 | LayerNorm 的統計併入 residual ADD | 65 MHz | 約 2.07 億（5 筆合計 1,035,971,883；第 1 筆 2.55 億，之後約 1.88–2.02 億） | 約 3,188 | 上板 5/5 PASS ×2，5 筆共 15.94 s（−2.9%）；以前 ADD 寫完整個 64 KB 輸出，LayerNorm 再從頭讀一次算平均與變異數。現在 ADD 每算完一列就趁資料還在 D-cache 時算好該列統計，暫存到 LayerNorm 的算子執行時再寫出；總和在 ADD 迴圈裡順便累加（一個 32-bit 數分兩個 16-bit 計數）。17 個 LayerNorm 全部走新路徑；不符合條件（形狀、對齊）時退回舊做法。model-check RANDOM=40（含 FUSED_FIRST、ARENA_FILL=0x5a）PASS；AddressSanitizer／UBSan 0 錯誤；新舊程式 45 筆輸入逐位元相同；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-22 | LayerNorm 一次讀寫 4 bytes + softmax 整列相同時只算一次 | 65 MHz | 約 1.53 億（5 筆合計 765,018,120） | 約 2,354 | 上板 5/5 PASS ×2，5 筆共 11.77 s（−26%）；LayerNorm：每欄的 s、c 和表列位置改成 4 欄一組的 word，兩段查表和統計都改成一次讀寫 4 bytes；需要的表列依輸入範圍先備好，不再逐元素檢查。softmax：mask 的 ADD 輸出 scale 很粗，實測 8 層中有 6 層不論分數是多少，查表後都是同一個值，所以 softmax 每列輸出都相同，只算一列再複製；其餘 2 層先用 word 比較確認整列落在同一個值的範圍，成立就複製，不成立就照舊逐列計算。條件由執行時的查表內容判斷，對任何輸入都精確。隨機 18,000 組（多種 mask 值、列距、重疊緩衝區、任意查表內容）和 TFLM 原版 softmax 0 差異，故意改錯的版本會被抓到；LayerNorm 用到的每一列表都已備好（653 萬次檢查 0 錯）。model-check RANDOM=40（含 FUSED_FIRST、ARENA_FILL=0x5a）PASS，新舊程式 45 筆輸入逐位元相同；AddressSanitizer／UBSan 0 錯誤；模擬器預填 0x00/0x5a/0xff 都 5/5 |
| 2026-12-22 | 查表在 Prepare 階段先填好 | 65 MHz | 約 1.32 億（5 筆合計 657,773,952） | 約 2,024 | 上板 5/5 PASS ×2，5 筆共 10.12 s（−14%）；LayerNorm 的 6 種表、RSQRT 表、softmax 的 exp 表和 17 個 residual ADD 的表只取決於常數與量化參數，改在 `AllocateTensors()` 的 Prepare 階段填好（助教 12/2 已同意在 Prepare 做前處理，包含 requant 表），所以第 1 筆不再多花約 1 億 cycles。推論時缺少的列仍會在用到時補填。LayerNorm 表 1,112 萬格、ADD 表 111 萬格和 TFLM 公式 0 差異；model-check RANDOM=40（含 FUSED_FIRST、ARENA_FILL=0x5a）PASS，新舊程式 45 筆輸入逐位元相同；AddressSanitizer／UBSan 0 錯誤；模擬器預填 0x00/0x5a/0xff、選單連續執行兩次都 5/5 |
| 2026-12-22 | 不影響輸出的 attention 分數不計算 | 65 MHz | 約 1.24 億（5 筆合計 620,446,761） | 約 1,909 | 上板 5/5 PASS ×2，5 筆共 9.55 s（−5.7%）；8 層 attention 中有 6 層，不論分數（256 種）與 mask（256 種）是多少，softmax 的輸入都不隨分數改變（主機上 65,536 種組合全部檢查過）。這只由模型的量化參數與常數決定，在 Prepare 判斷，和輸入資料無關，所以對任何輸入都精確。這 6 層跳過 Q、K 的 FC 和 Q×K 的 BMM；softmax 每列都相同，因此 P×V 和輸出 FC 只算 1 個 token 再複製。模型結構不符（張量有其他讀者、TRANSPOSE 不是 view 等）時照舊全部計算。model-check 新增 `NO_SOFTMAX_TRACE=1`，讓主機也走板子上「只寫第一列」的路徑；RANDOM=40（一般、FUSED_FIRST + ARENA_FILL=0x5a、NO_SOFTMAX_TRACE）都 PASS，新舊程式 45 筆輸入逐位元相同；AddressSanitizer／UBSan 0 錯誤；模擬器預填 0x00/0x5a/0xff、連續執行兩次都 5/5 |
| 2026-12-21 | CPU：恢復 cache 命中捷徑 + 縮短三條時序路徑（分支 faster-cpu） | 65 MHz（70 MHz 也測過） | 約 2.93 億（70 MHz，5 筆合計 1,463,063,233） | 約 4,180（70 MHz） | 上板 5/5 PASS；70 MHz 5 筆共 20.90 s。42d418a 為了 70 MHz 拿掉的「上一筆讀寫確定命中就放行下一筆」實測多花約 10% cycles，所以恢復，改從別處縮短路徑：(1) 指令佇列的寫入不再看 pop（取指在 14 格就停、最多 1 筆在路上，16 格不會滿）；(2) 清空時照樣寫入資料，只重設指標；(3) `ret` 的目標檢查拿掉加法器，只接受偏移 0，其他偏移走一般 flush。2025.1：70 MHz WNS +0.144、WHS +0.005；65 MHz WNS +0.055、WHS +0.009。取指前端隨機模擬 450 萬拍，佇列最多 15 格；新舊佇列並排 300 萬拍輸出相同 |
| 2026-12-22 | 合併 faster-cpu，時脈改為 70 MHz | **70 MHz** | 約 1.17 億（5 筆合計 585,256,333） | 約 1,672 | 上板 5/5 PASS，5 筆共 8.36 s（比 65 MHz 的 main −12.5%）；2025.1 build：WNS +0.144、WHS +0.005。隊友用 Vivado 2024.1 build `ce3008e` 的 70 MHz：WNS +0.082、TNS 0、WHS +0.011，上板 5/5 PASS（當時韌體 20.09 s）。之後硬體不再改動，除非重新用 2024.1 確認時序 |

注意：用 Vivado 2025.1 build 時，它會把 `Platform/hw/srcs/sources_1/bd/` 底下的 `.bd` 和 `.xci` 自動改寫成 2025.1 格式。這些檔案屬於助教規定不能改的 block design，**不要 commit**。build 完請執行 `git checkout -- Platform/hw/srcs/sources_1/bd` 還原。
