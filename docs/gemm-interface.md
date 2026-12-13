# NPU GEMM 介面與整合

## 預設 BERT 的尺寸

| 算子 | M | N | K | 每次呼叫的矩陣數 | 模型內節點數 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FC 投影 | 125 | 512 | 512 | 1 | 32 |
| FC 擴張 | 125 | 2048 | 512 | 1 | 8 |
| FC 縮回 | 125 | 512 | 2048 | 1 | 8 |
| FC pooler | 1 | 512 | 512 | 1 | 1 |
| FC 分類器 | 1 | 2 | 512 | 1 | 1 |
| BMM Q × Kᵀ | 125 | 125 | 64 | 8 | 8 |
| BMM P × V | 125 | 64 | 125 | 8 | 8 |

以上從模板附的 `bert_medium_int8.tflite` 讀取。50 個 FC、16 個 BMM 節點的兩個運算元與輸出皆為 INT8。FC 權重是常數，BMM 的右運算元是推論時的張量。FC 約佔這兩種算子理論乘加數的 96%，這個比例不含資料搬移或其他算子。

[逐節點 TSV](model-operators.tsv) 包含 tensor shapes、轉置選項與量化參數。量化欄顯示值或最小至最大範圍、參數個數和量化軸。張量的 packed bytes 與實際縮放仍以模型和執行期參數為準。模型更動後可重產清單。

```sh
make -s -C tools model-ops > docs/model-operators.tsv
```

## 第一版邏輯介面

- 輸入為 signed INT8 的 A[M,K] 與 B[K,N]，有效 M/N/K 皆大於零。參考程式採連續 row-major 佈局。FC 濾波器在模型中為 [N,K]，BMM 的矩陣排列依其轉置選項而定。
- 輸出為 signed INT32 的 C[M,N]。每個 C[m,n] 是所有有效 K 上 A[m,k] × B[k,n] 的總和，結果不帶 zero-point 補償、bias 或 requantization。
- 硬體成功回報時，CPU 可以讀取完整 C。輸入資料和緩衝區在完成前保持有效。C 不與任一輸入重疊。失敗時丟棄 C，開發量測要能看出硬體失敗。
- 正式 NPU 指令、對齊、packing、stride、尺寸上限、尾塊和回傳碼見 [NPU 指令與資料格式](npu-isa.md)。CPU reference 的回傳列舉是參考程式的狀態。

共用的手算向量為 M=2、N=2、K=3。輸入 A 為 `[[1,-2,3],[0,4,-1]]`，B 為 `[[2,1],[-1,3],[4,-2]]`，預期 C 為 `[[16,-11],[-8,14]]`。硬體驗證時另覆蓋 M=1、M=125、K=125 與 K=2048。

## 軟體接線與比對

1. 使用 `aaml::GemmReference` 比對硬體回傳的原始 INT32 結果。跑 `make -C tools check` 可驗證基本向量、尾塊、INT8 邊界和溢位處理。
2. 對每個完整的原始累加值，套用對應的 zero-point 補償。令 zA、zB 分別為輸入的 zero-point，補償後為 `raw - zA * sum(B) - zB * sum(A) + K * zA * zB`。若有 padding，補償中的 K 與兩個總和都以有效邏輯元素為準。FC 再加 bias，兩個算子都沿用其 TFLM 路徑的 requantization、output zero-point 和 clipping。
3. INT8 FC 在模板呼叫 `reference_integer_ops::FullyConnected`。權重的 FlatBuffer metadata 可有多個 scale，第一版需對照模板真正使用的 multiplier、shift 與捨入，逐元素與參考輸出核對。BMM 依 `adj_x`、`adj_y` 與 batch/head 索引對照 Q × Kᵀ、P × V。
4. 以同一筆 BERT 輸入驗證 FC、BMM 都曾呼叫 NPU 且 golden 通過，再跑五筆公開測試與整機 post-route timing。效能比較記錄完整 Invoke() 的 cycles、時脈與毫秒，並分開記錄 Prepare 的一次性成本。

[官方檔案規範](https://nycu-caslab.github.io/AAML2026/project/final_project.html#requirements)
