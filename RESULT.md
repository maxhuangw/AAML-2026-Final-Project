# Board verification at 65 MHz

Firmware commit: [`f450020`](https://github.com/maxhuangw/AAML-2026-Final-Project/commit/f4500201960528a07043cf8bce2a6dc74602604e) with `PLATFORM_CLOCK_HZ=65000000u`. Board: Arty A7. FPGA timing: Vivado 2024.1, post-route.

## Inference results

BERT-Medium INT8 passed **5/5 public golden tests** at tolerance `0.000100`.

| Test case | Cycles | Board-reported time (ms) | Golden check |
| --- | ---: | ---: | --- |
| `public_test_0` | 767,378,699 | 11,805 | PASS |
| `public_test_1` | 620,394,277 | 9,544 | PASS |
| `public_test_2` | 625,058,484 | 9,616 | PASS |
| `public_test_3` | 627,656,819 | 9,656 | PASS |
| `public_test_4` | 631,213,991 | 9,710 | PASS |
| **Total** | **3,271,702,270** | **50,333** | **5/5 PASS** |

Mean latency from total cycles and clock frequency was **10.07 s per sample**. The firmware computes the total before truncating to whole milliseconds, so the printed per-sample times sum to a slightly different value.

## Post-route timing

**WNS +0.044 ns**, **WHS +0.003 ns**. Vivado reported zero failing endpoints and all user-specified timing constraints met.

| Path | Source → destination | Requirement | Data path delay | Slack |
| --- | --- | ---: | ---: | ---: |
| Worst max-delay slack, asynchronous reset recovery | `MMIO_i/cpu_psr/U0/FDRE_inst/C` → `MMIO_i/CPU_0/inst/u_Backend/m_Register/regs_reg[23][26]/CLR` | 7.692 ns | 7.034 ns | +0.044 ns |
| Tightest synchronous setup path in the 65 MHz CPU/NPU clock domain | `MMIO_i/NPU_0/inst/u_engine/u_mac/b2_reg[8]/C` → `MMIO_i/NPU_0/inst/u_engine/u_mac/g_lane[77].acc_reg/B[8]` | 15.385 ns | 13.466 ns | +0.096 ns |

<details>
<summary>Raw UART log</summary>

```text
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
Output[0]: Actual=0.076653, Golden=0.076653 [PASS]
Output[1]: Actual=0.204408, Golden=0.204408 [PASS]
[Status] public_test_0: ALL OUTPUTS PASS.

Cycles: 767378699
Time (65000000 Hz): 11805 ms

========== Running Test Case 1 ==========
Loading attention mask for public_test_1...
Loading input IDs for public_test_1...
Running inference...
Inference complete.
Output type: 1
Output bytes: 8
Output[0]: Actual=0.101352, Golden=0.101352 [PASS]
Output[1]: Actual=0.186522, Golden=0.186522 [PASS]
[Status] public_test_1: ALL OUTPUTS PASS.

Cycles: 620394277
Time (65000000 Hz): 9544 ms

========== Running Test Case 2 ==========
Loading attention mask for public_test_2...
Loading input IDs for public_test_2...
Running inference...
Inference complete.
Output type: 1
Output bytes: 8
Output[0]: Actual=0.017034, Golden=0.017033 [PASS]
Output[1]: Actual=0.096242, Golden=0.096242 [PASS]
[Status] public_test_2: ALL OUTPUTS PASS.

Cycles: 625058484
Time (65000000 Hz): 9616 ms

========== Running Test Case 3 ==========
Loading attention mask for public_test_3...
Loading input IDs for public_test_3...
Running inference...
Inference complete.
Output type: 1
Output bytes: 8
Output[0]: Actual=0.094539, Golden=0.094539 [PASS]
Output[1]: Actual=0.215480, Golden=0.215480 [PASS]
[Status] public_test_3: ALL OUTPUTS PASS.

Cycles: 627656819
Time (65000000 Hz): 9656 ms

========== Running Test Case 4 ==========
Loading attention mask for public_test_4...
Loading input IDs for public_test_4...
Running inference...
Inference complete.
Output type: 1
Output bytes: 8
Output[0]: Actual=0.030661, Golden=0.030661 [PASS]
Output[1]: Actual=0.160120, Golden=0.160120 [PASS]
[Status] public_test_4: ALL OUTPUTS PASS.

Cycles: 631213991
Time (65000000 Hz): 9710 ms

========== Summary ==========
Total PASS: 5
Total FAIL: 0

Total for 5 samples:
Cycles: 3271702270
Time (65000000 Hz): 50333 ms
```

</details>
