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

Cycles: 3499756468
Time (65000000 Hz): 53842 ms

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

Cycles: 3500677284
Time (65000000 Hz): 53856 ms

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

Cycles: 3499294016
Time (65000000 Hz): 53835 ms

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

Cycles: 3497048767
Time (65000000 Hz): 53800 ms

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

Cycles: 3489573017
Time (65000000 Hz): 53685 ms

========== Summary ==========
Total PASS: 5
Total FAIL: 0

Total for 5 samples:
Cycles: 17486349552
Time (65000000 Hz): 269020 ms
