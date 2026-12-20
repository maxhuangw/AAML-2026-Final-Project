`timescale 1ns / 1ps
// Full NPU test (decoder + engine + reader + A buffer + MAC + C buffer +
// writer) driven by CPU-style instructions against the AXI memory model.
// After WAIT, C is read back from memory and every C[m][n] (int32 at
// C + m*ldc + 4n) is compared with sum_k (A[m][k]+a_off) * (B[n][k]+b_off)
// computed here from the same bytes. The bytes between rows (ldc > 4N) and
// after the last row must be untouched, and every write burst must have
// its B response before WAIT returns. Columns are also checked as the MAC
// array emits them, to tell compute bugs from store bugs.
module tb_npu_gemm;
    localparam [31:0] BASE = 32'h6000_0000;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    integer failures = 0;

    reg [31:0] rs1, rs2, funct7;
    reg [3:0] funct3;
    reg start = 0;
    wire [31:0] out;
    wire done;

    wire [31:0] araddr; wire [7:0] arlen; wire arvalid, arready;
    wire [31:0] rdata; wire [1:0] rresp; wire rlast, rvalid, rready;
    wire [31:0] awaddr; wire [7:0] awlen; wire awvalid, awready;
    wire [31:0] wdata; wire [3:0] wstrb; wire wlast, wvalid, wready;
    wire [1:0] bresp; wire bvalid, bready;

    NPU dut (
        .clk(clk), .rst_n(rst_n), .rs1_i(rs1), .rs2_i(rs2), .NPU_out(out),
        .NPU_start(start), .NPU_done(done), .funct3_i(funct3), .funct7_i(funct7),
        .M_AXI_AWADDR(awaddr), .M_AXI_AWLEN(awlen), .M_AXI_AWVALID(awvalid),
        .M_AXI_AWREADY(awready), .M_AXI_WDATA(wdata), .M_AXI_WSTRB(wstrb),
        .M_AXI_WLAST(wlast), .M_AXI_WVALID(wvalid), .M_AXI_WREADY(wready),
        .M_AXI_BRESP(bresp), .M_AXI_BVALID(bvalid), .M_AXI_BREADY(bready),
        .M_AXI_ARADDR(araddr), .M_AXI_ARLEN(arlen), .M_AXI_ARVALID(arvalid),
        .M_AXI_ARREADY(arready), .M_AXI_RID(4'd0), .M_AXI_RDATA(rdata), .M_AXI_RRESP(rresp),
        .M_AXI_RLAST(rlast), .M_AXI_RVALID(rvalid), .M_AXI_RREADY(rready)
    );

    axi_mem_model #(.BASE(BASE), .BYTES(1 << 22)) mem (
        .clk(clk), .rst_n(rst_n), .ARADDR(araddr), .ARLEN(arlen), .ARVALID(arvalid),
        .ARREADY(arready), .RDATA(rdata), .RRESP(rresp), .RLAST(rlast), .RVALID(rvalid),
        .RREADY(rready),
        .AWADDR(awaddr), .AWLEN(awlen), .AWVALID(awvalid), .AWREADY(awready),
        .WDATA(wdata), .WSTRB(wstrb), .WLAST(wlast), .WVALID(wvalid), .WREADY(wready),
        .BRESP(bresp), .BVALID(bvalid), .BREADY(bready)
    );

    reg [31:0] result;
    integer wait_cycles;
    localparam [9:0] CMD_SHAPE = 10'h201;
    localparam [9:0] CMD_A = 10'h202;
    localparam [9:0] CMD_B = 10'h20a;
    localparam [9:0] CMD_C = 10'h212;
    localparam [9:0] CMD_OFFSET = 10'h203;
    localparam [9:0] CMD_START = 10'h21d;
    localparam [9:0] CMD_WAIT = 10'h225;

    task npu(input [9:0] opcode, input [31:0] a, input [31:0] b);
        begin
            @(negedge clk);
            funct7 = {25'd0, opcode[9:3]}; funct3 = {1'b0, opcode[2:0]}; rs1 = a; rs2 = b; start = 1;
            @(negedge clk);
            start = 0;
            wait_cycles = 0;
            while (!done) begin
                @(negedge clk);
                wait_cycles = wait_cycles + 1;
                if (wait_cycles > 2000000) begin
                    $display("tb_npu_gemm: FAIL (NPU hung)");
                    $finish;
                end
            end
            result = out;
        end
    endtask

    // ---- current job, used by the column checker ----
    reg [31:0] j_a, j_b, j_lda, j_ldb;
    integer j_m, j_n, j_k, j_aoff, j_boff;
    integer cols_seen, bad_cols, bad_vals, next_n;

    function integer sbyte(input [31:0] addr);
        reg [7:0] v;
        begin
            v = mem.mem[addr - BASE];
            sbyte = $signed(v);
        end
    endfunction

    function integer ref_c(input integer mm, input integer nn);
        integer kk, s;
        begin
            s = 0;
            for (kk = 0; kk < j_k; kk = kk + 1)
                s = s + (sbyte(j_a + mm * j_lda + kk) + j_aoff) *
                        (sbyte(j_b + nn * j_ldb + kk) + j_boff);
            ref_c = s;
        end
    endfunction

    integer mm, want, got, bad_here;
    always @(posedge clk) begin
        if (dut.u_engine.col_valid) begin
            bad_here = 0;
            if (dut.u_engine.col_n !== next_n) begin
                bad_here = 1;
                $display("FAIL column order: got n=%0d want %0d", dut.u_engine.col_n, next_n);
            end
            for (mm = 0; mm < j_m; mm = mm + 1) begin
                got = $signed(dut.u_engine.col_acc[mm * 32 +: 32]);
                want = ref_c(mm, dut.u_engine.col_n);
                if (got !== want) begin
                    bad_vals = bad_vals + 1;
                    bad_here = 1;
                    if (bad_vals < 6)
                        $display("FAIL C[%0d][%0d]: got %0d want %0d", mm, dut.u_engine.col_n, got, want);
                end
            end
            bad_cols = bad_cols + bad_here;
            cols_seen = cols_seen + 1;
            next_n = next_n + 1;
        end
    end

    localparam [7:0] FILL = 8'hA5;      // C region is filled with this first
    integer t0, cycles, r, c, o, bad_mem, bad_gap, store_cyc;
    reg [31:0] word;
    task gemm(input [31:0] a, input integer lda, input [31:0] b, input integer ldb,
              input [31:0] cc, input integer ldc,
              input integer m, input integer n, input integer k,
              input integer aoff, input integer boff, input integer want_status,
              input [8*40-1:0] name);
        begin
            j_a = a; j_b = b; j_lda = lda; j_ldb = ldb;
            j_m = m; j_n = n; j_k = k; j_aoff = aoff; j_boff = boff;
            cols_seen = 0; bad_cols = 0; bad_vals = 0; next_n = 0;
            bad_mem = 0; bad_gap = 0;
            mem.violations = 0;
            mem.max_outstanding = 0;
            mem.max_w_outstanding = 0;
            mem.wbursts = 0;
            // C rows plus one extra row of guard bytes.
            for (o = 0; o < (m + 1) * ldc; o = o + 1) mem.mem[cc - BASE + o] = FILL;
            npu(CMD_SHAPE, m, (n << 16) | k);
            npu(CMD_A, a, lda);
            npu(CMD_B, b, ldb);
            npu(CMD_C, cc, ldc);
            npu(CMD_OFFSET, aoff, boff);
            if (result !== 0) begin failures = failures + 1; $display("FAIL SET_OFFSET %0d", result); end
            t0 = $time;
            npu(CMD_START, 0, 0);
            if (result !== 0) begin failures = failures + 1; $display("FAIL START %0d", result); end
            npu(CMD_WAIT, 0, 0);
            cycles = ($time - t0) / 10;
            if (result !== want_status) begin
                failures = failures + 1;
                $display("FAIL %0s: WAIT status %0d, want %0d", name, result, want_status);
            end
            if (mem.w_outstanding !== 0) begin
                failures = failures + 1;
                $display("FAIL %0s: WAIT returned with %0d write bursts not acknowledged",
                         name, mem.w_outstanding);
            end
            if (cols_seen !== n) begin
                failures = failures + 1;
                $display("FAIL %0s: %0d columns, want %0d", name, cols_seen, n);
            end
            if (bad_cols) failures = failures + 1;
            if (mem.violations) begin failures = failures + 1; $display("FAIL AXI violations"); end
            // Block design (MMIO.bd): NUM_READ_OUTSTANDING = NUM_WRITE_OUTSTANDING = 2.
            if (mem.max_outstanding > 2 || mem.max_w_outstanding > 2) begin
                failures = failures + 1;
                $display("FAIL %0s: %0d reads / %0d writes in flight, platform allows 2",
                         name, mem.max_outstanding, mem.max_w_outstanding);
            end
            // C as stored in memory (skipped when a write error was injected).
            if (want_status == 0) begin
                for (r = 0; r < m; r = r + 1)
                    for (c = 0; c < n; c = c + 1) begin
                        word = mem.word_at(cc + r * ldc + 4 * c);
                        want = ref_c(r, c);
                        if ($signed(word) !== want) begin
                            bad_mem = bad_mem + 1;
                            if (bad_mem < 6)
                                $display("FAIL mem C[%0d][%0d]: got %0d want %0d", r, c, $signed(word), want);
                        end
                    end
                for (r = 0; r <= m; r = r + 1)
                    for (o = (r < m ? 4 * n : 0); o < ldc; o = o + 1)
                        if (mem.mem[cc - BASE + r * ldc + o] !== FILL) begin
                            bad_gap = bad_gap + 1;
                            if (bad_gap < 4) $display("FAIL gap byte written: row %0d byte %0d", r, o);
                        end
                if (bad_mem) failures = failures + 1;
                if (bad_gap) failures = failures + 1;
            end
            npu(CMD_WAIT, 4, 0); store_cyc = result;
            npu(CMD_WAIT, 2, 0);
            $display("  %0s M=%0d N=%0d K=%0d: %0d cycles (load %0d, store tail %0d), %0d wrong (col %0d, mem %0d, gap %0d)",
                     name, m, n, k, cycles, result, store_cyc,
                     bad_vals + bad_mem + bad_gap, bad_vals, bad_mem, bad_gap);
        end
    endtask

    // Writes a small int8 matrix (rows x cols, row stride ld) into memory.
    task put(input [31:0] addr, input integer ld, input integer r, input integer c,
             input integer v);
        mem.mem[addr - BASE + r * ld + c] = v;
    endtask

    localparam [31:0] C0 = BASE + 32'h20_0000;
    localparam [31:0] CPAGE = BASE + 32'h30_0FC0;   // row 0 of tile 0 crosses 4 KiB at +0x40

    // A write error in the middle of C: status 5, the run still finishes and
    // every burst is acknowledged; the next clean run reports OK again.
    task write_error_case;
        begin
            mem.werr_lo = C0 + 3 * 160 + 64; mem.werr_hi = C0 + 3 * 160 + 68;
            gemm(BASE + 32'h1000, 16, BASE + 32'h2000, 16, C0, 160, 6, 40, 16, 2, 2, 5, "write error");
            mem.werr_lo = 0; mem.werr_hi = 0;
            gemm(BASE + 32'h1000, 16, BASE + 32'h2000, 16, C0, 160, 6, 40, 16, 2, 2, 0, "after write error");
        end
    endtask

    // 9 rows x 3 tiles = 27 row pieces; crossing 4 KiB must add bursts.
    task check_split;
        if (mem.wbursts <= 27) begin
            failures = failures + 1;
            $display("FAIL C crosses 4 KiB: only %0d write bursts", mem.wbursts);
        end
    endtask

    integer i;
    initial begin
        for (i = 0; i < (1 << 22); i = i + 1) mem.mem[i] = $urandom;
        repeat (3) @(negedge clk);
        rst_n = 1;

        // Hand vector from docs/gemm-interface.md, with a_off = +1 as in the
        // walkthrough page: expected C = [[21,-9],[-3,16]].
        put(BASE + 32'h100, 4, 0, 0, 1);  put(BASE + 32'h100, 4, 0, 1, -2); put(BASE + 32'h100, 4, 0, 2, 3);
        put(BASE + 32'h100, 4, 1, 0, 0);  put(BASE + 32'h100, 4, 1, 1, 4);  put(BASE + 32'h100, 4, 1, 2, -1);
        put(BASE + 32'h200, 4, 0, 0, 2);  put(BASE + 32'h200, 4, 0, 1, -1); put(BASE + 32'h200, 4, 0, 2, 4);
        put(BASE + 32'h200, 4, 1, 0, 1);  put(BASE + 32'h200, 4, 1, 1, 3);  put(BASE + 32'h200, 4, 1, 2, -2);
        gemm(BASE + 32'h100, 4, BASE + 32'h200, 4, C0, 8, 2, 2, 3, 1, 0, 0, "hand vector");
        if ($signed(mem.word_at(C0 + 8)) !== -3 || $signed(mem.word_at(C0 + 12)) !== 16) begin
            failures = failures + 1; $display("FAIL hand vector row 1 in memory");
        end

        mem.stall_pct = 25; mem.max_latency = 16; mem.max_blatency = 12;
        // +quick: small cases only, for fast mutation checks.
        if ($test$plusargs("quick")) begin
            gemm(BASE + 32'h1000, 16, BASE + 32'h2000, 16, C0, 36, 7, 9, 13, -127, 128, 0, "tails");
            gemm(BASE + 32'h100, 4, BASE + 32'h200, 4, C0, 160, 3, 40, 1, 5, -5, 0, "K=1");
            gemm(BASE + 32'h1000, 32, BASE + 32'h2000, 32, CPAGE, 280, 9, 70, 20, 3, -9, 0, "C crosses 4 KiB");
            check_split;
            gemm(BASE + 32'h1000, 8, BASE + 32'h2000, 8, C0, 33 * 4 + 44, 5, 33, 8, -1, 2, 0, "ldc gap");
            gemm(BASE + 32'h1000, 4, BASE + 32'h4000, 4, C0, 100 * 4, 64, 100, 4, 7, -3, 0, "backpressure");
            write_error_case;
        end else begin
        gemm(BASE + 32'h1000, 512, BASE + 32'h40000, 512, C0, 12 * 4, 125, 12, 512, 56, 0, 0, "FC 512");
        gemm(BASE + 32'h1000, 16, BASE + 32'h2000, 16, C0, 36, 7, 9, 13, -127, 128, 0, "tails");
        gemm(BASE + 32'h9000, 2048, BASE + 32'h80000, 2048, C0, 12, 1, 3, 2048, -128, -128, 0, "K=2048 M=1");
        // P x V: P stored with stride 128; C rows 500 bytes apart (ldc > 4N).
        gemm(BASE + 32'h30000, 128, BASE + 32'h50000, 128, C0, 125 * 4, 125, 8, 125, 128, 13, 0, "P x V K=125");
        gemm(BASE + 32'h60000, 64, BASE + 32'h70000, 64, C0, 6 * 4, 128, 6, 64, -22, 11, 0, "Q x Kt M=128");
        gemm(BASE + 32'h100, 4, BASE + 32'h200, 4, C0, 160, 3, 40, 1, 5, -5, 0, "K=1");
        gemm(BASE + 32'h1000, 32, BASE + 32'h2000, 32, CPAGE, 280, 9, 70, 20, 3, -9, 0, "C crosses 4 KiB");
        check_split;
        gemm(BASE + 32'h1000, 8, BASE + 32'h2000, 8, C0, 33 * 4 + 44, 5, 33, 8, -1, 2, 0, "ldc gap");
        // Store-bound: K=8 and M=128, the writer must stop the MAC (ring wraps 2x).
        gemm(BASE + 32'h1000, 8, BASE + 32'h4000, 8, C0, 150 * 4, 128, 150, 8, 7, -3, 0, "backpressure");
        write_error_case;
        end

        if (failures == 0) $display("tb_npu_gemm: PASS");
        else $display("tb_npu_gemm: FAIL (%0d)", failures);
        $finish;
    end

    initial begin #500000000; $display("tb_npu_gemm: TIMEOUT"); $finish; end
endmodule
