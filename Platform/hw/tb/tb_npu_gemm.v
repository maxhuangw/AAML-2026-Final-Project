`timescale 1ns / 1ps
// Step 5 test: full NPU (decoder + engine + reader + A buffer + MAC) driven by
// CPU-style instructions against the AXI memory model. Every column the MAC
// array emits is compared with sum_k (A[m][k]+a_off) * (B[n][k]+b_off)
// computed here from the same memory bytes.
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

    NPU dut (
        .clk(clk), .rst_n(rst_n), .rs1_i(rs1), .rs2_i(rs2), .NPU_out(out),
        .NPU_start(start), .NPU_done(done), .funct3_i(funct3), .funct7_i(funct7),
        .M_AXI_AWREADY(1'b1), .M_AXI_WREADY(1'b1), .M_AXI_BRESP(2'b00), .M_AXI_BVALID(1'b0),
        .M_AXI_ARADDR(araddr), .M_AXI_ARLEN(arlen), .M_AXI_ARVALID(arvalid),
        .M_AXI_ARREADY(arready), .M_AXI_RID(4'd0), .M_AXI_RDATA(rdata), .M_AXI_RRESP(rresp),
        .M_AXI_RLAST(rlast), .M_AXI_RVALID(rvalid), .M_AXI_RREADY(rready)
    );

    axi_mem_model #(.BASE(BASE), .BYTES(1 << 22)) mem (
        .clk(clk), .rst_n(rst_n), .ARADDR(araddr), .ARLEN(arlen), .ARVALID(arvalid),
        .ARREADY(arready), .RDATA(rdata), .RRESP(rresp), .RLAST(rlast), .RVALID(rvalid),
        .RREADY(rready)
    );

    reg [31:0] result;
    integer wait_cycles;
    task npu(input [2:0] f3, input [31:0] a, input [31:0] b);
        begin
            @(negedge clk);
            funct7 = 32'h40; funct3 = {1'b0, f3}; rs1 = a; rs2 = b; start = 1;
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

    integer t0, cycles;
    task gemm(input [31:0] a, input integer lda, input [31:0] b, input integer ldb,
              input integer m, input integer n, input integer k,
              input integer aoff, input integer boff, input [8*40-1:0] name);
        begin
            j_a = a; j_b = b; j_lda = lda; j_ldb = ldb;
            j_m = m; j_n = n; j_k = k; j_aoff = aoff; j_boff = boff;
            cols_seen = 0; bad_cols = 0; bad_vals = 0; next_n = 0;
            mem.violations = 0;
            npu(0, m, (n << 16) | k);
            npu(1, a, lda);
            npu(2, b, ldb);
            npu(3, BASE + 32'h3F_0000, n * 4);
            npu(4, aoff, boff);
            if (result !== 0) begin failures = failures + 1; $display("FAIL SET_OFFSET %0d", result); end
            t0 = $time;
            npu(6, 0, 0);
            if (result !== 0) begin failures = failures + 1; $display("FAIL START %0d", result); end
            npu(7, 0, 0);
            cycles = ($time - t0) / 10;
            if (result !== 0) begin failures = failures + 1; $display("FAIL WAIT status %0d", result); end
            if (cols_seen !== n) begin
                failures = failures + 1;
                $display("FAIL %0s: %0d columns, want %0d", name, cols_seen, n);
            end
            if (bad_cols) failures = failures + 1;
            if (mem.violations) begin failures = failures + 1; $display("FAIL AXI violations"); end
            npu(7, 2, 0);
            $display("  %0s M=%0d N=%0d K=%0d: %0d cycles (load %0d), %0d wrong values",
                     name, m, n, k, cycles, result, bad_vals);
        end
    endtask

    // Writes a small int8 matrix (rows x cols, row stride ld) into memory.
    task put(input [31:0] addr, input integer ld, input integer r, input integer c,
             input integer v);
        mem.mem[addr - BASE + r * ld + c] = v;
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
        gemm(BASE + 32'h100, 4, BASE + 32'h200, 4, 2, 2, 3, 1, 0, "hand vector");
        if ($signed(dut.u_engine.col_acc[31:0]) !== -9 || $signed(dut.u_engine.col_acc[63:32]) !== 16) begin
            failures = failures + 1; $display("FAIL hand vector last column");
        end

        mem.stall_pct = 25; mem.max_latency = 16;
        // +quick: small cases only, for fast mutation checks.
        if ($test$plusargs("quick")) begin
            gemm(BASE + 32'h1000, 16, BASE + 32'h2000, 16, 7, 9, 13, -127, 128, "tails");
            gemm(BASE + 32'h100, 4, BASE + 32'h200, 4, 3, 40, 1, 5, -5, "K=1");
        end else begin
        gemm(BASE + 32'h1000, 512, BASE + 32'h40000, 512, 125, 12, 512, 56, 0, "FC 512");
        gemm(BASE + 32'h1000, 16, BASE + 32'h2000, 16, 7, 9, 13, -127, 128, "tails");
        gemm(BASE + 32'h9000, 2048, BASE + 32'h80000, 2048, 1, 3, 2048, -128, -128, "K=2048 M=1");
        gemm(BASE + 32'h30000, 128, BASE + 32'h50000, 128, 125, 8, 125, 128, 13, "P x V K=125");
        gemm(BASE + 32'h60000, 64, BASE + 32'h70000, 64, 128, 6, 64, -22, 11, "Q x Kt M=128");
        gemm(BASE + 32'h100, 4, BASE + 32'h200, 4, 3, 40, 1, 5, -5, "K=1");
        end

        if (failures == 0) $display("tb_npu_gemm: PASS");
        else $display("tb_npu_gemm: FAIL (%0d)", failures);
        $finish;
    end

    initial begin #500000000; $display("tb_npu_gemm: TIMEOUT"); $finish; end
endmodule
