`timescale 1ns / 1ps
// Step 2 test: NPU.v instruction decoder, registers and status codes, with
// the real engine on a small memory. Expected values follow npu_emulator.cc / docs/npu-isa.md.
module tb_npu_ctrl;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    reg [31:0] rs1, rs2, funct7;
    reg [3:0] funct3;
    reg start = 0;
    wire [31:0] out;
    wire done;
    integer failures = 0;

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

    // The engine really reads and writes memory: give it a small one at 0.
    wire [31:0] araddr; wire [7:0] arlen; wire arvalid, arready;
    wire [31:0] rdata; wire [1:0] rresp; wire rlast, rvalid, rready;
    wire [31:0] awaddr; wire [7:0] awlen; wire awvalid, awready;
    wire [31:0] wdata; wire [3:0] wstrb; wire wlast, wvalid, wready;
    wire [1:0] bresp; wire bvalid, bready;
    axi_mem_model #(.BASE(32'h0), .BYTES(1 << 16)) mem (
        .clk(clk), .rst_n(rst_n), .ARADDR(araddr), .ARLEN(arlen), .ARVALID(arvalid),
        .ARREADY(arready), .RDATA(rdata), .RRESP(rresp), .RLAST(rlast), .RVALID(rvalid),
        .RREADY(rready),
        .AWADDR(awaddr), .AWLEN(awlen), .AWVALID(awvalid), .AWREADY(awready),
        .WDATA(wdata), .WSTRB(wstrb), .WLAST(wlast), .WVALID(wvalid), .WREADY(wready),
        .BRESP(bresp), .BVALID(bvalid), .BREADY(bready)
    );
    initial mem.max_latency = 20;

    // Issue one instruction the way Backend_top does: a one-cycle start
    // pulse, then wait (stalled) for done. Returns NPU_out and the cycle count.
    reg [31:0] result;
    integer latency;
    task op(input [6:0] f7, input [2:0] f3, input [31:0] a, input [31:0] b);
        begin
            @(negedge clk);
            funct7 = {25'd0, f7}; funct3 = {1'b0, f3}; rs1 = a; rs2 = b; start = 1;
            @(negedge clk);
            start = 0;
            latency = 1;
            while (!done) begin @(negedge clk); latency = latency + 1; end
            result = out;
        end
    endtask
    localparam [9:0] CMD_SHAPE = 10'h201;
    localparam [9:0] CMD_A = 10'h202;
    localparam [9:0] CMD_B = 10'h20a;
    localparam [9:0] CMD_C = 10'h212;
    localparam [9:0] CMD_OFFSET = 10'h203;
    localparam [9:0] CMD_QUANT = 10'h204;
    localparam [9:0] CMD_START = 10'h21d;
    localparam [9:0] CMD_WAIT = 10'h225;

    task npu(input [9:0] opcode, input [31:0] a, input [31:0] b);
        op(opcode[9:3], opcode[2:0], a, b);
    endtask
    task expect_eq(input [31:0] got, input [31:0] want, input [8*48-1:0] what);
        if (got !== want) begin
            failures = failures + 1;
            $display("FAIL %0s: got %0d (0x%08x) want %0d", what, got, got, want);
        end
    endtask

    // A valid 2x2x3 setup.
    task setup_ok;
        begin
            npu(CMD_SHAPE, 2, (2 << 16) | 3);
            npu(CMD_A, 32'h1000, 4);
            npu(CMD_B, 32'h2000, 4);
            npu(CMD_C, 32'h3000, 16);
            npu(CMD_OFFSET, 0, 0);
        end
    endtask

    initial begin
        rs1 = 0; rs2 = 0; funct3 = 0; funct7 = 0;
        repeat (3) @(negedge clk);
        rst_n = 1;

        // Reset state: WAIT reports OK, configuration instructions reply OK quickly.
        npu(CMD_WAIT, 0, 0); expect_eq(result, 0, "WAIT after reset");
        setup_ok;
        expect_eq(result, 0, "SET_OFFSET ok");
        if (latency > 3) begin failures = failures + 1; $display("FAIL SET latency %0d", latency); end

        // START errors, same order and codes as the emulator's CheckErrors.
        npu(CMD_SHAPE, 0, (2 << 16) | 3); npu(CMD_START, 0, 0); expect_eq(result, 2, "M=0 -> BAD_SHAPE");
        npu(CMD_WAIT, 0, 0); expect_eq(result, 2, "WAIT after rejected START");
        npu(CMD_SHAPE, 129, (2 << 16) | 3); npu(CMD_START, 0, 0); expect_eq(result, 2, "M=129");
        npu(CMD_SHAPE, 2, (2 << 16) | 2049); npu(CMD_START, 0, 0); expect_eq(result, 2, "K=2049");
        npu(CMD_SHAPE, 2, (4097 << 16) | 3); npu(CMD_START, 0, 0); expect_eq(result, 2, "N=4097");
        setup_ok; npu(CMD_A, 32'h1001, 4); npu(CMD_START, 0, 0); expect_eq(result, 3, "misaligned A");
        setup_ok; npu(CMD_B, 32'h2000, 6); npu(CMD_START, 0, 0); expect_eq(result, 3, "misaligned ldb");
        setup_ok; npu(CMD_C, 32'h3000, 4); npu(CMD_START, 0, 0); expect_eq(result, 6, "ldc < N*4");
        setup_ok; npu(CMD_A, 32'h1000, 0); npu(CMD_START, 0, 0); expect_eq(result, 6, "lda < K");
        setup_ok; npu(CMD_START, 2, 0); expect_eq(result, 4, "bad mode");
        // mode 1 checks (they reject, so nothing starts here; tb_npu_vectors
        // runs real mode 1 STARTs)
        npu(CMD_QUANT, 32'h4002, 32'h7F80_0000); npu(CMD_START, 1, 0); expect_eq(result, 3, "mode 1 misaligned table");
        npu(CMD_QUANT, 32'h4000, 32'hFB05_0000); npu(CMD_START, 1, 0); expect_eq(result, 6, "mode 1 act_min > act_max");

        // SET_OFFSET range: rejected values keep the old ones.
        npu(CMD_OFFSET, 32'd129, 0); expect_eq(result, 6, "offset 129");
        npu(CMD_OFFSET, -32'sd129, 0); expect_eq(result, 6, "offset -129");
        npu(CMD_OFFSET, 32'd128, -32'sd128); expect_eq(result, 0, "offset 128/-128");
        expect_eq(dut.a_off_r, 128, "a_off kept");
        npu(CMD_OFFSET, 32'd200, 0);
        expect_eq(dut.a_off_r, 128, "a_off unchanged after reject");

        // Unknown funct7 and WAIT selector.
        op(7'h41, 1, 0, 0); expect_eq(result, 4, "invalid funct7/funct3 pair");
        op(7'h05, 0, 100, 200); expect_eq(result, 305, "scalar platform test");
        npu(CMD_WAIT, 9, 0); expect_eq(result, 4, "WAIT selector 9");

        // A good START runs in the background.
        setup_ok;
        npu(CMD_START, 0, 0); expect_eq(result, 0, "START ok");
        npu(CMD_WAIT, 1, 0); expect_eq(result, 32'h8000_0000, "POLL busy");
        npu(CMD_SHAPE, 5, 5); expect_eq(result, 1, "SET while busy -> BUSY");
        expect_eq(dut.m_r, 2, "M unchanged while busy");
        npu(CMD_START, 0, 0); expect_eq(result, 1, "START while busy -> BUSY");
        npu(CMD_WAIT, 0, 0); expect_eq(result, 0, "WAIT blocks until done");
        if (latency < 5) begin failures = failures + 1; $display("FAIL WAIT did not block (%0d)", latency); end
        npu(CMD_WAIT, 1, 0); expect_eq(result, 0, "POLL after done");
        npu(CMD_WAIT, 3, 0);
        if (result == 0) begin failures = failures + 1; $display("FAIL compute cycle counter is 0"); end

        // WAIT issued exactly when the engine finishes must see the new status.
        setup_ok;
        npu(CMD_START, 0, 0);
        // Make the stub finish with an error so old (OK) and new status differ.
        force dut.u_engine.status = 32'd5;
        wait (dut.engine_done);
        #1;  // start is sampled on the next edge, while engine_done is still high
        funct7 = {25'd0, CMD_WAIT[9:3]}; funct3 = {1'b0, CMD_WAIT[2:0]}; rs1 = 0; rs2 = 0; start = 1;
        @(posedge clk); #1 start = 0;
        while (!done) @(negedge clk);
        expect_eq(out, 5, "WAIT in the done cycle sees new status");
        release dut.u_engine.status;

        if (failures == 0) $display("tb_npu_ctrl: PASS");
        else $display("tb_npu_ctrl: FAIL (%0d)", failures);
        $finish;
    end

    initial begin #200000; $display("tb_npu_ctrl: TIMEOUT"); $finish; end
endmodule
