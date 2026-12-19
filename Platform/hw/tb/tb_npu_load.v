`timescale 1ns / 1ps
// Steps 3-4 test.
//   Part 1: npu_axi_reader against the AXI memory model: every word arrives in
//           order with the right row/word tags, AXI rules hold, at most two
//           bursts are in flight, errors are reported.
//   Part 2: reader -> npu_a_buffer: after loading A, every row's BRAM holds
//           A[m][k] + a_off as 9-bit values.
module tb_npu_load;
    localparam [31:0] BASE = 32'h6000_0000;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;
    integer failures = 0;

    // ---- reader ----
    reg rd_start = 0;
    reg [31:0] rd_base, rd_stride;
    reg [12:0] rd_rows;
    reg [11:0] rd_bytes;
    wire rd_busy, rd_done, rd_error;
    wire out_valid, out_row_last, out_last;
    reg out_ready;
    wire [31:0] out_data;
    wire [12:0] out_row;
    wire [9:0] out_word;
    wire [31:0] araddr; wire [7:0] arlen; wire arvalid, arready;
    wire [31:0] rdata; wire [1:0] rresp; wire rlast, rvalid, rready;

    npu_axi_reader dut (
        .clk(clk), .rst_n(rst_n), .start(rd_start), .base(rd_base), .stride(rd_stride),
        .rows(rd_rows), .row_bytes(rd_bytes), .busy(rd_busy), .done(rd_done), .error(rd_error),
        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data), .out_row(out_row),
        .out_word(out_word), .out_row_last(out_row_last), .out_last(out_last),
        .M_AXI_ARADDR(araddr), .M_AXI_ARLEN(arlen), .M_AXI_ARVALID(arvalid),
        .M_AXI_ARREADY(arready), .M_AXI_RDATA(rdata), .M_AXI_RRESP(rresp),
        .M_AXI_RLAST(rlast), .M_AXI_RVALID(rvalid), .M_AXI_RREADY(rready)
    );

    axi_mem_model #(.BASE(BASE), .BYTES(1 << 22)) mem (
        .clk(clk), .rst_n(rst_n), .ARADDR(araddr), .ARLEN(arlen), .ARVALID(arvalid),
        .ARREADY(arready), .RDATA(rdata), .RRESP(rresp), .RLAST(rlast), .RVALID(rvalid),
        .RREADY(rready)
    );

    // ---- A buffer, fed by the reader in part 2 ----
    reg load_mode = 0;
    reg [8:0] a_off = 0;
    reg [8:0] abuf_raddr = 0;
    wire [128*36-1:0] abuf_rdata;
    npu_a_buffer abuf (
        .clk(clk), .a_off(a_off),
        .wr_valid(load_mode && out_valid && out_ready), .wr_row(out_row[6:0]),
        .wr_word(out_word[8:0]), .wr_data(out_data),
        .rd_addr(abuf_raddr), .rd_data(abuf_rdata)
    );

    // ---- stream checker (part 1) ----
    integer exp_row, exp_word, words_seen, done_pulses, ready_pct;
    reg check_en = 0;
    reg [31:0] want;
    always @(posedge clk) begin
        if (rd_done) done_pulses = done_pulses + 1;
        if (check_en && out_valid && out_ready) begin
            want = mem.word_at(rd_base + exp_row * rd_stride + exp_word * 4);
            if (out_row !== exp_row || out_word !== exp_word || out_data !== want) begin
                failures = failures + 1;
                if (failures < 10)
                    $display("FAIL word: got row %0d word %0d data %08x, want row %0d word %0d data %08x",
                             out_row, out_word, out_data, exp_row, exp_word, want);
            end
            if (out_row_last !== (exp_word == (rd_bytes + 3) / 4 - 1) ||
                out_last !== (out_row_last && exp_row == rd_rows - 1)) begin
                failures = failures + 1;
                if (failures < 10) $display("FAIL last flags at row %0d word %0d", exp_row, exp_word);
            end
            words_seen = words_seen + 1;
            if (exp_word == (rd_bytes + 3) / 4 - 1) begin exp_word = 0; exp_row = exp_row + 1; end
            else exp_word = exp_word + 1;
        end
    end
    always @(negedge clk) out_ready = load_mode ? 1'b1 : (($urandom % 100) < ready_pct);

    task check(input cond, input [8*64-1:0] what);
        if (!cond) begin failures = failures + 1; $display("FAIL %0s", what); end
    endtask

    // Runs one transfer and checks it. Returns the cycle count in `cycles`.
    integer cycles;
    task transfer(input [31:0] base, input [31:0] stride, input integer rows,
                  input integer bytes, input integer expect_error);
        begin
            @(negedge clk);
            rd_base = base; rd_stride = stride; rd_rows = rows; rd_bytes = bytes;
            exp_row = 0; exp_word = 0; words_seen = 0; done_pulses = 0;
            mem.violations = 0; mem.max_outstanding = 0;
            check_en = !load_mode;
            rd_start = 1;
            @(negedge clk) rd_start = 0;
            cycles = 1;
            while (!rd_done) begin
                @(negedge clk);
                cycles = cycles + 1;
                if (cycles > 2000000) begin $display("FAIL transfer hung"); $finish; end
            end
            @(negedge clk);
            check_en = 0;
            if (!load_mode)
                check(words_seen == rows * ((bytes + 3) / 4), "word count");
            check(done_pulses == 1, "exactly one done pulse");
            check(rd_error == expect_error, "error flag");
            check(mem.violations == 0, "AXI rule violations");
            check(mem.max_outstanding <= 2, "more than 2 bursts in flight");
            check(!rd_busy, "busy after done");
        end
    endtask

    // Expected 9-bit value of A[m][k] + off.
    function [8:0] a9(input [31:0] base, input [31:0] lda, input integer m, input integer k,
                      input [8:0] off);
        reg [7:0] b;
        begin
            b = mem.mem[base - BASE + m * lda + k];
            a9 = {b[7], b} + off;
        end
    endfunction

    task load_and_verify_a(input [31:0] base, input [31:0] lda, input integer m_rows,
                           input integer k, input [8:0] off);
        integer m, kk, bad;
        reg [8:0] got;
        begin
            a_off = off;
            load_mode = 1;
            transfer(base, lda, m_rows, k, 0);
            repeat (2) @(negedge clk);   // let the write register drain
            load_mode = 0;
            bad = 0;
            for (kk = 0; kk < k; kk = kk + 1) begin
                abuf_raddr = kk / 4;
                @(negedge clk); @(negedge clk);
                for (m = 0; m < m_rows; m = m + 1) begin
                    got = abuf_rdata[m * 36 + (kk % 4) * 9 +: 9];
                    if (got !== a9(base, lda, m, kk, off)) begin
                        bad = bad + 1;
                        if (bad < 5) $display("FAIL A[%0d][%0d]: got %0d want %0d", m, kk,
                                              $signed(got), $signed(a9(base, lda, m, kk, off)));
                    end
                end
            end
            if (bad) failures = failures + 1;
            $display("  A load M=%0d K=%0d off=%0d: %0d cycles, %0d mismatches",
                     m_rows, k, $signed(off), cycles, bad);
        end
    endtask

    integer i;
    initial begin
        for (i = 0; i < (1 << 22); i = i + 1) mem.mem[i] = $urandom;
        ready_pct = 100;
        repeat (3) @(negedge clk);
        rst_n = 1;

        $display("Part 1: reader");
        // Ideal memory, consumer always ready: should approach 1 word per cycle.
        transfer(BASE + 32'h1000, 512, 125, 512, 0);
        $display("  125 x 512 B, no stalls: %0d cycles for %0d words", cycles, 125 * 128);
        check(cycles < 125 * 128 * 11 / 10, "throughput below 90% with no stalls");

        mem.stall_pct = 30; mem.max_latency = 20; ready_pct = 70;
        transfer(BASE + 32'h100, 4, 1, 3, 0);                    // 1 row, 3 bytes
        transfer(BASE + 32'h0FF0, 2048 + 64, 3, 2048, 0);        // rows cross 4 KiB
        transfer(BASE + 32'h3004, 128, 125, 125, 0);             // P: 125 B rows, stride 128
        transfer(BASE + 32'h20000, 2048, 300, 2048, 0);          // weight-like stream
        $display("  300 x 2048 B with stalls: %0d cycles, max %0d bursts in flight",
                 cycles, mem.max_outstanding);
        check(mem.max_outstanding == 2, "never overlapped two bursts");
        transfer(BASE + 32'h7FC, 4, 1, 2048, 0);                 // one long row across 4 KiB

        mem.err_lo = BASE + 32'h50000 + 600; mem.err_hi = mem.err_lo + 4;
        transfer(BASE + 32'h50000, 512, 4, 512, 1);              // one bad beat
        mem.err_lo = 0; mem.err_hi = 0;
        transfer(BASE + 32'h50000, 512, 4, 512, 0);              // error flag clears

        $display("Part 2: A buffer");
        mem.stall_pct = 20; mem.max_latency = 10;
        load_and_verify_a(BASE + 32'h1000, 512, 125, 512, 9'sd56);     // FC, zA = -56
        load_and_verify_a(BASE + 32'h9000, 2048, 128, 2048, -9'sd128); // biggest A
        load_and_verify_a(BASE + 32'hA0004, 16, 3, 13, 9'd128);       // K not a multiple of 4
        load_and_verify_a(BASE + 32'hB0000, 128, 125, 125, 9'd0);     // P with stride 128

        if (failures == 0) $display("tb_npu_load: PASS");
        else $display("tb_npu_load: FAIL (%0d)", failures);
        $finish;
    end
endmodule
