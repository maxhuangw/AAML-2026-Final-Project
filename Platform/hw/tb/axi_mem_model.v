`timescale 1ns / 1ps
// Behavioural AXI4 slave memory for NPU tests (read channels; the write
// channels are added in step 6). It stalls at random, returns data after a
// random latency, accepts up to QDEPTH bursts, and counts rule violations:
//   - unaligned ARADDR, bursts crossing a 4 KiB boundary, addresses out of range.
// Bytes in [err_lo, err_hi) answer with SLVERR.
module axi_mem_model #(
    parameter [31:0] BASE = 32'h6000_0000,
    parameter BYTES = 1 << 22,
    parameter QDEPTH = 4
) (
    input clk,
    input rst_n,
    input [31:0] ARADDR,
    input [7:0] ARLEN,
    input ARVALID,
    output reg ARREADY,
    output reg [31:0] RDATA,
    output reg [1:0] RRESP,
    output reg RLAST,
    output reg RVALID,
    input RREADY
);
    reg [7:0] mem [0:BYTES-1];

    // Knobs the testbench may change between transfers.
    integer stall_pct = 0;       // chance (0..100) of not being ready / not sending
    integer max_latency = 0;     // extra cycles before the first beat of a burst
    reg [31:0] err_lo = 0, err_hi = 0;

    // Observations.
    integer violations = 0;
    integer max_outstanding = 0;
    integer bursts = 0;

    reg [31:0] q_addr [0:QDEPTH-1];
    reg [7:0] q_len [0:QDEPTH-1];
    integer q_head = 0, q_count = 0;
    integer beat = 0, wait_cycles = 0;
    reg [31:0] cur;

    function [31:0] word_at(input [31:0] a);
        integer o;
        begin
            o = a - BASE;
            word_at = {mem[o + 3], mem[o + 2], mem[o + 1], mem[o]};
        end
    endfunction

    function chance(input integer pct);
        chance = ($urandom % 100) < pct;
    endfunction

    always @(posedge clk or negedge rst_n) begin : model
        integer tail;
        if (!rst_n) begin
            ARREADY <= 0; RVALID <= 0; RLAST <= 0; RRESP <= 0; RDATA <= 0;
            q_head = 0; q_count = 0; beat = 0; wait_cycles = 0;
        end else begin
            // ---- R: finish the beat the master just took ----
            if (RVALID && RREADY) begin
                RVALID <= 0;
                if (beat == q_len[q_head]) begin
                    beat = 0;
                    q_head = (q_head + 1) % QDEPTH;
                    q_count = q_count - 1;
                    wait_cycles = max_latency > 0 ? $urandom % (max_latency + 1) : 0;
                end else begin
                    beat = beat + 1;
                end
            end

            // ---- AR: accept a request ----
            if (ARVALID && ARREADY) begin
                if (ARADDR[1:0] != 0) violations = violations + 1;
                if ((ARADDR & 32'hFFF) + (ARLEN + 1) * 4 > 4096) begin
                    violations = violations + 1;
                    $display("axi_mem_model: burst crosses 4 KiB: addr=%08x len=%0d", ARADDR, ARLEN);
                end
                if (ARADDR < BASE || ARADDR + (ARLEN + 1) * 4 > BASE + BYTES) begin
                    violations = violations + 1;
                    $display("axi_mem_model: out of range: addr=%08x len=%0d", ARADDR, ARLEN);
                end
                tail = (q_head + q_count) % QDEPTH;
                q_addr[tail] = ARADDR;
                q_len[tail] = ARLEN;
                if (q_count == 0) wait_cycles = max_latency > 0 ? $urandom % (max_latency + 1) : 0;
                q_count = q_count + 1;
                bursts = bursts + 1;
                if (q_count > max_outstanding) max_outstanding = q_count;
            end
            ARREADY <= q_count < QDEPTH && !chance(stall_pct);

            // ---- R: offer the next beat (held until accepted) ----
            if (!(RVALID && !RREADY)) begin
                if (q_count > 0 && wait_cycles > 0) begin
                    wait_cycles = wait_cycles - 1;
                end else if (q_count > 0 && !chance(stall_pct)) begin
                    cur = q_addr[q_head] + beat * 4;
                    RVALID <= 1;
                    RDATA <= word_at(cur);
                    RLAST <= beat == q_len[q_head];
                    RRESP <= (cur >= err_lo && cur < err_hi) ? 2'b10 : 2'b00;
                end
            end
        end
    end
endmodule
