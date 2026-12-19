`timescale 1ns / 1ps
// Behavioural AXI4 slave memory for NPU tests. It stalls at random, answers
// after a random latency, accepts up to QDEPTH bursts per direction, and
// counts rule violations:
//   - unaligned AR/AW address, bursts crossing a 4 KiB boundary, addresses
//     out of range, WLAST not on the beat AWLEN says.
// Reads of bytes in [err_lo, err_hi) answer SLVERR. A write burst touching
// [werr_lo, werr_hi) answers SLVERR in BRESP and its data is dropped.
// W beats are accepted only for a burst whose AW was accepted already.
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
    input RREADY,
    input [31:0] AWADDR,
    input [7:0] AWLEN,
    input AWVALID,
    output reg AWREADY,
    input [31:0] WDATA,
    input [3:0] WSTRB,
    input WLAST,
    input WVALID,
    output reg WREADY,
    output reg [1:0] BRESP,
    output reg BVALID,
    input BREADY
);
    reg [7:0] mem [0:BYTES-1];

    // Knobs the testbench may change between transfers.
    integer stall_pct = 0;       // chance (0..100) of not being ready / not sending
    integer max_latency = 0;     // extra cycles before the first beat of a burst
    reg [31:0] err_lo = 0, err_hi = 0;
    reg [31:0] werr_lo = 0, werr_hi = 0;
    integer max_blatency = 0;    // extra cycles before a B response

    // Observations.
    integer violations = 0;
    integer max_outstanding = 0;
    integer bursts = 0;
    integer wbursts = 0;
    integer w_outstanding = 0;   // AW accepted, B not yet delivered
    integer max_w_outstanding = 0;
    integer wbeats = 0;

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

    // ---- write side ----
    reg [31:0] aw_addr [0:QDEPTH-1];
    reg [7:0] aw_len [0:QDEPTH-1];
    reg aw_bad [0:QDEPTH-1];
    integer aw_head = 0, aw_count = 0, w_beat = 0;
    reg [1:0] b_resp_q [0:QDEPTH-1];
    integer b_head = 0, b_count = 0, b_wait = 0;
    reg [31:0] wa;

    always @(posedge clk or negedge rst_n) begin : wmodel
        integer tail, i;
        if (!rst_n) begin
            AWREADY <= 0; WREADY <= 0; BVALID <= 0; BRESP <= 0;
            aw_head = 0; aw_count = 0; w_beat = 0; b_head = 0; b_count = 0; b_wait = 0;
            w_outstanding = 0;
        end else begin
            // ---- B: finish a response ----
            if (BVALID && BREADY) begin
                BVALID <= 0;
                w_outstanding = w_outstanding - 1;
            end

            // ---- W: take a beat for the burst at the head ----
            if (WVALID && WREADY) begin
                wa = aw_addr[aw_head] + w_beat * 4;
                wbeats = wbeats + 1;
                if (WLAST !== (w_beat == aw_len[aw_head])) begin
                    violations = violations + 1;
                    $display("axi_mem_model: WLAST=%0d on beat %0d of AWLEN %0d", WLAST, w_beat, aw_len[aw_head]);
                end
                if (!aw_bad[aw_head] && wa >= BASE && wa + 4 <= BASE + BYTES)
                    for (i = 0; i < 4; i = i + 1)
                        if (WSTRB[i]) mem[wa - BASE + i] = WDATA[8*i +: 8];
                if (w_beat == aw_len[aw_head]) begin
                    tail = (b_head + b_count) % QDEPTH;
                    b_resp_q[tail] = aw_bad[aw_head] ? 2'b10 : 2'b00;
                    if (b_count == 0) b_wait = max_blatency > 0 ? $urandom % (max_blatency + 1) : 0;
                    b_count = b_count + 1;
                    w_beat = 0;
                    aw_head = (aw_head + 1) % QDEPTH;
                    aw_count = aw_count - 1;
                end else begin
                    w_beat = w_beat + 1;
                end
            end

            // ---- AW: accept a request ----
            if (AWVALID && AWREADY) begin
                if (AWADDR[1:0] != 0) violations = violations + 1;
                if ((AWADDR & 32'hFFF) + (AWLEN + 1) * 4 > 4096) begin
                    violations = violations + 1;
                    $display("axi_mem_model: write burst crosses 4 KiB: addr=%08x len=%0d", AWADDR, AWLEN);
                end
                if (AWADDR < BASE || AWADDR + (AWLEN + 1) * 4 > BASE + BYTES) begin
                    violations = violations + 1;
                    $display("axi_mem_model: write out of range: addr=%08x len=%0d", AWADDR, AWLEN);
                end
                tail = (aw_head + aw_count) % QDEPTH;
                aw_addr[tail] = AWADDR;
                aw_len[tail] = AWLEN;
                aw_bad[tail] = AWADDR < werr_hi && AWADDR + (AWLEN + 1) * 4 > werr_lo;
                aw_count = aw_count + 1;
                wbursts = wbursts + 1;
                w_outstanding = w_outstanding + 1;
                if (w_outstanding > max_w_outstanding) max_w_outstanding = w_outstanding;
            end
            AWREADY <= aw_count + b_count < QDEPTH && !chance(stall_pct);
            WREADY <= aw_count > 0 && !chance(stall_pct);
            // WREADY is registered: if the head burst just ended and nothing
            // follows, the master must not see a stale WREADY.
            if (aw_count == 0) WREADY <= 0;

            // ---- B: offer the next response ----
            if (!(BVALID && !BREADY)) begin
                if (b_count > 0 && b_wait > 0) begin
                    b_wait = b_wait - 1;
                end else if (b_count > 0 && !chance(stall_pct)) begin
                    BVALID <= 1;
                    BRESP <= b_resp_q[b_head];
                    b_head = (b_head + 1) % QDEPTH;
                    b_count = b_count - 1;
                    if (b_count > 0) b_wait = max_blatency > 0 ? $urandom % (max_blatency + 1) : 0;
                end
            end
        end
    end
endmodule
