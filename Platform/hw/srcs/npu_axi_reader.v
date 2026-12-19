`timescale 1ns / 1ps
// Strided AXI4 read engine. Reads `rows` rows of `row_bytes` bytes each,
// row r starting at base + r*stride, and streams the 32-bit words out in
// order, tagged with their row and word index.
//
// AXI rules it follows:
//   - bursts are INCR, 4-byte beats, at most 256 beats;
//   - a burst never crosses a 4 KiB boundary;
//   - at most MAX_OUTSTANDING read bursts are in flight (block design: 2).
// A row of row_bytes bytes is read as ceil(row_bytes/4) words; bytes past
// row_bytes in the last word are whatever memory holds and the consumer
// ignores them. base and stride must be 4-byte aligned (NPU.v checks).
//
// The address side (AR) and the data side (R) run independently: AR issues
// bursts ahead while R counts returning beats. Data returns in order, so the
// R side can tag every word with its own counters.
module npu_axi_reader #(
    parameter MAX_OUTSTANDING = 2
) (
    input clk,
    input rst_n,

    input start,               // one-cycle pulse; ignored while busy
    input [31:0] base,
    input [31:0] stride,
    input [12:0] rows,         // 1..4096
    input [11:0] row_bytes,    // 1..2048
    output reg busy,
    output reg done,           // one-cycle pulse after the last word
    output reg error,          // some beat had RRESP != OKAY; valid with done

    // word stream (valid/ready)
    output out_valid,
    input out_ready,
    output [31:0] out_data,
    output [12:0] out_row,
    output [9:0] out_word,
    output out_row_last,       // last word of a row
    output out_last,           // last word of the whole transfer

    // AXI4 read channels
    output [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output M_AXI_ARVALID,
    input M_AXI_ARREADY,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    // ---- transfer parameters, captured at start ----
    reg [31:0] stride_r;
    reg [12:0] rows_r;
    reg [9:0] wpr_r;  // words per row, 1..512
    wire [11:0] row_bytes_up = row_bytes + 12'd3;   // row_bytes <= 2048: no overflow
    wire [9:0] wpr_in = row_bytes_up[11:2];

    // ---- address side ----
    reg ar_active;
    reg [31:0] ar_row_addr, ar_addr;
    reg [9:0] ar_words_left;    // words of the current row not yet requested
    reg [12:0] ar_rows_left;    // rows not yet finished requesting, incl. current
    reg arvalid_r;
    reg [7:0] arlen_r;
    reg [8:0] burst_words_r;    // 1..256
    reg [2:0] outstanding;

    // min(words left in row, 256, words before the next 4 KiB boundary).
    // In the START cycle the first burst is sized from the inputs, so ARVALID
    // rises on the next cycle instead of two cycles later.
    wire start_go = start && !busy;
    wire [31:0] a_now = start_go ? base : ar_addr;
    wire [9:0] wl_now = start_go ? wpr_in : ar_words_left;
    wire [10:0] page_words = 11'd1024 - {1'b0, a_now[11:2]};
    wire [10:0] lim0 = wl_now > 10'd256 ? 11'd256 : {1'b0, wl_now};
    wire [10:0] lim = lim0 > page_words ? page_words : lim0;

    wire ar_fire = arvalid_r && M_AXI_ARREADY;
    wire r_fire = M_AXI_RVALID && M_AXI_RREADY;
    wire burst_end = r_fire && M_AXI_RLAST;

    assign M_AXI_ARADDR = ar_addr;
    assign M_AXI_ARLEN = arlen_r;
    assign M_AXI_ARVALID = arvalid_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ar_active <= 0; ar_row_addr <= 0; ar_addr <= 0;
            ar_words_left <= 0; ar_rows_left <= 0;
            arvalid_r <= 0; arlen_r <= 0; burst_words_r <= 0;
        end else if (start_go) begin
            ar_active <= 1;
            ar_row_addr <= base;
            ar_addr <= base;
            ar_words_left <= wpr_in;
            ar_rows_left <= rows;
            arvalid_r <= 1;                 // first burst goes out next cycle
            arlen_r <= lim[7:0] - 8'd1;
            burst_words_r <= lim[8:0];
        end else if (ar_fire) begin
            arvalid_r <= 0;
            if (ar_words_left == {1'b0, burst_words_r}) begin
                // Row fully requested: move to the next row or stop.
                if (ar_rows_left == 1) begin
                    ar_active <= 0;
                end else begin
                    ar_rows_left <= ar_rows_left - 1;
                    ar_row_addr <= ar_row_addr + stride_r;
                    ar_addr <= ar_row_addr + stride_r;
                    ar_words_left <= wpr_r;
                end
            end else begin
                ar_addr <= ar_addr + {21'd0, burst_words_r, 2'b00};
                ar_words_left <= ar_words_left - {1'b0, burst_words_r};
            end
        end else if (ar_active && !arvalid_r &&
                     (outstanding - (burst_end ? 3'd1 : 3'd0)) < MAX_OUTSTANDING) begin
            arvalid_r <= 1;
            arlen_r <= lim[7:0] - 8'd1;
            burst_words_r <= lim[8:0];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) outstanding <= 0;
        else outstanding <= outstanding + (ar_fire ? 3'd1 : 3'd0) - (burst_end ? 3'd1 : 3'd0);
    end

    // ---- data side ----
    reg [12:0] r_row;
    reg [9:0] r_word;
    assign out_row_last = r_word == wpr_r - 10'd1;
    assign out_last = out_row_last && r_row == rows_r - 13'd1;
    assign out_valid = busy && M_AXI_RVALID;
    assign M_AXI_RREADY = busy && out_ready;
    assign out_data = M_AXI_RDATA;
    assign out_row = r_row;
    assign out_word = r_word;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 0; done <= 0; error <= 0;
            stride_r <= 0; rows_r <= 0; wpr_r <= 0;
            r_row <= 0; r_word <= 0;
        end else begin
            done <= 0;
            if (start && !busy) begin
                busy <= 1;
                error <= 0;
                stride_r <= stride;
                rows_r <= rows;
                wpr_r <= wpr_in;
                r_row <= 0;
                r_word <= 0;
            end else if (r_fire) begin
                if (M_AXI_RRESP != 2'b00) error <= 1;
                if (out_row_last) begin
                    r_word <= 0;
                    r_row <= r_row + 1;
                    if (out_last) begin
                        busy <= 0;
                        done <= 1;
                    end
                end else begin
                    r_word <= r_word + 1;
                end
            end
        end
    end
endmodule
