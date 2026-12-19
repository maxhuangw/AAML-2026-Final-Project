`timescale 1ns / 1ps
// A buffer: row m of A lives in its own 512 x 36-bit BRAM18, so all rows can
// be read in the same cycle.
//
// Write side (loading A): one 32-bit word per cycle from npu_axi_reader,
// tagged with its row and word index. The four INT8 bytes get a_off added
// and are stored as four 9-bit values in one 36-bit entry; only the BRAM of
// that row is written.
//
// Read side (computing): one shared word address for every row; row m's
// 36-bit entry appears on rd_data[m*36 +: 36] one cycle later.
//
// Capacity: 128 rows x 512 entries x 4 values = 128 x 2048 = M x K maximum.
module npu_a_buffer #(
    parameter ROWS = 128
) (
    input clk,
    input [8:0] a_off,            // -128..128, two's complement 9-bit

    input wr_valid,
    input [6:0] wr_row,           // 0..127
    input [8:0] wr_word,          // 0..511 (k / 4)
    input [31:0] wr_data,         // {A[k+3], A[k+2], A[k+1], A[k]}

    input [8:0] rd_addr,
    output [ROWS*36-1:0] rd_data
);
    // Byte + offset. INT8 (-128..127) + offset (-128..128) fits in 9 bits.
    function [8:0] add_off(input [7:0] b, input [8:0] off);
        add_off = {b[7], b} + off;
    endfunction

    // One register stage before the BRAMs: the write enable fans out to
    // every row, so keep that decode off the AXI data path.
    reg wr_valid_r;
    reg [6:0] wr_row_r;
    reg [8:0] wr_word_r;
    reg [35:0] wr_data_r;
    always @(posedge clk) begin
        wr_valid_r <= wr_valid;
        wr_row_r <= wr_row;
        wr_word_r <= wr_word;
        wr_data_r <= {add_off(wr_data[31:24], a_off), add_off(wr_data[23:16], a_off),
                      add_off(wr_data[15:8], a_off), add_off(wr_data[7:0], a_off)};
    end

    genvar m;
    generate
        for (m = 0; m < ROWS; m = m + 1) begin : g_row
            npu_a_row_bram u_row (
                .clk(clk),
                .we(wr_valid_r && wr_row_r == m),
                .waddr(wr_word_r),
                .wdata(wr_data_r),
                .raddr(rd_addr),
                .rdata(rd_data[m*36 +: 36])
            );
        end
    endgenerate
endmodule

// One row of A: 512 x 36 bits, simple dual port, synchronous read.
// Vivado infers exactly one RAMB18E1 in SDP mode from this.
module npu_a_row_bram (
    input clk,
    input we,
    input [8:0] waddr,
    input [35:0] wdata,
    input [8:0] raddr,
    output reg [35:0] rdata
);
    (* ram_style = "block" *) reg [35:0] mem [0:511];
    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule
