`timescale 1ns / 1ps
// Requant table for mode 1, loaded from memory at the start of each run.
//
// In memory every entry is 12 bytes = 3 words: {int32 bias, int32 mult,
// int32 shift}. The reader delivers them in order, so the write side gets
// (entry, word) and stores each word in its own array. Only the low 6 bits
// of shift are kept (valid shifts are -31..30).
//
// Up to 4096 entries (per-channel with N = 4096). Read latency is one cycle.
module npu_quant_table (
    input clk,
    input we,
    input [11:0] waddr,       // entry
    input [1:0] wfield,       // 0 bias, 1 mult, 2 shift
    input [31:0] wdata,
    input [11:0] raddr,
    output reg [31:0] bias,
    output reg [31:0] mult,
    output reg [5:0] shift
);
    reg [31:0] bias_m [0:4095];
    reg [31:0] mult_m [0:4095];
    reg [5:0] shift_m [0:4095];

    always @(posedge clk) begin
        if (we && wfield == 2'd0) bias_m[waddr] <= wdata;
        if (we && wfield == 2'd1) mult_m[waddr] <= wdata;
        if (we && wfield == 2'd2) shift_m[waddr] <= wdata[5:0];
        bias <= bias_m[raddr];
        mult <= mult_m[raddr];
        shift <= shift_m[raddr];
    end
endmodule
