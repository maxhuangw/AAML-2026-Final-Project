`timescale 1ns / 1ps
// Requant pipeline for mode 1: one INT32 accumulator in, one INT8 out, every
// cycle, LATENCY cycles later. No stall: the caller only feeds it what it has
// room for downstream.
//
// Bit-exact with npu_emulator.cc (and TFLM without TFLITE_SINGLE_ROUNDING):
//
//   x = acc + bias                                     (int32, wraps)
//   x = x << left_shift          left_shift  = max(shift, 0)
//   x = SaturatingRoundingDoublingHighMul(x, mult)
//   x = RoundingDivideByPOT(x, right_shift)   right_shift = max(-shift, 0)
//   x = x + out_zp
//   C = clamp(x, act_min, act_max)
//
// Stage by stage (each line is one register stage):
//   s1  x1 = acc + bias, split shift into left / right amounts
//   s2  x2 = x1 << left
//   s3  p3 = x2 * mult                    (64-bit, DSP)
//   s4  p4 = p3                           (DSP output register)
//   s5  v5 = p4 + nudge                   nudge = p4 >= 0 ? 2^30 : 1 - 2^30
//   s6  y6 = v5 / 2^31, rounded toward 0  (C++ integer division)
//   s7  r7 = RoundingDivideByPOT(y6, right)
//   s8  out = clamp(r7 + zp, act_min, act_max)
module npu_requant #(
    parameter TAG = 3                 // caller's bits, carried alongside
) (
    input clk,
    input in_valid,
    input [31:0] acc,
    input [31:0] bias,
    input [31:0] mult,
    input [5:0] shift,                // two's complement, -31..30
    input [7:0] zp, act_min, act_max, // signed
    input [TAG-1:0] in_tag,
    output out_valid,
    output [7:0] out_byte,
    output [TAG-1:0] out_tag
);
    localparam LATENCY = 8;

    // valid, tag and the output constants travel with each element
    reg [LATENCY:1] v;
    reg [TAG-1:0] tag [1:LATENCY];
    reg [23:0] k [1:LATENCY];          // {zp, act_min, act_max}
    integer i;
    always @(posedge clk) begin
        v <= {v[LATENCY-1:1], in_valid};
        tag[1] <= in_tag;
        k[1] <= {zp, act_min, act_max};
        for (i = 2; i <= LATENCY; i = i + 1) begin
            tag[i] <= tag[i-1];
            k[i] <= k[i-1];
        end
    end

    // s1
    reg [31:0] x1, m1;
    reg [4:0] left1, right1;
    always @(posedge clk) begin
        x1 <= acc + bias;
        m1 <= mult;
        left1 <= shift[5] ? 5'd0 : shift[4:0];
        right1 <= shift[5] ? 5'd0 - shift[4:0] : 5'd0;   // -shift, 1..31
    end

    // s2
    reg [31:0] x2, m2;
    reg [4:0] right2;
    always @(posedge clk) begin
        x2 <= x1 << left1;
        m2 <= m1;
        right2 <= right1;
    end

    // s3, s4: 32 x 32 signed multiply. Saturates only for MIN * MIN.
    (* use_dsp = "yes" *) reg signed [63:0] p3, p4;
    reg ovf3, ovf4;
    reg [4:0] right3, right4;
    always @(posedge clk) begin
        p3 <= $signed(x2) * $signed(m2);
        ovf3 <= x2 == 32'h8000_0000 && m2 == 32'h8000_0000;
        right3 <= right2;
        p4 <= p3;
        ovf4 <= ovf3;
        right4 <= right3;
    end

    // s5: add the rounding nudge
    reg signed [63:0] v5;
    reg ovf5;
    reg [4:0] right5;
    always @(posedge clk) begin
        v5 <= p4 + (p4[63] ? 64'sd1 - 64'sd1073741824 : 64'sd1073741824);
        ovf5 <= ovf4;
        right5 <= right4;
    end

    // s6: divide by 2^31 rounding toward zero = shift after adding 2^31-1
    // to negative values; keep the low 32 bits (the C++ int32 cast).
    wire signed [63:0] v5_bias = v5 + (v5[63] ? 64'sd2147483647 : 64'sd0);
    reg [31:0] y6;
    reg [4:0] right6;
    always @(posedge clk) begin
        y6 <= ovf5 ? 32'h7FFF_FFFF : v5_bias[62:31];
        right6 <= right5;
    end

    // s7: RoundingDivideByPOT(y6, right6)
    wire [31:0] mask = (32'd1 << right6) - 32'd1;
    wire [31:0] remainder = y6 & mask;
    wire [31:0] threshold = (mask >> 1) + {31'd0, y6[31]};
    // Keep the arithmetic shift in its own signed wire: mixed with an unsigned
    // operand in one expression, >>> would turn into a logical shift.
    wire signed [31:0] y6_s = y6;
    wire signed [31:0] shifted = y6_s >>> right6;
    reg [31:0] r7;
    always @(posedge clk)
        r7 <= shifted + {31'd0, remainder > threshold};

    // s8: zero point, clamp
    wire [7:0] zp7 = k[7][23:16], min7 = k[7][15:8], max7 = k[7][7:0];
    wire signed [31:0] z = $signed(r7) + {{24{zp7[7]}}, zp7};
    wire signed [31:0] lo = {{24{min7[7]}}, min7};
    wire signed [31:0] hi = {{24{max7[7]}}, max7};
    reg [7:0] out_r;
    always @(posedge clk)
        out_r <= z < lo ? min7 : z > hi ? max7 : z[7:0];

    assign out_valid = v[LATENCY];
    assign out_byte = out_r;
    assign out_tag = tag[LATENCY];
endmodule
