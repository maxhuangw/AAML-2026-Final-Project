`timescale 1ns / 1ps
// MAC array: computes one column of C at a time.
//
// The weight row B[n][0..K) arrives as 32-bit words from npu_axi_reader.
// A serializer turns each word into bytes, one byte (one k) per cycle, and
// broadcasts it to all ROWS lanes. Lane m multiplies it by A'[m][k] from the
// A buffer and accumulates. After k = K-1 the ROWS accumulators are column n
// of C and appear on col_acc with a one-cycle col_valid pulse.
//
// Pipeline (one cycle per stage):
//   S0 serializer: k, B[n][k]          -> A buffer read address k/4
//   S1 BRAM read;  B' = B + b_off
//   S2 a2[m] = lane k%4 of row m        (9-bit A + a_off, from the A buffer)
//   S3 p3[m] = a2[m] * b2               (9 x 9 -> 18-bit, DSP48)
//   S4 acc[m] = (k == 0 ? 0 : acc[m]) + p3[m]
//   S5 col_valid: acc holds column n for exactly this cycle; the C buffer
//      copies all ROWS accumulators in this one cycle (no output register).
module npu_mac #(
    parameter ROWS = 128
) (
    input clk,
    input rst_n,
    input [11:0] k_total,          // K, 1..2048, constant during a run
    input [8:0] b_off,             // -128..128

    // weight words from the reader
    input in_valid,
    output in_ready,
    input [31:0] in_data,
    input [12:0] in_row,           // n
    input [9:0] in_word,           // k / 4
    input in_row_last,

    // A buffer read port
    output [8:0] abuf_raddr,
    input [ROWS*36-1:0] abuf_rdata,

    // flow control from the C side: a new column may start only when ok
    input col_start_ok,
    output [12:0] next_col,
    output col_start,              // pulse: the first byte of a column enters S0

    output col_valid,              // col_acc is column col_n in this cycle only
    output [12:0] col_n,
    output [ROWS*32-1:0] col_acc,
    output busy
);
    // ---- S0: serializer ----
    reg have;
    reg [31:0] wdata;
    reg [10:0] wbase_k;            // k of byte 0 of the held word
    reg [2:0] nbytes;              // valid bytes in the held word, 1..4
    reg [1:0] idx;                 // next byte to emit
    reg [12:0] n_r;

    wire [10:0] k_now = wbase_k + {9'd0, idx};
    wire emit = have && (k_now != 0 || col_start_ok);
    assign col_start = emit && k_now == 0;
    wire word_end = emit && ({1'b0, idx} == nbytes - 3'd1);
    assign in_ready = !have || word_end;
    wire in_fire = in_valid && in_ready;
    assign next_col = n_r;

    wire [2:0] tail_bytes = k_total[1:0] == 2'd0 ? 3'd4 : {1'b0, k_total[1:0]};

    reg [7:0] cur_byte;
    always @(*) begin
        case (idx)
            2'd0: cur_byte = wdata[7:0];
            2'd1: cur_byte = wdata[15:8];
            2'd2: cur_byte = wdata[23:16];
            default: cur_byte = wdata[31:24];
        endcase
    end

    reg v0, first0, last0;
    reg [10:0] k0;
    reg [7:0] b0;
    reg [12:0] n0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            have <= 0; wdata <= 0; wbase_k <= 0; nbytes <= 0; idx <= 0; n_r <= 0;
            v0 <= 0; first0 <= 0; last0 <= 0; k0 <= 0; b0 <= 0; n0 <= 0;
        end else begin
            v0 <= emit;
            if (emit) begin
                k0 <= k_now;
                b0 <= cur_byte;
                first0 <= k_now == 0;
                last0 <= {1'b0, k_now} == k_total - 12'd1;
                n0 <= n_r;
            end
            if (in_fire) begin
                have <= 1;
                wdata <= in_data;
                wbase_k <= {in_word[8:0], 2'b00};
                nbytes <= in_row_last ? tail_bytes : 3'd4;
                idx <= 0;
                n_r <= in_row;
            end else if (emit) begin
                if (word_end) have <= 0;
                else idx <= idx + 2'd1;
            end
        end
    end

    assign abuf_raddr = k0[10:2];

    // ---- S1 ----
    reg v1, first1, last1;
    reg [1:0] lane1;
    reg signed [8:0] b1;
    reg [12:0] n1;
    // ---- S2 ----
    reg v2, first2, last2;
    reg signed [8:0] b2;
    reg [12:0] n2;
    // ---- S3 ----
    reg v3, first3, last3;
    reg [12:0] n3;
    // ---- S4 ----
    reg last4;
    reg [12:0] n4;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 0; first1 <= 0; last1 <= 0; lane1 <= 0; b1 <= 0; n1 <= 0;
            v2 <= 0; first2 <= 0; last2 <= 0; b2 <= 0; n2 <= 0;
            v3 <= 0; first3 <= 0; last3 <= 0; n3 <= 0;
            last4 <= 0; n4 <= 0;
        end else begin
            v1 <= v0; first1 <= first0; last1 <= last0; lane1 <= k0[1:0];
            b1 <= $signed({b0[7], b0}) + $signed(b_off); n1 <= n0;
            v2 <= v1; first2 <= first1; last2 <= last1; b2 <= b1; n2 <= n1;
            v3 <= v2; first3 <= first2; last3 <= last2; n3 <= n2;
            last4 <= v3 && last3; n4 <= n3;
        end
    end
    assign col_valid = last4;
    assign col_n = n4;

    // ---- per-row datapath ----
    genvar m;
    generate
        for (m = 0; m < ROWS; m = m + 1) begin : g_lane
            reg signed [8:0] a2;
            (* use_dsp = "yes" *) reg signed [17:0] p3;
            reg signed [31:0] acc;
            // Lane slices are read inside the clocked block, not through a
            // per-lane wire: 128 continuous part-selects of the 4608-bit bus
            // made Icarus about 25x slower. The hardware is the same.
            always @(posedge clk) begin
                case (lane1)
                    2'd0: a2 <= abuf_rdata[m*36 + 0 +: 9];
                    2'd1: a2 <= abuf_rdata[m*36 + 9 +: 9];
                    2'd2: a2 <= abuf_rdata[m*36 + 18 +: 9];
                    default: a2 <= abuf_rdata[m*36 + 27 +: 9];
                endcase
                p3 <= a2 * b2;
                // Written as load-or-accumulate so Vivado packs the multiply
                // and the accumulator into one DSP48 (OPMODE Z = 0 or P).
                // "(first ? 0 : acc) + p" maps to two DSPs per lane.
                if (v3) acc <= first3 ? {{14{p3[17]}}, p3} : acc + {{14{p3[17]}}, p3};
            end
            assign col_acc[m*32 +: 32] = acc;
        end
    endgenerate

    assign busy = have || v0 || v1 || v2 || v3 || last4;
endmodule
