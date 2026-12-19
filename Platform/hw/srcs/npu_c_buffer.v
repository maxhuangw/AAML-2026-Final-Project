`timescale 1ns / 1ps
// C buffer: a ring of DEPTH columns of C, one small LUTRAM per row.
//
// The MAC array finishes all ROWS values of a column in the same cycle, so
// every row needs its own write port: row m is a DEPTH x 32 distributed RAM
// and all of them are written together at slot n % DEPTH.
//
// The writer reads one value per cycle (row rd_row, slot rd_slot) because C is
// stored row-major in memory: C[m][n0..n0+31] is one contiguous burst.
//
//            slot:  0  1  2 ... 63          (column n lives in slot n % 64)
//   row   0  mem: [ .  .  .  ...  . ]  <- all rows written in one cycle
//   row   1  mem: [ .  .  .  ...  . ]
//   ...
//   row 127  mem: [ .  .  .  ...  . ]  -> rd_data = row rd_row, slot rd_slot
module npu_c_buffer #(
    parameter ROWS = 128,
    parameter DEPTH_LOG2 = 6
) (
    input clk,
    input wr_en,
    input [DEPTH_LOG2-1:0] wr_slot,
    input [ROWS*32-1:0] wr_data,
    input [6:0] rd_row,
    input [DEPTH_LOG2-1:0] rd_slot,
    output [31:0] rd_data           // combinational (LUTRAM read + row mux)
);
    wire [ROWS*32-1:0] rows_out;

    genvar m;
    generate
        for (m = 0; m < ROWS; m = m + 1) begin : g_row
            (* ram_style = "distributed" *) reg [31:0] mem [0:(1 << DEPTH_LOG2) - 1];
            always @(posedge clk)
                if (wr_en) mem[wr_slot] <= wr_data[m*32 +: 32];
            assign rows_out[m*32 +: 32] = mem[rd_slot];
        end
    endgenerate

    assign rd_data = rows_out[rd_row*32 +: 32];
endmodule
