`timescale 1ns / 1ps
// npu_requant against the software emulator, one element per cycle.
// Vectors come from tools/requant_vectors (see the Makefile):
//   acc bias mult shift zp act_min act_max expected
module tb_npu_requant;
    localparam MAX = 400000;
    reg clk = 0;
    always #5 clk = ~clk;

    reg [31:0] acc_m [0:MAX-1], bias_m [0:MAX-1], mult_m [0:MAX-1];
    reg [7:0] shift_m [0:MAX-1], zp_m [0:MAX-1], lo_m [0:MAX-1], hi_m [0:MAX-1], exp_m [0:MAX-1];
    integer count, fd, r;
    reg [1023:0] path;

    initial begin
        if (!$value$plusargs("vec=%s", path)) path = "build/requant_vectors.txt";
        fd = $fopen(path, "r");
        if (fd == 0) begin $display("tb_npu_requant: cannot open vectors"); $finish; end
        count = 0;
        r = 8;
        while (r == 8 && count < MAX) begin
            r = $fscanf(fd, "%h %h %h %h %h %h %h %h\n", acc_m[count], bias_m[count],
                        mult_m[count], shift_m[count], zp_m[count], lo_m[count], hi_m[count],
                        exp_m[count]);
            if (r == 8) count = count + 1;
        end
        $fclose(fd);
    end

    reg in_valid = 0;
    reg [31:0] acc, bias, mult;
    reg [5:0] shift;
    reg [7:0] zp, lo, hi;
    reg [31:0] in_idx;
    wire out_valid;
    wire [7:0] out_byte;
    wire [31:0] out_idx;

    npu_requant #(.TAG(32)) dut (
        .clk(clk), .in_valid(in_valid), .acc(acc), .bias(bias), .mult(mult), .shift(shift),
        .zp(zp), .act_min(lo), .act_max(hi), .in_tag(in_idx),
        .out_valid(out_valid), .out_byte(out_byte), .out_tag(out_idx)
    );

    integer i, checked = 0, wrong = 0;
    always @(posedge clk) if (out_valid) begin
        checked = checked + 1;
        if (out_byte !== exp_m[out_idx]) begin
            wrong = wrong + 1;
            if (wrong <= 10)
                $display("  #%0d acc=%h bias=%h mult=%h shift=%h zp=%h [%h,%h]: got %h, want %h",
                         out_idx, acc_m[out_idx], bias_m[out_idx], mult_m[out_idx],
                         shift_m[out_idx], zp_m[out_idx], lo_m[out_idx], hi_m[out_idx],
                         out_byte, exp_m[out_idx]);
        end
    end

    initial begin
        #1;
        @(negedge clk);
        for (i = 0; i < count; i = i + 1) begin
            in_valid = 1;
            acc = acc_m[i]; bias = bias_m[i]; mult = mult_m[i]; shift = shift_m[i][5:0];
            zp = zp_m[i]; lo = lo_m[i]; hi = hi_m[i]; in_idx = i;
            // a few gaps, so valid bubbles go through too
            @(negedge clk);
            if (i % 97 == 13) begin in_valid = 0; @(negedge clk); end
        end
        in_valid = 0;
        repeat (20) @(negedge clk);
        $display("tb_npu_requant: %0d elements, %0d checked, %0d wrong", count, checked, wrong);
        if (count > 1000 && checked == count && wrong == 0) $display("tb_npu_requant: PASS");
        else $display("tb_npu_requant: FAIL");
        $finish;
    end
endmodule
