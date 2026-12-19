`timescale 1ns / 1ps
// GEMM engine. STEP 2 STUB: it only models busy/done timing so the decoder
// in NPU.v can be tested; AXI stays idle. Steps 3-6 replace the body with
// the A loader, the MAC array and the C writer.
module npu_engine (
    input clk,
    input rst_n,
    input start,
    input mode_requant,
    input [7:0] m,
    input [12:0] n,
    input [11:0] k,
    input [31:0] a_addr, lda, b_addr, ldb, c_addr, ldc,
    input [8:0] a_off, b_off,
    output busy,
    output reg done,
    output reg [31:0] status,
    output reg [31:0] cyc_load, cyc_compute, cyc_store,

    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,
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
    reg [15:0] count_r;
    assign busy = count_r != 0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            count_r <= 0; done <= 0; status <= 0;
            cyc_load <= 0; cyc_compute <= 0; cyc_store <= 0;
        end else begin
            done <= 0;
            if (start) begin
                count_r <= 16'd20;
                cyc_compute <= 0;
            end else if (count_r != 0) begin
                count_r <= count_r - 1;
                cyc_compute <= cyc_compute + 1;
                if (count_r == 1) begin
                    done <= 1;
                    status <= 0;
                end
            end
        end
    end

    assign M_AXI_AWADDR = 0; assign M_AXI_AWLEN = 0; assign M_AXI_AWVALID = 0;
    assign M_AXI_WDATA = 0; assign M_AXI_WSTRB = 4'hF; assign M_AXI_WLAST = 0;
    assign M_AXI_WVALID = 0; assign M_AXI_BREADY = 1;
    assign M_AXI_ARADDR = 0; assign M_AXI_ARLEN = 0; assign M_AXI_ARVALID = 0;
    assign M_AXI_RREADY = 1;
endmodule
