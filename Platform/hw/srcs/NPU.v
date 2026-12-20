`timescale 1ns / 1ps
// NPU top level: instruction decoder, configuration registers and status.
// The contract is docs/npu-isa.md; Platform/sw/project/npu_emulator.cc is
// its executable model and must agree with this file instruction by
// instruction. The GEMM datapath lives in npu_engine.v.
//
// CPU handshake (see Backend_top.v): NPU_start pulses for one cycle with
// rs1/rs2/funct3/funct7 already registered; the CPU stalls until NPU_done
// pulses, and takes NPU_out in that cycle.
module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,
    // B Channel
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,
    // AR Channel
    output [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output M_AXI_ARVALID,
    input M_AXI_ARREADY,
    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    // ---- constants (keep in step with npu_isa.h) ----
    localparam [9:0] OP_PLATFORM_TEST = {7'h05, 3'd0},
                     OP_SET_SHAPE = {7'h40, 3'd1},
                     OP_SET_A = {7'h40, 3'd2},
                     OP_SET_B = {7'h41, 3'd2},
                     OP_SET_C = {7'h42, 3'd2},
                     OP_SET_OFFSET = {7'h40, 3'd3},
                     OP_SET_QUANT = {7'h40, 3'd4},
                     OP_START = {7'h43, 3'd5},
                     OP_WAIT = {7'h44, 3'd5};
    localparam [31:0] ST_OK = 0, ST_BUSY = 1, ST_BAD_SHAPE = 2, ST_BAD_ALIGN = 3,
                      ST_BAD_OP = 4, ST_BAD_ARG = 6;  // AXI_ERR (5) comes from the engine
    localparam [31:0] POLL_BUSY = 32'h8000_0000;
    // Modes this hardware implements: 0 (raw int32) and 1 (requant to int8).
    localparam SUPPORTS_REQUANT = 1;

    // ---- configuration registers (reset to zero, like the emulator) ----
    reg [31:0] m_r, n_r, k_r;
    reg [31:0] a_r, b_r, c_r, lda_r, ldb_r, ldc_r;
    reg signed [31:0] a_off_r, b_off_r;
    reg [31:0] quant_r;
    reg [7:0] out_zp_r, flags_r, act_min_r, act_max_r;
    reg [31:0] status_r;

    // ---- engine ----
    reg engine_start_r;
    reg engine_mode_r;
    wire engine_busy, engine_done;
    wire [31:0] engine_status;
    wire [31:0] cyc_load, cyc_compute, cyc_store;

    // ---- decode ----
    wire [9:0] op = {funct7_i[6:0], funct3_i[2:0]};
    wire valid_fields = funct7_i[31:7] == 0 && !funct3_i[3];
    wire valid_gemm_op = op == OP_SET_SHAPE || op == OP_SET_A ||
                         op == OP_SET_B || op == OP_SET_C ||
                         op == OP_SET_OFFSET || op == OP_SET_QUANT ||
                         op == OP_START || op == OP_WAIT;
    wire busy = engine_busy || engine_start_r;
    // status_r updates on the edge after engine_done; forward it so a WAIT in
    // the done cycle does not read the previous status.
    wire [31:0] cur_status = engine_done ? engine_status : status_r;

    // START validation, in the emulator's order: mode, shape, alignment,
    // strides, requant arguments.
    wire mode_requant = rs1_i == 32'd1;
    wire mode_ok = rs1_i == 32'd0 || (SUPPORTS_REQUANT && mode_requant);
    wire shape_ok = m_r >= 1 && m_r <= 128 && n_r >= 1 && n_r <= 4096 &&
                    k_r >= 1 && k_r <= 2048;
    wire align_ok = a_r[1:0] == 0 && b_r[1:0] == 0 && c_r[1:0] == 0 &&
                    lda_r[1:0] == 0 && ldb_r[1:0] == 0 && ldc_r[1:0] == 0 &&
                    (!mode_requant || quant_r[1:0] == 0);
    wire [31:0] row_bytes = mode_requant ? n_r : (n_r << 2);
    wire stride_ok = lda_r >= k_r && ldb_r >= k_r && ldc_r >= row_bytes;
    wire act_ok = !mode_requant || $signed(act_min_r) <= $signed(act_max_r);
    wire [31:0] start_check =
        !mode_ok   ? ST_BAD_OP :
        !shape_ok  ? ST_BAD_SHAPE :
        !align_ok  ? ST_BAD_ALIGN :
        !stride_ok ? ST_BAD_ARG :
        !act_ok    ? ST_BAD_ARG : ST_OK;

    wire signed [31:0] rs1_s = rs1_i, rs2_s = rs2_i;
    wire offset_ok = rs1_s >= -128 && rs1_s <= 128 && rs2_s >= -128 && rs2_s <= 128;

    // A WAIT(0) that arrives while the engine runs is held here; the CPU
    // stays stalled until the engine finishes.
    reg wait_pending_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_r <= 0; n_r <= 0; k_r <= 0;
            a_r <= 0; b_r <= 0; c_r <= 0; lda_r <= 0; ldb_r <= 0; ldc_r <= 0;
            a_off_r <= 0; b_off_r <= 0;
            quant_r <= 0; out_zp_r <= 0; flags_r <= 0; act_min_r <= 0; act_max_r <= 0;
            status_r <= ST_OK;
            engine_start_r <= 0; engine_mode_r <= 0;
            wait_pending_r <= 0;
            NPU_out <= 0; NPU_done <= 0;
        end else begin
            NPU_done <= 0;
            engine_start_r <= 0;
            if (engine_done) status_r <= engine_status;

            if (wait_pending_r) begin
                if (engine_done) begin
                    wait_pending_r <= 0;
                    NPU_out <= engine_status;
                    NPU_done <= 1;
                end
            end else if (NPU_start) begin
                NPU_done <= 1;
                NPU_out <= ST_OK;
                if (valid_fields && op == OP_PLATFORM_TEST) begin
                    NPU_out <= rs1_i + rs2_i + 32'd5;
                end else if (!valid_fields || !valid_gemm_op) begin
                    NPU_out <= ST_BAD_OP;
                end else if (op == OP_WAIT) begin
                    case (rs1_i)
                        32'd0: if (busy) begin
                                   NPU_done <= 0;
                                   wait_pending_r <= 1;
                               end else NPU_out <= cur_status;
                        32'd1: NPU_out <= busy ? POLL_BUSY : cur_status;
                        32'd2: NPU_out <= cyc_load;
                        32'd3: NPU_out <= cyc_compute;
                        32'd4: NPU_out <= cyc_store;
                        default: NPU_out <= ST_BAD_OP;
                    endcase
                end else if (busy) begin
                    NPU_out <= ST_BUSY;
                end else begin
                    case (op)
                        OP_SET_SHAPE: begin
                            m_r <= rs1_i;
                            n_r <= {16'd0, rs2_i[31:16]};
                            k_r <= {16'd0, rs2_i[15:0]};
                        end
                        OP_SET_A: begin a_r <= rs1_i; lda_r <= rs2_i; end
                        OP_SET_B: begin b_r <= rs1_i; ldb_r <= rs2_i; end
                        OP_SET_C: begin c_r <= rs1_i; ldc_r <= rs2_i; end
                        OP_SET_OFFSET:
                            if (offset_ok) begin a_off_r <= rs1_s; b_off_r <= rs2_s; end
                            else NPU_out <= ST_BAD_ARG;
                        OP_SET_QUANT: begin
                            quant_r <= rs1_i;
                            out_zp_r <= rs2_i[7:0];
                            flags_r <= rs2_i[15:8];
                            act_min_r <= rs2_i[23:16];
                            act_max_r <= rs2_i[31:24];
                        end
                        OP_START: begin
                            NPU_out <= start_check;
                            status_r <= start_check;
                            if (start_check == ST_OK) begin
                                engine_start_r <= 1;
                                engine_mode_r <= mode_requant;
                            end
                        end
                        default: NPU_out <= ST_BAD_OP;
                    endcase
                end
            end
        end
    end

    npu_engine u_engine (
        .clk(clk), .rst_n(rst_n),
        .start(engine_start_r), .mode_requant(engine_mode_r),
        .m(m_r[7:0]), .n(n_r[12:0]), .k(k_r[11:0]),
        .a_addr(a_r), .lda(lda_r), .b_addr(b_r), .ldb(ldb_r), .c_addr(c_r), .ldc(ldc_r),
        .a_off(a_off_r[8:0]), .b_off(b_off_r[8:0]),
        .quant_addr(quant_r), .quant_flags(flags_r),
        .out_zp(out_zp_r), .act_min(act_min_r), .act_max(act_max_r),
        .busy(engine_busy), .done(engine_done), .status(engine_status),
        .cyc_load(cyc_load), .cyc_compute(cyc_compute), .cyc_store(cyc_store),
        .M_AXI_AWADDR(M_AXI_AWADDR), .M_AXI_AWLEN(M_AXI_AWLEN), .M_AXI_AWVALID(M_AXI_AWVALID),
        .M_AXI_AWREADY(M_AXI_AWREADY),
        .M_AXI_WDATA(M_AXI_WDATA), .M_AXI_WSTRB(M_AXI_WSTRB), .M_AXI_WLAST(M_AXI_WLAST),
        .M_AXI_WVALID(M_AXI_WVALID), .M_AXI_WREADY(M_AXI_WREADY),
        .M_AXI_BRESP(M_AXI_BRESP), .M_AXI_BVALID(M_AXI_BVALID), .M_AXI_BREADY(M_AXI_BREADY),
        .M_AXI_ARADDR(M_AXI_ARADDR), .M_AXI_ARLEN(M_AXI_ARLEN), .M_AXI_ARVALID(M_AXI_ARVALID),
        .M_AXI_ARREADY(M_AXI_ARREADY),
        .M_AXI_RDATA(M_AXI_RDATA), .M_AXI_RRESP(M_AXI_RRESP), .M_AXI_RLAST(M_AXI_RLAST),
        .M_AXI_RVALID(M_AXI_RVALID), .M_AXI_RREADY(M_AXI_RREADY)
    );

    // Fixed AXI attributes: 4-byte beats, incrementing bursts.
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_ARSIZE  = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;
endmodule
