`timescale 1ns / 1ps
// GEMM engine: the controller that sequences one NPU START.
//
//   IDLE --start--> LOAD_Q  : mode 1 only: reader reads the requant table
//                             (1, N or M entries of 12 bytes) into
//                             npu_quant_table
//        --table done (or mode 0)--> LOAD_A
//                           : reader reads A (M rows x K bytes, stride lda)
//                             and every word goes to the A buffer
//        --A done-> COMPUTE : reader reads B (N rows x K bytes, stride ldb)
//                             and every word goes to the MAC array, which
//                             emits one column of C per row of B
//        --B done and MAC empty--> STORE : the writer finishes the last tile
//        --every B response back--> DONE : report status
//
// Columns go from the MAC into the C buffer (npu_c_buffer) and from there to
// memory through npu_axi_writer, which runs during COMPUTE too. If the
// writer falls behind, col_start_ok stops the MAC at the next column.
//
// Cycle counters (WAIT 2/3/4): load = LOAD_A, compute = COMPUTE (including
// stalls caused by the writer), store = STORE (the write tail after compute).
// The table load counts as load.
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
    input [31:0] quant_addr,
    input [7:0] quant_flags,        // bit0 per-channel, bit1 per-row
    input [7:0] out_zp, act_min, act_max,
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
    localparam ROWS = 128;
    localparam [2:0] IDLE = 3'd0, LOAD_A = 3'd1, COMPUTE = 3'd2, STORE = 3'd3, LOAD_Q = 3'd4;
    localparam [31:0] ST_OK = 0, ST_AXI_ERR = 5;

    reg [2:0] state;
    reg axi_err;
    reg rd_done_seen;
    // Run parameters captured at start (NPU.v may not change them while busy,
    // but keeping a copy makes the engine self-contained).
    reg [11:0] k_r;
    reg [8:0] b_off_r, a_off_r;
    assign busy = state != IDLE;

    // ---- reader ----
    reg rd_start;
    reg [31:0] rd_base, rd_stride;
    reg [12:0] rd_rows;
    reg [11:0] rd_row_bytes;
    wire rd_busy, rd_done, rd_error;
    wire out_valid, out_row_last, out_last;
    wire out_ready;
    wire [31:0] out_data;
    wire [12:0] out_row;
    wire [9:0] out_word;

    npu_axi_reader u_reader (
        .clk(clk), .rst_n(rst_n),
        .start(rd_start), .base(rd_base), .stride(rd_stride), .rows(rd_rows),
        .row_bytes(rd_row_bytes), .busy(rd_busy), .done(rd_done), .error(rd_error),
        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data),
        .out_row(out_row), .out_word(out_word), .out_row_last(out_row_last),
        .out_last(out_last),
        .M_AXI_ARADDR(M_AXI_ARADDR), .M_AXI_ARLEN(M_AXI_ARLEN),
        .M_AXI_ARVALID(M_AXI_ARVALID), .M_AXI_ARREADY(M_AXI_ARREADY),
        .M_AXI_RDATA(M_AXI_RDATA), .M_AXI_RRESP(M_AXI_RRESP),
        .M_AXI_RLAST(M_AXI_RLAST), .M_AXI_RVALID(M_AXI_RVALID),
        .M_AXI_RREADY(M_AXI_RREADY)
    );

    // ---- A buffer ----
    wire [8:0] abuf_raddr;
    wire [ROWS*36-1:0] abuf_rdata;
    wire mac_in_ready;
    assign out_ready = (state == LOAD_A || state == LOAD_Q) ? 1'b1 :
                       (state == COMPUTE && mac_in_ready);

    // ---- requant table (mode 1) ----
    // Table entries: per-row M, per-channel N, per-tensor 1.
    wire per_channel = quant_flags[0];
    wire per_row = quant_flags[0] && quant_flags[1];
    wire [12:0] q_entries = per_row ? {5'd0, m} : per_channel ? n : 13'd1;
    wire [11:0] q_raddr;
    wire [31:0] q_bias, q_mult;
    wire [5:0] q_shift;

    npu_quant_table u_qtable (
        .clk(clk),
        .we(state == LOAD_Q && out_valid),
        .waddr(out_row[11:0]), .wfield(out_word[1:0]), .wdata(out_data),
        .raddr(q_raddr), .bias(q_bias), .mult(q_mult), .shift(q_shift)
    );

    npu_a_buffer #(.ROWS(ROWS)) u_abuf (
        .clk(clk), .a_off(a_off_r),
        .wr_valid(state == LOAD_A && out_valid && out_ready),
        .wr_row(out_row[6:0]), .wr_word(out_word[8:0]), .wr_data(out_data),
        .rd_addr(abuf_raddr), .rd_data(abuf_rdata)
    );

    // ---- MAC array ----
    wire mac_busy;
    wire col_valid, col_start, col_start_ok;
    wire [12:0] col_n, next_col;
    wire [ROWS*32-1:0] col_acc;

    npu_mac #(.ROWS(ROWS)) u_mac (
        .clk(clk), .rst_n(rst_n), .k_total(k_r), .b_off(b_off_r),
        .in_valid(state == COMPUTE && out_valid), .in_ready(mac_in_ready),
        .in_data(out_data), .in_row(out_row), .in_word(out_word),
        .in_row_last(out_row_last),
        .abuf_raddr(abuf_raddr), .abuf_rdata(abuf_rdata),
        .col_start_ok(col_start_ok), .next_col(next_col), .col_start(col_start),
        .col_valid(col_valid), .col_n(col_n), .col_acc(col_acc), .busy(mac_busy)
    );

    // ---- C buffer + writer ----
    wire [6:0] cbuf_row;
    wire [5:0] cbuf_slot;
    wire [31:0] cbuf_data;
    wire wr_idle, wr_error;
    reg wr_start;

    npu_c_buffer #(.ROWS(ROWS)) u_cbuf (
        .clk(clk), .wr_en(col_valid), .wr_slot(col_n[5:0]), .wr_data(col_acc),
        .rd_row(cbuf_row), .rd_slot(cbuf_slot), .rd_data(cbuf_data)
    );

    npu_axi_writer u_writer (
        .clk(clk), .rst_n(rst_n), .start(wr_start),
        .c_addr(c_addr), .ldc(ldc), .rows(m), .cols(n),
        .mode_requant(mode_requant), .per_channel(per_channel), .per_row(per_row),
        .out_zp(out_zp), .act_min(act_min), .act_max(act_max),
        .q_addr(q_raddr), .q_bias(q_bias), .q_mult(q_mult), .q_shift(q_shift),
        .col_start(col_start), .col_land(col_valid), .col_start_ok(col_start_ok),
        .buf_row(cbuf_row), .buf_slot(cbuf_slot), .buf_data(cbuf_data),
        .idle(wr_idle), .error(wr_error),
        .M_AXI_AWADDR(M_AXI_AWADDR), .M_AXI_AWLEN(M_AXI_AWLEN),
        .M_AXI_AWVALID(M_AXI_AWVALID), .M_AXI_AWREADY(M_AXI_AWREADY),
        .M_AXI_WDATA(M_AXI_WDATA), .M_AXI_WSTRB(M_AXI_WSTRB), .M_AXI_WLAST(M_AXI_WLAST),
        .M_AXI_WVALID(M_AXI_WVALID), .M_AXI_WREADY(M_AXI_WREADY),
        .M_AXI_BRESP(M_AXI_BRESP), .M_AXI_BVALID(M_AXI_BVALID), .M_AXI_BREADY(M_AXI_BREADY)
    );

    // ---- controller ----
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE; axi_err <= 0; rd_done_seen <= 0;
            k_r <= 0; a_off_r <= 0; b_off_r <= 0;
            rd_start <= 0; rd_base <= 0; rd_stride <= 0; rd_rows <= 0; rd_row_bytes <= 0;
            wr_start <= 0;
            done <= 0; status <= ST_OK;
            cyc_load <= 0; cyc_compute <= 0; cyc_store <= 0;
        end else begin
            rd_start <= 0;
            wr_start <= 0;
            done <= 0;
            case (state)
                IDLE: if (start) begin
                    k_r <= k; a_off_r <= a_off; b_off_r <= b_off;
                    if (mode_requant) begin
                        // table: one 12-byte row per entry
                        rd_base <= quant_addr; rd_stride <= 32'd12; rd_rows <= q_entries;
                        rd_row_bytes <= 12'd12;
                        state <= LOAD_Q;
                    end else begin
                        rd_base <= a_addr; rd_stride <= lda; rd_rows <= {5'd0, m};
                        rd_row_bytes <= k;
                        state <= LOAD_A;
                    end
                    rd_start <= 1;
                    wr_start <= 1;
                    axi_err <= 0;
                    cyc_load <= 0; cyc_compute <= 0; cyc_store <= 0;
                end
                LOAD_Q: begin
                    cyc_load <= cyc_load + 1;
                    if (rd_done) begin
                        if (rd_error) axi_err <= 1;
                        rd_base <= a_addr; rd_stride <= lda; rd_rows <= {5'd0, m};
                        rd_row_bytes <= k_r;
                        rd_start <= 1;
                        state <= LOAD_A;
                    end
                end
                LOAD_A: begin
                    cyc_load <= cyc_load + 1;
                    if (rd_done) begin
                        if (rd_error) axi_err <= 1;
                        rd_base <= b_addr; rd_stride <= ldb; rd_rows <= n;
                        rd_start <= 1;
                        rd_done_seen <= 0;
                        state <= COMPUTE;
                    end
                end
                COMPUTE: begin
                    cyc_compute <= cyc_compute + 1;
                    if (rd_done) begin
                        rd_done_seen <= 1;
                        if (rd_error) axi_err <= 1;
                    end
                    // rd_start is still high in the first COMPUTE cycle, so the
                    // reader is idle-but-starting then; rd_done_seen guards it.
                    if (rd_done_seen && !mac_busy) state <= STORE;
                end
                STORE: begin
                    cyc_store <= cyc_store + 1;
                    if (wr_idle) begin
                        done <= 1;
                        status <= (axi_err || wr_error) ? ST_AXI_ERR : ST_OK;
                        state <= IDLE;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end

endmodule
