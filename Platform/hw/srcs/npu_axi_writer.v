`timescale 1ns / 1ps
// AXI writer for C.
//   mode 0: int32, C[m][n] at c_addr + m*ldc + 4*n
//   mode 1: int8 after requant, C[m][n] at c_addr + m*ldc + n
//
// Columns of C arrive from the MAC array one at a time and are kept in the
// C buffer, a ring of 2 tiles x 32 columns. A tile is written to memory row
// by row, so each row of a tile is one contiguous run of up to 32 words:
//
//   tile 0 = columns 0..31, tile 1 = 32..63, tile 2 = 64..95 (ring slot 0..31)
//
//   memory:  row 0: |C[0][0..31]|C[0][32..63]| ...      one burst per box
//            row 1: |C[1][0..31]|C[1][32..63]| ...      (split in two if it
//            ...                                         crosses 4 KiB)
//
// Three independent parts:
//   AW walker  issues one burst per (tile, row) piece, at most MAX_OUTSTANDING
//              bursts without a B response, and pushes each length to lenq.
//   W walker   reads the buffer in the same order (tile, row, word) into a
//              small FIFO; WLAST comes from the length at the head of lenq.
//              When it has read a whole tile, that tile's slots are freed.
//   B          counts responses; any BRESP != OKAY sets error.
//
// Flow control to the MAC: a column may start only if its slot is free,
// i.e. (columns started - columns freed) < 64. The MAC never overwrites a
// column that has not been read.
//
// A tile is written only after all its columns have landed (row 0 of the
// tile needs the last column). The MAC can fill the other tile meanwhile.
//
// mode 1: the W walker still reads one accumulator per cycle, but sends it
// through npu_requant (with its bias/mult/shift from the requant table) and
// packs 4 results into one word. A row of a tile is then up to 32 bytes =
// 8 words; its last word may be partial, and WSTRB covers only the real
// bytes. A word's FIFO slot is reserved when its first byte is issued, so
// the pipeline never has to stall.
module npu_axi_writer #(
    parameter MAX_OUTSTANDING = 2     // block design: NUM_WRITE_OUTSTANDING = 2
) (
    input clk,
    input rst_n,
    input start,                    // pulse, with the run parameters below
    input [31:0] c_addr,
    input [31:0] ldc,
    input [7:0] rows,               // M, 1..128
    input [12:0] cols,              // N, 1..4096
    input mode_requant,             // 1: int8 output through npu_requant
    input per_channel, per_row,     // requant table index: n, m, or 0
    input [7:0] out_zp, act_min, act_max,

    // requant table read port (one-cycle latency)
    output [11:0] q_addr,
    input [31:0] q_bias, q_mult,
    input [5:0] q_shift,

    // MAC side
    input col_start,                // a column starts (enters the MAC)
    input col_land,                 // a column is written into the buffer
    output col_start_ok,

    // C buffer read port
    output [6:0] buf_row,
    output [5:0] buf_slot,
    input [31:0] buf_data,

    output idle,                    // every column written and acknowledged
    output reg error,               // some BRESP was not OKAY (sticky per run)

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
    output M_AXI_BREADY
);

    reg [31:0] c_addr_r, ldc_r;
    reg [7:0] rows_r;
    reg [12:0] cols_r;
    reg mode_r, per_channel_r, per_row_r;
    reg [7:0] zp_r, min_r, max_r;

    // ---- column accounting ----
    reg [12:0] started, landed, freed;
    wire [12:0] in_ring = started - freed;
    assign col_start_ok = in_ring < 13'd64;

    // Width of a tile with `left` columns still to go: min(32, left).
    function [5:0] tile_width(input [12:0] left);
        tile_width = left > 13'd32 ? 6'd32 : left[5:0];
    endfunction
    // Words in one row of a tile that is `tw` columns wide.
    function [5:0] tile_words(input requant, input [5:0] tw);
        tile_words = requant ? (tw + 6'd3) >> 2 : tw;
    endfunction
    // Bytes from one tile to the next: 32 columns of 4 or 1 bytes.
    wire [31:0] tile_step = mode_r ? 32'd32 : 32'd128;

    // ---- AW walker ----
    reg aw_active;
    reg [12:0] aw_n0;
    reg [5:0] aw_tw;
    reg [7:0] aw_m;
    reg [31:0] aw_tile_base, aw_row_addr, aw_addr;
    reg [5:0] aw_words_left;
    reg awvalid_r;
    reg [7:0] awlen_r;
    reg [5:0] aw_burst_r;
    reg [2:0] outstanding;

    wire [13:0] aw_tile_end = {1'b0, aw_n0} + {8'd0, aw_tw};
    wire aw_tile_ready = {1'b0, landed} >= aw_tile_end;
    wire [10:0] page_words = 11'd1024 - {1'b0, aw_addr[11:2]};
    wire [5:0] aw_lim = {5'd0, aw_words_left} > page_words ? page_words[5:0] : aw_words_left;

    wire aw_fire = awvalid_r && M_AXI_AWREADY;
    wire b_fire = M_AXI_BVALID && M_AXI_BREADY;
    assign M_AXI_AWADDR = aw_addr;
    assign M_AXI_AWLEN = awlen_r;
    assign M_AXI_AWVALID = awvalid_r;
    assign M_AXI_BREADY = 1'b1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            c_addr_r <= 0; ldc_r <= 0; rows_r <= 0; cols_r <= 0;
            mode_r <= 0; per_channel_r <= 0; per_row_r <= 0;
            zp_r <= 0; min_r <= 0; max_r <= 0;
            aw_active <= 0; aw_n0 <= 0; aw_tw <= 0; aw_m <= 0;
            aw_tile_base <= 0; aw_row_addr <= 0; aw_addr <= 0; aw_words_left <= 0;
            awvalid_r <= 0; awlen_r <= 0; aw_burst_r <= 0;
        end else if (start) begin
            c_addr_r <= c_addr; ldc_r <= ldc; rows_r <= rows; cols_r <= cols;
            mode_r <= mode_requant; per_channel_r <= per_channel;
            per_row_r <= per_channel && per_row;
            zp_r <= out_zp; min_r <= act_min; max_r <= act_max;
            aw_active <= 1;
            aw_n0 <= 0;
            aw_tw <= tile_width(cols);
            aw_m <= 0;
            aw_tile_base <= c_addr; aw_row_addr <= c_addr; aw_addr <= c_addr;
            aw_words_left <= tile_words(mode_requant, tile_width(cols));
        end else if (aw_fire) begin
            awvalid_r <= 0;
            if (aw_words_left == aw_burst_r) begin
                // This row of the tile is fully requested.
                if (aw_m == rows_r - 8'd1) begin
                    // Tile done: next tile starts 32 columns later.
                    aw_m <= 0;
                    aw_n0 <= aw_n0 + 13'd32;
                    aw_tw <= tile_width(cols_r - aw_n0 - 13'd32);
                    aw_words_left <= tile_words(mode_r, tile_width(cols_r - aw_n0 - 13'd32));
                    aw_tile_base <= aw_tile_base + tile_step;
                    aw_row_addr <= aw_tile_base + tile_step;
                    aw_addr <= aw_tile_base + tile_step;
                    if (aw_tile_end >= {1'b0, cols_r}) aw_active <= 0;
                end else begin
                    aw_m <= aw_m + 8'd1;
                    aw_row_addr <= aw_row_addr + ldc_r;
                    aw_addr <= aw_row_addr + ldc_r;
                    aw_words_left <= tile_words(mode_r, aw_tw);
                end
            end else begin
                aw_addr <= aw_addr + {24'd0, aw_burst_r, 2'b00};
                aw_words_left <= aw_words_left - aw_burst_r;
            end
        end else if (aw_active && aw_tile_ready && !awvalid_r &&
                     (outstanding - (b_fire ? 3'd1 : 3'd0)) < MAX_OUTSTANDING) begin
            awvalid_r <= 1;
            awlen_r <= {2'd0, aw_lim} - 8'd1;
            aw_burst_r <= aw_lim;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) outstanding <= 0;
        else outstanding <= outstanding + (aw_fire ? 3'd1 : 3'd0) - (b_fire ? 3'd1 : 3'd0);
    end

    // ---- burst lengths, AW -> W (never more than MAX_OUTSTANDING entries) ----
    reg [7:0] lenq [0:3];
    reg [1:0] lq_head, lq_tail;
    reg [2:0] lq_count;
    reg [7:0] w_beat;
    wire w_fire = M_AXI_WVALID && M_AXI_WREADY;
    wire w_last = w_beat == lenq[lq_head];

    // ---- W walker: buffer -> FIFO ----
    reg w_active;
    reg [12:0] w_n0;
    reg [5:0] w_tw;
    reg [7:0] w_m;
    reg [4:0] w_j;
    wire [13:0] w_tile_end = {1'b0, w_n0} + {8'd0, w_tw};
    wire w_tile_ready = {1'b0, landed} >= w_tile_end;

    // FIFO of {WSTRB, WDATA}. mode 0 keeps at most 4 words in it (as before);
    // mode 1 counts reserved words too and may use all 8.
    reg [35:0] fifo [0:7];
    reg [2:0] f_head, f_tail;
    reg [3:0] f_count;
    wire f_pop = w_fire;

    // mode 0: one word per accumulator, straight from the buffer
    wire raw_push = !mode_r && w_active && w_tile_ready && (f_count < 4'd4 || f_pop);

    // mode 1: issue one accumulator into the requant pipeline
    reg [3:0] inflight;                 // words reserved, not yet in the FIFO
    wire word_first = w_j[1:0] == 2'd0;
    wire word_end = w_j[1:0] == 2'd3 || {1'b0, w_j} == w_tw - 6'd1;
    wire rq_issue = mode_r && w_active && w_tile_ready &&
                    (!word_first || f_count + inflight < 4'd8);
    wire advance = mode_r ? rq_issue : raw_push;

    assign buf_row = w_m[6:0];
    assign buf_slot = {w_n0[5], w_j};
    wire [12:0] q_n = w_n0 + {8'd0, w_j};
    assign q_addr = per_row_r ? {5'd0, w_m[6:0]} : per_channel_r ? q_n[11:0] : 12'd0;

    // s0: the accumulator waits one cycle for its table entry
    reg s0_valid;
    reg [31:0] s0_acc;
    reg [2:0] s0_tag;                   // {last byte of the word, byte lane}
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_valid <= 0; s0_acc <= 0; s0_tag <= 0;
        end else begin
            s0_valid <= rq_issue;
            s0_acc <= buf_data;
            s0_tag <= {word_end, w_j[1:0]};
        end
    end

    wire rq_valid;
    wire [7:0] rq_byte;
    wire [2:0] rq_tag;
    npu_requant #(.TAG(3)) u_requant (
        .clk(clk), .in_valid(s0_valid), .acc(s0_acc),
        .bias(q_bias), .mult(q_mult), .shift(q_shift),
        .zp(zp_r), .act_min(min_r), .act_max(max_r), .in_tag(s0_tag),
        .out_valid(rq_valid), .out_byte(rq_byte), .out_tag(rq_tag)
    );

    // pack bytes into words
    reg [31:0] pk_data;
    reg [3:0] pk_strb;
    wire [31:0] pk_data_n = pk_data | ({24'd0, rq_byte} << {rq_tag[1:0], 3'b000});
    wire [3:0] pk_strb_n = pk_strb | (4'd1 << rq_tag[1:0]);
    wire pk_push = rq_valid && rq_tag[2];

    wire f_push = raw_push || pk_push;
    wire [35:0] f_in = mode_r ? {pk_strb_n, pk_data_n} : {4'hF, buf_data};

    assign M_AXI_WDATA = fifo[f_head][31:0];
    assign M_AXI_WSTRB = fifo[f_head][35:32];
    assign M_AXI_WLAST = w_last;
    assign M_AXI_WVALID = f_count != 0 && lq_count != 0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_active <= 0; w_n0 <= 0; w_tw <= 0; w_m <= 0; w_j <= 0;
            f_head <= 0; f_tail <= 0; f_count <= 0;
            lq_head <= 0; lq_tail <= 0; lq_count <= 0; w_beat <= 0;
            started <= 0; landed <= 0; freed <= 0;
            error <= 0;
            inflight <= 0; pk_data <= 0; pk_strb <= 0;
        end else if (start) begin
            w_active <= 1; w_n0 <= 0; w_tw <= tile_width(cols); w_m <= 0; w_j <= 0;
            f_head <= 0; f_tail <= 0; f_count <= 0;
            lq_head <= 0; lq_tail <= 0; lq_count <= 0; w_beat <= 0;
            started <= 0; landed <= 0; freed <= 0;
            error <= 0;
            inflight <= 0; pk_data <= 0; pk_strb <= 0;
        end else begin
            if (col_start) started <= started + 13'd1;
            if (col_land) landed <= landed + 13'd1;
            if (b_fire && M_AXI_BRESP != 2'b00) error <= 1;

            // FIFO
            if (f_push) begin
                fifo[f_tail] <= f_in;
                f_tail <= f_tail + 3'd1;
            end
            if (f_pop) f_head <= f_head + 3'd1;
            f_count <= f_count + (f_push ? 4'd1 : 4'd0) - (f_pop ? 4'd1 : 4'd0);

            // mode 1 packing and word reservations
            if (rq_valid) begin
                pk_data <= pk_push ? 32'd0 : pk_data_n;
                pk_strb <= pk_push ? 4'd0 : pk_strb_n;
            end
            inflight <= inflight + (rq_issue && word_first ? 4'd1 : 4'd0)
                                 - (pk_push ? 4'd1 : 4'd0);

            // burst lengths
            if (aw_fire) begin
                lenq[lq_tail] <= awlen_r;
                lq_tail <= lq_tail + 2'd1;
            end
            if (w_fire) begin
                if (w_last) begin
                    w_beat <= 0;
                    lq_head <= lq_head + 2'd1;
                end else begin
                    w_beat <= w_beat + 8'd1;
                end
            end
            lq_count <= lq_count + (aw_fire ? 3'd1 : 3'd0) - (w_fire && w_last ? 3'd1 : 3'd0);

            // walk (tile, row, column) in the same order as the AW bursts
            if (advance) begin
                if ({1'b0, w_j} == w_tw - 6'd1) begin
                    w_j <= 0;
                    if (w_m == rows_r - 8'd1) begin
                        w_m <= 0;
                        freed <= freed + {7'd0, w_tw};
                        w_n0 <= w_n0 + 13'd32;
                        w_tw <= tile_width(cols_r - w_n0 - 13'd32);
                        if (w_tile_end >= {1'b0, cols_r}) w_active <= 0;
                    end else begin
                        w_m <= w_m + 8'd1;
                    end
                end else begin
                    w_j <= w_j + 5'd1;
                end
            end
        end
    end

    assign idle = !aw_active && !awvalid_r && !w_active && f_count == 0 &&
                  inflight == 0 && lq_count == 0 && outstanding == 0;
endmodule
