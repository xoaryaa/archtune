// ============================================================
// Direct-mapped cache controller: write-back, write-allocate,
// blocking (one miss at a time).
//
// The same policy as cpu_model/cache_sim.hpp with ways = 1, so the
// testbench can ask that model, access by access, whether this one
// should hit, miss, or write a dirty line back first.
//
// The FSM is the textbook one:
//
//   IDLE       wait for a request
//   COMPARE    check the tag. On a hit, answer this cycle (a store
//              writes its word and sets dirty) and take the next
//              request right away, so hits go one per cycle.
//              On a miss, go to WRITEBACK if the old line is dirty,
//              else to ALLOCATE.
//   WRITEBACK  send the old line to memory, wait for the ack
//   ALLOCATE   read the new line from memory, then back to COMPARE,
//              which now hits
//
// CPU side: 32-bit word loads and stores, valid/ready. resp_valid is
// high for one cycle per request, with the data for a load.
// Memory side: one request per line, valid/ready, then exactly one
// mem_resp_valid some cycles later (the line for a read, an ack for a
// write). The cache is always ready for the response.
//
// Not modelled: byte stores, more than one outstanding miss, SRAM
// read latency (the arrays here are flops read in the same cycle).
// Only the valid bits are reset; dirty data is lost on reset.
// ============================================================

module dm_cache #(
    parameter int SETS  = 64,  // power of two
    parameter int WORDS = 4    // 32-bit words per line, power of two
) (
    input  logic                  clk,
    input  logic                  rst_n,  // synchronous

    input  logic                  req_valid,
    output logic                  req_ready,
    input  logic                  req_write,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [31:0]           req_addr,   // byte address, word aligned
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic [31:0]           req_wdata,
    output logic                  resp_valid,
    output logic [31:0]           resp_rdata,

    output logic                  mem_req_valid,
    input  logic                  mem_req_ready,
    output logic                  mem_req_write,
    output logic [31:0]           mem_req_addr,   // byte address of the line
    output logic [32*WORDS-1:0]   mem_req_wdata,
    input  logic                  mem_resp_valid,
    input  logic [32*WORDS-1:0]   mem_resp_rdata
);

    localparam int OFF_W = $clog2(WORDS * 4);  // byte offset in a line
    localparam int IDX_W = $clog2(SETS);
    localparam int TAG_W = 32 - OFF_W - IDX_W;

    typedef enum logic [1:0] {IDLE, COMPARE, WRITEBACK, ALLOCATE} state_t;
    state_t state;

    logic [TAG_W-1:0]         tags  [SETS];
    logic [32*WORDS-1:0]      lines [SETS];
    logic [SETS-1:0]          valid, dirty;

    // The request being served.
    logic                     write_q;
    logic [31:2]              addr_q;  // word address
    logic [31:0]              wdata_q;
    logic                     sent;  // memory request accepted, waiting

    wire [TAG_W-1:0] tag  = addr_q[31 -: TAG_W];
    wire [IDX_W-1:0] idx  = addr_q[OFF_W +: IDX_W];
    wire [OFF_W-3:0] word = addr_q[2 +: OFF_W - 2];
    wire             hit  = valid[idx] && tags[idx] == tag;

    wire done = state == COMPARE && hit;
    assign req_ready  = state == IDLE || done;
    assign resp_valid = done;
    assign resp_rdata = lines[idx][32*word +: 32];

    assign mem_req_valid = (state == WRITEBACK || state == ALLOCATE) && !sent;
    assign mem_req_write = state == WRITEBACK;
    assign mem_req_addr  = state == WRITEBACK ? {tags[idx], idx, OFF_W'(0)}
                                              : {tag, idx, OFF_W'(0)};
    assign mem_req_wdata = lines[idx];

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            valid <= '0;
            sent  <= 1'b0;
        end else begin
            if (req_valid && req_ready) begin
                write_q <= req_write;
                addr_q  <= req_addr[31:2];
                wdata_q <= req_wdata;
            end
            if (mem_req_valid && mem_req_ready) sent <= 1'b1;

            case (state)
                IDLE: if (req_valid) state <= COMPARE;

                COMPARE:
                    if (hit) begin
                        if (write_q) begin
                            lines[idx][32*word +: 32] <= wdata_q;
                            dirty[idx] <= 1'b1;
                        end
                        if (!req_valid) state <= IDLE;
                    end else begin
                        state <= valid[idx] && dirty[idx] ? WRITEBACK : ALLOCATE;
                    end

                WRITEBACK:
                    if (sent && mem_resp_valid) begin
                        sent  <= 1'b0;
                        state <= ALLOCATE;
                    end

                ALLOCATE:
                    if (sent && mem_resp_valid) begin
                        lines[idx] <= mem_resp_rdata;
                        tags[idx]  <= tag;
                        valid[idx] <= 1'b1;
                        dirty[idx] <= 1'b0;
                        sent  <= 1'b0;
                        state <= COMPARE;
                    end

                default: state <= IDLE;
            endcase
        end
    end

endmodule
