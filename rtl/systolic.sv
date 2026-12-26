// ============================================================
// Output-stationary systolic array: an N x N tile of C = A * B, built
// from N*N copies of mac.sv (N = 4 by default).
//
// Each cycle takes one column of A and one row of B:
//
//   a[i] = A[i][k]    b[j] = B[k][j]
//
// Every processing element PE(i,j) keeps C[i][j] in its own mac.sv,
// passes its a one PE to the right and its b one PE down:
//
//            b[0]   b[1]   b[2]   b[3]
//             |      |+1    |+2    |+3        (+d: d cycles of skew)
//   a[0]    -> PE00 -> PE01 -> PE02 -> PE03
//   a[1] +1 -> PE10 -> PE11 -> PE12 -> PE13
//   a[2] +2 -> PE20 -> ...
//   a[3] +3 -> PE30 -> ...                -> PE33
//
// Row i of A goes in i cycles late and column j of B j cycles late, so
// A[i][k] and B[k][j] both reach PE(i,j) i + j cycles after column k
// went in. in_valid, in_first and in_last travel with a.
//
// Every input is read once and used by N PEs, so the array does N*N
// multiply-adds per 2*N int8 inputs: 0.5 inputs per MAC at N = 4,
// against 2 for a lone mac.sv. Register blocking gets the same reuse
// from a register file; here each value only ever moves one PE.
//
// PE(i,j) reports its own result: out_valid[i][j] is high for one
// cycle, 2 + i + j cycles after in_last, with the sum on out_sum[i][j].
// So a tile's results come out on 2N - 1 diagonals, PE00 first.
// Otherwise the contract is the one of mac.sv:
//
//   - The next tile can start the cycle after in_last, while the last
//     one is still draining. Each PE sees its own pairs in order.
//   - Going on after in_last WITHOUT in_first adds to the same sums.
//   - Cycles with in_valid low are ignored.
//   - Reset kills everything in flight. Only valid bits are reset.
//   - No backpressure.
//
// Not modelled: reading C out through the array itself. Many arrays
// shift C out PE to PE to save wires; this one gives every PE its own
// output port (N*N*ACC_W wires), so tiles never wait for a drain.
// ============================================================

module systolic #(
    parameter int N     = 4,
    parameter int ACC_W = 32
) (
    input  logic                    clk,
    input  logic                    rst_n,  // synchronous

    input  logic                    in_valid,
    input  logic                    in_first,
    input  logic                    in_last,
    input  logic [N-1:0][7:0]       a,  // a[i] = A[i][k], column k of A
    input  logic [N-1:0][7:0]       b,  // b[j] = B[k][j], row k of B

    output logic [N-1:0][N-1:0]            out_valid,
    output logic [N-1:0][N-1:0][ACC_W-1:0] out_sum  // read as signed
);

    // What travels left to right: one value of A and its control bits.
    typedef struct packed {
        logic              valid;
        logic              first;
        logic              last;
        logic signed [7:0] a;
    } west_t;

    // w_in[i][j] enters PE(i,j) from the left, b_in[i][j] from above.
    west_t [N-1:0][N-1:0]      w_in;
    logic  [N-1:0][N-1:0][7:0] b_in;

    // -------------------- skew and hops --------------------
    // Row i of A goes through i skew registers and then one register
    // per PE it passes, so PE(i,j) sees it i + j cycles late. Each row
    // is written as one shift register, sr[d] = the row d + 1 cycles
    // ago, and PE(i,j) taps it. Columns of B work the same way. Data
    // isn't reset, only the valid bit, so reset empties the array.

    for (genvar i = 0; i < N; i++) begin : arow
        localparam int D = i + N - 1;
        west_t port;
        west_t sr [D];
        assign port = '{valid: in_valid, first: in_first, last: in_last, a: a[i]};
        always_ff @(posedge clk) begin
            sr[0] <= port;
            for (int d = 1; d < D; d++) sr[d] <= sr[d-1];
            if (!rst_n) for (int d = 0; d < D; d++) sr[d].valid <= 1'b0;
        end
        for (genvar j = 0; j < N; j++) begin : tap
            if (i + j == 0) begin : direct
                assign w_in[i][j] = port;
            end else begin : delayed
                assign w_in[i][j] = sr[i + j - 1];
            end
        end
    end

    for (genvar j = 0; j < N; j++) begin : bcol
        localparam int D = j + N - 1;
        logic [7:0] sr [D];
        always_ff @(posedge clk) begin
            sr[0] <= b[j];
            for (int d = 1; d < D; d++) sr[d] <= sr[d-1];
        end
        for (genvar i = 0; i < N; i++) begin : tap
            if (i + j == 0) begin : direct
                assign b_in[i][j] = b[j];
            end else begin : delayed
                assign b_in[i][j] = sr[i + j - 1];
            end
        end
    end

    // -------------------- the PEs --------------------

    for (genvar i = 0; i < N; i++) begin : row
        for (genvar j = 0; j < N; j++) begin : col
            mac #(.ACC_W(ACC_W)) u_mac (
                .clk, .rst_n,
                .in_valid (w_in[i][j].valid),
                .in_first (w_in[i][j].first),
                .in_last  (w_in[i][j].last),
                .a        (w_in[i][j].a),
                .b        (b_in[i][j]),
                .out_valid(out_valid[i][j]),
                .out_sum  (out_sum[i][j])
            );
        end
    end

endmodule
