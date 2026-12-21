// ============================================================
// Multiply-accumulate unit: one int8 dot product, one pair per cycle.
//
// This is the inner loop of matmul, C[i][j] += A[i][k] * B[k][j],
// for a single C[i][j].
//
//   stage 1   prod_q <= a * b
//   stage 2   acc_q  <= prod_q            on the first pair
//             acc_q  <= acc_q + prod_q    on the others
//
// in_first and in_last mark the ends of a dot product. out_valid is
// high for one cycle, two cycles after in_last, with the sum on out_sum.
//
//   - A new dot product can start the cycle after in_last. Nothing has
//     to be cleared in between, because in_first replaces the old sum.
//   - Cycles with in_valid low are ignored, and so is any cycle in reset.
//   - After in_last, going on WITHOUT in_first adds to the same sum.
//     Tiling the k loop needs this: every k tile gives a partial sum.
//   - The first pair after reset must have in_first. Only the valid
//     bits are reset, not the data.
//
// The sum wraps at ACC_W bits. Wrapping (unlike saturating) gives the
// right answer whenever the FINAL sum fits, even if a partial sum
// did not. The largest |a * b| is 2^14, so 32 bits are always enough
// up to k = 131,071.
//
// No backpressure: whoever reads out_sum has to take it that cycle.
// ============================================================

module mac #(
    parameter int ACC_W = 32  // at least 16
) (
    input  logic                    clk,
    input  logic                    rst_n,  // synchronous

    input  logic                    in_valid,
    input  logic                    in_first,
    input  logic                    in_last,
    input  logic signed [7:0]       a,
    input  logic signed [7:0]       b,

    output logic                    out_valid,
    output logic signed [ACC_W-1:0] out_sum
);

    // (-128) * (-128) = 16384 is the only product that needs all 16 bits.
    logic signed [15:0]      prod_q;
    logic                    valid_q, first_q, last_q;
    logic signed [ACC_W-1:0] acc_q;

    always_ff @(posedge clk) begin
        prod_q  <= a * b;
        first_q <= in_first;
        last_q  <= in_last;
        valid_q <= rst_n && in_valid;
    end

    // The only feedback loop is this one adder, so a new pair can be
    // added every cycle however long the dot product is.
    always_ff @(posedge clk) begin
        if (valid_q) acc_q <= first_q ? ACC_W'(prod_q) : acc_q + ACC_W'(prod_q);
        out_valid <= rst_n && valid_q && last_q;
    end

    assign out_sum = acc_q;

endmodule
