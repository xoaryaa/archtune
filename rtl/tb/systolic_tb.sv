// ============================================================
// Self-checking testbench for systolic.sv, against the C++ golden
// model in systolic_ref.cpp.
//
// The driver only wiggles pins. The checker watches the same pins,
// hands every column of A and row of B to the golden model, and when a
// tile ends predicts the value AND the cycle of all N*N results, one
// queue per PE. A result that is missing, extra, early, late or in the
// wrong PE is an error.
//
//   +test=uniform   random tiles with gaps, k tiles that go on without
//                   in_first, and tiles started while the last one
//                   drains; all int8 values equally likely
//   +test=full      the same, then mostly corner values, an identity
//                   tile checked by hand, worst cases at k = 4096, a
//                   reset at every depth of the array, and the array's
//                   throughput with and without overlapping tiles
//                   (default)
//
// `full` also fails if any coverage bin is never hit.
// ============================================================

module systolic_tb;

    parameter int ACC_W = 32;
    localparam int N = 4;
    localparam int LATENCY = 2;            // of one mac.sv
    localparam int DRAIN = LATENCY + 2 * (N - 1);  // last input to PE(N-1,N-1)
    localparam int K = 4096;               // the largest N measured on the T4

    typedef logic [N-1:0][7:0] vec_t;  // N int8 values, as on the ports

    import "DPI-C" function void ref_clear();
    import "DPI-C" function void ref_push(input byte a[], input byte b[]);
    import "DPI-C" function longint ref_dot(int i, int j);
    import "DPI-C" function longint ref_peak();

    logic clk = 0;
    always #5 clk = !clk;

    logic rst_n = 0, in_valid = 0, in_first = 0, in_last = 0;
    vec_t a, b;
    logic [N-1:0][N-1:0] out_valid;
    logic [N-1:0][N-1:0][ACC_W-1:0] out_sum;

    systolic #(.N(N), .ACC_W(ACC_W)) dut (.*);


    // -------------------- coverage --------------------

    typedef enum int {
        SINGLE,         // a tile with k = 1
        BACK_TO_BACK,   // first on the cycle right after last
        OVERLAP,        // first while an earlier tile still drains
        GAP,            // in_valid low inside a tile
        CONTINUED,      // more pairs after last, without first
        ABANDONED,      // first again before any last
        RESET_BUSY,     // reset with results still in the array
        RESET_VALID,    // in_valid high during reset, must be ignored
        LONG,           // k of K or more
        PARTIAL_WRAP,   // a partial sum overflowed, the final one fits
        FINAL_WRAP,     // the final sum overflowed
        N_BINS
    } bin_t;
    int seen[N_BINS];

    // The sum of K products can't overflow 28 bits.
    function automatic bit reachable(int i);
        return !(i inside {PARTIAL_WRAP, FINAL_WRAP}) || ACC_W < 28;
    endfunction


    // -------------------- checker --------------------

    typedef struct {
        logic signed [ACC_W-1:0] sum;
        longint cycle;
    } result_t;
    result_t expected [N][N][$];

    longint cycle = 0, peak = 0;
    longint first_in = -1, last_out = -1;  // for the throughput test
    int length = 0, results = 0, errors = 0, pending = 0;
    bit open = 0, prev_last = 0;
    logic signed [ACC_W-1:0] got [N][N];   // last result of each PE

    function automatic bit fits(longint x);
        return longint'(ACC_W'(signed'(x))) == x;
    endfunction

    function automatic void fail(string what);
        errors++;
        if (errors <= 5) $display("FAIL cycle %0d: %s", cycle, what);
    endfunction

    function automatic void check_outputs();
        result_t e;
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) begin
                if (out_valid[i][j]) begin
                    got[i][j] = signed'(out_sum[i][j]);
                    last_out = cycle;
                end
                if (expected[i][j].size() > 0 && expected[i][j][0].cycle == cycle) begin
                    e = expected[i][j].pop_front();
                    pending--;
                    results++;
                    if (!out_valid[i][j])
                        fail($sformatf("PE(%0d,%0d): result missing", i, j));
                    else if (out_sum[i][j] !== e.sum)
                        fail($sformatf("PE(%0d,%0d): sum = %0d, want %0d",
                                       i, j, signed'(out_sum[i][j]), e.sum));
                end else if (out_valid[i][j]) begin
                    fail($sformatf("PE(%0d,%0d): out_valid with no result due", i, j));
                end
            end
    endfunction

    function automatic void tile_done();
        result_t r;
        longint exact;
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) begin
                exact = ref_dot(i, j);
                if (!fits(exact)) seen[FINAL_WRAP]++;
                else if (!fits(ref_peak())) seen[PARTIAL_WRAP]++;
                if (exact > peak) peak = exact;
                if (-exact > peak) peak = -exact;
                r.sum = ACC_W'(exact);
                r.cycle = cycle + LATENCY + i + j;
                expected[i][j].push_back(r);
                pending++;
            end
        if (length >= K) seen[LONG]++;
    endfunction

    function automatic void watch_input();
        byte av [N], bv [N];
        if (in_valid) begin
            if (first_in < 0) first_in = cycle;
            if (in_first) begin
                if (open) seen[ABANDONED]++;
                if (prev_last) seen[BACK_TO_BACK]++;
                if (pending > 0) seen[OVERLAP]++;
                if (in_last) seen[SINGLE]++;
                ref_clear();
                length = 0;
            end else if (!open) begin
                seen[CONTINUED]++;
            end
            foreach (av[x]) begin
                av[x] = a[x];
                bv[x] = b[x];
            end
            ref_push(av, bv);
            length++;
            if (in_last) tile_done();
            open = !in_last;
        end else if (open) begin
            seen[GAP]++;
        end
        prev_last = in_valid && in_last;
    endfunction

    always @(posedge clk) begin
        if (cycle > 0) check_outputs();  // the first edge is the first reset
        if (rst_n) begin
            watch_input();
        end else begin
            if (pending > 0) seen[RESET_BUSY]++;
            if (in_valid) seen[RESET_VALID]++;
            foreach (expected[i, j]) expected[i][j].delete();
            pending = 0;
            open = 0;
            prev_last = 0;
        end
        cycle++;
    end


    // -------------------- driver --------------------
    // Pins change on the falling edge and are sampled on the rising one.

    function automatic vec_t random_vec(bit corners);
        vec_t v;
        foreach (v[x])
            if (!corners) v[x] = 8'($urandom);
            else case ($urandom_range(5))
                0: v[x] = -128;
                1: v[x] = -1;
                2: v[x] = 0;
                3: v[x] = 1;
                4: v[x] = 127;
                default: v[x] = 8'($urandom);
            endcase
        return v;
    endfunction

    function automatic vec_t fill(int x);
        vec_t v;
        foreach (v[y]) v[y] = 8'(x);
        return v;
    endfunction

    task automatic wave(vec_t av, vec_t bv, bit first, bit last);
        in_valid = 1;
        in_first = first;
        in_last  = last;
        a = av;
        b = bv;
        @(negedge clk);
    endtask

    // Garbage on the other pins, which must be ignored.
    task automatic idle(int cycles);
        repeat (cycles) begin
            in_valid = 0;
            in_first = 1'($urandom);
            in_last  = 1'($urandom);
            a = random_vec(0);
            b = random_vec(0);
            @(negedge clk);
        end
    endtask

    task automatic random_tiles(int count, int max_k, bit corners);
        bit fresh = 1;
        repeat (count) begin
            int len = $urandom_range(max_k, 1);
            int gap_pct = $urandom_range(1) * 20;
            bit finish = $urandom_range(9) != 0;
            for (int k = 0; k < len; k++) begin
                if ($urandom_range(99) < gap_pct) idle($urandom_range(3, 1));
                wave(random_vec(corners), random_vec(corners),
                     fresh && k == 0, finish && k == len - 1);
            end
            fresh = !finish || $urandom_range(3) != 0;
            if (finish && $urandom_range(1)) idle($urandom_range(DRAIN + 2));
        end
        idle(DRAIN + 1);
    endtask

    task automatic same_tile(int x, int y, int len, bit first, bit last);
        for (int k = 0; k < len; k++)
            wave(fill(x), fill(y), first && k == 0, last && k == len - 1);
    endtask

    task automatic report_peak(string what);
        idle(DRAIN + 1);
        $display("  %-38s largest |sum| = %0d, needs %0d bits", what, peak,
                 $clog2(peak + 1) + 1);
        peak = 0;
    endtask

    // A = I, so C must come out equal to B, whatever the golden model says.
    task automatic identity_tile();
        vec_t bm [N];
        for (int k = 0; k < N; k++) begin
            vec_t e = fill(0);
            e[k] = 1;
            bm[k] = random_vec(1);
            wave(e, bm[k], k == 0, k == N - 1);
        end
        idle(DRAIN + 1);
        foreach (got[i, j])
            if (got[i][j] !== ACC_W'(signed'(bm[i][j])))
                fail($sformatf("identity: C[%0d][%0d] = %0d, want %0d",
                               i, j, got[i][j], signed'(bm[i][j])));
    endtask

    task automatic worst_cases();
        same_tile(-127, -127, K, 1, 1);
        same_tile(-127, 127, K, 1, 1);
        report_peak("k = 4096, worst case in [-127, 127]");
        same_tile(-128, 127, K, 1, 1);
        same_tile(-128, -128, K, 1, 1);
        report_peak("k = 4096, worst case in [-128, 127]");
        // Up and back down to 0: only the partial sums are large.
        same_tile(-128, -128, K, 1, 0);
        same_tile(-128, 64, 2 * K, 0, 1);
        idle(DRAIN + 1);
    endtask

    // A one-cycle reset 0 .. DRAIN - 1 cycles after last, so results die
    // on every diagonal and in the skew registers. The tile sent during
    // reset must not come out either.
    task automatic reset_test();
        for (int w = 0; w < DRAIN; w++) begin
            same_tile(3, 5, 3, 1, 1);
            idle(w);
            rst_n = 0;
            wave(fill(11), fill(13), 1, 1);
            rst_n = 1;
            same_tile(-7, 9, 2, 1, 1);
            idle(DRAIN + 1);
        end
    endtask

    // How busy the N*N MACs are over `tiles` tiles of depth k: either
    // each tile starts right after the last one's in_last, or only after
    // all of its results are out.
    task automatic throughput(int k, int tiles);
        longint span [2];
        for (int drain = 0; drain < 2; drain++) begin
            first_in = -1;
            for (int t = 0; t < tiles; t++) begin
                for (int x = 0; x < k; x++)
                    wave(random_vec(0), random_vec(0), x == 0, x == k - 1);
                if (drain) idle(DRAIN);
            end
            idle(DRAIN + 1);
            span[drain] = last_out - first_in + 1;
        end
        $display("  k = %4d, %0d tiles: %6d cycles, %5.1f%% busy | drained: %6d cycles, %5.1f%% busy",
                 k, tiles, span[0], 100.0 * k * tiles / span[0],
                 span[1], 100.0 * k * tiles / span[1]);
    endtask

    // The golden model on a case small enough to do by hand.
    task automatic check_golden();
        byte av [N], bv [N];
        ref_clear();
        foreach (av[x]) begin
            av[x] = byte'(x + 1);
            bv[x] = byte'(x + 5);
        end
        ref_push(av, bv);  // C[i][j] = (i + 1) * (j + 5)
        foreach (av[x]) begin
            av[x] = -128;
            bv[x] = -128;
        end
        ref_push(av, bv);  // + 16384
        if (ref_dot(0, 0) != 16389 || ref_dot(3, 3) != 16416 || ref_peak() != 16416)
            $fatal(1, "golden model is wrong");
        ref_clear();
    endtask

    initial begin
        string test = "full";
        int missed = 0;
        int depths[4] = '{8, 32, 128, 512};
        bin_t id;
        void'($value$plusargs("test=%s", test));
        if (!(test inside {"uniform", "full"})) $fatal(1, "unknown test %s", test);
        $display("systolic %0dx%0d, ACC_W = %0d, test = %s", N, N, ACC_W, test);
        check_golden();
        idle(3);
        rst_n = 1;

        random_tiles(1000, 40, 0);
        for (int t = 0; t < 4; t++)
            for (int k = 0; k < K; k++)
                wave(random_vec(0), random_vec(0), k == 0, k == K - 1);
        report_peak("uniform random, k = 4096");
        if (test == "full") begin
            random_tiles(1000, 40, 1);
            repeat (20) identity_tile();
            peak = 0;
            worst_cases();
            reset_test();
            $display("  throughput, simulated cycles from first input to last result:");
            foreach (depths[x]) throughput(depths[x], 16);
        end

        foreach (seen[i]) if (seen[i] == 0 && reachable(i)) begin
            missed++;
            id = bin_t'(i);
            $display("  not covered: %s", id.name());
        end
        if (test == "full" && missed > 0) fail("coverage holes");
        if (pending != 0) fail("results still pending at the end");

        $display("  %0d results checked, %0d coverage bins missed, %0d errors",
                 results, missed, errors);
        if (errors != 0) $fatal(1, "systolic_tb failed");
        $finish;
    end

endmodule
