// ============================================================
// Self-checking testbench for mac.sv.
//
//   +test=uniform   random lengths, gaps and data, all int8 values
//                   equally likely
//   +test=full      the same, then corner-heavy data, directed worst
//                   cases and a reset in the middle (default)
//
// The driver only wiggles pins. The checker watches the same pins,
// keeps the exact sum in 64 bits, and predicts the value AND the cycle
// of every result. So a missing, extra, early or late out_valid is an
// error too, not just a wrong sum.
//
// `full` also fails if any coverage bin below was never hit.
// ============================================================

module mac_tb;

    parameter int ACC_W = 32;
    localparam int LATENCY = 2;
    localparam int K = 4096;  // the largest N measured on the T4

    logic clk = 0;
    always #5 clk = !clk;

    logic rst_n = 0, in_valid = 0, in_first = 0, in_last = 0;
    logic signed [7:0] a = 0, b = 0;
    logic out_valid;
    logic signed [ACC_W-1:0] out_sum;

    mac #(.ACC_W(ACC_W)) dut (.*);


    // -------------------- coverage --------------------

    typedef enum int {
        SINGLE,         // first and last on the same pair
        BACK_TO_BACK,   // last, then first on the very next cycle
        GAP,            // in_valid low inside a dot product
        CONTINUED,      // more pairs after last, without first
        ABANDONED,      // first again before any last
        RESET_BUSY,     // reset with a result still in the pipeline
        RESET_VALID,    // in_valid high during reset, must be ignored
        LONG,           // K pairs or more
        PARTIAL_WRAP,   // a partial sum overflowed, the final one fits
        FINAL_WRAP,     // the final sum overflowed
        N_BINS
    } bin_t;
    int seen[N_BINS];
    int corner[5][5];   // a x b over {-128, -1, 0, 1, 127}

    function automatic int corner_of(logic signed [7:0] x);
        case (x)
            -128: return 0;
            -1:   return 1;
            0:    return 2;
            1:    return 3;
            127:  return 4;
            default: return -1;
        endcase
    endfunction

    // The sum of K products can't overflow 28 bits (see worst_cases).
    function automatic bit reachable(int i);
        return !(i inside {PARTIAL_WRAP, FINAL_WRAP}) || ACC_W < 28;
    endfunction


    // -------------------- checker --------------------

    typedef struct {
        logic signed [ACC_W-1:0] sum;
        longint cycle;
    } result_t;
    result_t expected[$];

    longint exact = 0, peak = 0, cycle = 0;
    int length = 0, results = 0, errors = 0;
    bit open = 0, wrapped = 0, prev_last = 0;

    function automatic bit fits(longint x);
        return longint'(ACC_W'(signed'(x))) == x;
    endfunction

    function automatic void fail(string what);
        errors++;
        if (errors <= 5) $display("FAIL cycle %0d: %s", cycle, what);
    endfunction

    function automatic void check_output();
        result_t e;
        if (expected.size() > 0 && expected[0].cycle == cycle) begin
            e = expected.pop_front();
            results++;
            if (!out_valid) fail("result missing");
            else if (out_sum !== e.sum)
                fail($sformatf("sum = %0d, want %0d", out_sum, e.sum));
        end else if (out_valid) begin
            fail("out_valid with no result due");
        end
    endfunction

    function automatic void watch_input();
        result_t r;
        int ca = corner_of(a), cb = corner_of(b);
        if (in_valid) begin
            if (in_first) begin
                if (open) seen[ABANDONED]++;
                if (prev_last) seen[BACK_TO_BACK]++;
                if (in_last) seen[SINGLE]++;
                exact = 0;
                length = 0;
                wrapped = 0;
            end else if (!open) begin
                seen[CONTINUED]++;
            end

            exact += longint'(a) * longint'(b);
            length++;
            if (exact > peak) peak = exact;
            if (-exact > peak) peak = -exact;
            if (ca >= 0 && cb >= 0) corner[ca][cb]++;

            if (in_last) begin
                r.sum = ACC_W'(exact);
                r.cycle = cycle + LATENCY;
                expected.push_back(r);
                if (length >= K) seen[LONG]++;
                if (!fits(exact)) seen[FINAL_WRAP]++;
                else if (wrapped) seen[PARTIAL_WRAP]++;
            end
            if (!fits(exact)) wrapped = 1;
            open = !in_last;
        end else if (open) begin
            seen[GAP]++;
        end
        prev_last = in_valid && in_last;
    endfunction

    always @(posedge clk) begin
        if (cycle > 0) check_output();  // the first edge is the first reset
        if (rst_n) begin
            watch_input();
        end else begin
            if (expected.size() > 0) seen[RESET_BUSY]++;
            if (in_valid) seen[RESET_VALID]++;
            expected.delete();
            open = 0;
            prev_last = 0;
        end
        cycle++;
    end


    // -------------------- driver --------------------
    // Pins change on the falling edge and are sampled on the rising
    // edge, so the driver and the checker never race.

    function automatic logic signed [7:0] any_int8();
        return 8'($urandom);
    endfunction

    function automatic logic signed [7:0] mostly_corners();
        case ($urandom_range(5))
            0: return -128;
            1: return -1;
            2: return 0;
            3: return 1;
            4: return 127;
            default: return any_int8();
        endcase
    endfunction

    task automatic pair(int x, int y, bit first, bit last);
        in_valid = 1;
        in_first = first;
        in_last  = last;
        a = 8'(x);
        b = 8'(y);
        @(negedge clk);
    endtask

    // Garbage on the other pins, which must be ignored.
    task automatic idle(int cycles);
        repeat (cycles) begin
            in_valid = 0;
            in_first = 1'($urandom);
            in_last  = 1'($urandom);
            a = any_int8();
            b = any_int8();
            @(negedge clk);
        end
    endtask

    // Dot products with random gaps. Some go on after `last`, some
    // are abandoned before it.
    task automatic random_dots(int count, int max_len, bit corners);
        bit fresh = 1;
        repeat (count) begin
            int len = $urandom_range(max_len, 1);
            int gap_pct = $urandom_range(1) * 20;
            bit finish = $urandom_range(9) != 0;
            for (int k = 0; k < len; k++) begin
                if ($urandom_range(99) < gap_pct) idle($urandom_range(3, 1));
                pair(corners ? int'(mostly_corners()) : int'(any_int8()),
                     corners ? int'(mostly_corners()) : int'(any_int8()),
                     fresh && k == 0, finish && k == len - 1);
            end
            fresh = !finish || $urandom_range(3) != 0;
        end
        idle(LATENCY + 1);
    endtask

    task automatic same_pair(int x, int y, int len, bit first, bit last);
        for (int k = 0; k < len; k++)
            pair(x, y, first && k == 0, last && k == len - 1);
    endtask

    // Print how many bits the largest sum since the last call needed.
    task automatic report_peak(string what);
        idle(LATENCY + 1);
        $display("  %-38s largest |sum| = %0d, needs %0d bits", what, peak,
                 $clog2(peak + 1) + 1);
        peak = 0;
    endtask

    task automatic uniform_test();
        random_dots(2000, 64, 0);
        for (int n = 0; n < 64; n++)
            for (int k = 0; k < K; k++)
                pair(int'(any_int8()), int'(any_int8()), k == 0, k == K - 1);
        report_peak("uniform random, up to k = 4096");
    endtask

    task automatic worst_cases();
        same_pair(-127, -127, K, 1, 1);
        same_pair(-127, 127, K, 1, 1);
        report_peak("k = 4096, worst case in [-127, 127]");
        same_pair(-128, 127, K, 1, 1);
        same_pair(-128, -128, K, 1, 1);
        report_peak("k = 4096, worst case in [-128, 127]");

        // Up and back down to 0: only the partial sums are large.
        same_pair(-128, -128, K, 1, 0);
        same_pair(-128, 64, 2 * K, 0, 1);
        idle(LATENCY + 1);
    endtask

    // A one-cycle reset, 1 and 2 cycles after `last`, so a result is lost
    // in each stage. The pair sent during reset must not come out either.
    task automatic reset_test();
        for (int wait_cycles = 0; wait_cycles < 2; wait_cycles++) begin
            same_pair(3, 5, 4, 1, 1);
            idle(wait_cycles);
            rst_n = 0;
            pair(11, 13, 1, 1);
            rst_n = 1;
            same_pair(-7, 9, 4, 1, 1);
            idle(LATENCY + 1);
        end
    endtask

    initial begin
        string test = "full";
        int missed = 0;
        bin_t id;
        void'($value$plusargs("test=%s", test));
        if (!(test inside {"uniform", "full"})) $fatal(1, "unknown test %s", test);

        $display("mac, ACC_W = %0d, test = %s", ACC_W, test);
        idle(3);
        rst_n = 1;
        uniform_test();
        if (test == "full") begin
            random_dots(2000, 64, 1);
            peak = 0;
            worst_cases();
            reset_test();
        end

        foreach (seen[i]) if (seen[i] == 0 && reachable(i)) begin
            missed++;
            id = bin_t'(i);
            $display("  not covered: %s", id.name());
        end
        foreach (corner[i, j]) if (corner[i][j] == 0) missed++;
        if (test == "full" && missed > 0) fail("coverage holes");
        if (expected.size() != 0) fail("results still pending at the end");

        $display("  %0d results checked, %0d coverage bins missed, %0d errors",
                 results, missed, errors);
        if (errors != 0) $fatal(1, "mac_tb failed");
        $finish;
    end

endmodule
