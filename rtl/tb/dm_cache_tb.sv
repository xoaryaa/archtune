// ============================================================
// Self-checking testbench for dm_cache.sv.
//
// Three models check the cache from its pins:
//
//   shadow    what every word of memory should hold: each load must
//             return it, and each line written back must match it
//   reference cpu_model/cache_sim.hpp through DPI (dm_cache_ref.cpp):
//             whether each access hits, misses, or writes back first,
//             which fixes how many memory requests it may make
//   timing    a hit answers the cycle after it is taken, a miss the
//             cycle after its refill comes back
//
// The memory model answers each line request a fixed number of cycles
// later, or 1..8 at random while also holding mem_req_ready low.
//
//   +test=uniform   random loads and stores over 4x the cache, fixed
//                   memory latency, no reset
//   +test=full      the same, then traffic piled onto a few sets, a
//                   stalling memory with random latency, resets in the
//                   middle of misses, and the tiled matmul of
//                   src/matmul.cpp, timed (default)
//
// `full` also fails if any coverage bin is never hit.
// ============================================================

module dm_cache_tb;

    parameter int SETS = 64;
    parameter int WORDS = 4;
    localparam int LINE = 4 * WORDS;          // bytes
    localparam int SIZE = SETS * LINE;

    import "DPI-C" function void ref_reset(int sets, int words);
    import "DPI-C" function int ref_access(int addr, int write);
    import "DPI-C" function longint ref_stat(int which);

    logic clk = 0;
    always #5 clk = !clk;

    logic rst_n = 0;
    logic req_valid = 0, req_ready, req_write = 0, resp_valid;
    logic [31:0] req_addr = 0, req_wdata = 0, resp_rdata;
    logic mem_req_valid, mem_req_ready = 1, mem_req_write, mem_resp_valid = 0;
    logic [31:0] mem_req_addr;
    logic [32*WORDS-1:0] mem_req_wdata, mem_resp_rdata = '0;

    dm_cache #(.SETS(SETS), .WORDS(WORDS)) dut (.*);


    // -------------------- coverage --------------------

    typedef enum int {
        READ_HIT, WRITE_HIT,
        READ_MISS, WRITE_MISS,              // clean victim or empty set
        READ_MISS_DIRTY, WRITE_MISS_DIRTY,  // victim written back first
        BACK_TO_BACK,   // a request taken in the cycle the last one answered
        LOAD_AFTER_STORE,  // same word, next request
        MEM_STALL,      // mem_req_valid held while mem_req_ready is low
        RESET_MISS,     // reset while a miss is in flight
        RESET_VALID,    // req_valid high during reset, must be ignored
        N_BINS
    } bin_t;
    int seen[N_BINS];


    // -------------------- memory --------------------

    logic [31:0] mem [int unsigned];     // backing store, by byte address
    logic [31:0] shadow [int unsigned];  // stores the cache may still hold

    function automatic logic [31:0] init_word(int unsigned a);
        return a * 32'h9e3779b1 ^ 32'h5bd1e995;
    endfunction

    function automatic logic [31:0] mem_word(int unsigned a);
        return mem.exists(a) ? mem[a] : init_word(a);
    endfunction

    function automatic logic [31:0] true_word(int unsigned a);
        return shadow.exists(a) ? shadow[a] : mem_word(a);
    endfunction

    int lat_min = 4, lat_max = 4, stall_pct = 0;
    bit m_busy = 0;
    int m_left;
    logic [32*WORDS-1:0] m_data;


    // -------------------- checker --------------------

    longint cycle = 0, last_resp = 0;
    int checked = 0, errors = 0;

    // The request in flight (at most one).
    bit busy = 0, op_write;
    int unsigned op_addr;
    logic [31:0] op_want;
    int op_kind, op_reads, op_writes;
    longint op_taken, op_ready;   // cycle taken, cycle it must answer
    int unsigned last_store = 1;  // not word aligned: no store yet

    // Totals for one timed run.
    longint n_acc, n_miss, n_wb;

    task automatic summary(bit need_coverage);
        int missed = 0;
        bin_t id;
        foreach (seen[i]) if (seen[i] == 0) begin
            missed++;
            id = bin_t'(i);
            $display("  not covered: %s", id.name());
        end
        if (need_coverage && missed > 0) fail("coverage holes");
        $display("  %0d results checked, %0d coverage bins missed, %0d errors",
                 checked, missed, errors);
    endtask

    function automatic void fail(string what);
        errors++;
        if (errors <= 5) $display("FAIL cycle %0d: %s", cycle, what);
    endfunction

    function automatic void on_mem_request();
        int unsigned line = mem_req_addr;
        if (m_busy) fail("second memory request before the first answered");
        if (!busy) fail("memory request with no access in flight");
        if (line % LINE != 0) fail($sformatf("line address %h not aligned", line));
        if (mem_req_write) begin
            // A dirty line holds the latest value of every word in it.
            op_writes++;
            if (op_reads > 0) fail("write-back after the refill");
            for (int w = 0; w < WORDS; w++) begin
                if (mem_req_wdata[32*w +: 32] !== true_word(line + 4*w))
                    fail($sformatf("write-back of %h: word %0d = %h, want %h", line,
                                   w, mem_req_wdata[32*w +: 32], true_word(line + 4*w)));
                mem[line + 4*w] = mem_req_wdata[32*w +: 32];
            end
        end else begin
            op_reads++;
            if (line != op_addr / LINE * LINE)
                fail($sformatf("refill of %h for an access to %h", line, op_addr));
            for (int w = 0; w < WORDS; w++) m_data[32*w +: 32] = mem_word(line + 4*w);
        end
        m_busy = 1;
        m_left = $urandom_range(lat_max, lat_min);
    endfunction

    function automatic void on_response();
        int want_r = op_kind > 0, want_w = op_kind == 2;
        checked++;
        if (cycle != op_ready)
            fail($sformatf("access to %h answered at cycle %0d, want %0d",
                           op_addr, cycle, op_ready));
        if (op_reads != want_r || op_writes != want_w)
            fail($sformatf("access to %h: %0d refills and %0d write-backs, want %0d and %0d",
                           op_addr, op_reads, op_writes, want_r, want_w));
        if (!op_write && resp_rdata !== op_want)
            fail($sformatf("load %h = %h, want %h", op_addr, resp_rdata, op_want));
        busy = 0;
        last_resp = cycle;
    endfunction

    function automatic void on_request();
        op_write = req_write;
        op_addr = req_addr;
        op_want = true_word(op_addr);
        op_kind = ref_access(op_addr, op_write);
        op_reads = 0;
        op_writes = 0;
        op_taken = cycle;
        op_ready = op_kind == 0 ? cycle + 1 : -1;  // a miss: set by the refill
        busy = 1;
        seen[op_write ? (op_kind == 0 ? WRITE_HIT : op_kind == 1 ? WRITE_MISS : WRITE_MISS_DIRTY)
                      : (op_kind == 0 ? READ_HIT : op_kind == 1 ? READ_MISS : READ_MISS_DIRTY)]++;
        if (!op_write && op_addr == last_store) seen[LOAD_AFTER_STORE]++;
        last_store = op_write ? op_addr : 1;
        if (op_write) shadow[op_addr] = req_wdata;
        n_acc++;
        n_miss += op_kind > 0;
        n_wb += op_kind == 2;
    endfunction

    always @(posedge clk) begin
        if (!rst_n) begin
            if (busy && op_kind > 0) seen[RESET_MISS]++;
            if (req_valid) seen[RESET_VALID]++;
            // Dirty lines are lost: memory is the truth again.
            shadow.delete();
            busy = 0;
            m_busy = 0;
            last_store = 1;
            ref_reset(SETS, WORDS);
        end else begin
            if (mem_resp_valid) begin
                m_busy = 0;
                if (op_reads > 0) op_ready = cycle + 1;
            end
            if (mem_req_valid && !mem_req_ready) seen[MEM_STALL]++;
            if (mem_req_valid && mem_req_ready) on_mem_request();
            if (resp_valid) begin
                if (!busy) fail("resp_valid with no access in flight");
                else on_response();
            end else if (busy && op_ready >= 0 && cycle >= op_ready) begin
                fail($sformatf("access to %h never answered", op_addr));
                busy = 0;
            end
            if (req_valid && req_ready) begin
                if (busy) fail("request taken while another is in flight");
                if (resp_valid) seen[BACK_TO_BACK]++;
                on_request();
            end
            if (busy && cycle - op_taken > 100) begin
                fail("cache is stuck");
                summary(0);
                $fatal(1, "dm_cache_tb failed");
            end
        end
        cycle++;
    end

    // Memory pins change on the falling edge.
    always @(negedge clk) begin
        mem_req_ready <= $urandom_range(99) >= stall_pct;
        mem_resp_valid <= 0;
        if (m_busy) m_left--;
        if (m_busy && m_left == 0) begin
            mem_resp_valid <= 1;
            mem_resp_rdata <= m_data;
        end
    end


    // -------------------- driver --------------------
    // req_ready depends only on registers, so it is already settled at
    // the falling edge: if it is high, the request goes in at the next
    // rising edge.

    task automatic send(bit write, int unsigned addr, logic [31:0] data);
        bit taken;
        int waited = 0;
        req_valid = 1;
        req_write = write;
        req_addr = addr;
        req_wdata = data;
        do begin
            taken = req_ready && rst_n;
            @(negedge clk);
            if (++waited > 100) begin
                fail("cache never takes the request");
                summary(0);
                $fatal(1, "dm_cache_tb failed");
            end
        end while (!taken);
        req_valid = 0;
        req_write = 1'($urandom);
        req_addr = $urandom;
    endtask

    task automatic idle(int cycles);
        repeat (cycles) @(negedge clk);
    endtask

    task automatic drain();
        while (busy) @(negedge clk);
        idle(2);
    endtask

    // Word addresses in [base, base + span). With `sets` > 0, only in
    // that many sets, so lines keep evicting each other.
    task automatic random_traffic(int count, int unsigned base, int unsigned span,
                                  int sets, int gap_pct);
        repeat (count) begin
            int unsigned a = base + $urandom_range(span / 4 - 1) * 4;
            if (sets > 0) a = a / SIZE * SIZE + $urandom_range(sets - 1) * LINE + a % LINE;
            if ($urandom_range(99) < gap_pct) idle($urandom_range(3, 1));
            if ($urandom_range(9) < 4) send(1, a, $urandom);
            else send(0, a, 'x);
        end
        drain();
    endtask

    task automatic store_then_load(int count);
        repeat (count) begin
            int unsigned a = $urandom_range(SIZE - 1) * 4;  // in 4x the cache
            send(1, a, $urandom);
            send(0, a, 'x);
        end
        drain();
    endtask

    // A one-cycle reset 0..15 cycles into a burst of misses. The driver
    // keeps req_valid high through it, and nothing it sends during the
    // reset may be taken.
    int reset_at = -1;
    bit in_reset = 0;
    always @(negedge clk) begin
        if (in_reset) rst_n = 1;
        in_reset = reset_at == 0;
        if (in_reset) rst_n = 0;
        if (reset_at >= 0) reset_at--;
    end

    task automatic reset_test();
        for (int w = 0; w < 16; w++) begin
            reset_at = w;
            random_traffic(8, 0, 8 * SIZE, 2, 0);
            random_traffic(50, 0, 4 * SIZE, 0, 0);
        end
    endtask

    // The loop nest of src/matmul.cpp on int32 data, with the layout of
    // cpu_model/matmul_trace.hpp: A, B and C each start on a 16 KB page,
    // rows are `ld` elements apart. For each (i, k): load A[i][k], then
    // for each j load B[k][j], load C[i][j], store C[i][j]. Memory answers
    // in exactly `lat` cycles and never stalls, so the cycle count is
    // the cache's alone. C is read back at the end, through the cache.
    localparam int n = 32;

    task automatic matmul(int ld, int tile, int lat);
        int unsigned bytes = (n * ld * 4 + 16383) / 16384 * 16384;
        int unsigned A = 32'h10_0000, B = A + bytes, C = B + bytes;
        int a [n][n], b [n][n], c [n][n];
        longint start, cycles;
        for (int i = 0; i < n; i++) begin
            for (int j = 0; j < n; j++) begin
                a[i][j] = $urandom_range(255) - 128;
                b[i][j] = $urandom_range(255) - 128;
                c[i][j] = 0;
                mem[A + (i * ld + j) * 4] = a[i][j];  // straight into memory,
                mem[B + (i * ld + j) * 4] = b[i][j];  // the cache starts cold
                mem[C + (i * ld + j) * 4] = 0;
            end
        end
        rst_n = 0;
        @(negedge clk);
        rst_n = 1;
        lat_min = lat;
        lat_max = lat;
        stall_pct = 0;
        n_acc = 0;
        n_miss = 0;
        n_wb = 0;
        start = cycle;

        for (int ii = 0; ii < n; ii += tile)
        for (int kk = 0; kk < n; kk += tile)
        for (int jj = 0; jj < n; jj += tile)
        for (int i = ii; i < ii + tile; i++)
        for (int k = kk; k < kk + tile; k++) begin
            send(0, A + (i * ld + k) * 4, 'x);
            for (int j = jj; j < jj + tile; j++) begin
                send(0, B + (k * ld + j) * 4, 'x);
                send(0, C + (i * ld + j) * 4, 'x);
                c[i][j] += a[i][k] * b[k][j];
                send(1, C + (i * ld + j) * 4, c[i][j]);
            end
        end
        drain();
        cycles = last_resp - start;

        // A blocking cache with a fixed latency should add up exactly:
        // 1 cycle per access, 2 + lat more per miss (compare, request,
        // refill), 1 + lat more per write-back.
        if (cycles != n_acc + n_miss * (2 + lat) + n_wb * (1 + lat))
            fail($sformatf("matmul took %0d cycles, the formula says %0d", cycles,
                           n_acc + n_miss * (2 + lat) + n_wb * (1 + lat)));
        if (n_miss != ref_stat(0) || n_wb != ref_stat(2)) fail("counts differ from the model");
        $display("  N = %0d, ld = %0d, tile = %2d | %5d misses (%4.1f%% conflict), %4d write-backs, %5.2f cycles per FMA | 8-way: %5d misses, %4d write-backs",
                 n, ld, tile, n_miss, 100.0 * ref_stat(1) / n_miss, n_wb,
                 real'(cycles) / (n * n * n), ref_stat(3), ref_stat(4));

        foreach (c[i, j]) send(0, C + (i * ld + j) * 4, 'x);
        drain();
    endtask

    // The reference model on a case small enough to do by hand.
    task automatic check_reference();
        ref_reset(SETS, WORDS);
        if (ref_access(0, 0) != 1 || ref_access(4, 1) != 0 ||  // miss, then same line
            ref_access(SIZE, 0) != 2 ||                         // same set, dirty victim
            ref_access(0, 0) != 1 || ref_access(LINE, 0) != 1)  // clean victim, next set
            $fatal(1, "reference model is wrong");
    endtask

    initial begin
        string test = "full";
        int tiles[4] = '{4, 8, 16, 32};
        void'($value$plusargs("test=%s", test));
        if (!(test inside {"uniform", "full"})) $fatal(1, "unknown test %s", test);
        $display("dm_cache, %0d sets x %0d B lines = %0d B, test = %s", SETS, LINE, SIZE, test);
        check_reference();
        idle(3);
        rst_n = 1;

        random_traffic(20000, 0, 4 * SIZE, 0, 20);
        if (test == "full") begin
            lat_min = 1;
            lat_max = 8;
            stall_pct = 30;
            random_traffic(20000, 0, 8 * SIZE, 2, 20);
            store_then_load(2000);
            random_traffic(20000, 0, 4 * SIZE, 0, 0);
            reset_test();
            $display("  tiled matmul, memory latency 20 cycles, simulated:");
            foreach (tiles[t]) matmul(32, tiles[t], 20);
            foreach (tiles[t]) matmul(36, tiles[t], 20);
        end

        summary(test == "full");
        if (errors != 0) $fatal(1, "dm_cache_tb failed");
        $finish;
    end

endmodule
