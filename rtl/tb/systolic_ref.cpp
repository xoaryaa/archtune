// ============================================================
// Golden model for systolic_tb.sv, called through DPI.
//
// It is the matmul written the plain way: keep every column of A and
// row of B since the last in_first, and when a tile ends compute
//
//   C[i][j] = sum over k of A[i][k] * B[k][j]
//
// exactly, in 64 bits. It knows nothing about skew, pipelining or
// timing, and nothing about the accumulator width: the testbench cuts
// the exact sum to ACC_W bits, so a wrong width in the RTL can't hide
// behind the same mistake here.
// ============================================================

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "svdpi.h"

namespace {

std::vector<std::vector<int8_t>> a_cols;  // a_cols[k][i] = A[i][k]
std::vector<std::vector<int8_t>> b_rows;  // b_rows[k][j] = B[k][j]
long long last_peak = 0;

std::vector<int8_t> to_vector(const svOpenArrayHandle h) {
    std::vector<int8_t> v;
    for (int x = svLow(h, 1); x <= svHigh(h, 1); x++)
        v.push_back(*static_cast<const int8_t*>(svGetArrElemPtr1(h, x)));
    return v;
}

}  // namespace

extern "C" void ref_clear() {
    a_cols.clear();
    b_rows.clear();
}

extern "C" void ref_push(const svOpenArrayHandle a, const svOpenArrayHandle b) {
    a_cols.push_back(to_vector(a));
    b_rows.push_back(to_vector(b));
}

// Exact C[i][j] over everything pushed since ref_clear. Also remembers
// the largest |partial sum| on the way, for ref_peak.
extern "C" long long ref_dot(int i, int j) {
    long long sum = 0;
    last_peak = 0;
    for (size_t k = 0; k < a_cols.size(); k++) {
        sum += static_cast<long long>(a_cols[k].at(i)) * b_rows[k].at(j);
        last_peak = std::max(last_peak, std::llabs(sum));
    }
    return sum;
}

extern "C" long long ref_peak() { return last_peak; }

extern "C" int ref_depth() { return static_cast<int>(a_cols.size()); }
