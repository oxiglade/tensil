#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

using namespace std;
using uint3 = array<unsigned, 3>;
#define device
#define thread

// CubeCL can emit the two Metal builtins in either order.
struct Position {
    unsigned col, lane;
    operator unsigned() const { return lane; }
    operator uint3() const { return {col}; }
};

// Replay each group with the preceding pass's reductions. Each pass resolves
// one more dependent simd_sum; only the last pass commits the state.
float sums[16 * 4], partial[16 * 4][32];
unsigned lane, index_in_lane;
float simd_sum(float x) {
    partial[index_in_lane][lane] = x;
    return sums[index_in_lane++];
}

#include "delta.metal"

float state[4096 * 128], out[16 * 4096];
int main() {
    float qkv[16 * 8192], ba[16 * 64], rate[32], bias[32];
    unsigned rows;
    while (fread(&rows, sizeof rows, 1, stdin)) {
        if (!rows || rows > 16 || !fread(qkv, rows * 8192 * sizeof(float), 1, stdin) ||
            !fread(ba, rows * 64 * sizeof(float), 1, stdin) || !fread(rate, sizeof rate, 1, stdin) ||
            !fread(bias, sizeof bias, 1, stdin)) return 1;
        for (unsigned col = 0; col < 4096; ++col) {
            float old[128];
            copy_n(state + col * 128, 128, old);
            // All norms, then one prediction per row, then the final output reduction.
            for (unsigned pass = 0; pass <= rows + 2; ++pass) {
                copy_n(old, 128, state + col * 128);
                for (lane = 0; lane < 32; ++lane) {
                    index_in_lane = 0;
                    Position pos{col, lane};
                    qwen4_delta(qkv, ba, rate, bias, state, out, &rows, pos, pos);
                    if (index_in_lane != 4 * rows) return 1;
                }
                for (int n = 16; n; n /= 2)
                    for (unsigned i = 0; i < 4 * rows; ++i)
                        for (int j = 0; j < n; ++j) partial[i][j] += partial[i][j + n];
                for (unsigned i = 0; i < 4 * rows; ++i) sums[i] = partial[i][0];
            }
        }
        fwrite(out, rows * 4096 * sizeof(float), 1, stdout);
        fwrite(state, sizeof state, 1, stdout);
        fflush(stdout);
    }
}
