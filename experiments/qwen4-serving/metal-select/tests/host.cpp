#include <algorithm>
#include <array>
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <thread>
#include <vector>

using std::array, std::min;
using uint3 = array<unsigned, 3>;
static std::barrier group(256);
static thread_local unsigned lane;
static unsigned values[256];

static unsigned reduce(unsigned x, unsigned limit) {
    values[lane] = x;
    group.arrive_and_wait();
    unsigned sum = std::accumulate(values + lane / 32 * 32, values + limit, 0u);
    group.arrive_and_wait();
    return sum;
}

#define simd_sum(x) reduce(x, lane / 32 * 32 + 32)
#define simd_prefix_exclusive_sum(x) reduce(x, lane)
#define threadgroup_barrier(flags) group.arrive_and_wait()
#define thread
#define threadgroup
#define device
#include "kernel.hpp"
#undef thread

// CubeCL emits the two Metal builtins in either order.
template<class Kernel>
void select_row(Kernel kernel, float *scores, unsigned *dims, unsigned *rows, unsigned *counts, unsigned b) {
    uint3 pos{0, 0, b};
    if constexpr (requires { kernel(scores, dims, rows, counts, lane, pos); })
        kernel(scores, dims, rows, counts, lane, pos);
    else
        kernel(scores, dims, rows, counts, pos, lane);
}

int main() {
    unsigned dims[3];
    while (fread(dims, sizeof(dims), 1, stdin)) {
        unsigned batch = dims[2];
        unsigned n = (dims[0] + batch - 1) / 4;
        dims[2] = n + 1;
        std::vector<float> scores(batch * dims[2], NAN);
        if (dims[1]) {
            std::vector<float> query(batch * dims[1] * 128), pooled(n * 128);
            assert(fread(query.data(), sizeof(float), query.size(), stdin) == query.size());
            assert(fread(pooled.data(), sizeof(float), pooled.size(), stdin) == pooled.size());
            for (unsigned b = 0; b < batch; ++b) {
                for (unsigned i = 0; i < (n + 255) / 256 * 256; ++i)
                    index_scores(query.data(), pooled.data(), dims, scores.data(), {i, 0, b});
                unsigned visible = (dims[0] + b) / 4;
                float *row = &scores[b * dims[2]];
                for (unsigned i = visible; i <= n; ++i) assert(std::isnan(row[i]));
                fwrite(row, sizeof(float), visible, stdout);
            }
        } else {
            assert(fread(scores.data(), sizeof(float), n, stdin) == n);
        }
        std::vector<unsigned> rows(batch * 2051, UINT32_MAX), counts(batch * 2, 2052);
        {
            std::vector<std::jthread> workers;
            for (unsigned i = 0; i < 256; ++i) {
                workers.emplace_back([&, i] {
                    lane = i;
                    for (unsigned b = 0; b < batch; ++b) {
                        select_row(sparse_rows, scores.data(), dims, rows.data(), counts.data(), b);
                        group.arrive_and_wait();
                    }
                });
            }
        }
        for (unsigned b = 0; b < batch; ++b) {
            assert(counts[b * 2 + 1] == dims[0] + b - 1);
            fwrite(&counts[b * 2], sizeof(unsigned), 1, stdout);
            fwrite(&rows[b * 2051], sizeof(unsigned), 2051, stdout);
        }
        fflush(stdout);
    }
}
