#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

using namespace std;
using uint3 = array<uint32_t, 3>;
#define thread
#define device

// Dot products don't depend on earlier softmax updates. Record one pass of
// lane contributions, then replay each lane with the complete reductions.
static float dots[64];
static unsigned row;
static bool record;
float simd_sum(float x) {
    if (record) dots[row] += x;
    return dots[row++];
}

#include "qsa_partial.hpp"
#include "qsa_int8.hpp"
#include "qsa_merge.hpp"

// CubeCL can emit the two attributed Metal arguments in either order.
struct Position {
    unsigned tid;
    uint3 group;
    operator unsigned() const { return tid; }
    operator uint3() const { return group; }
};

template<class T> vector<T> read_input(size_t n) {
    vector<T> buf(n);
    if (n && fread(buf.data(), sizeof(T), n, stdin) != n) exit(1);
    return buf;
}

int main() {
    auto dims = read_input<uint32_t>(3);
    unsigned batch = dims[0], history = dims[1];
    bool packed = dims[2];
    auto count = read_input<uint32_t>(batch * 2);
    auto ids = read_input<uint32_t>(batch == 1 ? count[0] : batch * 2051);
    auto qg = read_input<float>(batch * 8192);
    auto k = read_input<float>((packed ? batch : history) * 512);
    auto v = read_input<float>(k.size());
    auto pages = read_input<uint32_t>(packed ? (history + 255) / 256 : 0);
    auto words = read_input<uint32_t>(pages.size() * 256 * 272);
    unsigned parts = batch == 1 ? (count[0] + 63) / 64 : 33;
    vector<float> tmp(batch * parts * 16 * 258, NAN), out(batch * 4096, NAN);
    for (unsigned split = 0; split < batch * parts; ++split) {
        for (unsigned h = 0; h < 16; ++h) {
            fill_n(dots, 64, 0.f);
            for (int pass = 0; pass < 2; ++pass) {
                record = pass == 0;
                for (unsigned lane = 0; lane < 32; ++lane) {
                    row = 0;
                    Position pos{h % 8 * 32 + lane, {h / 8, split % parts, split / parts}};
                    if (packed)
                        qsa_int8(qg.data(), k.data(), v.data(), ids.data(), count.data(),
                                 tmp.data(), pages.data(), words.data(), pos, pos);
                    else
                        qsa_partial(qg.data(), k.data(), v.data(), ids.data(), count.data(),
                                    tmp.data(), pos, pos);
                }
            }
        }
    }
    for (unsigned h = 0; h < batch * 16; ++h)
        for (unsigned d = 0; d < 256; ++d) {
            Position pos{d, {h % 16, 0, h / 16}};
            qsa_merge(qg.data(), tmp.data(), count.data(), out.data(), pos, pos);
        }
    fwrite(out.data(), sizeof(float), out.size(), stdout);
}
