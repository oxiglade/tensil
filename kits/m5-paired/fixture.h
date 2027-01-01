#include <stdint.h>
#include <stdlib.h>
#include <stdbool.h>

typedef struct { uint64_t ns, read, index, words, joined; } Sample;
typedef struct { int inputs; uint64_t words, joined; int cap, calls; uint64_t warm, window; } Fixture;
enum { MAX_CALLS = 500000 };

#ifdef METAL_LOCAL
static inline Fixture fixture(int cell) {
    Fixture f = {2, 0, 0, MAX_CALLS, 22, 1000000000, 1000000000};
    if (cell < 0 || cell > 2) abort();
    f.words = (int[]){396,1536,8960}[cell];
    if (cell == 2) f.joined = 17920;
    return f;
}
#else
#include "cuda_fixture.h"
#endif
