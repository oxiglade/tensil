#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fixture.h"
#ifdef NDEBUG
#error assertions required
#endif
extern void *prepare_arm(size_t, bool);
extern void reserve_arm(void *, size_t);
extern Sample run_arm(void *, size_t, uint8_t);
extern void finish_arm(void *);
static Fixture spec;
typedef struct {
    void *state;
    uint64_t calls;
} Arm;
static Arm arms[2];
static uint32_t records[4*MAX_CALLS+36][3];
static size_t used;

static uint64_t stamp(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return t.tv_sec * 1000000000ULL + t.tv_nsec;
}

static uint64_t call(int i, int j, int phase) {
    Arm *a = &arms[i];
    Sample s = run_arm(a->state, j, phase ? 0 : (i ? 0x5a : 0xa5));
    assert(s.index == a->calls++ && s.ns && s.read <= s.ns && s.ns <= UINT32_MAX);
    assert(s.words == spec.words && s.joined == (phase ? 0 : spec.joined));
    assert(used < sizeof records / sizeof *records);
    records[used][0] = phase * 32 + j * 2 + i;
    records[used][1] = s.ns;
    records[used++][2] = s.read;
    return s.ns;
}

int main(int argc, char **argv) {
    assert(argc == 5);
    int cell = atoi(argv[1]), row = atoi(argv[2]);
    assert(row >= 0 && row < 16);
    spec = fixture(cell);
    assert(spec.words && spec.inputs >= 2 && spec.inputs <= 16 && spec.cap <= MAX_CALLS);
    int mirror = row >= 8, k = mirror ? 15-row : row;
    const int count = 2;
    assert(!strcmp(argv[3], "ss"));
    int parity = !strcmp(argv[4], "parity");
    assert(parity || !strcmp(argv[4], "time"));
    int inputs = parity ? spec.inputs : 2;
    int first = __builtin_parity(k) ^ mirror;
    fprintf(stderr, "pair %d %d %s %s\n", cell, row, argv[3], argv[4]);
    for (int step=1; step<3; step++) for (int pos=0; pos<count; pos++) {
        int i = pos ^ ((k >> step) & 1) ^ mirror;
        if (step == 1) {
            fprintf(stderr, "prepare %d\n", i);
            arms[i].state = prepare_arm(cell, false);
            assert(arms[i].state && arms[i].state != arms[1-i].state);
            fprintf(stderr, "state %d %p\n", i, arms[i].state);
        }
        if (step == 2) {
            fprintf(stderr, "reserve %d\n", i);
            reserve_arm(arms[i].state, inputs);
        }
    }
#ifdef MAP_GATE
    fputs("ready\n", stderr);
    assert(getchar()==1);
#endif
    for (int j=0; j<inputs; j++) for (int p=0; p<count; p++) {
        fprintf(stderr, "cold %d\n", first^p);
        call(first^p, j, 0);
    }
    if (!parity) {
        uint64_t warm[2] = {0,0};
        do {
            for (int j=0; j<2; j++) for (int p=0; p<count; p++)
                warm[first^p] += call(first^p, j, 1);
        } while (warm[0] < spec.warm || warm[count-1] < spec.warm);
        int phase = (int[]){0,1,3,5,6,7,2,4}[k];
        int arm[16], input[16], seen[2] = {0,0};
        for (int t=0; t<16; t++) {
            arm[t] = ("AAABABBB"[(t+phase)%8]-'A') ^ mirror;
            input[t] = (seen[arm[t]]++ % 2) ^ (t >= 8);
        }
        int total = 0;
        for (int w=0; w<2; w++) {
            uint64_t elapsed[2] = {0,0};
            for (int t=14; t<16; t++) call(arm[t], input[t], 2+2*w);
            uint64_t start = stamp();
            int calls = 0;
            do {
                assert(total + 16/count <= spec.cap);
                for (int t=0; t<16; t++) elapsed[arm[t]] += call(arm[t], input[t], 3+2*w);
                total += 16/count;
                calls += 16/count;
            } while (calls < spec.calls || elapsed[0] < spec.window || elapsed[count-1] < spec.window);
            fprintf(stderr, "window %d %" PRIu64 " %" PRIu64 " %d\n", w, start, stamp(), calls);
        }
    }
    for (int i=0; i<count; i++) finish_arm(arms[i].state);
    assert(fwrite(records, sizeof *records, used, stdout) == used && !fflush(stdout));
    fprintf(stderr, "complete %zu\n", used);
}
