#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern NSString *activeRowsShader();
using Clock = std::chrono::steady_clock;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
constexpr unsigned K = 2880, M = 5760, G = K/32, N = 512, W = M*K;
constexpr size_t guard = 64, reservation = W + M + guard;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static Buffer codes, scales, x, out, dense;
static Pipeline direct, packed8, folded1, folded8, dense8, unpack, blocked;

static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
static Buffer buffer(size_t bytes) {
    auto b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    assert(b && b.length == bytes);
    return b;
}
static Pipeline compile(id<MTLLibrary> lib, NSString *name, unsigned format=0, unsigned tile=0) {
    NSError *e = nil;
    id<MTLFunction> f;
    if (tile) {
        auto constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&format type:MTLDataTypeUInt atIndex:0];
        [constants setConstantValue:&tile type:MTLDataTypeUInt atIndex:1];
        f = [lib newFunctionWithName:name constantValues:constants error:&e];
    } else f = [lib newFunctionWithName:name];
    if (!f) { NSLog(@"%@ %@", name, e); abort(); }
    auto p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) { NSLog(@"%@ %@", name, e); abort(); }
    return p;
}

struct Plan { Pipeline kernel; Buffer scratch; unsigned tile; };
static Plan prepareFolded(size_t limit, unsigned tile) {
    if (limit < reservation) return {packed8, nil, 8};
    auto exps = static_cast<const uint8_t *>(scales.contents);
    for (unsigned i=0; i<M; ++i) {
        auto [lo, hi] = std::minmax_element(exps+i*G, exps+(i+1)*G);
        if (*hi-*lo > 3 || *lo < 2 || *hi > 252) return {packed8, nil, 8};
    }
    auto s = buffer(reservation);
    auto bytes = static_cast<uint8_t *>(s.contents);
    for (unsigned i=0; i<M; ++i) bytes[W+i] = *std::min_element(exps+i*G, exps+(i+1)*G);
    memset(bytes+W+M, 0xa7, guard);
    return {tile == 1 ? folded1 : folded8, s, tile};
}

struct Sample { double wall, gpu; };
static Sample run(const Plan &plan, unsigned n) {
    @autoreleasepool {
        auto start = Clock::now();
        auto cb = [queue commandBuffer];
        unsigned dims[] = {n,G,M,0};
        if (plan.scratch) {
            auto e = [cb computeCommandEncoder];
            [e setComputePipelineState:unpack];
            [e setBuffer:codes offset:0 atIndex:0];
            [e setBuffer:scales offset:0 atIndex:1];
            [e setBuffer:plan.scratch offset:0 atIndex:2];
            [e setBytes:dims length:sizeof(dims) atIndex:3];
            [e dispatchThreads:MTLSizeMake(W/2,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [e endEncoding];
        }
        auto e = [cb computeCommandEncoder];
        assert(cb && e);
        [e setComputePipelineState:plan.kernel];
        [e setBuffer:x offset:0 atIndex:0];
        if (plan.kernel == direct) {
            [e setBuffer:x offset:0 atIndex:1];
            [e setBuffer:codes offset:0 atIndex:2];
            [e setBuffer:scales offset:0 atIndex:5];
        } else {
            Buffer w = plan.scratch ?: (plan.kernel == dense8 || plan.kernel == blocked ? dense : codes);
            [e setBuffer:w offset:0 atIndex:1];
            [e setBuffer:scales offset:0 atIndex:2];
        }
        [e setBuffer:out offset:0 atIndex:3];
        [e setBytes:dims length:sizeof(dims) atIndex:4];
        if (plan.tile == 32) {
            static_assert(M%64 == 0 && K%32 == 0);
            [e dispatchThreadgroups:MTLSizeMake(M/64,(n+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else {
            [e dispatchThreadgroups:MTLSizeMake(M/32,(n+plan.tile-1)/plan.tile,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        auto wall = ms(start);
        if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); abort(); }
        assert(cb.GPUEndTime > cb.GPUStartTime);
        return {wall, 1000*(cb.GPUEndTime-cb.GPUStartTime)};
    }
}

static void check(const Plan &plan, unsigned n, const float *oracle) {
    auto y = static_cast<const float *>(out.contents);
    for (unsigned r=0; r<n; ++r) for (unsigned j=0; j<M; ++j) {
        float want = oracle[(r%7)*M+j] + float(r/7)/8 * oracle[7*M+j];
        if (!r) want *= 1.f+0x1p-20f;
        if (memcmp(y+r*M+j, &want, 4)) {
            fprintf(stderr,"n=%u row=%u col=%u actual=%a expected=%a\n",n,r,j,y[r*M+j],want); abort();
        }
    }
    assert(std::all_of(y+n*M, y+(N+1)*M, [](float v){return v == -12345.f;}));
    if (plan.scratch) {
        auto end = static_cast<const uint8_t *>(plan.scratch.contents)+W+M;
        assert(std::all_of(end,end+guard,[](auto v){return v == 0xa7;}));
    }
}

int main(int argc, char **argv) { @autoreleasepool {
    assert(argc == 4);
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto data = [NSData dataWithContentsOfFile:@(argv[1])];
    auto oracle = [NSData dataWithContentsOfFile:@(argv[2])];
    assert(data.length == 8+W/2+M*G && oracle.length == 8*M*sizeof(float));
    unsigned dims[2]; memcpy(dims,data.bytes,8); assert(dims[0]==M && dims[1]==G);
    auto start = Clock::now();
    dev = MTLCreateSystemDefaultDevice(); assert(dev.hasUnifiedMemory);
    queue = [dev newCommandQueue]; assert(queue);
    NSError *err = nil;
    auto extra = [NSString stringWithContentsOfFile:@(argv[3]) encoding:NSUTF8StringEncoding error:&err];
    assert(extra);
    auto options = [MTLCompileOptions new]; options.mathMode = MTLMathModeSafe;
    auto lib = [dev newLibraryWithSource:[activeRowsShader() stringByAppendingString:extra] options:options error:&err];
    if (!lib) { NSLog(@"%@",err); abort(); }
    direct=compile(lib,@"project_fp4"); unpack=compile(lib,@"unpack");
    packed8=compile(lib,@"reuse",0,8); folded1=compile(lib,@"reuse",1,1);
    folded8=compile(lib,@"reuse",1,8); dense8=compile(lib,@"reuse",2,8);
    const bool denseOnly = getenv("BLOCKED_FP32") != nullptr;
    const bool matched = getenv("MATCHED_PACKED") != nullptr;
    if (denseOnly || matched) {
        blocked=compile(lib,@"blocked_project",2,32);
        assert(blocked.threadExecutionWidth == 32 && blocked.maxTotalThreadsPerThreadgroup >= 128);
    }
    printf("device=%s compile_and_device_ms=%.3f\n",dev.name.UTF8String,ms(start));
    start=Clock::now();
    codes=buffer(W/2); scales=buffer(M*G); x=buffer(N*K*4); out=buffer((N+1)*M*4);
    auto w = static_cast<const uint8_t *>(data.bytes)+8;
    memcpy(codes.contents,w,W/2); memcpy(scales.contents,w+W/2,M*G);
    auto xs = static_cast<float *>(x.contents);
    const unsigned hot[] = {0,1,31,32,K-1};
    for (unsigned r=0;r<N;++r) {
        for (unsigned k=0;k<K;++k) {
            float v;
            if (r%7 < 5) v = k==hot[r%7] ? (!r ? 1.f+0x1p-20f : 1.f) : 0.f;
            else if (r%7 == 5) v = int((k*7+3)%17)-8;
            else v = int(1+k%8)*(k%11<6 ? -1 : 1);
            xs[r*K+k] = v + (k==K/2 ? float(r/7)/8 : 0.f);
        }
    }
    printf("shared_setup_ms=%.3f packed_bytes=%u input_bytes=%lu output_with_guard_bytes=%lu\n",ms(start),W/2+M*G,(unsigned long)x.length,(unsigned long)out.length);
    start=Clock::now();
    auto fallback=prepareFolded(reservation-1,8);
    assert(fallback.kernel==packed8 && !fallback.scratch && !prepareFolded(0,8).scratch);
    auto full=prepareFolded(reservation,8); assert(full.scratch.length==reservation);
    printf("fold_setup_ms=%.3f expansion=%u row_exponents=%u test_guard=%zu reserved=%zu one_byte_short_fallback=packed8\n",ms(start),W,M,guard,reservation);
    start=Clock::now(); dense=buffer(W*4);
    constexpr float decode[] = {0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6};
    for (unsigned i=0;i<W;++i) static_cast<float *>(dense.contents)[i] = std::ldexp(decode[(w[i/2] >> (4*(i%2))) & 15],int(w[W/2+i/32])-127);
    printf("dense_reference_setup_ms=%.3f dense_bytes=%lu\n",ms(start),(unsigned long)dense.length);
    struct Case { const char *name; Plan plan; };
    std::vector<Case> cases = {{"direct",{direct,nil,1}}, {"reuse8",fallback}, {"expand1",{folded1,full.scratch,1}}, {"expand8",full}, {"dense8",{dense8,nil,8}}};
    std::vector<unsigned> rows = {1,2,4,8,9,16,64,512};
    if (matched) {
        cases = {{"blocked",{blocked,nil,32}}, {"tile_packed",{compile(lib,@"blocked_project",0,32),nil,32}},
                 {"tile_expand",{compile(lib,@"blocked_project",1,32),full.scratch,32}}};
        rows = {64,65};
    } else if (denseOnly) {
        cases = {{"dense8",{dense8,nil,8}}, {"blocked",{blocked,nil,32}}};
        rows = {8,64,512};
    }
    const bool reverse = getenv("REVERSE_SWEEP") != nullptr;
    if (reverse) std::reverse(rows.begin(),rows.end());
    for (unsigned h=0;h<rows.size();++h) {
        unsigned n=rows[h];
        for (unsigned round=0;round<13;++round) for (unsigned t=0;t<cases.size();++t) {
            const auto &[name, plan] = cases[(t+round+h+(reverse ? 2 : 0))%cases.size()];
            bool verify = round==0 || ((denseOnly || matched) && round==12);
            if (verify) {
                std::fill_n(static_cast<float *>(out.contents),(N+1)*M,-12345.f);
                if (plan.scratch) memset(plan.scratch.contents,0x5a,W);
            }
            auto s=run(plan,n);
            if (verify) check(plan,n,static_cast<const float *>(oracle.bytes));
            printf("sample,%u,%s,%u,%.6f,%.6f\n",n,name,round,s.wall,s.gpu);
        }
    }
    puts(matched ? "PASS: matched dense, packed, and timed expansion; active bits, output and scratch guards in rounds 0 and 12" : denseOnly ? "PASS: dense8 and blocked, active output bits and tails in rounds 0 and 12"
                   : "PASS: all five paths, active outputs, tails, scratch guard and budget fallback");
} }
