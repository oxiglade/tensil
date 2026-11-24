#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>

static NSString *const shader = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void residual(device const float *x [[buffer(0)]], device const float *r [[buffer(1)]], device const float *w [[buffer(2)]], device float *y [[buffer(3)]], constant uint &n [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    if (row >= n) return;
    for (uint c = 0; c < 3; ++c) {
        float v = r[row * 3 + c];
        for (uint k = 0; k < 3; ++k) v += w[c * 3 + k] * x[row * 3 + k];
        y[row * 3 + c] = max(v, 0.f);
    }
}
kernel void sum_rows(device const float *y [[buffer(0)]], device float *s [[buffer(1)]], constant uint &n [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    float v = 0.f;
    for (uint i = 0; i < n; ++i) v += y[i * 3 + c];
    s[c] = v;
}
)";

static id<MTLDevice> d;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> project, reduceRows;
static id<MTLBuffer> buffers[5];
static unsigned counts[4];
static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    auto p = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
    if (!p) { NSLog(@"%@", err); abort(); }
    ++counts[1]; return p;
}
extern "C" void setup(unsigned cap) {
    @autoreleasepool {
        d = MTLCreateSystemDefaultDevice();
        if (!d || !d.hasUnifiedMemory) abort();
        printf("Metal device=%s unified=%d registry=%llu\n", d.name.UTF8String, (int)d.hasUnifiedMemory, (unsigned long long)d.registryID);
        queue = [d newCommandQueue]; if (!queue) abort();
        NSError *err = nil;
        id<MTLLibrary> lib = [d newLibraryWithSource:shader options:nil error:&err];
        if (!lib) { NSLog(@"%@", err); abort(); }
        project = pipeline(lib, @"residual"); reduceRows = pipeline(lib, @"sum_rows");
        const unsigned sizes[] = {cap*3, cap*3, 9, cap*3, 3};
        for (unsigned i=0; i<5; ++i) {
            buffers[i] = [d newBufferWithLength:sizes[i]*sizeof(float) options:MTLResourceStorageModeShared];
            if (!buffers[i]) abort();
            ++counts[0];
        }
    }
}
extern "C" float *ptr(unsigned i) { return (float*)buffers[i].contents; }
extern "C" unsigned count(unsigned i) { return counts[i]; }
extern "C" int dispatch(unsigned n, unsigned writeRows, unsigned readRows) {
    @autoreleasepool {
        auto cb = [queue commandBuffer]; if (!cb) return -1; ++counts[2];
        auto p = [cb computeCommandEncoder]; if (!p) return -1; ++counts[3];
        [p setComputePipelineState:project];
        for (unsigned i=0; i<4; ++i) [p setBuffer:buffers[i] offset:0 atIndex:i];
        [p setBytes:&writeRows length:sizeof(writeRows) atIndex:4];
        [p dispatchThreadgroups:MTLSizeMake((n+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(8,1,1)];
        [p endEncoding];
        auto s = [cb computeCommandEncoder]; if (!s) return -1; ++counts[3];
        [s setComputePipelineState:reduceRows];
        [s setBuffer:buffers[3] offset:0 atIndex:0]; [s setBuffer:buffers[4] offset:0 atIndex:1];
        [s setBytes:&readRows length:sizeof(readRows) atIndex:2];
        [s dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(3,1,1)];
        [s endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return -1; }
        return 0;
    }
}
