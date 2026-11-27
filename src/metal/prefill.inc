static NSString *const prefillSource = @R"msl(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Strides { uint row, head; };
struct PrefillShape {
    Strides q, k, v, y;
    uint queries, keys, qHeads, kvHeads, causalOffset;
    float scale;
};

kernel void prefill8(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                     device const float *v [[buffer(2)]], device float *y [[buffer(3)]],
                     constant PrefillShape &s [[buffer(4)]], threadgroup float *p [[threadgroup(0)]],
                     uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint row = g.y*8;
    uint end = min(s.keys, s.causalOffset+row+8);
    uint end8 = end & ~7u, pitch = (s.keys+7) & ~7u;
    uint kh = g.x/(s.qHeads/s.kvHeads);
    q += size_t(g.x)*s.q.head;
    k += size_t(kh)*s.k.head;
    v += size_t(kh)*s.v.head;
    y += size_t(g.x)*s.y.head;
    for (uint t=sg*8; t<end8; t+=32) {
        simdgroup_float8x8 a, b, c(0.f), c1(0.f);
        for (uint d=0; d<128; d+=8) {
            simdgroup_load(a,q+size_t(row)*s.q.row+d,s.q.row);
            simdgroup_load(b,k+size_t(t)*s.k.row+d,s.k.row,ulong2(0),true);
            if (d < 64) simdgroup_multiply_accumulate(c,a,b,c);
            else simdgroup_multiply_accumulate(c1,a,b,c1);
        }
        c.thread_elements()[0] += c1.thread_elements()[0];
        c.thread_elements()[1] += c1.thread_elements()[1];
        simdgroup_store(c,p+t,pitch);
    }
    for (uint r=sg; r<8; r+=4) {
        for (uint t=end8; t<end; ++t) {
            float dot=0;
            for (uint d=lane; d<128; d+=32) dot += q[size_t(row+r)*s.q.row+d]*k[size_t(t)*s.k.row+d];
            dot=simd_sum(dot);
            if (!lane) p[r*pitch+t]=dot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r=sg; r<8; r+=4) {
        uint visible=min(s.keys,s.causalOffset+row+r+1);
        threadgroup float *pr=p+r*pitch;
        float m=-INFINITY, z=0;
        for (uint i=lane; i<visible; i+=32) m=max(m,pr[i]*s.scale);
        m=simd_max(m);
        for (uint i=lane; i<visible; i+=32) {
            float e=exp(pr[i]*s.scale-m);
            pr[i]=e; z+=e;
        }
        z=simd_sum(z);
        for (uint i=lane; i<visible; i+=32) pr[i]/=z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Only multiply V tiles visible to all eight rows: zero times a masked NaN is still NaN.
    uint common = min(s.keys,s.causalOffset+row+1) & ~7u;
    for (uint d=sg*8; d<128; d+=32) {
        simdgroup_float8x8 a,b,c(0.f);
        for (uint t=0; t<common; t+=8) {
            simdgroup_load(a,p+t,pitch);
            simdgroup_load(b,v+size_t(t)*s.v.row+d,s.v.row);
            simdgroup_multiply_accumulate(c,a,b,c);
        }
        simdgroup_store(c,y+size_t(row)*s.y.row+d,s.y.row);
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint d=sg*32+lane;
    uint latestPlusOne=0;
#ifdef TENSIL_SCAN_FOUR
    uint lower=min(s.keys,s.causalOffset+row+1), t=s.keys;
    for (; t-lower>=4; t-=4) {
        bool4 finite=isfinite(float4(v[size_t(t-1)*s.v.row+d],v[size_t(t-2)*s.v.row+d],
                                     v[size_t(t-3)*s.v.row+d],v[size_t(t-4)*s.v.row+d]));
        if (!all(finite)) { latestPlusOne=!finite.x?t:!finite.y?t-1:!finite.z?t-2:t-3; break; }
    }
    for (; !latestPlusOne && t>lower; --t) {
#else
    for (uint t=s.keys; t>min(s.keys,s.causalOffset+row+1); --t) {
#endif
        if (!isfinite(v[size_t(t-1)*s.v.row+d])) { latestPlusOne=t; break; }
    }
    for (uint r=0; r<8; ++r) {
        uint visible=min(s.keys,s.causalOffset+row+r+1);
        size_t index=size_t(row+r)*s.y.row+d;
        float acc=y[index];
        for (uint t=common; t<visible; ++t) acc+=p[r*pitch+t]*v[size_t(t)*s.v.row+d];
        y[index]=latestPlusOne>visible ? NAN : acc;
    }
}
)msl";

extern "C" void *tensil_metal_prefill_pipeline() {
    @autoreleasepool {
        static id<MTLComputePipelineState> pipeline = []() -> id<MTLComputePipelineState> {
            auto device = sharedDevice();
            if (![device supportsFamily:MTLGPUFamilyApple7]) return nil;
            auto options = [MTLCompileOptions new];
            if (@available(macOS 15.0,*)) options.mathMode = MTLMathModeSafe;
            else options.fastMathEnabled = NO;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
            if (@available(macOS 14.0, *)) {
                if (([device.name isEqualToString:@"Apple M1 Max"] && [device.architecture.name isEqualToString:@"applegpu_g13s"]) ||
                    ([device.name isEqualToString:@"Apple M5 Max"] && [device.architecture.name isEqualToString:@"applegpu_g17s"]))
                    options.preprocessorMacros = @{@"TENSIL_SCAN_FOUR": @1};
            }
#endif
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:prefillSource options:options error:&error];
            auto fn = [lib newFunctionWithName:@"prefill8"];
            auto pso = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
            if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128) return nil;
            count(1);
            return pso;
        }();
        return (__bridge void *)pipeline;
    }
}

extern "C" void *tensil_metal_decode_attention() {
    @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *)) {
            static id<MTLComputePipelineState> pipeline = []() -> id<MTLComputePipelineState> {
                auto device = sharedDevice();
                if (![device supportsFamily:MTLGPUFamilyApple7] || ![device.name isEqualToString:@"Apple M1 Max"] ||
                    ![device.architecture.name isEqualToString:@"applegpu_g13s"]) return nil;
                NSString *source = [pointShader stringByAppendingString:@R"msl(
kernel void decode_attention(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                             device const float *v [[buffer(2)]], device float *y [[buffer(3)]],
                             constant uint *s [[buffer(4)]], threadgroup float *p [[threadgroup(0)]],
                             uint h [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    uint keys = s[9], kh = h/(s[10]/s[11]);
    q += h*128; k += kh*128; v += kh*128;
    for (uint i=t; i<keys; i+=128) {
        float even=0, odd=0;
        for (uint j=0; j<128; j+=2) {
            even += q[j]*k[i*s[4]+j];
            odd += q[j+1]*k[i*s[4]+j+1];
        }
        p[i] = multiply(even+odd,as_type<float>(s[13]));
    }
    threadgroup float den, m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) {
        float a=p[0]; for (uint i=1;i<keys;++i) a=maximum(a,p[i]); m=a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=t;i<keys;i+=128) { float a=p[i]-m; p[i]=a < -80.f ? exp_tail(a,1.f) : exp(a); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) { float a=0; for (uint i=0;i<keys;++i) a=add(a,p[i]); den=a; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=t;i<keys;i+=128) p[i]/=den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float even=0, odd=0;
    for (uint i=0;i+1<keys;i+=2) { even+=p[i]*v[i*s[4]+t]; odd+=p[i+1]*v[(i+1)*s[4]+t]; }
    if (keys&1) even+=p[keys-1]*v[(keys-1)*s[4]+t];
    y[h*128+t]=even+odd;
}
)msl"];
                NSError *error = nil;
                auto lib = [device newLibraryWithSource:source options:rowMathOptions() error:&error];
                auto fn = [lib newFunctionWithName:@"decode_attention"];
                auto pso = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
                if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128) {
                    NSLog(@"decode_attention unavailable: %@", error.localizedDescription ?: @"missing or incompatible pipeline");
                    return nil;
                }
                count(1);
                return pso;
            }();
            return (__bridge void *)pipeline;
        }
#endif
        return nullptr;
    }
}

static bool encodePrefill(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline, id<MTLComputePipelineState> single,
                          const Prefill &p, uint32_t queries, uint32_t keys, const Slots &slots,
                          uint32_t out) {
    bool decode = queries == 1 && keys <= 513 && p.heads == 2 && p.groups == 6;
    if (decode) pipeline = single;
    if (!pipeline || (!decode && (queries < 8 || queries % 8)) || keys < queries) return false;
    const uint32_t padded = (keys+7)&~7u;
    const size_t scratch = (decode ? 1 : 8)*padded*sizeof(float);
    if (scratch + pipeline.staticThreadgroupMemoryLength > pipeline.device.maxThreadgroupMemoryLength) return false;
    const uint32_t heads = p.heads*p.groups, qw = heads*128, kw = p.heads*128;
    struct Shape { uint32_t qrow, qhead, krow, khead, vrow, vhead, yrow, yhead;
                   uint32_t queries, keys, qHeads, kvHeads, causalOffset; float scale; };
    const Shape shape{qw,128,kw,128,kw,128,qw,128,queries,keys,heads,p.heads,keys-queries,p.scale};
    id<MTLBuffer> buffers[] = {slots[p.q], slots[p.k], slots[p.v], slots[out]};
    const size_t counts[] = {size_t(queries)*qw, size_t(keys)*kw, size_t(keys)*kw, size_t(queries)*qw};
    for (unsigned i=0; i<4; ++i)
        if (buffers[i].length/sizeof(float) < counts[i]) return false;
    [enc setComputePipelineState:pipeline];
    for (unsigned i=0; i<4; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
    [enc setThreadgroupMemoryLength:scratch atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads,decode ? 1 : queries/8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    return true;
}
