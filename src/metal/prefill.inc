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

#ifdef TENSIL_VTAGS
#define prefill8 prefill8_vtags
#endif
kernel void prefill8(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                     device const float *v [[buffer(2)]], device float *y [[buffer(3)]],
#ifdef TENSIL_VTAGS
                     device const uchar *tags [[buffer(5)]],
#endif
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
#ifdef TENSIL_VTAGS
    for (uint chunk=32; chunk>(row+1)/16; --chunk) {
        uint last=tags[(chunk-1)*256+kh*128+d];
        if (last) { latestPlusOne=(chunk-1)*16+last; break; }
    }
#else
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
#endif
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

enum class D513Attention { Direct, Paired, Partitioned };

static D513Attention d513Attention() {
    static const auto route = [] {
        const char *mode = std::getenv("TENSIL_M5_D513_ATTENTION");
        if (!mode || !strcmp(mode,"paired")) return D513Attention::Paired;
        if (mode && !strcmp(mode,"partitioned")) return D513Attention::Partitioned;
        return D513Attention::Direct;
    }();
    return route;
}

extern "C" void *tensil_metal_decode_attention() {
    @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *)) {
            static id<MTLComputePipelineState> pipeline = []() -> id<MTLComputePipelineState> {
                auto device = sharedDevice();
                if (![device supportsFamily:MTLGPUFamilyApple7]) return nil;
                const bool m1 = [device.name isEqualToString:@"Apple M1 Max"] &&
                    [device.architecture.name isEqualToString:@"applegpu_g13s"];
                const auto route = tensil_metal_m5_max() ? d513Attention() : D513Attention::Direct;
                if (!m1 && route == D513Attention::Direct) return nil;
                const bool partition = route == D513Attention::Partitioned;
                auto options = rowMathOptions();
                if (partition) options.preprocessorMacros = @{@"TENSIL_D513_PARTITIONED": @1};
                else if (route == D513Attention::Paired)
                    options.preprocessorMacros = @{@"TENSIL_D513_ORDERED_PEAK": @1};
                NSString *source = [pointShader stringByAppendingString:@R"msl(
#ifdef TENSIL_D513_PARTITIONED
#define DECODE_KERNEL decode_attention_partitioned
#define DECODE_THREADS (keys == 513 ? 256u : 128u)
bool decode_partitions(device const float *q, device const float *k, device const float *v,
                       device float *y, uint keys, uint kvWidth, float scale, threadgroup float *p,
                       uint sg, uint lane) {
    const uint t = sg*32+lane;
    const uint first = sg*65, last = min(first+65,keys);
    threadgroup float *summaries = p+520;
    threadgroup float *local = summaries+131*sg;
    for (uint i=first+lane; i<last; i+=32) {
        float even=0, odd=0;
        for (uint j=0; j<128; j+=2) {
            even += q[j]*k[i*kvWidth+j];
            odd += q[j+1]*k[i*kvWidth+j+1];
        }
        p[i] = multiply(even+odd,scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        float peak = p[first];
        bool bad = false;
        for (uint i=first; i<last; ++i) {
            bad |= !isfinite(p[i]);
            peak = maximum(peak,p[i]);
        }
        local[128] = peak;
        local[130] = float(bad);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=first+lane; i<last; i+=32) {
        float x = p[i]-local[128];
        p[i] = x < -80.f ? exp_tail(x,1.f) : exp(x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        float sum = 0.f;
        for (uint i=first; i<last; ++i) sum = add(sum,p[i]);
        local[129] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=first+lane; i<last; i+=32) p[i] /= local[129];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 value = 0.f;
    bool bad = false;
    for (uint i=first; i<last; ++i) {
        const float4 x = *reinterpret_cast<device const float4 *>(v+i*kvWidth+4*lane);
        bad |= !all(isfinite(x));
        value += p[i]*x;
    }
    bad = simd_any(bad || !all(isfinite(value)));
    for (uint j=0; j<4; ++j) local[4*lane+j] = value[j];
    if (!lane) local[130] = float(bad || local[130] != 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // All lanes must take the same fallback before either path reaches another barrier.
    for (uint g=0; g<8; ++g)
        if (summaries[131*g+130] != 0.f) return false;
    if (t < 8) {
        float peak = summaries[128];
        for (uint g=1; g<8; ++g) peak = maximum(peak,summaries[131*g+128]);
        float x = summaries[131*t+128]-peak;
        p[t] = (x < -80.f ? exp_tail(x,1.f) : exp(x))*summaries[131*t+129];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 128) {
        float sum = 0.f, out = 0.f;
        for (uint g=0; g<8; ++g) sum += p[g];
        for (uint g=0; g<8; ++g) out += (p[g]/sum)*summaries[131*g+t];
        y[t] = out;
    }
    return true;
}
#else
#define DECODE_KERNEL decode_attention
#define DECODE_THREADS 128
#endif

#ifdef TENSIL_D513_ORDERED_PEAK
uint peak_pair(uint a, uint b) {
    if ((a & 0x7fffffffu) > 0x7f800000u) return a;
    if ((b & 0x7fffffffu) > 0x7f800000u) return b;
    return order_key(as_type<float>(a)) > order_key(as_type<float>(b)) ? a : b;
}

uint ordered_peak513(threadgroup const float *p, uint lane) {
    const uint first = 513u*lane/32u, end = 513u*(lane+1u)/32u;
    uint word = as_type<uint>(p[first]);
    for (uint i=first+1; i<end; ++i) word = peak_pair(word,as_type<uint>(p[i]));
    for (uint step=1; step<32; step*=2) {
        const uint sibling = simd_shuffle_xor(word,ushort(step));
        if ((lane & (2*step-1)) == 0) word = peak_pair(word,sibling);
    }
    return word;
}
#endif

kernel void DECODE_KERNEL(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                             device const float *v [[buffer(2)]], device float *y [[buffer(3)]],
                             constant uint *s [[buffer(4)]], threadgroup float *p [[threadgroup(0)]],
                             uint h [[threadgroup_position_in_grid]],
#ifdef TENSIL_D513_PARTITIONED
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint t = sg*32+lane;
#else
#ifdef TENSIL_D513_ORDERED_PEAK
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
#endif
                             uint t [[thread_index_in_threadgroup]]) {
#endif
    uint keys = s[9], kh = h/(s[10]/s[11]);
    q += h*128; k += kh*128; v += kh*128;
#ifdef TENSIL_D513_PARTITIONED
    if (keys == 513 && decode_partitions(q,k,v,y+h*128,keys,s[4],as_type<float>(s[13]),p,sg,lane)) return;
#endif
    for (uint i=t; i<keys; i+=DECODE_THREADS) {
        float even=0, odd=0;
        for (uint j=0; j<128; j+=2) {
            even += q[j]*k[i*s[4]+j];
            odd += q[j+1]*k[i*s[4]+j+1];
        }
        p[i] = multiply(even+odd,as_type<float>(s[13]));
    }
    threadgroup float den, m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TENSIL_D513_ORDERED_PEAK
    if (keys == 513) {
        if (!sg) {
            const uint word = ordered_peak513(p,lane);
            if (!lane) m = as_type<float>(word);
        }
    } else
#endif
    if (!t) {
        float a=p[0]; for (uint i=1;i<keys;++i) a=maximum(a,p[i]); m=a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=t;i<keys;i+=DECODE_THREADS) { float a=p[i]-m; p[i]=a < -80.f ? exp_tail(a,1.f) : exp(a); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!t) { float a=0; for (uint i=0;i<keys;++i) a=add(a,p[i]); den=a; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=t;i<keys;i+=DECODE_THREADS) p[i]/=den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef TENSIL_D513_PARTITIONED
    if (t >= 128) return;
#endif
    float even=0, odd=0;
    for (uint i=0;i+1<keys;i+=2) { even+=p[i]*v[i*s[4]+t]; odd+=p[i+1]*v[(i+1)*s[4]+t]; }
    if (keys&1) even+=p[keys-1]*v[(keys-1)*s[4]+t];
    y[h*128+t]=even+odd;
}
)msl"];
                NSError *error = nil;
                auto lib = [device newLibraryWithSource:source options:options error:&error];
                auto fn = [lib newFunctionWithName:(partition ? @"decode_attention_partitioned" : @"decode_attention")];
                auto pso = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
                if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < (partition ? 256u : 128u)) {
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
                          uint32_t out, id<MTLBuffer> tags=nil) {
    const bool decode = queries == 1 && keys <= 513 && p.heads == 2 && p.groups == 6;
    const bool m5Decode = decode && single && tensil_metal_m5_max();
    if (m5Decode && keys != 513) return false;
    const bool partition = m5Decode && d513Attention() == D513Attention::Partitioned;
    if (decode) pipeline = single;
    if (!pipeline || (!decode && (queries < 8 || queries % 8)) || keys < queries) return false;
    const uint32_t padded = (keys+7)&~7u;
    const size_t scratch = ((decode ? 1 : 8)*padded + (partition ? 8*131 : 0))*sizeof(float);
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
    if (tags) [enc setBuffer:tags offset:0 atIndex:5];
    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
    [enc setThreadgroupMemoryLength:scratch atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads,decode ? 1 : queries/8,1) threadsPerThreadgroup:MTLSizeMake(partition ? 256 : 128,1,1)];
    return true;
}
