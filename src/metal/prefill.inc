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
#ifdef TENSIL_PREFILL_REG
    simdgroup_float8x8 qa[16];
    for (uint d=0; d<16; ++d) simdgroup_load(qa[d],q+size_t(row)*s.q.row+8*d,s.q.row);
#endif
    for (uint t=sg*8; t<end8; t+=32) {
        simdgroup_float8x8 a, b, c(0.f), c1(0.f);
        for (uint d=0; d<128; d+=8) {
#ifdef TENSIL_PREFILL_REG
            a = qa[d/8];
#else
            simdgroup_load(a,q+size_t(row)*s.q.row+d,s.q.row);
#endif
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
#ifdef TENSIL_PREFILL_REG
    {
        simdgroup_float8x8 a, b[4], c[4];
        for (uint j=0; j<4; ++j) c[j]=simdgroup_float8x8(0.f);
        for (uint t=0; t<common; t+=8) {
            simdgroup_load(a,p+t,pitch);
            for (uint j=0; j<4; ++j) simdgroup_load(b[j],v+size_t(t)*s.v.row+sg*8+32*j,s.v.row);
            for (uint j=0; j<4; ++j) simdgroup_multiply_accumulate(c[j],a,b[j],c[j]);
        }
        for (uint j=0; j<4; ++j) simdgroup_store(c[j],y+size_t(row)*s.y.row+sg*8+32*j,s.y.row);
    }
#else
    for (uint d=sg*8; d<128; d+=32) {
        simdgroup_float8x8 a,b,c(0.f);
        for (uint t=0; t<common; t+=8) {
            simdgroup_load(a,p+t,pitch);
            simdgroup_load(b,v+size_t(t)*s.v.row+d,s.v.row);
            simdgroup_multiply_accumulate(c,a,b,c);
        }
        simdgroup_store(c,y+size_t(row)*s.y.row+d,s.y.row);
    }
#endif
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

// Whether prefill8 was built with the four-column V scan, and prefill8 dispatches by the scan that ran
// (prefill8_vtags always scans four), for the route record.
static std::atomic_bool prefillScanFour;
static std::atomic_uint prefillScanRuns[2];
// Tagged V appends and tagged prefill8 dispatches, each by whether the generated pair ran, for the route record.
static std::atomic_uint vTagRuns[2][2];
static std::atomic_bool prefillReg;

// TENSIL_PREFILL8=reg keeps Q in registers and loads each P tile once for all four V columns;
// every output keeps its summation order. Any other value makes every run fail.
static bool prefill8Invalid() {
    static const bool invalid = [] {
        const char *mode = std::getenv("TENSIL_PREFILL8");
        if (!mode || !strcmp(mode, "reg")) return false;
        NSLog(@"invalid TENSIL_PREFILL8=%s: expected reg", mode);
        return true;
    }();
    return invalid;
}

static NSDictionary *prefillMacros(NSDictionary *macros) {
    if (!std::getenv("TENSIL_PREFILL8") || prefill8Invalid()) return macros;
    NSMutableDictionary *with = macros ? [macros mutableCopy] : [NSMutableDictionary dictionary];
    with[@"TENSIL_PREFILL_REG"] = @1;
    prefillReg = true;
    return with;
}

static id<MTLComputePipelineState> flashF32Pipeline();

extern "C" void *tensil_metal_prefill_pipeline() {
    @autoreleasepool {
        flashF32Pipeline();
        static id<MTLComputePipelineState> pipeline = []() -> id<MTLComputePipelineState> {
            auto device = sharedDevice();
            if (!hasFamily(device, MTLGPUFamilyApple7)) return nil;
            auto options = [MTLCompileOptions new];
            if (@available(macOS 15.0,*)) options.mathMode = MTLMathModeSafe;
            else options.fastMathEnabled = NO;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
            if (@available(macOS 14.0, *)) {
                if ((isGpu(device, @"Apple M1 Max", @"applegpu_g13s")) ||
                    (isGpu(device, @"Apple M5 Max", @"applegpu_g17s")) || m1Prefill(device, "scan4"))
                    options.preprocessorMacros = @{@"TENSIL_SCAN_FOUR": @1};
            }
#endif
            prefillScanFour = options.preprocessorMacros[@"TENSIL_SCAN_FOUR"] != nil;
            options.preprocessorMacros = prefillMacros(options.preprocessorMacros);
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:prefillSource options:options error:&error];
            auto fn = [lib newFunctionWithName:@"prefill8"];
            auto pso = makePipeline(device, fn, &error, false, @"scan");
            if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128) return nil;
            count(1);
            return pso;
        }();
        return (__bridge void *)pipeline;
    }
}

// The V scan and register switches prefill8 was built with: bit 0 the four-column scan, bit 1 reg.
extern "C" uint32_t tensil_metal_prefill_variant() {
    return uint32_t(prefillScanFour.load()) | uint32_t(prefillReg.load()) << 1;
}

// Generated prefill8 variants from `sources`, one per key capacity in increasing order, compiled once per
// process with the stock kernel's options; null if any fails. encodePrefill tells the returned array from
// a stock pipeline by its class.
extern "C" void *tensil_metal_prefill_generated(const char *const *sources, size_t len) {
    @autoreleasepool {
        static NSArray<id<MTLComputePipelineState>> *set = [&]() -> NSArray<id<MTLComputePipelineState>> * {
            auto device = sharedDevice();
            auto options = [MTLCompileOptions new];
            if (@available(macOS 15.0,*)) options.mathMode = MTLMathModeSafe;
            else options.fastMathEnabled = NO;
            NSMutableArray<id<MTLComputePipelineState>> *made = [NSMutableArray array];
            for (size_t i=0; i<len; ++i) {
                NSError *error = nil;
                auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:sources[i]] options:options error:&error];
                auto fn = [lib newFunctionWithName:@"prefill8"];
                auto pso = makePipeline(device, fn, &error, true, @"scan");
                if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128 ||
                    pso.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) {
                    NSLog(@"generated prefill8 unavailable: %@", error.localizedDescription ?: @"incompatible pipeline");
                    return nil;
                }
                count(1);
                [made addObject:pso];
            }
            return made;
        }();
        return (__bridge void *)set;
    }
}

#ifdef TENSIL_METAL_TEST_HOOKS
static thread_local unsigned failTagPipeline;
extern "C" unsigned tensil_metal_test_tag_failure(unsigned stage) {
    return std::exchange(failTagPipeline, stage);
}
#endif

// The generated post_vtags and prefill8_vtags, compiled once per process as the stock pair is: @[writer, @[attention]],
// the attention in a list as encodePrefill takes generated prefill8 variants. Null if either fails.
extern "C" void *tensil_metal_vtags_generated(const char *writer, const char *attention) {
    @autoreleasepool {
        static NSArray *pair = [&]() -> NSArray * {
            auto device = sharedDevice();
            auto options = [MTLCompileOptions new];
            if (@available(macOS 15.0,*)) options.mathMode = MTLMathModeSafe;
            else options.fastMathEnabled = NO;
            auto w = (__bridge id<MTLComputePipelineState>)tensil_metal_generated_pipeline(writer, "post_vtags");
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:attention] options:options error:&error];
            auto fn = [lib newFunctionWithName:@"prefill8"];
            auto a = makePipeline(device, fn, &error, true, @"vtags");
            NSUInteger maxThreads = w.maxTotalThreadsPerThreadgroup;
#ifdef TENSIL_METAL_TEST_HOOKS
            switch (tensil_metal_test_tag_failure(0)) {
                case 1: w = nil; break;
                case 2: a = nil; break;
                case 3: maxThreads = 255; break;
            }
#endif
            if (w.threadExecutionWidth != 32 || maxThreads < 256 || a.threadExecutionWidth != 32 ||
                a.maxTotalThreadsPerThreadgroup < 128 || a.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) {
                NSLog(@"generated V-tag pipelines unavailable: %@", error.localizedDescription ?: @"incompatible pipeline");
                return nil;
            }
            count(1);
            return @[w, @[a]];
        }();
        return (__bridge void *)pair;
    }
}

enum class D513Attention : uint32_t { Direct, Paired, Partitioned };

static D513Attention d513Attention() {
    static const auto route = [] {
        const char *mode = std::getenv("TENSIL_M5_D513_ATTENTION");
        if (!mode || !strcmp(mode,"paired")) return D513Attention::Paired;
        if (mode && !strcmp(mode,"partitioned")) return D513Attention::Partitioned;
        return D513Attention::Direct;
    }();
    return route;
}

extern "C" D513Attention tensil_metal_decode_mode() {
    return tensil_metal_m5_max() ? d513Attention() : D513Attention::Direct;
}

extern "C" void *tensil_metal_decode_attention(const char *generated) {
    @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *)) {
            auto make = [](const char *generated) -> id<MTLComputePipelineState> {
                auto device = sharedDevice();
                if (!hasFamily(device, MTLGPUFamilyApple7)) return nil;
                // Needs only Apple7's simdgroup ops and 2 KB of threadgroup memory per 513 keys; the
                // capability route runs it on any Apple7 GPU. On M5 TENSIL_M5_D513_ATTENTION=direct
                // keeps the unfused stages for A/B runs.
                const auto route = tensil_metal_decode_mode();
                const bool m1 = isGpu(device, @"Apple M1 Max", @"applegpu_g13s");
                if (tensil_metal_m5_max() ? route == D513Attention::Direct : !m1 && !tensil_metal_capability() && !(generated && tensil_metal_m2_prefill())) return nil;
                const bool partition = route == D513Attention::Partitioned;
                auto options = rowMathOptions();
                if (partition) options.preprocessorMacros = @{@"TENSIL_D513_PARTITIONED": @1};
                else if (route == D513Attention::Paired)
                    options.preprocessorMacros = @{@"TENSIL_D513_ORDERED_PEAK": @1};
                NSString *source = generated ? [NSString stringWithUTF8String:generated] : [pointShader stringByAppendingString:@R"msl(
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
                auto pso = makePipeline(device, fn, &error, generated != nullptr);
                if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < (partition ? 256u : 128u)) {
                    NSLog(@"decode_attention unavailable: %@", error.localizedDescription ?: @"missing or incompatible pipeline");
                    return nil;
                }
                count(1);
                return pso;
            };
            if (generated) {
                static id<MTLComputePipelineState> pipeline = make(generated);
                return (__bridge void *)pipeline;
            }
            static id<MTLComputePipelineState> pipeline = make(nullptr);
            return (__bridge void *)pipeline;
        }
#endif
        return nullptr;
    }
}

static bool encodePrefill(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline, id<MTLComputePipelineState> single,
                          const Prefill &p, uint32_t queries, uint32_t keys, const Slots &slots,
                          uint32_t out, id<MTLBuffer> tags=nil, NSArray<id<MTLComputePipelineState>> *generated=nil) {
    const bool decode = queries == 1 && keys <= 513 && p.heads == 2 && p.groups == 6;
    const bool m5Decode = decode && single && tensil_metal_m5_max();
    if (decode && single && keys != 513 && !tensil_metal_capability() && (m5Decode || tensil_metal_m2_prefill())) return false;
    const bool partition = m5Decode && d513Attention() == D513Attention::Partitioned;
    if (decode) pipeline = single;
    const uint32_t padded = (keys+7)&~7u;
    size_t scratch = ((decode ? 1 : 8)*padded + (partition ? 8*131 : 0))*sizeof(float);
    // A generated decode holds its 520 scores, and the partition summaries, in fixed threadgroup memory.
    if (decode && pipeline.staticThreadgroupMemoryLength >= 520*sizeof(float)) scratch = 0;
    // A generated variant holds its scores in fixed threadgroup memory: the smallest that fits.
    if (!decode && generated) {
        pipeline = nil;
        for (unsigned i=0; i<generated.count && !pipeline; ++i)
            if (generated[i].staticThreadgroupMemoryLength >= 8*padded*sizeof(float)) pipeline = generated[i];
        scratch = 0;
    }
    if (!pipeline || (!decode && (queries < 8 || queries % 8)) || keys < queries) return false;
    if (scratch + pipeline.staticThreadgroupMemoryLength > pipeline.device.maxThreadgroupMemoryLength) return false;
    const uint32_t heads = p.heads*p.groups, qw = heads*128, kw = p.heads*128;
    struct Shape { uint32_t qrow, qhead, krow, khead, vrow, vhead, yrow, yhead;
                   uint32_t queries, keys, qHeads, kvHeads, causalOffset; float scale; };
    const Shape shape{qw,128,kw,128,kw,128,qw,128,queries,keys,heads,p.heads,keys-queries,p.scale};
    id<MTLBuffer> buffers[] = {slots[p.q], slots[p.k], slots[p.v], slots[out]};
    const size_t counts[] = {size_t(queries)*qw, size_t(keys)*kw, size_t(keys)*kw, size_t(queries)*qw};
    for (unsigned i=0; i<4; ++i)
        if (buffers[i].length/sizeof(float) < counts[i]) return false;
    bindPipeline(enc, pipeline);
    for (unsigned i=0; i<4; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    if (tags) [enc setBuffer:tags offset:0 atIndex:5];
    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
    if (scratch) [enc setThreadgroupMemoryLength:scratch atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads,decode ? 1 : queries/8,1) threadsPerThreadgroup:MTLSizeMake(partition && keys == 513 ? 256 : 128,1,1)];
    if (!decode) ++prefillScanRuns[tags || prefillScanFour];
    return true;
}

// Split-key (flash-decoding) attention for one query row: a heads x splits grid of threadgroups each
// reduces a contiguous slice of keys to (max, sum, unnormalized output), then a combine merges the
// slices in split order. Off unless TENSIL_DECODE_SPLIT is on (16 keys per split), vector (one pass,
// decode_vector below) or a target number of keys per split from 16 to 128; any other value makes
// every run fail. Pipelines and scratch are built when a plan is prepared and its workspace reserved.
struct SplitShape { uint32_t keys, splits, chunk, kvWidth, groups; float scale; };

static NSString *const splitAttentionShader = @R"msl(
struct SplitShape { uint keys, splits, chunk, kvWidth, groups; float scale; };

kernel void decode_split_partial(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                                 device const float *v [[buffer(2)]], device float *part [[buffer(3)]],
                                 constant SplitShape &s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float p[128];
    threadgroup float stats[2];
    const uint h = g.x, split = g.y, first = split*s.chunk, count = min(s.chunk, s.keys-first);
    q += h*128; k += h/s.groups*128; v += h/s.groups*128;
    const float4 x = reinterpret_cast<device const float4 *>(q)[lane];
    for (uint i = sg; i < count; i += 4) {
        const float4 y = reinterpret_cast<device const float4 *>(k + ulong(first+i)*s.kvWidth)[lane];
        const float dot = simd_sum((x.x*y.x + x.y*y.y) + (x.z*y.z + x.w*y.w));
        if (!lane) p[i] = multiply(dot, s.scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float m = p[lane < count ? lane : 0];
        for (uint i = lane+32; i < count; i += 32) m = maximum(m, p[i]);
        for (ushort step = 1; step < 32; step *= 2) m = maximum(m, simd_shuffle_xor(m, step));
        if (!lane) stats[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m = stats[0];
    // A split whose keys all score -inf gets zero weights, not -inf - -inf.
    if (t < count) { const float d = p[t]-m; p[t] = m == -INFINITY ? 0.f : d < -80.f ? exp_tail(d,1.f) : exp(d); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float sum = 0.f;
        for (uint i = lane; i < count; i += 32) sum += p[i];
        sum = simd_sum(sum);
        if (!lane) stats[1] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float even = 0.f, odd = 0.f;
    uint i = 0;
    for (; i+1 < count; i += 2) {
        even += p[i]*v[ulong(first+i)*s.kvWidth+t];
        odd += p[i+1]*v[ulong(first+i+1)*s.kvWidth+t];
    }
    if (i < count) even += p[i]*v[ulong(first+i)*s.kvWidth+t];
    device float *out = part + (ulong(h)*s.splits+split)*130;
    out[t] = even+odd;
    if (t == 0) { out[128] = m; out[129] = stats[1]; }
}

kernel void decode_split_combine(device float *y [[buffer(0)]], device const float *part [[buffer(3)]],
                                 constant SplitShape &s [[buffer(4)]], uint h [[threadgroup_position_in_grid]],
                                 uint t [[thread_index_in_threadgroup]]) {
    device const float *b = part + ulong(h)*s.splits*130;
    float peak = b[128];
    for (uint j = 1; j < s.splits; ++j) peak = maximum(peak, b[j*130+128]);
    float total = 0.f, acc = 0.f;
    for (uint j = 0; j < s.splits; ++j) {
        const float d = b[j*130+128]-peak, w = b[j*130+128] == -INFINITY ? 0.f : d < -80.f ? exp_tail(d,1.f) : exp(d);
        total += w*b[j*130+129];
        acc += w*b[j*130+t];
    }
    y[h*128+t] = acc/total;
}

// TENSIL_DECODE_SPLIT=vector: one pass per head in the sdpa_vector shape (32 simdgroups, simdgroup
// sg taking keys sg, sg+32, ...). Up to 32 keys per simdgroup form a block with one score per lane,
// so a block needs one max, one exp per lane and one rescale; the combine computes the 32
// simdgroup weights once.
kernel void decode_vector(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                          device const float *v [[buffer(2)]], device float *y [[buffer(5)]],
                          constant SplitShape &s [[buffer(4)]], uint h [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[32], sums[32], weights[32], denominator;
    threadgroup float4 outs[32][32];
    q += h*128; k += h/s.groups*128; v += h/s.groups*128;
    const float4 x = reinterpret_cast<device const float4 *>(q)[lane];
    float m = -INFINITY, sum = 0.f;
    float4 acc = 0.f;
    for (uint base = sg; base < s.keys; base += 32*32) {
        const uint n = min(32u, (s.keys-base+31)/32);
        float score = -INFINITY;
        for (uint j = 0; j < n; ++j) {
            const float4 key = reinterpret_cast<device const float4 *>(k + ulong(base+32*j)*s.kvWidth)[lane];
            const float dot = multiply(simd_sum((x.x*key.x + x.y*key.y) + (x.z*key.z + x.w*key.w)), s.scale);
            if (lane == j) score = dot;
        }
        float block = score;
        for (ushort step = 1; step < 32; step *= 2) block = maximum(block, simd_shuffle_xor(block, step));
        const float peak = maximum(m, block), d = score-peak, e = m-peak;
        // Until a score is finite or NaN, -inf keys add nothing: weight 0, rescale 1.
        const bool none = peak == -INFINITY;
        const float w = lane < n && !none ? (d < -80.f ? exp_tail(d,1.f) : exp(d)) : 0.f;
        const float old = none ? 1.f : e < -80.f ? exp_tail(e,1.f) : exp(e);
        sum = sum*old + simd_sum(w);
        acc *= old;
        for (uint j = 0; j < n; ++j)
            acc += simd_shuffle(w, ushort(j))*reinterpret_cast<device const float4 *>(v + ulong(base+32*j)*s.kvWidth)[lane];
        m = peak;
    }
    if (!lane) { peaks[sg] = m; sums[sg] = sum; }
    outs[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float peak = peaks[lane];
        for (ushort step = 1; step < 32; step *= 2) peak = maximum(peak, simd_shuffle_xor(peak, step));
        const float d = peaks[lane]-peak, w = peaks[lane] == -INFINITY ? 0.f : d < -80.f ? exp_tail(d,1.f) : exp(d);
        weights[lane] = w;
        const float total = simd_sum(w*sums[lane]);
        if (!lane) denominator = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= 128) return;
    float out = 0.f;
    for (uint g = 0; g < 32; ++g) out += weights[g]*outs[g][t/4][t%4];
    y[h*128+t] = out/denominator;
}
)msl";

struct SplitPipelines { id<MTLComputePipelineState> partial, combine, vector; };

// TENSIL_DECODE_SPLIT=vector runs decode_vector, one pass per head, instead of split keys.
static bool splitVector() {
    static const bool vector = [] {
        const char *mode = std::getenv("TENSIL_DECODE_SPLIT");
        return mode && !strcmp(mode,"vector");
    }();
    return vector;
}

// Set once splitPipelines has run: whether its pipelines are unavailable, because they failed to
// build or the GPU lacks the Apple7 family, for the route record.
static std::atomic_bool splitFailed;

static const SplitPipelines *splitPipelines() {
    static const SplitPipelines pipelines = []() -> SplitPipelines {
        @autoreleasepool {
            auto device = sharedDevice();
            if (!hasFamily(device, MTLGPUFamilyApple7)) return {};
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:[pointShader stringByAppendingString:splitAttentionShader]
                                            options:rowMathOptions() error:&error];
            auto partial = [lib newFunctionWithName:@"decode_split_partial"], combine = [lib newFunctionWithName:@"decode_split_combine"];
            auto vector = splitVector() ? [lib newFunctionWithName:@"decode_vector"] : nil;
            SplitPipelines p{makePipeline(device, partial, &error, false),
                             makePipeline(device, combine, &error, false),
                             makePipeline(device, vector, &error, false)};
            if (p.partial.threadExecutionWidth != 32 || p.partial.maxTotalThreadsPerThreadgroup < 128 ||
                p.combine.maxTotalThreadsPerThreadgroup < 128 ||
                (splitVector() && (p.vector.threadExecutionWidth != 32 || p.vector.maxTotalThreadsPerThreadgroup < 1024))) {
                NSLog(@"decode_split unavailable: %@", error.localizedDescription ?: @"incompatible pipeline");
                return {};
            }
            count(1); count(1);
            if (p.vector) count(1);
            return p;
        }
    }();
    if (!pipelines.partial) splitFailed = true;
    return pipelines.partial ? &pipelines : nullptr;
}

static uint32_t splitChunk(bool *invalid = nullptr) {
    static bool bad = false;
    static const uint32_t chunk = [] {
        const char *mode = std::getenv("TENSIL_DECODE_SPLIT");
        if (!mode || !strcmp(mode,"off")) return 0u;
        if (!strcmp(mode,"on") || splitVector()) return 16u;
        char *end = nullptr;
        const long n = strtol(mode,&end,10);
        if (*mode && !*end && n >= 16 && n <= 128) return uint32_t(n);
        NSLog(@"invalid TENSIL_DECODE_SPLIT=%s: expected off, on, vector or 16 to 128", mode);
        bad = true;
        return 0u;
    }();
    if (invalid) *invalid = bad;
    return chunk;
}

// An invalid TENSIL_DECODE_SPLIT makes every run fail.
static bool splitInvalid() {
    bool invalid;
    splitChunk(&invalid);
    return invalid;
}

// One-row attention calls by kernel.
static std::atomic_uint splitRuns, vectorRuns, unsplitRuns;

// At prepare: whether split decode is on and its pipelines built.
extern "C" bool tensil_metal_decode_split() { return splitChunk() && splitPipelines(); }

extern "C" uint32_t tensil_metal_split_kernels() { return splitVector() ? 3 : 2; }

// Every split decode fits 192 threadgroups of 130 floats, so one buffer serves any plan.
static constexpr size_t splitScratchBytes = 192*130*sizeof(float);

// Source order: partial, combine, then vector only in vector mode.
extern "C" const void *tensil_metal_split_generated(const char *const *sources) {
    @autoreleasepool {
        static const SplitPipelines *pipes = [&]() -> const SplitPipelines * {
            auto device = sharedDevice();
            id<MTLComputePipelineState> made[3] = {nil, nil, nil};
            for (unsigned i = 0; i < tensil_metal_split_kernels(); ++i) {
                NSError *error = nil;
                auto text = [NSString stringWithUTF8String:sources[i]];
                auto lib = [device newLibraryWithSource:text options:rowMathOptions() error:&error];
                auto names = @[@"decode_split_partial", @"decode_split_combine", @"decode_vector"];
                auto fn = [lib newFunctionWithName:names[i]];
                made[i] = makePipeline(device, fn, &error, true);
                if (made[i].threadExecutionWidth != 32 || made[i].maxTotalThreadsPerThreadgroup < (i == 2 ? 1024u : 128u)) {
                    NSLog(@"generated %@ unavailable: %@", names[i], error.localizedDescription ?: @"incompatible pipeline");
                    return nullptr;
                }
                count(1);
            }
            return new SplitPipelines{made[0], made[1], made[2]};
        }();
        return pipes;
    }
}

extern "C" void tensil_metal_reserve_split(Workspace *ws, const void *pipes) {
    @autoreleasepool {
        ws->splitPipes = pipes;
        if (ws->split || !tensil_metal_decode_split()) return;
        ws->split = [ws->queue.device newBufferWithLength:splitScratchBytes options:MTLResourceStorageModePrivate];
        if (ws->split) count(0);
    }
}

// Splits for one decode row: about chunk keys each, at most 192 threadgroups in all, and at most
// 128 keys per split to fit the partial kernel's scores. Runs only on a workspace reserved for it.
static SplitShape decodeSplit(const Workspace &ws, const Prefill &p, uint32_t keys) {
    const uint32_t chunk = splitChunk(), heads = p.heads*p.groups;
    if (!chunk || !heads || !ws.split) return {};
    // Like split keys, the single pass leaves rows of at most one chunk to the unsplit kernel.
    if (splitVector()) return keys > chunk ? SplitShape{keys, 1, keys, p.heads*128, p.groups, p.scale} : SplitShape{};
    const uint32_t splits = std::min((keys+chunk-1)/chunk, std::max(1u, 192/heads));
    if (splits < 2) return {};
    const uint32_t size = (keys+splits-1)/splits;
    if (size > 128) return {};
    const SplitShape shape{keys, (keys+size-1)/size, size, p.heads*128, p.groups, p.scale};
    if (size_t(heads)*shape.splits*130*sizeof(float) > ws.split.length) return {};
    return shape;
}

static bool encodeDecodeSplit(id<MTLComputeCommandEncoder> enc, const SplitShape &s, const Prefill &p,
                              const Slots &slots, uint32_t out, id<MTLBuffer> scratch, const void *generated) {
    const auto *pipes = generated ? static_cast<const SplitPipelines *>(generated) : splitPipelines();
    const uint32_t heads = p.heads*p.groups;
    id<MTLBuffer> q = slots[p.q], k = slots[p.k], v = slots[p.v], y = slots[out];
    if (!scratch || q.length/4 < heads*128 || y.length/4 < heads*128 ||
        k.length/4 < size_t(s.keys)*s.kvWidth || v.length/4 < size_t(s.keys)*s.kvWidth) return false;
    if (s.splits == 1) {
        ++vectorRuns;
        bindPipeline(enc, pipes->vector);
        [enc setBuffer:q offset:0 atIndex:0]; [enc setBuffer:k offset:0 atIndex:1];
        [enc setBuffer:v offset:0 atIndex:2]; [enc setBuffer:y offset:0 atIndex:5];
        [enc setBytes:&s length:sizeof(s) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
        return true;
    }
    ++splitRuns;
    bindPipeline(enc, pipes->partial);
    [enc setBuffer:q offset:0 atIndex:0]; [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2]; [enc setBuffer:scratch offset:0 atIndex:3];
    [enc setBytes:&s length:sizeof(s) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(heads,s.splits,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    bindPipeline(enc, pipes->combine);
    [enc setBuffer:y offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    return true;
}
