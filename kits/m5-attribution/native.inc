extern "C" uint64_t attr_now();
extern "C" void attr_native(uint64_t, uint64_t, const char *, const char *, uintptr_t, uintptr_t, const char *);

static uintptr_t identityOf(id item) { return (uintptr_t)(__bridge void *)item; }

static NSString *attrString(const char *text) {
    auto start = attr_now();
    auto value = [NSString stringWithUTF8String:text];
    auto end = attr_now();
    attr_native(start, end, "string", "", (uintptr_t)text, identityOf(value), text);
    return value;
}

static id<MTLLibrary> attrLibrary(id<MTLDevice> device, NSString *text, MTLCompileOptions *options,
                                  NSError **error) {
    auto start = attr_now();
    auto library = [device newLibraryWithSource:text options:options error:error];
    auto end = attr_now();
    NSDictionary *flags = @{@"language": @(options.languageVersion), @"math": @(options.mathMode),
                            @"functions": @(options.mathFloatingPointFunctions),
                            @"macros": options.preprocessorMacros ?: @{}};
    auto data = [NSJSONSerialization dataWithJSONObject:flags options:NSJSONWritingSortedKeys error:nil];
    auto name = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    attr_native(start, end, "library", name.UTF8String ?: "", identityOf(text), identityOf(library), text.UTF8String ?: "");
    return library;
}

static id<MTLFunction> attrFunction(id<MTLLibrary> library, NSString *name) {
    auto start = attr_now();
    auto fn = [library newFunctionWithName:name];
    auto end = attr_now();
    attr_native(start, end, "function", name.UTF8String, identityOf(library), identityOf(fn), "");
    return fn;
}

static id<MTLComputePipelineState> attrPipeline(id<MTLDevice> device, id<MTLFunction> fn, NSError **error) {
    auto start = attr_now();
    auto pipeline = [device newComputePipelineStateWithFunction:fn error:error];
    auto end = attr_now();
    attr_native(start, end, "pipeline", fn.name.UTF8String, identityOf(fn), identityOf(pipeline), "");
    return pipeline;
}
