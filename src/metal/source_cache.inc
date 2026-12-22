#import <Security/Security.h>
#include <dlfcn.h>
#include <mach-o/loader.h>
#include <sys/acl.h>
#include <sys/sysctl.h>

extern "C" bool tensil_metal_private_acl(int fd) {
    errno = 0;
    auto acl = acl_get_fd(fd);
    if (!acl) return errno == ENOENT;
    acl_entry_t entry;
    int which = ACL_FIRST_ENTRY;
    bool ok = false;
    for (;;) {
        if (acl_get_entry(acl, which, &entry) != 0) {
            // Darwin reports EINVAL at the end of a valid ACL.
            ok = errno == EINVAL;
            break;
        }
        acl_tag_t tag;
        if (acl_get_tag_type(entry, &tag) || tag != ACL_EXTENDED_DENY) break;
        which = ACL_NEXT_ENTRY;
    }
    acl_free(acl);
    return ok;
}

static NSData *codeIdentity() {
    SecCodeRef code = nullptr;
    if (SecCodeCopySelf(kSecCSDefaultFlags, &code) != errSecSuccess) return nil;
    CFDictionaryRef info = nullptr;
    bool valid = SecCodeCheckValidity(code, kSecCSNoNetworkAccess, nullptr) == errSecSuccess &&
        SecCodeCopySigningInformation(code, kSecCSDynamicInformation, &info) == errSecSuccess;
    CFRelease(code);
    if (!valid) return nil;
    NSDictionary *fields = CFBridgingRelease(info);
    NSNumber *status = fields[(__bridge NSString *)kSecCodeInfoStatus];
    NSNumber *algorithm = fields[(__bridge NSString *)kSecCodeInfoDigestAlgorithm];
    NSData *hash = fields[(__bridge NSString *)kSecCodeInfoUnique];
    if (!status || CFGetTypeID((__bridge CFTypeRef)status) != CFNumberGetTypeID() ||
        !(status.unsignedIntValue & kSecCodeStatusValid) ||
        !algorithm || CFGetTypeID((__bridge CFTypeRef)algorithm) != CFNumberGetTypeID() ||
        ![algorithm isEqualToNumber:@(kSecCodeSignatureHashSHA256)] ||
        !hash || CFGetTypeID((__bridge CFTypeRef)hash) != CFDataGetTypeID() || hash.length != 20) return nil;
    return hash;
}

static NSData *generatorImage(const void *writer, const void *reader, const void *compiler) {
    Dl_info image;
    if (!dladdr((const void *)&tensil_metal_vtags_generated, &image)) return nil;
    auto header = static_cast<const mach_header_64 *>(image.dli_fbase);
    if (!header || header->magic != MH_MAGIC_64 || header->filetype != MH_EXECUTE) return nil;
    for (auto address : {writer, reader, compiler}) {
        if (!dladdr(address, &image) || image.dli_fbase != header) return nil;
    }
    NSData *uuid = nil;
    auto p = reinterpret_cast<const char *>(header + 1);
    auto end = p + header->sizeofcmds;
    for (uint32_t i = 0; i < header->ncmds; ++i) {
        if (end - p < sizeof(load_command)) return nil;
        auto cmd = reinterpret_cast<const load_command *>(p);
        if (cmd->cmdsize < sizeof(load_command) || cmd->cmdsize > end - p) return nil;
        switch (cmd->cmd) {
            case LC_UUID:
                if (uuid || cmd->cmdsize != sizeof(uuid_command)) return nil;
                uuid = [NSData dataWithBytes:reinterpret_cast<const uuid_command *>(p)->uuid length:16];
                break;
            case LC_LOAD_DYLIB:
            case LC_LOAD_WEAK_DYLIB: {
                if (cmd->cmdsize < sizeof(dylib_command)) return nil;
                auto off = reinterpret_cast<const dylib_command *>(p)->dylib.name.offset;
                if (off >= cmd->cmdsize || !memchr(p + off, 0, cmd->cmdsize - off)) return nil;
                auto name = [NSString stringWithUTF8String:p + off];
                if (![name hasPrefix:@"/usr/lib/"] && ![name hasPrefix:@"/System/Library/Frameworks/"]) return nil;
                if (![name isEqualToString:name.stringByStandardizingPath]) return nil;
                break;
            }
            case LC_REEXPORT_DYLIB:
            case LC_LOAD_UPWARD_DYLIB:
            case LC_LAZY_LOAD_DYLIB:
            case LC_DYLD_ENVIRONMENT:
                return nil;
        }
        p += cmd->cmdsize;
    }
    return p == end ? uuid : nil;
}

#ifdef TENSIL_METAL_TEST_HOOKS
extern "C" bool warm_probe(const void *writer, const void *reader, const void *compiler, uint8_t *hash) {
    @autoreleasepool {
        auto code = codeIdentity();
        if (!code || !generatorImage(writer, reader, compiler)) return false;
        [code getBytes:hash length:20];
        return true;
    }
}
#endif

extern "C" size_t tensil_metal_source_identity(const void *writer, const void *reader, const void *compiler,
                                               uint8_t *bytes, size_t capacity) {
    @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            auto uuid = generatorImage(writer, reader, compiler);
            auto hash = codeIdentity();
            auto device = sharedDevice();
            char build[128];
            size_t n = sizeof(build);
            if (!uuid || !hash || ![device.name isEqualToString:@"Apple M5 Max"] ||
                ![device.architecture.name isEqualToString:@"applegpu_g17s"] || ![device supportsFamily:MTLGPUFamilyApple10] ||
                sysctlbyname("kern.osversion", build, &n, nullptr, 0) || n < 2 || build[n-1]) return 0;
            auto size = device.maxThreadsPerThreadgroup;
            auto options = rowMathOptions();
            auto attention = [MTLCompileOptions new];
            attention.mathMode = MTLMathModeSafe;
            NSArray *fields = @[uuid, hash, [NSData dataWithBytes:build length:n], device.name, device.architecture.name,
                @([device supportsFamily:MTLGPUFamilyApple9]), @([device supportsFamily:MTLGPUFamilyMac2]),
                @(size.width), @(size.height), @(size.depth), @(device.maxThreadgroupMemoryLength), @(device.maxBufferLength),
                @(options.languageVersion), @(options.mathMode), @(options.mathFloatingPointFunctions),
                @(attention.languageVersion), @(attention.mathMode), @(attention.mathFloatingPointFunctions)];
            auto data = [NSPropertyListSerialization dataWithPropertyList:fields format:NSPropertyListBinaryFormat_v1_0
                                                                  options:0 error:nullptr];
            if (data.length > capacity) return 0;
            [data getBytes:bytes length:data.length];
            return data.length;
        }
#endif
        return 0;
    }
}
