#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "quench.h"

#include <CommonCrypto/CommonDigest.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

static constexpr size_t kPageSizeBytes = 16384;
static constexpr size_t kMaxBufferBindSlots = 31;

static thread_local std::string g_last_error;

static void clear_last_error() {
    g_last_error.clear();
}

static void set_last_error(const std::string& msg) {
    g_last_error = msg;
}

static void set_ns_error(const char* op, NSError* err) {
    std::ostringstream oss;
    oss << op;
    if (err != nil) {
        const char* domain = err.domain ? err.domain.UTF8String : "unknown";
        const char* desc = err.localizedDescription ? err.localizedDescription.UTF8String : "unknown";
        oss << ": [" << domain << ":" << static_cast<long>(err.code) << "] " << desc;
    } else {
        oss << ": unknown Metal error";
    }
    g_last_error = oss.str();
}

static QuenchStatus map_queue_error(NSError* err) {
    if (err == nil) {
        return QUENCH_OK;
    }
    if ([err.domain isEqualToString:MTL4CommandQueueErrorDomain]) {
        switch (static_cast<MTL4CommandQueueError>(err.code)) {
            case MTL4CommandQueueErrorNone:          return QUENCH_OK;
            case MTL4CommandQueueErrorTimeout:       return QUENCH_ERR_TIMEOUT;
            case MTL4CommandQueueErrorNotPermitted:  return QUENCH_ERR_NOT_PERMITTED;
            case MTL4CommandQueueErrorOutOfMemory:   return QUENCH_ERR_OOM;
            case MTL4CommandQueueErrorAccessRevoked: return QUENCH_ERR_ACCESS_REVOKED;
            case MTL4CommandQueueErrorInternal:      return QUENCH_ERR_INTERNAL;
            default:                                 return QUENCH_ERR_INTERNAL;
        }
    }
    return QUENCH_ERR_INTERNAL;
}

static bool map_tensor_dtype(uint32_t raw, MTLTensorDataType* out, uint32_t* out_bits, bool* out_sub_or_byte) {
    switch (static_cast<QuenchTensorDataType>(raw)) {
        case QUENCH_TENSOR_FLOAT32:
            *out = MTLTensorDataTypeFloat32; *out_bits = 32; *out_sub_or_byte = false; return true;
        case QUENCH_TENSOR_FLOAT16:
            *out = MTLTensorDataTypeFloat16; *out_bits = 16; *out_sub_or_byte = false; return true;
        case QUENCH_TENSOR_BFLOAT16:
            *out = MTLTensorDataTypeBFloat16; *out_bits = 16; *out_sub_or_byte = false; return true;
        case QUENCH_TENSOR_INT8:
            *out = MTLTensorDataTypeInt8; *out_bits = 8; *out_sub_or_byte = true; return true;
        case QUENCH_TENSOR_UINT8:
            *out = MTLTensorDataTypeUInt8; *out_bits = 8; *out_sub_or_byte = true; return true;
        case QUENCH_TENSOR_INT16:
            *out = MTLTensorDataTypeInt16; *out_bits = 16; *out_sub_or_byte = false; return true;
        case QUENCH_TENSOR_UINT16:
            *out = MTLTensorDataTypeUInt16; *out_bits = 16; *out_sub_or_byte = false; return true;
        case QUENCH_TENSOR_INT32:
            *out = MTLTensorDataTypeInt32; *out_bits = 32; *out_sub_or_byte = false; return true;
        case QUENCH_TENSOR_UINT32:
            *out = MTLTensorDataTypeUInt32; *out_bits = 32; *out_sub_or_byte = false; return true;
        case QUENCH_TENSOR_INT4:
            *out = MTLTensorDataTypeInt4; *out_bits = 4; *out_sub_or_byte = true; return true;
        case QUENCH_TENSOR_UINT4:
            *out = MTLTensorDataTypeUInt4; *out_bits = 4; *out_sub_or_byte = true; return true;
        case QUENCH_TENSOR_INT2:
            *out = MTLTensorDataTypeInt2; *out_bits = 2; *out_sub_or_byte = true; return true;
        case QUENCH_TENSOR_UINT2:
            *out = MTLTensorDataTypeUInt2; *out_bits = 2; *out_sub_or_byte = true; return true;
        case QUENCH_TENSOR_METAL_FP4_E2M1:
            *out = MTLTensorDataTypeMetalFloat4E2M1; *out_bits = 4; *out_sub_or_byte = true; return true;
        case QUENCH_TENSOR_METAL_FP8_E4M3:
            *out = MTLTensorDataTypeMetalFloat8E4M3; *out_bits = 8; *out_sub_or_byte = true; return true;
        case QUENCH_TENSOR_METAL_FP8_E5M2:
            *out = MTLTensorDataTypeMetalFloat8E5M2; *out_bits = 8; *out_sub_or_byte = true; return true;
        case QUENCH_TENSOR_METAL_FP8_UE8M0:
            *out = MTLTensorDataTypeMetalFloat8UE8M0; *out_bits = 8; *out_sub_or_byte = true; return true;
        default:
            return false;
    }
}

// Expand local quoted `#include "foo.h"` directives relative to `base_dir`,
// skipping commented-out directives (`//` and `/* ... */`) and deduplicating visited headers.
static bool expand_local_includes(
    const std::string& src,
    const std::filesystem::path& base_dir,
    int depth,
    std::unordered_set<std::string>& visited,
    std::string& out,
    std::string& err_msg) {
    if (depth > 16) {
        err_msg = "exceeded maximum #include depth (16)";
        return false;
    }
    std::istringstream iss(src);
    std::string line;
    bool in_block_comment = false;

    auto update_comment_state = [&](const std::string& s, size_t start_idx) {
        bool in_str = false;
        for (size_t i = start_idx; i < s.size(); ++i) {
            if (in_block_comment) {
                if (s[i] == '*' && i + 1 < s.size() && s[i + 1] == '/') {
                    in_block_comment = false;
                    ++i;
                }
            } else if (in_str) {
                if (s[i] == '\\' && i + 1 < s.size()) {
                    ++i;
                } else if (s[i] == '"') {
                    in_str = false;
                }
            } else {
                if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '/') {
                    return;
                }
                if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '*') {
                    in_block_comment = true;
                    ++i;
                } else if (s[i] == '"') {
                    in_str = true;
                }
            }
        }
    };

    while (std::getline(iss, line)) {
        size_t pos = 0;
        // Skip leading whitespace and inline block comments to locate any directive token.
        while (pos < line.size()) {
            if (in_block_comment) {
                size_t close = line.find("*/", pos);
                if (close == std::string::npos) {
                    pos = line.size();
                    break;
                }
                in_block_comment = false;
                pos = close + 2;
                continue;
            }
            if (line[pos] == ' ' || line[pos] == '\t' || line[pos] == '\r') {
                ++pos;
                continue;
            }
            if (line[pos] == '/' && pos + 1 < line.size() && line[pos + 1] == '*') {
                in_block_comment = true;
                pos += 2;
                continue;
            }
            break;
        }

        if (!in_block_comment && pos < line.size() &&
            !(line[pos] == '/' && pos + 1 < line.size() && line[pos + 1] == '/') &&
            line.compare(pos, 8, "#include") == 0 &&
            (pos + 8 == line.size() || line[pos + 8] == ' ' || line[pos + 8] == '\t' || line[pos + 8] == '"')) {
            size_t search_end = line.find("//", pos + 8);
            size_t q1 = line.find('"', pos + 8);
            size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            if (q1 != std::string::npos && q2 != std::string::npos && q2 > q1 + 1 &&
                (search_end == std::string::npos || q2 < search_end)) {
                std::string rel = line.substr(q1 + 1, q2 - q1 - 1);
                std::filesystem::path inc_path = base_dir / rel;
                std::error_code ec;
                std::filesystem::path canon = std::filesystem::weakly_canonical(inc_path, ec);
                std::string key = ec ? inc_path.lexically_normal().string() : canon.string();
                update_comment_state(line, q2 + 1);
                if (!visited.insert(key).second) {
                    // Already included in this translation unit.
                    out.push_back('\n');
                    continue;
                }
                std::ifstream ifs(inc_path);
                if (!ifs.is_open()) {
                    err_msg = "failed to open #include \"" + rel + "\" under " + base_dir.string();
                    return false;
                }
                std::ostringstream buf;
                buf << ifs.rdbuf();
                if (!expand_local_includes(buf.str(), inc_path.parent_path(), depth + 1, visited, out, err_msg)) {
                    return false;
                }
                out.push_back('\n');
                continue;
            }
        }
        update_comment_state(line, pos);
        out.append(line);
        out.push_back('\n');
    }
    return true;
}

static MTL4VisibilityOptions map_barrier_visibility(uint16_t mode) {
    return (mode == QUENCH_BARRIER_DEVICE_FLUSH)
        ? MTL4VisibilityOptionDevice
        : MTL4VisibilityOptionNone;
}

} // namespace

// ============================================================================
// Opaque handle definitions (ARC-managed ObjC objects inside C++ structs)
// ============================================================================

struct QuenchDevice {
    id<MTLDevice> device;
    size_t timestamp_entry_size;
};

struct QuenchQueue {
    id<MTL4CommandQueue> queue;
    size_t timestamp_entry_size;
    MTL4CommitOptions* cached_commit_opts = nil;
    QuenchCommitCallback cached_error_cb = nullptr;
    void* cached_cb_ctx = nullptr;
};

struct QuenchAllocator {
    id<MTL4CommandAllocator> allocator;
    id<MTL4ArgumentTable> arg_table;
};

struct QuenchCmdBuf {
    id<MTL4CommandBuffer> cb;
};

struct QuenchResidencySet {
    id<MTLResidencySet> set;
};

struct QuenchBuffer {
    id<MTLBuffer> buffer;
};

struct QuenchHeap {
    id<MTLHeap> heap;
};

struct QuenchTensor {
    id<MTLTensor> tensor;
};

struct QuenchCompiler {
    id<MTLDevice> device;
    id<MTL4Compiler> compiler;
    id<MTL4PipelineDataSetSerializer> serializer;
};

struct QuenchLibrary {
    id<MTLLibrary> library;
};

struct FallbackCachedSpec {
    std::string fn_name;
    std::string archive_label;
    uint32_t req_threads_x;
    bool support_icb;
};

struct QuenchArchive {
    id<MTLDevice> device;
    id<MTLLibrary> library;
    id<MTL4Archive> archive;
    std::string source_path;
    std::string explicit_cache_path;
    std::string resolved_cache_path;
    bool cache_tried;
    id<MTL4Archive> cache_archive;
    id<MTL4Compiler> fallback_compiler;
    id<MTL4PipelineDataSetSerializer> fallback_serializer;
    std::vector<FallbackCachedSpec> cache_hit_specs;
    bool fallback_dirty;
    bool fallback_incomplete;
    bool used_fallback_cache;
    uint32_t fallback_compiled_count;
};

struct QuenchPipeline {
    id<MTLComputePipelineState> pipeline;
};

struct QuenchSharedEvent {
    id<MTLSharedEvent> event;
};

struct QuenchCounterHeap {
    id<MTL4CounterHeap> heap;
    uint32_t count;
};

struct QuenchIndirectCommandBuffer {
    id<MTLIndirectCommandBuffer> icb;
};

// ============================================================================
// Thread-local error
// ============================================================================

extern "C" const char* quench_last_error(void) {
    return g_last_error.c_str();
}

// ============================================================================
// Device
// ============================================================================

extern "C" QuenchStatus quench_device_open(uint32_t ordinal, QuenchDevice** out) {
    @autoreleasepool {
        clear_last_error();
        if (!out) {
            set_last_error("quench_device_open: out is null");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;

        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        id<MTLDevice> dev = nil;
        if (ordinal < devices.count) {
            dev = devices[ordinal];
        } else if (ordinal == 0) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_last_error("quench_device_open: no Metal device at requested ordinal");
            return QUENCH_ERR_INVALID_ARG;
        }
        if (![dev supportsFamily:MTLGPUFamilyMetal4]) {
            set_last_error("quench_device_open: device does not support MTLGPUFamilyMetal4");
            return QUENCH_ERR_UNSUPPORTED_DEVICE;
        }

        auto* handle = new QuenchDevice();
        handle->device = dev;
        handle->timestamp_entry_size = static_cast<size_t>([dev sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp]);
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_device_info(const QuenchDevice* dev, QuenchDeviceInfo* out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out) {
            set_last_error("quench_device_info: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        std::memset(out, 0, sizeof(*out));
        const char* name_utf8 = dev->device.name ? dev->device.name.UTF8String : "unknown";
        std::strncpy(out->name, name_utf8, sizeof(out->name) - 1);
        out->supports_metal4 = [dev->device supportsFamily:MTLGPUFamilyMetal4] ? true : false;
        out->supports_apple10_nax = [dev->device supportsFamily:MTLGPUFamilyApple10] ? true : false;
        out->supports_placement_sparse = dev->device.supportsPlacementSparse ? true : false;
        out->recommended_max_working_set_bytes = dev->device.recommendedMaxWorkingSetSize;
        out->current_allocated_bytes = static_cast<uint64_t>(dev->device.currentAllocatedSize);
        out->max_buffer_length = static_cast<uint64_t>(dev->device.maxBufferLength);
        out->timestamp_frequency_hz = [dev->device queryTimestampFrequency];
        return QUENCH_OK;
    }
}

extern "C" void quench_device_destroy(QuenchDevice* dev) {
    @autoreleasepool {
        delete dev;
    }
}

// ============================================================================
// Queue, Command Allocator, Command Buffer
// ============================================================================

extern "C" QuenchStatus quench_queue_create(QuenchDevice* dev, const char* label, QuenchQueue** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out) {
            set_last_error("quench_queue_create: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        MTL4CommandQueueDescriptor* desc = [[MTL4CommandQueueDescriptor alloc] init];
        if (label && label[0] != '\0') {
            desc.label = [NSString stringWithUTF8String:label];
        }
        NSError* err = nil;
        id<MTL4CommandQueue> q = [dev->device newMTL4CommandQueueWithDescriptor:desc error:&err];
        if (q == nil) {
            set_ns_error("newMTL4CommandQueueWithDescriptor", err);
            return QUENCH_ERR_INTERNAL;
        }
        auto* handle = new QuenchQueue();
        handle->queue = q;
        handle->timestamp_entry_size = dev->timestamp_entry_size;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_queue_add_residency_set(QuenchQueue* q, QuenchResidencySet* set) {
    @autoreleasepool {
        clear_last_error();
        if (!q || !set) {
            set_last_error("quench_queue_add_residency_set: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        [q->queue addResidencySet:set->set];
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_queue_remove_residency_set(QuenchQueue* q, QuenchResidencySet* set) {
    @autoreleasepool {
        clear_last_error();
        if (!q || !set) {
            set_last_error("quench_queue_remove_residency_set: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        [q->queue removeResidencySet:set->set];
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_queue_signal_event(QuenchQueue* q, QuenchSharedEvent* ev, uint64_t value) {
    @autoreleasepool {
        clear_last_error();
        if (!q || !ev) {
            set_last_error("quench_queue_signal_event: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        [q->queue signalEvent:ev->event value:value];
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_queue_wait_event(QuenchQueue* q, QuenchSharedEvent* ev, uint64_t value) {
    @autoreleasepool {
        clear_last_error();
        if (!q || !ev) {
            set_last_error("quench_queue_wait_event: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        [q->queue waitForEvent:ev->event value:value];
        return QUENCH_OK;
    }
}

extern "C" void quench_queue_destroy(QuenchQueue* q) {
    @autoreleasepool {
        delete q;
    }
}

extern "C" QuenchStatus quench_allocator_create(QuenchDevice* dev, const char* label, QuenchAllocator** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out) {
            set_last_error("quench_allocator_create: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        MTL4CommandAllocatorDescriptor* desc = [[MTL4CommandAllocatorDescriptor alloc] init];
        if (label && label[0] != '\0') {
            desc.label = [NSString stringWithUTF8String:label];
        }
        NSError* err = nil;
        id<MTL4CommandAllocator> alloc = [dev->device newCommandAllocatorWithDescriptor:desc error:&err];
        if (alloc == nil) {
            set_ns_error("newCommandAllocatorWithDescriptor", err);
            return QUENCH_ERR_INTERNAL;
        }

        MTL4ArgumentTableDescriptor* at_desc = [[MTL4ArgumentTableDescriptor alloc] init];
        at_desc.maxBufferBindCount = kMaxBufferBindSlots;
        at_desc.initializeBindings = NO;
        id<MTL4ArgumentTable> arg_table = [dev->device newArgumentTableWithDescriptor:at_desc error:&err];
        if (arg_table == nil) {
            set_ns_error("newArgumentTableWithDescriptor", err);
            return QUENCH_ERR_INTERNAL;
        }

        auto* handle = new QuenchAllocator();
        handle->allocator = alloc;
        handle->arg_table = arg_table;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_allocator_reset(QuenchAllocator* alloc) {
    @autoreleasepool {
        clear_last_error();
        if (!alloc) {
            set_last_error("quench_allocator_reset: null allocator");
            return QUENCH_ERR_INVALID_ARG;
        }
        [alloc->allocator reset];
        return QUENCH_OK;
    }
}

extern "C" uint64_t quench_allocator_allocated_bytes(const QuenchAllocator* alloc) {
    if (!alloc) return 0;
    return [alloc->allocator allocatedSize];
}

extern "C" void quench_allocator_destroy(QuenchAllocator* alloc) {
    @autoreleasepool {
        delete alloc;
    }
}

extern "C" QuenchStatus quench_cmdbuf_create(QuenchDevice* dev, const char* label, QuenchCmdBuf** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out) {
            set_last_error("quench_cmdbuf_create: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        id<MTL4CommandBuffer> cb = [dev->device newCommandBuffer];
        if (cb == nil) {
            set_last_error("newCommandBuffer returned nil");
            return QUENCH_ERR_INTERNAL;
        }
        if (label && label[0] != '\0') {
            cb.label = [NSString stringWithUTF8String:label];
        }
        auto* handle = new QuenchCmdBuf();
        handle->cb = cb;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" void quench_cmdbuf_destroy(QuenchCmdBuf* cb) {
    @autoreleasepool {
        delete cb;
    }
}

// ============================================================================
// Buffers & Heaps
// ============================================================================

extern "C" QuenchStatus quench_buffer_alloc(QuenchDevice* dev, size_t len, uint32_t flags, QuenchBuffer** out) {
    @autoreleasepool {
        clear_last_error();
        (void)flags;
        if (!dev || !out || len == 0) {
            set_last_error("quench_buffer_alloc: invalid argument or zero length");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buf = [dev->device newBufferWithLength:len options:opts];
        if (buf == nil) {
            set_last_error("newBufferWithLength returned nil (out of memory)");
            return QUENCH_ERR_OOM;
        }
        auto* handle = new QuenchBuffer();
        handle->buffer = buf;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_buffer_wrap_nocopy(
    QuenchDevice* dev,
    void* page_aligned_ptr,
    size_t page_aligned_len,
    QuenchNoCopyDeallocFn dealloc,
    void* ctx,
    QuenchBuffer** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out || !page_aligned_ptr || page_aligned_len == 0) {
            set_last_error("quench_buffer_wrap_nocopy: null or zero argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(page_aligned_ptr);
        if ((addr % kPageSizeBytes) != 0) {
            set_last_error("quench_buffer_wrap_nocopy: pointer is not 16 KiB aligned");
            return QUENCH_ERR_INVALID_ARG;
        }
        if ((page_aligned_len % kPageSizeBytes) != 0) {
            set_last_error("quench_buffer_wrap_nocopy: length is not a multiple of 16 KiB");
            return QUENCH_ERR_INVALID_ARG;
        }

        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        void (^dealloc_block)(void*, NSUInteger) = nil;
        if (dealloc != nullptr) {
            dealloc_block = ^(void* p, NSUInteger l) {
                dealloc(p, static_cast<size_t>(l), ctx);
            };
        }
        id<MTLBuffer> buf = [dev->device newBufferWithBytesNoCopy:page_aligned_ptr
                                                           length:page_aligned_len
                                                          options:opts
                                                      deallocator:dealloc_block];
        if (buf == nil) {
            set_last_error("newBufferWithBytesNoCopy returned nil");
            return QUENCH_ERR_INTERNAL;
        }
        auto* handle = new QuenchBuffer();
        handle->buffer = buf;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" uint64_t quench_buffer_gpu_address(const QuenchBuffer* buf) {
    if (!buf) return 0;
    return static_cast<uint64_t>(buf->buffer.gpuAddress);
}

extern "C" void* quench_buffer_contents(const QuenchBuffer* buf) {
    if (!buf) return nullptr;
    return buf->buffer.contents;
}

extern "C" size_t quench_buffer_length(const QuenchBuffer* buf) {
    if (!buf) return 0;
    return static_cast<size_t>(buf->buffer.length);
}

extern "C" uint64_t quench_buffer_allocated_size(const QuenchBuffer* buf) {
    if (!buf) return 0;
    return static_cast<uint64_t>(buf->buffer.allocatedSize);
}

extern "C" void quench_buffer_destroy(QuenchBuffer* buf) {
    @autoreleasepool {
        delete buf;
    }
}

extern "C" QuenchStatus quench_heap_create(QuenchDevice* dev, size_t size, QuenchHeap** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out || size == 0) {
            set_last_error("quench_heap_create: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        MTLHeapDescriptor* desc = [[MTLHeapDescriptor alloc] init];
        desc.size = size;
        desc.storageMode = MTLStorageModeShared;
        desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        desc.type = MTLHeapTypePlacement;
        id<MTLHeap> heap = [dev->device newHeapWithDescriptor:desc];
        if (heap == nil) {
            set_last_error("newHeapWithDescriptor returned nil");
            return QUENCH_ERR_OOM;
        }
        auto* handle = new QuenchHeap();
        handle->heap = heap;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" uint64_t quench_heap_allocated_bytes(const QuenchHeap* heap) {
    if (!heap) return 0;
    return static_cast<uint64_t>(heap->heap.currentAllocatedSize);
}

extern "C" void quench_heap_destroy(QuenchHeap* heap) {
    @autoreleasepool {
        delete heap;
    }
}

// ============================================================================
// Single-plane & Multi-plane UE8M0 Block-32 MTLTensor
// ============================================================================

extern "C" QuenchStatus quench_tensor_create(
    QuenchDevice* dev,
    const QuenchTensorDesc* desc,
    QuenchTensor** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !desc || !out || !desc->data_buffer) {
            set_last_error("quench_tensor_create: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;

        if (desc->rank == 0 || desc->rank > MTL_TENSOR_MAX_RANK) {
            set_last_error("quench_tensor_create: rank must be in 1..=16");
            return QUENCH_ERR_INVALID_ARG;
        }

        MTLTensorDataType mtl_dtype = MTLTensorDataTypeNone;
        uint32_t elem_bits = 0;
        bool sub_or_byte = false;
        if (!map_tensor_dtype(desc->data_type, &mtl_dtype, &elem_bits, &sub_or_byte)) {
            set_last_error("quench_tensor_create: unsupported data_type");
            return QUENCH_ERR_INVALID_ARG;
        }

        NSInteger dims[MTL_TENSOR_MAX_RANK];
        NSInteger strides[MTL_TENSOR_MAX_RANK];
        for (uint32_t i = 0; i < desc->rank; ++i) {
            if (desc->dimensions[i] <= 0 || desc->strides[i] <= 0) {
                set_last_error("quench_tensor_create: dimensions and strides must be > 0");
                return QUENCH_ERR_INVALID_ARG;
            }
            dims[i] = static_cast<NSInteger>(desc->dimensions[i]);
            strides[i] = static_cast<NSInteger>(desc->strides[i]);
        }
        if (strides[0] != 1) {
            set_last_error("quench_tensor_create: strides[0] must be 1");
            return QUENCH_ERR_INVALID_ARG;
        }

        // Enforce macOS 27 Metal 4 alignment laws for sub-byte, 1-byte, FP8, and multi-plane UE8M0 tensors.
        if (sub_or_byte || desc->has_scales_plane) {
            if ((desc->dimensions[0] % 32) != 0) {
                set_last_error("quench_tensor_create: dimensions[0] (K) must be a multiple of 32");
                return QUENCH_ERR_INVALID_ARG;
            }
            if ((desc->data_offset % 128) != 0) {
                set_last_error("quench_tensor_create: data_offset must be a multiple of 128 bytes");
                return QUENCH_ERR_INVALID_ARG;
            }
            for (uint32_t i = 1; i < desc->rank; ++i) {
                uint64_t stride_bits = 0;
                if (__builtin_mul_overflow(static_cast<uint64_t>(desc->strides[i]),
                                           static_cast<uint64_t>(elem_bits),
                                           &stride_bits)) {
                    set_last_error("quench_tensor_create: stride_bits overflow");
                    return QUENCH_ERR_INVALID_ARG;
                }
                if ((stride_bits % (128ULL * 8ULL)) != 0) {
                    set_last_error("quench_tensor_create: outer strides[i] must be a multiple of 128 bytes");
                    return QUENCH_ERR_INVALID_ARG;
                }
            }
        }

        // Overflow-checked data plane buffer bounds validation.
        uint64_t max_elem_idx = 0;
        for (uint32_t i = 0; i < desc->rank; ++i) {
            uint64_t dim_m1 = static_cast<uint64_t>(desc->dimensions[i] - 1);
            uint64_t stride = static_cast<uint64_t>(desc->strides[i]);
            uint64_t term = 0;
            if (__builtin_mul_overflow(dim_m1, stride, &term) ||
                __builtin_add_overflow(max_elem_idx, term, &max_elem_idx)) {
                set_last_error("quench_tensor_create: data plane element span overflow");
                return QUENCH_ERR_INVALID_ARG;
            }
        }
        uint64_t span_elems = 0;
        uint64_t span_bits = 0;
        if (__builtin_add_overflow(max_elem_idx, 1ULL, &span_elems) ||
            __builtin_mul_overflow(span_elems, static_cast<uint64_t>(elem_bits), &span_bits)) {
            set_last_error("quench_tensor_create: data plane byte span overflow");
            return QUENCH_ERR_INVALID_ARG;
        }
        uint64_t required_data_bytes = (span_bits / 8ULL) + ((span_bits % 8ULL) != 0ULL ? 1ULL : 0ULL);
        uint64_t data_end = 0;
        if (__builtin_add_overflow(desc->data_offset, required_data_bytes, &data_end) ||
            data_end > static_cast<uint64_t>(desc->data_buffer->buffer.length)) {
            set_last_error("quench_tensor_create: data plane range exceeds data_buffer length");
            return QUENCH_ERR_INVALID_ARG;
        }

        MTLTensorDescriptor* td = [[MTLTensorDescriptor alloc] init];
        td.dataType = mtl_dtype;
        td.dimensions = [[MTLTensorExtents alloc] initWithRank:desc->rank values:dims];
        td.strides = [[MTLTensorExtents alloc] initWithRank:desc->rank values:strides];
        td.usage = MTLTensorUsageCompute;
        td.storageMode = MTLStorageModeShared;
        td.hazardTrackingMode = MTLHazardTrackingModeUntracked;

        NSError* err = nil;
        id<MTLTensor> tensor = nil;

        if (desc->has_scales_plane) {
            if (!desc->scales_buffer) {
                set_last_error("quench_tensor_create: has_scales_plane is true but scales_buffer is null");
                return QUENCH_ERR_INVALID_ARG;
            }
            if ((desc->scales_offset % 128) != 0) {
                set_last_error("quench_tensor_create: scales_offset must be a multiple of 128 bytes");
                return QUENCH_ERR_INVALID_ARG;
            }
            if (elem_bits > 8) {
                set_last_error("quench_tensor_create: multi-plane scales require <= 8-bit data type");
                return QUENCH_ERR_INVALID_ARG;
            }

            // Overflow-checked UE8M0 block-32 scales plane buffer bounds validation.
            uint64_t scale_max_idx = static_cast<uint64_t>(desc->dimensions[0] / 32) - 1ULL;
            for (uint32_t i = 1; i < desc->rank; ++i) {
                uint64_t dim_m1 = static_cast<uint64_t>(desc->dimensions[i] - 1);
                uint64_t scale_stride = static_cast<uint64_t>(desc->strides[i]) / 32ULL;
                uint64_t term = 0;
                if (__builtin_mul_overflow(dim_m1, scale_stride, &term) ||
                    __builtin_add_overflow(scale_max_idx, term, &scale_max_idx)) {
                    set_last_error("quench_tensor_create: scales plane span overflow");
                    return QUENCH_ERR_INVALID_ARG;
                }
            }
            uint64_t required_scales_bytes = 0;
            uint64_t scales_end = 0;
            if (__builtin_add_overflow(scale_max_idx, 1ULL, &required_scales_bytes) ||
                __builtin_add_overflow(desc->scales_offset, required_scales_bytes, &scales_end) ||
                scales_end > static_cast<uint64_t>(desc->scales_buffer->buffer.length)) {
                set_last_error("quench_tensor_create: scales plane range exceeds scales_buffer length");
                return QUENCH_ERR_INVALID_ARG;
            }

            NSInteger block_factors[MTL_TENSOR_MAX_RANK];
            block_factors[0] = 32;
            for (uint32_t i = 1; i < desc->rank; ++i) {
                block_factors[i] = 1;
            }

            MTLTensorAuxiliaryPlaneDescriptor* scale_plane = [[MTLTensorAuxiliaryPlaneDescriptor alloc] init];
            scale_plane.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
            scale_plane.blockFactors = [[MTLTensorExtents alloc] initWithRank:desc->rank values:block_factors];

            MTLTensorAuxiliaryPlaneDescriptorMap* aux_map = [[MTLTensorAuxiliaryPlaneDescriptorMap alloc] init];
            [aux_map setDescriptor:scale_plane forPlane:MTLTensorPlaneTypeScales];
            td.auxiliaryPlanes = aux_map;

            MTLTensorBufferAttachments* attachments = [[MTLTensorBufferAttachments alloc] init];
            [attachments setBuffer:desc->data_buffer->buffer
                            offset:static_cast<NSUInteger>(desc->data_offset)
                          forPlane:MTLTensorPlaneTypeData];
            [attachments setBuffer:desc->scales_buffer->buffer
                            offset:static_cast<NSUInteger>(desc->scales_offset)
                          forPlane:MTLTensorPlaneTypeScales];

            tensor = [dev->device newTensorWithDescriptor:td attachments:attachments error:&err];
            if (tensor == nil) {
                set_ns_error("newTensorWithDescriptor:attachments", err);
                return QUENCH_ERR_INVALID_ARG;
            }
        } else {
            tensor = [desc->data_buffer->buffer newTensorWithDescriptor:td
                                                                 offset:static_cast<NSUInteger>(desc->data_offset)
                                                                  error:&err];
            if (tensor == nil) {
                set_ns_error("MTLBuffer::newTensorWithDescriptor:offset", err);
                return QUENCH_ERR_INVALID_ARG;
            }
        }

        auto* handle = new QuenchTensor();
        handle->tensor = tensor;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" uint64_t quench_tensor_resource_id(const QuenchTensor* tensor) {
    if (!tensor) return 0;
    return tensor->tensor.gpuResourceID._impl;
}

extern "C" void quench_tensor_destroy(QuenchTensor* tensor) {
    @autoreleasepool {
        delete tensor;
    }
}

// ============================================================================
// Residency Sets
// ============================================================================

extern "C" QuenchStatus quench_residency_set_create(
    QuenchDevice* dev,
    uint32_t initial_capacity,
    const char* label,
    QuenchResidencySet** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out) {
            set_last_error("quench_residency_set_create: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
        desc.initialCapacity = static_cast<NSUInteger>(initial_capacity);
        if (label && label[0] != '\0') {
            desc.label = [NSString stringWithUTF8String:label];
        }
        NSError* err = nil;
        id<MTLResidencySet> set = [dev->device newResidencySetWithDescriptor:desc error:&err];
        if (set == nil) {
            set_ns_error("newResidencySetWithDescriptor", err);
            return QUENCH_ERR_INTERNAL;
        }
        auto* handle = new QuenchResidencySet();
        handle->set = set;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_residency_add_buffers(
    QuenchResidencySet* set,
    QuenchBuffer* const* bufs,
    size_t count) {
    @autoreleasepool {
        clear_last_error();
        if (!set || (!bufs && count > 0)) {
            set_last_error("quench_residency_add_buffers: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < count; ++i) {
            if (!bufs[i]) {
                set_last_error("quench_residency_add_buffers: null buffer entry");
                return QUENCH_ERR_INVALID_ARG;
            }
            [set->set addAllocation:bufs[i]->buffer];
        }
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_residency_add_tensors(
    QuenchResidencySet* set,
    QuenchTensor* const* tensors,
    size_t count) {
    @autoreleasepool {
        clear_last_error();
        if (!set || (!tensors && count > 0)) {
            set_last_error("quench_residency_add_tensors: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < count; ++i) {
            if (!tensors[i]) {
                set_last_error("quench_residency_add_tensors: null tensor entry");
                return QUENCH_ERR_INVALID_ARG;
            }
            [set->set addAllocation:tensors[i]->tensor];
        }
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_residency_add_pipelines(
    QuenchResidencySet* set,
    QuenchPipeline* const* pipelines,
    size_t count) {
    @autoreleasepool {
        clear_last_error();
        if (!set || (!pipelines && count > 0)) {
            set_last_error("quench_residency_add_pipelines: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < count; ++i) {
            if (!pipelines[i]) {
                set_last_error("quench_residency_add_pipelines: null pipeline entry");
                return QUENCH_ERR_INVALID_ARG;
            }
            [set->set addAllocation:pipelines[i]->pipeline];
        }
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_residency_add_icbs(
    QuenchResidencySet* set,
    QuenchIndirectCommandBuffer* const* icbs,
    size_t count) {
    @autoreleasepool {
        clear_last_error();
        if (!set || (!icbs && count > 0)) {
            set_last_error("quench_residency_add_icbs: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < count; ++i) {
            if (!icbs[i]) {
                set_last_error("quench_residency_add_icbs: null icb entry");
                return QUENCH_ERR_INVALID_ARG;
            }
            [set->set addAllocation:icbs[i]->icb];
        }
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_residency_commit(QuenchResidencySet* set) {
    @autoreleasepool {
        clear_last_error();
        if (!set) {
            set_last_error("quench_residency_commit: null set");
            return QUENCH_ERR_INVALID_ARG;
        }
        [set->set commit];
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_residency_request(QuenchResidencySet* set) {
    @autoreleasepool {
        clear_last_error();
        if (!set) {
            set_last_error("quench_residency_request: null set");
            return QUENCH_ERR_INVALID_ARG;
        }
        [set->set requestResidency];
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_residency_end(QuenchResidencySet* set) {
    @autoreleasepool {
        clear_last_error();
        if (!set) {
            set_last_error("quench_residency_end: null set");
            return QUENCH_ERR_INVALID_ARG;
        }
        [set->set endResidency];
        return QUENCH_OK;
    }
}

extern "C" uint64_t quench_residency_allocated_bytes(const QuenchResidencySet* set) {
    if (!set) return 0;
    return set->set.allocatedSize;
}

extern "C" void quench_residency_destroy(QuenchResidencySet* set) {
    @autoreleasepool {
        if (set && set->set != nil) {
            [set->set endResidency];
        }
        delete set;
    }
}

// ============================================================================
// Shared Events & Counter Heaps
// ============================================================================

extern "C" QuenchStatus quench_shared_event_create(
    QuenchDevice* dev,
    uint64_t initial_value,
    QuenchSharedEvent** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out) {
            set_last_error("quench_shared_event_create: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        id<MTLSharedEvent> ev = [dev->device newSharedEvent];
        if (ev == nil) {
            set_last_error("newSharedEvent returned nil");
            return QUENCH_ERR_INTERNAL;
        }
        ev.signaledValue = initial_value;
        auto* handle = new QuenchSharedEvent();
        handle->event = ev;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" uint64_t quench_shared_event_signaled_value(const QuenchSharedEvent* ev) {
    if (!ev) return 0;
    return ev->event.signaledValue;
}

extern "C" QuenchStatus quench_shared_event_signal(
    QuenchSharedEvent* ev,
    uint64_t value) {
    if (!ev) {
        set_last_error("quench_shared_event_signal: null event");
        return QUENCH_ERR_INVALID_ARG;
    }
    ev->event.signaledValue = value;
    return QUENCH_OK;
}

extern "C" QuenchStatus quench_shared_event_wait_spin(
    const QuenchSharedEvent* ev,
    uint64_t value,
    uint32_t spin_us,
    uint64_t timeout_ms) {
    if (!ev) {
        set_last_error("quench_shared_event_wait_spin: null event");
        return QUENCH_ERR_INVALID_ARG;
    }
    id<MTLSharedEvent> event = ev->event;
    if (event.signaledValue >= value) {
        return QUENCH_OK;
    }
    uint64_t remaining_ms = timeout_ms;
    if (spin_us > 0) {
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        const uint64_t timeout_ns =
            (timeout_ms > (UINT64_MAX / 1000000ULL)) ? UINT64_MAX : (timeout_ms * 1000000ULL);
        const uint64_t spin_ns = static_cast<uint64_t>(spin_us) * 1000ULL;
        const uint64_t budget_ns = (spin_ns < timeout_ns) ? spin_ns : timeout_ns;
        uint32_t iter = 0;
        for (;;) {
            if (event.signaledValue >= value) {
                return QUENCH_OK;
            }
            if ((++iter & 15u) == 0u) {
                const uint64_t elapsed_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0;
                if (elapsed_ns >= budget_ns) {
                    const uint64_t elapsed_ms = elapsed_ns / 1000000ULL;
                    if (elapsed_ms >= timeout_ms) {
                        set_last_error("quench_shared_event_wait_spin: timed out waiting for GPU shared event");
                        return QUENCH_ERR_TIMEOUT;
                    }
                    remaining_ms = timeout_ms - elapsed_ms;
                    break;
                }
            }
#if defined(__aarch64__)
            __builtin_arm_yield();
#endif
        }
    }
    @autoreleasepool {
        clear_last_error();
        if (event.signaledValue >= value) {
            return QUENCH_OK;
        }
        BOOL ok = [event waitUntilSignaledValue:value timeoutMS:remaining_ms];
        if (!ok) {
            set_last_error("quench_shared_event_wait_spin: timed out waiting for GPU shared event");
            return QUENCH_ERR_TIMEOUT;
        }
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_shared_event_wait(
    const QuenchSharedEvent* ev,
    uint64_t value,
    uint64_t timeout_ms) {
    return quench_shared_event_wait_spin(ev, value, 0, timeout_ms);
}

extern "C" void quench_shared_event_destroy(QuenchSharedEvent* ev) {
    @autoreleasepool {
        delete ev;
    }
}

extern "C" QuenchStatus quench_counter_heap_create(
    QuenchDevice* dev,
    uint32_t count,
    const char* label,
    QuenchCounterHeap** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out || count == 0) {
            set_last_error("quench_counter_heap_create: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        MTL4CounterHeapDescriptor* desc = [[MTL4CounterHeapDescriptor alloc] init];
        desc.type = MTL4CounterHeapTypeTimestamp;
        desc.count = static_cast<NSUInteger>(count);
        NSError* err = nil;
        id<MTL4CounterHeap> heap = [dev->device newCounterHeapWithDescriptor:desc error:&err];
        if (heap == nil) {
            set_ns_error("newCounterHeapWithDescriptor", err);
            return QUENCH_ERR_INTERNAL;
        }
        if (label && label[0] != '\0') {
            heap.label = [NSString stringWithUTF8String:label];
        }
        auto* handle = new QuenchCounterHeap();
        handle->heap = heap;
        handle->count = count;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" size_t quench_counter_heap_entry_size(const QuenchDevice* dev) {
    if (!dev) return 0;
    return dev->timestamp_entry_size;
}

extern "C" QuenchStatus quench_counter_heap_resolve_cpu(
    const QuenchCounterHeap* heap,
    uint32_t start_idx,
    uint32_t count,
    uint64_t* out_timestamps) {
    @autoreleasepool {
        clear_last_error();
        if (!heap || !out_timestamps || count == 0) {
            set_last_error("quench_counter_heap_resolve_cpu: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        if (static_cast<uint64_t>(start_idx) + static_cast<uint64_t>(count) > static_cast<uint64_t>(heap->count)) {
            set_last_error("quench_counter_heap_resolve_cpu: range exceeds counter heap count");
            return QUENCH_ERR_INVALID_ARG;
        }
        NSData* data = [heap->heap resolveCounterRange:NSMakeRange(start_idx, count)];
        if (data == nil) {
            set_last_error("MTL4CounterHeap::resolveCounterRange returned nil");
            return QUENCH_ERR_INTERNAL;
        }
        const size_t expected_bytes = static_cast<size_t>(count) * sizeof(MTL4TimestampHeapEntry);
        if (data.length < expected_bytes) {
            set_last_error("MTL4CounterHeap::resolveCounterRange returned short buffer");
            return QUENCH_ERR_INTERNAL;
        }
        const auto* entries = reinterpret_cast<const MTL4TimestampHeapEntry*>(data.bytes);
        for (uint32_t i = 0; i < count; ++i) {
            out_timestamps[i] = entries[i].timestamp;
        }
        return QUENCH_OK;
    }
}

extern "C" void quench_counter_heap_destroy(QuenchCounterHeap* heap) {
    @autoreleasepool {
        delete heap;
    }
}

// ============================================================================
// Compiler & Zero-MSL / Zero-JIT Archive Loader
// ============================================================================

extern "C" QuenchStatus quench_compiler_create(
    QuenchDevice* dev,
    bool capture_binaries,
    QuenchCompiler** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out) {
            set_last_error("quench_compiler_create: null argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;

        MTL4CompilerDescriptor* cdesc = [[MTL4CompilerDescriptor alloc] init];
        cdesc.label = @"superalloy.quench.compiler";

        id<MTL4PipelineDataSetSerializer> serializer = nil;
        if (capture_binaries) {
            MTL4PipelineDataSetSerializerDescriptor* sdesc = [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
            // CRITICAL macOS 27.2.1 contract: CaptureBinaries ONLY (value 2).
            // Never OR CaptureDescriptors, which causes serializeAsArchiveAndFlushToURL: to return NO.
            sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
            serializer = [dev->device newPipelineDataSetSerializerWithDescriptor:sdesc];
            if (serializer == nil) {
                set_last_error("newPipelineDataSetSerializerWithDescriptor returned nil");
                return QUENCH_ERR_INTERNAL;
            }
            cdesc.pipelineDataSetSerializer = serializer;
        }

        NSError* err = nil;
        id<MTL4Compiler> compiler = [dev->device newCompilerWithDescriptor:cdesc error:&err];
        if (compiler == nil) {
            set_ns_error("newCompilerWithDescriptor", err);
            return QUENCH_ERR_COMPILE;
        }

        auto* handle = new QuenchCompiler();
        handle->device = dev->device;
        handle->compiler = compiler;
        handle->serializer = serializer;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_compiler_compile_library(
    QuenchCompiler* comp,
    const char* msl_utf8,
    size_t len,
    const char* include_dir,
    QuenchLibrary** out) {
    @autoreleasepool {
        clear_last_error();
        if (!comp || !msl_utf8 || len == 0 || !out) {
            set_last_error("quench_compiler_compile_library: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;

        std::string source_str(msl_utf8, len);
        if (include_dir && include_dir[0] != '\0') {
            std::string expanded;
            std::string inc_err;
            std::unordered_set<std::string> visited;
            if (!expand_local_includes(source_str, std::filesystem::path(include_dir), 0, visited, expanded, inc_err)) {
                set_last_error("quench_compiler_compile_library: " + inc_err);
                return QUENCH_ERR_COMPILE;
            }
            source_str = std::move(expanded);
        }

        NSString* ns_src = [[NSString alloc] initWithBytes:source_str.data()
                                                    length:source_str.size()
                                                  encoding:NSUTF8StringEncoding];
        if (ns_src == nil) {
            set_last_error("quench_compiler_compile_library: source is not valid UTF-8");
            return QUENCH_ERR_INVALID_ARG;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        MTL4LibraryDescriptor* ldesc = [[MTL4LibraryDescriptor alloc] init];
        ldesc.source = ns_src;
        ldesc.options = opts;

        NSError* err = nil;
        id<MTLLibrary> lib = [comp->compiler newLibraryWithDescriptor:ldesc error:&err];
        if (lib == nil) {
            set_ns_error("MTL4Compiler::newLibraryWithDescriptor", err);
            return QUENCH_ERR_COMPILE;
        }

        auto* handle = new QuenchLibrary();
        handle->library = lib;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" void quench_library_destroy(QuenchLibrary* lib) {
    @autoreleasepool {
        delete lib;
    }
}

extern "C" QuenchStatus quench_compiler_build_pipeline(
    QuenchCompiler* comp,
    QuenchLibrary* lib,
    const char* fn_name,
    const char* archive_label,
    uint32_t req_threads_x,
    bool support_icb,
    QuenchPipeline** out) {
    @autoreleasepool {
        clear_last_error();
        if (!comp || !lib || !fn_name || fn_name[0] == '\0' || !out) {
            set_last_error("quench_compiler_build_pipeline: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;

        MTL4LibraryFunctionDescriptor* fdesc = [[MTL4LibraryFunctionDescriptor alloc] init];
        fdesc.library = lib->library;
        fdesc.name = [NSString stringWithUTF8String:fn_name];

        MTL4ComputePipelineDescriptor* pdesc = [[MTL4ComputePipelineDescriptor alloc] init];
        pdesc.computeFunctionDescriptor = fdesc;
        if (archive_label && archive_label[0] != '\0') {
            pdesc.label = [NSString stringWithUTF8String:archive_label];
        }
        if (req_threads_x > 0) {
            pdesc.requiredThreadsPerThreadgroup = MTLSizeMake(req_threads_x, 1, 1);
            pdesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = ((req_threads_x % 32u) == 0u);
        }
        pdesc.supportIndirectCommandBuffers = support_icb
            ? MTL4IndirectCommandBufferSupportStateEnabled
            : MTL4IndirectCommandBufferSupportStateDisabled;

        NSError* err = nil;
        id<MTLComputePipelineState> pso = [comp->compiler newComputePipelineStateWithDescriptor:pdesc
                                                                            compilerTaskOptions:nil
                                                                                          error:&err];
        if (pso == nil) {
            set_ns_error("MTL4Compiler::newComputePipelineStateWithDescriptor", err);
            return QUENCH_ERR_COMPILE;
        }

        auto* handle = new QuenchPipeline();
        handle->pipeline = pso;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_compiler_flush_archive(
    QuenchCompiler* comp,
    const char* file_path) {
    @autoreleasepool {
        clear_last_error();
        if (!comp || !file_path || file_path[0] == '\0') {
            set_last_error("quench_compiler_flush_archive: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        if (comp->serializer == nil) {
            set_last_error("quench_compiler_flush_archive: compiler was created without capture_binaries=true");
            return QUENCH_ERR_ARCHIVE;
        }
        NSString* path = [NSString stringWithUTF8String:file_path];
        NSURL* url = [NSURL fileURLWithPath:path];
        NSError* err = nil;
        BOOL ok = [comp->serializer serializeAsArchiveAndFlushToURL:url error:&err];
        if (!ok) {
            set_ns_error("serializeAsArchiveAndFlushToURL", err);
            return QUENCH_ERR_ARCHIVE;
        }
        return QUENCH_OK;
    }
}

extern "C" void quench_compiler_destroy(QuenchCompiler* comp) {
    @autoreleasepool {
        delete comp;
    }
}

static std::atomic<uint64_t> g_archive_tmp_seq{0};

static std::string sanitize_cache_token(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '-' || c == '_') {
            out.push_back(static_cast<char>(std::tolower(c)));
        } else if (c == ' ' || c == '.' || c == '/') {
            if (!out.empty() && out.back() != '-') {
                out.push_back('-');
            }
        }
    }
    while (!out.empty() && out.back() == '-') {
        out.pop_back();
    }
    return out.empty() ? "unknown" : out;
}

static std::string host_macos_build_id() {
    char buf[64] = {0};
    size_t len = sizeof(buf) - 1;
    if (sysctlbyname("kern.osversion", buf, &len, nullptr, 0) == 0 && len > 0) {
        return sanitize_cache_token(std::string(buf));
    }
    NSString* ver = NSProcessInfo.processInfo.operatingSystemVersionString;
    return ver ? sanitize_cache_token(std::string(ver.UTF8String)) : "unknown";
}

static bool sha256_file_hex(const std::string& path, std::string& out_hex) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    char chunk[65536];
    while (ifs) {
        ifs.read(chunk, sizeof(chunk));
        std::streamsize n = ifs.gcount();
        if (n > 0) {
            CC_SHA256_Update(&ctx, chunk, static_cast<CC_LONG>(n));
        }
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        oss << std::setw(2) << static_cast<int>(digest[i]);
    }
    out_hex = oss.str();
    return true;
}

static std::string resolve_archive_cache_path(QuenchArchive* arch) {
    if (!arch->resolved_cache_path.empty()) {
        return arch->resolved_cache_path;
    }
    if (!arch->explicit_cache_path.empty()) {
        arch->resolved_cache_path = arch->explicit_cache_path;
        return arch->resolved_cache_path;
    }
    NSString* home_ns = NSHomeDirectory();
    if (home_ns == nil || home_ns.length == 0) {
        return "";
    }
    std::string digest_hex;
    if (!sha256_file_hex(arch->source_path, digest_hex)) {
        return "";
    }
    NSString* dev_name_ns = arch->device ? arch->device.name : nil;
    std::string gpu = dev_name_ns ? sanitize_cache_token(std::string(dev_name_ns.UTF8String)) : "gpu";
    std::string build = host_macos_build_id();
    std::filesystem::path p = std::filesystem::path(home_ns.UTF8String)
        / ".cache" / "superalloy" / "archives"
        / (digest_hex + "-" + gpu + "-" + build + ".mtl4archive");
    arch->resolved_cache_path = p.string();
    return arch->resolved_cache_path;
}

static QuenchStatus flush_archive_fallback_cache_locked(QuenchArchive* arch) {
    if (!arch || !arch->fallback_dirty || arch->fallback_serializer == nil) {
        return QUENCH_OK;
    }
    if (arch->fallback_incomplete) {
        arch->fallback_dirty = false;
        set_last_error(
            "quench_archive_flush_fallback_cache: refusing to overwrite cache with incomplete recaptured dataset");
        return QUENCH_ERR_ARCHIVE;
    }
    const std::string cache_path = resolve_archive_cache_path(arch);
    if (cache_path.empty()) {
        arch->fallback_dirty = false;
        return QUENCH_OK;
    }
    std::filesystem::path dst(cache_path);
    std::error_code ec;
    if (dst.has_parent_path()) {
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            set_last_error("quench_archive_flush_fallback_cache: failed to create cache dir: " + ec.message());
            return QUENCH_ERR_ARCHIVE;
        }
    }
    const uint64_t seq = g_archive_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmp = dst;
    tmp += ".tmp." + std::to_string(getpid()) + "." + std::to_string(seq);

    NSURL* tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp.c_str()]];
    NSError* err = nil;
    BOOL ok = [arch->fallback_serializer serializeAsArchiveAndFlushToURL:tmp_url error:&err];
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        set_ns_error("fallback serializeAsArchiveAndFlushToURL", err);
        return QUENCH_ERR_ARCHIVE;
    }
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        set_last_error("quench_archive_flush_fallback_cache: atomic rename failed: " + ec.message());
        return QUENCH_ERR_ARCHIVE;
    }
    arch->fallback_dirty = false;
    return QUENCH_OK;
}

extern "C" QuenchStatus quench_archive_open_with_cache(
    QuenchDevice* dev,
    const char* verified_file_path,
    const char* fallback_cache_path,
    QuenchArchive** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !verified_file_path || verified_file_path[0] == '\0' || !out) {
            set_last_error("quench_archive_open_with_cache: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;

        NSString* path = [NSString stringWithUTF8String:verified_file_path];
        NSURL* url = [NSURL fileURLWithPath:path];

        NSError* err = nil;
        // Zero-MSL, zero-JIT contract: open the fat [air64 + applegpu] file via BOTH
        // newLibraryWithURL: (binds air64 function stubs) and newArchiveWithURL: (applegpu binaries).
        // If newArchiveWithURL: fails on an AIR-only metallib or cross-Mac binary mismatch,
        // keep `archive = nil` so quench_archive_load_pipeline can transparently use the local
        // disk cache or compile from the embedded `air64` MetalLib via MTL4Compiler.
        id<MTLLibrary> lib = [dev->device newLibraryWithURL:url error:&err];
        if (lib == nil) {
            set_ns_error("MTLDevice::newLibraryWithURL (fat archive)", err);
            return QUENCH_ERR_ARCHIVE;
        }
        err = nil;
        id<MTL4Archive> archive = [dev->device newArchiveWithURL:url error:&err];

        auto* handle = new QuenchArchive();
        handle->device = dev->device;
        handle->library = lib;
        handle->archive = archive;
        handle->source_path = verified_file_path;
        if (fallback_cache_path && fallback_cache_path[0] != '\0') {
            handle->explicit_cache_path = fallback_cache_path;
        }
        handle->cache_tried = false;
        handle->cache_archive = nil;
        handle->fallback_compiler = nil;
        handle->fallback_serializer = nil;
        handle->fallback_dirty = false;
        handle->fallback_incomplete = false;
        handle->used_fallback_cache = false;
        handle->fallback_compiled_count = 0;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_archive_open(
    QuenchDevice* dev,
    const char* verified_file_path,
    QuenchArchive** out) {
    return quench_archive_open_with_cache(dev, verified_file_path, nullptr, out);
}

static MTL4ComputePipelineDescriptor* make_pipeline_descriptor(
    id<MTLLibrary> library,
    const char* fn_name,
    const char* archive_label,
    uint32_t req_threads_x,
    bool support_icb) {
    MTL4LibraryFunctionDescriptor* fdesc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fdesc.library = library;
    fdesc.name = [NSString stringWithUTF8String:fn_name];

    MTL4ComputePipelineDescriptor* pdesc = [[MTL4ComputePipelineDescriptor alloc] init];
    pdesc.computeFunctionDescriptor = fdesc;
    if (archive_label && archive_label[0] != '\0') {
        pdesc.label = [NSString stringWithUTF8String:archive_label];
    }
    if (req_threads_x > 0) {
        pdesc.requiredThreadsPerThreadgroup = MTLSizeMake(req_threads_x, 1, 1);
        pdesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = ((req_threads_x % 32u) == 0u);
    }
    pdesc.supportIndirectCommandBuffers = support_icb
        ? MTL4IndirectCommandBufferSupportStateEnabled
        : MTL4IndirectCommandBufferSupportStateDisabled;
    return pdesc;
}

extern "C" QuenchStatus quench_archive_load_pipeline(
    QuenchArchive* arch,
    const char* fn_name,
    const char* archive_label,
    uint32_t req_threads_x,
    bool support_icb,
    QuenchPipeline** out) {
    @autoreleasepool {
        clear_last_error();
        if (!arch || !fn_name || fn_name[0] == '\0' || !out) {
            set_last_error("quench_archive_load_pipeline: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;

        NSString* ns_fn = [NSString stringWithUTF8String:fn_name];
        // Verify the function exists in the embedded air64 library BEFORE invoking
        // MTL4Archive::newComputePipelineStateWithDescriptor:, which asserts internally
        // (`computeFunction must not be nil.`) on missing function names.
        if (![arch->library.functionNames containsObject:ns_fn]) {
            set_last_error(std::string("quench_archive_load_pipeline: function `") + fn_name +
                           "` not found in embedded air64 library");
            return QUENCH_ERR_ARCHIVE;
        }

        MTL4ComputePipelineDescriptor* pdesc =
            make_pipeline_descriptor(arch->library, fn_name, archive_label, req_threads_x, support_icb);

        // 1. Fast path (zero runtime JIT, ~60 us/PSO): matching GPU + matching OS slice.
        NSError* err = nil;
        id<MTLComputePipelineState> pso = nil;
        if (arch->archive != nil) {
            pso = [arch->archive newComputePipelineStateWithDescriptor:pdesc error:&err];
            if (pso != nil) {
                auto* handle = new QuenchPipeline();
                handle->pipeline = pso;
                *out = handle;
                return QUENCH_OK;
            }
        }

        // 2. Local host-specialized archive cache fast path (zero JIT on subsequent boots).
        if (!arch->cache_tried) {
            arch->cache_tried = true;
            const std::string cache_path = resolve_archive_cache_path(arch);
            if (!cache_path.empty()) {
                std::error_code ec;
                if (std::filesystem::exists(cache_path, ec)) {
                    NSURL* cache_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path.c_str()]];
                    NSError* cache_err = nil;
                    arch->cache_archive = [arch->device newArchiveWithURL:cache_url error:&cache_err];
                }
            }
        }
        if (arch->cache_archive != nil) {
            NSError* cache_pso_err = nil;
            pso = [arch->cache_archive newComputePipelineStateWithDescriptor:pdesc error:&cache_pso_err];
            if (pso != nil) {
                arch->used_fallback_cache = true;
                if (arch->fallback_compiler != nil) {
                    // Fallback serializer is already active on this archive; also capture this
                    // PSO so flushing the updated cache does not drop previously cached entries.
                    NSError* rec_err = nil;
                    if ([arch->fallback_compiler newComputePipelineStateWithDescriptor:pdesc
                                                                   compilerTaskOptions:nil
                                                                                 error:&rec_err] != nil) {
                        arch->fallback_dirty = true;
                    } else {
                        arch->fallback_incomplete = true;
                        if (rec_err != nil) {
                            set_ns_error("fallback cache-hit recapture", rec_err);
                        }
                    }
                } else {
                    arch->cache_hit_specs.push_back(FallbackCachedSpec{
                        std::string(fn_name),
                        archive_label ? std::string(archive_label) : std::string(),
                        req_threads_x,
                        support_icb,
                    });
                }
                auto* handle = new QuenchPipeline();
                handle->pipeline = pso;
                *out = handle;
                return QUENCH_OK;
            }
        }

        // 3. Cross-Mac fallback: compile the missing function from embedded `air64` MetalLib
        //    via MTL4Compiler + CaptureBinaries serializer, then persist to local cache.
        if (arch->fallback_compiler == nil) {
            MTL4PipelineDataSetSerializerDescriptor* sdesc = [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
            // CaptureBinaries ONLY (value 2) per macOS 27.2.1 contract.
            sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
            id<MTL4PipelineDataSetSerializer> serializer =
                [arch->device newPipelineDataSetSerializerWithDescriptor:sdesc];
            if (serializer == nil) {
                set_last_error("quench_archive_load_pipeline: fallback serializer creation failed");
                return QUENCH_ERR_INTERNAL;
            }
            MTL4CompilerDescriptor* cdesc = [[MTL4CompilerDescriptor alloc] init];
            cdesc.label = @"superalloy.quench.archive_fallback_compiler";
            cdesc.pipelineDataSetSerializer = serializer;
            NSError* c_err = nil;
            id<MTL4Compiler> compiler = [arch->device newCompilerWithDescriptor:cdesc error:&c_err];
            if (compiler == nil) {
                set_ns_error("fallback MTLDevice::newCompilerWithDescriptor", c_err);
                return QUENCH_ERR_COMPILE;
            }
            arch->fallback_serializer = serializer;
            arch->fallback_compiler = compiler;

            // Partial cache hit: preserve any PSOs already served from `cache_archive` inside
            // the new serializer so atomic rename on flush never wipes earlier cached entries.
            for (const FallbackCachedSpec& prior : arch->cache_hit_specs) {
                MTL4ComputePipelineDescriptor* pp = make_pipeline_descriptor(
                    arch->library,
                    prior.fn_name.c_str(),
                    prior.archive_label.empty() ? nullptr : prior.archive_label.c_str(),
                    prior.req_threads_x,
                    prior.support_icb);
                NSError* prior_err = nil;
                if ([arch->fallback_compiler newComputePipelineStateWithDescriptor:pp
                                                               compilerTaskOptions:nil
                                                                             error:&prior_err] == nil) {
                    arch->fallback_incomplete = true;
                    if (prior_err != nil) {
                        set_ns_error("fallback prior cache-hit recapture", prior_err);
                    }
                }
            }
            arch->cache_hit_specs.clear();
        }

        NSError* comp_err = nil;
        pso = [arch->fallback_compiler newComputePipelineStateWithDescriptor:pdesc
                                                         compilerTaskOptions:nil
                                                                       error:&comp_err];
        if (pso == nil) {
            set_ns_error("fallback MTL4Compiler::newComputePipelineStateWithDescriptor", comp_err);
            return QUENCH_ERR_COMPILE;
        }
        arch->fallback_dirty = true;
        arch->fallback_compiled_count += 1;

        auto* handle = new QuenchPipeline();
        handle->pipeline = pso;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_archive_flush_fallback_cache(QuenchArchive* arch) {
    @autoreleasepool {
        clear_last_error();
        if (!arch) {
            set_last_error("quench_archive_flush_fallback_cache: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        return flush_archive_fallback_cache_locked(arch);
    }
}

extern "C" uint32_t quench_archive_fallback_compiled_count(const QuenchArchive* arch) {
    return arch ? arch->fallback_compiled_count : 0;
}

extern "C" bool quench_archive_used_fallback_cache(const QuenchArchive* arch) {
    return arch ? arch->used_fallback_cache : false;
}

extern "C" void quench_archive_destroy(QuenchArchive* arch) {
    @autoreleasepool {
        if (arch && arch->fallback_dirty) {
            (void)flush_archive_fallback_cache_locked(arch);
        }
        delete arch;
    }
}

extern "C" uint32_t quench_pipeline_max_total_threads(const QuenchPipeline* pso) {
    if (!pso) return 0;
    return static_cast<uint32_t>(pso->pipeline.maxTotalThreadsPerThreadgroup);
}

extern "C" uint32_t quench_pipeline_simd_width(const QuenchPipeline* pso) {
    if (!pso) return 0;
    return static_cast<uint32_t>(pso->pipeline.threadExecutionWidth);
}

extern "C" void quench_pipeline_destroy(QuenchPipeline* pso) {
    @autoreleasepool {
        delete pso;
    }
}

// ============================================================================
// Batched Zero-Overhead Step Encoding & Submission
// ============================================================================

extern "C" QuenchStatus quench_submit_program_segment(
    QuenchQueue* q,
    QuenchAllocator* frame_alloc,
    QuenchCmdBuf* const* cbs,
    size_t n_cbs,
    uint32_t ops_per_cb_split,
    QuenchPipeline* const* pipelines,
    size_t n_pipelines,
    const QuenchOpDesc* ops,
    size_t n_ops,
    const QuenchArgBinding* bindings,
    size_t n_bindings,
    QuenchCounterHeap* timestamps,
    uint32_t ts_start_idx,
    uint64_t resolve_buf_gpu_addr,
    uint32_t ts_flags,
    bool force_leading_device_barrier,
    QuenchSharedEvent* fence_event,
    uint64_t signal_value,
    QuenchCommitCallback on_error_cb,
    void* cb_ctx) {
    @autoreleasepool {
        clear_last_error();
        if (!q || !frame_alloc || !cbs || n_cbs == 0) {
            set_last_error("quench_submit_program: missing queue, allocator, or command buffers");
            return QUENCH_ERR_INVALID_ARG;
        }
        if (n_ops > 0 && !ops) {
            set_last_error("quench_submit_program: ops is null with n_ops > 0");
            return QUENCH_ERR_INVALID_ARG;
        }

        const size_t chunk_size = (ops_per_cb_split == 0 || n_ops == 0)
            ? (n_ops == 0 ? 1 : n_ops)
            : static_cast<size_t>(ops_per_cb_split);
        const size_t used_cbs = (n_ops == 0) ? 1 : ((n_ops + chunk_size - 1) / chunk_size);
        if (used_cbs > n_cbs) {
            set_last_error("quench_submit_program: not enough command buffers for ops_per_cb_split");
            return QUENCH_ERR_INVALID_ARG;
        }

        const bool write_ts_start = (timestamps != nullptr) && ((ts_flags & 1u) != 0u);
        const bool write_ts_end = (timestamps != nullptr) && ((ts_flags & 2u) != 0u);

        id<MTL4ArgumentTable> arg_table = frame_alloc->arg_table;
        const MTLStages all_compute_stages = MTLStageDispatch | MTLStageBlit;

        // Avoid heap allocations and ARC retain/release traffic for the common case (<= 64 CBs/step).
        // Every CB is strongly retained inside cbs[cb_idx]->cb for the entire duration of this call.
        __unsafe_unretained id<MTL4CommandBuffer> stack_cbs[64];
        std::vector<__unsafe_unretained id<MTL4CommandBuffer>> heap_cbs;
        __unsafe_unretained id<MTL4CommandBuffer>* commit_cbs = stack_cbs;
        if (used_cbs > 64) {
            heap_cbs.resize(used_cbs);
            commit_cbs = heap_cbs.data();
        }

        for (size_t cb_idx = 0; cb_idx < used_cbs; ++cb_idx) {
            if (!cbs[cb_idx]) {
                set_last_error("quench_submit_program: null command buffer entry");
                return QUENCH_ERR_INVALID_ARG;
            }
            id<MTL4CommandBuffer> cb = cbs[cb_idx]->cb;
            commit_cbs[cb_idx] = cb;

            [cb beginCommandBufferWithAllocator:frame_alloc->allocator];

            if (write_ts_start && cb_idx == 0) {
                [cb writeTimestampIntoHeap:timestamps->heap atIndex:ts_start_idx];
            }

            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) {
                [cb endCommandBuffer];
                set_last_error("quench_submit_program: computeCommandEncoder returned nil");
                return QUENCH_ERR_INTERNAL;
            }
            [enc setArgumentTable:arg_table];

            const size_t op_begin = cb_idx * chunk_size;
            const size_t op_end = (op_begin + chunk_size < n_ops) ? (op_begin + chunk_size) : n_ops;
            uint32_t current_pso_idx = UINT32_MAX;
            uint32_t current_tg_mem = 0;
            bool saw_blit_since_barrier = false;

            for (size_t op_i = op_begin; op_i < op_end; ++op_i) {
                const QuenchOpDesc& op = ops[op_i];

                if (op_i == op_begin &&
                    (cb_idx > 0 || force_leading_device_barrier || op.barrier_before != QUENCH_BARRIER_NONE)) {
                    // Cross-CB / pipelined / event-gated submission barrier: ensure writes from
                    // prior CBs, prior committed frames, or CPU UMA writes signaled via
                    // MTLSharedEvent are visible before the first op in this encoder executes.
                    const MTL4VisibilityOptions vis = (cb_idx > 0 || force_leading_device_barrier)
                        ? MTL4VisibilityOptionDevice
                        : map_barrier_visibility(op.barrier_before);
                    [enc barrierAfterQueueStages:all_compute_stages
                                    beforeStages:all_compute_stages
                               visibilityOptions:vis];
                    saw_blit_since_barrier = false;
                } else if (op.barrier_before != QUENCH_BARRIER_NONE) {
                    const MTL4VisibilityOptions vis = map_barrier_visibility(op.barrier_before);
                    const MTLStages after_stages = saw_blit_since_barrier
                        ? all_compute_stages
                        : MTLStageDispatch;
                    const MTLStages before_stages = (op.op_type == QUENCH_OP_BUFFER_COPY || op.op_type == QUENCH_OP_BUFFER_FILL)
                        ? MTLStageBlit
                        : MTLStageDispatch;
                    [enc barrierAfterEncoderStages:after_stages
                               beforeEncoderStages:before_stages
                                 visibilityOptions:vis];
                    saw_blit_since_barrier = false;
                }

                const size_t bind_start = static_cast<size_t>(op.arg_offset);
                const size_t bind_end = bind_start + static_cast<size_t>(op.arg_count);
                if (op.arg_count > 0 && (!bindings || bind_end > n_bindings)) {
                    [enc endEncoding];
                    [cb endCommandBuffer];
                    set_last_error("quench_submit_program: binding range out of bounds");
                    return QUENCH_ERR_INVALID_ARG;
                }

                if (op.op_type == QUENCH_OP_COMPUTE_DISPATCH ||
                    op.op_type == QUENCH_OP_COMPUTE_DISPATCH_INDIRECT) {
                    if (!pipelines || op.pipeline_idx >= n_pipelines || !pipelines[op.pipeline_idx]) {
                        [enc endEncoding];
                        [cb endCommandBuffer];
                        set_last_error("quench_submit_program: invalid pipeline_idx");
                        return QUENCH_ERR_INVALID_ARG;
                    }
                    uint64_t indirect_gpu_addr = 0;
                    if (op.op_type == QUENCH_OP_COMPUTE_DISPATCH_INDIRECT) {
                        indirect_gpu_addr = static_cast<uint64_t>(op.grid[0]) |
                                            (static_cast<uint64_t>(op.grid[1]) << 32);
                        if (indirect_gpu_addr == 0 || (indirect_gpu_addr & 3ULL) != 0) {
                            [enc endEncoding];
                            [cb endCommandBuffer];
                            set_last_error(
                                "quench_submit_program: ComputeDispatchIndirect requires non-zero 4-byte-aligned indirect_gpu_addr");
                            return QUENCH_ERR_INVALID_ARG;
                        }
                    }
                    if (op.pipeline_idx != current_pso_idx) {
                        [enc setComputePipelineState:pipelines[op.pipeline_idx]->pipeline];
                        current_pso_idx = op.pipeline_idx;
                    }
                    for (size_t b = bind_start; b < bind_end; ++b) {
                        const QuenchArgBinding& ab = bindings[b];
                        if (ab.slot >= kMaxBufferBindSlots) {
                            [enc endEncoding];
                            [cb endCommandBuffer];
                            set_last_error("quench_submit_program: binding slot >= 31");
                            return QUENCH_ERR_INVALID_ARG;
                        }
                        if (ab.kind == QUENCH_ARG_GPU_ADDRESS) {
                            [arg_table setAddress:static_cast<MTLGPUAddress>(ab.value)
                                          atIndex:static_cast<NSUInteger>(ab.slot)];
                        } else if (ab.kind == QUENCH_ARG_RESOURCE_ID) {
                            MTLResourceID rid;
                            rid._impl = ab.value;
                            [arg_table setResource:rid
                                     atBufferIndex:static_cast<NSUInteger>(ab.slot)];
                        } else {
                            [enc endEncoding];
                            [cb endCommandBuffer];
                            set_last_error("quench_submit_program: unsupported compute arg kind");
                            return QUENCH_ERR_INVALID_ARG;
                        }
                    }
                    if (op.tg_mem_bytes != current_tg_mem) {
                        [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(op.tg_mem_bytes)
                                                atIndex:0];
                        current_tg_mem = op.tg_mem_bytes;
                    }
                    if (op.op_type == QUENCH_OP_COMPUTE_DISPATCH) {
                        [enc dispatchThreadgroups:MTLSizeMake(op.grid[0], op.grid[1], op.grid[2])
                            threadsPerThreadgroup:MTLSizeMake(op.tg[0], op.tg[1], op.tg[2])];
                    } else {
                        [enc dispatchThreadgroupsWithIndirectBuffer:static_cast<MTLGPUAddress>(indirect_gpu_addr)
                                              threadsPerThreadgroup:MTLSizeMake(op.tg[0], op.tg[1], op.tg[2])];
                    }
                } else if (op.op_type == QUENCH_OP_BUFFER_COPY) {
                    const QuenchBuffer* src_buf = nullptr;
                    const QuenchBuffer* dst_buf = nullptr;
                    for (size_t b = bind_start; b < bind_end; ++b) {
                        const QuenchArgBinding& ab = bindings[b];
                        if (ab.kind == QUENCH_ARG_BUFFER_HANDLE) {
                            if (ab.slot == 0) src_buf = reinterpret_cast<const QuenchBuffer*>(static_cast<uintptr_t>(ab.value));
                            if (ab.slot == 1) dst_buf = reinterpret_cast<const QuenchBuffer*>(static_cast<uintptr_t>(ab.value));
                        }
                    }
                    if (!src_buf || !dst_buf) {
                        [enc endEncoding];
                        [cb endCommandBuffer];
                        set_last_error("quench_submit_program: BufferCopy missing src(slot 0) or dst(slot 1) buffer handle");
                        return QUENCH_ERR_INVALID_ARG;
                    }
                    [enc copyFromBuffer:src_buf->buffer
                           sourceOffset:static_cast<NSUInteger>(op.grid[1])
                               toBuffer:dst_buf->buffer
                      destinationOffset:static_cast<NSUInteger>(op.grid[2])
                                   size:static_cast<NSUInteger>(op.grid[0])];
                    saw_blit_since_barrier = true;
                } else if (op.op_type == QUENCH_OP_BUFFER_FILL) {
                    const QuenchBuffer* dst_buf = nullptr;
                    for (size_t b = bind_start; b < bind_end; ++b) {
                        const QuenchArgBinding& ab = bindings[b];
                        if (ab.kind == QUENCH_ARG_BUFFER_HANDLE && ab.slot == 0) {
                            dst_buf = reinterpret_cast<const QuenchBuffer*>(static_cast<uintptr_t>(ab.value));
                        }
                    }
                    if (!dst_buf) {
                        [enc endEncoding];
                        [cb endCommandBuffer];
                        set_last_error("quench_submit_program: BufferFill missing dst(slot 0) buffer handle");
                        return QUENCH_ERR_INVALID_ARG;
                    }
                    [enc fillBuffer:dst_buf->buffer
                              range:NSMakeRange(op.grid[1], op.grid[0])
                              value:static_cast<uint8_t>(op.grid[2] & 0xFFu)];
                    saw_blit_since_barrier = true;
                } else {
                    [enc endEncoding];
                    [cb endCommandBuffer];
                    set_last_error("quench_submit_program: unknown op_type");
                    return QUENCH_ERR_INVALID_ARG;
                }
            }

            [enc endEncoding];

            if (write_ts_end && cb_idx + 1 == used_cbs) {
                [cb writeTimestampIntoHeap:timestamps->heap atIndex:(ts_start_idx + 1)];
                if (resolve_buf_gpu_addr != 0) {
                    const uint64_t resolve_bytes = static_cast<uint64_t>(q->timestamp_entry_size) * 2ULL;
                    [cb resolveCounterHeap:timestamps->heap
                                 withRange:NSMakeRange(ts_start_idx, 2)
                                intoBuffer:MTL4BufferRangeMake(resolve_buf_gpu_addr, resolve_bytes)
                                 waitFence:nil
                               updateFence:nil];
                }
            }

            [cb endCommandBuffer];
        }

        // Commit each split CB individually in FIFO order on the same MTL4CommandQueue so each
        // split CB gets its own Metal submission boundary without blocking the host thread.
        MTL4CommitOptions* commit_opts = nil;
        if (on_error_cb != nullptr) {
            if (q->cached_commit_opts != nil &&
                q->cached_error_cb == on_error_cb &&
                q->cached_cb_ctx == cb_ctx) {
                commit_opts = q->cached_commit_opts;
            } else {
                MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
                [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                    @autoreleasepool {
                        if (feedback.error != nil) {
                            QuenchStatus st = map_queue_error(feedback.error);
                            const char* msg = feedback.error.localizedDescription
                                ? feedback.error.localizedDescription.UTF8String
                                : "MTL4CommitFeedback error";
                            on_error_cb(st, msg, cb_ctx);
                        }
                    }
                }];
                q->cached_commit_opts = opts;
                q->cached_error_cb = on_error_cb;
                q->cached_cb_ctx = cb_ctx;
                commit_opts = opts;
            }
        }
        for (size_t i = 0; i < used_cbs; ++i) {
            if (commit_opts != nil) {
                [q->queue commit:&commit_cbs[i] count:1 options:commit_opts];
            } else {
                [q->queue commit:&commit_cbs[i] count:1];
            }
        }

        if (fence_event != nullptr) {
            [q->queue signalEvent:fence_event->event value:signal_value];
        }

        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_submit_program(
    QuenchQueue* q,
    QuenchAllocator* frame_alloc,
    QuenchCmdBuf* const* cbs,
    size_t n_cbs,
    uint32_t ops_per_cb_split,
    QuenchPipeline* const* pipelines,
    size_t n_pipelines,
    const QuenchOpDesc* ops,
    size_t n_ops,
    const QuenchArgBinding* bindings,
    size_t n_bindings,
    QuenchCounterHeap* timestamps,
    uint32_t ts_start_idx,
    uint64_t resolve_buf_gpu_addr,
    QuenchSharedEvent* fence_event,
    uint64_t signal_value,
    QuenchCommitCallback on_error_cb,
    void* cb_ctx) {
    return quench_submit_program_segment(
        q,
        frame_alloc,
        cbs,
        n_cbs,
        ops_per_cb_split,
        pipelines,
        n_pipelines,
        ops,
        n_ops,
        bindings,
        n_bindings,
        timestamps,
        ts_start_idx,
        resolve_buf_gpu_addr,
        timestamps ? 3u : 0u,
        false,
        fence_event,
        signal_value,
        on_error_cb,
        cb_ctx);
}

// ============================================================================
// Indirect Command Buffer (ICB) Helpers
// ============================================================================

extern "C" QuenchStatus quench_icb_create(
    QuenchDevice* dev,
    uint32_t max_commands,
    uint32_t max_kernel_buffers,
    bool inherit_pipeline,
    bool inherit_buffers,
    QuenchIndirectCommandBuffer** out) {
    @autoreleasepool {
        clear_last_error();
        if (!dev || !out || max_commands == 0) {
            set_last_error("quench_icb_create: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        *out = nullptr;
        MTLIndirectCommandBufferDescriptor* desc = [[MTLIndirectCommandBufferDescriptor alloc] init];
        desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritPipelineState = inherit_pipeline ? YES : NO;
        desc.inheritBuffers = inherit_buffers ? YES : NO;
        desc.maxKernelBufferBindCount = static_cast<NSUInteger>(max_kernel_buffers);
        desc.maxKernelThreadgroupMemoryBindCount = 1;

        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLIndirectCommandBuffer> icb = [dev->device newIndirectCommandBufferWithDescriptor:desc
                                                                               maxCommandCount:max_commands
                                                                                       options:opts];
        if (icb == nil) {
            set_last_error("newIndirectCommandBufferWithDescriptor returned nil");
            return QUENCH_ERR_INTERNAL;
        }
        auto* handle = new QuenchIndirectCommandBuffer();
        handle->icb = icb;
        *out = handle;
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_icb_encode(
    QuenchIndirectCommandBuffer* icb,
    const QuenchIcbOpDesc* ops,
    size_t n_ops,
    const QuenchIcbBufferBinding* bindings,
    size_t n_bindings) {
    @autoreleasepool {
        clear_last_error();
        if (!icb || (!ops && n_ops > 0)) {
            set_last_error("quench_icb_encode: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < n_ops; ++i) {
            const QuenchIcbOpDesc& op = ops[i];
            if (op.cmd_index >= icb->icb.size) {
                set_last_error("quench_icb_encode: cmd_index out of range");
                return QUENCH_ERR_INVALID_ARG;
            }
            const size_t b_start = static_cast<size_t>(op.binding_offset);
            const size_t b_end = b_start + static_cast<size_t>(op.binding_count);
            if (op.binding_count > 0 && (!bindings || b_end > n_bindings)) {
                set_last_error("quench_icb_encode: binding range out of range");
                return QUENCH_ERR_INVALID_ARG;
            }

            id<MTLIndirectComputeCommand> cmd = [icb->icb indirectComputeCommandAtIndex:op.cmd_index];
            [cmd reset];
            if (op.pipeline != nullptr) {
                [cmd setComputePipelineState:op.pipeline->pipeline];
            }
            for (size_t b = b_start; b < b_end; ++b) {
                const QuenchIcbBufferBinding& bb = bindings[b];
                if (!bb.buffer) {
                    set_last_error("quench_icb_encode: null buffer in binding");
                    return QUENCH_ERR_INVALID_ARG;
                }
                [cmd setKernelBuffer:bb.buffer->buffer
                              offset:static_cast<NSUInteger>(bb.offset)
                             atIndex:static_cast<NSUInteger>(bb.slot)];
            }
            if (op.tg_mem_bytes > 0) {
                [cmd setThreadgroupMemoryLength:static_cast<NSUInteger>(op.tg_mem_bytes) atIndex:0];
            }
            if (op.barrier_before != QUENCH_BARRIER_NONE) {
                [cmd setBarrier];
            } else {
                [cmd clearBarrier];
            }
            [cmd concurrentDispatchThreadgroups:MTLSizeMake(op.grid[0], op.grid[1], op.grid[2])
                          threadsPerThreadgroup:MTLSizeMake(op.tg[0], op.tg[1], op.tg[2])];
        }
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_icb_optimize(
    QuenchQueue* q,
    QuenchAllocator* alloc,
    QuenchCmdBuf* cb,
    QuenchIndirectCommandBuffer* icb,
    uint32_t start,
    uint32_t count,
    QuenchSharedEvent* fence_event,
    uint64_t signal_value) {
    @autoreleasepool {
        clear_last_error();
        if (!q || !alloc || !cb || !icb || count == 0) {
            set_last_error("quench_icb_optimize: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }
        [cb->cb beginCommandBufferWithAllocator:alloc->allocator];
        id<MTL4ComputeCommandEncoder> enc = [cb->cb computeCommandEncoder];
        if (enc == nil) {
            [cb->cb endCommandBuffer];
            set_last_error("quench_icb_optimize: computeCommandEncoder returned nil");
            return QUENCH_ERR_INTERNAL;
        }
        [enc optimizeIndirectCommandBuffer:icb->icb withRange:NSMakeRange(start, count)];
        [enc endEncoding];
        [cb->cb endCommandBuffer];

        id<MTL4CommandBuffer> raw_cb = cb->cb;
        [q->queue commit:&raw_cb count:1];
        if (fence_event != nullptr) {
            [q->queue signalEvent:fence_event->event value:signal_value];
        }
        return QUENCH_OK;
    }
}

extern "C" QuenchStatus quench_icb_execute(
    QuenchQueue* q,
    QuenchAllocator* alloc,
    QuenchCmdBuf* cb,
    QuenchIndirectCommandBuffer* icb,
    uint32_t start,
    uint32_t count,
    QuenchCounterHeap* timestamps,
    uint32_t ts_start_idx,
    uint64_t resolve_buf_gpu_addr,
    QuenchSharedEvent* fence_event,
    uint64_t signal_value,
    QuenchCommitCallback on_error_cb,
    void* cb_ctx) {
    @autoreleasepool {
        clear_last_error();
        if (!q || !alloc || !cb || !icb || count == 0) {
            set_last_error("quench_icb_execute: invalid argument");
            return QUENCH_ERR_INVALID_ARG;
        }

        [cb->cb beginCommandBufferWithAllocator:alloc->allocator];
        if (timestamps) {
            [cb->cb writeTimestampIntoHeap:timestamps->heap atIndex:ts_start_idx];
        }
        id<MTL4ComputeCommandEncoder> enc = [cb->cb computeCommandEncoder];
        if (enc == nil) {
            [cb->cb endCommandBuffer];
            set_last_error("quench_icb_execute: computeCommandEncoder returned nil");
            return QUENCH_ERR_INTERNAL;
        }
        [enc executeCommandsInBuffer:icb->icb withRange:NSMakeRange(start, count)];
        [enc endEncoding];

        if (timestamps) {
            [cb->cb writeTimestampIntoHeap:timestamps->heap atIndex:(ts_start_idx + 1)];
            if (resolve_buf_gpu_addr != 0) {
                const uint64_t resolve_bytes = static_cast<uint64_t>(q->timestamp_entry_size) * 2ULL;
                [cb->cb resolveCounterHeap:timestamps->heap
                                 withRange:NSMakeRange(ts_start_idx, 2)
                                intoBuffer:MTL4BufferRangeMake(resolve_buf_gpu_addr, resolve_bytes)
                                 waitFence:nil
                               updateFence:nil];
            }
        }
        [cb->cb endCommandBuffer];

        id<MTL4CommandBuffer> raw_cb = cb->cb;
        if (on_error_cb != nullptr) {
            MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                @autoreleasepool {
                    if (feedback.error != nil) {
                        QuenchStatus st = map_queue_error(feedback.error);
                        const char* msg = feedback.error.localizedDescription
                            ? feedback.error.localizedDescription.UTF8String
                            : "MTL4CommitFeedback error";
                        on_error_cb(st, msg, cb_ctx);
                    }
                }
            }];
            [q->queue commit:&raw_cb count:1 options:opts];
        } else {
            [q->queue commit:&raw_cb count:1];
        }

        if (fence_event != nullptr) {
            [q->queue signalEvent:fence_event->event value:signal_value];
        }
        return QUENCH_OK;
    }
}

extern "C" void quench_icb_destroy(QuenchIndirectCommandBuffer* icb) {
    @autoreleasepool {
        delete icb;
    }
}
