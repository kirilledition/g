#include <xla/ffi/api/ffi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "cuda_driver.h"
#include "nvcomp_abi.h"

static_assert(XLA_FFI_API_MAJOR == 0);
static_assert(XLA_FFI_API_MINOR == 4);
static_assert(sizeof(std::size_t) == sizeof(std::uint64_t));

struct GGenotypeCudaCapability {
  std::uint32_t nvcomp_version;
  std::uint32_t nvcomp_cuda_runtime_version;
  std::int32_t cuda_driver_version;
  std::int32_t device_ordinal;
  std::int32_t compute_capability_major;
  std::int32_t compute_capability_minor;
  std::size_t nvcomp_input_alignment;
};

static_assert(sizeof(GGenotypeCudaCapability) == 32);
static_assert(std::is_standard_layout_v<GGenotypeCudaCapability>);

namespace {

using g::cuda_native::CudaContext;
using g::cuda_native::CudaDevice;
using g::cuda_native::CudaFunction;
using g::cuda_native::CudaModule;
using g::cuda_native::CudaResult;
using g::cuda_native::CudaStream;
using g::cuda_native::DynamicLibrary;
using g::genotype_cuda::abi::NvcompAlignmentRequirements;
using g::genotype_cuda::abi::NvcompDeflateDecompress;
using g::genotype_cuda::abi::NvcompDeflateDecompressOptions;
using g::genotype_cuda::abi::NvcompDeflateGetRequiredAlignments;
using g::genotype_cuda::abi::NvcompDeflateGetTemporarySize;
using g::genotype_cuda::abi::NvcompGetProperties;
using g::genotype_cuda::abi::NvcompGetStatusString;
using g::genotype_cuda::abi::NvcompProperties;
using g::genotype_cuda::abi::NvcompStatus;
using xla::ffi::BufferR1;
using xla::ffi::BufferR2;
using xla::ffi::DataType;
using xla::ffi::Error;
using xla::ffi::ErrorCode;
using xla::ffi::ResultBufferR1;
using xla::ffi::ResultBufferR3;

constexpr char kDescriptorKernelName[] = "build_nvcomp_descriptors";
constexpr char kFinalizeKernelName[] = "finalize_packed8";
constexpr char kFinalizeMomentsKernelName[] = "finalize_packed8_moments";
constexpr char kFinalizeSourceKernelName[] = "finalize_packed8_source";
constexpr char kFinalizePhysicalKernelName[] = "finalize_physical_moments";
constexpr char kValidateLogicalKernelName[] = "validate_logical_rows";
constexpr std::size_t kScheduledBatchSize = 16'384;
constexpr std::size_t kPhysicalMomentRows = 13'312;
constexpr std::int32_t kMinimumCudaDriverVersion = 12020;
constexpr std::int32_t kMinimumComputeCapabilityMajor = 7;
constexpr unsigned int kKernelBlockSize = 256;
constexpr std::size_t kOutputSlotAlignment = 128;
constexpr std::size_t kOutputSlotGuardBytes = 32;
// For a row of n bytes, the unreduced Adler B numerator is bounded by
// n + 255*n*(n+1)/2. This sample limit keeps that expression within uint64_t
// for n = 3*source_sample_count + 10 while exceeding practical BGEN sizes.
constexpr std::size_t kMaximumExactAdlerSourceSampleCount = 126'789'562;
static_assert(kKernelBlockSize == 256);

constexpr char kPacked8KernelPtx[] =
#include "packed8_kernel_ptx.inc"
    ;

enum class InitializationStatus : std::int32_t {
  kSuccess = 0,
  kCudaDriverUnavailable = 1,
  kNvcompLibraryUnavailable = 2,
  kRequiredSymbolUnavailable = 3,
  kNvcompVersionUnsupported = 4,
  kCudaDriverFailure = 5,
  kCudaDriverTooOld = 6,
  kCudaDeviceUnavailable = 7,
  kComputeCapabilityUnsupported = 8,
  kNvcompInputAlignmentUnsupported = 9,
  kInternal = 10,
};

class InitializationFailure final : public std::runtime_error {
 public:
  InitializationFailure(InitializationStatus status, const std::string& detail)
      : std::runtime_error(detail), status_(status) {}

  [[nodiscard]] InitializationStatus status() const noexcept { return status_; }

 private:
  InitializationStatus status_;
};

class HandlerFailure final : public std::runtime_error {
 public:
  HandlerFailure(ErrorCode code, const std::string& detail) : std::runtime_error(detail), code_(code) {}

  [[nodiscard]] ErrorCode code() const noexcept { return code_; }

 private:
  ErrorCode code_;
};

[[noreturn]] void fail_initialization(InitializationStatus status, const std::string& detail) {
  throw InitializationFailure(status, detail);
}

[[noreturn]] void fail_handler(ErrorCode code, const std::string& detail) { throw HandlerFailure(code, detail); }

[[noreturn]] void fail_runtime(const std::string& detail) { fail_handler(ErrorCode::kInternal, detail); }

struct CudaErrorFactory {
  static InitializationFailure initialization_failure(InitializationStatus status, const std::string& detail) {
    return InitializationFailure(status, detail);
  }

  static InitializationFailure initialization_failure(g::cuda_native::CudaInitializationFailureKind failure_kind,
                                                      const std::string& detail) {
    InitializationStatus status = InitializationStatus::kInternal;
    switch (failure_kind) {
      case g::cuda_native::CudaInitializationFailureKind::kCudaDriverUnavailable:
        status = InitializationStatus::kCudaDriverUnavailable;
        break;
      case g::cuda_native::CudaInitializationFailureKind::kRequiredSymbolUnavailable:
        status = InitializationStatus::kRequiredSymbolUnavailable;
        break;
      case g::cuda_native::CudaInitializationFailureKind::kCudaDriverFailure:
        status = InitializationStatus::kCudaDriverFailure;
        break;
      case g::cuda_native::CudaInitializationFailureKind::kCudaDeviceUnavailable:
        status = InitializationStatus::kCudaDeviceUnavailable;
        break;
    }
    return InitializationFailure(status, detail);
  }

  static HandlerFailure runtime_failure(g::cuda_native::CudaRuntimeFailureKind failure_kind,
                                        const std::string& detail) {
    const ErrorCode code = failure_kind == g::cuda_native::CudaRuntimeFailureKind::kFailedPrecondition
                               ? ErrorCode::kFailedPrecondition
                               : ErrorCode::kInternal;
    return HandlerFailure(code, detail);
  }
};

using CudaDriverApi = g::cuda_native::CudaDriverApi<CudaErrorFactory>;

[[nodiscard]] constexpr bool is_power_of_two(std::size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

// Keep consecutive nvCOMP output buffers in separate aligned slots.
// Padding is private to the slab and never contributes to the row capacity.
[[nodiscard]] constexpr std::size_t output_slot_stride(std::size_t row_bytes) noexcept {
  return (row_bytes + kOutputSlotGuardBytes + kOutputSlotAlignment - 1) & ~(kOutputSlotAlignment - 1);
}

static_assert(is_power_of_two(kOutputSlotAlignment));
static_assert(output_slot_stride(96) == 128);
static_assert(output_slot_stride(97) == 256);
static_assert(output_slot_stride(3 * 2'504 + 10) == 7'680);

class NvcompApi {
 public:
  NvcompApi()
      : library_(
            g::cuda_native::open_dynamic_library<CudaErrorFactory>("libnvcomp.so.6",
                                                                   InitializationStatus::kNvcompLibraryUnavailable)),
        get_properties_(g::cuda_native::load_dynamic_library_symbol<NvcompGetProperties, CudaErrorFactory>(
            library_.get(),
            "nvCOMP",
            "nvcompGetProperties",
            InitializationStatus::kRequiredSymbolUnavailable)),
        get_status_string_(g::cuda_native::load_dynamic_library_symbol<NvcompGetStatusString, CudaErrorFactory>(
            library_.get(),
            "nvCOMP",
            "nvcompGetStatusString",
            InitializationStatus::kRequiredSymbolUnavailable)),
        get_required_alignments_(
            g::cuda_native::load_dynamic_library_symbol<NvcompDeflateGetRequiredAlignments, CudaErrorFactory>(
                library_.get(),
                "nvCOMP",
                "nvcompBatchedDeflateDecompressGetRequiredAlignments",
                InitializationStatus::kRequiredSymbolUnavailable)),
        get_temporary_size_(
            g::cuda_native::load_dynamic_library_symbol<NvcompDeflateGetTemporarySize, CudaErrorFactory>(
                library_.get(),
                "nvCOMP",
                "nvcompBatchedDeflateDecompressGetTempSize",
                InitializationStatus::kRequiredSymbolUnavailable)),
        decompress_(g::cuda_native::load_dynamic_library_symbol<NvcompDeflateDecompress, CudaErrorFactory>(
            library_.get(),
            "nvCOMP",
            "nvcompBatchedDeflateDecompressAsync",
            InitializationStatus::kRequiredSymbolUnavailable)) {
    const NvcompStatus properties_status = get_properties_(&properties_);
    if (properties_status != g::genotype_cuda::abi::kNvcompSuccess) {
      fail_initialization(InitializationStatus::kInternal,
                          "query nvCOMP properties failed with status " + std::to_string(properties_status));
    }
    options_.backend = g::genotype_cuda::abi::kNvcompCudaBackend;
    const NvcompStatus alignment_status = get_required_alignments_(options_, &alignments_);
    if (alignment_status != g::genotype_cuda::abi::kNvcompSuccess) {
      fail_initialization(InitializationStatus::kInternal,
                          "query nvCOMP DEFLATE alignments failed with status " + std::to_string(alignment_status));
    }
    if (!is_power_of_two(alignments_.input) || !is_power_of_two(alignments_.output) ||
        !is_power_of_two(alignments_.temporary)) {
      fail_initialization(InitializationStatus::kInternal,
                          "nvCOMP returned a buffer alignment that is not a nonzero power of two");
    }
  }

  NvcompApi(const NvcompApi&) = delete;
  NvcompApi& operator=(const NvcompApi&) = delete;

  [[nodiscard]] const NvcompProperties& properties() const noexcept { return properties_; }
  [[nodiscard]] const NvcompAlignmentRequirements& alignments() const noexcept { return alignments_; }

  [[nodiscard]] std::size_t temporary_size(std::size_t chunk_count,
                                           std::size_t row_bytes,
                                           std::size_t total_output_bytes,
                                           CudaStream stream) const {
    std::size_t temporary_bytes = 0;
    check(get_temporary_size_(chunk_count, row_bytes, options_, &temporary_bytes, total_output_bytes, stream),
          "query nvCOMP DEFLATE temporary size");
    return temporary_bytes;
  }

  void decompress(const void* const* input_pointers,
                  const std::size_t* input_sizes,
                  const std::size_t* output_capacities,
                  std::size_t* actual_sizes,
                  std::size_t chunk_count,
                  void* temporary,
                  std::size_t temporary_bytes,
                  void* const* output_pointers,
                  NvcompStatus* statuses,
                  CudaStream stream) const {
    check(decompress_(input_pointers,
                      input_sizes,
                      output_capacities,
                      actual_sizes,
                      chunk_count,
                      temporary,
                      temporary_bytes,
                      output_pointers,
                      options_,
                      statuses,
                      stream),
          "launch nvCOMP DEFLATE decompression");
  }

 private:
  void check(NvcompStatus status, std::string_view operation) const {
    if (status == g::genotype_cuda::abi::kNvcompSuccess) {
      return;
    }
    const char* status_string = get_status_string_(status);
    const std::string detail = status_string == nullptr ? std::to_string(status) : status_string;
    fail_runtime(std::string(operation) + ": " + detail);
  }

  DynamicLibrary library_;
  NvcompGetProperties get_properties_;
  NvcompGetStatusString get_status_string_;
  NvcompDeflateGetRequiredAlignments get_required_alignments_;
  NvcompDeflateGetTemporarySize get_temporary_size_;
  NvcompDeflateDecompress decompress_;
  NvcompProperties properties_{};
  NvcompDeflateDecompressOptions options_{};
  NvcompAlignmentRequirements alignments_{};
};

struct MomentBuffers {
  ResultBufferR1<DataType::U64> dosage_sums;
  ResultBufferR1<DataType::U64> dosage_square_sums;
};

struct SparseCountBuffers {
  ResultBufferR1<DataType::U32> zero_counts;
  ResultBufferR1<DataType::U32> homozygous_alternate_counts;
};

struct PhysicalValidationBuffers {
  std::uint32_t* statuses;
  std::uint32_t* observed_checksums;
};

using CudaDevicePointer = unsigned long long;
using CudaMemAlloc = CudaResult (*)(CudaDevicePointer*, std::size_t);
using CudaMemFree = CudaResult (*)(CudaDevicePointer);
using CudaMemAllocAsync = CudaResult (*)(CudaDevicePointer*, std::size_t, CudaStream);
using CudaMemFreeAsync = CudaResult (*)(CudaDevicePointer, CudaStream);
static_assert(sizeof(CudaDevicePointer) == sizeof(void*));

// Linux CUDA Driver ABI for CUmemPoolProps_v1. The final 64 bytes
// (maxSize, usage and reserved in recent headers) stay zero on every driver.
struct CudaMemoryPoolProperties {
  std::uint32_t allocation_type = 1;  // CU_MEM_ALLOCATION_TYPE_PINNED
  std::uint32_t handle_types = 0;     // CU_MEM_HANDLE_TYPE_NONE
  std::uint32_t location_type = 1;    // CU_MEM_LOCATION_TYPE_DEVICE
  CudaDevice device;
  void* security_attributes = nullptr;
  std::array<std::uint8_t, 64> reserved{};
};

static_assert(std::is_standard_layout_v<CudaMemoryPoolProperties>);
static_assert(sizeof(CudaMemoryPoolProperties) == 88);
static_assert(offsetof(CudaMemoryPoolProperties, device) == 12);
static_assert(offsetof(CudaMemoryPoolProperties, reserved) == 24);

struct CudaMemoryPoolOpaque;
using CudaMemoryPool = CudaMemoryPoolOpaque*;
using CudaMemPoolCreate = CudaResult (*)(CudaMemoryPool*, const CudaMemoryPoolProperties*);
using CudaMemPoolDestroy = CudaResult (*)(CudaMemoryPool);
using CudaMemPoolSetAttribute = CudaResult (*)(CudaMemoryPool, std::uint32_t, void*);
using CudaMemAllocFromPoolAsync = CudaResult (*)(CudaDevicePointer*, std::size_t, CudaMemoryPool, CudaStream);
constexpr std::uint32_t kReleaseThresholdAttribute = 4;  // CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
constexpr CudaResult kCudaNotPermitted = 800;
constexpr CudaResult kCudaNotSupported = 801;

void check_memory_status(CudaResult status, std::string_view operation) {
  if (status != g::cuda_native::kCudaSuccess) {
    fail_runtime(std::string(operation) + " failed with CUDA driver status " + std::to_string(status));
  }
}

// One per cached CUDA context. The active device can differ between XLA threads.
class StreamMemoryApi {
 public:
  StreamMemoryApi() {
    constexpr g::cuda_native::CudaDeviceAttribute memory_pools_supported = 115;
    const auto current_device = load<g::cuda_native::CudaContextGetDevice>("cuCtxGetDevice");
    const auto device_attribute = load<g::cuda_native::CudaDeviceGetAttribute>("cuDeviceGetAttribute");
    CudaDevice device = 0;
    std::int32_t supported = 0;
    check_memory_status(current_device(&device), "cuCtxGetDevice");
    check_memory_status(device_attribute(&supported, memory_pools_supported, device), "cuDeviceGetAttribute");
    if (supported == 0) {
      // On devices without memory pools, cuMemFree waits for outstanding use.
      allocate_ = load<CudaMemAlloc>("cuMemAlloc_v2");
      release_ = load<CudaMemFree>("cuMemFree_v2");
      return;
    }

    release_async_ = load<CudaMemFreeAsync>("cuMemFreeAsync");
    const auto create_pool = load<CudaMemPoolCreate>("cuMemPoolCreate");
    const auto destroy_pool = load<CudaMemPoolDestroy>("cuMemPoolDestroy");
    const auto set_attribute = load<CudaMemPoolSetAttribute>("cuMemPoolSetAttribute");
    const CudaMemoryPoolProperties properties{.device = device};
    CudaMemoryPool pool = nullptr;
    const CudaResult status = create_pool(&pool, &properties);
    if (status == kCudaNotPermitted || status == kCudaNotSupported) {
      // Keep the original allocator when private pools are unavailable.
      allocate_async_ = load<CudaMemAllocAsync>("cuMemAllocAsync");
      return;
    }
    check_memory_status(status, "cuMemPoolCreate");
    if (pool == nullptr) {
      fail_runtime("CUDA returned a null packed8 workspace pool");
    }
    workspace_pool_ = {pool, destroy_pool};
    // Retain free backing pages across stream synchronizations. Larger
    // workspaces may still grow this private pool beyond the threshold.
    std::uint64_t retained_bytes = 192ULL * 1024 * 1024;
    check_memory_status(set_attribute(pool, kReleaseThresholdAttribute, &retained_bytes), "cuMemPoolSetAttribute");
    allocate_from_pool_ = load<CudaMemAllocFromPoolAsync>("cuMemAllocFromPoolAsync");
  }

  [[nodiscard]] CudaDevicePointer allocate(std::size_t byte_count, CudaStream stream) const {
    CudaDevicePointer address = 0;
    if (workspace_pool_) {
      check_memory_status(allocate_from_pool_(&address, byte_count, workspace_pool_.get(), stream),
                          "cuMemAllocFromPoolAsync");
    } else if (allocate_async_ != nullptr) {
      check_memory_status(allocate_async_(&address, byte_count, stream), "cuMemAllocAsync");
    } else {
      check_memory_status(allocate_(&address, byte_count), "cuMemAlloc");
    }
    if (address == 0) {
      fail_runtime("CUDA returned a null packed8 workspace");
    }
    return address;
  }

  [[nodiscard]] CudaResult release(CudaDevicePointer address, CudaStream stream) const noexcept {
    return release_async_ != nullptr ? release_async_(address, stream) : release_(address);
  }

 private:
  template <typename Function>
  Function load(const char* name) const {
    return g::cuda_native::load_dynamic_library_symbol<Function, CudaErrorFactory>(
        library_.get(),
        "CUDA driver",
        name,
        InitializationStatus::kRequiredSymbolUnavailable);
  }

  DynamicLibrary library_ =
      g::cuda_native::open_dynamic_library<CudaErrorFactory>("libcuda.so.1",
                                                             InitializationStatus::kCudaDriverUnavailable);
  // Destroy the private pool before unloading the driver, including on
  // construction failure. CUDA defers reclamation until pending frees finish.
  std::unique_ptr<CudaMemoryPoolOpaque, CudaMemPoolDestroy> workspace_pool_{nullptr, nullptr};
  CudaMemAllocFromPoolAsync allocate_from_pool_ = nullptr;
  CudaMemAllocAsync allocate_async_ = nullptr;
  CudaMemFreeAsync release_async_ = nullptr;
  CudaMemAlloc allocate_ = nullptr;
  CudaMemFree release_ = nullptr;
};

// One slot is owned exclusively by the producer, the upload worker or the
// DLPack consumer. Rust recycles it only after the last consumer releases it.
// Load optional upload symbols independently of the ordinary decoder path.
class Packed8Upload {
 public:
  explicit Packed8Upload(std::size_t capacity) : capacity_(capacity) {}
  Packed8Upload(const Packed8Upload&) = delete;
  Packed8Upload& operator=(const Packed8Upload&) = delete;

  ~Packed8Upload() noexcept {
    if (context_ == nullptr) {
      return;
    }
    // Cancellation can bypass finish(). If the driver cannot confirm the
    // copy has stopped, leave the affected buffers to process teardown.
    static_cast<void>(with_context([this]() noexcept {
      if (pending_ && synchronize_(stream_) != 0) {
        return kDriverError;
      }
      if (stream_ != nullptr) {
        static_cast<void>(destroy_stream_(stream_));
      }
      if (device_data_ != 0) {
        static_cast<void>(free_device_(device_data_));
      }
      if (host_ != nullptr) {
        static_cast<void>(free_host_(host_));
      }
      return g::cuda_native::kCudaSuccess;
    }));
    static_cast<void>(release_(device_));
  }

  CudaResult initialize(std::int32_t ordinal) noexcept {
    CudaResult status = get_device_(&device_, ordinal);
    if (status != 0) {
      return status;
    }
    status = retain_(&context_, device_);
    if (status != 0) {
      context_ = nullptr;
      return status;
    }
    return with_context([this]() noexcept {
      constexpr unsigned int nonblocking = 1;
      CudaResult result = create_stream_(&stream_, nonblocking);
      if (result == 0) {
        result = allocate_host_(&host_, capacity_);
      }
      if (result == 0) {
        result = allocate_device_(&device_data_, capacity_);
      }
      return result;
    });
  }

  CudaResult start(const std::uint8_t* source, std::size_t size) noexcept {
    if (pending_ || source == nullptr || size == 0 || size > capacity_) {
      return kInvalidValue;
    }
    std::memcpy(host_, source, size);
    return with_context([this, size]() noexcept {
      pending_ = true;
      return copy_(device_data_, host_, size, stream_);
    });
  }

  CudaResult finish(void** output) noexcept {
    if (!pending_) {
      return kInvalidValue;
    }
    const CudaResult status = with_context([this]() noexcept { return synchronize_(stream_); });
    if (status == 0) {
      pending_ = false;
      *output = std::bit_cast<void*>(device_data_);
    }
    return status;
  }

  static constexpr CudaResult kInvalidValue = 1;
  static constexpr CudaResult kDriverError = 999;

 private:
  // Submission and completion run on different host threads. Push/pop
  // preserves even an unrelated context that was current on entry.
  template <typename Operation>
  CudaResult with_context(Operation operation) const noexcept {
    const CudaResult pushed = push_(context_);
    if (pushed != 0) {
      return pushed;
    }
    const CudaResult status = operation();
    CudaContext previous = nullptr;
    const CudaResult popped = pop_(&previous);
    // A damaged context stack makes fallback unsafe even after allocation failure.
    if (popped != 0 || previous != context_) {
      return kDriverError;
    }
    return status;
  }

  template <typename Function>
  Function load(const char* name) const {
    return g::cuda_native::load_dynamic_library_symbol<Function, CudaErrorFactory>(
        library_.get(),
        "CUDA driver",
        name,
        InitializationStatus::kRequiredSymbolUnavailable);
  }

  DynamicLibrary library_ =
      g::cuda_native::open_dynamic_library<CudaErrorFactory>("libcuda.so.1",
                                                             InitializationStatus::kCudaDriverUnavailable);
  g::cuda_native::CudaDeviceGet get_device_ = load<g::cuda_native::CudaDeviceGet>("cuDeviceGet");
  using Retain = CudaResult (*)(CudaContext*, CudaDevice);
  using Release = CudaResult (*)(CudaDevice);
  using Push = CudaResult (*)(CudaContext);
  using Pop = CudaResult (*)(CudaContext*);
  using CreateStream = CudaResult (*)(CudaStream*, unsigned int);
  using StreamOperation = CudaResult (*)(CudaStream);
  using AllocateHost = CudaResult (*)(void**, std::size_t);
  using FreeHost = CudaResult (*)(void*);
  using Copy = CudaResult (*)(CudaDevicePointer, const void*, std::size_t, CudaStream);
  Retain retain_ = load<Retain>("cuDevicePrimaryCtxRetain");
  Release release_ = load<Release>("cuDevicePrimaryCtxRelease_v2");
  Push push_ = load<Push>("cuCtxPushCurrent_v2");
  Pop pop_ = load<Pop>("cuCtxPopCurrent_v2");
  CreateStream create_stream_ = load<CreateStream>("cuStreamCreate");
  StreamOperation destroy_stream_ = load<StreamOperation>("cuStreamDestroy_v2");
  StreamOperation synchronize_ = load<StreamOperation>("cuStreamSynchronize");
  CudaMemAlloc allocate_device_ = load<CudaMemAlloc>("cuMemAlloc_v2");
  CudaMemFree free_device_ = load<CudaMemFree>("cuMemFree_v2");
  AllocateHost allocate_host_ = load<AllocateHost>("cuMemAllocHost_v2");
  FreeHost free_host_ = load<FreeHost>("cuMemFreeHost");
  Copy copy_ = load<Copy>("cuMemcpyHtoDAsync_v2");

  std::size_t capacity_;
  CudaDevice device_ = 0;
  CudaContext context_ = nullptr;
  CudaStream stream_ = nullptr;
  void* host_ = nullptr;
  CudaDevicePointer device_data_ = 0;
  bool pending_ = false;
};

class StreamWorkspace {
 public:
  StreamWorkspace(const StreamMemoryApi& memory, std::size_t byte_count, CudaStream stream)
      : memory_(memory), stream_(stream), address_(memory.allocate(byte_count, stream)) {}

  StreamWorkspace(const StreamWorkspace&) = delete;
  StreamWorkspace& operator=(const StreamWorkspace&) = delete;

  ~StreamWorkspace() noexcept {
    if (address_ != 0) {
      static_cast<void>(memory_.release(address_, stream_));
    }
  }

  [[nodiscard]] void* data() const noexcept { return std::bit_cast<void*>(address_); }

  void release() {
    // A driver error may be asynchronous. Never enqueue a second free on unwind.
    check_memory_status(memory_.release(std::exchange(address_, 0), stream_), "release packed8 workspace");
  }

 private:
  const StreamMemoryApi& memory_;
  CudaStream stream_;
  CudaDevicePointer address_;
};

class Packed8Kernels {
 public:
  explicit Packed8Kernels(const CudaDriverApi& driver) : driver_(driver) {
    module_ = driver_.load_module(kPacked8KernelPtx, "load packed8 compute_70 PTX");
    descriptor_function_ = driver_.get_function(module_, kDescriptorKernelName);
    finalize_function_ = driver_.get_function(module_, kFinalizeKernelName);
    finalize_moments_function_ = driver_.get_function(module_, kFinalizeMomentsKernelName);
    finalize_physical_function_ = driver_.get_function(module_, kFinalizePhysicalKernelName);
    validate_logical_function_ = driver_.get_function(module_, kValidateLogicalKernelName);
    finalize_source_function_ = driver_.get_function(module_, kFinalizeSourceKernelName);
  }

  Packed8Kernels(const Packed8Kernels&) = delete;
  Packed8Kernels& operator=(const Packed8Kernels&) = delete;

  [[nodiscard]] const StreamMemoryApi& memory() const noexcept { return memory_; }

  void launch_descriptors(const std::uint8_t* compressed_slab,
                          std::size_t compressed_slab_bytes,
                          const std::uint32_t* compressed_metadata,
                          std::uint32_t metadata_width,
                          std::size_t input_alignment,
                          std::uint8_t* fallback_input,
                          std::uint8_t* output_slab,
                          std::size_t row_bytes,
                          std::size_t output_stride,
                          const void** input_pointers,
                          std::size_t* input_sizes,
                          void** output_pointers,
                          std::size_t* output_capacities,
                          std::uint32_t* descriptor_statuses,
                          std::size_t chunk_count,
                          CudaStream stream) const {
    const std::size_t grid_size = (chunk_count + kKernelBlockSize - 1) / kKernelBlockSize;
    if (grid_size > std::numeric_limits<unsigned int>::max()) {
      fail_runtime("descriptor kernel grid exceeds uint32");
    }
    std::uint64_t compressed_slab_bytes_argument = compressed_slab_bytes;
    std::uint64_t input_alignment_argument = input_alignment;
    std::uint64_t output_stride_argument = output_stride;
    std::uint64_t row_bytes_argument = row_bytes;
    std::uint64_t chunk_count_argument = chunk_count;
    void* arguments[] = {
        &compressed_slab,
        &compressed_slab_bytes_argument,
        &compressed_metadata,
        &metadata_width,
        &input_alignment_argument,
        &fallback_input,
        &output_slab,
        &row_bytes_argument,
        &output_stride_argument,
        &input_pointers,
        &input_sizes,
        &output_pointers,
        &output_capacities,
        &descriptor_statuses,
        &chunk_count_argument,
    };
    driver_.launch_kernel(descriptor_function_,
                          static_cast<unsigned int>(grid_size),
                          kKernelBlockSize,
                          stream,
                          arguments,
                          "launch descriptor kernel");
  }

  void launch_finalize(const std::uint8_t* decompressed_slab,
                       const std::size_t* actual_sizes,
                       const NvcompStatus* nvcomp_statuses,
                       const std::uint32_t* compressed_metadata,
                       std::uint32_t metadata_width,
                       const std::uint32_t* descriptor_statuses,
                       const std::uint32_t* selected_sample_indices,
                       std::int64_t selection_start,
                       std::size_t logical_variant_count,
                       std::size_t compute_variant_count,
                       std::size_t source_sample_count,
                       std::size_t selected_sample_count,
                       std::size_t row_bytes,
                       std::size_t output_stride,
                       std::uint8_t* probabilities,
                       std::optional<MomentBuffers> moments,
                       std::optional<SparseCountBuffers> sparse_counts,
                       std::uint32_t* statuses,
                       std::optional<PhysicalValidationBuffers> physical_validation,
                       CudaStream stream) const {
    if (compute_variant_count > std::numeric_limits<unsigned int>::max()) {
      fail_runtime("packed8 finalize kernel grid exceeds uint32");
    }
    std::uint64_t logical_variant_count_argument = logical_variant_count;
    std::uint64_t compute_variant_count_argument = compute_variant_count;
    std::uint64_t source_sample_count_argument = source_sample_count;
    std::uint64_t selected_sample_count_argument = selected_sample_count;
    std::uint64_t output_stride_argument = output_stride;
    std::uint64_t row_bytes_argument = row_bytes;
    // The physical kernel uses the otherwise absent zero-count slot for
    // observed checksums. It reports one status per physical row.
    auto* raw_dosage_sums = moments ? moments->dosage_sums->typed_data() : nullptr;
    auto* raw_dosage_square_sums = moments ? moments->dosage_square_sums->typed_data() : nullptr;
    auto* counts_or_checksums = sparse_counts ? sparse_counts->zero_counts->typed_data() : nullptr;
    auto* row_statuses = statuses;
    auto* homozygous_alternate_counts =
        sparse_counts ? sparse_counts->homozygous_alternate_counts->typed_data() : nullptr;
    CudaFunction finalizer = finalize_source_function_;
    if (physical_validation) {
      finalizer = finalize_physical_function_;
      counts_or_checksums = physical_validation->observed_checksums;
      row_statuses = physical_validation->statuses;
    } else if (moments) {
      finalizer = sparse_counts ? finalize_function_ : finalize_moments_function_;
    }
    void* arguments[] = {
        &decompressed_slab,
        &actual_sizes,
        &nvcomp_statuses,
        &compressed_metadata,
        &metadata_width,
        &descriptor_statuses,
        &selected_sample_indices,
        &selection_start,
        &logical_variant_count_argument,
        &compute_variant_count_argument,
        &source_sample_count_argument,
        &selected_sample_count_argument,
        &row_bytes_argument,
        &output_stride_argument,
        &probabilities,
        &raw_dosage_sums,
        &raw_dosage_square_sums,
        &counts_or_checksums,
        &homozygous_alternate_counts,
        &row_statuses,
    };
    driver_.launch_kernel(finalizer,
                          static_cast<unsigned int>(compute_variant_count),
                          kKernelBlockSize,
                          stream,
                          arguments,
                          "launch packed8 finalize kernel");
    // Repeated logical rows share a physical result but retain their own Adler-32.
    if (physical_validation) {
      auto logical_count = static_cast<std::uint32_t>(logical_variant_count);
      auto physical_count = static_cast<std::uint32_t>(compute_variant_count);
      void* validation_arguments[] = {&compressed_metadata,
                                      &logical_count,
                                      &physical_count,
                                      &physical_validation->observed_checksums,
                                      &physical_validation->statuses,
                                      &statuses};
      driver_.launch_kernel(validate_logical_function_,
                            (logical_count + kKernelBlockSize - 1) / kKernelBlockSize,
                            kKernelBlockSize,
                            stream,
                            validation_arguments,
                            "check logical packed8 row statuses");
    }
  }

 private:
  const CudaDriverApi& driver_;
  StreamMemoryApi memory_;
  CudaModule module_ = nullptr;
  CudaFunction descriptor_function_ = nullptr;
  CudaFunction finalize_function_ = nullptr;
  CudaFunction finalize_moments_function_ = nullptr;
  CudaFunction finalize_source_function_ = nullptr;
  CudaFunction finalize_physical_function_ = nullptr;
  CudaFunction validate_logical_function_ = nullptr;
};

class Packed8KernelCache {
 public:
  explicit Packed8KernelCache(const CudaDriverApi& driver) : driver_(driver) {}

  [[nodiscard]] const Packed8Kernels& for_current_context() {
    // JAX keeps CUDA contexts alive for the process lifetime. Holding modules by
    // context avoids repeated PTX loads; context destruction or handle reuse is
    // outside this handler's supported lifecycle.
    const CudaContext context = driver_.current_context();
    struct ThreadCache {
      const Packed8KernelCache* owner = nullptr;
      CudaContext context = nullptr;
      const Packed8Kernels* kernels = nullptr;
    };
    thread_local ThreadCache thread_cache;
    if (thread_cache.owner == this && thread_cache.context == context && thread_cache.kernels != nullptr) {
      return *thread_cache.kernels;
    }

    std::scoped_lock lock(mutex_);
    auto iterator = kernels_.find(context);
    if (iterator == kernels_.end()) {
      driver_.validate_current_context_device(kMinimumComputeCapabilityMajor,
                                              "packed8 nvCOMP FFI requires 7.0 or newer");
      iterator = kernels_.emplace(context, std::make_unique<Packed8Kernels>(driver_)).first;
    }
    thread_cache = ThreadCache{this, context, iterator->second.get()};
    return *thread_cache.kernels;
  }

 private:
  const CudaDriverApi& driver_;
  std::mutex mutex_;
  std::unordered_map<CudaContext, std::unique_ptr<Packed8Kernels>> kernels_;
};

class RuntimeState {
 public:
  RuntimeState() : driver_(g::cuda_native::CudaModuleUnloadPolicy::kNotRequired), kernels_(driver_) {}

  RuntimeState(const RuntimeState&) = delete;
  RuntimeState& operator=(const RuntimeState&) = delete;

  void validate(std::int32_t device_ordinal, std::size_t member_alignment, GGenotypeCudaCapability& capability) const {
    const NvcompProperties& properties = nvcomp_.properties();
    const NvcompAlignmentRequirements& alignments = nvcomp_.alignments();
    capability.nvcomp_version = properties.version;
    capability.nvcomp_cuda_runtime_version = properties.cuda_runtime_version;
    capability.cuda_driver_version = driver_.driver_version();
    capability.device_ordinal = device_ordinal;
    capability.nvcomp_input_alignment = alignments.input;

    if (properties.version < g::genotype_cuda::abi::kMinimumNvcompVersion ||
        properties.version >= g::genotype_cuda::abi::kMaximumNvcompVersion) {
      fail_initialization(InitializationStatus::kNvcompVersionUnsupported,
                          "expected 6.1 <= nvCOMP < 7, observed encoded version " + std::to_string(properties.version));
    }
    if (capability.cuda_driver_version < kMinimumCudaDriverVersion) {
      fail_initialization(InitializationStatus::kCudaDriverTooOld,
                          "embedded PTX ISA 8.2 requires CUDA driver API version 12020 or newer");
    }
    if (!is_power_of_two(member_alignment)) {
      fail_initialization(InitializationStatus::kInternal,
                          "Rust DEFLATE member alignment must be a nonzero power of two");
    }
    if (member_alignment % alignments.input != 0) {
      fail_initialization(InitializationStatus::kNvcompInputAlignmentUnsupported,
                          "configured " + std::to_string(member_alignment) +
                              "-byte DEFLATE member alignment does not cover runtime nvCOMP input alignment " +
                              std::to_string(alignments.input));
    }

    driver_.inspect_device(device_ordinal, capability);
    if (capability.compute_capability_major < kMinimumComputeCapabilityMajor) {
      fail_initialization(InitializationStatus::kComputeCapabilityUnsupported,
                          "nvCOMP DEFLATE requires compute capability 7.0 or newer");
    }
  }

  [[nodiscard]] const NvcompApi& nvcomp() const noexcept { return nvcomp_; }

  [[nodiscard]] const Packed8Kernels& kernels() { return kernels_.for_current_context(); }

 private:
  CudaDriverApi driver_;
  NvcompApi nvcomp_;
  Packed8KernelCache kernels_;
};

RuntimeState& runtime_state() {
  static RuntimeState state;
  return state;
}

class WorkspaceLayout {
 public:
  template <typename Value>
  std::size_t append_array(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(Value)) {
      fail_runtime("packed8 workspace array size overflows size_t");
    }
    return append_bytes(count * sizeof(Value), alignof(Value));
  }

  std::size_t append_bytes(std::size_t byte_count, std::size_t alignment) {
    if (!is_power_of_two(alignment)) {
      fail_runtime("packed8 workspace alignment must be a nonzero power of two");
    }
    const std::size_t remainder = byte_count_ % alignment;
    const std::size_t padding = remainder == 0 ? 0 : alignment - remainder;
    if (padding > std::numeric_limits<std::size_t>::max() - byte_count_) {
      fail_runtime("packed8 workspace alignment overflows size_t");
    }
    const std::size_t offset = byte_count_ + padding;
    if (byte_count > std::numeric_limits<std::size_t>::max() - offset) {
      fail_runtime("packed8 workspace size overflows size_t");
    }
    byte_count_ = offset + byte_count;
    alignment_ = std::max(alignment_, alignment);
    return offset;
  }

  [[nodiscard]] std::size_t byte_count() const noexcept { return byte_count_; }
  [[nodiscard]] std::size_t alignment() const noexcept { return alignment_; }

 private:
  std::size_t byte_count_ = 0;
  std::size_t alignment_ = 1;
};

template <DataType data_type>
bool is_result_vector(ResultBufferR1<data_type>& result, std::size_t expected_count) {
  const auto dimensions = result->dimensions();
  return dimensions.size() == 1 && dimensions[0] >= 0 && static_cast<std::uint64_t>(dimensions[0]) == expected_count;
}

Error decode_packed8_members(BufferR1<DataType::U8> compressed_slab,
                             BufferR2<DataType::U32> compressed_metadata,
                             const std::uint32_t* selected_sample_indices,
                             std::size_t selected_index_count,
                             ResultBufferR3<DataType::U8> probabilities,
                             std::optional<MomentBuffers> moments,
                             std::optional<SparseCountBuffers> sparse_counts,
                             ResultBufferR1<DataType::U32> statuses,
                             std::int64_t source_sample_count_attribute,
                             std::int64_t selection_start,
                             CudaStream stream) {
  try {
    const auto metadata_dimensions = compressed_metadata.dimensions();
    if (metadata_dimensions.size() != 2 || metadata_dimensions[0] <= 0 ||
        (metadata_dimensions[1] != 3 && metadata_dimensions[1] != 4)) {
      return Error::InvalidArgument(
          "compressed metadata must have shape [logical_variants, 3] or [logical_variants, 4]");
    }
    const std::size_t logical_variant_count = static_cast<std::size_t>(metadata_dimensions[0]);
    const auto metadata_width = static_cast<std::uint32_t>(metadata_dimensions[1]);
    if (source_sample_count_attribute <= 0) {
      return Error::InvalidArgument("source_sample_count must be positive");
    }
    const std::size_t source_sample_count = static_cast<std::size_t>(source_sample_count_attribute);
    if (source_sample_count > kMaximumExactAdlerSourceSampleCount) {
      return Error::InvalidArgument(
          "source_sample_count exceeds the 126789562-sample exact CUDA Adler-32 accumulator limit");
    }
    constexpr std::size_t maximum_slot_padding = kOutputSlotGuardBytes + kOutputSlotAlignment - 1;
    if (source_sample_count > (std::numeric_limits<std::size_t>::max() - 10 - maximum_slot_padding) / 3) {
      return Error::InvalidArgument("packed8 output stride overflows size_t");
    }
    const std::size_t row_bytes = 3 * source_sample_count + 10;
    const std::size_t output_stride = output_slot_stride(row_bytes);

    const auto probability_dimensions = probabilities->dimensions();
    if (probability_dimensions.size() != 3 || probability_dimensions[0] < 0 || probability_dimensions[1] <= 0 ||
        probability_dimensions[2] != 2) {
      return Error::InvalidArgument("packed8 probabilities must have shape [compute_variants, selected_samples, 2]");
    }
    const std::size_t compute_variant_count = static_cast<std::size_t>(probability_dimensions[0]);
    const std::size_t selected_sample_count = static_cast<std::size_t>(probability_dimensions[1]);
    const bool split_batch = metadata_width == 4 && logical_variant_count == kScheduledBatchSize;
    // The moments target accepts one compact geometry. Only pairs and moments
    // use physical slots. The validation result still covers every logical row.
    const bool physical_order =
        split_batch && moments && !sparse_counts && compute_variant_count == kPhysicalMomentRows;
    if (compute_variant_count < logical_variant_count && !physical_order) {
      return Error::InvalidArgument("compute variant count must cover all logical variants");
    }

    if (selection_start >= 0) {
      if (selected_index_count != 0) {
        return Error::InvalidArgument("contiguous selection requires an empty selected-index operand");
      }
      const std::uint64_t selection_start_unsigned = static_cast<std::uint64_t>(selection_start);
      if (selection_start_unsigned > source_sample_count ||
          selected_sample_count > source_sample_count - selection_start_unsigned) {
        return Error::InvalidArgument("contiguous sample selection exceeds the source sample count");
      }
    } else if (selection_start == -1) {
      if (selected_index_count != selected_sample_count) {
        return Error::InvalidArgument("indexed selection must provide one source index per selected sample");
      }
    } else {
      return Error::InvalidArgument("selection_start must be -1 for indexed selection or nonnegative");
    }

    if (!is_result_vector(statuses, physical_order ? logical_variant_count : compute_variant_count)) {
      return Error::InvalidArgument("packed8 status output must cover all logical rows and any compute padding");
    }
    if (moments && (!is_result_vector(moments->dosage_sums, compute_variant_count) ||
                    !is_result_vector(moments->dosage_square_sums, compute_variant_count))) {
      return Error::InvalidArgument("packed8 summary outputs must match the compute variant count");
    }
    if (sparse_counts && (!moments || !is_result_vector(sparse_counts->zero_counts, compute_variant_count) ||
                          !is_result_vector(sparse_counts->homozygous_alternate_counts, compute_variant_count))) {
      return Error::InvalidArgument("packed8 summary outputs must match the compute variant count");
    }
    if (!moments && (selection_start != 0 || selected_sample_count != source_sample_count)) {
      return Error::InvalidArgument("packed8 source output requires identity sample selection");
    }
    if (logical_variant_count > std::numeric_limits<std::size_t>::max() / output_stride) {
      return Error::InvalidArgument("decompressed packed8 slab size overflows size_t");
    }

    RuntimeState& runtime = runtime_state();
    const NvcompApi& nvcomp = runtime.nvcomp();
    const NvcompAlignmentRequirements& alignments = nvcomp.alignments();
    const std::size_t compressed_slab_bytes = compressed_slab.element_count();
    if (compressed_slab_bytes == 0) {
      return Error::InvalidArgument("compressed slab must not be empty");
    }
    if (reinterpret_cast<std::uintptr_t>(compressed_slab.typed_data()) % alignments.input != 0) {
      return Error::InvalidArgument("compressed slab base violates nvCOMP DEFLATE input alignment");
    }
    if (alignments.output > 1 && output_stride % alignments.output != 0) {
      return Error::InvalidArgument("packed8 output stride violates nvCOMP alignment");
    }

    const std::size_t decompressed_byte_count = logical_variant_count * output_stride;
    // Scheduled descriptors are sorted by decreasing compressed size.
    // On full 16K batches, isolate the long members in the first quarter
    // from the short streams and empty slots. Keep other shapes in one launch.
    const std::size_t first_count = split_batch ? logical_variant_count / 4 : logical_variant_count;
    const std::array batch_counts = {first_count, logical_variant_count - first_count};
    std::size_t temporary_bytes = 0;
    for (const std::size_t count : batch_counts) {
      if (count != 0) {
        temporary_bytes = std::max(temporary_bytes, nvcomp.temporary_size(count, row_bytes, count * row_bytes, stream));
      }
    }

    WorkspaceLayout workspace_layout;
    const std::size_t fallback_input_offset = workspace_layout.append_bytes(5, alignments.input);
    const std::size_t decompressed_slab_offset =
        workspace_layout.append_bytes(decompressed_byte_count, std::max(kOutputSlotAlignment, alignments.output));
    const std::size_t input_pointers_offset = workspace_layout.append_array<const void*>(logical_variant_count);
    const std::size_t input_sizes_offset = workspace_layout.append_array<std::size_t>(logical_variant_count);
    const std::size_t output_pointers_offset = workspace_layout.append_array<void*>(logical_variant_count);
    const std::size_t output_capacities_offset = workspace_layout.append_array<std::size_t>(logical_variant_count);
    const std::size_t actual_sizes_offset = workspace_layout.append_array<std::size_t>(logical_variant_count);
    const std::size_t nvcomp_statuses_offset = workspace_layout.append_array<NvcompStatus>(logical_variant_count);
    const std::size_t descriptor_statuses_offset = workspace_layout.append_array<std::uint32_t>(logical_variant_count);
    const std::size_t validation_offset =
        physical_order ? workspace_layout.append_array<std::uint32_t>(2 * kPhysicalMomentRows) : 0;
    const std::size_t temporary_offset = workspace_layout.append_bytes(temporary_bytes, alignments.temporary);

    // Keep the allocation alive through the last validation kernel. Returning
    // from the host handler alone does not signal completion of the stream.
    const std::size_t padding = workspace_layout.alignment() - 1;
    if (workspace_layout.byte_count() > std::numeric_limits<std::size_t>::max() - padding) {
      fail_runtime("packed8 aligned workspace size overflows size_t");
    }
    std::size_t available = workspace_layout.byte_count() + padding;
    const Packed8Kernels& kernels = runtime.kernels();
    StreamWorkspace workspace_allocation(kernels.memory(), available, stream);
    void* storage = workspace_allocation.data();
    void* aligned = std::align(workspace_layout.alignment(), workspace_layout.byte_count(), storage, available);
    if (aligned == nullptr) {
      fail_runtime("packed8 stream workspace alignment failed");
    }
    auto* workspace = static_cast<std::uint8_t*>(aligned);
    std::uint8_t* fallback_input = workspace + fallback_input_offset;
    std::uint8_t* decompressed_slab = workspace + decompressed_slab_offset;
    const void** input_pointers = reinterpret_cast<const void**>(workspace + input_pointers_offset);
    std::size_t* input_sizes = reinterpret_cast<std::size_t*>(workspace + input_sizes_offset);
    void** output_pointers = reinterpret_cast<void**>(workspace + output_pointers_offset);
    std::size_t* output_capacities = reinterpret_cast<std::size_t*>(workspace + output_capacities_offset);
    std::size_t* actual_sizes = reinterpret_cast<std::size_t*>(workspace + actual_sizes_offset);
    NvcompStatus* nvcomp_statuses = reinterpret_cast<NvcompStatus*>(workspace + nvcomp_statuses_offset);
    std::uint32_t* descriptor_statuses = reinterpret_cast<std::uint32_t*>(workspace + descriptor_statuses_offset);
    void* temporary = temporary_bytes == 0 ? nullptr : workspace + temporary_offset;

    kernels.launch_descriptors(compressed_slab.typed_data(),
                               compressed_slab_bytes,
                               compressed_metadata.typed_data(),
                               metadata_width,
                               alignments.input,
                               fallback_input,
                               decompressed_slab,
                               row_bytes,
                               output_stride,
                               input_pointers,
                               input_sizes,
                               output_pointers,
                               output_capacities,
                               descriptor_statuses,
                               logical_variant_count,
                               stream);

    // The same XLA stream orders workspace reuse, finalization and validation.
    // Advance by physical slot, leaving logical row indices unchanged.
    std::size_t first_slot = 0;
    for (const std::size_t count : batch_counts) {
      if (count == 0) {
        break;
      }
      nvcomp.decompress(input_pointers + first_slot,
                        input_sizes + first_slot,
                        output_capacities + first_slot,
                        actual_sizes + first_slot,
                        count,
                        temporary,
                        temporary_bytes,
                        output_pointers + first_slot,
                        nvcomp_statuses + first_slot,
                        stream);
      first_slot += count;
    }

    std::optional<PhysicalValidationBuffers> physical_validation;
    if (physical_order) {
      auto* validation = reinterpret_cast<std::uint32_t*>(workspace + validation_offset);
      physical_validation = PhysicalValidationBuffers{validation, validation + kPhysicalMomentRows};
    }
    kernels.launch_finalize(decompressed_slab,
                            actual_sizes,
                            nvcomp_statuses,
                            compressed_metadata.typed_data(),
                            metadata_width,
                            descriptor_statuses,
                            selected_sample_indices,
                            selection_start,
                            logical_variant_count,
                            compute_variant_count,
                            source_sample_count,
                            selected_sample_count,
                            row_bytes,
                            output_stride,
                            probabilities->typed_data(),
                            moments,
                            sparse_counts,
                            statuses->typed_data(),
                            physical_validation,
                            stream);
    workspace_allocation.release();
    return Error::Success();
  } catch (const HandlerFailure& failure) {
    return Error(failure.code(), failure.what());
  } catch (const std::exception& exception) {
    return Error(ErrorCode::kInternal, exception.what());
  } catch (...) {
    return Error(ErrorCode::kInternal, "unknown native packed8 handler failure");
  }
}

Error decode_packed8(BufferR1<DataType::U8> compressed_slab,
                     BufferR2<DataType::U32> compressed_metadata,
                     BufferR1<DataType::U32> selected_sample_indices,
                     ResultBufferR3<DataType::U8> probabilities,
                     ResultBufferR1<DataType::U64> raw_dosage_sums,
                     ResultBufferR1<DataType::U64> raw_dosage_square_sums,
                     ResultBufferR1<DataType::U32> zero_counts,
                     ResultBufferR1<DataType::U32> homozygous_alternate_counts,
                     ResultBufferR1<DataType::U32> statuses,
                     std::int64_t source_sample_count_attribute,
                     std::int64_t selection_start,
                     CudaStream stream) {
  return decode_packed8_members(compressed_slab,
                                compressed_metadata,
                                selected_sample_indices.typed_data(),
                                selected_sample_indices.element_count(),
                                probabilities,
                                MomentBuffers{raw_dosage_sums, raw_dosage_square_sums},
                                SparseCountBuffers{zero_counts, homozygous_alternate_counts},
                                statuses,
                                source_sample_count_attribute,
                                selection_start,
                                stream);
}

Error decode_packed8_moments(BufferR1<DataType::U8> compressed_slab,
                             BufferR2<DataType::U32> compressed_metadata,
                             BufferR1<DataType::U32> selected_sample_indices,
                             ResultBufferR3<DataType::U8> probabilities,
                             ResultBufferR1<DataType::U64> raw_dosage_sums,
                             ResultBufferR1<DataType::U64> raw_dosage_square_sums,
                             ResultBufferR1<DataType::U32> statuses,
                             std::int64_t source_sample_count_attribute,
                             std::int64_t selection_start,
                             CudaStream stream) {
  return decode_packed8_members(compressed_slab,
                                compressed_metadata,
                                selected_sample_indices.typed_data(),
                                selected_sample_indices.element_count(),
                                probabilities,
                                MomentBuffers{raw_dosage_sums, raw_dosage_square_sums},
                                std::nullopt,
                                statuses,
                                source_sample_count_attribute,
                                selection_start,
                                stream);
}

Error decode_packed8_source(BufferR1<DataType::U8> compressed_slab,
                            BufferR2<DataType::U32> compressed_metadata,
                            ResultBufferR3<DataType::U8> probabilities,
                            ResultBufferR1<DataType::U32> statuses,
                            std::int64_t source_sample_count_attribute,
                            CudaStream stream) {
  return decode_packed8_members(compressed_slab,
                                compressed_metadata,
                                nullptr,
                                0,
                                probabilities,
                                std::nullopt,
                                std::nullopt,
                                statuses,
                                source_sample_count_attribute,
                                0,
                                stream);
}

}  // namespace

extern "C" std::int32_t g_packed8_upload_create(std::int32_t device_ordinal,
                                                std::size_t capacity,
                                                void** slot) noexcept {
  if (slot == nullptr) {
    return Packed8Upload::kInvalidValue;
  }
  *slot = nullptr;
  if (capacity == 0 || device_ordinal < 0) {
    return Packed8Upload::kInvalidValue;
  }
  try {
    auto upload = std::make_unique<Packed8Upload>(capacity);
    const CudaResult status = upload->initialize(device_ordinal);
    if (status == 0) {
      *slot = upload.release();
    }
    return status;
  } catch (const InitializationFailure&) {
    return kCudaNotSupported;
  } catch (const std::bad_alloc&) {
    return 2;  // CUDA_ERROR_OUT_OF_MEMORY
  } catch (...) {
    return Packed8Upload::kDriverError;
  }
}

extern "C" std::int32_t g_packed8_upload_start(void* slot, const std::uint8_t* data, std::size_t size) noexcept {
  return slot == nullptr ? Packed8Upload::kInvalidValue : static_cast<Packed8Upload*>(slot)->start(data, size);
}

extern "C" std::int32_t g_packed8_upload_finish(void* slot, void** device_data) noexcept {
  if (device_data == nullptr) {
    return Packed8Upload::kInvalidValue;
  }
  *device_data = nullptr;
  return slot == nullptr ? Packed8Upload::kInvalidValue : static_cast<Packed8Upload*>(slot)->finish(device_data);
}

extern "C" void g_packed8_upload_destroy(void* slot) noexcept { delete static_cast<Packed8Upload*>(slot); }

extern "C" std::int32_t g_genotype_cuda_initialize_nvcomp_runtime(std::int32_t device_ordinal,
                                                                  std::size_t member_alignment,
                                                                  GGenotypeCudaCapability* capability,
                                                                  const char** detail) noexcept {
  thread_local std::string initialization_detail;
  if (detail != nullptr) {
    *detail = nullptr;
  }
  if (capability == nullptr || detail == nullptr) {
    return static_cast<std::int32_t>(InitializationStatus::kInternal);
  }
  *capability = GGenotypeCudaCapability{};
  try {
    runtime_state().validate(device_ordinal, member_alignment, *capability);
    return static_cast<std::int32_t>(InitializationStatus::kSuccess);
  } catch (const InitializationFailure& failure) {
    initialization_detail = failure.what();
    *detail = initialization_detail.c_str();
    return static_cast<std::int32_t>(failure.status());
  } catch (const std::exception& exception) {
    initialization_detail = exception.what();
    *detail = initialization_detail.c_str();
    return static_cast<std::int32_t>(InitializationStatus::kInternal);
  } catch (...) {
    initialization_detail = "unknown native CUDA initialization failure";
    *detail = initialization_detail.c_str();
    return static_cast<std::int32_t>(InitializationStatus::kInternal);
  }
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(g_nvcomp_decode_packed8_ffi,
                              decode_packed8,
                              xla::ffi::Ffi::Bind()
                                  .Arg<BufferR1<DataType::U8>>()
                                  .Arg<BufferR2<DataType::U32>>()
                                  .Arg<BufferR1<DataType::U32>>()
                                  .Ret<xla::ffi::BufferR3<DataType::U8>>()
                                  .Ret<xla::ffi::BufferR1<DataType::U64>>()
                                  .Ret<xla::ffi::BufferR1<DataType::U64>>()
                                  .Ret<xla::ffi::BufferR1<DataType::U32>>()
                                  .Ret<xla::ffi::BufferR1<DataType::U32>>()
                                  .Ret<xla::ffi::BufferR1<DataType::U32>>()
                                  .Attr<std::int64_t>("source_sample_count")
                                  .Attr<std::int64_t>("selection_start")
                                  .Ctx<xla::ffi::PlatformStream<CudaStream>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(g_nvcomp_decode_packed8_moments_ffi,
                              decode_packed8_moments,
                              xla::ffi::Ffi::Bind()
                                  .Arg<BufferR1<DataType::U8>>()
                                  .Arg<BufferR2<DataType::U32>>()
                                  .Arg<BufferR1<DataType::U32>>()
                                  .Ret<xla::ffi::BufferR3<DataType::U8>>()
                                  .Ret<xla::ffi::BufferR1<DataType::U64>>()
                                  .Ret<xla::ffi::BufferR1<DataType::U64>>()
                                  .Ret<xla::ffi::BufferR1<DataType::U32>>()
                                  .Attr<std::int64_t>("source_sample_count")
                                  .Attr<std::int64_t>("selection_start")
                                  .Ctx<xla::ffi::PlatformStream<CudaStream>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(g_nvcomp_decode_packed8_source_ffi,
                              decode_packed8_source,
                              xla::ffi::Ffi::Bind()
                                  .Arg<BufferR1<DataType::U8>>()
                                  .Arg<BufferR2<DataType::U32>>()
                                  .Ret<xla::ffi::BufferR3<DataType::U8>>()
                                  .Ret<xla::ffi::BufferR1<DataType::U32>>()
                                  .Attr<std::int64_t>("source_sample_count")
                                  .Ctx<xla::ffi::PlatformStream<CudaStream>>());
