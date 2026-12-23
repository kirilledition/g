#include <xla/ffi/api/ffi.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "cuda_driver.h"

static_assert(XLA_FFI_API_MAJOR == 0);
static_assert(XLA_FFI_API_MINOR == 3);
static_assert(sizeof(std::size_t) == sizeof(std::uint64_t));

struct GComputeCudaCapability {
  std::int32_t cuda_driver_version;
  std::int32_t device_ordinal;
  std::int32_t compute_capability_major;
  std::int32_t compute_capability_minor;
};

static_assert(sizeof(GComputeCudaCapability) == 16);
static_assert(std::is_standard_layout_v<GComputeCudaCapability>);

namespace {

using g::cuda_native::CudaContext;
using g::cuda_native::CudaFunction;
using g::cuda_native::CudaModule;
using g::cuda_native::CudaStream;
using xla::ffi::AnyBuffer;
using xla::ffi::DataType;
using xla::ffi::Error;
using xla::ffi::ErrorCode;
using xla::ffi::Result;
using FloatBuffer = xla::ffi::Buffer<DataType::F64>;
using IntegerBuffer = xla::ffi::Buffer<DataType::S32>;
using MaskBuffer = xla::ffi::Buffer<DataType::PRED>;

constexpr char kKernelName[] = "compute_firth_components";
constexpr std::int32_t kMinimumCudaDriverVersion = 12020;
constexpr std::int32_t kMinimumComputeCapabilityMajor = 7;
constexpr unsigned int kMaximumBlockSize = 256;

constexpr char kFirthComponentsKernelPtx[] =
#include "firth_components_kernel_ptx.inc"
    ;

enum class InitializationStatus : std::int32_t {
  kSuccess = 0,
  kCudaDriverUnavailable = 1,
  kRequiredSymbolUnavailable = 2,
  kCudaDriverFailure = 3,
  kCudaDriverTooOld = 4,
  kCudaDeviceUnavailable = 5,
  kComputeCapabilityUnsupported = 6,
  kInternal = 7,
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

struct CudaErrorFactory {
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

class CudaModuleOwner {
 public:
  CudaModuleOwner(const CudaDriverApi& driver, CudaModule module) : driver_(&driver), module_(module) {}

  ~CudaModuleOwner() { driver_->unload_module(module_); }

  CudaModuleOwner(const CudaModuleOwner&) = delete;
  CudaModuleOwner& operator=(const CudaModuleOwner&) = delete;
  CudaModuleOwner(CudaModuleOwner&& other) noexcept
      : driver_(other.driver_), module_(std::exchange(other.module_, nullptr)) {}

  CudaModuleOwner& operator=(CudaModuleOwner&&) = delete;

  [[nodiscard]] CudaModule get() const noexcept { return module_; }

 private:
  const CudaDriverApi* driver_;
  CudaModule module_;
};

class FirthComponentsKernel {
 public:
  explicit FirthComponentsKernel(const CudaDriverApi& driver)
      : driver_(driver),
        module_(driver, driver.load_module(kFirthComponentsKernelPtx, "load Firth component compute_70 PTX")) {
    function_ = driver_.get_function(module_.get(), kKernelName);
    compact_pseudo_function_ = driver_.get_function(module_.get(), "fit_compact_pseudo_logistic");
  }

  FirthComponentsKernel(const FirthComponentsKernel&) = delete;
  FirthComponentsKernel& operator=(const FirthComponentsKernel&) = delete;

  void launch_compact_pseudo(std::size_t lane_count, CudaStream stream, void** arguments) const {
    constexpr unsigned int kWarpSize = 32;
    driver_.launch_kernel(compact_pseudo_function_,
                          static_cast<unsigned int>(lane_count),
                          kWarpSize,
                          stream,
                          arguments,
                          "launch compact Firth pseudo-response kernel");
  }

  void launch(const double* phenotype,
              const double* genotype,
              const double* offset,
              const bool* active_sample_mask,
              const double* non_active_deviance,
              const double* beta,
              const double* minimum_variance,
              std::size_t lane_count,
              std::size_t sample_count,
              double* genotype_information,
              double* score_adjustment,
              double* penalized_deviance,
              double* score,
              bool* valid,
              CudaStream stream) const {
    if (lane_count > std::numeric_limits<unsigned int>::max()) {
      fail_handler(ErrorCode::kInvalidArgument, "Firth component kernel lane count exceeds the CUDA grid domain");
    }
    std::uint64_t lane_count_argument = lane_count;
    std::uint64_t sample_count_argument = sample_count;
    void* arguments[] = {
        &phenotype,
        &genotype,
        &offset,
        &active_sample_mask,
        &non_active_deviance,
        &beta,
        &minimum_variance,
        &lane_count_argument,
        &sample_count_argument,
        &genotype_information,
        &score_adjustment,
        &penalized_deviance,
        &score,
        &valid,
    };
    // Threads omitted from small blocks would contribute only zeros.
    const unsigned int block_size = sample_count <= 64 ? 64u : sample_count <= 128 ? 128u : kMaximumBlockSize;
    driver_.launch_kernel(function_,
                          static_cast<unsigned int>(lane_count),
                          block_size,
                          stream,
                          arguments,
                          "launch Firth component kernel");
  }

 private:
  const CudaDriverApi& driver_;
  CudaModuleOwner module_;
  CudaFunction function_ = nullptr;
  CudaFunction compact_pseudo_function_ = nullptr;
};

class FirthComponentsKernelCache {
 public:
  explicit FirthComponentsKernelCache(const CudaDriverApi& driver) : driver_(driver) {}

  [[nodiscard]] const FirthComponentsKernel& for_current_context() {
    const CudaContext context = driver_.current_context();
    struct ThreadCache {
      const FirthComponentsKernelCache* owner = nullptr;
      CudaContext context = nullptr;
      const FirthComponentsKernel* kernel = nullptr;
    };
    thread_local ThreadCache thread_cache;
    if (thread_cache.owner == this && thread_cache.context == context && thread_cache.kernel != nullptr) {
      return *thread_cache.kernel;
    }

    std::scoped_lock lock(mutex_);
    auto iterator = kernels_.find(context);
    if (iterator == kernels_.end()) {
      driver_.validate_current_context_device(kMinimumComputeCapabilityMajor,
                                              "CUDA Firth components require 7.0 or newer");
      iterator = kernels_.emplace(context, std::make_unique<FirthComponentsKernel>(driver_)).first;
    }
    thread_cache = ThreadCache{this, context, iterator->second.get()};
    return *thread_cache.kernel;
  }

 private:
  const CudaDriverApi& driver_;
  std::mutex mutex_;
  std::unordered_map<CudaContext, std::unique_ptr<FirthComponentsKernel>> kernels_;
};

class RuntimeState {
 public:
  RuntimeState() : driver_(g::cuda_native::CudaModuleUnloadPolicy::kRequired), kernels_(driver_) {}

  RuntimeState(const RuntimeState&) = delete;
  RuntimeState& operator=(const RuntimeState&) = delete;

  void validate(std::int32_t device_ordinal, GComputeCudaCapability& capability) const {
    capability.cuda_driver_version = driver_.driver_version();
    capability.device_ordinal = device_ordinal;
    if (capability.cuda_driver_version < kMinimumCudaDriverVersion) {
      fail_initialization(InitializationStatus::kCudaDriverTooOld,
                          "embedded PTX ISA 8.2 requires CUDA driver API version 12020 or newer");
    }
    driver_.inspect_device(device_ordinal, capability);
    if (capability.compute_capability_major < kMinimumComputeCapabilityMajor) {
      fail_initialization(InitializationStatus::kComputeCapabilityUnsupported,
                          "CUDA Firth components require compute capability 7.0 or newer");
    }
  }

  [[nodiscard]] const FirthComponentsKernel& kernel() { return kernels_.for_current_context(); }

 private:
  CudaDriverApi driver_;
  FirthComponentsKernelCache kernels_;
};

RuntimeState& runtime_state() {
  static RuntimeState state;
  return state;
}

bool dimensions_equal(const AnyBuffer& left, const AnyBuffer& right) { return left.dimensions() == right.dimensions(); }

bool has_lane_dimensions(const AnyBuffer& buffer, DataType data_type, const AnyBuffer& output) {
  return buffer.element_type() == data_type && dimensions_equal(buffer, output);
}

bool has_sample_dimensions(const AnyBuffer& buffer,
                           DataType data_type,
                           const AnyBuffer& output,
                           std::size_t sample_count) {
  if (buffer.element_type() != data_type || buffer.dimensions().size() != output.dimensions().size() + 1 ||
      buffer.dimensions().back() < 0 || static_cast<std::size_t>(buffer.dimensions().back()) != sample_count) {
    return false;
  }
  for (std::size_t dimension_index = 0; dimension_index < output.dimensions().size(); ++dimension_index) {
    if (buffer.dimensions()[dimension_index] != output.dimensions()[dimension_index]) {
      return false;
    }
  }
  return true;
}

template <typename Buffer>
std::size_t checked_lane_count(const Buffer& output) {
  std::size_t lane_count = 1;
  for (const std::int64_t dimension : output.dimensions()) {
    if (dimension <= 0 ||
        static_cast<std::uint64_t>(dimension) > std::numeric_limits<std::size_t>::max() / lane_count) {
      fail_handler(ErrorCode::kInvalidArgument, "Firth component output dimensions are empty or overflow size_t");
    }
    lane_count *= static_cast<std::size_t>(dimension);
  }
  return lane_count;
}

Error compute_firth_components(AnyBuffer phenotype,
                               AnyBuffer genotype,
                               AnyBuffer offset,
                               AnyBuffer active_sample_mask,
                               AnyBuffer non_active_deviance,
                               AnyBuffer beta,
                               AnyBuffer minimum_variance,
                               xla::ffi::Result<AnyBuffer> genotype_information,
                               xla::ffi::Result<AnyBuffer> score_adjustment,
                               xla::ffi::Result<AnyBuffer> penalized_deviance,
                               xla::ffi::Result<AnyBuffer> score,
                               xla::ffi::Result<AnyBuffer> valid,
                               CudaStream stream) {
  try {
    if (phenotype.dimensions().size() == 0 || phenotype.dimensions().back() <= 0) {
      return Error::InvalidArgument("Firth component sample inputs must have a nonempty final dimension");
    }
    const std::size_t sample_count = static_cast<std::size_t>(phenotype.dimensions().back());
    const bool outputs_match = has_lane_dimensions(*genotype_information, DataType::F64, beta) &&
                               has_lane_dimensions(*score_adjustment, DataType::F64, beta) &&
                               has_lane_dimensions(*penalized_deviance, DataType::F64, beta) &&
                               has_lane_dimensions(*score, DataType::F64, beta) &&
                               has_lane_dimensions(*valid, DataType::PRED, beta);
    const bool sample_inputs_match = has_sample_dimensions(phenotype, DataType::F64, beta, sample_count) &&
                                     has_sample_dimensions(genotype, DataType::F64, beta, sample_count) &&
                                     has_sample_dimensions(offset, DataType::F64, beta, sample_count) &&
                                     has_sample_dimensions(active_sample_mask, DataType::PRED, beta, sample_count);
    const bool lane_inputs_match = has_lane_dimensions(non_active_deviance, DataType::F64, beta) &&
                                   has_lane_dimensions(beta, DataType::F64, beta) &&
                                   has_lane_dimensions(minimum_variance, DataType::F64, beta);
    if (!outputs_match || !sample_inputs_match || !lane_inputs_match) {
      return Error::InvalidArgument(
          "Firth component operands and results must use matching batch prefixes, "
          "f64 values, and boolean masks");
    }
    const std::size_t lane_count = checked_lane_count(beta);
    runtime_state().kernel().launch(phenotype.typed_data<double>(),
                                    genotype.typed_data<double>(),
                                    offset.typed_data<double>(),
                                    active_sample_mask.typed_data<bool>(),
                                    non_active_deviance.typed_data<double>(),
                                    beta.typed_data<double>(),
                                    minimum_variance.typed_data<double>(),
                                    lane_count,
                                    sample_count,
                                    genotype_information->typed_data<double>(),
                                    score_adjustment->typed_data<double>(),
                                    penalized_deviance->typed_data<double>(),
                                    score->typed_data<double>(),
                                    valid->typed_data<bool>(),
                                    stream);
    return Error::Success();
  } catch (const HandlerFailure& failure) {
    return Error(failure.code(), failure.what());
  } catch (const std::exception& exception) {
    return Error(ErrorCode::kInternal, exception.what());
  } catch (...) {
    return Error(ErrorCode::kInternal, "unknown native Firth component handler failure");
  }
}

Error fit_compact_pseudo(FloatBuffer genotype,
                         MaskBuffer active,
                         FloatBuffer offset,
                         FloatBuffer phenotype,
                         FloatBuffer adjustment,
                         FloatBuffer initial_score,
                         FloatBuffer initial_information,
                         FloatBuffer initial_beta,
                         FloatBuffer tolerance,
                         IntegerBuffer budget,
                         FloatBuffer step_limit,
                         Result<FloatBuffer> beta,
                         Result<FloatBuffer> score,
                         Result<FloatBuffer> information,
                         Result<FloatBuffer> previous_step,
                         Result<IntegerBuffer> iteration,
                         Result<MaskBuffer> converged,
                         Result<MaskBuffer> failed,
                         CudaStream stream) {
  try {
    const auto batch = initial_beta.dimensions();
    const auto samples = genotype.dimensions();
    if (samples.size() != batch.size() + 1 || samples.back() != 64 ||
        !std::equal(batch.begin(), batch.end(), samples.begin()) || !(active.dimensions() == samples) ||
        !(offset.dimensions() == samples) || !(phenotype.dimensions() == samples)) {
      return Error::InvalidArgument("compact Firth expects exactly 64 samples per candidate and matching prefixes");
    }
    const auto lanes_match = [batch](const auto&... buffers) { return ((buffers.dimensions() == batch) && ...); };
    if (!lanes_match(adjustment,
                     initial_score,
                     initial_information,
                     tolerance,
                     budget,
                     step_limit,
                     *beta,
                     *score,
                     *information,
                     *previous_step,
                     *iteration,
                     *converged,
                     *failed)) {
      return Error::InvalidArgument("mismatched compact Firth parameter or output shape");
    }
    const std::size_t lane_count = checked_lane_count(initial_beta);
    if (lane_count > std::numeric_limits<std::int32_t>::max()) {
      return Error::InvalidArgument("compact Firth candidate count exceeds the CUDA grid domain");
    }
    // The driver takes host addresses of the device pointer arguments in kernel order.
    std::array<void*, 18> addresses = {genotype.untyped_data(),
                                       active.untyped_data(),
                                       offset.untyped_data(),
                                       phenotype.untyped_data(),
                                       adjustment.untyped_data(),
                                       initial_score.untyped_data(),
                                       initial_information.untyped_data(),
                                       initial_beta.untyped_data(),
                                       tolerance.untyped_data(),
                                       budget.untyped_data(),
                                       step_limit.untyped_data(),
                                       beta->untyped_data(),
                                       score->untyped_data(),
                                       information->untyped_data(),
                                       previous_step->untyped_data(),
                                       iteration->untyped_data(),
                                       converged->untyped_data(),
                                       failed->untyped_data()};
    std::array<void*, 18> arguments{};
    for (std::size_t index = 0; index < addresses.size(); ++index) {
      if (addresses[index] == nullptr) {
        return Error::InvalidArgument("compact Firth received a null device pointer");
      }
      arguments[index] = &addresses[index];
    }
    runtime_state().kernel().launch_compact_pseudo(lane_count, stream, arguments.data());
    return Error::Success();
  } catch (const HandlerFailure& failure) {
    return Error(failure.code(), failure.what());
  } catch (const std::exception& exception) {
    return Error(ErrorCode::kInternal, exception.what());
  } catch (...) {
    return Error(ErrorCode::kInternal, "unknown compact Firth exception");
  }
}

}  // namespace

extern "C" std::int32_t g_compute_cuda_initialize_firth_components_runtime(std::int32_t device_ordinal,
                                                                           GComputeCudaCapability* capability,
                                                                           const char** detail) noexcept {
  thread_local std::string detail_storage;
  if (capability == nullptr || detail == nullptr) {
    return static_cast<std::int32_t>(InitializationStatus::kInternal);
  }
  *capability = {};
  *detail = nullptr;
  try {
    runtime_state().validate(device_ordinal, *capability);
    return static_cast<std::int32_t>(InitializationStatus::kSuccess);
  } catch (const InitializationFailure& failure) {
    detail_storage = failure.what();
    *detail = detail_storage.c_str();
    return static_cast<std::int32_t>(failure.status());
  } catch (const std::exception& exception) {
    detail_storage = exception.what();
    *detail = detail_storage.c_str();
    return static_cast<std::int32_t>(InitializationStatus::kInternal);
  } catch (...) {
    detail_storage = "unknown CUDA compute initialization failure";
    *detail = detail_storage.c_str();
    return static_cast<std::int32_t>(InitializationStatus::kInternal);
  }
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(g_firth_components_ffi,
                              compute_firth_components,
                              xla::ffi::Ffi::Bind()
                                  .Arg<AnyBuffer>()
                                  .Arg<AnyBuffer>()
                                  .Arg<AnyBuffer>()
                                  .Arg<AnyBuffer>()
                                  .Arg<AnyBuffer>()
                                  .Arg<AnyBuffer>()
                                  .Arg<AnyBuffer>()
                                  .Ret<AnyBuffer>()
                                  .Ret<AnyBuffer>()
                                  .Ret<AnyBuffer>()
                                  .Ret<AnyBuffer>()
                                  .Ret<AnyBuffer>()
                                  .Ctx<xla::ffi::PlatformStream<CudaStream>>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(g_firth_compact_pseudo_ffi,
                              fit_compact_pseudo,
                              xla::ffi::Ffi::Bind()
                                  .Arg<FloatBuffer>()
                                  .Arg<MaskBuffer>()
                                  .Arg<FloatBuffer>()
                                  .Arg<FloatBuffer>()
                                  .Arg<FloatBuffer>()
                                  .Arg<FloatBuffer>()
                                  .Arg<FloatBuffer>()
                                  .Arg<FloatBuffer>()
                                  .Arg<FloatBuffer>()
                                  .Arg<IntegerBuffer>()
                                  .Arg<FloatBuffer>()
                                  .Ret<FloatBuffer>()
                                  .Ret<FloatBuffer>()
                                  .Ret<FloatBuffer>()
                                  .Ret<FloatBuffer>()
                                  .Ret<IntegerBuffer>()
                                  .Ret<MaskBuffer>()
                                  .Ret<MaskBuffer>()
                                  .Ctx<xla::ffi::PlatformStream<CudaStream>>());
