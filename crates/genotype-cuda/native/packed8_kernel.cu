#define STATUS_NVCOMP 1u
#define STATUS_LENGTH 2u
#define STATUS_SAMPLE_COUNT 4u
#define STATUS_ALLELE_COUNT 8u
#define STATUS_PLOIDY_RANGE 16u
#define STATUS_SAMPLE_PLOIDY 32u
#define STATUS_PHASE 64u
#define STATUS_BIT_COUNT 128u
#define STATUS_PAIR_SUM 256u
#define STATUS_ADLER32 512u
#define STATUS_SAMPLE_INDEX 1024u
#define STATUS_DESCRIPTOR 2048u

extern "C" __global__ void build_nvcomp_descriptors(const unsigned char* compressed_slab,
                                                    unsigned long long compressed_slab_bytes,
                                                    const unsigned int* compressed_metadata,
                                                    unsigned int metadata_width,
                                                    unsigned long long input_alignment,
                                                    unsigned char* fallback_input,
                                                    unsigned char* output_slab,
                                                    unsigned long long row_bytes,
                                                    unsigned long long output_stride,
                                                    const void** input_pointers,
                                                    unsigned long long* input_sizes,
                                                    void** output_pointers,
                                                    unsigned long long* output_capacities,
                                                    unsigned int* descriptor_statuses,
                                                    unsigned long long chunk_count) {
  const unsigned long long chunk_index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (chunk_index >= chunk_count) {
    return;
  }
  if (chunk_index == 0) {
    // A final empty stored block is a valid raw-DEFLATE stream. Invalid
    // descriptors share this stream so nvCOMP never sees malformed bounds.
    fallback_input[0] = 0x01;
    fallback_input[1] = 0x00;
    fallback_input[2] = 0x00;
    fallback_input[3] = 0xff;
    fallback_input[4] = 0xff;
  }
  const unsigned long long input_offset = compressed_metadata[chunk_index * metadata_width];
  const unsigned long long input_size = compressed_metadata[chunk_index * metadata_width + 1];
  const bool offset_in_bounds = input_offset <= compressed_slab_bytes;
  const bool size_in_bounds = offset_in_bounds && input_size <= compressed_slab_bytes - input_offset;
  const bool input_is_aligned = input_alignment != 0 && input_offset % input_alignment == 0;
  const bool descriptor_is_valid = input_size != 0 && size_in_bounds && input_is_aligned;

  descriptor_statuses[chunk_index] = descriptor_is_valid ? 0 : STATUS_DESCRIPTOR;
  input_pointers[chunk_index] = descriptor_is_valid ? compressed_slab + input_offset : fallback_input;
  input_sizes[chunk_index] = descriptor_is_valid ? input_size : 5;
  output_pointers[chunk_index] = output_slab + chunk_index * output_stride;
  output_capacities[chunk_index] = row_bytes;
}

__device__ __forceinline__ unsigned int load_u32_little_endian(const unsigned char* bytes) {
  return (unsigned int)bytes[0] | ((unsigned int)bytes[1] << 8U) | ((unsigned int)bytes[2] << 16U) |
         ((unsigned int)bytes[3] << 24U);
}

enum class Summary { SourceOnly, Moments, MomentsAndSparseCounts, PhysicalMoments };

template <Summary Outputs>
__device__ __forceinline__ void finalize_packed8_row(const unsigned char* decompressed_slab,
                                                     const unsigned long long* actual_sizes,
                                                     const int* nvcomp_statuses,
                                                     const unsigned int* compressed_metadata,
                                                     unsigned int metadata_width,
                                                     const unsigned int* descriptor_statuses,
                                                     const unsigned int* selected_sample_indices,
                                                     long long selection_start,
                                                     unsigned long long logical_variant_count,
                                                     unsigned long long compute_variant_count,
                                                     unsigned long long source_sample_count,
                                                     unsigned long long selected_sample_count,
                                                     unsigned long long row_bytes,
                                                     unsigned long long output_stride,
                                                     unsigned char* probabilities,
                                                     unsigned long long* raw_dosage_sums,
                                                     unsigned long long* raw_dosage_square_sums,
                                                     unsigned int* zero_counts,
                                                     unsigned int* homozygous_alternate_counts,
                                                     unsigned int* statuses,
                                                     unsigned int* observed_checksums = nullptr) {
  constexpr bool physical_order = Outputs == Summary::PhysicalMoments;
  constexpr bool collect_moments = Outputs != Summary::SourceOnly;
  constexpr bool collect_sparse_counts = Outputs == Summary::MomentsAndSparseCounts;
  constexpr unsigned int adler_modulus = 65521;
  constexpr unsigned int kernel_block_size = 256;
  constexpr unsigned int warp_size = 32;
  constexpr unsigned int warp_count = kernel_block_size / warp_size;
  constexpr unsigned int full_warp_mask = 0xffffffffu;

  const unsigned long long variant_index = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int lane_index = thread_index % warp_size;
  const unsigned int warp_index = thread_index / warp_size;
  if (variant_index >= compute_variant_count) {
    return;
  }

  unsigned char* probability_row = probabilities + variant_index * selected_sample_count * 2;
  if (variant_index >= logical_variant_count) {
    for (unsigned long long selected_index = thread_index; selected_index < selected_sample_count;
         selected_index += kernel_block_size) {
      probability_row[selected_index * 2] = 255;
      probability_row[selected_index * 2 + 1] = 0;
    }
    if (thread_index == 0) {
      if constexpr (collect_moments) {
        raw_dosage_sums[variant_index] = 0;
        raw_dosage_square_sums[variant_index] = 0;
      }
      if constexpr (collect_sparse_counts) {
        zero_counts[variant_index] = 0;
        homozygous_alternate_counts[variant_index] = 0;
      }
      statuses[variant_index] = 0;
    }
    return;
  }

  // Each block owns a distinct output. Physical-order consumers reuse each
  // decoded slot and validate every logical reference in the next kernel.
  __shared__ unsigned int physical_variant_index;
  __shared__ unsigned int row_gate_status;
  if (thread_index == 0) {
    physical_variant_index =
        !physical_order && metadata_width == 4 ? compressed_metadata[variant_index * metadata_width + 3] : blockIdx.x;
    if (physical_variant_index >= logical_variant_count) {
      row_gate_status = STATUS_DESCRIPTOR;
    } else {
      row_gate_status = descriptor_statuses[physical_variant_index];
      if (row_gate_status == 0 && nvcomp_statuses[physical_variant_index] != 0) {
        row_gate_status = STATUS_NVCOMP;
      }
      if (row_gate_status == 0 && actual_sizes[physical_variant_index] != row_bytes) {
        row_gate_status = STATUS_LENGTH;
      }
    }
  }
  __syncthreads();

  if (row_gate_status != 0) {
    for (unsigned long long selected_index = thread_index; selected_index < selected_sample_count;
         selected_index += kernel_block_size) {
      probability_row[selected_index * 2] = 255;
      probability_row[selected_index * 2 + 1] = 0;
    }
    if (thread_index == 0) {
      if constexpr (collect_moments) {
        raw_dosage_sums[variant_index] = 0;
        raw_dosage_square_sums[variant_index] = 0;
      }
      if constexpr (collect_sparse_counts) {
        zero_counts[variant_index] = 0;
        homozygous_alternate_counts[variant_index] = 0;
      }
      statuses[variant_index] = row_gate_status;
    }
    return;
  }

  const unsigned char* row = decompressed_slab + physical_variant_index * output_stride;

  // The checked limit of 126,789,562 samples keeps every row offset and
  // byte weight within uint32. The weighted products remain uint64.
  const unsigned int probability_offset = 10 + (unsigned int)source_sample_count;
  const bool identity_selection =
      !collect_moments || (selection_start == 0 && selected_sample_count == source_sample_count);
  unsigned long long local_sum = 0;
  unsigned long long local_square_sum = 0;
  unsigned long long local_adler_sum = 0;
  unsigned long long local_adler_weighted_sum = 0;
  unsigned int local_zero_count = 0;
  unsigned int local_homozygous_alternate_count = 0;
  unsigned int local_status = 0;

  if (thread_index == 0) {
    const unsigned char header_bytes[8] = {row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7]};
    if (load_u32_little_endian(header_bytes) != source_sample_count) {
      local_status |= STATUS_SAMPLE_COUNT;
    }
    if (((unsigned int)header_bytes[4] | ((unsigned int)header_bytes[5] << 8U)) != 2) {
      local_status |= STATUS_ALLELE_COUNT;
    }
    if (header_bytes[6] != 2 || header_bytes[7] != 2) {
      local_status |= STATUS_PLOIDY_RANGE;
    }
    for (unsigned int header_index = 0; header_index < 8; ++header_index) {
      const unsigned long long byte_value = header_bytes[header_index];
      local_adler_sum += byte_value;
      local_adler_weighted_sum += (row_bytes - header_index) * byte_value;
    }
    const unsigned long long phase_index = 8 + source_sample_count;
    const unsigned long long bit_count_index = phase_index + 1;
    const unsigned char phase = row[phase_index];
    const unsigned char bit_count = row[bit_count_index];
    if (phase != 0) {
      local_status |= STATUS_PHASE;
    }
    if (bit_count != 8) {
      local_status |= STATUS_BIT_COUNT;
    }
    local_adler_sum += phase + bit_count;
    // Diploid bytes at offset 8 + i have weight 3 * sample_count + 2 - i.
    local_adler_weighted_sum += 5 * source_sample_count * (source_sample_count + 1);
    local_adler_sum += 2 * source_sample_count;
    local_adler_weighted_sum += (row_bytes - phase_index) * phase + (row_bytes - bit_count_index) * bit_count;
  }

  // Two iterations overlap independent loads on V100 in the moments-only path.
  // Unrolling the path with sparse counts slows down the Firth kernel.
  constexpr int source_loop_unroll_factor = (Outputs == Summary::Moments || physical_order) ? 2 : 1;
#pragma unroll source_loop_unroll_factor
  for (unsigned int source_index = thread_index; source_index < (unsigned int)source_sample_count;
       source_index += kernel_block_size) {
    const unsigned int ploidy_index = 8 + source_index;
    const unsigned int first_probability_index = probability_offset + source_index * 2;
    const unsigned int second_probability_index = first_probability_index + 1;
    const unsigned int ploidy = row[ploidy_index];
    const unsigned int first_probability = row[first_probability_index];
    const unsigned int second_probability = row[second_probability_index];
    if (ploidy != 2) {
      local_status |= STATUS_SAMPLE_PLOIDY;
    }
    if (first_probability + second_probability > 255) {
      local_status |= STATUS_PAIR_SUM;
    }
    local_adler_sum += first_probability + second_probability;
    // Adjacent probability bytes have weights w and w - 1 in Adler-32.
    local_adler_weighted_sum += (unsigned long long)((unsigned int)row_bytes - first_probability_index) *
                                    (first_probability + second_probability) -
                                second_probability;

    if (identity_selection) {
      // Even row addresses permit one little-endian 16-bit store per pair.
      // memcpy keeps the byte buffer free of type-aliasing assumptions.
      const unsigned short pair = (unsigned short)(first_probability | (second_probability << 8U));
      unsigned char* destination = probability_row + (unsigned long long)(2 * source_index);
      if (((unsigned long long)probability_row & 1ULL) == 0) {
        memcpy(__builtin_assume_aligned(destination, 2), &pair, 2);
      } else {
        destination[0] = (unsigned char)first_probability;
        destination[1] = (unsigned char)second_probability;
      }
      if constexpr (collect_moments) {
        const unsigned long long raw_dosage = 510 - 2 * first_probability - second_probability;
        local_sum += raw_dosage;
        local_square_sum += raw_dosage * raw_dosage;
        if constexpr (collect_sparse_counts) {
          local_zero_count += raw_dosage == 0;
          local_homozygous_alternate_count += raw_dosage >= 383;
        }
      }
    }
  }

  // Revisit this thread's ploidy bytes only after a failed validation.
  if ((local_status & STATUS_SAMPLE_PLOIDY) != 0) {
    for (unsigned int sample_index = thread_index; sample_index < (unsigned int)source_sample_count;
         sample_index += kernel_block_size) {
      const unsigned int ploidy_index = 8 + sample_index;
      const unsigned int ploidy = row[ploidy_index];
      // Unsigned subtraction may wrap. The final Adler totals fit in 64 bits.
      const unsigned long long correction = ploidy - 2ULL;
      local_adler_weighted_sum += (unsigned long long)((unsigned int)row_bytes - ploidy_index) * correction;
      local_adler_sum += correction;
    }
  }

  if (!identity_selection) {
    for (unsigned long long selected_index = thread_index; selected_index < selected_sample_count;
         selected_index += kernel_block_size) {
      const unsigned long long source_index = selection_start >= 0
                                                  ? (unsigned long long)selection_start + selected_index
                                                  : selected_sample_indices[selected_index];
      unsigned int first_probability = 255;
      unsigned int second_probability = 0;
      if (source_index < source_sample_count) {
        first_probability = row[probability_offset + source_index * 2];
        second_probability = row[probability_offset + source_index * 2 + 1];
      } else {
        local_status |= STATUS_SAMPLE_INDEX;
      }
      probability_row[selected_index * 2] = (unsigned char)first_probability;
      probability_row[selected_index * 2 + 1] = (unsigned char)second_probability;
      if constexpr (collect_moments) {
        const unsigned long long raw_dosage = 510 - 2 * first_probability - second_probability;
        local_sum += raw_dosage;
        local_square_sum += raw_dosage * raw_dosage;
        if constexpr (collect_sparse_counts) {
          local_zero_count += raw_dosage == 0;
          local_homozygous_alternate_count += raw_dosage >= 383;
        }
      }
    }
  }

  for (unsigned int offset = warp_size / 2; offset != 0; offset /= 2) {
    if constexpr (collect_moments) {
      local_sum += __shfl_down_sync(full_warp_mask, local_sum, offset);
      local_square_sum += __shfl_down_sync(full_warp_mask, local_square_sum, offset);
    }
    local_adler_sum += __shfl_down_sync(full_warp_mask, local_adler_sum, offset);
    local_adler_weighted_sum += __shfl_down_sync(full_warp_mask, local_adler_weighted_sum, offset);
    if constexpr (collect_sparse_counts) {
      local_zero_count += __shfl_down_sync(full_warp_mask, local_zero_count, offset);
      local_homozygous_alternate_count += __shfl_down_sync(full_warp_mask, local_homozygous_alternate_count, offset);
    }
    local_status |= __shfl_down_sync(full_warp_mask, local_status, offset);
  }

  __shared__ unsigned long long warp_sums[warp_count];
  __shared__ unsigned long long warp_square_sums[warp_count];
  __shared__ unsigned long long warp_adler_sums[warp_count];
  __shared__ unsigned long long warp_adler_weighted_sums[warp_count];
  __shared__ unsigned int warp_zero_counts[warp_count];
  __shared__ unsigned int warp_homozygous_alternate_counts[warp_count];
  __shared__ unsigned int warp_statuses[warp_count];
  if (lane_index == 0) {
    if constexpr (collect_moments) {
      warp_sums[warp_index] = local_sum;
      warp_square_sums[warp_index] = local_square_sum;
    }
    warp_adler_sums[warp_index] = local_adler_sum;
    warp_adler_weighted_sums[warp_index] = local_adler_weighted_sum;
    if constexpr (collect_sparse_counts) {
      warp_zero_counts[warp_index] = local_zero_count;
      warp_homozygous_alternate_counts[warp_index] = local_homozygous_alternate_count;
    }
    warp_statuses[warp_index] = local_status;
  }
  __syncthreads();

  if (warp_index != 0) {
    return;
  }
  if constexpr (collect_moments) {
    local_sum = lane_index < warp_count ? warp_sums[lane_index] : 0;
    local_square_sum = lane_index < warp_count ? warp_square_sums[lane_index] : 0;
  }
  local_adler_sum = lane_index < warp_count ? warp_adler_sums[lane_index] : 0;
  local_adler_weighted_sum = lane_index < warp_count ? warp_adler_weighted_sums[lane_index] : 0;
  if constexpr (collect_sparse_counts) {
    local_zero_count = lane_index < warp_count ? warp_zero_counts[lane_index] : 0;
    local_homozygous_alternate_count = lane_index < warp_count ? warp_homozygous_alternate_counts[lane_index] : 0;
  }
  local_status = lane_index < warp_count ? warp_statuses[lane_index] : 0;
  // Only lanes [0, warp_count) carry partials in this second reduction.
  static_assert((warp_count & (warp_count - 1)) == 0 && warp_count <= warp_size);
  for (unsigned int offset = warp_count / 2; offset != 0; offset /= 2) {
    if constexpr (collect_moments) {
      local_sum += __shfl_down_sync(full_warp_mask, local_sum, offset);
      local_square_sum += __shfl_down_sync(full_warp_mask, local_square_sum, offset);
    }
    local_adler_sum += __shfl_down_sync(full_warp_mask, local_adler_sum, offset);
    local_adler_weighted_sum += __shfl_down_sync(full_warp_mask, local_adler_weighted_sum, offset);
    if constexpr (collect_sparse_counts) {
      local_zero_count += __shfl_down_sync(full_warp_mask, local_zero_count, offset);
      local_homozygous_alternate_count += __shfl_down_sync(full_warp_mask, local_homozygous_alternate_count, offset);
    }
    local_status |= __shfl_down_sync(full_warp_mask, local_status, offset);
  }
  if (lane_index != 0) {
    return;
  }

  const unsigned long long first_adler_sum = (1 + local_adler_sum) % adler_modulus;
  const unsigned long long second_adler_sum = (row_bytes + local_adler_weighted_sum) % adler_modulus;
  const unsigned int observed_adler32 = ((unsigned int)second_adler_sum << 16U) | (unsigned int)first_adler_sum;
  if constexpr (physical_order) {
    observed_checksums[variant_index] = observed_adler32;
  } else if (observed_adler32 != compressed_metadata[variant_index * metadata_width + 2]) {
    local_status |= STATUS_ADLER32;
  }
  if constexpr (collect_moments) {
    raw_dosage_sums[variant_index] = local_sum;
    raw_dosage_square_sums[variant_index] = local_square_sum;
  }
  if constexpr (collect_sparse_counts) {
    zero_counts[variant_index] = local_zero_count;
    homozygous_alternate_counts[variant_index] = local_homozygous_alternate_count;
  }
  statuses[variant_index] = local_status;
}

extern "C" __global__ void finalize_packed8(const unsigned char* decompressed_slab,
                                            const unsigned long long* actual_sizes,
                                            const int* nvcomp_statuses,
                                            const unsigned int* compressed_metadata,
                                            unsigned int metadata_width,
                                            const unsigned int* descriptor_statuses,
                                            const unsigned int* selected_sample_indices,
                                            long long selection_start,
                                            unsigned long long logical_variant_count,
                                            unsigned long long compute_variant_count,
                                            unsigned long long source_sample_count,
                                            unsigned long long selected_sample_count,
                                            unsigned long long row_bytes,
                                            unsigned long long output_stride,
                                            unsigned char* probabilities,
                                            unsigned long long* raw_dosage_sums,
                                            unsigned long long* raw_dosage_square_sums,
                                            unsigned int* zero_counts,
                                            unsigned int* homozygous_alternate_counts,
                                            unsigned int* statuses) {
  finalize_packed8_row<Summary::MomentsAndSparseCounts>(decompressed_slab,
                                                        actual_sizes,
                                                        nvcomp_statuses,
                                                        compressed_metadata,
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
                                                        probabilities,
                                                        raw_dosage_sums,
                                                        raw_dosage_square_sums,
                                                        zero_counts,
                                                        homozygous_alternate_counts,
                                                        statuses);
}

extern "C" __global__ void finalize_packed8_moments(const unsigned char* decompressed_slab,
                                                    const unsigned long long* actual_sizes,
                                                    const int* nvcomp_statuses,
                                                    const unsigned int* compressed_metadata,
                                                    unsigned int metadata_width,
                                                    const unsigned int* descriptor_statuses,
                                                    const unsigned int* selected_sample_indices,
                                                    long long selection_start,
                                                    unsigned long long logical_variant_count,
                                                    unsigned long long compute_variant_count,
                                                    unsigned long long source_sample_count,
                                                    unsigned long long selected_sample_count,
                                                    unsigned long long row_bytes,
                                                    unsigned long long output_stride,
                                                    unsigned char* probabilities,
                                                    unsigned long long* raw_dosage_sums,
                                                    unsigned long long* raw_dosage_square_sums,
                                                    unsigned int* zero_counts,
                                                    unsigned int* homozygous_alternate_counts,
                                                    unsigned int* statuses) {
  finalize_packed8_row<Summary::Moments>(decompressed_slab,
                                         actual_sizes,
                                         nvcomp_statuses,
                                         compressed_metadata,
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
                                         probabilities,
                                         raw_dosage_sums,
                                         raw_dosage_square_sums,
                                         zero_counts,
                                         homozygous_alternate_counts,
                                         statuses);
}

extern "C" __global__ void finalize_physical_moments(const unsigned char* decompressed_slab,
                                                     const unsigned long long* actual_sizes,
                                                     const int* nvcomp_statuses,
                                                     const unsigned int* compressed_metadata,
                                                     unsigned int metadata_width,
                                                     const unsigned int* descriptor_statuses,
                                                     const unsigned int* selected_sample_indices,
                                                     long long selection_start,
                                                     unsigned long long logical_variant_count,
                                                     unsigned long long compute_variant_count,
                                                     unsigned long long source_sample_count,
                                                     unsigned long long selected_sample_count,
                                                     unsigned long long row_bytes,
                                                     unsigned long long output_stride,
                                                     unsigned char* probabilities,
                                                     unsigned long long* raw_dosage_sums,
                                                     unsigned long long* raw_dosage_square_sums,
                                                     unsigned int* observed_checksums,
                                                     unsigned int* homozygous_alternate_counts,
                                                     unsigned int* statuses) {
  finalize_packed8_row<Summary::PhysicalMoments>(decompressed_slab,
                                                 actual_sizes,
                                                 nvcomp_statuses,
                                                 compressed_metadata,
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
                                                 probabilities,
                                                 raw_dosage_sums,
                                                 raw_dosage_square_sums,
                                                 nullptr,
                                                 homozygous_alternate_counts,
                                                 statuses,
                                                 observed_checksums);
}

extern "C" __global__ void validate_logical_rows(const unsigned int* compressed_metadata,
                                                 unsigned int logical_count,
                                                 unsigned int physical_count,
                                                 const unsigned int* observed_checksums,
                                                 const unsigned int* physical_statuses,
                                                 unsigned int* logical_statuses) {
  const unsigned int logical_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (logical_index >= logical_count) {
    return;
  }
  const unsigned int physical_index = compressed_metadata[logical_index * 4 + 3];
  if (physical_index >= physical_count) {
    logical_statuses[logical_index] = STATUS_DESCRIPTOR;
    return;
  }
  unsigned int status = physical_statuses[physical_index];
  // Failed descriptors, inflate errors and short rows never supplied bytes
  // to the first kernel. Their checksum storage is uninitialized.
  if ((status & (STATUS_DESCRIPTOR | STATUS_NVCOMP | STATUS_LENGTH)) == 0 &&
      observed_checksums[physical_index] != compressed_metadata[logical_index * 4 + 2]) {
    status |= STATUS_ADLER32;
  }
  logical_statuses[logical_index] = status;
}

extern "C" __global__ void finalize_packed8_source(const unsigned char* decompressed_slab,
                                                   const unsigned long long* actual_sizes,
                                                   const int* nvcomp_statuses,
                                                   const unsigned int* compressed_metadata,
                                                   unsigned int metadata_width,
                                                   const unsigned int* descriptor_statuses,
                                                   const unsigned int* selected_sample_indices,
                                                   long long selection_start,
                                                   unsigned long long logical_variant_count,
                                                   unsigned long long compute_variant_count,
                                                   unsigned long long source_sample_count,
                                                   unsigned long long selected_sample_count,
                                                   unsigned long long row_bytes,
                                                   unsigned long long output_stride,
                                                   unsigned char* probabilities,
                                                   unsigned long long* raw_dosage_sums,
                                                   unsigned long long* raw_dosage_square_sums,
                                                   unsigned int* zero_counts,
                                                   unsigned int* homozygous_alternate_counts,
                                                   unsigned int* statuses) {
  finalize_packed8_row<Summary::SourceOnly>(decompressed_slab,
                                            actual_sizes,
                                            nvcomp_statuses,
                                            compressed_metadata,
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
                                            probabilities,
                                            raw_dosage_sums,
                                            raw_dosage_square_sums,
                                            zero_counts,
                                            homozygous_alternate_counts,
                                            statuses);
}
