extern "C" __global__ void compute_firth_components(const double* phenotype,
                                                    const double* genotype,
                                                    const double* offset,
                                                    const bool* active_sample_mask,
                                                    const double* non_active_deviance,
                                                    const double* beta,
                                                    const double* minimum_variance,
                                                    unsigned long long lane_count,
                                                    unsigned long long sample_count,
                                                    double* genotype_information,
                                                    double* score_adjustment,
                                                    double* penalized_deviance,
                                                    double* score,
                                                    bool* valid) {
  // The host launches 64, 128 or 256 threads. Only complete warps participate.
  constexpr unsigned int maximum_block_size = 256;
  constexpr unsigned int warp_size = 32;
  constexpr unsigned int maximum_warp_count = maximum_block_size / warp_size;
  constexpr unsigned int full_warp_mask = 0xffffffffu;
  const unsigned long long lane_index = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int warp_index = thread_index / warp_size;
  const unsigned int warp_lane_index = thread_index % warp_size;
  if (lane_index >= lane_count) {
    return;
  }

  const unsigned long long row_offset = lane_index * sample_count;
  const double lane_beta = beta[lane_index];
  double information_sum = 0.0;
  double adjustment_numerator_sum = 0.0;
  double score_sum = 0.0;
  double deviance_sum = 0.0;
  for (unsigned long long sample_index = thread_index; sample_index < sample_count; sample_index += blockDim.x) {
    const unsigned long long element_index = row_offset + sample_index;
    if (!active_sample_mask[element_index]) {
      continue;
    }
    const double genotype_value = genotype[element_index];
    const double phenotype_value = phenotype[element_index];
    const double linear_predictor = offset[element_index] + genotype_value * lane_beta;
    double probability;
    if (linear_predictor > 30.0) {
      probability = 0.9999999999999978;
    } else if (linear_predictor < -30.0) {
      probability = 2.2204460492503083e-15;
    } else {
      probability = 1.0 / (1.0 + exp(-linear_predictor));
    }
    const double weight = probability * (1.0 - probability);
    const double information_diagonal = genotype_value * genotype_value * weight;
    information_sum += information_diagonal;
    adjustment_numerator_sum += genotype_value * information_diagonal * (0.5 - probability);
    score_sum += genotype_value * (phenotype_value - probability);
    deviance_sum += phenotype_value > 0.5 ? -2.0 * log(probability) : -2.0 * log1p(-probability);
  }

  for (unsigned int offset_width = warp_size / 2; offset_width != 0; offset_width /= 2) {
    information_sum += __shfl_down_sync(full_warp_mask, information_sum, offset_width);
    adjustment_numerator_sum += __shfl_down_sync(full_warp_mask, adjustment_numerator_sum, offset_width);
    score_sum += __shfl_down_sync(full_warp_mask, score_sum, offset_width);
    deviance_sum += __shfl_down_sync(full_warp_mask, deviance_sum, offset_width);
  }

  __shared__ double warp_information[maximum_warp_count];
  __shared__ double warp_adjustment_numerator[maximum_warp_count];
  __shared__ double warp_score[maximum_warp_count];
  __shared__ double warp_deviance[maximum_warp_count];
  if (warp_lane_index == 0) {
    warp_information[warp_index] = information_sum;
    warp_adjustment_numerator[warp_index] = adjustment_numerator_sum;
    warp_score[warp_index] = score_sum;
    warp_deviance[warp_index] = deviance_sum;
  }
  __syncthreads();

  if (warp_index != 0) {
    return;
  }
  const unsigned int active_warp_count = blockDim.x / warp_size;
  information_sum = warp_lane_index < active_warp_count ? warp_information[warp_lane_index] : 0.0;
  adjustment_numerator_sum = warp_lane_index < active_warp_count ? warp_adjustment_numerator[warp_lane_index] : 0.0;
  score_sum = warp_lane_index < active_warp_count ? warp_score[warp_lane_index] : 0.0;
  deviance_sum = warp_lane_index < active_warp_count ? warp_deviance[warp_lane_index] : 0.0;
  for (unsigned int offset_width = warp_size / 2; offset_width != 0; offset_width /= 2) {
    information_sum += __shfl_down_sync(full_warp_mask, information_sum, offset_width);
    adjustment_numerator_sum += __shfl_down_sync(full_warp_mask, adjustment_numerator_sum, offset_width);
    score_sum += __shfl_down_sync(full_warp_mask, score_sum, offset_width);
    deviance_sum += __shfl_down_sync(full_warp_mask, deviance_sum, offset_width);
  }
  if (warp_lane_index != 0) {
    return;
  }

  const double lane_information = information_sum;
  const double lane_score_adjustment = adjustment_numerator_sum / lane_information;
  const double lane_penalized_deviance = non_active_deviance[lane_index] + deviance_sum - log(lane_information);
  const double lane_score = score_sum + lane_score_adjustment;
  genotype_information[lane_index] = lane_information;
  score_adjustment[lane_index] = lane_score_adjustment;
  penalized_deviance[lane_index] = lane_penalized_deviance;
  score[lane_index] = lane_score;
  valid[lane_index] = isfinite(lane_information) && lane_information > minimum_variance[lane_index] &&
                      isfinite(lane_penalized_deviance) && isfinite(lane_score);
}

// One warp solves a single compact (64 samples) inner pseudo-response update.
// All branches around warp shuffles depend on a uniform per-candidate state.
namespace {

struct Sample {
  float genotype;
  float phenotype;
  float offset;
  bool active;
};

struct Contribution {
  double score;
  double information;
};

__device__ __forceinline__ Contribution evaluate_sample(Sample sample, float beta) {
  // Match the JAX 0.11.0 GPU sigmoid, including its approximate reciprocal.
  // Contracting the predictor or rounding the reciprocal changes stopping decisions.
  const float predictor = __fadd_rn(__fmul_rn(sample.genotype, beta), sample.offset);
  const float denominator = __fadd_rn(1.0F, expf(-predictor));
  float probability;
  asm("rcp.approx.f32 %0, %1;" : "=f"(probability) : "f"(denominator));
  const float weight = probability * (1.0F - probability);
  // Preserve JAX's masking order, including nonfinite genotype times zero.
  const float score = sample.active ? sample.genotype * (sample.phenotype - probability) : 0.0F;
  const float information = (sample.genotype * sample.genotype) * (sample.active ? weight : 0.0F);
  return {static_cast<double>(score), static_cast<double>(information)};
}

__device__ __forceinline__ Contribution reduce_samples(Sample first, Sample second, float beta) {
  const Contribution left = evaluate_sample(first, beta);
  const Contribution right = evaluate_sample(second, beta);
  double score = left.score + right.score;
  double information = left.information + right.information;
#pragma unroll
  for (int distance = 16; distance != 0; distance /= 2) {
    score += __shfl_down_sync(0xffffffffU, score, distance);
    information += __shfl_down_sync(0xffffffffU, information, distance);
  }
  return {__shfl_sync(0xffffffffU, score, 0), __shfl_sync(0xffffffffU, information, 0)};
}

}  // namespace

extern "C" __global__ void fit_compact_pseudo_logistic(const double* genotype,
                                                       const bool* active,
                                                       const double* offset,
                                                       const double* phenotype,
                                                       const double* score_adjustment,
                                                       const double* initial_score,
                                                       const double* initial_information,
                                                       const double* initial_beta,
                                                       const double* tolerance,
                                                       const int* maximum_iterations,
                                                       const double* maximum_step_size,
                                                       double* beta_output,
                                                       double* score_output,
                                                       double* information_output,
                                                       double* previous_step_output,
                                                       int* iteration_output,
                                                       bool* converged_output,
                                                       bool* failed_output) {
  const unsigned int candidate = blockIdx.x;
  const int budget = maximum_iterations[candidate];
  double beta = initial_beta[candidate];
  double score = initial_score[candidate];
  double information = initial_information[candidate];
  double previous_step = __longlong_as_double(0x7ff0000000000000LL);  // Positive infinity.
  int iteration = 0;
  bool failed = false;
  bool converged = false;
  if (budget > 0) {
    const unsigned long long first_index = 64ULL * candidate + 2ULL * threadIdx.x;
    const unsigned long long second_index = first_index + 1;
    const Sample first = {static_cast<float>(genotype[first_index]),
                          static_cast<float>(phenotype[first_index]),
                          static_cast<float>(offset[first_index]),
                          active[first_index]};
    const Sample second = {static_cast<float>(genotype[second_index]),
                           static_cast<float>(phenotype[second_index]),
                           static_cast<float>(offset[second_index]),
                           active[second_index]};
    const double adjustment = score_adjustment[candidate];
    const double threshold = tolerance[candidate];
    const double step_limit = maximum_step_size[candidate];
    while (iteration < budget) {
      const double unscaled_step = score / information;
      const double magnitude = fabs(unscaled_step);
      const bool increased = magnitude > previous_step;
      previous_step = magnitude;
      ++iteration;
      // Below the limit the scale is exactly one. Keep the XLA division
      // order for clipping, equality and unordered comparisons (NaN).
      double step = unscaled_step;
      if (!(magnitude < step_limit)) {
        const double ratio = magnitude / step_limit;
        const double scale = ratio < 1.0 ? 1.0 : ratio;
        step = score / (information * scale);
      }
      const double updated_beta = beta + step;
      const Contribution updated = reduce_samples(first, second, static_cast<float>(updated_beta));
      const double updated_score = updated.score + adjustment;
      if (increased || !isfinite(updated_beta) || !isfinite(updated_score) || !isfinite(updated.information) ||
          updated.information <= 0.0) {
        failed = true;
        break;
      }
      beta = updated_beta;
      score = updated_score;
      information = updated.information;
      if (fabs(score) < threshold) {
        converged = true;
        break;
      }
    }
  }
  if (threadIdx.x == 0) {
    beta_output[candidate] = beta;
    score_output[candidate] = score;
    information_output[candidate] = information;
    previous_step_output[candidate] = previous_step;
    iteration_output[candidate] = iteration;
    converged_output[candidate] = converged;
    failed_output[candidate] = failed;
  }
}
