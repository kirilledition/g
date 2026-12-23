namespace {

struct ComponentSums {
  double information;
  double adjustment_numerator;
  double score;
  double deviance;
};

struct Components {
  double information;
  double adjustment;
  double penalized_deviance;
  double score;
  bool valid;
};

__device__ __forceinline__ void accumulate_sample(ComponentSums& sums,
                                                  double genotype,
                                                  double phenotype,
                                                  double offset,
                                                  double beta) {
  const double linear_predictor = offset + genotype * beta;
  double probability;
  if (linear_predictor > 30.0) {
    probability = 0.9999999999999978;
  } else if (linear_predictor < -30.0) {
    probability = 2.2204460492503083e-15;
  } else {
    probability = 1.0 / (1.0 + exp(-linear_predictor));
  }
  const double weight = probability * (1.0 - probability);
  const double information_diagonal = genotype * genotype * weight;
  sums.information += information_diagonal;
  sums.adjustment_numerator += genotype * information_diagonal * (0.5 - probability);
  sums.score += genotype * (phenotype - probability);
  sums.deviance += phenotype > 0.5 ? -2.0 * log(probability) : -2.0 * log1p(-probability);
}

__device__ __forceinline__ ComponentSums reduce_components(ComponentSums sums) {
#pragma unroll
  for (int distance = 16; distance != 0; distance /= 2) {
    sums.information += __shfl_down_sync(0xffffffffU, sums.information, distance);
    sums.adjustment_numerator += __shfl_down_sync(0xffffffffU, sums.adjustment_numerator, distance);
    sums.score += __shfl_down_sync(0xffffffffU, sums.score, distance);
    sums.deviance += __shfl_down_sync(0xffffffffU, sums.deviance, distance);
  }
  return sums;
}

__device__ __forceinline__ Components finish_components(ComponentSums sums,
                                                        double non_active_deviance,
                                                        double minimum_variance) {
  const double adjustment = sums.adjustment_numerator / sums.information;
  const double penalized_deviance = non_active_deviance + sums.deviance - log(sums.information);
  const double score = sums.score + adjustment;
  const bool valid = isfinite(sums.information) && sums.information > minimum_variance &&
                     isfinite(penalized_deviance) && isfinite(score);
  return {sums.information, adjustment, penalized_deviance, score, valid};
}

}  // namespace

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
  const unsigned long long lane_index = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int warp_index = thread_index / warp_size;
  const unsigned int warp_lane_index = thread_index % warp_size;
  if (lane_index >= lane_count) {
    return;
  }

  const unsigned long long row_offset = lane_index * sample_count;
  const double lane_beta = beta[lane_index];
  ComponentSums sums{};
  for (unsigned long long sample_index = thread_index; sample_index < sample_count; sample_index += blockDim.x) {
    const unsigned long long element_index = row_offset + sample_index;
    if (active_sample_mask[element_index]) {
      accumulate_sample(sums, genotype[element_index], phenotype[element_index], offset[element_index], lane_beta);
    }
  }

  sums = reduce_components(sums);
  __shared__ ComponentSums warp_sums[maximum_warp_count];
  if (warp_lane_index == 0) {
    warp_sums[warp_index] = sums;
  }
  __syncthreads();

  if (warp_index != 0) {
    return;
  }
  const unsigned int active_warp_count = blockDim.x / warp_size;
  sums = reduce_components(warp_lane_index < active_warp_count ? warp_sums[warp_lane_index] : ComponentSums{});
  if (warp_lane_index != 0) {
    return;
  }

  const Components components = finish_components(sums, non_active_deviance[lane_index], minimum_variance[lane_index]);
  genotype_information[lane_index] = components.information;
  score_adjustment[lane_index] = components.adjustment;
  penalized_deviance[lane_index] = components.penalized_deviance;
  score[lane_index] = components.score;
  valid[lane_index] = components.valid;
}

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

// A compact update uses adjacent FP32 pairs, but the outer FP64 component
// kernel first reduces samples 0..31 and 32..63 separately. Match both trees.
struct OuterSample {
  double genotype;
  double phenotype;
  double offset;
  bool active;
};

__device__ __forceinline__ ComponentSums reduce_half(OuterSample sample, double beta) {
  ComponentSums sums{};
  if (sample.active) {
    accumulate_sample(sums, sample.genotype, sample.phenotype, sample.offset, beta);
  }
  return reduce_components(sums);
}

__device__ __forceinline__ double join_halves(double first, double second) {
  // The block reduction folds inactive warps (positive zeros) into each
  // partial before their final addition, including when a partial is -0.
  const double total = __dadd_rn(first, 0.0) + __dadd_rn(second, 0.0);
  return __shfl_sync(0xffffffffU, total, 0);
}

__device__ __forceinline__ Components compact_components(OuterSample first,
                                                         OuterSample second,
                                                         double beta,
                                                         double non_active_deviance,
                                                         double minimum_variance) {
  const ComponentSums left = reduce_half(first, beta);
  const ComponentSums right = reduce_half(second, beta);
  const ComponentSums totals = {join_halves(left.information, right.information),
                                join_halves(left.adjustment_numerator, right.adjustment_numerator),
                                join_halves(left.score, right.score),
                                join_halves(left.deviance, right.deviance)};
  return finish_components(totals, non_active_deviance, minimum_variance);
}

// Commit only a successful inner solve. Any increasing or invalid step rolls
// the entire outer iteration back to its initial beta, even after valid steps.
__device__ __forceinline__ bool update_beta(Sample first,
                                            Sample second,
                                            Components components,
                                            double threshold,
                                            int budget,
                                            double step_limit,
                                            double& beta) {
  double previous_step = __longlong_as_double(0x7ff0000000000000LL);
  double proposed_beta = beta;
  double score = components.score;
  double information = components.information;
  for (int iteration = 0; iteration < budget; ++iteration) {
    const double unscaled_step = score / information;
    const double magnitude = fabs(unscaled_step);
    if (magnitude > previous_step) {
      return false;
    }
    previous_step = magnitude;
    // Below the limit the scale is exactly one. Keep the XLA division
    // order for clipping, equality and unordered comparisons (NaN).
    double step = unscaled_step;
    if (!(magnitude < step_limit)) {
      const double ratio = magnitude / step_limit;
      const double scale = ratio < 1.0 ? 1.0 : ratio;
      step = score / (information * scale);
    }
    proposed_beta += step;
    const Contribution updated = reduce_samples(first, second, static_cast<float>(proposed_beta));
    score = updated.score + components.adjustment;
    information = updated.information;
    if (!isfinite(proposed_beta) || !isfinite(score) || !isfinite(information) || information <= 0.0) {
      return false;
    }
    if (fabs(score) < threshold) {
      break;
    }
  }
  beta = proposed_beta;
  return true;
}

}  // namespace

// Launch exactly one warp per 64-sample candidate. Every loop condition and
// branch around a warp shuffle is uniform across the warp.
extern "C" __global__ void solve_compact_pseudo_firth(const double* genotype,
                                                      const bool* active,
                                                      const double* offset,
                                                      const double* phenotype,
                                                      const double* initial_score_adjustment,
                                                      const double* initial_score,
                                                      const double* initial_information,
                                                      const double* initial_beta,
                                                      const double* tolerance,
                                                      const int* inner_budget,
                                                      const double* step_limit,
                                                      const int* outer_budget,
                                                      const double* non_active_deviance,
                                                      const double* minimum_variance,
                                                      const double* initial_penalized_deviance,
                                                      const bool* initial_valid,
                                                      double* beta_output,
                                                      double* information_output,
                                                      double* penalized_deviance_output,
                                                      bool* converged_output,
                                                      bool* failed_output) {
  const unsigned int candidate = blockIdx.x;
  double beta = initial_beta[candidate];
  Components components = {initial_information[candidate],
                           initial_score_adjustment[candidate],
                           initial_penalized_deviance[candidate],
                           initial_score[candidate],
                           initial_valid[candidate]};
  bool failed = !components.valid;
  bool converged = false;
  const int maximum_iterations = outer_budget[candidate];
  if (!failed && maximum_iterations > 0) {
    const unsigned long long row = 64ULL * candidate;
    const unsigned long long first_index = row + 2ULL * threadIdx.x;
    const unsigned long long second_index = first_index + 1;
    const Sample first = {static_cast<float>(genotype[first_index]),
                          static_cast<float>(phenotype[first_index]),
                          static_cast<float>(offset[first_index]),
                          active[first_index]};
    const Sample second = {static_cast<float>(genotype[second_index]),
                           static_cast<float>(phenotype[second_index]),
                           static_cast<float>(offset[second_index]),
                           active[second_index]};
    const unsigned long long left_index = row + threadIdx.x;
    const unsigned long long right_index = left_index + 32;
    const OuterSample left = {genotype[left_index], phenotype[left_index], offset[left_index], active[left_index]};
    const OuterSample right = {genotype[right_index], phenotype[right_index], offset[right_index], active[right_index]};
    const double threshold = tolerance[candidate];
    const int budget = inner_budget[candidate];
    const double limit = step_limit[candidate];
    const double inactive_deviance = non_active_deviance[candidate];
    const double minimum = minimum_variance[candidate];
    double previous_beta = 0.0;
    for (int iteration = 0; iteration < maximum_iterations; ++iteration) {
      const int outer_iteration = iteration + 1;
      if (outer_iteration == 14) {
        previous_beta = beta;
      }
      failed = !components.valid || (outer_iteration == 15 && fabs(beta - previous_beta) > 0.1);
      if (outer_iteration >= 2 && fabs(components.score) < threshold) {
        converged = !failed;
        break;
      }
      failed = failed || !update_beta(first, second, components, threshold, budget, limit, beta);
      components = compact_components(left, right, beta, inactive_deviance, minimum);
      if (failed) {
        break;
      }
    }
  }
  if (threadIdx.x == 0) {
    beta_output[candidate] = beta;
    information_output[candidate] = components.information;
    penalized_deviance_output[candidate] = components.penalized_deviance;
    converged_output[candidate] = converged;
    failed_output[candidate] = failed || !components.valid;
  }
}
