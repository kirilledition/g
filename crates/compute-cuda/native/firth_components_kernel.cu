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

// Each warp publishes one partial for the first warp to finish.
constexpr unsigned int warp_size = 32;
constexpr unsigned int maximum_warp_count = 256 / warp_size;

__device__ __forceinline__ void collect_partials(const double* genotype,
                                                 const bool* active_sample_mask,
                                                 const double* offset,
                                                 const double* phenotype,
                                                 unsigned long long sample_count,
                                                 double lane_beta,
                                                 ComponentSums* warp_sums,
                                                 unsigned int thread_index) {
  const unsigned int warp_index = thread_index / warp_size;
  const unsigned int warp_lane_index = thread_index % warp_size;
  const unsigned long long row_offset = blockIdx.x * sample_count;

  ComponentSums sums{};
  for (unsigned long long sample_index = thread_index; sample_index < sample_count; sample_index += blockDim.x) {
    const unsigned long long element_index = row_offset + sample_index;
    if (active_sample_mask[element_index]) {
      accumulate_sample(sums, genotype[element_index], phenotype[element_index], offset[element_index], lane_beta);
    }
  }

  sums = reduce_components(sums);

  if (warp_lane_index == 0) {
    warp_sums[warp_index] = sums;
  }
  __syncthreads();
}

__device__ __forceinline__ ComponentSums finish_partials(const ComponentSums* warp_sums, unsigned int warp_lane_index) {
  const unsigned int active_warp_count = blockDim.x / warp_size;
  return reduce_components(warp_lane_index < active_warp_count ? warp_sums[warp_lane_index] : ComponentSums{});
}

__device__ __forceinline__ Components block_components(const double* genotype,
                                                       const bool* active,
                                                       const double* offset,
                                                       const double* phenotype,
                                                       unsigned long long sample_count,
                                                       double beta,
                                                       double non_active_deviance,
                                                       double minimum_variance) {
  __shared__ ComponentSums warp_sums[maximum_warp_count];
  collect_partials(genotype, active, offset, phenotype, sample_count, beta, warp_sums, threadIdx.x);
  // All threads make the same stopping decision. This barrier also keeps
  // reuse of the partial sums after warp zero has read them.
  __shared__ Components result;
  if (threadIdx.x < warp_size) {
    const ComponentSums sums = finish_partials(warp_sums, threadIdx.x);
    if (threadIdx.x == 0) {
      result = finish_components(sums, non_active_deviance, minimum_variance);
    }
  }
  __syncthreads();
  return result;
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
  const unsigned long long lane_index = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int warp_index = thread_index / warp_size;
  const unsigned int warp_lane_index = thread_index % warp_size;
  if (lane_index >= lane_count) {
    return;
  }
  __shared__ ComponentSums warp_sums[maximum_warp_count];
  collect_partials(genotype,
                   active_sample_mask,
                   offset,
                   phenotype,
                   sample_count,
                   beta[lane_index],
                   warp_sums,
                   thread_index);
  if (warp_index != 0) {
    return;
  }
  const ComponentSums sums = finish_partials(warp_sums, warp_lane_index);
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
  // The solver needs this exact PTX rounding mode for bitwise convergence checks.
  // NOLINTNEXTLINE(portability-no-assembler)
  asm("rcp.approx.f32 %0, %1;" : "=f"(probability) : "f"(denominator));
  const float weight = probability * (1.0F - probability);
  // Preserve JAX's masking order, including nonfinite genotype times zero.
  const float score = sample.active ? sample.genotype * (sample.phenotype - probability) : 0.0F;
  const float information = (sample.genotype * sample.genotype) * (sample.active ? weight : 0.0F);
  return {static_cast<double>(score), static_cast<double>(information)};
}

__device__ __forceinline__ Contribution reduce_contributions(Contribution sums) {
#pragma unroll
  for (int distance = 16; distance != 0; distance /= 2) {
    sums.score += __shfl_down_sync(0xffffffffU, sums.score, distance);
    sums.information += __shfl_down_sync(0xffffffffU, sums.information, distance);
  }
  return sums;
}

__device__ __forceinline__ Contribution reduce_samples(Sample first, Sample second, float beta) {
  const Contribution left = evaluate_sample(first, beta);
  const Contribution right = evaluate_sample(second, beta);
  double score = left.score + right.score;
  double information = left.information + right.information;
  const Contribution sums = reduce_contributions({score, information});
  return {__shfl_sync(0xffffffffU, sums.score, 0), __shfl_sync(0xffffffffU, sums.information, 0)};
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

// XLA 0.11 on V100 reduces at most 16 samples per logical thread,
// in consecutive groups of four, two or one according to row alignment.
// Match its reduction tree even when a row needs more than one logical
// thread per physical thread. The FFI restricts dense rows to 32 warps.
struct DenseSamples {
  static constexpr bool compact = false;
  const double* genotype;
  const bool* active;
  const double* offset;
  const double* phenotype;
  unsigned int count;

  __device__ __forceinline__ Contribution logistic(float beta) const {
    const unsigned int lanes = ((count + 511) / 512) * 32;
    const unsigned int group = count % 4 == 0 ? 4 : (count % 2 == 0 ? 2 : 1);
    const unsigned long long row = static_cast<unsigned long long>(blockIdx.x) * count;
    __shared__ Contribution partials[32];
    const unsigned int warp_lane = threadIdx.x % 32;
    for (unsigned int lane = threadIdx.x; lane < lanes; lane += blockDim.x) {
      Contribution sums{};
      for (unsigned int base = lane * group; base < count; base += lanes * group) {
        for (unsigned int position = 0; position < group; ++position) {
          const unsigned long long index = row + base + position;
          const Sample sample = {static_cast<float>(genotype[index]),
                                 static_cast<float>(phenotype[index]),
                                 static_cast<float>(offset[index]),
                                 active[index]};
          const Contribution value = evaluate_sample(sample, beta);
          sums.score += value.score;
          sums.information += value.information;
        }
      }
      sums = reduce_contributions(sums);
      if (warp_lane == 0) {
        partials[lane / 32] = sums;
      }
    }
    __syncthreads();
    __shared__ Contribution total;
    if (threadIdx.x < 32) {
      const Contribution sums = reduce_contributions(warp_lane < lanes / 32 ? partials[warp_lane] : Contribution{});
      if (warp_lane == 0) {
        total = sums;
      }
    }
    // Separate storage keeps the next iteration from reusing a partial
    // before warp zero has finished reading it.
    __syncthreads();
    return total;
  }

  __device__ __forceinline__ Components evaluate(double beta, double inactive, double minimum) const {
    return block_components(genotype, active, offset, phenotype, count, beta, inactive, minimum);
  }
};

struct CompactSamples {
  static constexpr bool compact = true;
  Sample first;
  Sample second;
  OuterSample left;
  OuterSample right;

  __device__ __forceinline__ Contribution logistic(float beta) const { return reduce_samples(first, second, beta); }

  __device__ __forceinline__ Components evaluate(double beta, double inactive, double minimum) const {
    return compact_components(left, right, beta, inactive, minimum);
  }
};

// The dense JAX program uses a constant limit and multiplies by its
// reciprocal. Compact batches receive the limit as a dynamic operand.
__device__ __forceinline__ double clipped_step(double score, double information, double limit, bool compact) {
  const double raw = score / information;
  const double magnitude = fabs(raw);
  if (magnitude < limit) {
    return raw;
  }
  const double ratio = compact ? magnitude / limit : magnitude * (1.0 / limit);
  const double scale = ratio < 1.0 ? 1.0 : ratio;
  return score / (information * scale);
}

// Commit only a successful inner solve. Any increasing or invalid step rolls
// the entire outer iteration back to its initial beta, even after valid steps.
template <class Samples>
__device__ __forceinline__ bool update_beta(const Samples& samples,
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
    proposed_beta += clipped_step(score, information, step_limit, Samples::compact);
    const Contribution updated = samples.logistic(static_cast<float>(proposed_beta));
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

template <class Samples>
__device__ __forceinline__ void iterate_pseudo(const Samples& samples,
                                               double threshold,
                                               int budget,
                                               double limit,
                                               double inactive_deviance,
                                               double minimum,
                                               int maximum_iterations,
                                               double& beta,
                                               Components& components,
                                               bool& converged,
                                               bool& failed) {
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
    failed = failed || !update_beta(samples, components, threshold, budget, limit, beta);
    components = samples.evaluate(beta, inactive_deviance, minimum);
    if (failed) {
      break;
    }
  }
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
    const CompactSamples samples = {first, second, left, right};
    iterate_pseudo(samples,
                   tolerance[candidate],
                   inner_budget[candidate],
                   step_limit[candidate],
                   non_active_deviance[candidate],
                   minimum_variance[candidate],
                   maximum_iterations,
                   beta,
                   components,
                   converged,
                   failed);
  }
  if (threadIdx.x == 0) {
    beta_output[candidate] = beta;
    information_output[candidate] = components.information;
    penalized_deviance_output[candidate] = components.penalized_deviance;
    converged_output[candidate] = converged;
    failed_output[candidate] = failed || !components.valid;
  }
}

extern "C" __global__ void solve_dense_pseudo_firth(const double* genotype,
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
                                                    bool* failed_output,
                                                    unsigned long long sample_count) {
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
    const DenseSamples samples = {genotype, active, offset, phenotype, static_cast<unsigned int>(sample_count)};
    iterate_pseudo(samples,
                   tolerance[candidate],
                   inner_budget[candidate],
                   step_limit[candidate],
                   non_active_deviance[candidate],
                   minimum_variance[candidate],
                   maximum_iterations,
                   beta,
                   components,
                   converged,
                   failed);
  }
  if (threadIdx.x == 0) {
    beta_output[candidate] = beta;
    information_output[candidate] = components.information;
    penalized_deviance_output[candidate] = components.penalized_deviance;
    converged_output[candidate] = converged;
    failed_output[candidate] = failed || !components.valid;
  }
}

// The compact and Newton kernels share the parameter and result layouts.
// For Newton the inner budget limits line-search attempts, including the
// original step. Every thread in a block sees the same candidate state.
extern "C" __global__ void solve_newton_firth(const double* genotype,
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
                                              bool* failed_output,
                                              unsigned long long sample_count) {
  static_cast<void>(initial_score_adjustment);
  const unsigned int candidate = blockIdx.x;
  double beta = initial_beta[candidate];
  double information = initial_information[candidate];
  double score = initial_score[candidate];
  double penalized_deviance = initial_penalized_deviance[candidate];
  bool failed = !initial_valid[candidate];
  bool converged = false;
  const int maximum_iterations = outer_budget[candidate];
  const int maximum_attempts = inner_budget[candidate];
  const double threshold = tolerance[candidate];
  const double limit = step_limit[candidate];
  const double inactive_deviance = non_active_deviance[candidate];
  const double minimum = minimum_variance[candidate];

  for (int iteration = 0; !failed && iteration < maximum_iterations; ++iteration) {
    if (iteration >= 1 && fabs(score) < threshold) {
      converged = true;
      break;
    }
    double step = clipped_step(score, information, limit, sample_count == 64);
    // Only commit strictly improving, valid proposals. Invalid components
    // end the search immediately and leave the previous state intact.
    bool accepted = false;
    for (int attempt = 0; attempt < maximum_attempts; ++attempt) {
      if (attempt > 0) {
        step = __dmul_rn(step, 0.5);
      }
      const double candidate_beta = beta + step;
      const Components proposal = block_components(genotype,
                                                   active,
                                                   offset,
                                                   phenotype,
                                                   sample_count,
                                                   candidate_beta,
                                                   inactive_deviance,
                                                   minimum);
      if (!proposal.valid) {
        break;
      }
      if (proposal.penalized_deviance < penalized_deviance) {
        beta = candidate_beta;
        information = proposal.information;
        score = proposal.score;
        penalized_deviance = proposal.penalized_deviance;
        accepted = true;
        break;
      }
    }
    failed = !accepted;
  }

  if (threadIdx.x == 0) {
    beta_output[candidate] = beta;
    information_output[candidate] = information;
    penalized_deviance_output[candidate] = penalized_deviance;
    converged_output[candidate] = converged;
    failed_output[candidate] = failed;
  }
}
