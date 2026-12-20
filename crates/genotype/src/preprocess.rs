//! Host-side genotype preprocessing shared by native readers.

use g_genotype_contracts::{ChunkOutputStatistics, NullableFloat32Column};

use crate::common::{ChunkComputeStatistics, ChunkStatisticsPolicy, ChunkStats, DosageSummary, Packed8RawStatistics};
use crate::error::{GenotypeError, GenotypeResult};

const RARE_SPARSE_FIRTH_MINOR_ALLELE_COUNT_THRESHOLD: u64 = 50;
const MAXIMUM_PACKED8_RAW_DOSAGE: u64 = 510;
const MAXIMUM_PACKED8_RAW_DOSAGE_SQUARE: u64 = MAXIMUM_PACKED8_RAW_DOSAGE * MAXIMUM_PACKED8_RAW_DOSAGE;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SparseCandidateCounts {
    pub(crate) zero_count: i32,
    pub(crate) homozygous_alternate_count: i32,
    pub(crate) below_minor_allele_limit: bool,
}

impl From<DosageSummary> for SparseCandidateCounts {
    fn from(summary: DosageSummary) -> Self {
        Self {
            zero_count: summary.zero_count,
            homozygous_alternate_count: summary.homozygous_alternate_count,
            below_minor_allele_limit: summary.low_minor_allele_count,
        }
    }
}

pub(crate) fn has_low_minor_allele_count(raw_dosage_sum: u64, observation_count: i32, denominator: u32) -> bool {
    // The decoder validates diploid calls and bounds the selected count by
    // i32::MAX. Even 2 * i32::MAX * u32::MAX fits in u64. Compare before
    // conversion to f64, which can erase one unit in the flipped count.
    let count = u64::try_from(observation_count).expect("observation count is nonnegative");
    let scale = u64::from(denominator);
    let raw_reference_sum = 2 * count * scale - raw_dosage_sum;
    raw_dosage_sum.min(raw_reference_sum) < RARE_SPARSE_FIRTH_MINOR_ALLELE_COUNT_THRESHOLD * scale
}

pub(crate) fn packed8_dosage_is_constant(raw_sum: u64, raw_square_sum: u64, observation_count: i32) -> bool {
    // The two integer moments are already available on both host and device.
    // Their products can exceed u64 even though each moment fits individually.
    let count = u128::try_from(observation_count).expect("observation count is nonnegative");
    count > 0 && count * u128::from(raw_square_sum) == u128::from(raw_sum).pow(2)
}

struct OutputVariantStatistics {
    allele_one_frequency: f32,
    info_score: f32,
    info_score_is_valid: bool,
}

#[must_use]
pub(crate) fn build_empty_chunk_stats(
    selected_variant_count: usize,
    statistics_policy: ChunkStatisticsPolicy,
) -> ChunkStats {
    ChunkStats {
        output: ChunkOutputStatistics {
            allele_one_frequency: vec![0.0_f32; selected_variant_count],
            observation_count: vec![0_i32; selected_variant_count],
            info_score: NullableFloat32Column {
                values: vec![0.0_f32; selected_variant_count],
                validity_bytes: vec![0_u8; selected_variant_count.div_ceil(8)],
            },
        },
        compute: ChunkComputeStatistics {
            genotype_mean: vec![0.0_f32; selected_variant_count],
            imputed_dosage_square_sum: statistics_policy
                .retain_imputed_dosage_square_sum
                .then(|| vec![0.0_f32; selected_variant_count]),
            sparse_candidate_mask: statistics_policy
                .collect_sparse_candidate_mask
                .then(|| vec![false; selected_variant_count]),
        },
    }
}

// This consumes one decode's statistics buffers and retains f64 moments
// until the completed output and compute columns are narrowed to f32.
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn build_chunk_stats_from_summaries(
    mut dosage_sum: Vec<f64>,
    mut dosage_square_sum: Vec<f64>,
    observation_count: Vec<i32>,
    constant_dosage: &[bool],
    sparse_candidate_counts: Option<Vec<SparseCandidateCounts>>,
    selected_sample_count: usize,
    statistics_policy: ChunkStatisticsPolicy,
) -> GenotypeResult<ChunkStats> {
    let selected_variant_count = observation_count.len();
    validate_summary_length("dosage sum", dosage_sum.len(), selected_variant_count)?;
    validate_summary_length("dosage square sum", dosage_square_sum.len(), selected_variant_count)?;
    validate_summary_length("constant dosage", constant_dosage.len(), selected_variant_count)?;
    let selected_sample_count_i32 = checked_selected_sample_count(selected_sample_count)?;
    let mut allele_one_frequency = Vec::with_capacity(selected_variant_count);
    let mut info_score = NullableFloat32Column {
        values: Vec::with_capacity(selected_variant_count),
        validity_bytes: Vec::with_capacity(selected_variant_count.div_ceil(8)),
    };
    let mut sparse_candidate_mask =
        statistics_policy.collect_sparse_candidate_mask.then(|| Vec::with_capacity(selected_variant_count));
    if statistics_policy.collect_sparse_candidate_mask != sparse_candidate_counts.is_some() {
        return Err(GenotypeError::InvalidInput(
            "Sparse candidate count buffers do not match the requested statistics policy.".to_string(),
        ));
    }
    if let Some(counts) = &sparse_candidate_counts {
        validate_summary_length("sparse candidate count", counts.len(), selected_variant_count)?;
    }

    for variant_index in 0..selected_variant_count {
        let count = observation_count[variant_index];
        if count <= 0 {
            allele_one_frequency.push(0.0);
            dosage_sum[variant_index] = 0.0;
            if statistics_policy.retain_imputed_dosage_square_sum {
                dosage_square_sum[variant_index] = 0.0;
            }
            info_score.push(0.0, false);
            if let Some(sparse_candidate_mask) = sparse_candidate_mask.as_mut() {
                sparse_candidate_mask.push(false);
            }
            continue;
        }

        let count_float = f64::from(count);
        let dosage_mean = dosage_sum[variant_index] / count_float;
        let observed_dosage_square_sum = dosage_square_sum[variant_index];
        if statistics_policy.retain_imputed_dosage_square_sum {
            let missing_count = selected_sample_count_i32.checked_sub(count).ok_or_else(|| {
                GenotypeError::InvalidInput(format!(
                    "Variant observation count {count} exceeds selected sample count {selected_sample_count_i32}."
                ))
            })?;
            let missing_count_float = f64::from(missing_count);
            dosage_square_sum[variant_index] =
                observed_dosage_square_sum + (missing_count_float * dosage_mean * dosage_mean);
        }
        let output_statistics = calculate_output_variant_statistics(
            dosage_sum[variant_index],
            observed_dosage_square_sum,
            count_float,
            dosage_mean,
            constant_dosage[variant_index],
        );
        allele_one_frequency.push(output_statistics.allele_one_frequency);
        info_score.push(output_statistics.info_score, output_statistics.info_score_is_valid);
        if let (Some(sparse_candidate_mask), Some(candidate_rows)) =
            (sparse_candidate_mask.as_mut(), &sparse_candidate_counts)
        {
            let candidate = candidate_rows[variant_index];
            let regenie_flipped_zero_count = if dosage_sum[variant_index] > count_float {
                candidate.homozygous_alternate_count
            } else {
                candidate.zero_count
            };
            // Missing calls receive a nonzero mean on polymorphic rows.
            // Packed8 alternate counts are an upper bound, refined on the
            // selected candidate rows before applying the carrier threshold.
            let sparse = 2 * i64::from(regenie_flipped_zero_count) >= i64::from(selected_sample_count_i32);
            sparse_candidate_mask.push(sparse && candidate.below_minor_allele_limit);
        }
        dosage_sum[variant_index] = dosage_mean;
    }

    // Means and imputed square sums are bounded by diploid dosage and the
    // validated i32 sample count; only the completed compute columns use f32.
    #[allow(clippy::cast_possible_truncation)]
    let genotype_mean = dosage_sum.into_iter().map(|value| value as f32).collect();
    #[allow(clippy::cast_possible_truncation)]
    let imputed_dosage_square_sum = statistics_policy
        .retain_imputed_dosage_square_sum
        .then(|| dosage_square_sum.into_iter().map(|value| value as f32).collect());

    Ok(ChunkStats {
        output: ChunkOutputStatistics { allele_one_frequency, observation_count, info_score },
        compute: ChunkComputeStatistics { genotype_mean, imputed_dosage_square_sum, sparse_candidate_mask },
    })
}

impl Packed8RawStatistics {
    /// Validate device status and build exact output-facing packed8 statistics.
    ///
    /// # Errors
    ///
    /// Returns an error when a device row failed, column lengths differ, the
    /// selected sample count exceeds the output domain, or integer summaries
    /// exceed the bounds implied by the selected sample count.
    pub fn into_output_statistics(self) -> GenotypeResult<ChunkOutputStatistics> {
        let Self { dosage_sums, dosage_square_sums, statuses, selected_sample_count } = self;
        let variant_count = statuses.len();
        validate_summary_length("packed8 dosage sum", dosage_sums.len(), variant_count)?;
        validate_summary_length("packed8 dosage square sum", dosage_square_sums.len(), variant_count)?;
        if let Some((variant_index, status)) = statuses.iter().copied().enumerate().find(|(_, status)| *status != 0) {
            return Err(GenotypeError::InvalidInput(format!(
                "Compressed packed8 device row {variant_index} failed with status 0x{status:08x}."
            )));
        }
        let output_observation_count = checked_selected_sample_count(selected_sample_count)?;
        let bound_sample_count = u64::try_from(selected_sample_count).map_err(|_| {
            GenotypeError::InvalidInput(format!(
                "Selected sample count {selected_sample_count} exceeds the supported u64 statistics range."
            ))
        })?;
        let maximum_dosage_sum = bound_sample_count
            .checked_mul(MAXIMUM_PACKED8_RAW_DOSAGE)
            .ok_or_else(|| GenotypeError::InvalidInput("Packed8 dosage-sum bound overflowed u64.".to_string()))?;
        let maximum_dosage_square_sum =
            bound_sample_count.checked_mul(MAXIMUM_PACKED8_RAW_DOSAGE_SQUARE).ok_or_else(|| {
                GenotypeError::InvalidInput("Packed8 dosage-square-sum bound overflowed u64.".to_string())
            })?;
        let mut allele_one_frequency = Vec::with_capacity(variant_count);
        let observation_count = vec![output_observation_count; variant_count];
        let mut info_score = NullableFloat32Column {
            values: Vec::with_capacity(variant_count),
            validity_bytes: Vec::with_capacity(variant_count.div_ceil(8)),
        };
        for (variant_index, (raw_dosage_sum, raw_dosage_square_sum)) in
            dosage_sums.into_iter().zip(dosage_square_sums).enumerate()
        {
            if raw_dosage_sum > maximum_dosage_sum || raw_dosage_square_sum > maximum_dosage_square_sum {
                return Err(GenotypeError::InvalidInput(format!(
                    "Compressed packed8 device row {variant_index} returned summaries outside the selected-sample bounds."
                )));
            }
            if output_observation_count == 0 {
                allele_one_frequency.push(0.0);
                info_score.push(0.0, false);
                continue;
            }
            // The enforced i32 sample bound keeps both integer totals exactly
            // representable in f64. INFO subtracts large nearby moments, so
            // narrow only the final output columns, never the moments.
            #[allow(clippy::cast_precision_loss)]
            let dosage_sum = raw_dosage_sum as f64 / 255.0;
            #[allow(clippy::cast_precision_loss)]
            let dosage_square_sum = raw_dosage_square_sum as f64 / (255.0 * 255.0);
            let count_float = f64::from(output_observation_count);
            let dosage_mean = dosage_sum / count_float;
            let output_statistics = calculate_output_variant_statistics(
                dosage_sum,
                dosage_square_sum,
                count_float,
                dosage_mean,
                packed8_dosage_is_constant(raw_dosage_sum, raw_dosage_square_sum, output_observation_count),
            );
            allele_one_frequency.push(output_statistics.allele_one_frequency);
            info_score.push(output_statistics.info_score, output_statistics.info_score_is_valid);
        }
        Ok(ChunkOutputStatistics { allele_one_frequency, observation_count, info_score })
    }
}

#[inline]
fn calculate_output_variant_statistics(
    dosage_sum: f64,
    observed_dosage_square_sum: f64,
    count_float: f64,
    dosage_mean: f64,
    constant_dosage: bool,
) -> OutputVariantStatistics {
    let allele_one_frequency = dosage_mean / 2.0;
    // Independently rounded moments can manufacture variance even for one
    // observation. Only exact equality of the selected raw dosages forces zero.
    let variance_numerator =
        if constant_dosage { 0.0 } else { (observed_dosage_square_sum - (dosage_sum * dosage_mean)).max(0.0) };
    // INFO is defined on observed genotype calls. Missing calls are mean
    // imputed for association input, not the Hardy-Weinberg denominator.
    let expected_variance_numerator = count_float * 2.0 * allele_one_frequency * (1.0 - allele_one_frequency);
    let (info_score, info_score_is_valid) = if expected_variance_numerator > 0.0 {
        ((variance_numerator / expected_variance_numerator).clamp(0.0, 1.0), true)
    } else {
        (0.0, false)
    };
    // Both output statistics are bounded to [0, 1]; preserve f64 throughout
    // cancellation-sensitive variance and Hardy-Weinberg calculations.
    #[allow(clippy::cast_possible_truncation)]
    let output_statistics = OutputVariantStatistics {
        allele_one_frequency: allele_one_frequency as f32,
        info_score: info_score as f32,
        info_score_is_valid,
    };
    output_statistics
}

fn checked_selected_sample_count(selected_sample_count: usize) -> GenotypeResult<i32> {
    i32::try_from(selected_sample_count).map_err(|_| {
        GenotypeError::InvalidInput(format!(
            "Selected sample count {selected_sample_count} exceeds the supported i32 statistics range."
        ))
    })
}

fn validate_summary_length(name: &str, observed: usize, expected: usize) -> GenotypeResult<()> {
    if observed != expected {
        return Err(GenotypeError::InvalidInput(format!("{name} contains {observed} values, expected {expected}.")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::common::{ChunkStatisticsPolicy, Packed8RawStatistics};

    use super::{SparseCandidateCounts, build_chunk_stats_from_summaries, has_low_minor_allele_count};

    const COMPLETE_STATISTICS_POLICY: ChunkStatisticsPolicy =
        ChunkStatisticsPolicy { retain_imputed_dosage_square_sum: true, collect_sparse_candidate_mask: true };

    #[test]
    fn minor_allele_count_boundary_is_exact_even_for_widest_probabilities_and_largest_cohort() {
        let scale = u64::from(u32::MAX);
        let total = 2 * u64::from(i32::MAX.unsigned_abs()) * scale;
        for raw_count in [50 * scale - 1, 50 * scale, 50 * scale + 1] {
            for raw_dosage_sum in [raw_count, total - raw_count] {
                assert_eq!(has_low_minor_allele_count(raw_dosage_sum, i32::MAX, u32::MAX), raw_count < 50 * scale);
            }
        }
    }

    #[test]
    fn chunk_stats_compute_means_info_and_sparse_candidates() {
        let statistics = build_chunk_stats_from_summaries(
            vec![1.0, 4.0],
            vec![1.0, 8.0],
            vec![3, 3],
            &[false, false],
            Some(vec![
                SparseCandidateCounts { zero_count: 2, homozygous_alternate_count: 0, below_minor_allele_limit: true },
                SparseCandidateCounts { zero_count: 1, homozygous_alternate_count: 2, below_minor_allele_limit: true },
            ]),
            3,
            COMPLETE_STATISTICS_POLICY,
        )
        .expect("variant-major summaries should build chunk statistics");

        assert!((statistics.output.allele_one_frequency[0] - (1.0 / 6.0)).abs() < 1.0e-6);
        assert!((statistics.output.allele_one_frequency[1] - (2.0 / 3.0)).abs() < 1.0e-6);
        assert_eq!(statistics.output.observation_count, vec![3, 3]);
        assert_eq!(statistics.output.info_score.validity_bytes, vec![0b11]);
        assert!((statistics.output.info_score.values[0] - 0.8).abs() < 1.0e-6);
        assert!((statistics.output.info_score.values[1] - 1.0).abs() < 1.0e-6);
        assert!((statistics.compute.genotype_mean[0] - (1.0 / 3.0)).abs() < 1.0e-6);
        assert!((statistics.compute.genotype_mean[1] - (4.0 / 3.0)).abs() < 1.0e-6);
        assert_eq!(statistics.compute.imputed_dosage_square_sum, Some(vec![1.0, 8.0]));
        assert_eq!(statistics.compute.sparse_candidate_mask, Some(vec![true, true]));
    }

    #[test]
    fn chunk_stats_handle_unobserved_variants() {
        let statistics = build_chunk_stats_from_summaries(
            vec![0.0],
            vec![0.0],
            vec![0],
            &[false],
            Some(vec![SparseCandidateCounts::default()]),
            4,
            COMPLETE_STATISTICS_POLICY,
        )
        .expect("unobserved variant summaries should build chunk statistics");

        assert_eq!(statistics.output.allele_one_frequency, vec![0.0]);
        assert_eq!(statistics.output.info_score.values, vec![0.0]);
        assert_eq!(statistics.output.info_score.validity_bytes, vec![0]);
        assert_eq!(statistics.compute.genotype_mean, vec![0.0]);
        assert_eq!(statistics.compute.imputed_dosage_square_sum, Some(vec![0.0]));
        assert_eq!(statistics.compute.sparse_candidate_mask, Some(vec![false]));
    }

    #[test]
    fn chunk_stats_use_observed_count_for_info_and_impute_square_sum() {
        let statistics = build_chunk_stats_from_summaries(
            vec![1.0],
            vec![1.0],
            vec![2],
            &[false],
            None,
            4,
            ChunkStatisticsPolicy { retain_imputed_dosage_square_sum: true, collect_sparse_candidate_mask: false },
        )
        .expect("partly observed variant summaries should build chunk statistics");

        assert_eq!(statistics.compute.genotype_mean, vec![0.5]);
        assert_eq!(statistics.compute.imputed_dosage_square_sum, Some(vec![1.5]));
        assert!((statistics.output.info_score.values[0] - (2.0 / 3.0)).abs() < 1.0e-6);
        assert_eq!(statistics.output.info_score.validity_bytes, vec![1]);
    }

    #[test]
    fn chunk_stats_reject_mismatched_summary_shapes_and_policies() {
        let shape_error = build_chunk_stats_from_summaries(
            vec![],
            vec![0.0],
            vec![0],
            &[false],
            None,
            1,
            ChunkStatisticsPolicy { retain_imputed_dosage_square_sum: false, collect_sparse_candidate_mask: false },
        )
        .expect_err("mismatched dosage sums should fail");
        assert!(shape_error.to_string().contains("dosage sum contains 0 values, expected 1"));

        let policy_error = build_chunk_stats_from_summaries(
            vec![0.0],
            vec![0.0],
            vec![1],
            &[true],
            Some(vec![SparseCandidateCounts::default()]),
            1,
            ChunkStatisticsPolicy { retain_imputed_dosage_square_sum: false, collect_sparse_candidate_mask: false },
        )
        .expect_err("unrequested sparse summaries should fail");
        assert!(policy_error.to_string().contains("do not match the requested statistics policy"));
    }

    #[test]
    fn packed8_raw_statistics_validate_device_status_and_bounds() {
        let output = Packed8RawStatistics {
            dosage_sums: vec![510],
            dosage_square_sums: vec![260_100],
            statuses: vec![0],
            selected_sample_count: 1,
        }
        .into_output_statistics()
        .expect("bounded packed8 summaries should convert");
        assert_eq!(output.allele_one_frequency, vec![1.0]);
        assert_eq!(output.observation_count, vec![1]);
        assert_eq!(output.info_score.validity_bytes, vec![0]);

        let status_error = Packed8RawStatistics {
            dosage_sums: vec![0],
            dosage_square_sums: vec![0],
            statuses: vec![7],
            selected_sample_count: 1,
        }
        .into_output_statistics()
        .expect_err("nonzero device status should fail");
        assert!(status_error.to_string().contains("status 0x00000007"));

        let bound_error = Packed8RawStatistics {
            dosage_sums: vec![511],
            dosage_square_sums: vec![0],
            statuses: vec![0],
            selected_sample_count: 1,
        }
        .into_output_statistics()
        .expect_err("out-of-range device summary should fail");
        assert!(bound_error.to_string().contains("outside the selected-sample bounds"));
    }

    #[test]
    fn packed8_constant_info_uses_both_device_moments_before_scaling() {
        // Three calls of 129 and three calls of 128,129,130 have identical means.
        let output = Packed8RawStatistics {
            dosage_sums: vec![387, 387, 0, 1530],
            dosage_square_sums: vec![49_923, 49_925, 0, 780_300],
            statuses: vec![0; 4],
            selected_sample_count: 3,
        }
        .into_output_statistics()
        .expect("exact packed8 moments should convert");
        assert_eq!(output.info_score.validity_bytes, [0b0011]);
        assert_eq!(output.info_score.values[0].to_bits(), 0);
        assert_eq!(output.info_score.values[1].to_bits(), (4.0_f32 / 147_447.0).to_bits());
    }

    #[test]
    fn packed8_output_statistics_preserve_rare_variant_info_in_both_allele_orientations() {
        let sample_count = 500_000_u32;
        let output = Packed8RawStatistics {
            dosage_sums: vec![255, u64::from(sample_count) * 510 - 255, 0, u64::from(sample_count) * 510],
            dosage_square_sums: vec![
                65_025,
                u64::from(sample_count - 1) * 260_100 + 65_025,
                0,
                u64::from(sample_count) * 260_100,
            ],
            statuses: vec![0; 4],
            selected_sample_count: usize::try_from(sample_count).expect("sample count should fit usize"),
        }
        .into_output_statistics()
        .expect("large packed8 integer summaries should convert");

        // One heterozygous call among homozygous calls has this analytical
        // observed variance / Hardy-Weinberg variance, independent of allele.
        let expected_info = 2.0 * f64::from(sample_count - 1) / f64::from(2 * sample_count - 1);
        for variant_index in 0..2 {
            assert!((f64::from(output.info_score.values[variant_index]) - expected_info).abs() < 3.0e-8);
        }
        assert_eq!(output.info_score.values[0].to_bits(), output.info_score.values[1].to_bits());
        assert_eq!(output.info_score.validity_bytes, vec![0b0011]);
        assert_eq!(output.allele_one_frequency[2..], [0.0, 1.0]);
        assert!(output.allele_one_frequency.iter().all(|frequency| (0.0..=1.0).contains(frequency)));
    }

    #[test]
    fn packed8_monomorphic_output_stays_bounded_at_maximum_sample_count() {
        let sample_count = u64::try_from(i32::MAX).expect("positive sample limit should fit u64");
        let output = Packed8RawStatistics {
            dosage_sums: vec![sample_count * 510],
            dosage_square_sums: vec![sample_count * 260_100],
            statuses: vec![0],
            selected_sample_count: usize::try_from(sample_count).expect("sample count should fit usize"),
        }
        .into_output_statistics()
        .expect("maximum supported sample count should preserve bounded summaries");
        assert_eq!(output.allele_one_frequency, vec![1.0]);
        assert_eq!(output.info_score.values, vec![0.0]);
        assert_eq!(output.info_score.validity_bytes, vec![0]);
    }
}
