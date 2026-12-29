use std::mem::MaybeUninit;

use crate::common::{BINARY_EIGHT_BIT_RECIPROCAL, DosageSummary, SparseCandidateCounts};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;

const PRESENT_DIPLOID_BYTE_GROUP: [u8; 16] = [2_u8; 16];

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn bgen_avx2_enabled() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct EightBitRawIntegerSummary {
    raw_dosage_total: i64,
    raw_dosage_square_total: u64,
    selected_observation_count: i32,
    zero_count: i32,
    homozygous_alternate_count: i32,
    collect_sparse_candidate_counts: bool,
}

impl EightBitRawIntegerSummary {
    pub(super) fn new(collect_sparse_candidate_counts: bool) -> Self {
        Self { collect_sparse_candidate_counts, ..Self::default() }
    }

    pub(super) fn record_probability_pair(
        &mut self,
        [homozygous_reference_probability_byte, heterozygous_probability_byte]: [u8; 2],
    ) {
        self.record_raw_dosage_integer(raw_dosage_integer(
            homozygous_reference_probability_byte,
            heterozygous_probability_byte,
        ));
    }

    fn record_raw_dosage_integer(&mut self, raw_dosage_integer: i32) {
        let raw_dosage_integer_i64 = i64::from(raw_dosage_integer);
        self.raw_dosage_total += raw_dosage_integer_i64;
        self.raw_dosage_square_total +=
            u64::try_from(raw_dosage_integer_i64 * raw_dosage_integer_i64).expect("raw dosage square should fit u64");
        self.selected_observation_count += 1;
        if self.collect_sparse_candidate_counts {
            if raw_dosage_integer == 0 {
                self.zero_count += 1;
            }
            if raw_dosage_integer >= 383 {
                self.homozygous_alternate_count += 1;
            }
        }
    }

    // The enforced i32 sample bound keeps both integer totals exactly
    // representable in f64. Retain that precision through moment calculations.
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn into_decode_summary(self) -> DosageSummary {
        let raw_sum = u64::try_from(self.raw_dosage_total).expect("validated 8-bit dosages are nonnegative");
        DosageSummary {
            dosage_sum: self.raw_dosage_total as f64 / 255.0,
            dosage_square_sum: self.raw_dosage_square_total as f64 / (255.0 * 255.0),
            observation_count: self.selected_observation_count,
            constant_dosage: crate::preprocess::packed8_dosage_is_constant(
                raw_sum,
                self.raw_dosage_square_total,
                self.selected_observation_count,
            ),
            sparse_candidate_counts: if self.collect_sparse_candidate_counts {
                SparseCandidateCounts::from_raw_sum(
                    raw_sum,
                    self.selected_observation_count,
                    255,
                    self.zero_count,
                    self.homozygous_alternate_count,
                )
            } else {
                SparseCandidateCounts::default()
            },
        }
    }
}

pub(super) fn decode_unphased_eight_bit_identity_simd_or_scalar<const LINEAR: bool>(
    packed_probability_bytes: &[u8],
    output_values: &mut [MaybeUninit<f64>],
    collect_sparse_candidate_counts: bool,
) -> Option<DosageSummary> {
    assert_eq!(packed_probability_bytes.len(), output_values.len() * 2);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if bgen_avx2_enabled() {
            // SAFETY: AVX2 support was checked above.
            return unsafe {
                avx2::decode_dosages::<LINEAR>(packed_probability_bytes, output_values, collect_sparse_candidate_counts)
            };
        }
    }

    decode_unphased_eight_bit_identity_raw_scalar_integer_stats::<LINEAR>(
        packed_probability_bytes,
        output_values,
        collect_sparse_candidate_counts,
    )
}

/// Copy one already validated packed8 row or contiguous selection.
/// The compatibility scan checks ploidy and normalization before this path.
pub(super) fn copy_unphased_eight_bit_probability_pairs_and_summarize_simd_or_scalar(
    packed_probability_bytes: &[u8],
    output_probability_bytes: &mut [MaybeUninit<u8>],
    collect_sparse_candidate_counts: bool,
) -> DosageSummary {
    assert_eq!(packed_probability_bytes.len(), output_probability_bytes.len());
    assert_eq!(packed_probability_bytes.len() % 2, 0);

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if bgen_avx2_enabled() {
            // SAFETY: AVX2 support was checked above.
            return unsafe {
                avx2::copy_validated_pairs(
                    packed_probability_bytes,
                    output_probability_bytes,
                    collect_sparse_candidate_counts,
                )
            };
        }
    }

    copy_unphased_eight_bit_probability_pairs_and_summarize_raw_scalar_integer_stats(
        packed_probability_bytes,
        output_probability_bytes,
        collect_sparse_candidate_counts,
    )
}

pub(super) const CALLS_PER_WORD: usize = 16;

/// Encode only exact diploid calls. The caller discards the whole row on rejection.
pub(super) fn encode_hardcalls(pairs: &[u8], destination: &mut [u32]) -> bool {
    if !pairs.len().is_multiple_of(2) || destination.len() != pairs.len().div_ceil(2 * CALLS_PER_WORD) {
        return false;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if bgen_avx2_enabled() {
        // SAFETY: AVX2 support was checked above. The tail uses the scalar encoder.
        return unsafe { avx2::encode_hardcalls(pairs, destination) };
    }
    encode_hardcalls_scalar(pairs, destination)
}

fn encode_hardcalls_scalar(pairs: &[u8], destination: &mut [u32]) -> bool {
    for (group, word) in pairs.chunks(2 * CALLS_PER_WORD).zip(destination) {
        let mut packed = 0;
        for (index, pair) in group.as_chunks::<2>().0.iter().enumerate() {
            let code = match pair {
                [255, 0] => 0,
                [0, 255] => 1,
                [0, 0] => 2,
                _ => return false,
            };
            packed |= code << (index * 2);
        }
        *word = packed;
    }
    true
}

pub(super) fn all_samples_present_diploid_simd_or_scalar(sample_ploidy_and_missingness: &[u8]) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if bgen_avx2_enabled() {
            // SAFETY: AVX2 support was checked above.
            return unsafe { avx2::all_samples_present_diploid(sample_ploidy_and_missingness) };
        }
    }

    all_samples_present_diploid_scalar(sample_ploidy_and_missingness)
}

pub(super) fn all_unphased_eight_bit_probability_pairs_valid_simd_or_scalar(packed_probability_bytes: &[u8]) -> bool {
    if !packed_probability_bytes.len().is_multiple_of(2) {
        return false;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if bgen_avx2_enabled() {
            // SAFETY: AVX2 support was checked above.
            return unsafe { avx2::all_probability_pairs_valid(packed_probability_bytes) };
        }
    }
    all_unphased_eight_bit_probability_pairs_valid_scalar(packed_probability_bytes)
}

fn all_samples_present_diploid_scalar(sample_ploidy_and_missingness: &[u8]) -> bool {
    let (ploidy_chunks, remainder) = sample_ploidy_and_missingness.as_chunks::<{ PRESENT_DIPLOID_BYTE_GROUP.len() }>();
    for ploidy_chunk in ploidy_chunks {
        if *ploidy_chunk != PRESENT_DIPLOID_BYTE_GROUP {
            return false;
        }
    }
    remainder.iter().all(|ploidy_byte| *ploidy_byte == 2)
}

fn all_unphased_eight_bit_probability_pairs_valid_scalar(packed_probability_bytes: &[u8]) -> bool {
    packed_probability_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .all(|probability_pair| u8::try_from(u16::from(probability_pair[0]) + u16::from(probability_pair[1])).is_ok())
}

fn decode_unphased_eight_bit_identity_raw_scalar_integer_stats<const LINEAR: bool>(
    packed_probability_bytes: &[u8],
    output_values: &mut [MaybeUninit<f64>],
    collect_sparse_candidate_counts: bool,
) -> Option<DosageSummary> {
    let mut raw_integer_summary = EightBitRawIntegerSummary::new(collect_sparse_candidate_counts);
    if !decode_scalar_pairs::<LINEAR>(packed_probability_bytes, output_values, &mut raw_integer_summary) {
        return None;
    }
    Some(raw_integer_summary.into_decode_summary())
}

fn copy_unphased_eight_bit_probability_pairs_and_summarize_raw_scalar_integer_stats(
    packed_probability_bytes: &[u8],
    output_probability_bytes: &mut [MaybeUninit<u8>],
    collect_sparse_candidate_counts: bool,
) -> DosageSummary {
    let mut raw_integer_summary = EightBitRawIntegerSummary::new(collect_sparse_candidate_counts);
    copy_scalar_pairs(packed_probability_bytes, output_probability_bytes, &mut raw_integer_summary);
    raw_integer_summary.into_decode_summary()
}

fn copy_scalar_pairs(
    packed_probability_bytes: &[u8],
    output_probability_bytes: &mut [MaybeUninit<u8>],
    raw_integer_summary: &mut EightBitRawIntegerSummary,
) {
    let (probability_pairs, _) = packed_probability_bytes.as_chunks::<2>();
    output_probability_bytes.write_copy_of_slice(packed_probability_bytes);
    for probability_pair in probability_pairs {
        raw_integer_summary.record_probability_pair(*probability_pair);
    }
}

fn decode_scalar_pairs<const LINEAR: bool>(
    packed_probability_bytes: &[u8],
    output_values: &mut [MaybeUninit<f64>],
    raw_integer_summary: &mut EightBitRawIntegerSummary,
) -> bool {
    let (probability_pairs, _) = packed_probability_bytes.as_chunks::<2>();
    for ([homozygous_reference_probability_byte, heterozygous_probability_byte], output_value) in
        probability_pairs.iter().copied().zip(output_values)
    {
        if u8::try_from(u16::from(homozygous_reference_probability_byte) + u16::from(heterozygous_probability_byte))
            .is_err()
        {
            return false;
        }
        let raw_dosage_integer =
            raw_dosage_integer(homozygous_reference_probability_byte, heterozygous_probability_byte);
        output_value.write(raw_dosage_value::<LINEAR>(raw_dosage_integer));
        raw_integer_summary.record_raw_dosage_integer(raw_dosage_integer);
    }
    true
}

fn raw_dosage_integer(homozygous_reference_probability_byte: u8, heterozygous_probability_byte: u8) -> i32 {
    510_i32 - (2_i32 * i32::from(homozygous_reference_probability_byte)) - i32::from(heterozygous_probability_byte)
}

#[inline]
pub(super) fn unphased_eight_bit_dosage<const LINEAR: bool>([reference, heterozygous]: [u8; 2]) -> f64 {
    raw_dosage_value::<LINEAR>(raw_dosage_integer(reference, heterozygous))
}

// The raw dosage is bounded to 0..=510 before exact conversion.
#[inline]
fn raw_dosage_value<const LINEAR: bool>(raw_dosage_integer: i32) -> f64 {
    if LINEAR {
        f64::from(raw_dosage_integer) / 255.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        let dosage = raw_dosage_integer as f32 * BINARY_EIGHT_BIT_RECIPROCAL;
        f64::from(dosage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Cover every scalar tail and leftover vector count through two
    // complete groups of four packed8 vectors.
    const TRUSTED_IDENTITY_SAMPLE_COUNTS: std::ops::RangeInclusive<usize> = 0..=129;
    const DOSAGE_VALUE_TOLERANCE: f64 = 2.0 * f64::EPSILON;
    const SUMMARY_TOLERANCE_PER_SAMPLE: f64 = 1.0e-12;

    #[derive(Debug)]
    struct ScalarDecode {
        summary: Option<DosageSummary>,
        output_values: Vec<f64>,
    }

    fn dosage_output_with_sentinels(value_count: usize) -> Vec<MaybeUninit<f64>> {
        vec![MaybeUninit::new(f64::NAN); value_count]
    }

    fn probability_output_with_sentinels(expected_values: &[u8]) -> Vec<MaybeUninit<u8>> {
        expected_values.iter().map(|value| MaybeUninit::new(!value)).collect()
    }

    fn initialized_values<Value: Copy>(values: Vec<MaybeUninit<Value>>) -> Vec<Value> {
        values
            .into_iter()
            .map(|value| {
                // SAFETY: every converted test buffer is initialized with a
                // sentinel before the operation under test runs.
                unsafe { value.assume_init() }
            })
            .collect()
    }

    fn probability_pair_for_raw_dosage(raw_dosage_integer: i32) -> [u8; 2] {
        let reference_probability_units = 510_i32 - raw_dosage_integer;
        [
            u8::try_from(reference_probability_units / 2).expect("homozygous reference probability should fit u8"),
            u8::try_from(reference_probability_units % 2).expect("heterozygous probability should fit u8"),
        ]
    }

    fn all_dosage_zero_probability_bytes(sample_count: usize) -> Vec<u8> {
        let mut probabilities = Vec::with_capacity(sample_count * 2);
        for _ in 0..sample_count {
            probabilities.extend_from_slice(&[255, 0]);
        }
        probabilities
    }

    fn all_dosage_two_probability_bytes(sample_count: usize) -> Vec<u8> {
        vec![0; sample_count * 2]
    }

    fn alternating_raw_probability_bytes(sample_count: usize) -> Vec<u8> {
        let raw_dosage_integers = [0, 1, 127, 128, 255, 382, 383, 510];
        let mut probabilities = Vec::with_capacity(sample_count * 2);
        for sample_index in 0..sample_count {
            probabilities.extend_from_slice(&probability_pair_for_raw_dosage(
                raw_dosage_integers[sample_index % raw_dosage_integers.len()],
            ));
        }
        probabilities
    }

    fn rare_variant_like_probability_bytes(sample_count: usize) -> Vec<u8> {
        let raw_dosage_integers = [0, 0, 0, 0, 0, 1, 2, 255, 510];
        let mut probabilities = Vec::with_capacity(sample_count * 2);
        for sample_index in 0..sample_count {
            probabilities.extend_from_slice(&probability_pair_for_raw_dosage(
                raw_dosage_integers[sample_index % raw_dosage_integers.len()],
            ));
        }
        probabilities
    }

    fn deterministic_random_valid_probability_bytes(sample_count: usize) -> Vec<u8> {
        let mut generator_state = 0x9E37_79B9_u32;
        let mut probabilities = Vec::with_capacity(sample_count * 2);
        for _ in 0..sample_count {
            generator_state = generator_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let homozygous_reference_probability_byte =
                u8::try_from(generator_state & 0xFF).expect("generator low byte should fit u8");
            generator_state = generator_state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let heterozygous_limit = 255_u16 - u16::from(homozygous_reference_probability_byte);
            let heterozygous_probability_byte = u8::try_from(
                u16::try_from(generator_state & 0xFF).expect("generator low byte should fit u16")
                    % (heterozygous_limit + 1),
            )
            .expect("heterozygous probability should fit u8");
            probabilities.push(homozygous_reference_probability_byte);
            probabilities.push(heterozygous_probability_byte);
        }
        probabilities
    }

    fn expected_summary(probabilities: &[u8], collect_sparse_candidate_counts: bool) -> DosageSummary {
        // Both raw integer sums are exactly representable in f64.
        // Accumulating before scaling keeps
        // this oracle independent of the production conversion helper.
        let mut raw_dosage_sum = 0.0_f64;
        let mut raw_dosage_square_sum = 0.0_f64;
        let mut minimum = u16::MAX;
        let mut maximum = 0;
        let mut zero_count = 0_i32;
        let mut homozygous_alternate_count = 0_i32;
        let (probability_pairs, _) = probabilities.as_chunks::<2>();
        for [homozygous_reference_probability_byte, heterozygous_probability_byte] in probability_pairs.iter().copied()
        {
            let raw_dosage_integer = 510_u16
                - 2 * u16::from(homozygous_reference_probability_byte)
                - u16::from(heterozygous_probability_byte);
            let raw_dosage_value = f64::from(raw_dosage_integer);
            minimum = minimum.min(raw_dosage_integer);
            maximum = maximum.max(raw_dosage_integer);
            raw_dosage_sum += raw_dosage_value;
            raw_dosage_square_sum += raw_dosage_value * raw_dosage_value;
            if collect_sparse_candidate_counts {
                if raw_dosage_integer == 0 {
                    zero_count += 1;
                }
                if raw_dosage_integer >= 383 {
                    homozygous_alternate_count += 1;
                }
            }
        }
        DosageSummary {
            dosage_sum: raw_dosage_sum / 255.0,
            dosage_square_sum: raw_dosage_square_sum / (255.0 * 255.0),
            observation_count: i32::try_from(probability_pairs.len()).expect("test sample count should fit i32"),
            constant_dosage: minimum == maximum,
            sparse_candidate_counts: if collect_sparse_candidate_counts {
                let total = 510.0 * f64::from(u32::try_from(probability_pairs.len()).expect("sample count fits u32"));
                SparseCandidateCounts {
                    zero_count,
                    homozygous_alternate_count,
                    below_minor_allele_limit: raw_dosage_sum.min(total - raw_dosage_sum) < 50.0 * 255.0,
                    flip_alleles: raw_dosage_sum > total / 2.0,
                }
            } else {
                SparseCandidateCounts::default()
            },
        }
    }

    fn expected_output_values(probabilities: &[u8]) -> Vec<f64> {
        probabilities
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[homozygous_reference_probability_byte, heterozygous_probability_byte]| {
                let raw_dosage_integer = 510_u16
                    - 2 * u16::from(*homozygous_reference_probability_byte)
                    - u16::from(*heterozygous_probability_byte);
                f64::from(raw_dosage_integer) / 255.0
            })
            .collect()
    }

    fn scalar_decode(probabilities: &[u8], collect_sparse_candidate_counts: bool) -> ScalarDecode {
        let mut output_values = dosage_output_with_sentinels(probabilities.len() / 2);
        let summary = decode_unphased_eight_bit_identity_raw_scalar_integer_stats::<true>(
            probabilities,
            &mut output_values,
            collect_sparse_candidate_counts,
        );
        let output_values = if summary.is_some() { initialized_values(output_values) } else { Vec::new() };
        ScalarDecode { summary, output_values }
    }

    fn assert_summaries_close(left: DosageSummary, right: DosageSummary, sample_count: usize) {
        let tolerance = f64::from(u16::try_from(sample_count.max(1)).expect("test sample count should fit u16"))
            * SUMMARY_TOLERANCE_PER_SAMPLE;
        assert!((left.dosage_sum - right.dosage_sum).abs() < tolerance);
        assert!((left.dosage_square_sum - right.dosage_square_sum).abs() < tolerance * 4.0);
        assert_eq!(left.observation_count, right.observation_count);
        assert_eq!(left.constant_dosage, right.constant_dosage);
        assert_eq!(left.sparse_candidate_counts, right.sparse_candidate_counts);
    }

    fn probability_patterns(sample_count: usize) -> [Vec<u8>; 5] {
        [
            all_dosage_zero_probability_bytes(sample_count),
            all_dosage_two_probability_bytes(sample_count),
            alternating_raw_probability_bytes(sample_count),
            rare_variant_like_probability_bytes(sample_count),
            deterministic_random_valid_probability_bytes(sample_count),
        ]
    }

    #[test]
    fn repeated_reductions_preserve_maximum_moments_and_sparse_counts() {
        // Cross two full 4096-vector packed8 reductions and a scalar tail.
        // All twos maximize the square accumulator, all zeros maximize the zero count.
        let sample_count = 2 * 4096 * 16 + 15;
        for probabilities in [
            all_dosage_two_probability_bytes(sample_count),
            all_dosage_zero_probability_bytes(sample_count),
            deterministic_random_valid_probability_bytes(sample_count),
        ] {
            for collect_counts in [false, true] {
                let expected = expected_summary(&probabilities, collect_counts);
                let mut dosages = dosage_output_with_sentinels(sample_count);
                let mut copied = probability_output_with_sentinels(&probabilities);
                assert_eq!(
                    decode_unphased_eight_bit_identity_simd_or_scalar::<true>(
                        &probabilities,
                        &mut dosages,
                        collect_counts
                    ),
                    Some(expected)
                );
                assert_eq!(
                    copy_unphased_eight_bit_probability_pairs_and_summarize_simd_or_scalar(
                        &probabilities,
                        &mut copied,
                        collect_counts,
                    ),
                    expected
                );
                assert_eq!(initialized_values(copied), probabilities);
                assert_eq!(initialized_values(dosages), scalar_decode(&probabilities, collect_counts).output_values);
            }
        }
    }

    #[test]
    fn trusted_identity_wrapper_uses_selected_decode_path() {
        let probabilities = deterministic_random_valid_probability_bytes(33);
        let sample_count = probabilities.len() / 2;
        let scalar = scalar_decode(&probabilities, true);
        let mut wrapper_output = dosage_output_with_sentinels(sample_count);

        let wrapper_summary =
            decode_unphased_eight_bit_identity_simd_or_scalar::<true>(&probabilities, &mut wrapper_output, true)
                .expect("valid probability pairs should decode");
        let wrapper_output = initialized_values(wrapper_output);

        assert_eq!(wrapper_output, scalar.output_values);
        assert_eq!(Some(wrapper_summary), scalar.summary);

        let invalid_probabilities = [255, 1];
        let mut invalid_output = [MaybeUninit::<f64>::uninit()];
        assert!(
            decode_unphased_eight_bit_identity_simd_or_scalar::<true>(
                &invalid_probabilities,
                &mut invalid_output,
                false
            )
            .is_none()
        );
    }

    #[test]
    fn packed8_copy_summary_wrapper_copies_bytes_and_matches_identity_stats() {
        for sample_count in TRUSTED_IDENTITY_SAMPLE_COUNTS {
            for probabilities in probability_patterns(sample_count) {
                let mut copied_probabilities = probability_output_with_sentinels(&probabilities);

                let expected_summary = expected_summary(&probabilities, true);
                let copied_summary = copy_unphased_eight_bit_probability_pairs_and_summarize_simd_or_scalar(
                    &probabilities,
                    &mut copied_probabilities,
                    true,
                );
                let copied_probabilities = initialized_values(copied_probabilities);

                assert_eq!(copied_probabilities, probabilities);
                assert_summaries_close(copied_summary, expected_summary, sample_count);
            }
        }
    }

    #[test]
    fn simd_validation_wrappers_match_scalar_across_vector_tails() {
        for sample_count in TRUSTED_IDENTITY_SAMPLE_COUNTS {
            let mut ploidy = vec![2_u8; sample_count];
            assert_eq!(
                all_samples_present_diploid_simd_or_scalar(&ploidy),
                all_samples_present_diploid_scalar(&ploidy)
            );
            if let Some(last_ploidy) = ploidy.last_mut() {
                *last_ploidy = 0x82;
                assert_eq!(
                    all_samples_present_diploid_simd_or_scalar(&ploidy),
                    all_samples_present_diploid_scalar(&ploidy)
                );
            }

            let valid_probabilities = deterministic_random_valid_probability_bytes(sample_count);
            assert_eq!(
                all_unphased_eight_bit_probability_pairs_valid_simd_or_scalar(&valid_probabilities),
                all_unphased_eight_bit_probability_pairs_valid_scalar(&valid_probabilities)
            );
        }

        assert!(!all_unphased_eight_bit_probability_pairs_valid_simd_or_scalar(&[255, 1]));
        assert!(!all_unphased_eight_bit_probability_pairs_valid_simd_or_scalar(&[0]));
    }

    #[test]
    fn trusted_identity_integer_stats_match_expected_raw_summaries() {
        for sample_count in TRUSTED_IDENTITY_SAMPLE_COUNTS {
            for probabilities in probability_patterns(sample_count) {
                let scalar = scalar_decode(&probabilities, true);
                let integer_summary = scalar.summary.expect("valid scalar probability pairs should decode");
                let expected_summary = expected_summary(&probabilities, true);

                assert_summaries_close(integer_summary, expected_summary, sample_count);
                for (observed_value, expected_value) in
                    scalar.output_values.iter().zip(expected_output_values(&probabilities))
                {
                    assert!((observed_value - expected_value).abs() < DOSAGE_VALUE_TOLERANCE);
                }
                assert!(scalar.output_values.iter().all(|dosage_value| (0.0..=2.0).contains(dosage_value)));
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn trusted_identity_raw_avx2_outputs_match_raw_scalar_when_available() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        for sample_count in TRUSTED_IDENTITY_SAMPLE_COUNTS {
            for probabilities in probability_patterns(sample_count) {
                let scalar = scalar_decode(&probabilities, true);
                let mut avx2_output = dosage_output_with_sentinels(sample_count);

                // SAFETY: the runtime feature check above proves AVX2 support,
                // and the output has one element per probability pair.
                let avx2_summary = unsafe { avx2::decode_dosages::<true>(&probabilities, &mut avx2_output, true) }
                    .expect("valid AVX2 probability pairs should decode");
                let avx2_output = initialized_values(avx2_output);
                let scalar_summary = scalar.summary.expect("valid scalar probability pairs should decode");

                assert_eq!(avx2_output, scalar.output_values);
                assert_eq!(avx2_summary, scalar_summary);
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn packed8_copy_summary_avx2_matches_scalar_when_available() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        for sample_count in TRUSTED_IDENTITY_SAMPLE_COUNTS {
            for probabilities in probability_patterns(sample_count) {
                let mut scalar_output = probability_output_with_sentinels(&probabilities);
                let mut avx2_output = probability_output_with_sentinels(&probabilities);

                let scalar_summary = copy_unphased_eight_bit_probability_pairs_and_summarize_raw_scalar_integer_stats(
                    &probabilities,
                    &mut scalar_output,
                    true,
                );
                // SAFETY: the runtime feature check above proves AVX2 support,
                // and the input and output byte slices have equal lengths.
                let avx2_summary = unsafe { avx2::copy_validated_pairs(&probabilities, &mut avx2_output, true) };
                let scalar_output = initialized_values(scalar_output);
                let avx2_output = initialized_values(avx2_output);

                assert_eq!(avx2_output, scalar_output);
                assert_eq!(avx2_output, probabilities);
                assert_eq!(avx2_summary, scalar_summary);
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn packed8_copy_summary_avx2_matches_scalar_across_periodic_reduction_boundary() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        for vector_count in
            [avx2::ACCUMULATION_VECTOR_LIMIT - 1, avx2::ACCUMULATION_VECTOR_LIMIT, avx2::ACCUMULATION_VECTOR_LIMIT + 1]
        {
            let sample_count = vector_count * avx2::SAMPLES_PER_VECTOR + 3;
            let probabilities = all_dosage_two_probability_bytes(sample_count);
            let mut scalar_output = probability_output_with_sentinels(&probabilities);
            let mut avx2_output = probability_output_with_sentinels(&probabilities);

            let scalar_summary = copy_unphased_eight_bit_probability_pairs_and_summarize_raw_scalar_integer_stats(
                &probabilities,
                &mut scalar_output,
                true,
            );
            // SAFETY: the runtime feature check above proves AVX2 support, and
            // the input and output byte slices have equal lengths.
            let avx2_summary = unsafe { avx2::copy_validated_pairs(&probabilities, &mut avx2_output, true) };

            assert_eq!(initialized_values(avx2_output), initialized_values(scalar_output));
            assert_eq!(avx2_summary, scalar_summary);
            assert_eq!(
                avx2_summary.observation_count,
                i32::try_from(sample_count).expect("test sample count should fit i32")
            );
            assert_eq!(avx2_summary.sparse_candidate_counts.zero_count, 0);
            assert_eq!(
                avx2_summary.sparse_candidate_counts.homozygous_alternate_count,
                i32::try_from(sample_count).expect("test sample count should fit i32")
            );
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn trusted_identity_raw_avx2_integer_stats_matches_scalar_when_available() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        for sample_count in TRUSTED_IDENTITY_SAMPLE_COUNTS {
            for probabilities in probability_patterns(sample_count) {
                let scalar = scalar_decode(&probabilities, false);
                let mut avx2_output = dosage_output_with_sentinels(sample_count);

                // SAFETY: the runtime feature check above proves AVX2 support,
                // and the output has one element per probability pair.
                let avx2_summary = unsafe { avx2::decode_dosages::<true>(&probabilities, &mut avx2_output, false) }
                    .expect("valid AVX2 probability pairs should decode");
                let avx2_output = initialized_values(avx2_output);

                assert_eq!(avx2_output, scalar.output_values);
                assert_eq!(Some(avx2_summary), scalar.summary);
                assert_eq!(avx2_summary.sparse_candidate_counts.zero_count, 0);
                assert_eq!(avx2_summary.sparse_candidate_counts.homozygous_alternate_count, 0);
            }
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn trusted_identity_raw_avx2_vector_stats_match_scalar_stats_baseline_after_periodic_reduction() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        let sample_count = (avx2::ACCUMULATION_VECTOR_LIMIT + 2) * avx2::SAMPLES_PER_VECTOR + 3;
        let probabilities = deterministic_random_valid_probability_bytes(sample_count);
        let scalar = scalar_decode(&probabilities, true);
        let mut avx2_output = dosage_output_with_sentinels(sample_count);

        // SAFETY: the runtime feature check above proves AVX2 support, and the
        // output has one element per probability pair.
        let avx2_summary = unsafe { avx2::decode_dosages::<true>(&probabilities, &mut avx2_output, true) }
            .expect("valid AVX2 probability pairs should decode");
        let avx2_output = initialized_values(avx2_output);

        assert_eq!(avx2_output, scalar.output_values);
        assert_eq!(Some(avx2_summary), scalar.summary);
    }
}

#[cfg(test)]
mod exhaustive_tests;
