use std::mem::MaybeUninit;

use super::super::BgenError;
use super::super::sample_selection::SampleSelection;
use super::super::simd;
use super::info::{InfoSink, Membership, PanelSums};
use super::matrix::{
    ThreadScratch, VariantMajorTileStatsMut, exact_eight_bit_probability_pairs, selected_sample_count_to_i32,
};
use super::probability::{
    PackedProbabilityReader, ParsedLayoutTwoProbabilityBlock, layout_two_probability_byte_count,
    parse_layout_two_probability_block, read_exact_bytes, read_probability_block, validate_diploid_sample_flags,
    validate_stored_probability_pair,
};
use super::{VariantDecodeFailure, VariantMajorTileDecodeRequest};
use crate::common::{DosageSummary, SparseCandidateCounts};

pub(in crate::bgen) fn decode_variant_major_dosage_tile<const LINEAR: bool>(
    request: VariantMajorTileDecodeRequest<'_>,
    output_values: &mut [MaybeUninit<f64>],
    tile_stats: &mut VariantMajorTileStatsMut<'_>,
    thread_scratch: &mut ThreadScratch,
) -> Result<(), VariantDecodeFailure> {
    decode_dosage_tile_with_info::<LINEAR, false>(request, output_values, tile_stats, thread_scratch, None)
}

pub(in crate::bgen) fn decode_dosage_tile_with_info<const LINEAR: bool, const INFO: bool>(
    request: VariantMajorTileDecodeRequest<'_>,
    output_values: &mut [MaybeUninit<f64>],
    tile_stats: &mut VariantMajorTileStatsMut<'_>,
    thread_scratch: &mut ThreadScratch,
    info: Option<InfoSink<'_>>,
) -> Result<(), VariantDecodeFailure> {
    let membership = info.as_ref().map_or(&[][..], InfoSink::membership);
    let VariantMajorTileDecodeRequest {
        mmap,
        compression_type,
        sample_count,
        sample_selection,
        variant_records,
        tile_variant_start_index,
    } = request;
    validate_variant_major_tile_stats_lengths(tile_stats, variant_records.len())
        .map_err(|source| VariantDecodeFailure { relative_variant_index: None, source })?;
    let selected_sample_count = sample_selection.selected_sample_count();
    let expected_output_value_count =
        variant_records.len().checked_mul(selected_sample_count).ok_or_else(|| VariantDecodeFailure {
            relative_variant_index: None,
            source: BgenError::Range("Integer overflow while validating a variant-major BGEN output tile.".to_string()),
        })?;
    if output_values.len() != expected_output_value_count {
        return Err(VariantDecodeFailure {
            relative_variant_index: None,
            source: BgenError::Range(format!(
                "Variant-major BGEN output tile contains {} values, expected {expected_output_value_count}.",
                output_values.len()
            )),
        });
    }
    if selected_sample_count == 0 {
        return Ok(());
    }
    let collect_sparse_candidate_counts = tile_stats.sparse_candidate_counts.is_some();
    for ((tile_variant_index, variant_record), output_row) in
        variant_records.iter().enumerate().zip(output_values.chunks_exact_mut(selected_sample_count))
    {
        let mut sums = PanelSums::default();
        let variant_decode_result = read_probability_block(mmap, compression_type, variant_record, thread_scratch)
            .and_then(|block| {
                decode_variant_dosages_into_variant_major_row::<LINEAR, INFO>(
                    block,
                    sample_count,
                    sample_selection,
                    output_row,
                    collect_sparse_candidate_counts,
                    membership,
                    &mut sums,
                )
            })
            .map_err(|source| VariantDecodeFailure {
                relative_variant_index: Some(tile_variant_start_index + tile_variant_index),
                source,
            })?;
        if let Some(info) = info {
            info.record(tile_variant_start_index + tile_variant_index, sums);
        }
        tile_stats.dosage_sum[tile_variant_index] = variant_decode_result.dosage_sum;
        tile_stats.dosage_square_sum[tile_variant_index] = variant_decode_result.dosage_square_sum;
        tile_stats.observation_count[tile_variant_index] = variant_decode_result.observation_count;
        tile_stats.constant_dosage[tile_variant_index] = variant_decode_result.constant_dosage;
        if let Some(sparse_candidate_counts) = tile_stats.sparse_candidate_counts.as_mut() {
            sparse_candidate_counts[tile_variant_index] = variant_decode_result.sparse_candidate_counts;
        }
    }
    Ok(())
}

pub(in crate::bgen) fn decode_empty_info(
    record: &super::VariantRecord,
    reader: &crate::bgen::BgenReaderCore,
    index: usize,
    info: InfoSink<'_>,
    scratch: &mut ThreadScratch,
) -> Result<(), BgenError> {
    let block = read_probability_block(&reader.mmap, reader.compression_type, record, scratch)?;
    let mut sums = PanelSums::default();
    decode_variant_dosages_into_variant_major_row::<false, true>(
        block,
        reader.sample_count(),
        &SampleSelection::Contiguous { file_index_start: 0, sample_count: 0 },
        &mut [],
        false,
        info.membership(),
        &mut sums,
    )?;
    info.record(index, sums);
    Ok(())
}

pub(in crate::bgen) fn validate_variant_major_tile_stats_lengths(
    tile_stats: &VariantMajorTileStatsMut<'_>,
    variant_count: usize,
) -> Result<(), BgenError> {
    if tile_stats.dosage_sum.len() == variant_count
        && tile_stats.dosage_square_sum.len() == variant_count
        && tile_stats.observation_count.len() == variant_count
        && tile_stats.constant_dosage.len() == variant_count
        && tile_stats.sparse_candidate_counts.as_ref().is_none_or(|counts| counts.len() == variant_count)
    {
        return Ok(());
    }
    Err(BgenError::Range(format!("Variant-major tile stats shape mismatch for {variant_count} variants.")))
}

// Long runs of the same fractional genotype can accumulate appreciable
// rounding error in a linear scan. Keep the binary model's summation order.
#[derive(Default)]
struct DosageMoment {
    total: f64,
    compensation: f64,
}

impl DosageMoment {
    #[inline]
    fn add<const LINEAR: bool>(&mut self, term: f64) {
        if LINEAR {
            let corrected = term - self.compensation;
            let updated = self.total + corrected;
            self.compensation = (updated - self.total) - corrected;
            self.total = updated;
        } else {
            self.total += term;
        }
    }
}

#[inline]
fn probability_pair_dosage<const LINEAR: bool>(
    first_probability: u32,
    second_probability: u32,
    phased_flag: u8,
    probability_scale_denominator: f64,
) -> f64 {
    let first_weight = f64::from(2 - phased_flag);
    if LINEAR {
        // The unscaled numerator fits exactly in 33 bits even for the
        // largest allowed probabilities. Scale after subtraction so
        // very small alternate-allele dosages retain their precision.
        let numerator = 2.0 * probability_scale_denominator
            - first_weight * f64::from(first_probability)
            - f64::from(second_probability);
        numerator / probability_scale_denominator
    } else {
        // Preserve the arithmetic order used for binary sparse selection.
        let first = f64::from(first_probability) / probability_scale_denominator;
        let second = f64::from(second_probability) / probability_scale_denominator;
        2.0 - (first_weight * first + second)
    }
}

fn parse_dosage_block<const INFO: bool>(
    probability_block: &[u8],
    sample_count: usize,
) -> Result<ParsedLayoutTwoProbabilityBlock<'_>, BgenError> {
    let parsed_probability_block = parse_layout_two_probability_block(probability_block, sample_count)?;
    if parsed_probability_block.minimum_ploidy != 2 || parsed_probability_block.maximum_ploidy != 2 {
        return Err(BgenError::UnsupportedFormat(format!(
            "uses ploidy bounds [{}, {}], but variant-major reads currently support diploid BGEN variants only.",
            parsed_probability_block.minimum_ploidy, parsed_probability_block.maximum_ploidy,
        )));
    }
    let phased_flag = parsed_probability_block.phased_flag;
    let probability_bit_count = parsed_probability_block.probability_bit_count;
    if phased_flag > 1 {
        return Err(BgenError::InvalidFormat(format!(
            "uses phased flag {phased_flag}, but BGEN Layout 2 requires 0 or 1.",
        )));
    }
    if !(1..=32).contains(&probability_bit_count) {
        return Err(BgenError::InvalidFormat(format!(
            "uses {probability_bit_count} bits per probability, but BGEN Layout 2 requires a value between 1 and 32.",
        )));
    }

    if INFO && phased_flag != 0 {
        return Err(BgenError::UnsupportedFormat("REGENIE INFO requires unphased diploid BGEN probabilities.".into()));
    }

    Ok(parsed_probability_block)
}

fn decode_variant_dosages_into_variant_major_row<const LINEAR: bool, const INFO: bool>(
    probability_block: &[u8],
    sample_count: usize,
    sample_selection: &SampleSelection,
    output_row: &mut [MaybeUninit<f64>],
    collect_sparse_candidate_counts: bool,
    membership: &[Membership],
    sums: &mut PanelSums,
) -> Result<DosageSummary, BgenError> {
    let parsed_probability_block = parse_dosage_block::<INFO>(probability_block, sample_count)?;
    let sample_ploidy_and_missingness = parsed_probability_block.sample_ploidy_and_missingness;
    let phased_flag = parsed_probability_block.phased_flag;
    let probability_bit_count = parsed_probability_block.probability_bit_count;
    if phased_flag == 0 && probability_bit_count == 8 {
        return decode_unphased_eight_bit_dosages_into_variant_major_row::<LINEAR, INFO>(
            sample_ploidy_and_missingness,
            parsed_probability_block.probability_bytes,
            sample_selection,
            output_row,
            collect_sparse_candidate_counts,
            membership,
            sums,
        );
    }

    decode_generic_dosages_into_variant_major_row::<LINEAR, INFO>(
        &parsed_probability_block,
        sample_selection,
        output_row,
        collect_sparse_candidate_counts,
        membership,
        sums,
    )
}

fn decode_generic_dosages_into_variant_major_row<const LINEAR: bool, const INFO: bool>(
    parsed_probability_block: &ParsedLayoutTwoProbabilityBlock<'_>,
    sample_selection: &SampleSelection,
    output_row: &mut [MaybeUninit<f64>],
    collect_sparse_candidate_counts: bool,
    membership: &[Membership],
    sums: &mut PanelSums,
) -> Result<DosageSummary, BgenError> {
    let sample_ploidy_and_missingness = parsed_probability_block.sample_ploidy_and_missingness;
    let sample_count = sample_ploidy_and_missingness.len();
    let phased_flag = parsed_probability_block.phased_flag;
    let probability_bit_count = parsed_probability_block.probability_bit_count;
    let maximum_probability_value =
        if probability_bit_count == 32 { u32::MAX } else { (1_u32 << probability_bit_count) - 1 };
    let probability_scale_denominator = f64::from(maximum_probability_value);
    let reciprocal = 1.0 / probability_scale_denominator;
    let expected_probability_byte_count = layout_two_probability_byte_count(sample_count, probability_bit_count)?;
    if parsed_probability_block.probability_bytes.len() != expected_probability_byte_count {
        return Err(BgenError::InvalidFormat(format!(
            "contains {} probability bytes, but its encoding requires exactly {expected_probability_byte_count}.",
            parsed_probability_block.probability_bytes.len(),
        )));
    }
    let mut bit_reader = PackedProbabilityReader::new(parsed_probability_block.probability_bytes);
    selected_sample_count_to_i32(output_row.len())?;
    let mut minimum_numerator = u64::MAX;
    let mut maximum_numerator = 0;
    let mut dosage_sum = DosageMoment::default();
    let mut dosage_square_sum = DosageMoment::default();
    let mut observation_count = 0_i32;
    let mut has_missing_values = false;
    let mut raw_dosage_sum = 0_u64;
    let mut zero_count = 0;
    let mut homozygous_alternate_count = 0;

    for (file_sample_index, ploidy_and_missingness) in sample_ploidy_and_missingness.iter().copied().enumerate() {
        let is_missing = validate_diploid_sample_flags(ploidy_and_missingness, file_sample_index)?;
        let first_probability = bit_reader.read_probability(probability_bit_count)?;
        let second_probability = bit_reader.read_probability(probability_bit_count)?;
        validate_stored_probability_pair(
            first_probability,
            second_probability,
            u64::from(maximum_probability_value),
            phased_flag,
            is_missing,
            file_sample_index,
        )?;
        if INFO && !is_missing {
            sums.add(
                membership[file_sample_index],
                first_probability,
                second_probability,
                probability_bit_count,
                reciprocal,
            );
        }
        let Some(selected_index) = sample_selection.selected_index(file_sample_index) else {
            continue;
        };

        let dosage_value = probability_pair_dosage::<LINEAR>(
            first_probability,
            second_probability,
            phased_flag,
            probability_scale_denominator,
        );
        let output_value = if is_missing { f64::NAN } else { dosage_value };
        output_row[selected_index].write(output_value);
        if is_missing {
            has_missing_values = true;
            continue;
        }
        // Distinct probability pairs can encode the same dosage. Compare
        // the selected, nonmissing numerators before rounding or imputation.
        let numerator = 2 * u64::from(maximum_probability_value)
            - u64::from(2 - phased_flag) * u64::from(first_probability)
            - u64::from(second_probability);
        minimum_numerator = minimum_numerator.min(numerator);
        maximum_numerator = maximum_numerator.max(numerator);
        dosage_sum.add::<LINEAR>(dosage_value);
        dosage_square_sum.add::<LINEAR>(dosage_value * dosage_value);
        observation_count += 1;
        if collect_sparse_candidate_counts {
            // A near-two dosage can round to two before allele orientation.
            // Count exact endpoints on the probability grid in both directions.
            raw_dosage_sum += numerator;
            zero_count += i32::from(numerator == 0);
            homozygous_alternate_count += i32::from(numerator == 2 * u64::from(maximum_probability_value));
        }
    }

    if !bit_reader.has_only_zero_padding() {
        return Err(BgenError::InvalidFormat(
            "contains nonzero padding bits after its stored probabilities.".to_string(),
        ));
    }

    impute_variant_major_row_if_needed(output_row, dosage_sum.total, observation_count, has_missing_values);
    let sparse_candidate_counts = if collect_sparse_candidate_counts {
        SparseCandidateCounts::from_raw_sum(
            raw_dosage_sum,
            observation_count,
            maximum_probability_value,
            zero_count,
            homozygous_alternate_count,
        )
    } else {
        SparseCandidateCounts::default()
    };
    Ok(DosageSummary {
        dosage_sum: dosage_sum.total,
        dosage_square_sum: dosage_square_sum.total,
        observation_count,
        constant_dosage: minimum_numerator == maximum_numerator,
        sparse_candidate_counts,
    })
}

fn decode_unphased_eight_bit_dosages_into_variant_major_row<const LINEAR: bool, const INFO: bool>(
    sample_ploidy_and_missingness: &[u8],
    packed_probability_bytes: &[u8],
    sample_selection: &SampleSelection,
    output_row: &mut [MaybeUninit<f64>],
    collect_sparse_candidate_counts: bool,
    membership: &[Membership],
    sums: &mut PanelSums,
) -> Result<DosageSummary, BgenError> {
    let selected_sample_count = output_row.len();
    let expected_probability_byte_count = sample_ploidy_and_missingness.len().checked_mul(2).ok_or_else(|| {
        BgenError::InvalidFormat("Integer overflow while decoding 8-bit BGEN probabilities.".to_string())
    })?;
    if packed_probability_bytes.len() != expected_probability_byte_count {
        return Err(BgenError::InvalidFormat(format!(
            "contains {} probability bytes, but an 8-bit diploid record requires exactly {expected_probability_byte_count}.",
            packed_probability_bytes.len(),
        )));
    }

    selected_sample_count_to_i32(selected_sample_count)?;
    let all_samples_present = simd::all_samples_present_diploid_simd_or_scalar(sample_ploidy_and_missingness);

    if all_samples_present {
        let summary = if sample_selection.is_identity() {
            simd::decode_unphased_eight_bit_identity_simd_or_scalar::<LINEAR>(
                packed_probability_bytes,
                output_row,
                collect_sparse_candidate_counts,
            )
            .ok_or_else(invalid_eight_bit_probability_pair)?
        } else {
            decode_all_present_unphased_eight_bit_subset::<LINEAR>(
                packed_probability_bytes,
                sample_selection,
                output_row,
                collect_sparse_candidate_counts,
            )?
        };
        // Keep SIMD validation and dosage reduction intact. The same bytes
        // are already unpacked and INFO must visit them in file order.
        if INFO {
            for (&member, &[first, second]) in
                membership.iter().zip(exact_eight_bit_probability_pairs(packed_probability_bytes))
            {
                sums.add(member, u32::from(first), u32::from(second), 8, 1.0 / 255.0);
            }
        }
        return Ok(summary);
    }

    let mut integer_summary = simd::EightBitRawIntegerSummary::new(collect_sparse_candidate_counts);
    let mut has_missing_values = false;
    let probability_pairs =
        exact_eight_bit_probability_pairs(&packed_probability_bytes[..expected_probability_byte_count]);
    for (file_sample_index, (ploidy_and_missingness, probability_pair)) in
        sample_ploidy_and_missingness.iter().zip(probability_pairs.iter().copied()).enumerate()
    {
        let is_missing = validate_diploid_sample_flags(*ploidy_and_missingness, file_sample_index)?;
        validate_stored_probability_pair(
            u32::from(probability_pair[0]),
            u32::from(probability_pair[1]),
            u64::from(u8::MAX),
            0,
            is_missing,
            file_sample_index,
        )?;

        if INFO && !is_missing {
            sums.add(
                membership[file_sample_index],
                u32::from(probability_pair[0]),
                u32::from(probability_pair[1]),
                8,
                1.0 / 255.0,
            );
        }
        let Some(selected_index) = sample_selection.selected_index(file_sample_index) else {
            continue;
        };

        let dosage_value = simd::unphased_eight_bit_dosage::<LINEAR>(probability_pair);
        let output_value = if is_missing { f64::NAN } else { dosage_value };
        output_row[selected_index].write(output_value);
        if is_missing {
            has_missing_values = true;
            continue;
        }
        integer_summary.record_probability_pair(probability_pair);
    }

    let summary = integer_summary.into_decode_summary();
    impute_variant_major_row_if_needed(output_row, summary.dosage_sum, summary.observation_count, has_missing_values);
    Ok(summary)
}

fn invalid_eight_bit_probability_pair() -> BgenError {
    BgenError::InvalidFormat("contains an 8-bit probability pair whose values sum above 255.".to_string())
}

fn decode_all_present_unphased_eight_bit_subset<const LINEAR: bool>(
    packed_probability_bytes: &[u8],
    sample_selection: &SampleSelection,
    output_row: &mut [MaybeUninit<f64>],
    collect_sparse_candidate_counts: bool,
) -> Result<DosageSummary, BgenError> {
    if let Some(contiguous_file_index_start) = sample_selection.contiguous_file_index_start() {
        let probability_offset = contiguous_file_index_start.checked_mul(2).ok_or_else(|| {
            BgenError::InvalidFormat("Integer overflow while indexing 8-bit BGEN probabilities.".to_string())
        })?;
        let selected_probability_byte_count = output_row.len().checked_mul(2).ok_or_else(|| {
            BgenError::InvalidFormat("Integer overflow while slicing selected 8-bit BGEN probabilities.".to_string())
        })?;
        let selected_probability_bytes =
            read_exact_bytes(packed_probability_bytes, probability_offset, selected_probability_byte_count)?;
        // The decoder validates the selected span. Check the two discarded
        // ranges as well, so filtering samples cannot hide a corrupt row.
        if !simd::all_unphased_eight_bit_probability_pairs_valid_simd_or_scalar(
            &packed_probability_bytes[..probability_offset],
        ) || !simd::all_unphased_eight_bit_probability_pairs_valid_simd_or_scalar(
            &packed_probability_bytes[probability_offset + selected_probability_byte_count..],
        ) {
            return Err(invalid_eight_bit_probability_pair());
        }
        return simd::decode_unphased_eight_bit_identity_simd_or_scalar::<LINEAR>(
            selected_probability_bytes,
            output_row,
            collect_sparse_candidate_counts,
        )
        .ok_or_else(invalid_eight_bit_probability_pair);
    }

    // Validate in file order before gathering the selected pairs. This also
    // removes per-sample validation branches from the indexed loop.
    if !simd::all_unphased_eight_bit_probability_pairs_valid_simd_or_scalar(packed_probability_bytes) {
        return Err(invalid_eight_bit_probability_pair());
    }
    if output_row.is_empty() {
        return Ok(simd::EightBitRawIntegerSummary::new(collect_sparse_candidate_counts).into_decode_summary());
    }
    let probability_pairs = exact_eight_bit_probability_pairs(packed_probability_bytes);
    let selected_file_indices = sample_selection
        .indexed_file_indices()
        .expect("non-identity, non-contiguous sample selections store explicit file indices");
    let mut integer_summary = simd::EightBitRawIntegerSummary::new(collect_sparse_candidate_counts);
    for (selected_index, file_sample_index) in selected_file_indices.iter().copied().enumerate() {
        let probability_pair = *probability_pairs.get(file_sample_index).ok_or_else(|| {
            BgenError::InvalidFormat("Selected sample index exceeds the 8-bit BGEN probability row.".to_string())
        })?;
        let dosage_value = simd::unphased_eight_bit_dosage::<LINEAR>(probability_pair);
        output_row[selected_index].write(dosage_value);
        integer_summary.record_probability_pair(probability_pair);
    }
    Ok(integer_summary.into_decode_summary())
}

fn impute_variant_major_row_if_needed(
    output_row: &mut [MaybeUninit<f64>],
    dosage_sum: f64,
    observation_count: i32,
    has_missing_values: bool,
) {
    if !has_missing_values {
        return;
    }
    let imputed_dosage_value = dosage_sum / f64::from(observation_count.max(1));
    let initialized_output_row = unsafe {
        // Every selected sample position is written exactly once before this
        // function is called. Decode failures return before reaching this point.
        std::slice::from_raw_parts_mut(output_row.as_mut_ptr().cast::<f64>(), output_row.len())
    };
    for output_value in initialized_output_row {
        if output_value.is_nan() {
            *output_value = imputed_dosage_value;
        }
    }
}
