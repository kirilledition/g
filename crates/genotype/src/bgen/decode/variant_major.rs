use std::mem::MaybeUninit;

use super::super::metadata::VariantRecord;
use super::super::sample_selection::SampleSelection;
use super::super::simd;
use super::super::{BgenError, CompressionType};
use super::matrix::{
    ThreadScratch, VariantMajorTileStatsMut, exact_eight_bit_probability_pairs, read_eight_bit_probability_pair,
    selected_sample_count_to_i32, unphased_eight_bit_dosage,
};
use super::probability::{
    MISSING_SAMPLE_FLAG_MASK, PackedProbabilityReader, ParsedLayoutTwoProbabilityBlock,
    layout_two_probability_byte_count, parse_layout_two_probability_block, read_exact_bytes, read_probability_block,
    validate_diploid_sample_flags, validate_stored_probability_pair, validate_unphased_eight_bit_pairs,
};
use super::{VariantDecodeFailure, VariantMajorTileDecodeRequest};
use crate::common::{DosageSummary, EIGHT_BIT_PROBABILITY_SCALE_RECIPROCAL};
use crate::preprocess;

#[derive(Clone, Copy)]
struct DosageDecodePolicy {
    collect_sparse_candidate_counts: bool,
    orient_dosages: bool,
}

pub(in crate::bgen) fn decode_variant_major_dosage_tile(
    request: VariantMajorTileDecodeRequest<'_>,
    output_values: &mut [MaybeUninit<f32>],
    tile_stats: &mut VariantMajorTileStatsMut<'_>,
    thread_scratch: &mut ThreadScratch,
    orient_dosages: bool,
) -> Result<(), VariantDecodeFailure> {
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
    let policy = DosageDecodePolicy {
        collect_sparse_candidate_counts: tile_stats.sparse_candidate_counts.is_some(),
        orient_dosages,
    };
    for ((tile_variant_index, variant_record), output_row) in
        variant_records.iter().enumerate().zip(output_values.chunks_exact_mut(selected_sample_count))
    {
        let variant_decode_result = decode_variant_dosages_into_variant_major_row(
            mmap,
            compression_type,
            sample_count,
            sample_selection,
            variant_record,
            output_row,
            policy,
            thread_scratch,
        )
        .map_err(|source| VariantDecodeFailure {
            relative_variant_index: Some(tile_variant_start_index + tile_variant_index),
            source,
        })?;
        tile_stats.dosage_sum[tile_variant_index] = variant_decode_result.dosage_sum;
        tile_stats.dosage_square_sum[tile_variant_index] = variant_decode_result.dosage_square_sum;
        tile_stats.observation_count[tile_variant_index] = variant_decode_result.observation_count;
        if let Some(sparse_candidate_counts) = tile_stats.sparse_candidate_counts.as_mut() {
            sparse_candidate_counts[tile_variant_index] = variant_decode_result.into();
        }
    }
    Ok(())
}

pub(in crate::bgen) fn validate_variant_major_tile_stats_lengths(
    tile_stats: &VariantMajorTileStatsMut<'_>,
    variant_count: usize,
) -> Result<(), BgenError> {
    if tile_stats.dosage_sum.len() == variant_count
        && tile_stats.dosage_square_sum.len() == variant_count
        && tile_stats.observation_count.len() == variant_count
        && tile_stats.sparse_candidate_counts.as_ref().is_none_or(|counts| counts.len() == variant_count)
    {
        return Ok(());
    }
    Err(BgenError::Range(format!("Variant-major tile stats shape mismatch for {variant_count} variants.")))
}

fn decode_variant_dosages_into_variant_major_row(
    mmap: &[u8],
    compression_type: CompressionType,
    sample_count: usize,
    sample_selection: &SampleSelection,
    variant_record: &VariantRecord,
    output_row: &mut [MaybeUninit<f32>],
    policy: DosageDecodePolicy,
    thread_scratch: &mut ThreadScratch,
) -> Result<DosageSummary, BgenError> {
    let probability_block = read_probability_block(mmap, compression_type, variant_record, thread_scratch)?;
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

    let summary = if phased_flag == 0 && probability_bit_count == 8 {
        decode_unphased_eight_bit_dosages_into_variant_major_row(
            parsed_probability_block.sample_ploidy_and_missingness,
            parsed_probability_block.probability_bytes,
            sample_selection,
            output_row,
            policy.collect_sparse_candidate_counts,
        )?
    } else {
        decode_generic_dosages_into_variant_major_row(
            &parsed_probability_block,
            sample_selection,
            output_row,
            policy.collect_sparse_candidate_counts,
        )?
    };

    // Match the f32 ALT mean supplied to JAX, including rounding ties at one.
    #[allow(clippy::cast_possible_truncation)]
    let native_mean = (summary.dosage_sum / f64::from(summary.observation_count.max(1))) as f32;
    if policy.orient_dosages && native_mean > 1.0 {
        write_reference_dosages(&parsed_probability_block, sample_selection, output_row, summary.observation_count)?;
    }
    Ok(summary)
}

// Reuse the validated, decompressed probabilities only for flipped rows.
// Subtracting rounded ALT dosages (or the rounded ALT imputation mean) from
// two can move a rare dosage across the Firth carrier threshold.
fn write_reference_dosages(
    block: &ParsedLayoutTwoProbabilityBlock<'_>,
    sample_selection: &SampleSelection,
    output_row: &mut [MaybeUninit<f32>],
    observation_count: i32,
) -> Result<(), BgenError> {
    let bit_count = block.probability_bit_count;
    let denominator = f64::from(u32::MAX >> (32 - bit_count));
    let unphased_eight_bit = block.phased_flag == 0 && bit_count == 8;
    let mut reader = PackedProbabilityReader::new(block.probability_bytes);
    let mut raw_sum = 0_u64;
    let mut has_missing = false;
    for (file_index, &flags) in block.sample_ploidy_and_missingness.iter().enumerate() {
        let raw_reference = if unphased_eight_bit {
            let pair = &block.probability_bytes[2 * file_index..];
            2 * u64::from(pair[0]) + u64::from(pair[1])
        } else {
            let first = reader.read_probability(bit_count)?;
            let second = reader.read_probability(bit_count)?;
            u64::from(2 - block.phased_flag) * u64::from(first) + u64::from(second)
        };
        let Some(selected_index) = sample_selection.selected_index(file_index) else {
            continue;
        };
        if flags & MISSING_SAMPLE_FLAG_MASK != 0 {
            output_row[selected_index].write(f32::NAN);
            has_missing = true;
            continue;
        }
        // The same numerator bounds and scaling as the ALT decoders apply.
        // In particular, the 8-bit path multiplies by the rounded reciprocal.
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let dosage = if unphased_eight_bit {
            raw_reference as f32 * EIGHT_BIT_PROBABILITY_SCALE_RECIPROCAL
        } else {
            (raw_reference as f64 / denominator) as f32
        };
        output_row[selected_index].write(dosage);
        raw_sum += raw_reference;
    }
    #[allow(clippy::cast_precision_loss)]
    let dosage_sum = raw_sum as f64 / denominator;
    impute_variant_major_row_if_needed(output_row, dosage_sum, observation_count, has_missing);
    Ok(())
}

fn decode_generic_dosages_into_variant_major_row(
    parsed_probability_block: &ParsedLayoutTwoProbabilityBlock<'_>,
    sample_selection: &SampleSelection,
    output_row: &mut [MaybeUninit<f32>],
    collect_sparse_candidate_counts: bool,
) -> Result<DosageSummary, BgenError> {
    let sample_ploidy_and_missingness = parsed_probability_block.sample_ploidy_and_missingness;
    let sample_count = sample_ploidy_and_missingness.len();
    let phased_flag = parsed_probability_block.phased_flag;
    let probability_bit_count = parsed_probability_block.probability_bit_count;
    let maximum_probability_value =
        if probability_bit_count == 32 { u32::MAX } else { (1_u32 << probability_bit_count) - 1 };
    let probability_scale_denominator = f64::from(maximum_probability_value);
    let maximum_raw_dosage = 2 * u64::from(maximum_probability_value);
    let expected_probability_byte_count = layout_two_probability_byte_count(sample_count, probability_bit_count)?;
    if parsed_probability_block.probability_bytes.len() != expected_probability_byte_count {
        return Err(BgenError::InvalidFormat(format!(
            "contains {} probability bytes, but its encoding requires exactly {expected_probability_byte_count}.",
            parsed_probability_block.probability_bytes.len(),
        )));
    }
    let mut bit_reader = PackedProbabilityReader::new(parsed_probability_block.probability_bytes);
    selected_sample_count_to_i32(output_row.len())?;
    let mut raw_dosage_sum = 0_u64;
    let mut dosage_square_sum = 0.0_f64;
    let mut observation_count = 0_i32;
    let mut has_missing_values = false;
    let mut sparse_candidate_counts = collect_sparse_candidate_counts.then_some((0_i32, 0_i32));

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
        // P(0) counts twice for unphased genotypes. A phased pair instead
        // records one reference probability for each allele.
        let raw_dosage = maximum_raw_dosage
            - u64::from(2 - phased_flag) * u64::from(first_probability)
            - u64::from(second_probability);
        // Each numerator is at most 2 * u32::MAX, exactly representable in f64.
        #[allow(clippy::cast_precision_loss)]
        let dosage_value_f64 = raw_dosage as f64 / probability_scale_denominator;
        // A BGEN dosage is bounded to [0, 2]; f32 is the engine's documented
        // genotype storage contract.
        #[allow(clippy::cast_possible_truncation)]
        let dosage_value = dosage_value_f64 as f32;

        let Some(selected_index) = sample_selection.selected_index(file_sample_index) else {
            continue;
        };

        let output_value = if is_missing { f32::NAN } else { dosage_value };
        output_row[selected_index].write(output_value);
        if is_missing {
            has_missing_values = true;
            continue;
        }
        // The checked i32 sample limit keeps even a full 32-bit cohort in u64.
        raw_dosage_sum += raw_dosage;
        dosage_square_sum += dosage_value_f64 * dosage_value_f64;
        observation_count += 1;
        if let Some((zero_count, homozygous_alternate_count)) = sparse_candidate_counts.as_mut() {
            // A positive minor dosage can disappear when a near-two
            // alternate dosage is rounded to f32 and subsequently flipped.
            *zero_count += i32::from(raw_dosage == 0);
            *homozygous_alternate_count += i32::from(raw_dosage == maximum_raw_dosage);
        }
    }

    if !bit_reader.has_only_zero_padding() {
        return Err(BgenError::InvalidFormat(
            "contains nonzero padding bits after its stored probabilities.".to_string(),
        ));
    }

    let low_minor_allele_count =
        preprocess::has_low_minor_allele_count(raw_dosage_sum, observation_count, maximum_probability_value);
    // Only the reported moment and imputation require floating-point scaling.
    #[allow(clippy::cast_precision_loss)]
    let dosage_sum = raw_dosage_sum as f64 / probability_scale_denominator;
    impute_variant_major_row_if_needed(output_row, dosage_sum, observation_count, has_missing_values);
    let (zero_count, homozygous_alternate_count) = sparse_candidate_counts.unwrap_or_default();
    Ok(DosageSummary {
        dosage_sum,
        dosage_square_sum,
        observation_count,
        zero_count,
        homozygous_alternate_count,
        low_minor_allele_count,
    })
}

fn decode_unphased_eight_bit_dosages_into_variant_major_row(
    sample_ploidy_and_missingness: &[u8],
    packed_probability_bytes: &[u8],
    sample_selection: &SampleSelection,
    output_row: &mut [MaybeUninit<f32>],
    collect_sparse_candidate_counts: bool,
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

    if sample_selection.is_identity() && all_samples_present {
        let decode_summary = simd::decode_unphased_eight_bit_identity_simd_or_scalar(
            &packed_probability_bytes[..expected_probability_byte_count],
            output_row,
            collect_sparse_candidate_counts,
        )
        .ok_or_else(|| {
            BgenError::InvalidFormat("contains an 8-bit probability pair whose values sum above 255.".to_string())
        })?;
        return Ok(decode_summary);
    }

    if all_samples_present {
        return decode_all_present_unphased_eight_bit_subset(
            &packed_probability_bytes[..expected_probability_byte_count],
            sample_selection,
            output_row,
            collect_sparse_candidate_counts,
        );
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

        let Some(selected_index) = sample_selection.selected_index(file_sample_index) else {
            continue;
        };

        let dosage_value = unphased_eight_bit_dosage(probability_pair);
        let output_value = if is_missing { f32::NAN } else { dosage_value };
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

fn decode_all_present_unphased_eight_bit_subset(
    packed_probability_bytes: &[u8],
    sample_selection: &SampleSelection,
    output_row: &mut [MaybeUninit<f32>],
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
        // The selected slice is validated by the fused SIMD decoder. Check
        // the excluded prefix and suffix too, independent of sample filtering.
        validate_unphased_eight_bit_pairs(&packed_probability_bytes[..probability_offset])?;
        validate_unphased_eight_bit_pairs(
            &packed_probability_bytes[probability_offset + selected_probability_byte_count..],
        )?;
        return simd::decode_unphased_eight_bit_identity_simd_or_scalar(
            selected_probability_bytes,
            output_row,
            collect_sparse_candidate_counts,
        )
        .ok_or_else(|| {
            BgenError::InvalidFormat("contains an 8-bit probability pair whose values sum above 255.".to_string())
        });
    }

    let selected_file_indices = sample_selection
        .indexed_file_indices()
        .expect("non-identity, non-contiguous sample selections store explicit file indices");
    // A single sequential validation covers arbitrary gaps and avoids
    // rechecking selected pairs during the indexed gather.
    validate_unphased_eight_bit_pairs(packed_probability_bytes)?;
    let mut integer_summary = simd::EightBitRawIntegerSummary::new(collect_sparse_candidate_counts);
    for (selected_index, file_sample_index) in selected_file_indices.iter().copied().enumerate() {
        let probability_offset = file_sample_index.checked_mul(2).ok_or_else(|| {
            BgenError::InvalidFormat("Integer overflow while indexing 8-bit BGEN probabilities.".to_string())
        })?;
        let probability_pair = read_eight_bit_probability_pair(packed_probability_bytes, probability_offset)?;
        let dosage_value = unphased_eight_bit_dosage(probability_pair);
        output_row[selected_index].write(dosage_value);
        integer_summary.record_probability_pair(probability_pair);
    }
    Ok(integer_summary.into_decode_summary())
}

fn impute_variant_major_row_if_needed(
    output_row: &mut [MaybeUninit<f32>],
    dosage_sum: f64,
    observation_count: i32,
    has_missing_values: bool,
) {
    if !has_missing_values {
        return;
    }
    // Compute the observed mean before narrowing to genotype storage.
    #[allow(clippy::cast_possible_truncation)]
    let imputed_dosage_value = (dosage_sum / f64::from(observation_count.max(1))) as f32;
    let initialized_output_row = unsafe {
        // Every selected sample position is written exactly once before this
        // function is called. Decode failures return before reaching this point.
        std::slice::from_raw_parts_mut(output_row.as_mut_ptr().cast::<f32>(), output_row.len())
    };
    for output_value in initialized_output_row {
        if output_value.is_nan() {
            *output_value = imputed_dosage_value;
        }
    }
}
