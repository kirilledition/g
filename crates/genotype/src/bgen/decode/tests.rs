use std::mem::MaybeUninit;
use std::ptr::NonNull;

use super::super::CompressionType;
use super::super::metadata::VariantRecord;
use super::super::sample_selection::build_sample_selection;
use super::probability::PackedProbabilityReader;
use super::*;
use crate::common::VariantMajorFormat;

#[derive(Debug)]
struct DecodedTile {
    output_values: Vec<f32>,
    dosage_sum: Vec<f64>,
    dosage_square_sum: Vec<f64>,
    observation_count: Vec<i32>,
    constant_dosage: Vec<bool>,
    sparse_candidate_counts: Option<Vec<crate::preprocess::SparseCandidateCounts>>,
}

impl DecodedTile {
    fn assert_sparse_counts(&self, expected: &[(i32, i32)]) {
        let counts = self.sparse_candidate_counts.as_ref().expect("sparse counts should be retained");
        assert_eq!(counts.len(), expected.len());
        for (row, &(zero_count, homozygous_alternate_count)) in counts.iter().zip(expected) {
            assert_eq!(row.zero_count, zero_count);
            assert_eq!(row.homozygous_alternate_count, homozygous_alternate_count);
        }
    }

    fn into_sparse_mask(self, selected_sample_count: usize) -> Vec<bool> {
        crate::preprocess::build_chunk_stats_from_summaries(
            self.dosage_sum,
            self.dosage_square_sum,
            self.observation_count,
            &self.constant_dosage,
            self.sparse_candidate_counts,
            selected_sample_count,
            crate::common::ChunkStatisticsPolicy {
                retain_imputed_dosage_square_sum: false,
                collect_sparse_candidate_mask: true,
            },
        )
        .expect("boundary probability blocks should build statistics")
        .compute
        .sparse_candidate_mask
        .expect("sparse candidate mask should be retained")
    }
}

#[derive(Clone, Copy, Debug)]
struct EncodedProbabilityBlock<'block> {
    probability_payload: &'block [u8],
    declared_uncompressed_block_length: usize,
}

fn test_variant_record_at(probability_payload_offset: usize, probability_payload_length: usize) -> VariantRecord {
    test_variant_record_with_declared_length(
        probability_payload_offset,
        probability_payload_length,
        probability_payload_length,
    )
}

fn test_variant_record_with_declared_length(
    probability_payload_offset: usize,
    probability_payload_length: usize,
    declared_uncompressed_block_length: usize,
) -> VariantRecord {
    VariantRecord {
        probability_payload_offset: u64::try_from(probability_payload_offset)
            .expect("test probability payload offset should fit u64"),
        probability_payload_length: u32::try_from(probability_payload_length)
            .expect("test probability payload length should fit u32"),
        declared_uncompressed_block_length: u32::try_from(declared_uncompressed_block_length)
            .expect("test probability block length should fit u32"),
    }
}

fn pack_probabilities(probabilities: &[u32], bit_count: u8) -> Vec<u8> {
    let mut packed_bytes = vec![0_u8; (probabilities.len() * usize::from(bit_count)).div_ceil(8)];
    let mut bit_offset = 0_usize;
    for probability in probabilities {
        for bit_index in 0..usize::from(bit_count) {
            if ((probability >> bit_index) & 1) != 0 {
                let output_bit = bit_offset + bit_index;
                packed_bytes[output_bit / 8] |= 1 << (output_bit % 8);
            }
        }
        bit_offset += usize::from(bit_count);
    }
    packed_bytes
}

fn probability_block(
    sample_count: u32,
    ploidy: &[u8],
    phased_flag: u8,
    probability_bit_count: u8,
    probabilities: &[u32],
) -> Vec<u8> {
    let mut block = Vec::new();
    block.extend_from_slice(&sample_count.to_le_bytes());
    block.extend_from_slice(&2_u16.to_le_bytes());
    block.push(2);
    block.push(2);
    block.extend_from_slice(ploidy);
    block.push(phased_flag);
    block.push(probability_bit_count);
    block.extend(pack_probabilities(probabilities, probability_bit_count));
    block
}

fn probability_bit_count_offset(sample_count: usize) -> usize {
    4 + 2 + 1 + 1 + sample_count + 1
}

fn dosage_output_with_sentinels(value_count: usize) -> Vec<MaybeUninit<f32>> {
    vec![MaybeUninit::new(f32::NAN); value_count]
}

fn initialized_f32_values(values: Vec<MaybeUninit<f32>>) -> Vec<f32> {
    values
        .into_iter()
        .map(|value| {
            // SAFETY: every test output slot is initialized with a NaN sentinel
            // before decode, independently of whether the decoder writes it.
            unsafe { value.assume_init() }
        })
        .collect()
}

fn decode_blocks(
    probability_blocks: &[Vec<u8>],
    sample_count: usize,
    sample_indices: &[usize],
    collect_sparse_candidate_counts: bool,
) -> Result<DecodedTile, VariantDecodeFailure> {
    let encoded_probability_blocks = probability_blocks
        .iter()
        .map(|probability_block| EncodedProbabilityBlock {
            probability_payload: probability_block,
            declared_uncompressed_block_length: probability_block.len(),
        })
        .collect::<Vec<_>>();
    decode_encoded_blocks(
        &encoded_probability_blocks,
        CompressionType::None,
        sample_count,
        sample_indices,
        collect_sparse_candidate_counts,
        false,
    )
}

fn decode_encoded_blocks(
    probability_blocks: &[EncodedProbabilityBlock<'_>],
    compression_type: CompressionType,
    sample_count: usize,
    sample_indices: &[usize],
    collect_sparse_candidate_counts: bool,
    orient_dosages: bool,
) -> Result<DecodedTile, VariantDecodeFailure> {
    let sample_selection = build_sample_selection(sample_count, sample_indices).expect("sample selection should build");
    let mut mmap = Vec::new();
    let mut variant_records = Vec::with_capacity(probability_blocks.len());
    for probability_block in probability_blocks {
        let probability_payload_offset = mmap.len();
        mmap.extend_from_slice(probability_block.probability_payload);
        variant_records.push(test_variant_record_with_declared_length(
            probability_payload_offset,
            probability_block.probability_payload.len(),
            probability_block.declared_uncompressed_block_length,
        ));
    }

    let output_value_count = probability_blocks.len() * sample_indices.len();
    let mut output_values = dosage_output_with_sentinels(output_value_count);
    let mut dosage_sum = vec![0.0_f64; probability_blocks.len()];
    let mut dosage_square_sum = vec![0.0_f64; probability_blocks.len()];
    let mut observation_count = vec![0_i32; probability_blocks.len()];
    let mut constant_dosage = vec![false; probability_blocks.len()];
    let mut sparse_candidate_counts = collect_sparse_candidate_counts
        .then(|| vec![crate::preprocess::SparseCandidateCounts::default(); probability_blocks.len()]);
    let mut thread_scratch = ThreadScratch::default();
    {
        let mut tile_stats = VariantMajorTileStatsMut {
            dosage_sum: &mut dosage_sum,
            dosage_square_sum: &mut dosage_square_sum,
            observation_count: &mut observation_count,
            constant_dosage: &mut constant_dosage,
            sparse_candidate_counts: sparse_candidate_counts.as_deref_mut(),
        };
        decode_variant_major_dosage_tile(
            VariantMajorTileDecodeRequest {
                mmap: &mmap,
                compression_type,
                sample_count,
                sample_selection: &sample_selection,
                variant_records: &variant_records,
                tile_variant_start_index: 0,
            },
            &mut output_values,
            &mut tile_stats,
            &mut thread_scratch,
            if orient_dosages { VariantMajorFormat::OrientedDosage } else { VariantMajorFormat::Dosage },
        )?;
    }

    Ok(DecodedTile {
        output_values: initialized_f32_values(output_values),
        dosage_sum,
        dosage_square_sum,
        observation_count,
        constant_dosage,
        sparse_candidate_counts,
    })
}

fn compress_zlib(source: &[u8]) -> Vec<u8> {
    // SAFETY: compression level one is supported and allocation has no caller
    // invariants beyond a valid level.
    let compressor_pointer = unsafe { libdeflate_sys::libdeflate_alloc_compressor(1) };
    let compressor = NonNull::new(compressor_pointer).expect("test zlib compressor should allocate");
    // SAFETY: `compressor` remains live until the matching free below.
    let compressed_capacity =
        unsafe { libdeflate_sys::libdeflate_zlib_compress_bound(compressor.as_ptr(), source.len()) };
    let mut compressed_payload = vec![0_u8; compressed_capacity];
    // SAFETY: the source and destination pointers are valid for their supplied
    // lengths, and the destination uses libdeflate's stated upper bound.
    let compressed_length = unsafe {
        libdeflate_sys::libdeflate_zlib_compress(
            compressor.as_ptr(),
            source.as_ptr().cast(),
            source.len(),
            compressed_payload.as_mut_ptr().cast(),
            compressed_payload.len(),
        )
    };
    // SAFETY: the compressor was allocated above and is freed exactly once.
    unsafe { libdeflate_sys::libdeflate_free_compressor(compressor.as_ptr()) };
    assert_ne!(compressed_length, 0, "test probability block should compress");
    compressed_payload.truncate(compressed_length);
    compressed_payload
}

fn compressed_decode_error_message(
    probability_payload: &[u8],
    compression_type: CompressionType,
    declared_uncompressed_block_length: usize,
) -> String {
    let encoded_probability_block = EncodedProbabilityBlock { probability_payload, declared_uncompressed_block_length };
    match decode_encoded_blocks(&[encoded_probability_block], compression_type, 3, &[0, 1, 2], false, false) {
        Ok(_) => panic!("invalid compressed probability block should fail"),
        Err(failure) => failure.source.to_string(),
    }
}

fn assert_three_sample_hard_call_decode(decoded: &DecodedTile) {
    let expected_output_values = [0.0_f32, 1.0, 2.0];
    assert_eq!(decoded.output_values.len(), expected_output_values.len());
    for (observed_value, expected_value) in decoded.output_values.iter().zip(expected_output_values) {
        assert!((observed_value - expected_value).abs() < 1.0e-6);
    }
    assert!((decoded.dosage_sum[0] - 3.0).abs() < 1.0e-6);
    assert!((decoded.dosage_square_sum[0] - 5.0).abs() < 1.0e-6);
    assert_eq!(decoded.observation_count, vec![3]);
}

fn decode_error_message(probability_block: Vec<u8>, sample_count: usize) -> String {
    let sample_indices = (0..sample_count).collect::<Vec<_>>();
    match decode_blocks(&[probability_block], sample_count, &sample_indices, false) {
        Ok(_) => panic!("invalid probability block should fail"),
        Err(failure) => failure.source.to_string(),
    }
}

#[test]
fn packed_probability_reader_reads_supported_widths_and_reports_truncation() {
    let test_cases: [(u8, &[u32]); 6] = [
        (1, &[1, 0, 1, 1, 0, 0, 1, 0, 1]),
        (2, &[1, 2, 3, 0, 3]),
        (4, &[0, 15, 8, 7, 1]),
        (8, &[0, 255, 17]),
        (16, &[0, 65_535, 0xBEEF]),
        (32, &[0, u32::MAX, 0x1234_5678]),
    ];

    for (bit_count, expected_probabilities) in test_cases {
        let packed_probabilities = pack_probabilities(expected_probabilities, bit_count);
        let mut reader = PackedProbabilityReader::new(&packed_probabilities);
        for expected_probability in expected_probabilities {
            assert_eq!(
                reader.read_probability(bit_count).expect("packed probability should decode"),
                *expected_probability
            );
        }
    }

    let cross_byte_test_cases: [(u8, &[u8], &[u32]); 5] = [
        (3, &[0xD5, 0x31], &[5, 2, 7, 0, 3]),
        (5, &[0x71, 0x7C, 0x90, 0x00], &[17, 3, 31, 0, 9]),
        (7, &[0xC1, 0xC1, 0x1F, 0xA0, 0x02], &[65, 3, 127, 0, 42]),
        (9, &[0x01, 0x07, 0xFC, 0x07, 0xA0, 0x12], &[257, 3, 511, 0, 298]),
        (
            31,
            &[
                0x01, 0x00, 0x00, 0xC0, 0x01, 0x00, 0x00, 0xC0, 0xFF, 0xFF, 0xFF, 0x1F, 0x00, 0x00, 0x00, 0x80, 0x67,
                0x45, 0x23, 0x01,
            ],
            &[0x4000_0001, 3, 0x7FFF_FFFF, 0, 0x1234_5678],
        ),
    ];
    for (bit_count, packed_probabilities, expected_probabilities) in cross_byte_test_cases {
        let mut reader = PackedProbabilityReader::new(packed_probabilities);
        for expected_probability in expected_probabilities {
            assert_eq!(
                reader.read_probability(bit_count).expect("cross-byte packed probability should decode"),
                *expected_probability
            );
        }
        assert!(reader.has_only_zero_padding());
    }

    let mut nonzero_padding_reader = PackedProbabilityReader::new(&[0xD5, 0xB1]);
    for _ in 0..5 {
        nonzero_padding_reader.read_probability(3).expect("cross-byte packed probability should decode");
    }
    assert!(!nonzero_padding_reader.has_only_zero_padding());

    let packed_probabilities = pack_probabilities(&[1, 2, 3, 0], 2);
    let mut reader = PackedProbabilityReader::new(&packed_probabilities);
    for _ in 0..4 {
        reader.read_probability(2).expect("byte-aligned probability should decode");
    }
    assert!(reader.read_probability(2).expect_err("truncated stream").to_string().contains("ended"));
}

#[test]
fn compressed_variant_major_decode_accepts_valid_zlib_and_zstandard_payloads() {
    let probability_block = probability_block(3, &[2, 2, 2], 0, 8, &[255, 0, 0, 255, 0, 0]);
    let zlib_payload = compress_zlib(&probability_block);
    let zstandard_payload =
        zstd::bulk::compress(&probability_block, 1).expect("test probability block should compress");

    for (compression_type, probability_payload) in
        [(CompressionType::Zlib, zlib_payload.as_slice()), (CompressionType::Zstandard, zstandard_payload.as_slice())]
    {
        let encoded_probability_block = EncodedProbabilityBlock {
            probability_payload,
            declared_uncompressed_block_length: probability_block.len(),
        };
        let decoded =
            decode_encoded_blocks(&[encoded_probability_block], compression_type, 3, &[0, 1, 2], false, false)
                .unwrap_or_else(|failure| {
                    panic!("{compression_type:?} probability block should decode: {}", failure.source)
                });
        assert_three_sample_hard_call_decode(&decoded);
    }
}

#[test]
fn zlib_variant_major_decode_rejects_corruption_truncation_trailing_input_and_wrong_lengths() {
    let probability_block = probability_block(3, &[2, 2, 2], 0, 8, &[255, 0, 0, 255, 0, 0]);
    let compressed_payload = compress_zlib(&probability_block);

    let mut corrupted_payload = compressed_payload.clone();
    *corrupted_payload.last_mut().expect("zlib payload should contain an Adler checksum") ^= 0x01;
    assert!(
        compressed_decode_error_message(&corrupted_payload, CompressionType::Zlib, probability_block.len())
            .contains("invalid zlib data")
    );

    let mut truncated_payload = compressed_payload.clone();
    truncated_payload.pop();
    assert!(
        compressed_decode_error_message(&truncated_payload, CompressionType::Zlib, probability_block.len())
            .contains("invalid zlib data")
    );

    let mut payload_with_trailing_input = compressed_payload.clone();
    payload_with_trailing_input.push(0xA5);
    assert!(
        compressed_decode_error_message(&payload_with_trailing_input, CompressionType::Zlib, probability_block.len(),)
            .contains("consumed")
    );

    assert!(
        compressed_decode_error_message(&compressed_payload, CompressionType::Zlib, probability_block.len() - 1)
            .contains("exceeds its declared uncompressed length")
    );
    assert!(
        compressed_decode_error_message(&compressed_payload, CompressionType::Zlib, probability_block.len() + 1)
            .contains("incomplete output block")
    );
}

#[test]
fn zstandard_variant_major_decode_rejects_corruption_truncation_trailing_input_and_wrong_lengths() {
    let probability_block = probability_block(3, &[2, 2, 2], 0, 8, &[255, 0, 0, 255, 0, 0]);
    let compressed_payload =
        zstd::bulk::compress(&probability_block, 1).expect("test probability block should compress");

    let mut corrupted_payload = compressed_payload.clone();
    corrupted_payload[0] ^= 0x01;
    assert!(
        compressed_decode_error_message(&corrupted_payload, CompressionType::Zstandard, probability_block.len())
            .contains("invalid data")
    );

    let mut truncated_payload = compressed_payload.clone();
    truncated_payload.pop();
    assert!(
        compressed_decode_error_message(&truncated_payload, CompressionType::Zstandard, probability_block.len())
            .contains("invalid data")
    );

    let mut payload_with_trailing_input = compressed_payload.clone();
    payload_with_trailing_input.push(0xA5);
    assert!(
        compressed_decode_error_message(
            &payload_with_trailing_input,
            CompressionType::Zstandard,
            probability_block.len(),
        )
        .contains("invalid data")
    );

    assert!(
        compressed_decode_error_message(&compressed_payload, CompressionType::Zstandard, probability_block.len() - 1,)
            .contains("invalid data")
    );
    let oversized_length_error =
        compressed_decode_error_message(&compressed_payload, CompressionType::Zstandard, probability_block.len() + 1);
    assert!(oversized_length_error.contains("expanded to"));
    assert!(oversized_length_error.contains("declared"));
}

#[test]
fn variant_major_eight_bit_decode_preserves_selection_order_and_imputes_missing_values() {
    let all_present_block = probability_block(3, &[2, 2, 2], 0, 8, &[255, 0, 0, 255, 0, 0]);

    let identity = decode_blocks(std::slice::from_ref(&all_present_block), 3, &[0, 1, 2], true)
        .unwrap_or_else(|_| panic!("identity variant-major decode should succeed"));
    assert_eq!(identity.output_values, vec![0.0, 1.0, 2.0]);
    assert!((identity.dosage_sum[0] - 3.0).abs() < 1.0e-6);
    assert!((identity.dosage_square_sum[0] - 5.0).abs() < 1.0e-6);
    assert_eq!(identity.observation_count, vec![3]);
    identity.assert_sparse_counts(&[(1, 1)]);

    let contiguous = decode_blocks(std::slice::from_ref(&all_present_block), 3, &[1, 2], true)
        .unwrap_or_else(|_| panic!("contiguous variant-major decode should succeed"));
    assert_eq!(contiguous.output_values, vec![1.0, 2.0]);
    assert_eq!(contiguous.observation_count, vec![2]);

    let noncontiguous = decode_blocks(std::slice::from_ref(&all_present_block), 3, &[2, 0], true)
        .unwrap_or_else(|_| panic!("non-contiguous variant-major decode should succeed"));
    assert_eq!(noncontiguous.output_values, vec![2.0, 0.0]);
    assert_eq!(noncontiguous.dosage_sum, vec![2.0]);

    let missing_block = probability_block(3, &[2, 0x82, 2], 0, 8, &[255, 0, 0, 0, 0, 0]);
    let missing = decode_blocks(&[missing_block], 3, &[2, 1, 0], false)
        .unwrap_or_else(|_| panic!("missing variant-major decode should succeed"));
    assert_eq!(missing.output_values, vec![2.0, 1.0, 0.0]);
    assert_eq!(missing.dosage_sum, vec![2.0]);
    assert_eq!(missing.dosage_square_sum, vec![4.0]);
    assert_eq!(missing.observation_count, vec![2]);

    let fractional_missing_block = probability_block(3, &[2, 0x82, 2], 0, 8, &[128, 0, 0, 0, 64, 64]);
    let fractional_missing = decode_blocks(&[fractional_missing_block], 3, &[2, 1, 0], false)
        .unwrap_or_else(|_| panic!("fractional missing variant-major decode should succeed"));
    let first_selected_dosage = 318.0_f32 / 255.0;
    let third_selected_dosage = 254.0_f32 / 255.0;
    let imputed_dosage = 286.0_f32 / 255.0;
    for (observed_value, expected_value) in
        fractional_missing.output_values.iter().zip([first_selected_dosage, imputed_dosage, third_selected_dosage])
    {
        assert!((observed_value - expected_value).abs() < 1.0e-6);
    }
    assert!((fractional_missing.dosage_sum[0] - (572.0 / 255.0)).abs() < 1.0e-6);
    assert!(
        (fractional_missing.dosage_square_sum[0] - ((254.0_f64.powi(2) + 318.0_f64.powi(2)) / 65_025.0)).abs() < 1.0e-6
    );
    assert_eq!(fractional_missing.observation_count, vec![2]);
}

fn legacy_unphased_eight_bit_dosage_lookup() -> Vec<f32> {
    // Freeze the lookup construction from b3d3311. This oracle must not call
    // the replacement arithmetic helper or use its shared scaling constant.
    let reciprocal_scale = 1.0_f32 / 255.0_f32;
    let mut dosage_lookup = Vec::with_capacity(usize::from(u16::MAX) + 1);
    for packed_probability_index in 0..=u16::MAX {
        let homozygous_reference_probability = i16::from(
            u8::try_from(packed_probability_index & 0x00FF).expect("low packed probability byte should fit u8"),
        );
        let heterozygous_probability = i16::from(
            u8::try_from((packed_probability_index & 0xFF00) >> 8).expect("high packed probability byte should fit u8"),
        );
        let raw_dosage = 510 - (2 * homozygous_reference_probability) - heterozygous_probability;
        dosage_lookup.push(f32::from(raw_dosage) * reciprocal_scale);
    }
    dosage_lookup
}

fn assert_eight_bit_decode_matches_legacy_lookup(
    decoded: &DecodedTile,
    variant_index: usize,
    probability_pairs: &[[u8; 2]],
    ploidy: &[u8],
    sample_indices: &[usize],
    dosage_lookup: &[f32],
    collect_sparse_candidate_counts: bool,
) {
    let mut raw_dosage_sum = 0_u64;
    let mut raw_dosage_square_sum = 0_u64;
    let mut observation_count = 0_i32;
    let mut zero_count = 0_i32;
    let mut homozygous_alternate_count = 0_i32;
    for sample_index in sample_indices.iter().copied() {
        if ploidy[sample_index] == 0x82 {
            continue;
        }
        let [homozygous_reference_probability, heterozygous_probability] = probability_pairs[sample_index];
        // Recover the unstored alternate probability and form exact integer
        // moments independently of the decoder's raw-dosage helper.
        let homozygous_alternate_probability =
            255 - u64::from(homozygous_reference_probability) - u64::from(heterozygous_probability);
        let raw_dosage = 2 * homozygous_alternate_probability + u64::from(heterozygous_probability);
        raw_dosage_sum += raw_dosage;
        raw_dosage_square_sum += raw_dosage * raw_dosage;
        observation_count += 1;
        zero_count += i32::from(raw_dosage == 0);
        homozygous_alternate_count += i32::from(raw_dosage >= 383);
    }
    // These exhaustive fixtures contain fewer than 33,000 observations, so
    // their exact integer totals fit comfortably within the f64 mantissa.
    #[allow(clippy::cast_precision_loss)]
    let expected_dosage_sum = raw_dosage_sum as f64 / 255.0;
    #[allow(clippy::cast_precision_loss)]
    let expected_dosage_square_sum = raw_dosage_square_sum as f64 / 65_025.0;
    // Narrow the observed mean once, independently of rounded storage values.
    #[allow(clippy::cast_possible_truncation)]
    let expected_missing_dosage = (expected_dosage_sum / f64::from(observation_count.max(1))) as f32;
    assert_eq!(decoded.dosage_sum[variant_index].to_bits(), expected_dosage_sum.to_bits());
    assert_eq!(decoded.dosage_square_sum[variant_index].to_bits(), expected_dosage_square_sum.to_bits());
    assert_eq!(decoded.observation_count[variant_index], observation_count);
    for (selected_index, sample_index) in sample_indices.iter().copied().enumerate() {
        let probability_pair = probability_pairs[sample_index];
        let lookup_index = usize::from(u16::from_le_bytes(probability_pair));
        let expected_dosage =
            if ploidy[sample_index] == 0x82 { expected_missing_dosage } else { dosage_lookup[lookup_index] };
        assert_eq!(
            decoded.output_values[variant_index * sample_indices.len() + selected_index].to_bits(),
            expected_dosage.to_bits(),
            "variant {variant_index}, selected position {selected_index}, file position {sample_index}, pair {probability_pair:?}"
        );
    }
    if collect_sparse_candidate_counts {
        let counts = decoded.sparse_candidate_counts.as_ref().expect("sparse counts should be retained");
        assert_eq!(counts[variant_index].zero_count, zero_count);
        assert_eq!(counts[variant_index].homozygous_alternate_count, homozygous_alternate_count);
    } else {
        assert!(decoded.sparse_candidate_counts.is_none());
    }
}

#[test]
fn exhaustive_eight_bit_decode_matches_legacy_lookup_across_selection_and_missing_paths() {
    let dosage_lookup = legacy_unphased_eight_bit_dosage_lookup();
    let mut probability_pairs = vec![[0_u8, 0]];
    probability_pairs.extend((0..=u16::MAX).map(u16::to_le_bytes).filter(|probability_pair| {
        u8::try_from(u16::from(probability_pair[0]) + u16::from(probability_pair[1])).is_ok()
    }));
    assert_eq!(probability_pairs.len() - 1, 32_896);
    probability_pairs.push([0, 0]);
    let sample_count = probability_pairs.len();
    let probabilities = probability_pairs.iter().flat_map(|pair| pair.map(u32::from)).collect::<Vec<_>>();
    let present_ploidy = vec![2; sample_count];
    let mut missing_ploidy = present_ploidy.clone();
    missing_ploidy[0] = 0x82;
    missing_ploidy[sample_count - 1] = 0x82;
    let probability_blocks = [&present_ploidy, &missing_ploidy].map(|ploidy| {
        probability_block(
            u32::try_from(sample_count).expect("fixture sample count should fit u32"),
            ploidy,
            0,
            8,
            &probabilities,
        )
    });

    // The interior contiguous selection excludes the two missing sentinels;
    // the reversed selection must preserve all reordered sample positions.
    for sample_indices in [
        (0..sample_count).collect::<Vec<_>>(),
        (1..sample_count - 1).collect::<Vec<_>>(),
        (0..sample_count).rev().collect::<Vec<_>>(),
    ] {
        for collect_sparse_candidate_counts in [false, true] {
            let decoded =
                decode_blocks(&probability_blocks, sample_count, &sample_indices, collect_sparse_candidate_counts)
                    .unwrap_or_else(|_| panic!("every valid eight-bit probability pair should decode"));
            for (variant_index, ploidy) in [&present_ploidy, &missing_ploidy].into_iter().enumerate() {
                assert_eight_bit_decode_matches_legacy_lookup(
                    &decoded,
                    variant_index,
                    &probability_pairs,
                    ploidy,
                    &sample_indices,
                    &dosage_lookup,
                    collect_sparse_candidate_counts,
                );
            }
        }
    }
}

#[test]
fn eight_bit_indexed_decode_preserves_sparse_count_boundaries_and_excludes_missing_calls() {
    // Raw dosages are 0, 1, 382, 383, 510, and 110. Missing [0, 0]
    // probabilities must not contribute a dosage-two call or a sparse count.
    let probability_pairs = [[255_u8, 0], [254, 1], [64, 0], [63, 1], [0, 0], [200, 0], [0, 0]];
    let probabilities = probability_pairs.iter().flat_map(|pair| pair.map(u32::from)).collect::<Vec<_>>();
    let present_ploidy = [2; 7];
    let missing_ploidy = [2, 2, 2, 2, 2, 2, 0x82];
    let probability_blocks =
        [&present_ploidy, &missing_ploidy].map(|ploidy| probability_block(7, ploidy, 0, 8, &probabilities));
    let sample_indices = [6, 4, 2, 0, 5, 3, 1];
    let decoded = decode_blocks(&probability_blocks, 7, &sample_indices, true)
        .unwrap_or_else(|_| panic!("sparse boundary fixture should decode"));
    let dosage_lookup = legacy_unphased_eight_bit_dosage_lookup();
    for (variant_index, ploidy) in [&present_ploidy, &missing_ploidy].into_iter().enumerate() {
        assert_eight_bit_decode_matches_legacy_lookup(
            &decoded,
            variant_index,
            &probability_pairs,
            ploidy,
            &sample_indices,
            &dosage_lookup,
            true,
        );
    }
    assert_eq!(decoded.observation_count, vec![7, 6]);
    decoded.assert_sparse_counts(&[(1, 3), (1, 2)]);
}

#[test]
fn eight_bit_missing_imputation_rounds_integer_mean_once_and_handles_all_missing() {
    let dosage_lookup = legacy_unphased_eight_bit_dosage_lookup();
    let observed_dosage = dosage_lookup[200];
    // 110/255 distinguishes rounding the exact mean from averaging dosage
    // storage rounded by the legacy reciprocal multiplication.
    #[allow(clippy::cast_possible_truncation)]
    let expected_missing_dosage = (110.0_f64 / 255.0) as f32;
    assert_ne!(observed_dosage.to_bits(), expected_missing_dosage.to_bits());
    let probability_blocks = [
        probability_block(3, &[2, 0x82, 2], 0, 8, &[200, 0, 0, 0, 200, 0]),
        probability_block(3, &[0x82; 3], 0, 8, &[0; 6]),
    ];
    let decoded = decode_blocks(&probability_blocks, 3, &[2, 1, 0], true)
        .unwrap_or_else(|_| panic!("fractional and all-missing variants should decode"));
    let expected_values = [observed_dosage, expected_missing_dosage, observed_dosage, 0.0, 0.0, 0.0];
    assert_eq!(
        decoded.output_values.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        expected_values.map(f32::to_bits)
    );
    assert_eq!(decoded.dosage_sum, vec![220.0 / 255.0, 0.0]);
    assert_eq!(decoded.dosage_square_sum, vec![24_200.0 / 65_025.0, 0.0]);
    assert_eq!(decoded.observation_count, vec![2, 0]);
    decoded.assert_sparse_counts(&[(0, 0), (0, 0)]);
}

#[test]
fn large_eight_bit_cohorts_preserve_fractional_moments_and_missing_imputation() {
    let sample_count = 500_000_u32;
    let sample_count_usize = usize::try_from(sample_count).expect("sample count should fit usize");
    let expected_dosage = 110.0_f64 / 255.0;
    let mut probabilities = [200, 0].repeat(sample_count_usize);
    let mut ploidy = vec![2; sample_count_usize];
    let present_block = probability_block(sample_count, &ploidy, 0, 8, &probabilities);
    ploidy[0] = 0x82;
    probabilities[..2].fill(0);
    let missing_block = probability_block(sample_count, &ploidy, 0, 8, &probabilities);
    let probability_blocks = [present_block, missing_block];

    for sample_indices in
        [(0..sample_count_usize).collect::<Vec<_>>(), (0..sample_count_usize).rev().collect::<Vec<_>>()]
    {
        let decoded = decode_blocks(&probability_blocks, sample_count_usize, &sample_indices, false)
            .unwrap_or_else(|_| panic!("large fractional cohort should decode"));
        // The same mathematical dosage is repeated. Its closed-form moments
        // provide an oracle independent of decoder reduction order and dtype.
        for (variant_index, observed_count) in [sample_count, sample_count - 1].into_iter().enumerate() {
            let expected_sum = f64::from(observed_count) * expected_dosage;
            let expected_square_sum = f64::from(observed_count) * expected_dosage.powi(2);
            assert!((decoded.dosage_sum[variant_index] - expected_sum).abs() < 1.0e-9);
            assert!((decoded.dosage_square_sum[variant_index] - expected_square_sum).abs() < 1.0e-9);
        }
        assert!(
            decoded
                .output_values
                .iter()
                .all(|dosage| (f64::from(*dosage) - expected_dosage).abs() < f64::from(f32::EPSILON))
        );
        let statistics = crate::preprocess::build_chunk_stats_from_summaries(
            decoded.dosage_sum,
            decoded.dosage_square_sum,
            decoded.observation_count,
            &decoded.constant_dosage,
            None,
            sample_count_usize,
            crate::common::ChunkStatisticsPolicy {
                retain_imputed_dosage_square_sum: true,
                collect_sparse_candidate_mask: false,
            },
        )
        .expect("accurate fractional moments should build statistics");
        assert_eq!(statistics.output.info_score.validity_bytes, vec![0b11]);
        assert_eq!(statistics.output.info_score.values, vec![0.0, 0.0]);
        for mean in statistics.compute.genotype_mean {
            assert!((f64::from(mean) - expected_dosage).abs() < 2.0e-8);
        }
        let square_sums = statistics.compute.imputed_dosage_square_sum.expect("linear moments should be retained");
        assert_eq!(square_sums[0].to_bits(), square_sums[1].to_bits());
        let expected_square_sum = f64::from(sample_count) * expected_dosage.powi(2);
        assert!((f64::from(square_sums[0]) / expected_square_sum - 1.0).abs() < 6.0e-8);
    }
}

#[test]
fn constant_info_uses_only_the_selected_nonmissing_integer_dosages() {
    // Each triple has the same dosage from two distinct probability pairs.
    // Independently rounded moments previously produced positive INFO on all three.
    let mut blocks = Vec::new();
    for (bits, numerator) in [(8, 129_u32), (16, 32_781), (32, 2_147_483_671)] {
        let scale = u32::MAX >> (32 - bits);
        let first = scale - numerator;
        let pairs = [first, numerator, scale, 0, 0, 0, first + 1, numerator - 2, first, numerator];
        blocks.push(probability_block(5, &[2, 2, 0x82, 2, 2], 0, bits, &pairs));
        // Keep the same mean but vary the dosages by one unit on each side.
        // The 32-bit row's neighboring dosages even round to the same f32.
        let mut varied = pairs;
        varied[0] += 1;
        varied[1] -= 1;
        varied[8] -= 1;
        varied[9] += 1;
        blocks.push(probability_block(5, &[2, 2, 0x82, 2, 2], 0, bits, &varied));
    }
    blocks.push(probability_block(5, &[2, 2, 0x82, 0x82, 0x82], 0, 8, &[254, 1, 255, 0, 0, 0, 0, 0, 0, 0]));
    let decoded = decode_blocks(&blocks, 5, &[0, 2, 3, 4], false)
        .unwrap_or_else(|_| panic!("masked fractional dosages should decode"));
    assert_eq!(decoded.constant_dosage, [true, false, true, false, true, false, true]);
    let statistics = crate::preprocess::build_chunk_stats_from_summaries(
        decoded.dosage_sum,
        decoded.dosage_square_sum,
        decoded.observation_count,
        &decoded.constant_dosage,
        None,
        4,
        crate::common::ChunkStatisticsPolicy {
            retain_imputed_dosage_square_sum: true,
            collect_sparse_candidate_mask: false,
        },
    )
    .expect("masked dosage statistics should build");
    assert_eq!(statistics.output.observation_count, [3, 3, 3, 3, 3, 3, 1]);
    assert_eq!(statistics.output.info_score.validity_bytes, [0x7f]);
    for index in [0, 2, 4, 6] {
        assert_eq!(statistics.output.info_score.values[index].to_bits(), 0);
    }
    assert!(statistics.output.info_score.values[1] > 0.0);
    assert!(statistics.output.info_score.values[3] > 0.0);
}

#[test]
fn large_eight_bit_decode_preserves_rare_variant_info_and_allele_bounds() {
    let sample_count = 500_000_u32;
    let sample_count_usize = usize::try_from(sample_count).expect("sample count should fit usize");
    let mut probability_blocks = Vec::new();
    for homozygous_probability_pair in [[255, 0], [0, 0]] {
        let mut probabilities = homozygous_probability_pair.repeat(sample_count_usize);
        probabilities[..2].copy_from_slice(&[0, 255]);
        probability_blocks.push(probability_block(sample_count, &vec![2; sample_count_usize], 0, 8, &probabilities));
    }
    let sample_indices = (0..sample_count_usize).collect::<Vec<_>>();
    let decoded = decode_blocks(&probability_blocks, sample_count_usize, &sample_indices, true)
        .unwrap_or_else(|_| panic!("large rare-variant cohorts should decode"));
    assert!(decoded.output_values.iter().all(|dosage| (0.0..=2.0).contains(dosage)));
    let statistics = crate::preprocess::build_chunk_stats_from_summaries(
        decoded.dosage_sum,
        decoded.dosage_square_sum,
        decoded.observation_count,
        &decoded.constant_dosage,
        decoded.sparse_candidate_counts,
        sample_count_usize,
        crate::common::ChunkStatisticsPolicy {
            retain_imputed_dosage_square_sum: true,
            collect_sparse_candidate_mask: true,
        },
    )
    .expect("rare-variant moments should build statistics");
    let expected_info = 2.0 * f64::from(sample_count - 1) / f64::from(2 * sample_count - 1);
    for info_score in statistics.output.info_score.values {
        assert!((f64::from(info_score) - expected_info).abs() < 3.0e-8);
    }
    assert_eq!(statistics.output.info_score.validity_bytes, vec![0b11]);
    assert_eq!(statistics.compute.sparse_candidate_mask, Some(vec![true, true]));
}

#[test]
fn generic_sparsity_counts_exact_endpoints_before_rounding_and_includes_imputed_samples() {
    let maximum = u32::MAX;
    let blocks = [
        probability_block(4, &[2; 4], 0, 32, &[0, 0, 0, 0, 0, maximum, 0, maximum]),
        probability_block(4, &[2; 4], 0, 32, &[0, 0, 0, 1, 0, maximum, 0, maximum]),
        probability_block(4, &[2; 4], 0, 32, &[maximum, 0, maximum - 1, 1, 0, maximum, 0, maximum]),
        probability_block(4, &[2, 2, 0x82, 0x82], 0, 32, &[0, 0, 0, maximum, 0, 0, 0, 0]),
    ];
    let decoded = decode_blocks(&blocks, 4, &[0, 1, 2, 3], true)
        .unwrap_or_else(|_| panic!("32-bit endpoints and missing calls should decode"));
    // The second row's 2 - 1/(2^32 - 1) rounds to 2 in the dosage buffer.
    // It still has three nonzero entries after exact minor-allele coding.
    decoded.assert_sparse_counts(&[(0, 2), (0, 1), (1, 0), (0, 1)]);
    assert_eq!(decoded.into_sparse_mask(4), [true, false, false, false]);
}

fn compare_oriented_dosage_pair(blocks: &[Vec<u8>; 2], sample_count: usize, sample_indices: &[usize]) -> Vec<f32> {
    let alternate = decode_blocks(blocks, sample_count, sample_indices, true)
        .unwrap_or_else(|_| panic!("ordinary ALT dosage decode should succeed"));
    let encoded = blocks.each_ref().map(|block| EncodedProbabilityBlock {
        probability_payload: block,
        declared_uncompressed_block_length: block.len(),
    });
    let oriented = decode_encoded_blocks(&encoded, CompressionType::None, sample_count, sample_indices, true, true)
        .unwrap_or_else(|_| panic!("oriented Firth dosage decode should succeed"));
    assert_eq!(oriented.dosage_sum, alternate.dosage_sum);
    assert_eq!(oriented.dosage_square_sum, alternate.dosage_square_sum);
    assert_eq!(oriented.observation_count, alternate.observation_count);
    let (forward, reverse) = oriented.output_values.split_at(sample_indices.len());
    assert_eq!(forward, &alternate.output_values[..sample_indices.len()]);
    assert_eq!(forward, reverse);
    assert_ne!(reverse, &alternate.output_values[sample_indices.len()..]);
    let values = forward.to_vec();
    assert_eq!(oriented.into_sparse_mask(sample_indices.len()), alternate.into_sparse_mask(sample_indices.len()));
    values
}

#[test]
fn oriented_firth_dosage_uses_exact_probability_numerators_around_the_carrier_threshold() {
    let maximum = u32::MAX;
    let raw_dosages = [429_490, 429_497, 1, 0, 0, 0, 0, 0];
    for phased in [0, 1] {
        let blocks = [false, true].map(|reverse| {
            let probabilities = raw_dosages
                .iter()
                .flat_map(|&raw| match (phased, reverse) {
                    (0, false) => [maximum - raw, raw],
                    (_, false) => [maximum, maximum - raw],
                    (_, true) => [0, raw],
                })
                .collect::<Vec<_>>();
            probability_block(8, &[2; 8], phased, 32, &probabilities)
        });
        let dosages = compare_oriented_dosage_pair(&blocks, 8, &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(dosages[0] < 1.0e-4 && dosages[1] > 1.0e-4);
        assert!(dosages[2] > 0.0);
        let reordered = compare_oriented_dosage_pair(&blocks, 8, &[2, 1, 0, 7, 6, 5]);
        assert_eq!(reordered, [dosages[2], dosages[1], dosages[0], 0.0, 0.0, 0.0]);
    }
}

#[test]
fn oriented_firth_dosage_imputes_before_narrowing_at_eight_bit_carrier_boundary() {
    for observed in [79_999_usize, 80_000, 80_002] {
        let sample_count = observed + 138;
        let mut flags = vec![2; sample_count];
        flags[observed..].fill(0x82);
        let blocks = [[255, 0], [0, 0]].map(|homozygous| {
            let mut probabilities = homozygous.repeat(observed);
            probabilities[..16].copy_from_slice(&[0, 255].repeat(8));
            probabilities.resize(2 * sample_count, 0);
            probability_block(u32::try_from(sample_count).expect("sample count fits u32"), &flags, 0, 8, &probabilities)
        });
        let indices = (0..sample_count).collect::<Vec<_>>();
        let dosages = compare_oriented_dosage_pair(&blocks, sample_count, &indices);
        assert_eq!(dosages[observed] > 1.0e-4, observed < 80_000);
        if observed == 80_000 {
            assert_eq!(dosages[observed].to_bits(), 1.0e-4_f32.to_bits());
        }
    }
}

#[test]
fn oriented_firth_dosage_uses_the_native_float32_mean_for_orientation_ties() {
    let maximum = u32::MAX;
    let block = probability_block(3, &[2; 3], 0, 32, &[maximum, 0, 0, 0, 0, maximum - 1]);
    let encoded =
        EncodedProbabilityBlock { probability_payload: &block, declared_uncompressed_block_length: block.len() };
    let decoded = decode_encoded_blocks(&[encoded], CompressionType::None, 3, &[0, 1, 2], true, true)
        .unwrap_or_else(|_| panic!("near-equal allele frequencies should decode"));
    assert!(decoded.dosage_sum[0] > 3.0);
    assert_eq!(decoded.output_values, [0.0, 2.0, 1.0]);
}

#[test]
fn sparse_candidates_respect_exact_minor_allele_count_across_encodings_and_sample_orders() {
    let sample_indices = (0..200).collect::<Vec<_>>();
    for bit_count in [8_u8, 16, 32] {
        let maximum = u32::MAX >> (32 - bit_count);
        let smaller = maximum / 5;
        let larger = maximum - smaller;
        for phased in [0_u8, 1] {
            for flipped in [false, true] {
                for (first, second) in [(smaller, larger), (larger, smaller)] {
                    // 50 * 0.2 + 50 * 0.8 is exactly 50 on the probability
                    // grid. Vary one numerator by a single unit on each side.
                    let mut blocks = Vec::new();
                    for initial in [first - 1, first, first + 1] {
                        let mut numerators = vec![first; 50];
                        numerators[0] = initial;
                        numerators.extend([second; 50]);
                        numerators.extend([0; 100]);
                        let probabilities = numerators
                            .into_iter()
                            .flat_map(|numerator| match (phased, flipped) {
                                (0, false) => [maximum - numerator, numerator],
                                (0, true) => [0, numerator],
                                (_, false) => [maximum - numerator, maximum],
                                (_, true) => [numerator, 0],
                            })
                            .collect::<Vec<_>>();
                        blocks.push(probability_block(200, &[2; 200], phased, bit_count, &probabilities));
                    }
                    let decoded = decode_blocks(&blocks, 200, &sample_indices, true)
                        .unwrap_or_else(|_| panic!("boundary probability blocks should decode"));
                    assert_eq!(
                        decoded.into_sparse_mask(200),
                        [true, false, false],
                        "bits={bit_count}, phased={phased}, flipped={flipped}, first={first}",
                    );
                }
            }
        }
    }
}

#[test]
fn generic_decode_preserves_precise_moments_across_probability_widths_and_phasing() {
    for probability_bit_count in 1..=32 {
        // Exercise large cohorts on both a common dense width and the widest
        // supported encoding; the remaining widths also cross byte boundaries.
        let sample_count = if [16, 32].contains(&probability_bit_count) { 500_000_u32 } else { 19_u32 };
        let sample_count_usize = usize::try_from(sample_count).expect("sample count should fit usize");
        let maximum_probability = u32::MAX >> (32 - probability_bit_count);
        let first_probability = maximum_probability - maximum_probability / 5;
        let mut probabilities = [first_probability, 0].repeat(sample_count_usize);
        probabilities[..2].fill(0);
        probabilities[2 * (sample_count_usize - 1)..].fill(0);
        let mut ploidy = vec![2; sample_count_usize];
        ploidy[0] = 0x82;
        for phased_flag in [0, 1] {
            let block = probability_block(sample_count, &ploidy, phased_flag, probability_bit_count, &probabilities);
            let sample_indices = (0..sample_count_usize).rev().collect::<Vec<_>>();
            let decoded = decode_blocks(&[block], sample_count_usize, &sample_indices, false)
                .unwrap_or_else(|_| panic!("generic probability moments should decode"));
            let encoded_dosage_numerator =
                2 * u64::from(maximum_probability) - u64::from(2 - phased_flag) * u64::from(first_probability);
            // Form the dosage independently from integer numerators, then use
            // closed-form moments for repeated calls plus one dosage-two call.
            #[allow(clippy::cast_precision_loss)]
            let expected_dosage = encoded_dosage_numerator as f64 / f64::from(maximum_probability);
            let expected_sum = f64::from(sample_count - 2) * expected_dosage + 2.0;
            let expected_square_sum = f64::from(sample_count - 2) * expected_dosage.powi(2) + 4.0;
            let expected_mean = expected_sum / f64::from(sample_count - 1);
            assert!((decoded.dosage_sum[0] / expected_sum - 1.0).abs() < 2.0e-11);
            assert!((decoded.dosage_square_sum[0] / expected_square_sum - 1.0).abs() < 2.0e-11);
            let imputed_value = *decoded.output_values.last().expect("reversed missing call should be last");
            assert!((f64::from(imputed_value) - expected_mean).abs() < f64::from(f32::EPSILON));
            assert!(decoded.output_values.iter().all(|dosage| (0.0..=2.0).contains(dosage)));
        }
    }
}

#[test]
fn variant_major_tile_collects_statistics_and_rejects_shape_mismatches() {
    let first_block = probability_block(2, &[2, 2], 0, 8, &[255, 0, 0, 255]);
    let second_block = probability_block(2, &[2, 2], 0, 8, &[0, 0, 255, 0]);
    let decoded = decode_blocks(&[first_block.clone(), second_block.clone()], 2, &[0, 1], true)
        .unwrap_or_else(|_| panic!("variant-major tile should decode"));
    assert_eq!(decoded.output_values, vec![0.0, 1.0, 2.0, 0.0]);
    assert_eq!(decoded.dosage_sum, vec![1.0, 2.0]);
    assert_eq!(decoded.dosage_square_sum, vec![1.0, 4.0]);
    assert_eq!(decoded.observation_count, vec![2, 2]);
    decoded.assert_sparse_counts(&[(1, 0), (1, 1)]);

    let mut mmap = first_block;
    let second_offset = mmap.len();
    mmap.extend_from_slice(&second_block);
    let variant_records =
        [test_variant_record_at(0, second_offset), test_variant_record_at(second_offset, second_block.len())];
    let sample_selection = build_sample_selection(2, &[0, 1]).expect("identity selection should build");
    let mut thread_scratch = ThreadScratch::default();
    let mut output_values = vec![MaybeUninit::<f32>::uninit(); 3];
    let mut dosage_sum = vec![0.0_f64; 2];
    let mut dosage_square_sum = vec![0.0_f64; 2];
    let mut observation_count = vec![0_i32; 2];
    let mut tile_stats = VariantMajorTileStatsMut {
        dosage_sum: &mut dosage_sum,
        dosage_square_sum: &mut dosage_square_sum,
        observation_count: &mut observation_count,
        constant_dosage: &mut [false; 2],
        sparse_candidate_counts: None,
    };
    let shape_failure = decode_variant_major_dosage_tile(
        VariantMajorTileDecodeRequest {
            mmap: &mmap,
            compression_type: CompressionType::None,
            sample_count: 2,
            sample_selection: &sample_selection,
            variant_records: &variant_records,
            tile_variant_start_index: 0,
        },
        &mut output_values,
        &mut tile_stats,
        &mut thread_scratch,
        VariantMajorFormat::Dosage,
    )
    .expect_err("short output should fail");
    assert!(shape_failure.source.to_string().contains("contains 3 values, expected 4"));

    let mut short_dosage_sum = vec![0.0_f64; 1];
    let short_stats = VariantMajorTileStatsMut {
        dosage_sum: &mut short_dosage_sum,
        dosage_square_sum: &mut dosage_square_sum,
        observation_count: &mut observation_count,
        constant_dosage: &mut [false; 2],
        sparse_candidate_counts: None,
    };
    assert!(
        validate_variant_major_tile_stats_lengths(&short_stats, 2)
            .expect_err("short statistics buffer should fail")
            .to_string()
            .contains("shape mismatch")
    );
}

#[test]
fn eight_bit_subset_decode_rejects_invalid_pairs_even_outside_the_sample_selection() {
    for excluded in [0_usize, 17, 33] {
        let mut probabilities = [255, 0].repeat(34);
        probabilities[2 * excluded + 1] = 1;
        let block = probability_block(34, &[2; 34], 0, 8, &probabilities);
        let encoded =
            EncodedProbabilityBlock { probability_payload: &block, declared_uncompressed_block_length: block.len() };
        for selected in [[1, 2], [31, 32], [32, 1]] {
            for oriented in [false, true] {
                let failure =
                    decode_encoded_blocks(&[encoded], CompressionType::None, 34, &selected, oriented, oriented)
                        .expect_err("subset decoding must validate excluded 8-bit probabilities");
                assert_eq!(failure.relative_variant_index, Some(0));
                assert!(failure.source.to_string().contains("sum above 255"));
            }
        }
    }
}

#[test]
fn generic_variant_major_decode_covers_phased_values_and_corrupt_blocks() {
    let unphased_block = probability_block(2, &[2, 2], 0, 2, &[3, 0, 0, 3]);
    let unphased = decode_blocks(&[unphased_block], 2, &[0, 1], false)
        .unwrap_or_else(|_| panic!("generic unphased decode should succeed"));
    assert_eq!(unphased.output_values, vec![0.0, 1.0]);

    let phased_block = probability_block(2, &[2, 2], 1, 2, &[3, 0, 0, 3]);
    let phased = decode_blocks(&[phased_block], 2, &[0, 1], false)
        .unwrap_or_else(|_| panic!("generic phased decode should succeed"));
    assert_eq!(phased.output_values, vec![1.0, 1.0]);

    let phased_missing_block = probability_block(2, &[0x82, 2], 1, 2, &[0, 0, 0, 3]);
    let phased_missing = decode_blocks(&[phased_missing_block], 2, &[0, 1], false)
        .unwrap_or_else(|_| panic!("generic phased missing decode should succeed"));
    assert_eq!(phased_missing.output_values, vec![1.0, 1.0]);
    assert_eq!(phased_missing.observation_count, vec![1]);

    let mut invalid_blocks = vec![
        (probability_block(1, &[2], 0, 2, &[3, 0]), 2, "file header"),
        (probability_block(1, &[1], 0, 2, &[3, 0]), 1, "non-diploid"),
        (probability_block(1, &[0x42], 0, 2, &[0, 0]), 1, "reserved ploidy flag bits"),
        (probability_block(1, &[0x82], 0, 2, &[1, 0]), 1, "nonzero probabilities for missing"),
        (probability_block(1, &[2], 2, 2, &[3, 0]), 1, "phased flag"),
        (probability_block(1, &[2], 0, 8, &[255, 1]), 1, "sum above 255"),
    ];
    let mut non_biallelic_block = probability_block(1, &[2], 0, 2, &[3, 0]);
    non_biallelic_block[4..6].copy_from_slice(&3_u16.to_le_bytes());
    invalid_blocks.push((non_biallelic_block, 1, "biallelic"));
    let mut bad_ploidy_bounds_block = probability_block(1, &[2], 0, 2, &[3, 0]);
    bad_ploidy_bounds_block[6] = 1;
    invalid_blocks.push((bad_ploidy_bounds_block, 1, "ploidy bounds"));
    let mut bad_bit_count_block = probability_block(1, &[2], 0, 2, &[3, 0]);
    bad_bit_count_block[probability_bit_count_offset(1)] = 0;
    invalid_blocks.push((bad_bit_count_block, 1, "requires a value"));
    let mut truncated_block = probability_block(1, &[2], 0, 8, &[255, 0]);
    truncated_block.pop();
    invalid_blocks.push((truncated_block, 1, "requires exactly"));
    let mut nonzero_padding_block = probability_block(1, &[2], 0, 2, &[3, 0]);
    *nonzero_padding_block.last_mut().expect("probability byte should exist") |= 0x80;
    invalid_blocks.push((nonzero_padding_block, 1, "nonzero padding"));

    for (invalid_block, sample_count, expected_message) in invalid_blocks {
        let error_message = decode_error_message(invalid_block, sample_count);
        assert!(
            error_message.contains(expected_message),
            "expected `{expected_message}` in decode error, observed `{error_message}`"
        );
    }
}

#[test]
fn binary64_imputes_integral_means_before_converting_large_raw_totals() {
    let count = 4_194_305_i32;
    let numerator = u32::MAX - 2;
    let raw_sum = u64::from(numerator) * u64::from(count.unsigned_abs());
    assert!(raw_sum > (1_u64 << 53));
    let denominator = f64::from(u32::MAX);
    let imputed = f64::imputation(raw_sum, denominator, count, VariantMajorFormat::BinaryScore64);
    assert_eq!(imputed.to_bits(), (f64::from(numerator) / denominator).to_bits());
}
