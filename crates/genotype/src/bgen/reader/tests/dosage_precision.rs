use super::*;
use crate::common::VariantMajorFormat;

const BINARY_FORMATS: [VariantMajorFormat; 2] = [VariantMajorFormat::BinaryScore, VariantMajorFormat::OrientedDosage];
const MIDDLE_MISSING: [u8; 3] = [2, 0x82, 2];

fn block<const SAMPLES: usize, const PROBABILITIES: usize>(
    bits: u8,
    phased: bool,
    flags: [u8; SAMPLES],
    probabilities: [u32; PROBABILITIES],
) -> Vec<u8> {
    assert_eq!(PROBABILITIES, 2 * SAMPLES);
    let sample_count = u32::try_from(SAMPLES).expect("fixture sample count should fit u32");
    let mut bytes = sample_count.to_le_bytes().to_vec();
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&[2, 2]);
    bytes.extend_from_slice(&flags);
    bytes.extend_from_slice(&[u8::from(phased), bits]);
    let width = usize::from(bits);
    let mut packed = vec![0_u8; (probabilities.len() * width).div_ceil(8)];
    for (index, probability) in probabilities.into_iter().enumerate() {
        for shift in 0..width {
            let offset = index * width + shift;
            if probability & (1 << shift) != 0 {
                packed[offset / 8] |= 1 << (offset % 8);
            }
        }
    }
    bytes.extend(packed);
    bytes
}

fn with_session(blocks: &[Vec<u8>], sample_count: u32, selection: &[usize], check: impl FnOnce(&BgenReadSession<'_>)) {
    let path = temporary_bgen_path("dosage-precision");
    let count = u32::try_from(blocks.len()).expect("fixture variant count should fit u32");
    let mut bytes = minimal_bgen_header_bytes(count, sample_count, 2 << 2);
    for block in blocks {
        bytes.extend(variant_payload(block));
    }
    fs::write(&path, bytes).expect("fixture should be written");
    let reader = BgenReaderCore::open(&path).expect("fixture should open");
    let session = reader.read_session(selection).expect("selection should be valid");
    check(&session);
    session.finish().expect("fixture should remain unchanged");
    fs::remove_file(path).expect("fixture should be removed");
}

fn decode(
    session: &BgenReadSession<'_>,
    start: usize,
    stop: usize,
    compute_count: usize,
    format: VariantMajorFormat,
) -> Result<GenotypeBatchPayload, BgenError> {
    let policy = ChunkStatisticsPolicy {
        retain_imputed_dosage_square_sum: matches!(
            format,
            VariantMajorFormat::Dosage | VariantMajorFormat::LinearScore
        ),
        collect_sparse_candidate_mask: format == VariantMajorFormat::OrientedDosage,
    };
    session
        .decode_variant_major_batch_with_format(start, stop, compute_count, format, policy)
        .map(|batch| batch.payload)
}

fn wide_probability_blocks() -> Vec<Vec<u8>> {
    let mut blocks = Vec::new();
    for bits in 9..=32 {
        let maximum = u32::MAX >> (32 - bits);
        // Each pair of variants swaps REF and ALT. The middle sample is missing.
        blocks.extend([
            block(bits, false, MIDDLE_MISSING, [1, maximum - 1, 0, 0, maximum, 0]),
            block(bits, false, MIDDLE_MISSING, [0, maximum - 1, 0, 0, 0, 0]),
            block(bits, true, MIDDLE_MISSING, [maximum, 1, 0, 0, maximum, maximum]),
            block(bits, true, MIDDLE_MISSING, [0, maximum - 1, 0, 0, 0, 0]),
        ]);
    }
    blocks
}

#[test]
fn wide_binary_rows_use_integer_probabilities_for_both_orientations_and_phasing_modes() {
    let blocks = wide_probability_blocks();
    with_session(&blocks, 3, &[2, 1, 0], |session| {
        // Test each bit depth in isolation so wider neighbours cannot mask an incorrect cutoff.
        for (index, bits) in (9..=32).enumerate() {
            let maximum = u32::MAX >> (32 - bits);
            let near_one = f64::from(maximum - 1) / f64::from(maximum);
            let expected = [0.0, near_one / 2.0, near_one].repeat(4);
            for format in BINARY_FORMATS {
                let GenotypeBatchPayload::Decoded { genotypes, statistics } =
                    decode(session, 4 * index, 4 * index + 4, 4, format).expect("wide records should decode")
                else {
                    panic!("wide binary records should be decoded on the host");
                };
                let OwnedGenotypeBuffer::OrientedDosage64(values) = genotypes else {
                    panic!("{bits}-bit {format:?} records should produce oriented f64 values");
                };
                assert_eq!(values, expected, "{bits}-bit {format:?}");
                assert_eq!(statistics.output.observation_count, vec![2; 4]);
            }
        }
    });
}

#[test]
fn linear_score_orients_wide_dosages_and_keeps_alt_statistics_in_both_phasing_modes() {
    let blocks = wide_probability_blocks();
    with_session(&blocks, 3, &[2, 1, 0], |session| {
        for (index, bits) in (9..=32).enumerate() {
            let denominator = f64::from(u32::MAX >> (32 - bits));
            let dosage = (denominator - 1.0) / denominator;
            let expected = [0.0, dosage / 2.0, dosage].repeat(4);
            let GenotypeBatchPayload::Decoded { genotypes, statistics } =
                decode(session, 4 * index, 4 * index + 4, 4, VariantMajorFormat::LinearScore)
                    .expect("wide linear records should decode")
            else {
                panic!("linear records should be decoded on the host");
            };
            assert_eq!(genotypes, OwnedGenotypeBuffer::OrientedDosage64(expected), "{bits}-bit linear score");
            assert_eq!(statistics.output.observation_count, vec![2; 4]);
            for means in statistics.compute.genotype_mean.chunks_exact(2) {
                assert!(means[0] < 1.0 && means[1] > 1.0);
            }
            for frequencies in statistics.output.allele_one_frequency.chunks_exact(2) {
                assert!(frequencies[0] < 0.5 && frequencies[1] > 0.5);
            }
        }
    });
}

fn constant_nine_bit_blocks() -> [Vec<u8>; 2] {
    let flags = [2, 2, 2, 0x82];
    [
        block(9, false, flags, [256, 255, 256, 255, 256, 255, 0, 0]),
        block(9, false, flags, [0, 255, 0, 255, 0, 255, 0, 0]),
    ]
}

#[test]
fn nine_bit_imputation_preserves_constant_dosage_in_both_orientations() {
    with_session(&constant_nine_bit_blocks(), 4, &[0, 1, 2, 3], |session| {
        for format in BINARY_FORMATS {
            let GenotypeBatchPayload::Decoded { genotypes, statistics } =
                decode(session, 0, 2, 2, format).expect("constant records should decode")
            else {
                panic!("constant records should be decoded on the host");
            };
            // Scaling the sum before dividing by three would introduce a one-ulp difference.
            assert_eq!(genotypes, OwnedGenotypeBuffer::OrientedDosage64(vec![255.0 / 511.0; 8]), "{format:?}");
            assert_eq!(statistics.output.observation_count, vec![3, 3]);
        }
    });
}

#[test]
fn linear_score_imputes_constant_nine_bit_rows_without_creating_variation() {
    with_session(&constant_nine_bit_blocks(), 4, &[0, 1, 2, 3], |session| {
        let GenotypeBatchPayload::Decoded { genotypes, statistics } =
            decode(session, 0, 2, 2, VariantMajorFormat::LinearScore).expect("constant records should decode")
        else {
            panic!("linear records should be decoded on the host");
        };
        assert_eq!(genotypes, OwnedGenotypeBuffer::OrientedDosage64(vec![255.0 / 511.0; 8]));
        assert_eq!(statistics.output.observation_count, vec![3, 3]);
        assert_eq!(statistics.compute.genotype_mean, vec![255.0 / 511.0, 767.0 / 511.0]);
    });
}

#[test]
fn orientation_uses_selected_native_f32_mean_even_when_exact_mean_exceeds_one() {
    let maximum = u32::MAX;
    let step = 1.0 / f64::from(maximum);
    let blocks = [
        block(32, false, [2; 3], [maximum - 1, 1, maximum, 0, 0, 0]),
        block(32, false, [2; 3], [0, maximum, maximum, 0, 0, 1]),
    ];
    with_session(&blocks, 3, &[2, 0], |session| {
        for format in
            [VariantMajorFormat::LinearScore, VariantMajorFormat::BinaryScore, VariantMajorFormat::OrientedDosage]
        {
            let GenotypeBatchPayload::Decoded { genotypes, statistics } =
                decode(session, 0, 2, 2, format).expect("subset should decode")
            else {
                panic!("score records should be decoded on the host");
            };
            assert_eq!(statistics.compute.genotype_mean, vec![1.0, 1.5]);
            assert_eq!(genotypes, OwnedGenotypeBuffer::OrientedDosage64(vec![2.0, step, step, 1.0]));
        }
    });
}

fn legacy_oriented_values(payload: GenotypeBatchPayload, format: VariantMajorFormat) -> Vec<f64> {
    let GenotypeBatchPayload::Decoded { genotypes, statistics } = payload else {
        panic!("low precision records should be decoded on the host");
    };
    let values = match (format, genotypes) {
        (VariantMajorFormat::BinaryScore, OwnedGenotypeBuffer::Dosage(mut values)) => {
            // The low precision score path flips after ALT imputation in f32.
            for (row, mean) in values.chunks_exact_mut(3).zip(statistics.compute.genotype_mean) {
                if mean > 1.0 {
                    for dosage in row {
                        *dosage = 2.0_f32 - *dosage;
                    }
                }
            }
            values
        }
        (VariantMajorFormat::OrientedDosage, OwnedGenotypeBuffer::OrientedDosage(values)) => values,
        _ => panic!("low precision chunks should retain their original f32 representation"),
    };
    values.into_iter().map(f64::from).collect()
}

fn mixed_probability_blocks() -> Vec<Vec<u8>> {
    let wide = block(32, false, MIDDLE_MISSING, [0, 1, 0, 0, 0, 0]);
    let mut blocks = vec![wide.clone()];
    for _ in 0..16 {
        blocks.extend([
            block(8, false, MIDDLE_MISSING, [0, 1, 0, 0, 0, 0]),
            block(7, true, MIDDLE_MISSING, [127, 1, 0, 0, 127, 127]),
        ]);
    }
    blocks.extend([wide, block(32, false, [0x82; 3], [0; 6])]);
    blocks
}

#[test]
fn mixed_binary_chunk_widens_legacy_values_and_zeroes_all_missing_and_padded_rows() {
    let blocks = mixed_probability_blocks();
    let narrow_end = blocks.len() - 2;
    with_session(&blocks, 3, &[2, 1, 0], |session| {
        for format in BINARY_FORMATS {
            let legacy =
                decode(session, 1, narrow_end, narrow_end - 1, format).expect("low precision records should decode");
            let mut expected = legacy_oriented_values(legacy, format);
            let first_row = if format == VariantMajorFormat::BinaryScore {
                [0.0, 2.0_f32 - 1019.0 / 510.0, 2.0_f32 - 509.0 * (1.0 / 255.0)]
            } else {
                [0.0, 1.0_f32 / 510.0, 1.0_f32 / 255.0]
            };
            assert_eq!(&expected[..3], &first_row.map(f64::from));
            let step = 1.0 / f64::from(u32::MAX);
            expected.extend([0.0, step / 2.0, step, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            let GenotypeBatchPayload::Decoded { genotypes, statistics } =
                decode(session, 1, blocks.len(), blocks.len(), format).expect("mixed records should decode")
            else {
                panic!("mixed records should be decoded on the host");
            };
            assert_eq!(genotypes, OwnedGenotypeBuffer::OrientedDosage64(expected), "{format:?}");
            assert_eq!(&statistics.compute.genotype_mean[narrow_end - 1..], &[2.0, 0.0, 0.0]);
            assert_eq!(&statistics.output.observation_count[narrow_end - 1..], &[2, 0]);
        }
        let GenotypeBatchPayload::Decoded { genotypes: OwnedGenotypeBuffer::Dosage(values), statistics } =
            decode(session, 1, blocks.len(), blocks.len(), VariantMajorFormat::Dosage)
                .expect("legacy ALT should decode")
        else {
            panic!("legacy dosage should retain ALT f32 values");
        };
        assert_eq!(&values[(narrow_end - 1) * 3..], &[2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(statistics.compute.imputed_dosage_square_sum.is_some());
    });
}

#[test]
fn linear_score_orients_widened_narrow_rows_only_in_mixed_chunks_and_pads_statistics() {
    let blocks = mixed_probability_blocks();
    let narrow_end = blocks.len() - 2;
    with_session(&blocks, 3, &[2, 1, 0], |session| {
        let GenotypeBatchPayload::Decoded { genotypes: OwnedGenotypeBuffer::Dosage(narrow), .. } =
            decode(session, 1, narrow_end, narrow_end - 1, VariantMajorFormat::LinearScore)
                .expect("narrow linear records should decode")
        else {
            panic!("narrow linear chunks should retain f32 ALT values");
        };
        // Multiplication by the f32 reciprocal differs from flipping the rounded REF dosage by one ulp.
        let rounded_alt = 509.0_f32 * (1.0 / 255.0);
        assert_ne!(rounded_alt.to_bits(), (2.0_f32 - 1.0 / 255.0).to_bits());
        assert_eq!(&narrow[..3], &[2.0, 1019.0 / 510.0, rounded_alt]);
        let GenotypeBatchPayload::Decoded { genotypes: OwnedGenotypeBuffer::Dosage(legacy), statistics: legacy_stats } =
            decode(session, 1, blocks.len(), blocks.len(), VariantMajorFormat::Dosage)
                .expect("legacy ALT should decode")
        else {
            panic!("legacy dosage should retain ALT f32 values");
        };
        assert_eq!(&legacy[..narrow.len()], narrow.as_slice());
        let GenotypeBatchPayload::Decoded { genotypes, statistics } =
            decode(session, 1, blocks.len(), blocks.len(), VariantMajorFormat::LinearScore)
                .expect("mixed linear records should decode")
        else {
            panic!("linear records should be decoded on the host");
        };
        let mut expected: Vec<f64> = narrow.into_iter().map(f64::from).collect();
        for (row, &mean) in expected.chunks_exact_mut(3).zip(&legacy_stats.compute.genotype_mean) {
            if mean > 1.0 {
                for dosage in row {
                    *dosage = 2.0 - *dosage;
                }
            }
        }
        let step = 1.0 / f64::from(u32::MAX);
        expected.extend([0.0, step / 2.0, step, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(genotypes, OwnedGenotypeBuffer::OrientedDosage64(expected));
        assert_eq!(statistics, legacy_stats);
        assert_eq!(&statistics.output.observation_count[narrow_end - 1..], &[2, 0]);
        assert_eq!(&statistics.compute.genotype_mean[narrow_end - 1..], &[2.0, 0.0, 0.0]);
        let sums = statistics.compute.imputed_dosage_square_sum.expect("linear scores need the imputed square sums");
        assert_eq!(&sums[narrow_end - 1..], &[12.0, 0.0, 0.0]);
    });
}

#[test]
fn linear_score_flips_after_widening_narrow_alt_and_uses_the_native_mean_boundary() {
    let maximum = u32::MAX;
    let denominator = f64::from(maximum);
    let blocks = [
        block(8, false, MIDDLE_MISSING, [254, 1, 0, 0, 0, 0]),
        // Both exact ALT means exceed one. Only the second rounds above one in f32.
        block(32, false, MIDDLE_MISSING, [maximum - 511, 511, 0, 0, 0, 0]),
        block(32, false, MIDDLE_MISSING, [maximum - 513, 513, 0, 0, 0, 0]),
    ];
    with_session(&blocks, 3, &[2, 1, 0], |session| {
        let GenotypeBatchPayload::Decoded { genotypes, statistics } =
            decode(session, 0, 3, 3, VariantMajorFormat::LinearScore).expect("mixed linear records should decode")
        else {
            panic!("linear records should be decoded on the host");
        };
        let narrow_alt = 1.0_f32 / 255.0;
        let flipped = 2.0 - f64::from(narrow_alt);
        assert_ne!(flipped.to_bits(), f64::from(2.0_f32 - narrow_alt).to_bits());
        let reference = (2.0 * denominator - 513.0) / denominator;
        let expected = vec![
            0.0,
            2.0 - f64::from(511.0_f32 / 510.0),
            flipped,
            2.0,
            (2.0 * denominator + 511.0) / (2.0 * denominator),
            511.0 / denominator,
            0.0,
            reference / 2.0,
            reference,
        ];
        assert_eq!(genotypes, OwnedGenotypeBuffer::OrientedDosage64(expected));
        assert_eq!(statistics.compute.genotype_mean, vec![511.0 / 510.0, 1.0, 1.0 + f32::EPSILON]);
        assert_eq!(statistics.output.observation_count, vec![2; 3]);
    });
}

#[test]
fn wide_score_records_reject_invalid_probabilities_in_unselected_samples() {
    let blocks = [block(32, false, [2; 3], [0, 0, u32::MAX, 1, 0, 0])];
    with_session(&blocks, 3, &[2, 0], |session| {
        for format in
            [VariantMajorFormat::LinearScore, VariantMajorFormat::BinaryScore, VariantMajorFormat::OrientedDosage]
        {
            assert!(matches!(decode(session, 0, 1, 1, format), Err(BgenError::InvalidFormat(_))));
        }
    });
}
