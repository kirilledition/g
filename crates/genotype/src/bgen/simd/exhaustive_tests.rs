use super::*;

// One full 16-sample vector plus one scalar tail. Start each slice one
// element into aligned storage to guarantee an unaligned vector address.
const SAMPLE_COUNT: usize = 17;
const PROBABILITY_RANGE: std::ops::Range<usize> = 1..1 + 2 * SAMPLE_COUNT;
const DOSAGE_RANGE: std::ops::Range<usize> = 1..1 + SAMPLE_COUNT;

#[repr(C, align(32))]
struct Aligned<Buffer>(Buffer);

// The sixteen background pairs [0, 0] each contribute two alternate alleles.
// Derive the remaining dosage from the implicit third probability.
fn expected_summary(numerator: u16, collect_sparse_candidate_counts: bool) -> DosageSummary {
    let dosage = f64::from(numerator);
    DosageSummary {
        dosage_sum: (16.0 * 510.0 + dosage) / 255.0,
        dosage_square_sum: (16.0 * 510.0 * 510.0 + dosage * dosage) / (255.0 * 255.0),
        observation_count: 17,
        zero_count: i32::from(collect_sparse_candidate_counts && numerator == 0),
        homozygous_alternate_count: if collect_sparse_candidate_counts { 16 + i32::from(numerator >= 383) } else { 0 },
    }
}

fn check_probability_pair(reference: u8, heterozygous: u8, position: usize) {
    let mut storage = Aligned([u8::MAX; 64]);
    let probabilities = &mut storage.0[PROBABILITY_RANGE];
    probabilities.fill(0);
    probabilities[2 * position..2 * position + 2].copy_from_slice(&[reference, heterozygous]);

    let numerator = reference.checked_add(heterozygous).map(|sum| u16::from(heterozygous) + 2 * u16::from(255 - sum));
    assert_eq!(
        all_unphased_eight_bit_probability_pairs_valid_simd_or_scalar(probabilities),
        numerator.is_some(),
        "pair [{reference}, {heterozygous}] at {position}"
    );

    for collect_counts in [false, true] {
        let expected = numerator.map(|value| expected_summary(value, collect_counts));
        for decoder in [
            decode_unphased_eight_bit_identity_simd_or_scalar::<true>,
            decode_unphased_eight_bit_identity_raw_scalar_integer_stats::<true>,
        ] {
            let mut output = Aligned([MaybeUninit::new(-1.0_f64); 32]);
            let summary = decoder(probabilities, &mut output.0[DOSAGE_RANGE], collect_counts);
            assert_eq!(summary, expected, "pair [{reference}, {heterozygous}] at {position}");
            // SAFETY: the entire buffer starts initialized, including on early rejection.
            let values = unsafe { output.0.assume_init_ref() };
            assert_eq!(values[0].to_bits(), (-1.0_f64).to_bits());
            assert!(values[DOSAGE_RANGE.end..].iter().all(|value| value.to_bits() == (-1.0_f64).to_bits()));
            if let Some(numerator) = numerator {
                let mut expected_bits = [2.0_f64.to_bits(); SAMPLE_COUNT];
                expected_bits[position] = (f64::from(numerator) / 255.0).to_bits();
                for (value, bits) in values[DOSAGE_RANGE].iter().zip(expected_bits) {
                    assert_eq!(value.to_bits(), bits, "pair [{reference}, {heterozygous}] at {position}");
                }
            }
        }

        // The packed copy kernel requires a previously validated row.
        let Some(expected) = expected else { continue };
        for copier in [
            copy_unphased_eight_bit_probability_pairs_and_summarize_simd_or_scalar,
            copy_unphased_eight_bit_probability_pairs_and_summarize_raw_scalar_integer_stats,
        ] {
            let mut output = Aligned([MaybeUninit::new(0xA5); 64]);
            for (slot, byte) in output.0[PROBABILITY_RANGE].iter_mut().zip(probabilities.iter()) {
                slot.write(!byte);
            }
            let summary = copier(probabilities, &mut output.0[PROBABILITY_RANGE], collect_counts);
            assert_eq!(summary, expected, "pair [{reference}, {heterozygous}] at {position}");
            // SAFETY: the guards and the inverted input bytes are all initialized.
            let values = unsafe { output.0.assume_init_ref() };
            assert_eq!(values[0], 0xA5);
            assert_eq!(&values[PROBABILITY_RANGE], probabilities);
            assert!(values[PROBABILITY_RANGE.end..].iter().all(|byte| *byte == 0xA5));
        }
    }
}

#[test]
fn every_probability_pair_is_checked_in_a_vector_and_the_scalar_tail() {
    for reference in 0..=u8::MAX {
        for heterozygous in 0..=u8::MAX {
            let lane = usize::from(reference ^ heterozygous) % 16;
            check_probability_pair(reference, heterozygous, lane);
            check_probability_pair(reference, heterozygous, 16);
        }
    }
}

#[test]
fn every_ploidy_byte_is_checked_in_each_lane_and_the_scalar_tail() {
    let mut storage = Aligned([0_u8; 64]);
    let ploidy = &mut storage.0[1..34];
    ploidy.fill(2);
    for position in 0..ploidy.len() {
        for byte in 0..=u8::MAX {
            ploidy[position] = byte;
            assert_eq!(all_samples_present_diploid_simd_or_scalar(ploidy), byte == 2, "byte {byte} at {position}");
        }
        ploidy[position] = 2;
    }
}
