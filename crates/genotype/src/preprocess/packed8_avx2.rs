//! Convert four packed8 integer summaries per AVX2 vector.
//! Two vectors fill one INFO validity byte in the same order as the scalar path.

use std::arch::x86_64 as arch;

use super::{
    ChunkOutputStatistics, MAXIMUM_PACKED8_RAW_DOSAGE_SQUARE, PACKED8_PROBABILITY_SCALE, Packed8RawStatistics,
};

// A checked total fits in the 52 fraction bits of a double, even for
// the largest supported cohort. No integer precision is lost in conversion.
const _: () = assert!((1_u64 << (i32::BITS - 1)) * MAXIMUM_PACKED8_RAW_DOSAGE_SQUARE < (1_u64 << 52));

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)]
fn load_totals(totals: &[u64; 4]) -> arch::__m256i {
    // SAFETY: the fixed-size array provides all 32 bytes and loadu permits any alignment.
    unsafe { arch::_mm256_loadu_si256(totals.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn to_exact_doubles(totals: arch::__m256i) -> arch::__m256d {
    // AVX2 has no packed u64 to f64 conversion. Set the exponent so the
    // low bits encode 2^52 + total, then subtract the exact power of two.
    let bias = arch::_mm256_set1_pd(4_503_599_627_370_496.0);
    let biased = arch::_mm256_or_si256(totals, arch::_mm256_castpd_si256(bias));
    arch::_mm256_sub_pd(arch::_mm256_castsi256_pd(biased), bias)
}

#[inline]
#[target_feature(enable = "avx2")]
fn store_values(output: &mut [f32; 4], values: arch::__m256d) {
    // SAFETY: storeu writes exactly four floats without requiring alignment.
    unsafe { arch::_mm_storeu_ps(output.as_mut_ptr(), arch::_mm256_cvtpd_ps(values)) }
}

/// Return the first variant to process using the scalar implementation.
/// Stop before any incomplete or out-of-bounds group so the scalar path
/// reports the same first invalid row and handles all partial validity bytes.
#[target_feature(enable = "avx2")]
pub(super) fn write_prefix(
    raw: &Packed8RawStatistics,
    output: &mut ChunkOutputStatistics,
    observation_count: i32,
    maximum_dosage_sum: u64,
    maximum_dosage_square_sum: u64,
) -> usize {
    let (sums, _) = raw.dosage_sums.as_chunks::<4>();
    let (squares, _) = raw.dosage_square_sums.as_chunks::<4>();
    let (frequencies, _) = output.allele_one_frequency.as_chunks_mut::<4>();
    let (scores, _) = output.info_score.values.as_chunks_mut::<4>();
    let maximum_sum = arch::_mm256_set1_epi64x(maximum_dosage_sum.cast_signed());
    let maximum_square = arch::_mm256_set1_epi64x(maximum_dosage_square_sum.cast_signed());
    let zero = arch::_mm256_setzero_pd();
    let one = arch::_mm256_set1_pd(1.0);
    let count = arch::_mm256_set1_pd(f64::from(observation_count));
    let twice_count = arch::_mm256_set1_pd(f64::from(observation_count) * 2.0);
    let scale = arch::_mm256_set1_pd(PACKED8_PROBABILITY_SCALE);
    let square_scale = arch::_mm256_set1_pd(PACKED8_PROBABILITY_SCALE * PACKED8_PROBABILITY_SCALE);
    let complete_bytes = sums.len() / 2;
    for (byte_index, validity_byte) in output.info_score.validity_bytes[..complete_bytes].iter_mut().enumerate() {
        let mut validity = 0_u8;
        for half in 0..2 {
            let index = byte_index * 2 + half;
            let raw_sum = load_totals(&sums[index]);
            let raw_square = load_totals(&squares[index]);
            // AVX2 compares signed lanes. Include both original sign bits
            // to reject unsigned totals >= 2^63 as well as positive overflow.
            let exceeded = arch::_mm256_or_si256(
                arch::_mm256_cmpgt_epi64(raw_sum, maximum_sum),
                arch::_mm256_cmpgt_epi64(raw_square, maximum_square),
            );
            let invalid = arch::_mm256_or_si256(exceeded, arch::_mm256_or_si256(raw_sum, raw_square));
            if arch::_mm256_movemask_pd(arch::_mm256_castsi256_pd(invalid)) != 0 {
                return byte_index * 8;
            }

            // Match calculate_output_variant_statistics, including the order
            // of f64 divisions and the separate multiply and subtraction.
            let exact_sum = to_exact_doubles(raw_sum);
            let exact_square = to_exact_doubles(raw_square);
            let dosage_sum = arch::_mm256_div_pd(exact_sum, scale);
            let dosage_square_sum = arch::_mm256_div_pd(exact_square, square_scale);
            let mean = arch::_mm256_div_pd(dosage_sum, count);
            let frequency = arch::_mm256_mul_pd(mean, arch::_mm256_set1_pd(0.5));
            let variance = arch::_mm256_max_pd(
                arch::_mm256_sub_pd(dosage_square_sum, arch::_mm256_mul_pd(dosage_sum, mean)),
                zero,
            );
            let expected =
                arch::_mm256_mul_pd(arch::_mm256_mul_pd(twice_count, frequency), arch::_mm256_sub_pd(one, frequency));
            let valid = arch::_mm256_cmp_pd::<{ arch::_CMP_GT_OQ }>(expected, zero);
            // Monomorphic rows have null INFO. Avoid even a masked division by zero.
            let denominator = arch::_mm256_blendv_pd(one, expected, valid);
            let score =
                arch::_mm256_and_pd(valid, arch::_mm256_min_pd(arch::_mm256_div_pd(variance, denominator), one));
            let mask = arch::_mm256_movemask_pd(valid);
            validity |= u8::try_from(mask).expect("four validity bits fit in a byte") << (half * 4);
            store_values(&mut frequencies[index], frequency);
            store_values(&mut scores[index], score);

            // Equal integer products always round alike. Confirm matching
            // lanes in u128 because unequal products may also round alike.
            let candidates = arch::_mm256_cmp_pd::<{ arch::_CMP_EQ_OQ }>(
                arch::_mm256_mul_pd(exact_sum, exact_sum),
                arch::_mm256_mul_pd(exact_square, count),
            );
            let candidates = arch::_mm256_movemask_pd(candidates) & mask;
            if candidates != 0 {
                for (lane, value) in scores[index].iter_mut().enumerate() {
                    if candidates & (1 << lane) != 0
                        && super::packed8_dosage_is_constant(sums[index][lane], squares[index][lane], observation_count)
                    {
                        *value = 0.0;
                    }
                }
            }
        }
        *validity_byte = validity;
    }
    complete_bytes * 8
}
