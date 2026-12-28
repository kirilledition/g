//! AVX2 for contiguous unphased, diploid eight-bit BGEN rows.
//! Only the parent dispatchers call these functions, after feature detection.
//! The typed blocks below make the width of every unaligned access explicit.

#[cfg(target_arch = "x86")]
use std::arch::x86 as arch;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64 as arch;
use std::mem::MaybeUninit;

use super::{BINARY_EIGHT_BIT_RECIPROCAL, DosageSummary, EightBitRawIntegerSummary};

const VECTOR_BYTES: usize = size_of::<arch::__m256i>();
pub(super) const SAMPLES_PER_VECTOR: usize = VECTOR_BYTES / 2;
pub(super) const ACCUMULATION_VECTOR_LIMIT: usize = 4096;
const VECTORS_PER_COPY_GROUP: usize = 4;
const MAXIMUM_RAW_DOSAGE: usize = 510;

// A square lane gets two terms per vector. At 4096 vectors the worst
// case is 2,130,739,200, within 1% of i32::MAX. Count lanes get at most one.
const _: () = {
    assert!(SAMPLES_PER_VECTOR == 16);
    assert!(ACCUMULATION_VECTOR_LIMIT > 0);
    assert!(ACCUMULATION_VECTOR_LIMIT.is_multiple_of(VECTORS_PER_COPY_GROUP));
    assert!(2 * MAXIMUM_RAW_DOSAGE.pow(2) * ACCUMULATION_VECTOR_LIMIT < (1_usize << (i32::BITS - 1)));
    assert!(ACCUMULATION_VECTOR_LIMIT < (1_usize << (i16::BITS - 1)));
};

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)]
fn load_block(bytes: &[u8; VECTOR_BYTES]) -> arch::__m256i {
    // SAFETY: the array contains exactly 32 readable bytes. loadu allows any alignment.
    unsafe { arch::_mm256_loadu_si256(bytes.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
pub(super) fn all_samples_present_diploid(flags: &[u8]) -> bool {
    let (blocks, tail) = flags.as_chunks::<VECTOR_BYTES>();
    let expected = arch::_mm256_set1_epi8(2);
    for block in blocks {
        let matches = arch::_mm256_cmpeq_epi8(load_block(block), expected);
        if arch::_mm256_movemask_epi8(matches) != -1 {
            return false;
        }
    }
    super::all_samples_present_diploid_scalar(tail)
}

#[target_feature(enable = "avx2")]
pub(super) fn encode_hardcalls(pairs: &[u8], destination: &mut [u32]) -> bool {
    const _: () = assert!(SAMPLES_PER_VECTOR == super::CALLS_PER_WORD);
    let (blocks, tail) = pairs.as_chunks::<VECTOR_BYTES>();
    let (words, remainder) = destination.split_at_mut(blocks.len());
    // Little-endian lanes hold the two probability bytes in source order.
    let reference_pair = arch::_mm256_set1_epi16(i16::from_le_bytes([255, 0]));
    let heterozygous_pair = arch::_mm256_set1_epi16(i16::from_le_bytes([0, 255]));
    let alternate_pair = arch::_mm256_setzero_si256();
    for (block, word) in blocks.iter().zip(words) {
        let values = load_block(block);
        let reference = arch::_mm256_cmpeq_epi16(values, reference_pair);
        let heterozygous = arch::_mm256_cmpeq_epi16(values, heterozygous_pair);
        let alternate = arch::_mm256_cmpeq_epi16(values, alternate_pair);
        let valid = arch::_mm256_or_si256(reference, arch::_mm256_or_si256(heterozygous, alternate));
        if arch::_mm256_movemask_epi8(valid) != -1 {
            return false;
        }
        // The low byte of each lane supplies bit 0, the high byte bit 1.
        let codes = arch::_mm256_blendv_epi8(heterozygous, alternate, heterozygous_pair);
        *word = arch::_mm256_movemask_epi8(codes).cast_unsigned();
    }
    super::encode_hardcalls_scalar(tail, remainder)
}

#[inline]
#[target_feature(enable = "avx2")]
fn pair_sums(pairs: arch::__m256i) -> arch::__m256i {
    // Adjacent unsigned bytes times signed [1, 1] give sums in 0..=510.
    arch::_mm256_maddubs_epi16(pairs, arch::_mm256_set1_epi16(0x0101))
}

#[target_feature(enable = "avx2")]
pub(super) fn all_probability_pairs_valid(probabilities: &[u8]) -> bool {
    let (blocks, tail) = probabilities.as_chunks::<VECTOR_BYTES>();
    let mut combined = arch::_mm256_setzero_si256();
    for block in blocks {
        combined = arch::_mm256_or_si256(combined, pair_sums(load_block(block)));
    }
    // Bit eight is set exactly when at least one sum exceeded 255.
    arch::_mm256_testz_si256(combined, arch::_mm256_set1_epi16(256)) != 0
        && super::all_unphased_eight_bit_probability_pairs_valid_scalar(tail)
}

struct Accumulators {
    sums: arch::__m256i,
    squares: arch::__m256i,
    zeros: arch::__m256i,
    alternates: arch::__m256i,
}

impl Accumulators {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new() -> Self {
        let zero = arch::_mm256_setzero_si256();
        Self { sums: zero, squares: zero, zeros: zero, alternates: zero }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn record(&mut self, pairs: arch::__m256i, collect_counts: bool) -> arch::__m256i {
        // Little-endian weights [2, 1] give 2 * reference + heterozygous.
        // Even before validation the largest weighted sum is 765, so
        // maddubs never saturates. Valid raw dosages are in 0..=510.
        let weighted = arch::_mm256_maddubs_epi16(pairs, arch::_mm256_set1_epi16(0x0102));
        let maximum = i16::try_from(MAXIMUM_RAW_DOSAGE).expect("raw dosage fits a signed lane");
        let raw = arch::_mm256_sub_epi16(arch::_mm256_set1_epi16(maximum), weighted);
        self.sums = arch::_mm256_add_epi32(self.sums, arch::_mm256_madd_epi16(raw, arch::_mm256_set1_epi16(1)));
        self.squares = arch::_mm256_add_epi32(self.squares, arch::_mm256_madd_epi16(raw, raw));
        if collect_counts {
            // A matching lane is -1. Subtracting it adds one to the count.
            self.zeros =
                arch::_mm256_sub_epi16(self.zeros, arch::_mm256_cmpeq_epi16(raw, arch::_mm256_setzero_si256()));
            self.alternates =
                arch::_mm256_sub_epi16(self.alternates, arch::_mm256_cmpgt_epi16(raw, arch::_mm256_set1_epi16(382)));
        }
        raw
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn flush(self, summary: &mut EightBitRawIntegerSummary) {
        for lane in integer_lanes(self.sums) {
            summary.raw_dosage_total += i64::from(lane);
        }
        for lane in integer_lanes(self.squares) {
            summary.raw_dosage_square_total += u64::try_from(lane).expect("bounded sum of squares is nonnegative");
        }
        if summary.collect_sparse_candidate_counts {
            summary.zero_count += sum_counts(self.zeros);
            summary.homozygous_alternate_count += sum_counts(self.alternates);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::cast_ptr_alignment)]
fn integer_lanes(vector: arch::__m256i) -> [i32; 8] {
    let mut lanes = [0; 8];
    // SAFETY: eight i32 slots hold exactly one vector. storeu allows any alignment.
    unsafe { arch::_mm256_storeu_si256(lanes.as_mut_ptr().cast(), vector) };
    lanes
}

#[inline]
#[target_feature(enable = "avx2")]
fn sum_counts(counts: arch::__m256i) -> i32 {
    integer_lanes(arch::_mm256_madd_epi16(counts, arch::_mm256_set1_epi16(1))).into_iter().sum()
}

#[inline]
#[target_feature(enable = "avx2")]
fn write_dosages<const LINEAR: bool>(raw: arch::__m256i, output: &mut [MaybeUninit<f64>; SAMPLES_PER_VECTOR]) {
    let lower = arch::_mm256_cvtepu16_epi32(arch::_mm256_castsi256_si128(raw));
    let upper = arch::_mm256_cvtepu16_epi32(arch::_mm256_extracti128_si256::<1>(raw));
    let groups = [
        arch::_mm256_castsi256_si128(lower),
        arch::_mm256_extracti128_si256::<1>(lower),
        arch::_mm256_castsi256_si128(upper),
        arch::_mm256_extracti128_si256::<1>(upper),
    ];
    let (slots, []) = output.as_chunks_mut::<4>() else {
        unreachable!("AVX2 outputs cover four groups of four dosages");
    };
    for (integers, destination) in groups.into_iter().zip(slots) {
        let dosages = if LINEAR {
            arch::_mm256_div_pd(arch::_mm256_cvtepi32_pd(integers), arch::_mm256_set1_pd(255.0))
        } else {
            let scale = arch::_mm_set1_ps(BINARY_EIGHT_BIT_RECIPROCAL);
            arch::_mm256_cvtps_pd(arch::_mm_mul_ps(arch::_mm_cvtepi32_ps(integers), scale))
        };
        // SAFETY: each destination contains exactly four disjoint writable
        // f64 slots. Unaligned stores initialize all sixteen slots in order.
        unsafe { arch::_mm256_storeu_pd(destination.as_mut_ptr().cast(), dosages) };
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn decode_dosages<const LINEAR: bool>(
    probabilities: &[u8],
    output: &mut [MaybeUninit<f64>],
    collect_counts: bool,
) -> Option<DosageSummary> {
    let mut summary = EightBitRawIntegerSummary::new(collect_counts);
    let (blocks, tail) = probabilities.as_chunks::<VECTOR_BYTES>();
    let (destinations, output_tail) = output.as_chunks_mut::<SAMPLES_PER_VECTOR>();
    for (batch, targets) in
        blocks.chunks(ACCUMULATION_VECTOR_LIMIT).zip(destinations.chunks_mut(ACCUMULATION_VECTOR_LIMIT))
    {
        let mut accumulators = Accumulators::new();
        for (block, target) in batch.iter().zip(targets) {
            let pairs = load_block(block);
            if arch::_mm256_testz_si256(pair_sums(pairs), arch::_mm256_set1_epi16(256)) == 0 {
                return None;
            }
            let raw = accumulators.record(pairs, collect_counts);
            write_dosages::<LINEAR>(raw, target);
        }
        accumulators.flush(&mut summary);
    }
    summary.selected_observation_count =
        i32::try_from(blocks.len() * SAMPLES_PER_VECTOR).expect("sample count should fit i32");
    super::decode_scalar_pairs::<LINEAR>(tail, output_tail, &mut summary).then(|| summary.into_decode_summary())
}

#[target_feature(enable = "avx2")]
pub(super) fn copy_validated_pairs(
    probabilities: &[u8],
    output: &mut [MaybeUninit<u8>],
    collect_counts: bool,
) -> DosageSummary {
    let mut summary = EightBitRawIntegerSummary::new(collect_counts);
    let (blocks, tail) = probabilities.as_chunks::<VECTOR_BYTES>();
    let (destinations, output_tail) = output.as_chunks_mut::<VECTOR_BYTES>();
    // Process four vectors before checking the reduction limit. On long
    // rows this keeps copying and statistics in one pass. A simple inner
    // loop over a whole reduction batch allowed LLVM to split off memcpy.
    let (groups, leftovers) = blocks.as_chunks::<VECTORS_PER_COPY_GROUP>();
    let (output_groups, output_leftovers) = destinations.as_chunks_mut::<VECTORS_PER_COPY_GROUP>();
    let mut accumulators = Accumulators::new();
    let mut vectors_since_flush = 0;
    for (inputs, outputs) in groups.iter().zip(output_groups) {
        for (block, target) in inputs.iter().zip(outputs) {
            let pairs = load_block(block);
            target.write_copy_of_slice(block);
            accumulators.record(pairs, collect_counts);
        }
        vectors_since_flush += VECTORS_PER_COPY_GROUP;
        if vectors_since_flush == ACCUMULATION_VECTOR_LIMIT {
            accumulators.flush(&mut summary);
            accumulators = Accumulators::new();
            vectors_since_flush = 0;
        }
    }
    // The limit is a multiple of the group size, so the partial group
    // always fits in the remaining accumulator capacity.
    for (block, target) in leftovers.iter().zip(output_leftovers) {
        let pairs = load_block(block);
        target.write_copy_of_slice(block);
        accumulators.record(pairs, collect_counts);
    }
    accumulators.flush(&mut summary);
    summary.selected_observation_count =
        i32::try_from(blocks.len() * SAMPLES_PER_VECTOR).expect("sample count should fit i32");
    super::copy_scalar_pairs(tail, output_tail, &mut summary);
    summary.into_decode_summary()
}
