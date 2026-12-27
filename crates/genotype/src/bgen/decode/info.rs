use std::ops::Range;
use std::sync::OnceLock;

use rayon::prelude::*;

use super::matrix::{ThreadScratch, exact_eight_bit_probability_pairs};
use super::probability::{
    MISSING_SAMPLE_FLAG_MASK, PackedProbabilityReader, parse_layout_two_probability_block, read_probability_block,
    validate_layout_two_probability_values,
};
use crate::bgen::BgenError;
use crate::bgen::reader::{BgenReaderCore, validate_variant_bounds};

/// Posterior INFO before thresholding or rounding to the output column type.
#[derive(Clone, Copy, Debug)]
pub struct RegenieInfo {
    /// INFO among observed calls for this phenotype.
    pub trait_info: f64,
    /// INFO among observed calls for all participants in the panel.
    pub union_info: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Membership {
    Outside,
    UnionOnly,
    Target,
}

fn memberships(sample_count: usize, samples: &[usize], union: &[usize]) -> Result<Vec<Membership>, BgenError> {
    let mut result = vec![Membership::Outside; sample_count];
    for &index in union {
        if index >= sample_count || result[index] != Membership::Outside {
            return Err(BgenError::Range(format!("Invalid or duplicate INFO union sample index {index}.")));
        }
        result[index] = Membership::UnionOnly;
    }
    for &index in samples {
        if result.get(index) != Some(&Membership::UnionOnly) {
            return Err(BgenError::Range(format!(
                "INFO phenotype sample index {index} is duplicated or outside the union."
            )));
        }
        result[index] = Membership::Target;
    }
    Ok(result)
}

/// A session caches its first union and checks the complete key on reuse.
#[derive(Clone, Debug)]
pub(in crate::bgen) struct InfoSelection {
    union: Option<Box<[usize]>>,
    membership: Vec<Membership>,
}

impl InfoSelection {
    pub(in crate::bgen) fn new(
        sample_count: usize,
        samples: &super::SampleSelection,
        union: Option<&[usize]>,
    ) -> Result<Self, BgenError> {
        let target: Vec<_> = (0..sample_count).filter(|&index| samples.selected_index(index).is_some()).collect();
        let membership = memberships(sample_count, &target, union.unwrap_or(&target))?;
        Ok(Self { union: union.map(Box::from), membership })
    }

    pub(in crate::bgen) fn matches(&self, union: Option<&[usize]>) -> bool {
        self.union.as_deref() == union
    }
}

/// Write each logical variant exactly once across independently scheduled tiles.
#[derive(Clone, Copy)]
pub(in crate::bgen) struct InfoSink<'batch> {
    pub(in crate::bgen) selection: &'batch InfoSelection,
    pub(in crate::bgen) scores: &'batch [OnceLock<RegenieInfo>],
}

impl InfoSink<'_> {
    pub(super) fn record(&self, index: usize, sums: PanelSums) {
        self.scores[index].set(sums.finish()).expect("one INFO record per logical variant");
    }

    pub(super) fn membership(&self) -> &[Membership] {
        &self.selection.membership
    }
}

#[derive(Default)]
struct PosteriorSums {
    observed: u32,
    dosage: f64,
    variance: f64,
}

impl PosteriorSums {
    fn add(&mut self, dosage: f64, variance: f64) {
        self.observed += 1;
        self.dosage += dosage;
        self.variance += variance;
    }

    fn info(&self) -> f64 {
        if self.observed == 0 {
            return f64::NAN;
        }
        let alleles = 2.0 * f64::from(self.observed);
        let frequency = self.dosage / alleles;
        if matches!(frequency, 0.0 | 1.0) {
            return 1.0;
        }
        1.0 - self.variance / (alleles * frequency * (1.0 - frequency))
    }
}

#[derive(Default)]
pub(super) struct PanelSums {
    union: PosteriorSums,
    excluded: PosteriorSums,
}

impl PanelSums {
    #[inline]
    pub(super) fn add(&mut self, membership: Membership, first: u32, second: u32, width: u8, reciprocal: f64) {
        if membership == Membership::Outside {
            return;
        }
        // The REGENIE 4.1.3 binary scales the two weights separately in
        // its specialized 8/16-bit decoders. The generic decoder scales
        // their sum. Validation guarantees the unphased sum fits in u32.
        let heterozygote = f64::from(second) * reciprocal;
        let stored = if matches!(width, 8 | 16) {
            f64::from(first) * reciprocal + heterozygote
        } else {
            f64::from(first + second) * reciprocal
        };
        let alternate = (1.0 - stored).max(0.0);
        let dosage = heterozygote + 2.0 * alternate;
        let variance = (4.0 * alternate + heterozygote) - dosage * dosage;
        self.union.add(dosage, variance);
        if membership == Membership::UnionOnly {
            self.excluded.add(dosage, variance);
        }
    }

    fn finish(self) -> RegenieInfo {
        // REGENIE subtracts omitted calls from the union totals. Summing just
        // the target samples can change membership at an exact INFO cutoff.
        let target = PosteriorSums {
            observed: self.union.observed - self.excluded.observed,
            dosage: self.union.dosage - self.excluded.dosage,
            variance: self.union.variance - self.excluded.variance,
        };
        RegenieInfo { trait_info: target.info(), union_info: self.union.info() }
    }
}

fn posterior_info(bytes: &[u8], selection: &[Membership]) -> Result<RegenieInfo, BgenError> {
    let block = parse_layout_two_probability_block(bytes, selection.len())?;
    validate_layout_two_probability_values(&block, selection.len())?;
    if block.phased_flag != 0 {
        return Err(BgenError::UnsupportedFormat("REGENIE INFO requires unphased diploid BGEN probabilities.".into()));
    }
    let mut sums = PanelSums::default();
    let entries = selection.iter().zip(block.sample_ploidy_and_missingness);
    // Preserve binary64 operations in file order, including reconstruction
    // of the implicit probability before evaluating the second moment.
    let width = block.probability_bit_count;
    let reciprocal = 1.0 / f64::from(u32::MAX >> (32 - width));
    if width == 8 {
        for ((&membership, &flags), &[first, second]) in
            entries.zip(exact_eight_bit_probability_pairs(block.probability_bytes))
        {
            if membership != Membership::Outside && flags & MISSING_SAMPLE_FLAG_MASK == 0 {
                sums.add(membership, u32::from(first), u32::from(second), width, reciprocal);
            }
        }
    } else {
        let mut reader = PackedProbabilityReader::new(block.probability_bytes);
        for (&membership, &flags) in entries {
            let first = reader.read_probability(width)?;
            let second = reader.read_probability(width)?;
            if membership != Membership::Outside && flags & MISSING_SAMPLE_FLAG_MASK == 0 {
                sums.add(membership, first, second, width, reciprocal);
            }
        }
    }
    Ok(sums.finish())
}

impl BgenReaderCore {
    /// Compute REGENIE reference-first posterior INFO for each variant in source order.
    ///
    /// Supply zero-based BGEN indices for a phenotype and its enclosing sample union.
    /// Use the same selection for both arguments to reproduce an individual scan.
    /// Missing genotypes are omitted. A selection with no observed calls yields `NaN`.
    ///
    /// # Errors
    ///
    /// Rejects invalid or duplicate indices, a phenotype outside the union,
    /// changed sources, malformed records and unsupported probability encodings.
    pub fn regenie_info(
        &self,
        variants: Range<usize>,
        samples: &[usize],
        union: &[usize],
    ) -> Result<Vec<RegenieInfo>, BgenError> {
        validate_variant_bounds(variants.start, variants.end, self.variant_count())?;
        let selection = memberships(self.sample_count(), samples, union)?;
        self.ensure_source_unchanged("BGEN source changed before INFO calculation.")?;
        let start = variants.start;
        let scores = self.variant_records[variants]
            .par_iter()
            .enumerate()
            .map_init(ThreadScratch::default, |scratch, (offset, record)| {
                read_probability_block(&self.mmap, self.compression_type, record, scratch)
                    .and_then(|block| posterior_info(block, &selection))
                    .map_err(|error| self.contextualize_variant_error(start + offset, error))
            })
            .collect::<Result<Vec<_>, BgenError>>()?;
        self.ensure_source_unchanged("BGEN source changed during INFO calculation.")?;
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::probability_block;
    use super::*;

    #[test]
    fn hard_calls_have_unit_info_at_every_probability_width() {
        for width in 1..=32 {
            let maximum = u32::MAX >> (32 - width);
            let bytes = probability_block(3, &[2; 3], 0, width, &[maximum, 0, 0, maximum, 0, 0]);
            let score = posterior_info(&bytes, &[Membership::Target; 3]).expect("hard calls should decode");
            assert_eq!(score.trait_info.to_bits(), 1.0_f64.to_bits(), "width {width}");
            assert_eq!(score.union_info.to_bits(), score.trait_info.to_bits());
        }
    }

    #[test]
    fn rejects_phased_data_and_invalid_probabilities_outside_the_selection() {
        let selection = [Membership::Outside, Membership::Target];
        let phased = probability_block(2, &[2; 2], 1, 8, &[255, 0, 0, 0]);
        assert!(matches!(posterior_info(&phased, &selection), Err(BgenError::UnsupportedFormat(_))));
        let invalid = probability_block(2, &[2; 2], 0, 8, &[255, 1, 0, 0]);
        assert!(matches!(posterior_info(&invalid, &selection), Err(BgenError::InvalidFormat(_))));
    }

    #[test]
    fn exact_cutoff_preserves_decoder_arithmetic() {
        // Each case has mathematical INFO 0.8. In binary64 they distinguish
        // division, reciprocal multiplication and summing the raw weights.
        for (width, weight, passes) in [(8, 6, false), (8, 9, false), (16, 6, true), (32, 6, false)] {
            let scale = (u32::MAX >> (32 - width)) / 255;
            let other = 51 - weight;
            let weights = [255, 0, weight, 255 - 2 * weight, other, 255 - 2 * other, 0, 0];
            let bytes = probability_block(4, &[2; 4], 0, width, &weights.map(|value| value * scale));
            let score = posterior_info(&bytes, &[Membership::Target; 4]).expect("tied marker should decode");
            assert_eq!(score.trait_info >= 0.8, passes, "width {width}, weight {weight}");
        }
    }

    #[test]
    fn exact_cutoff_follows_file_order_in_binary64() {
        // The two permutations have identical posterior distributions.
        // REGENIE 4.1.3 retains only the reverse order at --minINFO 0.8.
        let mut groups = [[255, 0], [25, 205], [26, 203], [0, 0]];
        for passes in [false, true] {
            let weights: Vec<u32> =
                groups.into_iter().flat_map(|pair| std::iter::repeat_n(pair, 600)).flatten().collect();
            let bytes = probability_block(2400, &[2; 2400], 0, 8, &weights);
            let score = posterior_info(&bytes, &[Membership::Target; 2400]).expect("tied marker should decode");
            assert_eq!(score.trait_info >= 0.8, passes);
            groups.reverse();
        }
    }
}
