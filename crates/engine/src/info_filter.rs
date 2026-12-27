//! Optional posterior filtering on the aligned BGEN samples of a delivery.

use std::ops::Range;
use std::sync::Arc;

use g_genotype::{BgenError, BgenReaderCore};
use g_input::AlignedPhenotypeGroup;

/// Retain the input reader for a bounded second pass over each completed chunk.
/// The association kernel and the unfiltered output cache stay independent of the cutoff.
pub(crate) struct InfoFilter {
    reader: Arc<BgenReaderCore>,
    minimum: f64,
    samples: Vec<usize>,
    union: Option<Arc<[usize]>>,
}

pub(crate) struct InfoSelection {
    pub scores: Vec<f64>,
    pub keep: Vec<bool>,
}

impl InfoFilter {
    pub(crate) fn new(
        reader: &Arc<BgenReaderCore>,
        minimum: f64,
        samples: &[usize],
        union: Option<&Arc<[usize]>>,
    ) -> Self {
        Self { reader: Arc::clone(reader), minimum, samples: samples.to_vec(), union: union.cloned() }
    }

    pub(crate) fn select(&self, variants: Range<usize>) -> Result<InfoSelection, BgenError> {
        let union = self.union.as_deref().unwrap_or(&self.samples);
        let measurements = self.reader.regenie_info(variants, &self.samples, union)?;
        let mut scores = Vec::with_capacity(measurements.len());
        let mut keep = Vec::with_capacity(measurements.len());
        for measurement in measurements {
            let trait_info = measurement.trait_info;
            let union_info = measurement.union_info;
            // Compare before converting the reported INFO to the public Float32 type.
            keep.push(
                trait_info.is_finite()
                    && union_info.is_finite()
                    && trait_info >= self.minimum
                    && union_info >= self.minimum,
            );
            scores.push(trait_info);
        }
        Ok(InfoSelection { scores, keep })
    }
}

/// Include every aligned group in the joint mask, even when a resumed group has no pending chunks.
pub(crate) fn joint_samples(
    input: &g_plan::InputPlan,
    groups: &[AlignedPhenotypeGroup],
    sample_count: usize,
) -> Option<Arc<[usize]>> {
    if input.minimum_info.is_none() || input.info_scope != g_plan::InfoScope::Joint {
        return None;
    }
    let mut included = vec![false; sample_count];
    for group in groups {
        for &sample in &group.sample_indices {
            included[sample] = true;
        }
    }
    Some(included.into_iter().enumerate().filter_map(|(sample, keep)| keep.then_some(sample)).collect())
}
