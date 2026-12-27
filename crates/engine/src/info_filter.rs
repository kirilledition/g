//! Optional posterior filtering on the aligned BGEN samples of a delivery.

use std::sync::Arc;

use g_genotype::RegenieInfo;
use g_input::AlignedPhenotypeGroup;

/// Group-scoped policy. Probability data never outlive dosage decoding.
pub(crate) struct InfoFilter {
    minimum: f64,
    pub(crate) union: Option<Arc<[usize]>>,
}

pub(crate) struct InfoSelection {
    pub scores: Vec<f64>,
    pub keep: Vec<bool>,
}

impl InfoFilter {
    pub(crate) fn new(minimum: f64, union: Option<Arc<[usize]>>) -> Self {
        Self { minimum, union }
    }

    pub(crate) fn select(&self, measurements: Vec<RegenieInfo>) -> InfoSelection {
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
        InfoSelection { scores, keep }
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
