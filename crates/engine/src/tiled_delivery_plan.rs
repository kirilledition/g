//! Checked admission and pending-range planning for shared GPU source batches.

use std::collections::BTreeMap;

const SHARED_SOURCE_BYTE_LIMIT: usize = 128 * 1024 * 1024;
const RETAINED_STATE_BYTE_LIMIT: usize = 64 * 1024 * 1024;
const PRIVATE_BATCH_BYTE_LIMIT: usize = 768 * 1024 * 1024;
// Each group owns two pipeline workers, including for tiny sample masks.
const MAX_GROUPS: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TiledGroupGeometry {
    pub(crate) samples: usize,
    pub(crate) covariates: usize,
    pub(crate) traits: usize,
    pub(crate) binary: bool,
}

/// Return the longest qualified prefix fitting a single shared source.
///
/// The source charge includes full-source packed pairs and verification statuses.
/// Charge one private selected batch, statistics and results per pipeline. All
/// pipelines drain before selecting another block. Compiler temporaries, solver
/// workspaces and allocator reserves are outside these payload budgets.
#[must_use]
pub(crate) fn tile_width(
    compute_variant_count: usize,
    file_sample_count: usize,
    groups: impl IntoIterator<Item = TiledGroupGeometry>,
) -> usize {
    let source_bytes = file_sample_count
        .checked_mul(2)
        .and_then(|sample_bytes| sample_bytes.checked_add(4))
        .and_then(|variant_bytes| variant_bytes.checked_mul(compute_variant_count));
    if file_sample_count == 0
        || compute_variant_count == 0
        || source_bytes.is_none_or(|bytes| bytes > SHARED_SOURCE_BYTE_LIMIT)
    {
        return 0;
    }
    let mut state_budget = RETAINED_STATE_BYTE_LIMIT;
    let mut batch_budget = PRIVATE_BATCH_BYTE_LIMIT;
    let mut admitted = 0;
    let mut binary = false;
    for group in groups.into_iter().take(MAX_GROUPS) {
        if group.samples == 0 || group.samples > file_sample_count || group.covariates == 0 || group.traits == 0 {
            break;
        }
        let Some(state_remaining) = retained_group_bytes(&group).and_then(|bytes| state_budget.checked_sub(bytes))
        else {
            break;
        };
        let Some(batch_remaining) =
            private_batch_bytes(&group, compute_variant_count).and_then(|bytes| batch_budget.checked_sub(bytes))
        else {
            break;
        };
        state_budget = state_remaining;
        batch_budget = batch_remaining;
        admitted += 1;
        binary |= group.binary;
    }
    // The binary score path amortized the per-block drain with eight
    // consumers. Two groups were slower than independent streaming.
    if binary && admitted < MAX_GROUPS { 0 } else { admitted }
}

fn private_batch_bytes(group: &TiledGroupGeometry, variants: usize) -> Option<usize> {
    // Two packed bytes per sample. QT owns two u64 totals, the u32 status
    // and two f64 moments per variant. Keep the binary statistics allowance.
    let statistics_bytes = if group.binary { 32 } else { 36 };
    group
        .samples
        .checked_mul(2)?
        .checked_add(statistics_bytes)?
        .checked_add(group.traits.checked_mul(32)?)?
        .checked_mul(variants)
}

fn retained_group_bytes(group: &TiledGroupGeometry) -> Option<usize> {
    if group.binary {
        // Conservatively allow eight bytes per element for projections,
        // weights, offsets and summary scalars.
        let trait_rows = group.covariates.checked_mul(2)?.checked_add(6)?.checked_mul(group.traits)?;
        let sample_rows = trait_rows.checked_add(group.covariates)?.checked_add(1)?;
        return sample_rows.checked_mul(group.samples)?.checked_mul(8)?.checked_add(group.traits.checked_mul(24)?);
    }
    // Keep Q, the centered design and residuals, plus the stacked chromosome
    // rows. Count the shared design, column norms and triangular factor once.
    let sample_rows = group.covariates.checked_mul(3)?.checked_add(group.traits.checked_mul(2)?)?;
    let sample_values = sample_rows.checked_mul(group.samples)?;
    let design_values = group.covariates.checked_mul(group.covariates.checked_add(1)?)?;
    // One projection per trait and covariate, a scale and a null sum per
    // trait, two degrees-of-freedom scalars and one word for intercept flags.
    let summaries = group.traits.checked_mul(group.covariates.checked_add(2)?)?.checked_add(3)?;
    sample_values
        .checked_add(design_values)?
        .checked_add(summaries)?
        .checked_mul(8)?
        .checked_add(group.samples.checked_mul(4)?)
}

/// Return the ascending union of pending chunks, deduplicating exact ranges.
///
/// Plans may be empty or have different pending subsets.
///
/// # Errors
///
/// Rejects empty or reversed ranges, conflicting stops for the same start, and
/// overlaps between distinct ranges. Adjacent ranges remain separate chunks.
pub(crate) fn merge_pending_chunks<'chunk>(
    chunks: impl IntoIterator<Item = &'chunk g_genotype::ChunkSpec>,
) -> Result<Vec<g_genotype::ChunkSpec>, String> {
    let mut ranges = BTreeMap::new();
    for chunk in chunks {
        if chunk.variant_start_index >= chunk.variant_stop_index {
            return Err(format!(
                "Invalid pending chunk range {}..{}: start must precede stop.",
                chunk.variant_start_index, chunk.variant_stop_index
            ));
        }
        if let Some(existing_stop) = ranges.insert(chunk.variant_start_index, chunk.variant_stop_index)
            && existing_stop != chunk.variant_stop_index
        {
            return Err(format!(
                "Conflicting pending chunk ranges at {}: stops {existing_stop} and {}.",
                chunk.variant_start_index, chunk.variant_stop_index
            ));
        }
    }
    let mut merged = Vec::with_capacity(ranges.len());
    let mut previous_stop = None;
    for (variant_start_index, variant_stop_index) in ranges {
        if let Some(stop) = previous_stop
            && variant_start_index < stop
        {
            return Err(format!(
                "Overlapping pending chunk range {variant_start_index}..{variant_stop_index} before previous stop {stop}."
            ));
        }
        merged.push(g_genotype::ChunkSpec { variant_start_index, variant_stop_index });
        previous_stop = Some(variant_stop_index);
    }
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::{TiledGroupGeometry, tile_width};

    fn within_retained_memory_limits(variants: usize, samples: usize, groups: &[TiledGroupGeometry]) -> bool {
        groups.len() >= 2 && tile_width(variants, samples, groups.iter().copied()) == groups.len()
    }

    fn merge_pending_chunks(
        left: &[g_genotype::ChunkSpec],
        right: &[g_genotype::ChunkSpec],
    ) -> Result<Vec<g_genotype::ChunkSpec>, String> {
        super::merge_pending_chunks(left.iter().chain(right))
    }

    fn geometry(samples: usize) -> TiledGroupGeometry {
        TiledGroupGeometry { samples, covariates: 1, traits: 1, binary: false }
    }

    fn chunk(variant_start_index: usize, variant_stop_index: usize) -> g_genotype::ChunkSpec {
        g_genotype::ChunkSpec { variant_start_index, variant_stop_index }
    }

    #[test]
    fn source_budget_accepts_exact_ceiling_and_rejects_next_variant() {
        let groups = [geometry(1); 2];
        assert!(within_retained_memory_limits(65_536, 1_022, &groups));
        assert!(!within_retained_memory_limits(65_537, 1_022, &groups));
    }

    #[test]
    fn state_budget_accepts_last_fitting_sample_and_rejects_next_sample() {
        // Each one-trait, one-covariate group retains 44 * samples + 64 bytes.
        // A total of 1,525,189 samples leaves 36 bytes in the 64 MiB budget.
        let mut groups = [geometry(190_648); 8];
        groups[7].samples += 5;
        assert!(within_retained_memory_limits(1, 190_653, &groups));
        groups[7].samples += 1;
        assert!(!within_retained_memory_limits(1, 190_654, &groups));
    }

    #[test]
    fn quantitative_group_includes_shared_design_and_factorization() {
        let group = TiledGroupGeometry { samples: 100, covariates: 3, traits: 2, binary: false };
        // 1300 sample values, 12 design values, 13 summaries, 100 indices.
        assert_eq!(super::retained_group_bytes(&group), Some(11_000));
        let excessive = TiledGroupGeometry { samples: 1, covariates: usize::MAX / 16, ..group };
        assert_eq!(super::retained_group_bytes(&excessive), None);
    }

    #[test]
    fn quantitative_private_batches_include_both_double_precision_moments() {
        // Each batch uses (2 * 3038 + 36 + 32) * 16384 bytes, exactly 96 MiB.
        let mut groups = [geometry(3_038); 8];
        assert!(within_retained_memory_limits(16_384, 3_038, &groups));
        groups[7].samples += 1;
        assert!(!within_retained_memory_limits(16_384, 3_039, &groups));
    }

    #[test]
    fn admission_requires_bounded_positive_consistent_groups() {
        let valid = geometry(1);
        assert!(!within_retained_memory_limits(1, 1, &[]));
        assert!(!within_retained_memory_limits(1, 1, &[valid]));
        assert!(within_retained_memory_limits(1, 1, &[valid; 8]));
        assert!(!within_retained_memory_limits(1, 1, &[valid; 9]));
        assert!(!within_retained_memory_limits(0, 1, &[valid; 2]));
        assert!(!within_retained_memory_limits(1, 0, &[valid; 2]));
        for invalid in [
            geometry(0),
            geometry(2),
            TiledGroupGeometry { covariates: 0, ..valid },
            TiledGroupGeometry { traits: 0, ..valid },
        ] {
            assert!(!within_retained_memory_limits(1, 1, &[valid, invalid]));
            assert!(!within_retained_memory_limits(1, 1, &[invalid, valid]));
        }
    }

    #[test]
    fn admission_rejects_overflow_without_wrapping() {
        let valid = geometry(1);
        assert!(!within_retained_memory_limits(usize::MAX, 1, &[valid; 2]));
        assert!(!within_retained_memory_limits(1, usize::MAX, &[valid; 2]));
        for invalid in [
            TiledGroupGeometry { covariates: usize::MAX, ..valid },
            TiledGroupGeometry { traits: usize::MAX, ..valid },
            TiledGroupGeometry { covariates: usize::MAX / 8, traits: usize::MAX / 8, ..valid },
        ] {
            assert!(!within_retained_memory_limits(1, 1, &[valid, invalid]));
        }
    }

    #[test]
    fn merges_asymmetric_plans_in_order_and_deduplicates_exact_ranges() {
        let left = [chunk(8, 12), chunk(0, 4), chunk(8, 12)];
        let right = [chunk(4, 8), chunk(8, 12), chunk(20, 24)];
        let expected = vec![chunk(0, 4), chunk(4, 8), chunk(8, 12), chunk(20, 24)];
        assert_eq!(merge_pending_chunks(&left, &right).unwrap(), expected);
        assert_eq!(merge_pending_chunks(&right, &left).unwrap(), expected);
    }

    #[test]
    fn empty_and_disjoint_pending_plans_are_valid_without_shared_work() {
        let left = [chunk(0, 4)];
        let right = [chunk(8, 12)];
        assert_eq!(merge_pending_chunks(&[], &[]).unwrap(), Vec::<g_genotype::ChunkSpec>::new());
        assert_eq!(merge_pending_chunks(&left, &[]).unwrap(), left);
        assert_eq!(merge_pending_chunks(&[], &right).unwrap(), right);
        assert_eq!(merge_pending_chunks(&left, &right).unwrap(), vec![chunk(0, 4), chunk(8, 12)]);
    }

    #[test]
    fn rejects_invalid_conflicting_and_overlapping_ranges() {
        assert!(merge_pending_chunks(&[chunk(4, 4)], &[]).is_err());
        assert!(merge_pending_chunks(&[], &[chunk(5, 4)]).is_err());
        assert!(merge_pending_chunks(&[chunk(0, 4)], &[chunk(0, 5)]).is_err());
        assert!(merge_pending_chunks(&[chunk(0, 4)], &[chunk(2, 6)]).is_err());
        assert!(merge_pending_chunks(&[chunk(0, 8)], &[chunk(2, 4)]).is_err());
        assert!(merge_pending_chunks(&[chunk(0, 4), chunk(2, 6)], &[]).is_err());
    }

    #[test]
    fn merges_maximum_index_without_arithmetic_overflow() {
        let last = [chunk(usize::MAX - 1, usize::MAX)];
        assert_eq!(merge_pending_chunks(&last, &last).unwrap(), last);
    }

    #[test]
    fn width_accounts_for_private_batches_and_binary_projection_state() {
        assert_eq!(tile_width(16_384, 2_504, [geometry(2_379); 32]), 8);
        assert_eq!(tile_width(16_384, 4_094, [geometry(4_094); 8]), 5);
        assert_eq!(tile_width(16_384, 4_095, [geometry(4_094); 8]), 0);
        let large_binary = TiledGroupGeometry { samples: 2_379, covariates: 31, traits: 35, binary: true };
        let binary = TiledGroupGeometry { binary: true, ..geometry(2_379) };
        assert_eq!(tile_width(16_384, 2_504, [binary; 2]), 0);
        assert_eq!(tile_width(16_384, 2_504, [binary; 7]), 0);
        assert_eq!(tile_width(16_384, 2_504, [binary; 8]), 8);
        assert_eq!(tile_width(16_384, 2_504, [large_binary; 8]), 0);
        assert_eq!(tile_width(16_384, 2_504, [TiledGroupGeometry { covariates: usize::MAX, ..large_binary }; 8]), 0);
    }
}
