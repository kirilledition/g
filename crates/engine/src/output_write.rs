//! Association result delivery to native output sessions.

use std::sync::Arc;

use crate::association_scheduler::CompletedGenotypeStatistics;
use g_output::{
    NativeChunkHandle, NativeVariantMetadataHandle, OutputError, OutputWriterSession, Regenie2StatisticBatch,
};

/// Write one completed trait-major association batch.
///
/// # Errors
///
/// Returns an error for mismatched cached columns, inconsistent result shapes,
/// a rejected writer submission or duplicate publication to a cache slot.
pub(crate) fn write_host_association_batch(
    info: Option<crate::info_filter::InfoSelection>,
    writer_sessions: &[Arc<OutputWriterSession>],
    active_trait_indices: Option<&[usize]>,
    variant_start_index: usize,
    metadata: NativeVariantMetadataHandle,
    statistics: CompletedGenotypeStatistics,
    result: Regenie2StatisticBatch,
) -> Result<(), OutputError> {
    let chunk_identifier = i64::try_from(variant_start_index)
        .map_err(|_| OutputError::InvalidInput("Variant start index does not fit into int64 output.".to_string()))?;
    let (chunk_handle, output_columns) = match statistics {
        CompletedGenotypeStatistics::Fresh { statistics, output_columns } => {
            (NativeChunkHandle::try_new(metadata, statistics, chunk_identifier)?, output_columns)
        }
        CompletedGenotypeStatistics::Cached(handle) => {
            handle.validate_reuse(&metadata, chunk_identifier)?;
            (handle, None)
        }
    };
    let filtered =
        info.map(|selection| chunk_handle.with_regenie_info(selection.scores, selection.keep)).transpose()?;
    g_output::write_regenie2_multi_trait_chunk(
        writer_sessions,
        active_trait_indices,
        filtered.as_ref().unwrap_or(&chunk_handle),
        result,
    )?;
    // The backend gates reuse on successful completion of the entire run.
    if let Some(columns) = output_columns {
        columns.set(chunk_handle).map_err(|_| {
            OutputError::InvalidInput("Packed8 output columns were already set for this cache entry.".to_string())
        })?;
    }
    Ok(())
}
