//! Public genotype crate facade.

pub use crate::bgen::{
    BGEN_INDEX_CACHE_CAPACITY, BgenError, BgenReadSession, BgenReaderCore, CompressedPacked8Batch,
    CompressedPacked8BatchLayout, CompressedPacked8SampleSelection, CompressedPacked8Transfer, DosageBatchWithInfo,
    HardcallMatrix, RegenieInfo,
};
pub use crate::common::{
    ChunkComputeStatistics, ChunkSpec, ChunkStatisticsPolicy, ChunkStats, GenotypeBatch, GenotypeBatchPayload,
    OwnedGenotypeBuffer, Packed8Compatibility, Packed8RawStatistics, PooledPacked8Buffer,
};
pub use crate::error::{GenotypeError, GenotypeResult};
