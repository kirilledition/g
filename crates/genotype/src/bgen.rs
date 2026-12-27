mod decode;
mod error;
mod format;
mod hardcall;
mod index;
mod index_cache;
mod metadata;
mod packed8;
mod packed8_cache;
mod raw_deflate;
mod reader;
mod sample_selection;
mod simd;

pub use decode::RegenieInfo;
pub use error::BgenError;
pub(in crate::bgen) use format::CompressionType;
pub use hardcall::HardcallMatrix;
pub use index_cache::BGEN_INDEX_CACHE_CAPACITY;
pub use raw_deflate::{
    CompressedPacked8Batch, CompressedPacked8BatchLayout, CompressedPacked8SampleSelection, CompressedPacked8Transfer,
};
pub use reader::{BgenReadSession, BgenReaderCore, DosageBatchWithInfo};
