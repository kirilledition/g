//! Public genotype-contract facade.

/// Byte alignment of raw-DEFLATE members within a shared compressed slab.
///
/// The official nvCOMP 6.1 runtime reports a four-byte input requirement.
/// Producers must align both the slab base and every member offset to this
/// boundary so CPU and CUDA consumers share one canonical layout.
pub const RAW_DEFLATE_MEMBER_ALIGNMENT: usize = 4;

pub use crate::metadata::{VariantMetadataColumns, VariantMetadataInvariantError, VariantMetadataStore};
pub use crate::source::BgenSourceIdentity;
pub use crate::statistics::{ChunkOutputStatistics, NullableFloat32Column};
