//! Genotype reader and preprocessing contracts.

use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, Mutex};

use g_genotype_contracts::ChunkOutputStatistics;

use crate::bgen::CompressedPacked8Batch;

// One decoded batch, one active compute batch, and one pending submission can
// retain host input concurrently. Excess outstanding buffers drop instead of
// blocking the bounded scheduler.
const SESSION_BUFFER_POOL_CAPACITY: usize = 3;

pub(crate) const EIGHT_BIT_PROBABILITY_SCALE_RECIPROCAL: f32 = 1.0_f32 / 255.0_f32;

pub(crate) struct SessionBufferPool<Buffer> {
    available_buffers: Mutex<Vec<Buffer>>,
}

impl<Buffer> Default for SessionBufferPool<Buffer> {
    fn default() -> Self {
        Self { available_buffers: Mutex::new(Vec::new()) }
    }
}

impl<Buffer> SessionBufferPool<Buffer> {
    pub(crate) fn take_matching(&self, matches: impl Fn(&Buffer) -> bool) -> Option<Buffer> {
        let mut available_buffers = self.available_buffers.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let matching_buffer_index = available_buffers.iter().position(matches)?;
        Some(available_buffers.swap_remove(matching_buffer_index))
    }

    pub(crate) fn release(&self, buffer: Buffer) {
        let mut available_buffers = self.available_buffers.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if available_buffers.len() < SESSION_BUFFER_POOL_CAPACITY {
            available_buffers.push(buffer);
        }
    }
}

impl<Buffer> fmt::Debug for SessionBufferPool<Buffer> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let available_buffers = self.available_buffers.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        formatter
            .debug_struct("SessionBufferPool")
            .field("available_buffer_count", &available_buffers.len())
            .finish_non_exhaustive()
    }
}

pub(crate) type Packed8BufferPool = SessionBufferPool<Vec<u8>>;

/// Immutable packed probability bytes that return session-managed allocations to their pool on drop.
pub struct PooledPacked8Buffer {
    pub(crate) values: Vec<u8>,
    pool: Option<Arc<Packed8BufferPool>>,
}

impl PooledPacked8Buffer {
    pub(crate) fn acquire(pool: &Arc<Packed8BufferPool>, required_capacity: usize) -> Self {
        let values = pool
            .take_matching(|buffer| buffer.capacity() == required_capacity)
            .unwrap_or_else(|| Vec::with_capacity(required_capacity));
        Self { values, pool: Some(Arc::clone(pool)) }
    }
}

impl fmt::Debug for PooledPacked8Buffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PooledPacked8Buffer")
            .field("value_count", &self.values.len())
            .field("capacity", &self.values.capacity())
            .finish_non_exhaustive()
    }
}

impl PartialEq for PooledPacked8Buffer {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl Eq for PooledPacked8Buffer {}

impl Deref for PooledPacked8Buffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl From<Vec<u8>> for PooledPacked8Buffer {
    fn from(values: Vec<u8>) -> Self {
        Self { values, pool: None }
    }
}

impl Drop for PooledPacked8Buffer {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.as_ref() {
            let mut values = std::mem::take(&mut self.values);
            values.clear();
            pool.release(values);
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DosageSummary {
    pub(crate) dosage_sum: f64,
    pub(crate) dosage_square_sum: f64,
    pub(crate) observation_count: i32,
    pub(crate) constant_dosage: bool,
    pub(crate) zero_count: i32,
    pub(crate) homozygous_alternate_count: i32,
    pub(crate) low_minor_allele_count: bool,
}

#[derive(Debug, Eq, PartialEq)]
pub struct ChunkSpec {
    pub variant_start_index: usize,
    pub variant_stop_index: usize,
}

#[derive(Debug, PartialEq)]
pub struct ChunkStats {
    pub output: ChunkOutputStatistics,
    pub compute: ChunkComputeStatistics,
}

#[derive(Debug, PartialEq)]
pub struct ChunkComputeStatistics {
    pub genotype_mean: Vec<f32>,
    pub imputed_dosage_square_sum: Option<Vec<f32>>,
    pub sparse_candidate_mask: Option<Vec<bool>>,
}

/// Representation requested for a host-decoded variant-major batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VariantMajorFormat {
    /// Standard alternate-allele dosages.
    Dosage,
    /// Linear score input. Orient wide records before scaling for the intercept-dependent shift.
    LinearScore,
    /// Binary score input. Wide records require native orientation before delivery.
    BinaryScore,
    /// Binary score and Firth input. Orient and scale integer probabilities in f64 at every bit depth.
    BinaryScore64,
    /// REGENIE-oriented dosages, with the original ALT mean retained for effect signs.
    OrientedDosage,
    /// Unmodified BGEN probability pairs.
    Packed8,
}

/// Owned variant-major genotype values transferred into association compute.
#[derive(Debug, PartialEq)]
pub enum OwnedGenotypeBuffer {
    /// Alternate-allele dosage values with shape `variants x samples`.
    Dosage(Vec<f32>),
    /// Dosages already flipped where the native ALT mean exceeds one.
    OrientedDosage(Vec<f32>),
    /// Dosages oriented before delivery for wide probabilities or full-precision binary association.
    OrientedDosage64(Vec<f64>),
    /// BGEN probability pairs with shape `variants x samples x 2`.
    Packed8(PooledPacked8Buffer),
}

/// One genotype batch ready for association scheduling.
#[derive(Debug)]
pub struct GenotypeBatch {
    pub variant_start_index: usize,
    pub logical_variant_count: usize,
    pub compute_variant_count: usize,
    pub sample_count: usize,
    pub payload: GenotypeBatchPayload,
}

/// Mutually exclusive host-decoded and compressed genotype batch storage.
#[derive(Debug)]
pub enum GenotypeBatchPayload {
    /// Host-decoded values and their output and compute summaries.
    Decoded { genotypes: OwnedGenotypeBuffer, statistics: ChunkStats },
    /// Raw-DEFLATE members to decode directly on the device.
    CompressedPacked8(CompressedPacked8Batch),
}

/// Exact integer packed8 summaries materialized after device computation.
#[derive(Debug, Eq, PartialEq)]
pub struct Packed8RawStatistics {
    pub dosage_sums: Vec<u64>,
    pub dosage_square_sums: Vec<u64>,
    pub statuses: Vec<u32>,
    pub selected_sample_count: usize,
}

/// Per-run policy for statistics retained after genotype decoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkStatisticsPolicy {
    pub retain_imputed_dosage_square_sum: bool,
    pub collect_sparse_candidate_mask: bool,
}

/// Result of validating whether a BGEN can use packed8 GPU delivery.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Packed8Compatibility {
    /// Probability pairs can be transferred and decoded as packed bytes.
    Compatible,
    /// The BGEN is valid for dosage delivery but not packed8 delivery.
    RequiresDosage,
}
