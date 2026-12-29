use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;

use g_genotype_contracts::{VariantMetadataColumns, VariantMetadataStore};

use crate::common::{ChunkSpec, Packed8BufferPool, Packed8Compatibility};
use crate::error::GenotypeResult;

use super::decode::{ThreadScratch, VariantDecodeFailure, read_exact_bytes, read_u32_at, u32_to_usize};
use super::error::{BgenError, contextualize_variant_metadata_invariant};
use super::format::CompressionType;
use super::metadata::VariantRecord;
use super::packed8_cache::{Packed8Validation, VARIANTS_PER_BYTE, ValidationCacheEntry};
use super::sample_selection::{SampleSelection, build_sample_selection};
use super::{index, index_cache, packed8};

mod variant_major;
pub use variant_major::DosageBatchWithInfo;

// Layout 2 defines compression in bits 0-1, layout in 2-5 and sample presence in bit 31.
const RESERVED_HEADER_FLAGS: u32 = 0x7fff_ffc0;

#[derive(Debug)]
pub struct BgenReaderCore {
    pub(super) mmap: Mmap,
    source: super::packed8_cache::ValidationCacheSource,
    sample_count: usize,
    variant_count: usize,
    pub(super) compression_type: CompressionType,
    packed8_validation: OnceLock<Packed8Validation>,
    pub(super) can_persist_validation: bool,
    verified_index_generation: Option<u64>,
    pub(super) variant_records: Arc<[VariantRecord]>,
    variant_metadata: Arc<VariantMetadataStore>,
    chromosome_boundary_indices: Arc<[usize]>,
}

/// Immutable per-delivery BGEN decoding context.
#[derive(Debug)]
pub struct BgenReadSession<'reader> {
    pub(super) reader: &'reader BgenReaderCore,
    pub(super) sample_selection: SampleSelection,
    info_selection: OnceLock<super::decode::InfoSelection>,
    binary_dosage_scratch: Option<crate::common::SessionBufferPool<Vec<f64>>>,
    pub(super) packed8_buffer_pool: Arc<Packed8BufferPool>,
    pub(super) compressed_packed8_state: OnceLock<super::raw_deflate::CompressedPacked8SessionState>,
}

impl BgenReaderCore {
    /// Open and index a Layout 2 BGEN source.
    ///
    /// Repeated opens can share verified indexes within this process.
    /// The cache retains up to eight descriptors and 256 `MiB` of estimated
    /// index allocation in total, evicting least recently used entries first.
    /// It retains no mapping. Each open
    /// still maps its own source and checks source identity before publishing
    /// any reused metadata.
    /// Admission requires observing the same opened-file identity for two
    /// monotonic seconds, then parsing it afresh. Initial opens therefore
    /// still parse even old files; recent index snapshots are never reused
    /// across the ambiguity window of second-resolution filesystem timestamps.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be opened or mapped, its header or
    /// variant index is invalid, its layout is unsupported, or it changes while
    /// being indexed.
    pub fn open(bgen_path: &Path) -> Result<Self, BgenError> {
        Self::open_with_index_cache(bgen_path, index_cache::process_index_cache())
    }

    fn open_with_index_cache(
        bgen_path: &Path,
        index_cache: &Mutex<index_cache::IndexCache>,
    ) -> Result<Self, BgenError> {
        let source = super::packed8_cache::ValidationCacheSource::open(bgen_path)?;
        let mmap = unsafe { MmapOptions::new().map(&source.file)? };
        if !source.is_unchanged()? {
            return Err(BgenError::InvalidFormat("BGEN source changed while it was being opened.".to_string()));
        }
        // Acquire admission before reading any parse input, including the
        // header and embedded samples. A long open must not promote header
        // fields captured inside the coarse-timestamp probation window.
        let cached_variant_index =
            index_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).lookup(&source);

        let first_variant_offset = 4 + u32_to_usize(read_u32_at(&mmap, 0)?)?;
        let header_block_length = u32_to_usize(read_u32_at(&mmap, 4)?)?;
        if header_block_length < 20 {
            return Err(BgenError::InvalidFormat(format!(
                "BGEN header block length must be at least 20 bytes. Observed {header_block_length}.",
            )));
        }
        let sample_block_offset = 4 + header_block_length;
        if !(sample_block_offset..=mmap.len()).contains(&first_variant_offset) {
            return Err(BgenError::InvalidFormat(format!(
                "BGEN first variant offset {first_variant_offset} is outside {sample_block_offset}..={}.",
                mmap.len(),
            )));
        }
        let variant_count = u32_to_usize(read_u32_at(&mmap, 8)?)?;
        let sample_count = u32_to_usize(read_u32_at(&mmap, 12)?)?;

        let magic_offset = 16;
        let magic_number = read_exact_bytes(&mmap, magic_offset, 4)?;
        if magic_number != b"bgen" && magic_number != [0_u8, 0, 0, 0] {
            return Err(BgenError::InvalidFormat(
                "BGEN header magic number must be `bgen` or four zero bytes.".to_string(),
            ));
        }

        let header_flags_offset = sample_block_offset - 4;
        let header_flags = read_u32_at(&mmap, header_flags_offset)?;
        if header_flags & RESERVED_HEADER_FLAGS != 0 {
            return Err(BgenError::UnsupportedFormat(format!(
                "BGEN header sets reserved flag bits: {:#010x}.",
                header_flags & RESERVED_HEADER_FLAGS,
            )));
        }
        let compression_type = CompressionType::try_from(header_flags & 0b11)?;
        let layout_identifier = (header_flags >> 2) & 0b1111;
        if layout_identifier != 2 {
            return Err(BgenError::UnsupportedFormat(format!(
                "Only BGEN Layout 2 is supported by the native Rust reader. Observed layout {layout_identifier}.",
            )));
        }
        let contains_embedded_samples = ((header_flags >> 31) & 1) == 1;

        if contains_embedded_samples {
            index::validate_sample_identifier_block(&mmap, sample_block_offset, first_variant_offset, sample_count)?;
        }

        // A whole-second ctime may alias a same-size replacement with restored
        // mtime on BeeGFS. Only publish validation from a fresh or cached index
        // admitted after the existing monotonic source observation window.
        let can_persist_validation = source.identity.change_time_nanoseconds % 1_000_000_000 != 0
            || cached_variant_index.index.is_some()
            || cached_variant_index.admission_observed_at.is_some();
        let mut parsed_variant_index = match cached_variant_index.index {
            Some(cached_index) => cached_index,
            None => {
                index::parse_variant_index(&mmap, first_variant_offset, variant_count, sample_count, compression_type)?
            }
        };
        if !source.is_unchanged()? {
            return Err(BgenError::InvalidFormat(
                "BGEN source changed while its header and variant index were being read.".to_string(),
            ));
        }
        if let Some(admission_observed_at) = cached_variant_index.admission_observed_at {
            index_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(
                &source,
                &mut parsed_variant_index,
                admission_observed_at,
            );
        }

        Ok(Self {
            mmap,
            source,
            sample_count,
            variant_count,
            compression_type,
            packed8_validation: OnceLock::new(),
            can_persist_validation,
            verified_index_generation: parsed_variant_index.generation,
            variant_records: parsed_variant_index.variant_records,
            variant_metadata: parsed_variant_index.variant_metadata,
            chromosome_boundary_indices: parsed_variant_index.chromosome_boundary_indices,
        })
    }

    pub fn sample_count(&self) -> usize {
        self.sample_count
    }

    pub fn variant_count(&self) -> usize {
        self.variant_count
    }

    /// Return the identity captured from the exact BGEN file opened by this reader.
    pub fn source_identity(&self) -> &g_genotype_contracts::BgenSourceIdentity {
        &self.source.identity
    }

    /// Return the process-local generation of this reader's published index.
    ///
    /// Uncached parses, including those during source probation, have no generation.
    /// Existing readers retain their generation after eviction. Reopening and
    /// publishing an evicted index always assigns a new generation.
    #[must_use]
    pub fn verified_index_generation(&self) -> Option<u64> {
        self.verified_index_generation
    }

    /// Plan uncommitted chunks without crossing chromosome boundaries.
    ///
    /// # Errors
    ///
    /// Returns an error when the chunk size is zero or chromosome boundaries
    /// cannot be normalized for this reader.
    pub fn plan_chromosome_homogeneous_chunks(
        &self,
        chunk_size: usize,
        committed_chunk_identifiers: &BTreeSet<usize>,
    ) -> GenotypeResult<Vec<ChunkSpec>> {
        crate::planner::plan_chromosome_homogeneous_chunks(
            self.variant_count,
            chunk_size,
            &self.chromosome_boundary_indices,
            committed_chunk_identifiers,
        )
    }

    /// Build an immutable decoding session for one aligned sample selection.
    ///
    /// # Errors
    ///
    /// Returns an error when the sample selection is invalid.
    pub fn read_session(&self, sample_indices: &[usize]) -> Result<BgenReadSession<'_>, BgenError> {
        self.ensure_source_unchanged("BGEN source changed before genotype delivery began.")?;
        let sample_selection = build_sample_selection(self.sample_count, sample_indices)?;
        Ok(BgenReadSession {
            reader: self,
            sample_selection,
            info_selection: OnceLock::new(),
            binary_dosage_scratch: None,
            packed8_buffer_pool: Arc::new(Packed8BufferPool::default()),
            compressed_packed8_state: OnceLock::new(),
        })
    }

    fn scan_packed8_compatibility(&self) -> Result<Packed8Validation, BgenError> {
        let dosage_bitmap = self
            .variant_records
            .par_chunks(VARIANTS_PER_BYTE)
            .enumerate()
            .map_init(ThreadScratch::default, |thread_scratch, (byte_index, records)| {
                let mut dosage_bits = 0_u8;
                for (bit_index, variant_record) in records.iter().enumerate() {
                    let compatibility = packed8::validate_variant_compatible_with_packed8(
                        &self.mmap,
                        self.compression_type,
                        variant_record,
                        self.sample_count,
                        thread_scratch,
                    )
                    .map_err(|error| {
                        self.contextualize_variant_error(byte_index * VARIANTS_PER_BYTE + bit_index, error)
                    })?;
                    if compatibility == Packed8Compatibility::RequiresDosage {
                        dosage_bits |= 1 << bit_index;
                    }
                }
                Ok(dosage_bits)
            })
            .collect::<Result<Vec<_>, BgenError>>()?;
        Ok(Packed8Validation::from_bitmap(dosage_bitmap))
    }

    /// Resolve packed8 compatibility, reusing a matching persistent scan when available.
    ///
    /// Cache lookup and write failures are deliberately non-fatal: the reader
    /// performs the compatibility scan and preserves packed8 execution for the
    /// current process. BGEN parsing and globally unsupported formats remain errors;
    /// valid inputs that need dosage delivery return a typed outcome.
    ///
    /// # Errors
    ///
    /// Returns an error when the BGEN stream is corrupt or unsupported by both
    /// packed8 and dosage delivery.
    pub fn packed8_compatibility_with_cache(&self) -> Result<Packed8Compatibility, BgenError> {
        self.ensure_source_unchanged("BGEN source changed before packed8 compatibility validation began.")?;
        if let Some(validation) = self.packed8_validation.get() {
            return Ok(validation.compatibility);
        }
        let cache_entry = ValidationCacheEntry::build(self, &self.source).ok().flatten();
        let cached = cache_entry.as_ref().and_then(|entry| entry.read().ok().flatten());
        let validation = if let Some(validation) = cached {
            self.ensure_source_unchanged("BGEN source changed while reading its packed8 validation cache.")?;
            validation
        } else {
            let validation = self.scan_packed8_compatibility()?;
            self.ensure_source_unchanged("BGEN source changed while packed8 compatibility was being validated.")?;
            if self.can_persist_validation
                && let Some(cache_entry) = cache_entry
            {
                let _ = cache_entry.write(&validation);
            }
            validation
        };
        Ok(self.packed8_validation.get_or_init(|| validation).compatibility)
    }

    /// Whether every source sample in this zlib range has passed packed8 validation.
    ///
    /// Unvalidated, empty and out-of-bounds ranges are never eligible for compressed delivery.
    #[must_use]
    pub fn supports_compressed_packed8(&self, variants: std::ops::Range<usize>) -> bool {
        self.compression_type == CompressionType::Zlib
            && !variants.is_empty()
            && variants.end <= self.variant_count
            && self.packed8_validation.get().is_some_and(|validation| validation.compatible_range(variants))
    }

    /// Return shared metadata for a validated half-open variant range.
    ///
    /// # Errors
    ///
    /// Returns an error when the requested range is reversed or exceeds the
    /// indexed variant count.
    pub fn variant_metadata_slice(
        &self,
        variant_start: usize,
        variant_stop: usize,
    ) -> Result<VariantMetadataColumns, BgenError> {
        validate_variant_bounds(variant_start, variant_stop, self.variant_count)?;

        VariantMetadataColumns::new(Arc::clone(&self.variant_metadata), variant_start..variant_stop).map_err(|error| {
            contextualize_variant_metadata_invariant("Indexed BGEN variant metadata violates its invariants", error)
        })
    }

    pub(super) fn validate_packed8_probability_pair_preconditions(&self) -> Result<(), BgenError> {
        if self
            .packed8_validation
            .get()
            .is_some_and(|validation| validation.compatibility == Packed8Compatibility::Compatible)
        {
            return Ok(());
        }
        Err(BgenError::UnsupportedFormat(
            "Packed8 BGEN probability-pair delivery requires packed8 compatibility validation.".to_string(),
        ))
    }

    pub(super) fn contextualize_variant_error(&self, variant_index: usize, error: BgenError) -> BgenError {
        let variant_identifier = self.variant_metadata.variant_identifier(variant_index);
        match error {
            BgenError::InvalidFormat(message) => {
                BgenError::InvalidFormat(format!("Variant '{variant_identifier}': {message}"))
            }
            BgenError::UnsupportedFormat(message) => {
                BgenError::UnsupportedFormat(format!("Variant '{variant_identifier}': {message}"))
            }
            BgenError::Range(message) => BgenError::Range(format!("Variant '{variant_identifier}': {message}")),
            BgenError::Io(source) => BgenError::Io(source),
        }
    }

    fn contextualize_variant_decode_failure(&self, variant_start: usize, failure: VariantDecodeFailure) -> BgenError {
        let Some(relative_variant_index) = failure.relative_variant_index else {
            return failure.source;
        };
        self.contextualize_variant_error(variant_start + relative_variant_index, failure.source)
    }

    pub(super) fn ensure_source_unchanged(&self, message: &'static str) -> Result<(), BgenError> {
        if self.source.is_unchanged()? {
            return Ok(());
        }
        Err(BgenError::InvalidFormat(message.to_string()))
    }
}

impl BgenReadSession<'_> {
    /// Store binary-trait dosages as binary32 after computing statistics and imputation.
    ///
    /// Linear batches retain binary64 storage. The session recycles only private
    /// decoder scratch, never the output buffers transferred to consumers.
    #[must_use]
    pub fn with_binary_dosage_storage(mut self) -> Self {
        self.binary_dosage_scratch = Some(crate::common::SessionBufferPool::default());
        self
    }

    /// Close a delivery session after verifying that its mapped source stayed stable.
    ///
    /// # Errors
    ///
    /// Returns an error when the opened BGEN changed during genotype delivery.
    pub fn finish(self) -> Result<(), BgenError> {
        self.reader.ensure_source_unchanged("BGEN source changed while genotype delivery was in progress.")
    }
}

pub(super) fn validate_variant_bounds(
    variant_start: usize,
    variant_stop: usize,
    variant_count: usize,
) -> Result<(), BgenError> {
    if variant_start > variant_stop || variant_stop > variant_count {
        return Err(BgenError::Range(format!(
            "Variant bounds must satisfy 0 <= start <= stop <= {variant_count}. Received start={variant_start}, stop={variant_stop}.",
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{Seek, SeekFrom, Write};
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};
    use std::sync::Barrier;
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::common::{ChunkStatisticsPolicy, GenotypeBatchPayload, OwnedGenotypeBuffer};

    const COMPLETE_STATISTICS_POLICY: ChunkStatisticsPolicy =
        ChunkStatisticsPolicy { retain_imputed_dosage_square_sum: true, collect_sparse_candidate_mask: true };
    const TEST_INDEX_STORAGE_BYTES: usize = 1024 * 1024;

    fn temporary_bgen_path(label: &str) -> PathBuf {
        let timestamp =
            SystemTime::now().duration_since(UNIX_EPOCH).expect("system time should be after unix epoch").as_nanos();
        std::env::temp_dir().join(format!("g-reader-{label}-{}-{timestamp}.bgen", std::process::id()))
    }

    fn minimal_bgen_header_bytes(variant_count: u32, sample_count: u32, flags: u32) -> Vec<u8> {
        let mut bytes = vec![0_u8; 24];
        bytes[0..4].copy_from_slice(&20_u32.to_le_bytes());
        bytes[4..8].copy_from_slice(&20_u32.to_le_bytes());
        bytes[8..12].copy_from_slice(&variant_count.to_le_bytes());
        bytes[12..16].copy_from_slice(&sample_count.to_le_bytes());
        bytes[16..20].copy_from_slice(b"bgen");
        bytes[20..24].copy_from_slice(&flags.to_le_bytes());
        bytes
    }

    fn append_bgen_string(bytes: &mut Vec<u8>, value: &str) {
        let value_length = u16::try_from(value.len()).expect("BGEN string length should fit u16");
        bytes.extend_from_slice(&value_length.to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn trusted_probability_block(probability_bytes: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.push(2);
        bytes.push(2);
        bytes.extend_from_slice(&[2, 2, 2]);
        bytes.push(0);
        bytes.push(8);
        bytes.extend_from_slice(probability_bytes);
        bytes
    }

    fn variant_payload(probability_block: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        append_bgen_string(&mut bytes, "var");
        append_bgen_string(&mut bytes, "rs");
        append_bgen_string(&mut bytes, "22");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(b"A");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(b"G");
        let block_length = u32::try_from(probability_block.len()).expect("probability block should fit u32");
        bytes.extend_from_slice(&block_length.to_le_bytes());
        bytes.extend_from_slice(probability_block);
        bytes
    }

    fn write_single_variant_bgen(path: &Path) {
        let probability_block = trusted_probability_block(&[0, 0, 255, 0, 0, 255]);
        let payload = variant_payload(&probability_block);
        let mut bytes = minimal_bgen_header_bytes(1, 3, 2 << 2);
        bytes.extend_from_slice(&payload);
        fs::write(path, bytes).expect("BGEN test fixture should be written");
    }

    fn read_fixture_variant_count(bytes: &[u8]) -> Result<usize, BgenError> {
        let path = temporary_bgen_path("structure");
        fs::write(&path, bytes).expect("BGEN test fixture should be written");
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let result = BgenReaderCore::open_with_index_cache(&path, &cache).map(|reader| reader.variant_count());
        fs::remove_file(path).expect("BGEN test fixture should be removed");
        result
    }

    #[test]
    fn declared_variants_must_consume_the_file_exactly() {
        let mut bytes = minimal_bgen_header_bytes(0, 3, 2 << 2);
        assert_eq!(read_fixture_variant_count(&bytes).expect("empty BGEN should open"), 0);

        let record = variant_payload(&trusted_probability_block(&[0, 0, 255, 0, 0, 255]));
        bytes.extend_from_slice(&record);
        bytes.extend_from_slice(&record);
        for variant_count in [0_u32, 1, 3] {
            bytes[8..12].copy_from_slice(&variant_count.to_le_bytes());
            assert!(matches!(read_fixture_variant_count(&bytes), Err(BgenError::InvalidFormat(_))));
        }

        bytes[8..12].copy_from_slice(&2_u32.to_le_bytes());
        assert_eq!(read_fixture_variant_count(&bytes).expect("both records should open"), 2);
        bytes.push(0);
        assert!(matches!(read_fixture_variant_count(&bytes), Err(BgenError::InvalidFormat(_))));
    }

    #[test]
    fn impossible_variant_count_is_rejected_before_index_allocation() {
        let bytes = minimal_bgen_header_bytes(1, 3, 2 << 2);
        let error = read_fixture_variant_count(&bytes).expect_err("missing variant should be rejected");
        assert!(matches!(error, BgenError::InvalidFormat(message) if message.contains("cannot fit")));
    }

    #[test]
    fn first_variant_offset_allows_padding_but_must_follow_the_header_and_stay_in_bounds() {
        let mut bytes = minimal_bgen_header_bytes(0, 3, 2 << 2);
        for offset in [19_u32, 21] {
            bytes[..4].copy_from_slice(&offset.to_le_bytes());
            assert!(matches!(read_fixture_variant_count(&bytes), Err(BgenError::InvalidFormat(_))));
        }

        bytes[..4].copy_from_slice(&21_u32.to_le_bytes());
        bytes.push(0);
        bytes[8..12].copy_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&variant_payload(&trusted_probability_block(&[0, 0, 255, 0, 0, 255])));
        assert_eq!(read_fixture_variant_count(&bytes).expect("padding should be skipped"), 1);
    }

    #[test]
    fn reserved_header_flags_are_unsupported() {
        for reserved_flag in [1_u32 << 6, 1 << 30] {
            let bytes = minimal_bgen_header_bytes(0, 3, (2 << 2) | reserved_flag);
            assert!(matches!(read_fixture_variant_count(&bytes), Err(BgenError::UnsupportedFormat(_))));
        }
    }

    #[test]
    fn embedded_identifiers_must_fit_their_block_before_the_first_variant() {
        let mut bytes = minimal_bgen_header_bytes(1, 3, (1 << 31) | (2 << 2));
        let sample_block_start = bytes.len();
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        for identifier in ["first", "second", "third"] {
            append_bgen_string(&mut bytes, identifier);
        }
        let block_length = u32::try_from(bytes.len() - sample_block_start).expect("block length should fit u32");
        bytes[sample_block_start..sample_block_start + 4].copy_from_slice(&block_length.to_le_bytes());
        bytes[..4].copy_from_slice(&(20 + block_length).to_le_bytes());
        bytes.extend_from_slice(&variant_payload(&trusted_probability_block(&[0, 0, 255, 0, 0, 255])));
        assert_eq!(read_fixture_variant_count(&bytes).expect("embedded identifiers should open"), 1);

        for invalid_length in [7, block_length - 1, block_length + 1] {
            bytes[sample_block_start..sample_block_start + 4].copy_from_slice(&invalid_length.to_le_bytes());
            assert!(matches!(read_fixture_variant_count(&bytes), Err(BgenError::InvalidFormat(_))));
        }
    }

    fn fixture_identifier_offset(bytes: &[u8]) -> usize {
        bytes.windows(4).position(|window| window == b"\x02\x00rs").expect("fixture should contain its identifier") + 2
    }

    fn replace_fixture_identifier(path: &Path, identifier: [u8; 2]) {
        let bytes = fs::read(path).expect("fixture bytes should be readable");
        let identifier_offset =
            u64::try_from(fixture_identifier_offset(&bytes)).expect("fixture offset should fit u64");
        let mut file = fs::OpenOptions::new().write(true).open(path).expect("fixture should open for editing");
        file.seek(SeekFrom::Start(identifier_offset)).expect("fixture identifier should be seekable");
        // Keep the mapped file length stable; truncation would invalidate readers' mappings.
        file.write_all(&identifier).expect("fixture identifier should be replaced");
    }

    fn restore_modification_time(path: &Path, modification_time: SystemTime) {
        fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("fixture should open for timestamp restoration")
            .set_times(fs::FileTimes::new().set_modified(modification_time))
            .expect("fixture modification time should be restored");
    }

    fn assert_reader_decodes_fixture(reader: &BgenReaderCore) {
        let session = reader.read_session(&[0, 1, 2]).expect("fixture session should build");
        let batch = session
            .decode_variant_major_batch(0, 1, 1, false, COMPLETE_STATISTICS_POLICY)
            .expect("fixture should decode after index reuse");
        let GenotypeBatchPayload::Decoded { genotypes, .. } = batch.payload else {
            panic!("dosage decode should return a decoded payload");
        };
        let OwnedGenotypeBuffer::Dosage(values) = genotypes else {
            panic!("dosage decode should return f64 values");
        };
        assert_eq!(values, vec![2.0, 0.0, 1.0]);
        session.finish().expect("fixture source should remain stable during decoding");
    }

    fn open_with_mature_index(path: &Path, cache: &Mutex<index_cache::IndexCache>) -> BgenReaderCore {
        drop(BgenReaderCore::open_with_index_cache(path, cache).expect("fixture should establish an observation"));
        cache.lock().expect("local cache should not be poisoned").age_observation_for_test(Duration::from_secs(2));
        BgenReaderCore::open_with_index_cache(path, cache)
            .expect("stable fixture should promote a freshly parsed index")
    }

    #[test]
    fn index_cache_probation_discards_initial_indexes_and_promotes_a_fresh_parse() {
        let path = temporary_bgen_path("index-cache-probation");
        write_single_variant_bgen(&path);
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let initial = BgenReaderCore::open_with_index_cache(&path, &cache).expect("initial fixture should open");
        assert_eq!(initial.verified_index_generation(), None);
        let initial_records = Arc::downgrade(&initial.variant_records);
        let initial_metadata = Arc::downgrade(&initial.variant_metadata);
        drop(initial);
        assert!(initial_records.upgrade().is_none());
        assert!(initial_metadata.upgrade().is_none());

        let pending = BgenReaderCore::open_with_index_cache(&path, &cache).expect("pending fixture should reopen");
        let pending_again =
            BgenReaderCore::open_with_index_cache(&path, &cache).expect("pending fixture should reparse");
        assert_eq!(pending.verified_index_generation(), None);
        assert_eq!(pending_again.verified_index_generation(), None);
        assert!(!Arc::ptr_eq(&pending.variant_records, &pending_again.variant_records));
        assert!(!Arc::ptr_eq(&pending.variant_metadata, &pending_again.variant_metadata));
        cache.lock().expect("local cache should not be poisoned").age_observation_for_test(Duration::from_secs(2));
        let promoted = BgenReaderCore::open_with_index_cache(&path, &cache).expect("stable fixture should be promoted");
        assert!(!Arc::ptr_eq(&pending_again.variant_records, &promoted.variant_records));
        assert!(!Arc::ptr_eq(&pending_again.variant_metadata, &promoted.variant_metadata));
        let generation = promoted.verified_index_generation().expect("publication should issue a generation");
        let reused = BgenReaderCore::open_with_index_cache(&path, &cache).expect("promoted fixture should be reused");
        assert_eq!(reused.verified_index_generation(), Some(generation));
        assert_eq!(pending_again.verified_index_generation(), None);
        assert!(Arc::ptr_eq(&promoted.variant_records, &reused.variant_records));
        assert!(Arc::ptr_eq(&promoted.variant_metadata, &reused.variant_metadata));
        assert_reader_decodes_fixture(&reused);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_source_replacement_restarts_probation() {
        let path = temporary_bgen_path("index-cache-probation-source");
        let replacement_path = temporary_bgen_path("index-cache-probation-replacement");
        write_single_variant_bgen(&path);
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let original = BgenReaderCore::open_with_index_cache(&path, &cache).expect("original fixture should open");
        cache.lock().expect("local cache should not be poisoned").age_observation_for_test(Duration::from_secs(2));
        write_single_variant_bgen(&replacement_path);
        replace_fixture_identifier(&replacement_path, *b"xy");
        fs::rename(&replacement_path, &path).expect("replacement should replace the observed source");

        let replacement = BgenReaderCore::open_with_index_cache(&path, &cache).expect("replacement should open");
        let pending = BgenReaderCore::open_with_index_cache(&path, &cache).expect("replacement should remain pending");
        assert_ne!(original.source_identity().inode_identifier, replacement.source_identity().inode_identifier);
        assert_eq!(pending.variant_metadata.variant_identifier(0), "xy");
        assert!(!Arc::ptr_eq(&replacement.variant_records, &pending.variant_records));
        assert!(!Arc::ptr_eq(&replacement.variant_metadata, &pending.variant_metadata));
        cache.lock().expect("local cache should not be poisoned").age_observation_for_test(Duration::from_secs(2));
        let promoted = BgenReaderCore::open_with_index_cache(&path, &cache).expect("stable replacement should promote");
        assert!(!Arc::ptr_eq(&pending.variant_records, &promoted.variant_records));
        assert!(!Arc::ptr_eq(&pending.variant_metadata, &promoted.variant_metadata));
        let reused = BgenReaderCore::open_with_index_cache(&path, &cache).expect("promoted replacement should reuse");
        assert!(Arc::ptr_eq(&promoted.variant_records, &reused.variant_records));
        assert!(Arc::ptr_eq(&promoted.variant_metadata, &reused.variant_metadata));
        assert_reader_decodes_fixture(&reused);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_reuses_index_after_previous_reader_drops() {
        let path = temporary_bgen_path("index-cache-reopen");
        write_single_variant_bgen(&path);
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let reader = open_with_mature_index(&path, &cache);
        let variant_records = Arc::downgrade(&reader.variant_records);
        let variant_metadata = Arc::downgrade(&reader.variant_metadata);
        let chromosome_boundaries = Arc::downgrade(&reader.chromosome_boundary_indices);
        drop(reader);

        let reopened = BgenReaderCore::open_with_index_cache(&path, &cache).expect("unchanged fixture should reopen");
        assert!(Arc::ptr_eq(
            &variant_records.upgrade().expect("cache should retain indexed records"),
            &reopened.variant_records,
        ));
        assert!(Arc::ptr_eq(
            &variant_metadata.upgrade().expect("cache should retain metadata"),
            &reopened.variant_metadata,
        ));
        assert!(Arc::ptr_eq(
            &chromosome_boundaries.upgrade().expect("cache should retain chromosome boundaries"),
            &reopened.chromosome_boundary_indices,
        ));
        assert_reader_decodes_fixture(&reopened);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_reuses_symlink_alias_with_fresh_configured_path() {
        let path = temporary_bgen_path("index-cache-source");
        let alias_path = temporary_bgen_path("index-cache-alias");
        write_single_variant_bgen(&path);
        symlink(&path, &alias_path).expect("fixture alias should be created");
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let reader = open_with_mature_index(&path, &cache);
        let alias_reader = BgenReaderCore::open_with_index_cache(&alias_path, &cache).expect("alias should open");

        assert!(Arc::ptr_eq(&reader.variant_records, &alias_reader.variant_records));
        assert!(Arc::ptr_eq(&reader.variant_metadata, &alias_reader.variant_metadata));
        assert_eq!(reader.source_identity().configured_path, path);
        assert_eq!(alias_reader.source_identity().configured_path, alias_path);
        assert_eq!(reader.source_identity().canonical_path, alias_reader.source_identity().canonical_path);
        assert_reader_decodes_fixture(&alias_reader);
        let _ = fs::remove_file(alias_path);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_invalidates_same_length_edit_with_restored_modification_time() {
        let path = temporary_bgen_path("index-cache-edit");
        write_single_variant_bgen(&path);
        let modification_time = fs::metadata(&path)
            .expect("fixture metadata should exist")
            .modified()
            .expect("fixture modification time should exist");
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let original = BgenReaderCore::open_with_index_cache(&path, &cache).expect("fixture should open");
        replace_fixture_identifier(&path, *b"xy");
        restore_modification_time(&path, modification_time);
        let edited = BgenReaderCore::open_with_index_cache(&path, &cache).expect("edited fixture should open");

        assert_eq!(original.source_identity().file_size, edited.source_identity().file_size);
        assert_eq!(original.source_identity().inode_identifier, edited.source_identity().inode_identifier);
        assert_eq!(
            original.source_identity().modification_time_nanoseconds,
            edited.source_identity().modification_time_nanoseconds,
        );
        assert!(!Arc::ptr_eq(&original.variant_records, &edited.variant_records));
        assert!(!Arc::ptr_eq(&original.variant_metadata, &edited.variant_metadata));
        assert_eq!(original.variant_metadata.variant_identifier(0), "rs");
        assert_eq!(edited.variant_metadata.variant_identifier(0), "xy");
        if original.source_identity().change_time_nanoseconds != edited.source_identity().change_time_nanoseconds {
            assert!(matches!(original.read_session(&[0, 1, 2]), Err(BgenError::InvalidFormat(_))));
        }
        assert_reader_decodes_fixture(&edited);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_republishes_changed_metadata_under_a_new_generation() {
        let path = temporary_bgen_path("index-cache-generation-edit");
        write_single_variant_bgen(&path);
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let original = open_with_mature_index(&path, &cache);
        let generation = original.verified_index_generation().expect("original should be published");
        replace_fixture_identifier(&path, *b"xy");
        // Force a distinct timestamp even on filesystems with coarse resolution.
        restore_modification_time(&path, SystemTime::UNIX_EPOCH + Duration::from_secs(1));
        let edited = BgenReaderCore::open_with_index_cache(&path, &cache).expect("edited fixture should open");
        assert_eq!(edited.verified_index_generation(), None);
        let promoted = open_with_mature_index(&path, &cache);
        assert!(promoted.verified_index_generation().expect("edited index should be published") > generation);
        assert_eq!(promoted.variant_metadata.variant_identifier(0), "xy");
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_invalidates_atomic_replacement_with_same_size_and_modification_time() {
        let path = temporary_bgen_path("index-cache-replace");
        let replacement_path = temporary_bgen_path("index-cache-replacement");
        write_single_variant_bgen(&path);
        let modification_time = fs::metadata(&path)
            .expect("fixture metadata should exist")
            .modified()
            .expect("fixture modification time should exist");
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let original = open_with_mature_index(&path, &cache);
        write_single_variant_bgen(&replacement_path);
        replace_fixture_identifier(&replacement_path, *b"xy");
        restore_modification_time(&replacement_path, modification_time);
        fs::rename(&replacement_path, &path).expect("replacement should atomically replace the configured source");
        let replaced = BgenReaderCore::open_with_index_cache(&path, &cache).expect("replacement should open");

        let original_generation = original.verified_index_generation().expect("original should have been published");
        assert_eq!(replaced.verified_index_generation(), None);
        let promoted = open_with_mature_index(&path, &cache);
        assert!(promoted.verified_index_generation().expect("replacement should be published") > original_generation);
        assert_eq!(original.source_identity().file_size, replaced.source_identity().file_size);
        assert_eq!(
            original.source_identity().modification_time_nanoseconds,
            replaced.source_identity().modification_time_nanoseconds,
        );
        assert_ne!(original.source_identity().inode_identifier, replaced.source_identity().inode_identifier);
        assert!(!Arc::ptr_eq(&original.variant_records, &replaced.variant_records));
        assert!(!Arc::ptr_eq(&original.variant_metadata, &replaced.variant_metadata));
        assert_eq!(replaced.variant_metadata.variant_identifier(0), "xy");
        assert!(matches!(original.read_session(&[0, 1, 2]), Err(BgenError::InvalidFormat(_))));
        assert_reader_decodes_fixture(&replaced);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_invalidates_retargeted_symlink() {
        let first_path = temporary_bgen_path("index-cache-first-target");
        let second_path = temporary_bgen_path("index-cache-second-target");
        let alias_path = temporary_bgen_path("index-cache-retarget");
        write_single_variant_bgen(&first_path);
        write_single_variant_bgen(&second_path);
        replace_fixture_identifier(&second_path, *b"xy");
        symlink(&first_path, &alias_path).expect("first alias target should be created");
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let first = open_with_mature_index(&alias_path, &cache);
        fs::remove_file(&alias_path).expect("first alias should be removed");
        symlink(&second_path, &alias_path).expect("second alias target should be created");
        let second = BgenReaderCore::open_with_index_cache(&alias_path, &cache).expect("second target should open");

        assert!(!Arc::ptr_eq(&first.variant_records, &second.variant_records));
        assert!(!Arc::ptr_eq(&first.variant_metadata, &second.variant_metadata));
        assert_eq!(first.source_identity().configured_path, second.source_identity().configured_path);
        assert_ne!(first.source_identity().canonical_path, second.source_identity().canonical_path);
        assert_eq!(first.variant_metadata.variant_identifier(0), "rs");
        assert_eq!(second.variant_metadata.variant_identifier(0), "xy");
        assert!(matches!(first.read_session(&[0, 1, 2]), Err(BgenError::InvalidFormat(_))));
        assert_reader_decodes_fixture(&second);
        let _ = fs::remove_file(alias_path);
        let _ = fs::remove_file(first_path);
        let _ = fs::remove_file(second_path);
    }

    #[test]
    fn index_cache_rejects_corrupt_replacement_instead_of_reusing_metadata() {
        let path = temporary_bgen_path("index-cache-corrupt-source");
        let replacement_path = temporary_bgen_path("index-cache-corrupt-replacement");
        write_single_variant_bgen(&path);
        let modification_time = fs::metadata(&path)
            .expect("fixture metadata should exist")
            .modified()
            .expect("fixture modification time should exist");
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let original = open_with_mature_index(&path, &cache);
        let mut bytes = fs::read(&path).expect("fixture bytes should be readable");
        let identifier_offset = fixture_identifier_offset(&bytes);
        // Keep a valid header and unchanged file length, but break the variant index.
        bytes[identifier_offset - 2..identifier_offset].copy_from_slice(&u16::MAX.to_le_bytes());
        fs::write(&replacement_path, bytes).expect("corrupt replacement should be written");
        restore_modification_time(&replacement_path, modification_time);
        fs::rename(&replacement_path, &path).expect("corrupt replacement should replace the source");

        assert_eq!(
            fs::metadata(&path).expect("replacement metadata should exist").len(),
            original.source_identity().file_size
        );
        assert!(BgenReaderCore::open_with_index_cache(&path, &cache).is_err());
        assert!(BgenReaderCore::open_with_index_cache(&path, &cache).is_err());
        assert_eq!(original.variant_metadata.variant_identifier(0), "rs");
        assert!(matches!(original.read_session(&[0, 1, 2]), Err(BgenError::InvalidFormat(_))));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_bypasses_indexes_exceeding_storage_budget() {
        let path = temporary_bgen_path("index-cache-zero-budget");
        write_single_variant_bgen(&path);
        let cache = Mutex::new(index_cache::IndexCache::new(0));
        let first = BgenReaderCore::open_with_index_cache(&path, &cache).expect("uncached fixture should open");
        cache.lock().expect("local cache should not be poisoned").age_observation_for_test(Duration::from_secs(2));
        let second = BgenReaderCore::open_with_index_cache(&path, &cache).expect("uncached fixture should reopen");
        let third =
            BgenReaderCore::open_with_index_cache(&path, &cache).expect("oversized index should remain uncached");

        assert!(!Arc::ptr_eq(&first.variant_records, &second.variant_records));
        assert!(!Arc::ptr_eq(&first.variant_metadata, &second.variant_metadata));
        assert_eq!(first.verified_index_generation(), None);
        assert_eq!(second.verified_index_generation(), None);
        assert_eq!(third.verified_index_generation(), None);
        assert!(!Arc::ptr_eq(&second.variant_records, &third.variant_records));
        assert!(!Arc::ptr_eq(&second.variant_metadata, &third.variant_metadata));
        assert_eq!(first.source_identity(), second.source_identity());
        assert_reader_decodes_fixture(&first);
        assert_reader_decodes_fixture(&second);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_refreshes_recency_across_sources_and_counts_pending_opens() {
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let paths: Vec<_> = (0..=index_cache::BGEN_INDEX_CACHE_CAPACITY)
            .map(|number| {
                let path = temporary_bgen_path(&format!("index-cache-lru-{number}"));
                write_single_variant_bgen(&path);
                path
            })
            .collect();
        let first = open_with_mature_index(&paths[0], &cache);
        let second = open_with_mature_index(&paths[1], &cache);
        let open =
            |path: &Path| BgenReaderCore::open_with_index_cache(path, &cache).expect("stable fixture should open");
        for path in &paths[2..index_cache::BGEN_INDEX_CACHE_CAPACITY] {
            assert_eq!(open(path).verified_index_generation(), None);
        }
        let hit = open(&paths[0]);
        assert!(Arc::ptr_eq(&first.variant_records, &hit.variant_records));
        assert!(Arc::ptr_eq(&first.variant_metadata, &hit.variant_metadata));
        assert_eq!(open(&paths[index_cache::BGEN_INDEX_CACHE_CAPACITY]).verified_index_generation(), None);
        assert_eq!(open(&paths[0]).verified_index_generation(), first.verified_index_generation());
        assert!(second.verified_index_generation().is_some());
        assert_eq!(open(&paths[1]).verified_index_generation(), None);
        assert_reader_decodes_fixture(&second);
        for path in paths {
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn index_cache_rejects_late_publication_after_reobserving_the_same_inode() {
        let path = temporary_bgen_path("index-cache-late");
        write_single_variant_bgen(&path);
        let reference = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let reader = open_with_mature_index(&path, &reference);
        let mut parsed =
            reference.lock().expect("reference cache").lookup(&reader.source).index.expect("fixture index");
        parsed.generation = None;
        let mut cache = index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES);
        cache.lookup(&reader.source);
        cache.age_observation_for_test(Duration::from_secs(2));
        let admission = cache.lookup(&reader.source).admission_observed_at.expect("mature observation");
        for number in 0..index_cache::BGEN_INDEX_CACHE_CAPACITY {
            let other = temporary_bgen_path(&format!("index-cache-other-{number}"));
            write_single_variant_bgen(&other);
            let source = super::super::packed8_cache::ValidationCacheSource::open(&other).expect("other source");
            cache.lookup(&source);
            let _ = fs::remove_file(other);
        }
        assert!(cache.lookup(&reader.source).admission_observed_at.is_none());
        cache.insert(&reader.source, &mut parsed, admission);
        assert_eq!(parsed.generation, None);
        assert!(cache.lookup(&reader.source).index.is_none());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn index_cache_byte_budget_eviction_preserves_existing_reader() {
        let first_path = temporary_bgen_path("index-cache-eviction-first");
        let second_path = temporary_bgen_path("index-cache-eviction-second");
        write_single_variant_bgen(&first_path);
        write_single_variant_bgen(&second_path);
        replace_fixture_identifier(&second_path, *b"xy");
        let reference = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        drop(open_with_mature_index(&first_path, &reference));
        let single_size = reference.lock().expect("reference cache").retained_storage_bytes();
        assert!(single_size > 0);
        let cache = Mutex::new(index_cache::IndexCache::new(2 * single_size - 1));
        let first = open_with_mature_index(&first_path, &cache);
        let second = open_with_mature_index(&second_path, &cache);
        assert_eq!(cache.lock().expect("local cache").retained_storage_bytes(), single_size);

        assert_reader_decodes_fixture(&first);
        assert_reader_decodes_fixture(&second);
        assert_eq!(first.variant_metadata.variant_identifier(0), "rs");
        assert_eq!(second.variant_metadata.variant_identifier(0), "xy");
        let reopened =
            BgenReaderCore::open_with_index_cache(&first_path, &cache).expect("evicted fixture should reopen");
        let first_generation = first.verified_index_generation().expect("evicted reader retains its generation");
        let second_generation = second.verified_index_generation().expect("second index should be published");
        assert!(second_generation > first_generation);
        assert_eq!(reopened.verified_index_generation(), None);
        let republished = open_with_mature_index(&first_path, &cache);
        assert!(republished.verified_index_generation().expect("index should be republished") > second_generation);
        assert!(!Arc::ptr_eq(&first.variant_records, &reopened.variant_records));
        assert!(!Arc::ptr_eq(&first.variant_metadata, &reopened.variant_metadata));
        assert_reader_decodes_fixture(&reopened);
        let _ = fs::remove_file(first_path);
        let _ = fs::remove_file(second_path);
    }

    #[test]
    fn index_cache_concurrent_warmed_opens_share_metadata_and_decode() {
        let path = temporary_bgen_path("index-cache-concurrent");
        write_single_variant_bgen(&path);
        let cache = Mutex::new(index_cache::IndexCache::new(TEST_INDEX_STORAGE_BYTES));
        let warmed = open_with_mature_index(&path, &cache);
        let barrier = Barrier::new(4);
        let readers = thread::scope(|scope| {
            let workers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        let reader = BgenReaderCore::open_with_index_cache(&path, &cache)
                            .expect("concurrent warmed fixture should open");
                        assert_reader_decodes_fixture(&reader);
                        reader
                    })
                })
                .collect();
            workers.into_iter().map(|worker| worker.join().expect("reader thread should complete")).collect::<Vec<_>>()
        });

        let generation = warmed.verified_index_generation().expect("warmed index should be published");
        for reader in readers {
            assert_eq!(reader.verified_index_generation(), Some(generation));
            assert!(Arc::ptr_eq(&warmed.variant_records, &reader.variant_records));
            assert!(Arc::ptr_eq(&warmed.variant_metadata, &reader.variant_metadata));
            assert!(Arc::ptr_eq(&warmed.chromosome_boundary_indices, &reader.chromosome_boundary_indices));
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn reader_decodes_variant_major_batches_for_empty_and_selected_samples() {
        let path = temporary_bgen_path("optional-stats");
        write_single_variant_bgen(&path);
        let reader = BgenReaderCore::open(&path).expect("BGEN reader should open");

        let empty_session = reader.read_session(&[]).expect("empty selection session should build");
        let empty_batch = empty_session
            .decode_variant_major_batch(0, 1, 1, false, COMPLETE_STATISTICS_POLICY)
            .expect("empty selected samples should decode");
        let GenotypeBatchPayload::Decoded { genotypes: empty_genotypes, statistics: empty_statistics } =
            empty_batch.payload
        else {
            panic!("dosage decode should return a decoded payload");
        };
        let OwnedGenotypeBuffer::Dosage(empty_values) = empty_genotypes else {
            panic!("dosage decode should return f64 values");
        };
        assert_eq!(empty_values, Vec::<f64>::new());
        assert_eq!(empty_statistics.output.observation_count, vec![0]);
        assert_eq!(empty_statistics.compute.genotype_mean, vec![0.0]);

        let selected_session = reader.read_session(&[0, 2]).expect("non-contiguous selection session should build");
        let selected_batch = selected_session
            .decode_variant_major_batch(0, 1, 1, false, COMPLETE_STATISTICS_POLICY)
            .expect("selected samples should decode");
        let GenotypeBatchPayload::Decoded { genotypes, statistics } = selected_batch.payload else {
            panic!("dosage decode should return a decoded payload");
        };
        let OwnedGenotypeBuffer::Dosage(output_values) = genotypes else {
            panic!("dosage decode should return f64 values");
        };
        assert_eq!(output_values, vec![2.0, 1.0]);
        assert_eq!(statistics.output.observation_count, vec![2]);
        assert_eq!(statistics.output.allele_one_frequency, vec![0.75]);
        assert_eq!(statistics.compute.genotype_mean, vec![1.5]);
        assert_eq!(statistics.compute.imputed_dosage_square_sum, Some(vec![5.0]));
        assert_eq!(statistics.compute.sparse_candidate_mask, Some(vec![true]));

        empty_session.finish().expect("empty delivery session source should remain stable");
        selected_session.finish().expect("selected delivery session source should remain stable");

        let _ = fs::remove_file(path);
    }

    #[test]
    fn binary_dosage_storage_preserves_live_batches_and_reuses_only_decoder_scratch() {
        let path = temporary_bgen_path("binary-dosage-storage");
        let mut bytes = minimal_bgen_header_bytes(2, 3, 2 << 2);
        for pairs in [[200, 0, 0, 0, 55, 1], [55, 0, 0, 0, 199, 1]] {
            let mut block = trusted_probability_block(&pairs);
            block[9] = 0x82;
            bytes.extend(variant_payload(&block));
        }
        fs::write(&path, bytes).expect("fractional BGEN fixture should be written");
        let reader = BgenReaderCore::open(&path).expect("BGEN reader should open");
        let reference = reader.read_session(&[2, 1, 0]).expect("selection should build");
        let compact = reader.read_session(&[2, 1, 0]).expect("selection should build").with_binary_dosage_storage();
        let pool = compact.binary_dosage_scratch.as_ref().expect("compact delivery should enable pooling");
        let policy =
            ChunkStatisticsPolicy { retain_imputed_dosage_square_sum: false, collect_sparse_candidate_mask: true };
        let mut live_batches = Vec::new();
        let mut previous_address = None;
        for start in 0..2 {
            live_batches
                .push(compact.decode_variant_major_batch(start, start + 1, 2, false, policy).expect("binary decode"));
            let scratch = pool.take_matching(|_| true).expect("scratch should already have returned");
            assert_eq!(scratch.len(), 0);
            assert!(scratch.capacity() >= 6);
            if let Some(address) = previous_address {
                assert_eq!(scratch.as_ptr(), address);
            }
            previous_address = Some(scratch.as_ptr());
            pool.release(scratch);
        }
        for (start, batch) in live_batches.into_iter().enumerate() {
            let expected =
                reference.decode_variant_major_batch(start, start + 1, 2, false, policy).expect("reference decode");
            let GenotypeBatchPayload::Decoded { genotypes: OwnedGenotypeBuffer::Dosage(wide), statistics: summaries } =
                expected.payload
            else {
                panic!("the default session should keep binary64 storage");
            };
            let GenotypeBatchPayload::Decoded { genotypes: OwnedGenotypeBuffer::BinaryDosage(values), statistics } =
                batch.payload
            else {
                panic!("binary delivery should use binary32 storage");
            };
            assert_eq!(statistics, summaries);
            assert_eq!(values.len(), wide.len());
            for (value, expected_value) in values.into_iter().zip(wide) {
                #[expect(clippy::cast_possible_truncation, reason = "Match the original binary backend conversion.")]
                let rounded = expected_value as f32;
                assert_eq!(value.to_bits(), rounded.to_bits());
            }
        }
        let linear =
            ChunkStatisticsPolicy { retain_imputed_dosage_square_sum: true, collect_sparse_candidate_mask: false };
        assert_same_dosage_batch(
            &compact.decode_variant_major_batch(0, 2, 3, false, linear).expect("linear decode"),
            &reference.decode_variant_major_batch(0, 2, 3, false, linear).expect("reference decode"),
        );
        reference.finish().expect("reference source should remain stable");
        compact.finish().expect("compact source should remain stable");
        let _ = fs::remove_file(path);
    }

    #[test]
    fn read_session_retains_double_dosages_and_imputed_moments_in_both_orientations() {
        let path = temporary_bgen_path("dosage-precision");
        let mut bytes = minimal_bgen_header_bytes(2, 3, 2 << 2);
        // Swapping the stored and implicit homozygote probabilities flips
        // the observed genotype mean just across one. Sample 1 is missing.
        for pairs in [[200, 0, 0, 0, 55, 1], [55, 0, 0, 0, 199, 1]] {
            let mut block = trusted_probability_block(&pairs);
            block[9] = 0x82;
            bytes.extend(variant_payload(&block));
        }
        fs::write(&path, bytes).expect("fractional BGEN fixture should be written");
        let reader = BgenReaderCore::open(&path).expect("BGEN reader should open");
        let session = reader.read_session(&[2, 1, 0]).expect("reordered selection should build");

        for linear in [false, true] {
            let policy = ChunkStatisticsPolicy {
                retain_imputed_dosage_square_sum: linear,
                collect_sparse_candidate_mask: !linear,
            };
            let batch = session.decode_variant_major_batch(0, 2, 3, false, policy).expect("dosages should decode");
            let GenotypeBatchPayload::Decoded { genotypes: OwnedGenotypeBuffer::Dosage(values), statistics } =
                batch.payload
            else {
                panic!("a native dosage batch was requested");
            };
            assert_eq!(statistics.output.observation_count, [2, 2]);
            assert_eq!(values.len(), 9);
            assert_eq!(values[6..], [0.0; 3]);
            assert_eq!(statistics.compute.genotype_mean.len(), 3);
            assert_eq!(statistics.compute.genotype_mean[2].to_bits(), 0);
            assert_eq!(statistics.compute.imputed_dosage_square_sum.is_some(), linear);
            for (index, [first, last]) in [[399_u16, 110], [111, 400]].into_iter().enumerate() {
                let mean = f64::from(first + last) / 255.0 / 2.0;
                assert_eq!(statistics.compute.genotype_mean[index].to_bits(), mean.to_bits());
                assert_eq!(values[3 * index + 1].to_bits(), mean.to_bits());
                for (position, raw) in [(0, first), (2, last)] {
                    let expected =
                        if linear { f64::from(raw) / 255.0 } else { f64::from(f32::from(raw) * (1.0_f32 / 255.0)) };
                    assert_eq!(values[3 * index + position].to_bits(), expected.to_bits());
                }
                if let Some(sums) = &statistics.compute.imputed_dosage_square_sum {
                    let observed = (f64::from(first).powi(2) + f64::from(last).powi(2)) / 65_025.0;
                    assert_eq!(sums[index].to_bits(), (observed + mean * mean).to_bits());
                    assert_eq!(sums[2].to_bits(), 0);
                }
            }
        }
        session.finish().expect("fractional source should remain stable");
        let _ = fs::remove_file(path);
    }

    fn posterior_test_block(width: u8, offset: u32) -> Vec<u8> {
        let mut block = trusted_probability_block(&[]);
        block[12] = width;
        let scale = (u32::MAX >> (32 - width)) / 255;
        let calls = [[150 + offset, 12], [47, 108], [7, 111 + offset]];
        for (index, mut pair) in calls.into_iter().enumerate() {
            // Every width has complete, partially missing and all-missing markers.
            let missing = (offset / 4) % 5;
            if missing == 4 || missing == u32::try_from(index).expect("small fixture index") {
                block[8 + index] = 0x82;
                pair = [0, 0];
            }
            for value in pair {
                block.extend_from_slice(&(value * scale).to_le_bytes()[..usize::from(width / 8)]);
            }
        }
        block
    }

    fn assert_same_dosage_batch(actual: &crate::GenotypeBatch, expected: &crate::GenotypeBatch) {
        assert_eq!(actual.variant_start_index, expected.variant_start_index);
        assert_eq!(actual.logical_variant_count, expected.logical_variant_count);
        assert_eq!(actual.compute_variant_count, expected.compute_variant_count);
        assert_eq!(actual.sample_count, expected.sample_count);
        let GenotypeBatchPayload::Decoded { genotypes: OwnedGenotypeBuffer::Dosage(values), statistics } =
            &actual.payload
        else {
            panic!("posterior decode must return f64 dosages");
        };
        let GenotypeBatchPayload::Decoded { genotypes: OwnedGenotypeBuffer::Dosage(reference), statistics: summaries } =
            &expected.payload
        else {
            panic!("reference decode must return f64 dosages");
        };
        assert_eq!(statistics, summaries);
        assert_eq!(values.len(), actual.sample_count * actual.compute_variant_count);
        assert_eq!(values.len(), reference.len());
        for (value, expected_value) in values.iter().zip(reference) {
            assert_eq!(value.to_bits(), expected_value.to_bits());
        }
        assert!(values[actual.sample_count * actual.logical_variant_count..].iter().all(|value| value.to_bits() == 0));
    }

    #[test]
    fn fused_dosage_matches_separate_decodes_across_tiles_masks_and_precisions() {
        let path = temporary_bgen_path("fused-dosage");
        let mut bytes = minimal_bgen_header_bytes(36, 3, (2 << 2) | 2);
        for offset in 0..36 {
            let width = [8, 16, 24, 32][usize::try_from(offset % 4).expect("small fixture index")];
            let block = posterior_test_block(width, offset);
            let mut payload = u32::try_from(block.len()).expect("small fixture").to_le_bytes().to_vec();
            payload.extend(zstd::bulk::compress(&block, 1).expect("fixture should compress"));
            bytes.extend(variant_payload(&payload));
        }
        fs::write(&path, bytes).expect("compressed INFO fixture should be written");
        let reader = BgenReaderCore::open(&path).expect("BGEN reader should open");
        let all = [0, 1, 2];
        for samples in [all.as_slice(), &[2, 0], &[1], &[]] {
            let session = reader.read_session(samples).expect("selection should build");
            for linear in [false, true] {
                let policy = ChunkStatisticsPolicy {
                    retain_imputed_dosage_square_sum: linear,
                    collect_sparse_candidate_mask: !linear,
                };
                // Start at a nonzero offset, span a tile boundary and pad the compute tail.
                let reference = session.decode_variant_major_batch(1, 35, 40, false, policy).expect("dosage decode");
                for union in [None, Some([2, 1, 0].as_slice()), None] {
                    let expected = reader.regenie_info(1..35, samples, union.unwrap_or(samples)).expect("INFO decode");
                    let batch = session.decode_dosage_batch_with_info(1..35, 40, policy, union).expect("fused decode");
                    assert_same_dosage_batch(&batch.genotypes, &reference);
                    assert_eq!(batch.info.len(), 34);
                    for (score, target) in batch.info.iter().zip(expected) {
                        assert_eq!(score.trait_info.to_bits(), target.trait_info.to_bits());
                        assert_eq!(score.union_info.to_bits(), target.union_info.to_bits());
                    }
                }
            }
            session.finish().expect("fixture source should remain stable");
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn fused_info_uses_file_order_even_when_dosage_rows_are_reversed() {
        let path = temporary_bgen_path("fused-order");
        let mut bytes = minimal_bgen_header_bytes(2, 2400, 2 << 2);
        let mut groups = [[255, 0], [25, 205], [26, 203], [0, 0]];
        for _ in 0..2 {
            let mut block = 2400_u32.to_le_bytes().to_vec();
            block.extend([2, 0, 2, 2]);
            block.extend([2; 2400]);
            block.extend([0, 8]);
            for pair in groups {
                block.extend(std::iter::repeat_n(pair, 600).flatten());
            }
            bytes.extend(variant_payload(&block));
            groups.reverse();
        }
        fs::write(&path, bytes).expect("ordered fixture should be written");
        let reader = BgenReaderCore::open(&path).expect("BGEN reader should open");
        let mut samples: Vec<_> = (0..2400).collect();
        for _ in 0..2 {
            let session = reader.read_session(&samples).expect("full selection should build");
            let policy = COMPLETE_STATISTICS_POLICY;
            let reference = session.decode_variant_major_batch(0, 2, 2, false, policy).expect("dosage decode");
            let batch = session.decode_dosage_batch_with_info(0..2, 2, policy, None).expect("fused decode");
            assert_same_dosage_batch(&batch.genotypes, &reference);
            // Both markers have mathematical INFO 0.8 but straddle the cutoff in binary64.
            assert!(batch.info[0].trait_info < 0.8);
            assert!(batch.info[1].trait_info >= 0.8);
            session.finish().expect("fixture source should remain stable");
            samples.reverse();
        }
        let _ = fs::remove_file(path);
    }

    #[test]
    fn fused_dosage_validates_excluded_calls_padding_and_union_membership() {
        let path = temporary_bgen_path("fused-invalid");
        let mut bytes = minimal_bgen_header_bytes(5, 3, 2 << 2);
        bytes.extend(variant_payload(&trusted_probability_block(&[0, 0, 255, 0, 0, 255])));
        bytes.extend(variant_payload(&trusted_probability_block(&[0, 0, 255, 1, 0, 255])));
        let mut invalid_wide = trusted_probability_block(&[]);
        invalid_wide[12] = 32;
        for value in [0, 0, u32::MAX, 1, 0, 0] {
            invalid_wide.extend(value.to_le_bytes());
        }
        bytes.extend(variant_payload(&invalid_wide));
        let mut invalid_padding = trusted_probability_block(&[0, 0, 0, 0x80]);
        invalid_padding[12] = 5;
        bytes.extend(variant_payload(&invalid_padding));
        let mut phased = trusted_probability_block(&[0, 0, 255, 0, 0, 255]);
        phased[11] = 1;
        bytes.extend(variant_payload(&phased));
        fs::write(&path, bytes).expect("invalid fixture should be written");
        let reader = BgenReaderCore::open(&path).expect("metadata should be valid");
        let session = reader.read_session(&[2, 0]).expect("middle sample should be excluded");
        let policy = COMPLETE_STATISTICS_POLICY;
        assert!(session.decode_dosage_batch_with_info(0..1, 1, policy, None).is_ok());
        for index in 1..4 {
            assert!(matches!(
                session.decode_dosage_batch_with_info(index..index + 1, 1, policy, None),
                Err(BgenError::InvalidFormat(_))
            ));
        }
        assert!(matches!(
            session.decode_dosage_batch_with_info(4..5, 1, policy, None),
            Err(BgenError::UnsupportedFormat(_))
        ));
        for union in [&[0, 1][..], &[0, 2, 2], &[0, 2, 3]] {
            assert!(session.decode_dosage_batch_with_info(0..1, 1, policy, Some(union)).is_err());
        }
        assert!(session.decode_dosage_batch_with_info(0..1, 0, policy, None).is_err());
        assert!(session.decode_dosage_batch_with_info(5..6, 1, policy, None).is_err());
        session.finish().expect("fixture source should remain stable");
        let _ = fs::remove_file(path);
    }

    #[test]
    fn posterior_info_separates_trait_and_union_and_skips_missing_calls() {
        let path = temporary_bgen_path("posterior-masks");
        let mut bytes = minimal_bgen_header_bytes(3, 3, 2 << 2);
        // Same dosage for both observed middle calls, different uncertainty.
        for (middle, missing) in [([0, 255], false), ([127, 1], false), ([0, 0], true)] {
            let mut block = trusted_probability_block(&[255, 0, middle[0], middle[1], 0, 0]);
            if missing {
                block[9] = 0x82;
            }
            bytes.extend(variant_payload(&block));
        }
        fs::write(&path, bytes).expect("posterior BGEN fixture should be written");
        let reader = BgenReaderCore::open(&path).expect("BGEN reader should open");
        let all = [2, 1, 0];
        let scores = reader.regenie_info(0..3, &[0, 2], &all).expect("nested masks should decode");
        assert_eq!(scores.len(), 3);
        for score in &scores {
            assert_eq!(score.trait_info.to_bits(), 1.0_f64.to_bits());
        }
        assert_eq!(scores[0].union_info.to_bits(), 1.0_f64.to_bits());
        assert!((scores[1].union_info - (1.0 - 508.0 / 765.0)).abs() < 1e-15);
        assert_eq!(scores[2].union_info.to_bits(), 1.0_f64.to_bits());

        let middle = reader.regenie_info(1..3, &[1], &all).expect("single-sample subset should decode");
        assert!(middle[0].trait_info < 0.0);
        assert!(middle[1].trait_info.is_nan());
        assert_eq!(middle[1].union_info.to_bits(), 1.0_f64.to_bits());
        let absent = reader.regenie_info(2..3, &[1], &[1]).expect("all-missing sample should decode");
        assert!(absent[0].trait_info.is_nan() && absent[0].union_info.is_nan());
        for sample in [[0], [2]] {
            let fixed = reader.regenie_info(0..1, &sample, &sample).expect("fixed allele should decode");
            assert_eq!(fixed[0].trait_info.to_bits(), 1.0_f64.to_bits());
        }

        assert!(reader.regenie_info(2..2, &all, &all).expect("empty range should decode").is_empty());
        assert!(reader.regenie_info(0..4, &all, &all).is_err());
        assert!(reader.regenie_info(0..1, &[1], &[0]).is_err());
        assert!(reader.regenie_info(0..1, &[1, 1], &all).is_err());
        assert!(reader.regenie_info(0..1, &[1], &[1, 1]).is_err());
        assert!(reader.regenie_info(0..1, &[0], &[0, 3]).is_err());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn reader_reports_invalid_metadata_ranges_as_range_errors() {
        let path = temporary_bgen_path("metadata-range");
        write_single_variant_bgen(&path);
        let reader = BgenReaderCore::open(&path).expect("BGEN reader should open");

        assert_metadata_range_error(
            &reader,
            1,
            0,
            "Variant bounds must satisfy 0 <= start <= stop <= 1. Received start=1, stop=0.",
        );
        assert_metadata_range_error(
            &reader,
            0,
            2,
            "Variant bounds must satisfy 0 <= start <= stop <= 1. Received start=0, stop=2.",
        );

        let _ = fs::remove_file(path);
    }

    fn assert_metadata_range_error(
        reader: &BgenReaderCore,
        variant_start: usize,
        variant_stop: usize,
        expected_message: &str,
    ) {
        match reader.variant_metadata_slice(variant_start, variant_stop) {
            Err(BgenError::Range(message)) => assert_eq!(message, expected_message),
            Err(other) => panic!("expected a range error, observed {other:?}"),
            Ok(_) => panic!("expected invalid metadata bounds to fail"),
        }
    }
}
