//! Optional two-bit representation for repeated scans of exact, complete genotypes.

mod store;

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use super::decode::{ThreadScratch, parse_layout_two_probability_block, read_probability_block};
use super::simd::CALLS_PER_WORD;
use super::{BgenError, BgenReadSession, BgenReaderCore, simd};

const MAXIMUM_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Immutable full-source rows. A clone keeps the allocation alive through an
/// asynchronous transfer, even when another source replaces the cache entry.
#[derive(Clone, Debug)]
pub struct HardcallMatrix {
    words: Arc<Vec<u32>>,
    sample_count: usize,
    generation: Option<u64>,
}

impl HardcallMatrix {
    /// Return the immutable source identity issued after index verification.
    #[must_use]
    pub fn verified_index_generation(&self) -> Option<u64> {
        self.generation
    }

    /// Borrow a checked, row-major range with sixteen two-bit calls per word.
    #[must_use]
    pub fn rows(&self, variants: Range<usize>, sample_count: usize) -> Option<&[u32]> {
        if self.sample_count != sample_count || variants.is_empty() {
            return None;
        }
        let stride = sample_count.div_ceil(CALLS_PER_WORD);
        self.words.get(variants.start.checked_mul(stride)?..variants.end.checked_mul(stride)?)
    }
}

// The generation comes from the pinned index, never from a path or timestamp.
// A negative result also avoids retrying conversions for uncertain calls.
struct CachedMatrix {
    directory: PathBuf,
    generation: u64,
    matrix: Option<HardcallMatrix>,
}

impl CachedMatrix {
    fn payload_bytes(&self) -> usize {
        self.matrix.as_ref().map_or(0, |matrix| std::mem::size_of_val(matrix.words.as_slice()))
    }
}

// Oldest first. The index cache limits the number of reusable generations,
// including negative results. A separate byte limit bounds retained words.
struct MatrixCache {
    entries: Vec<CachedMatrix>,
    maximum_bytes: usize,
}

impl MatrixCache {
    const fn new(maximum_bytes: usize) -> Self {
        Self { entries: Vec::new(), maximum_bytes }
    }

    fn lookup(&mut self, generation: u64, directory: &Path) -> Option<&CachedMatrix> {
        let position =
            self.entries.iter().position(|entry| entry.generation == generation && entry.directory == directory)?;
        self.entries[position..].rotate_left(1);
        self.entries.last()
    }

    // Return displaced owners so large allocations can be freed outside the lock.
    fn publish(&mut self, entry: CachedMatrix) -> Vec<CachedMatrix> {
        let Some(available) = self.maximum_bytes.checked_sub(entry.payload_bytes()) else {
            return vec![entry];
        };
        // A concurrent preparation may already have published the same immutable rows.
        if self.lookup(entry.generation, &entry.directory).is_some() {
            return vec![entry];
        }
        let mut retained = self.entries.iter().map(CachedMatrix::payload_bytes).sum::<usize>();
        let mut displaced = Vec::new();
        while retained > available || self.entries.len() >= super::BGEN_INDEX_CACHE_CAPACITY {
            let oldest = self.entries.remove(0);
            retained -= oldest.payload_bytes();
            displaced.push(oldest);
        }
        self.entries.push(entry);
        displaced
    }
}

static MATRICES: Mutex<MatrixCache> = Mutex::new(MatrixCache::new(MAXIMUM_CACHE_BYTES));

impl BgenReadSession<'_> {
    /// Optionally prepare a lossless full-source hardcall matrix for the GPU.
    ///
    /// An unset or relative cache directory, a subset or reorder, an oversized
    /// matrix or a noncanonical pair preserves normal BGEN delivery.
    ///
    /// # Errors
    ///
    /// Returns an error if the source changes or decompression fails.
    pub fn prepared_hardcalls(&self) -> Result<Option<HardcallMatrix>, BgenError> {
        let Some(directory) = std::env::var_os("GWAS_ENGINE_HARDCALL_CACHE_DIR").map(PathBuf::from) else {
            return Ok(None);
        };
        self.prepare_in(&directory)
    }

    fn prepare_in(&self, directory: &Path) -> Result<Option<HardcallMatrix>, BgenError> {
        let reader = self.reader;
        if !cfg!(target_endian = "little")
            || !directory.is_absolute()
            || !self.sample_selection.is_identity()
            || reader.sample_count() == 0
            || !reader.supports_compressed_packed8(0..reader.variant_count())
        {
            return Ok(None);
        }
        let Some(word_count) = reader
            .sample_count()
            .div_ceil(CALLS_PER_WORD)
            .checked_mul(reader.variant_count())
            .filter(|count| *count <= MAXIMUM_CACHE_BYTES / size_of::<u32>())
        else {
            return Ok(None);
        };
        let generation = reader.verified_index_generation();
        if let Some(verified) = generation
            && let Some(entry) =
                MATRICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).lookup(verified, directory)
        {
            return Ok(entry.matrix.clone());
        }
        // No file I/O or parallel work while holding the process cache lock.
        let words =
            if let Ok(Some(verified)) = store::read(directory, reader.source_identity(), &reader.mmap, word_count) {
                Some(verified)
            } else {
                let encoded = encode_source(reader, word_count)?;
                reader.ensure_source_unchanged("BGEN source changed during hardcall preparation.")?;
                // A whole-second ctime can alias a rewrite during preparation.
                // Observe the same admission window as the validation bitmap.
                if reader.can_persist_validation
                    && let Some(words) = &encoded
                {
                    // Cache publication is optional. The immutable in-memory matrix
                    // is still usable when local storage is full or read-only.
                    let _ = store::write(directory, reader.source_identity(), &reader.mmap, words);
                }
                encoded
            };
        reader.ensure_source_unchanged("BGEN source changed while opening prepared hardcalls.")?;
        let matrix = words.map(|words| HardcallMatrix {
            words: Arc::new(words),
            sample_count: reader.sample_count(),
            generation,
        });
        if let Some(generation) = generation {
            let entry = CachedMatrix { directory: directory.to_owned(), generation, matrix: matrix.clone() };
            let displaced = MATRICES.lock().unwrap_or_else(std::sync::PoisonError::into_inner).publish(entry);
            drop(displaced);
        }
        Ok(matrix)
    }
}

fn encode_source(reader: &BgenReaderCore, word_count: usize) -> Result<Option<Vec<u32>>, BgenError> {
    let mut words = Vec::new();
    if words.try_reserve_exact(word_count).is_err() {
        return Ok(None);
    }
    words.resize(word_count, 0);
    let samples = reader.sample_count();
    let rejected = words
        .par_chunks_mut(samples.div_ceil(CALLS_PER_WORD))
        .enumerate()
        .map_init(ThreadScratch::default, |scratch, (index, row)| {
            let block =
                read_probability_block(&reader.mmap, reader.compression_type, &reader.variant_records[index], scratch)
                    .and_then(|bytes| parse_layout_two_probability_block(bytes, samples))
                    .map_err(|error| reader.contextualize_variant_error(index, error))?;
            Ok::<_, BgenError>(
                block.minimum_ploidy == 2
                    && block.maximum_ploidy == 2
                    && block.probability_bit_count == 8
                    && block.phased_flag == 0
                    && simd::all_samples_present_diploid_simd_or_scalar(block.sample_ploidy_and_missingness)
                    && block.probability_bytes.len() == samples * 2
                    && simd::encode_hardcalls(block.probability_bytes, row),
            )
        })
        .find_any(|outcome| !matches!(outcome, Ok(true)));
    match rejected {
        Some(Err(error)) => Err(error),
        Some(Ok(_)) => Ok(None),
        None => Ok(Some(words)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent zlib members for two Layout 2 rows with 17 samples. The
    // alternate second rows change only sample 17, past the first full word.
    const FIRST: &str = "789c13646060606260c2040c1cff1918feff67c00581e03f00378b1032";
    const EXACT: &str = "789c13646060606260c2040c1c0c0cfff14206060019a90f33";
    const SOFT: &str = "789c13646060606260c2040c1c0c0cfff1c27f8c001ba61032"; // [254, 1]
    const MISSING: &str = "789c13646060606260c2004d0c1c0c0cfff1420606002c290fb3"; // Missing flag on [0, 0].

    fn with_source(second: &str, check: impl FnOnce(&BgenReaderCore, &Path)) {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let timestamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir().join(format!("g-hardcall-admission-{}-{timestamp}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("source.bgen");
        let header = [20_u32, 20, 2, 17, u32::from_le_bytes(*b"bgen"), 9];
        let mut bytes: Vec<u8> = header.into_iter().flat_map(u32::to_le_bytes).collect();
        for (position, member) in [(1_u8, FIRST), (2, second)] {
            let identifier = b'0' + position;
            bytes.extend([1, 0, identifier, 1, 0, identifier, 1, 0, b'1']);
            bytes.extend(u32::from(position).to_le_bytes());
            bytes.extend([2, 0, 1, 0, 0, 0, b'A', 1, 0, 0, 0, b'G']);
            let compressed = hex::decode(member).unwrap();
            bytes.extend(u32::try_from(compressed.len() + 4).unwrap().to_le_bytes());
            bytes.extend(61_u32.to_le_bytes());
            bytes.extend(compressed);
        }
        fs::write(&path, bytes).unwrap();
        let reader = BgenReaderCore::open(&path).unwrap();
        check(&reader, &directory.join("cache"));
        drop(reader);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    #[cfg(target_endian = "little")]
    fn prepares_validated_identity_rows_only_and_preserves_the_partial_word() {
        with_source(EXACT, |reader, directory| {
            let mut identity: Vec<_> = (0..17).collect();
            let session = reader.read_session(&identity).unwrap();
            assert!(session.prepare_in(directory).unwrap().is_none());
            reader.packed8_compatibility_with_cache().unwrap();
            assert!(session.prepare_in(Path::new("relative")).unwrap().is_none());
            let matrix = session.prepare_in(directory).unwrap().unwrap();
            assert_eq!(matrix.verified_index_generation(), reader.verified_index_generation());
            assert_eq!(matrix.rows(0..2, 17), Some(&[0x8000_0004, 1, 2, 2][..]));
            session.finish().unwrap();
            assert!(reader.read_session(&identity[1..]).unwrap().prepare_in(directory).unwrap().is_none());
            identity.swap(0, 16);
            assert!(reader.read_session(&identity).unwrap().prepare_in(directory).unwrap().is_none());
        });
    }

    #[test]
    fn soft_or_missing_last_call_rejects_the_whole_source() {
        for member in [SOFT, MISSING] {
            with_source(member, |reader, directory| {
                reader.packed8_compatibility_with_cache().unwrap();
                assert!(reader.supports_compressed_packed8(0..1));
                assert_eq!(reader.supports_compressed_packed8(1..2), member == SOFT);
                let identity: Vec<_> = (0..17).collect();
                let session = reader.read_session(&identity).unwrap();
                assert!(session.prepare_in(directory).unwrap().is_none());
                assert!(!directory.exists());
                session.finish().unwrap();
            });
        }
    }

    fn cached(generation: u64, words: usize) -> CachedMatrix {
        CachedMatrix {
            directory: PathBuf::from("/private"),
            generation,
            matrix: (words > 0).then(|| HardcallMatrix {
                words: Arc::new(vec![1; words]),
                sample_count: CALLS_PER_WORD,
                generation: Some(generation),
            }),
        }
    }

    #[test]
    fn alternating_generations_share_a_byte_budget_and_keep_in_flight_rows_alive() {
        let directory = Path::new("/private");
        let mut cache = MatrixCache::new(4 * size_of::<u32>());
        assert!(cache.publish(cached(1, 2)).is_empty());
        assert!(cache.publish(cached(2, 2)).is_empty());
        let in_flight = cache.lookup(2, directory).unwrap().matrix.clone().unwrap();
        assert!(cache.lookup(1, directory).is_some());
        assert!(cache.lookup(2, Path::new("/another")).is_none());
        assert!(cache.lookup(3, directory).is_none());
        let displaced = cache.publish(cached(3, 2));
        assert_eq!(displaced.len(), 1);
        assert_eq!(displaced[0].generation, 2);
        drop(displaced);
        assert_eq!(in_flight.verified_index_generation(), Some(2));
        assert_eq!(in_flight.rows(0..2, CALLS_PER_WORD), Some(&[1, 1][..]));
        assert!(cache.lookup(2, directory).is_none());
        assert_eq!(cache.publish(cached(4, 5)).len(), 1);
        assert!(cache.lookup(4, directory).is_none());
        assert_eq!(cache.publish(cached(5, 4)).len(), 2);
        assert_eq!(cache.entries.len(), 1);
    }

    #[test]
    fn duplicate_publication_and_negative_entries_respect_the_index_limit() {
        let directory = Path::new("/private");
        let mut cache = MatrixCache::new(size_of::<u32>());
        assert!(cache.publish(cached(1, 1)).is_empty());
        let first = cache.lookup(1, directory).unwrap().matrix.clone().unwrap();
        assert_eq!(cache.publish(cached(1, 1)).len(), 1);
        assert!(Arc::ptr_eq(&first.words, &cache.lookup(1, directory).unwrap().matrix.as_ref().unwrap().words));
        let capacity = super::super::BGEN_INDEX_CACHE_CAPACITY;
        for generation in 2..=u64::try_from(capacity + 1).unwrap() {
            drop(cache.publish(cached(generation, 0)));
        }
        assert_eq!(cache.entries.len(), capacity);
        assert!(cache.lookup(1, directory).is_none());
        assert!(cache.lookup(2, directory).unwrap().matrix.is_none());
    }

    #[test]
    fn only_three_exact_pairs_are_encodable() {
        for first in 0..=u8::MAX {
            for second in 0..=u8::MAX {
                let mut output = [u32::MAX];
                let encoded = simd::encode_hardcalls(&[first, second], &mut output);
                let reference = [[255, 0], [0, 255], [0, 0]].iter().position(|pair| *pair == [first, second]);
                assert_eq!(encoded.then_some(usize::try_from(output[0]).unwrap()), reference);
            }
        }
    }

    #[test]
    fn every_bit_position_round_trips_and_unused_bits_are_clear() {
        for samples in 1_usize..=65 {
            let pairs: Vec<_> = (0..samples).flat_map(|index| [[255, 0], [0, 255], [0, 0]][index % 3]).collect();
            let mut words = vec![u32::MAX; samples.div_ceil(CALLS_PER_WORD)];
            assert!(simd::encode_hardcalls(&pairs, &mut words));
            for index in 0..words.len() * CALLS_PER_WORD {
                let code = (words[index / CALLS_PER_WORD] >> (index % CALLS_PER_WORD * 2)) & 3;
                assert_eq!(usize::try_from(code).unwrap(), if index < samples { index % 3 } else { 0 });
            }
        }
    }

    #[test]
    fn range_checks_preserve_row_stride_and_async_ownership() {
        let matrix = HardcallMatrix { generation: None, sample_count: 17, words: Arc::new(vec![1, 0, 2, 1, 8, 2]) };
        assert!(matrix.rows(0..1, 16).is_none());
        assert!(matrix.rows(0..4, 17).is_none());
        assert!(matrix.rows(1..1, 17).is_none());
        assert!(matrix.rows(0..usize::MAX, 17).is_none());
        let retained = matrix.clone();
        drop(matrix);
        assert_eq!(retained.rows(1..3, 17), Some(&[2, 1, 8, 2][..]));
    }
}
