//! Best-effort persistent cache for packed8 BGEN compatibility scans.

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::ops::Range;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use g_genotype_contracts::BgenSourceIdentity;

use crate::common::Packed8Compatibility;

use super::reader::BgenReaderCore;

const CACHE_APPLICATION_DIRECTORY: &str = "g";
const CACHE_DIRECTORY_NAME: &str = "packed8_validation";
// Earlier marker files recorded only a whole-file verdict. They cannot
// authorize packed8 delivery for any subset of a dosage-required source.
const CACHE_SCHEMA_VERSION: i64 = 6;
const CHECKSUM_BYTES: usize = 32;
pub(super) const VARIANTS_PER_BYTE: usize = 8;
static TEMPORARY_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One bit per source variant, independent of chunk geometry and sample selection.
/// Set bits mark variants requiring dosage. Only a completed scan or a verified
/// cache entry may populate the reader's immutable validation result.
#[derive(Debug)]
pub(super) struct Packed8Validation {
    dosage_bitmap: Box<[u8]>,
    pub(super) compatibility: Packed8Compatibility,
}

impl Packed8Validation {
    pub(super) fn from_bitmap(dosage_bitmap: Vec<u8>) -> Self {
        let compatibility = if dosage_bitmap.iter().all(|byte| *byte == 0) {
            Packed8Compatibility::Compatible
        } else {
            Packed8Compatibility::RequiresDosage
        };
        Self { dosage_bitmap: dosage_bitmap.into_boxed_slice(), compatibility }
    }

    pub(super) fn compatible_range(&self, mut variants: Range<usize>) -> bool {
        self.compatibility == Packed8Compatibility::Compatible
            || variants
                .all(|index| self.dosage_bitmap[index / VARIANTS_PER_BYTE] & (1 << (index % VARIANTS_PER_BYTE)) == 0)
    }
}

pub(super) struct ValidationCacheEntry {
    cache_path: PathBuf,
    fingerprint: String,
    variant_count: usize,
}

#[derive(Debug)]
pub(super) struct ValidationCacheSource {
    pub(super) file: File,
    pub(super) identity: BgenSourceIdentity,
}

impl ValidationCacheSource {
    pub(super) fn open(bgen_path: &Path) -> std::io::Result<Self> {
        let configured_bgen_path =
            if bgen_path.is_absolute() { bgen_path.to_path_buf() } else { std::env::current_dir()?.join(bgen_path) };
        let file = File::open(&configured_bgen_path)?;
        let identity = capture_bgen_source_identity(&configured_bgen_path, &file)?;
        Ok(Self { file, identity })
    }

    pub(super) fn is_unchanged(&self) -> std::io::Result<bool> {
        if !self.matches_opened_file(&self.file)? {
            return Ok(false);
        }
        let current_file = match File::open(&self.identity.configured_path) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error),
        };
        self.matches_opened_file(&current_file)
    }

    pub(super) fn matches_opened_file(&self, file: &File) -> std::io::Result<bool> {
        bgen_source_metadata_matches(&self.identity, &file.metadata()?)
    }
}

fn capture_bgen_source_identity(configured_path: &Path, file: &File) -> std::io::Result<BgenSourceIdentity> {
    let metadata = file.metadata()?;
    Ok(BgenSourceIdentity {
        canonical_path: configured_path.canonicalize().ok(),
        configured_path: configured_path.to_path_buf(),
        device_identifier: metadata.dev(),
        inode_identifier: metadata.ino(),
        change_time_nanoseconds: checked_timestamp_ns(
            metadata.ctime(),
            metadata.ctime_nsec(),
            "BGEN change timestamp does not fit signed nanoseconds.",
        )?,
        modification_time_nanoseconds: checked_timestamp_ns(
            metadata.mtime(),
            metadata.mtime_nsec(),
            "BGEN modification timestamp does not fit signed nanoseconds.",
        )?,
        file_size: metadata.size(),
    })
}

fn bgen_source_metadata_matches(
    expected_identity: &BgenSourceIdentity,
    metadata: &std::fs::Metadata,
) -> std::io::Result<bool> {
    Ok(expected_identity.device_identifier == metadata.dev()
        && expected_identity.inode_identifier == metadata.ino()
        && expected_identity.change_time_nanoseconds
            == checked_timestamp_ns(
                metadata.ctime(),
                metadata.ctime_nsec(),
                "BGEN change timestamp does not fit signed nanoseconds.",
            )?
        && expected_identity.modification_time_nanoseconds
            == checked_timestamp_ns(
                metadata.mtime(),
                metadata.mtime_nsec(),
                "BGEN modification timestamp does not fit signed nanoseconds.",
            )?
        && expected_identity.file_size == metadata.size())
}

impl ValidationCacheEntry {
    pub(super) fn build(reader: &BgenReaderCore, source: &ValidationCacheSource) -> std::io::Result<Option<Self>> {
        let Some(cache_directory) = default_cache_directory() else {
            return Ok(None);
        };
        let Some(canonical_bgen_path) = source.identity.canonical_path.as_ref() else {
            return Ok(None);
        };
        let sample_count = i64::try_from(reader.sample_count()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "BGEN sample count exceeds the cache range.")
        })?;
        let variant_count = i64::try_from(reader.variant_count()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "BGEN variant count exceeds the cache range.")
        })?;
        let canonical_path_bytes = canonical_bgen_path.as_os_str().as_bytes();
        let canonical_path_byte_count = u64::try_from(canonical_path_bytes.len()).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "BGEN canonical path exceeds the cache range.")
        })?;
        let mut fingerprint_hash = Sha256::new();
        fingerprint_hash.update(CACHE_SCHEMA_VERSION.to_le_bytes());
        fingerprint_hash.update(canonical_path_byte_count.to_le_bytes());
        fingerprint_hash.update(canonical_path_bytes);
        fingerprint_hash.update(source.identity.change_time_nanoseconds.to_le_bytes());
        fingerprint_hash.update(source.identity.device_identifier.to_le_bytes());
        fingerprint_hash.update(source.identity.inode_identifier.to_le_bytes());
        fingerprint_hash.update(source.identity.modification_time_nanoseconds.to_le_bytes());
        fingerprint_hash.update(sample_count.to_le_bytes());
        fingerprint_hash.update(source.identity.file_size.to_le_bytes());
        fingerprint_hash.update(variant_count.to_le_bytes());
        let fingerprint = hex::encode(fingerprint_hash.finalize());
        Ok(Some(Self {
            cache_path: cache_directory.join(format!("{fingerprint}.bitmap")),
            fingerprint,
            variant_count: reader.variant_count(),
        }))
    }

    fn checksum(&self, bitmap: &[u8]) -> [u8; CHECKSUM_BYTES] {
        Sha256::new().chain_update(self.fingerprint.as_bytes()).chain_update(bitmap).finalize().into()
    }

    pub(super) fn read(&self) -> std::io::Result<Option<Packed8Validation>> {
        let mut file = match File::open(&self.cache_path) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        let bitmap_length = self.variant_count.div_ceil(VARIANTS_PER_BYTE);
        if usize::try_from(file.metadata()?.len()) != Ok(CHECKSUM_BYTES + bitmap_length) {
            return Ok(None);
        }
        let mut checksum = [0; CHECKSUM_BYTES];
        file.read_exact(&mut checksum)?;
        let mut bitmap = vec![0; bitmap_length];
        file.read_exact(&mut bitmap)?;
        let tail_bits = self.variant_count % VARIANTS_PER_BYTE;
        if (tail_bits != 0 && bitmap.last().is_some_and(|byte| byte >> tail_bits != 0))
            || self.checksum(&bitmap) != checksum
        {
            return Ok(None);
        }
        Ok(Some(Packed8Validation::from_bitmap(bitmap)))
    }

    pub(super) fn write(self, validation: &Packed8Validation) -> std::io::Result<()> {
        if let Some(parent_path) = self.cache_path.parent() {
            fs::create_dir_all(parent_path)?;
        }
        let temporary_file_counter = TEMPORARY_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary_cache_path = self.cache_path.with_file_name(format!(
            ".{}.{}.{}.tmp",
            self.fingerprint,
            std::process::id(),
            temporary_file_counter,
        ));
        let write_result = OpenOptions::new().write(true).create_new(true).open(&temporary_cache_path).and_then(
            |mut temporary_cache_file| {
                temporary_cache_file.write_all(&self.checksum(&validation.dosage_bitmap))?;
                temporary_cache_file.write_all(&validation.dosage_bitmap)?;
                temporary_cache_file.sync_all()
            },
        );
        if let Err(error) = write_result {
            let _ = fs::remove_file(&temporary_cache_path);
            return Err(error);
        }
        if let Err(error) = fs::rename(&temporary_cache_path, &self.cache_path) {
            let _ = fs::remove_file(&temporary_cache_path);
            if !self.cache_path.is_file() {
                return Err(error);
            }
        }
        Ok(())
    }
}

fn checked_timestamp_ns(seconds: i64, nanoseconds: i64, error_message: &'static str) -> std::io::Result<i64> {
    seconds
        .checked_mul(1_000_000_000)
        .and_then(|whole_seconds| whole_seconds.checked_add(nanoseconds))
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, error_message))
}

fn default_cache_directory() -> Option<PathBuf> {
    non_empty_environment_path("XDG_CACHE_HOME")
        .map(|cache_root| cache_root.join(CACHE_APPLICATION_DIRECTORY).join(CACHE_DIRECTORY_NAME))
        .or_else(|| {
            non_empty_environment_path("HOME").map(|home_directory| {
                home_directory.join(".cache").join(CACHE_APPLICATION_DIRECTORY).join(CACHE_DIRECTORY_NAME)
            })
        })
}

fn non_empty_environment_path(variable_name: &str) -> Option<PathBuf> {
    std::env::var_os(variable_name).filter(|value| !value.is_empty()).map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validated_bitmap_round_trips_and_rejects_corruption_and_mismatched_sources() {
        let cache_path = std::env::temp_dir().join(format!("g-packed8-bitmap-{}", std::process::id()));
        let entry = |fingerprint: &str| ValidationCacheEntry {
            cache_path: cache_path.clone(),
            fingerprint: fingerprint.to_owned(),
            variant_count: 19,
        };
        let dosage_indices = [0, 6, 7, 8, 17];
        let validation = Packed8Validation::from_bitmap(vec![0b1100_0001, 1, 2]);
        entry("source").write(&validation).unwrap();
        let loaded = entry("source").read().unwrap().unwrap();
        assert_eq!(loaded.compatibility, Packed8Compatibility::RequiresDosage);
        for start in 0..19 {
            for stop in start + 1..=19 {
                let expected = !dosage_indices.iter().any(|index| (start..stop).contains(index));
                assert_eq!(loaded.compatible_range(start..stop), expected);
            }
        }
        assert!(entry("other").read().unwrap().is_none());
        let mut bytes = fs::read(&cache_path).unwrap();
        bytes[CHECKSUM_BYTES] ^= 1;
        fs::write(&cache_path, &bytes).unwrap();
        assert!(entry("source").read().unwrap().is_none());
        fs::write(&cache_path, &bytes[..CHECKSUM_BYTES]).unwrap();
        assert!(entry("source").read().unwrap().is_none());
        fs::write(&cache_path, b"compatible\n").unwrap();
        assert!(entry("source").read().unwrap().is_none());
        let invalid_tail = Packed8Validation::from_bitmap(vec![0, 0, 8]);
        entry("source").write(&invalid_tail).unwrap();
        assert!(entry("source").read().unwrap().is_none());
        fs::remove_file(&cache_path).unwrap();
    }
}
