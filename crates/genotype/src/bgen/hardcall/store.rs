//! Private, versioned on-disk storage for exact two-bit calls.
//!
//! The file contains an eight-byte format tag, a 32-byte checksum and
//! little-endian words. The caller retains an owned, verified snapshot.
//! No mapping of a mutable cache file survives into GPU dispatch.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::mem::size_of_val;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use g_genotype_contracts::BgenSourceIdentity;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

const FORMAT: &[u8; 8] = b"GHARD2\0\x01";
const CHUNK_BYTES: usize = 1024 * 1024;
const CHECKSUM_BYTES: usize = 32;
static TEMPORARY_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fingerprint(identity: &BgenSourceIdentity) -> [u8; CHECKSUM_BYTES] {
    let path = identity.canonical_path.as_ref().unwrap_or(&identity.configured_path).as_os_str().as_bytes();
    Sha256::new()
        .chain_update(FORMAT)
        .chain_update(identity.device_identifier.to_le_bytes())
        .chain_update(identity.inode_identifier.to_le_bytes())
        .chain_update(identity.change_time_nanoseconds.to_le_bytes())
        .chain_update(identity.modification_time_nanoseconds.to_le_bytes())
        .chain_update(identity.file_size.to_le_bytes())
        .chain_update(path)
        .finalize()
        .into()
}

fn cache_path(directory: &Path, key: &[u8; CHECKSUM_BYTES]) -> PathBuf {
    directory.join(format!("{}.hardcall", hex::encode(key)))
}

// Indexed parallel collection preserves chunk order regardless of pool size.
// Each role and byte length precedes its ordered list of fixed-size hashes.
fn content_digest(role: &[u8], bytes: &[u8]) -> [u8; CHECKSUM_BYTES] {
    let leaves: Vec<_> = bytes.par_chunks(CHUNK_BYTES).map(Sha256::digest).collect();
    let mut root = Sha256::new()
        .chain_update(role)
        .chain_update(u64::try_from(bytes.len()).expect("BGEN and hardcall sizes fit u64").to_le_bytes())
        .chain_update(u64::try_from(leaves.len()).expect("chunk count fits u64").to_le_bytes());
    for leaf in leaves {
        root.update(leaf);
    }
    root.finalize().into()
}

fn checksum(key: &[u8; CHECKSUM_BYTES], source: &[u8], payload: &[u8]) -> [u8; CHECKSUM_BYTES] {
    let (original, packed) = rayon::join(|| content_digest(b"BGEN", source), || content_digest(b"CALL", payload));
    Sha256::new().chain_update(FORMAT).chain_update(key).chain_update(original).chain_update(packed).finalize().into()
}

pub(super) fn read(
    directory: &Path,
    identity: &BgenSourceIdentity,
    source: &[u8],
    word_count: usize,
) -> io::Result<Option<Vec<u32>>> {
    let key = fingerprint(identity);
    let path = cache_path(directory, &key);
    // The cache directory is private. Skip unexpected entries (especially
    // FIFOs) before opening, then validate the opened snapshot independently.
    if !path.symlink_metadata().is_ok_and(|metadata| metadata.is_file()) {
        return Ok(None);
    }
    let mut file = File::open(path)?;
    let metadata = file.metadata()?;
    let Some(byte_count) = word_count.checked_mul(size_of::<u32>()) else {
        return Ok(None);
    };
    let payload_size =
        usize::try_from(metadata.len()).ok().and_then(|size| size.checked_sub(FORMAT.len() + CHECKSUM_BYTES));
    if !metadata.is_file() || payload_size != Some(byte_count) {
        return Ok(None);
    }
    let mut header = [0; FORMAT.len() + CHECKSUM_BYTES];
    file.read_exact(&mut header)?;
    if !header.starts_with(FORMAT) {
        return Ok(None);
    }

    let mut words = Vec::<u32>::new();
    words.try_reserve_exact(word_count).map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
    words.resize(word_count, 0);
    // SAFETY: All u32s are initialized and have no padding. Every bit pattern
    // is valid. The byte view exclusively borrows the exact same allocation.
    let payload = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), byte_count) };
    file.read_exact(payload)?;
    if header[FORMAT.len()..] != checksum(&key, source, payload) {
        return Ok(None);
    }
    Ok(Some(words))
}

pub(super) fn write(directory: &Path, identity: &BgenSourceIdentity, source: &[u8], words: &[u32]) -> io::Result<()> {
    fs::create_dir_all(directory)?;
    let key = fingerprint(identity);
    let destination = cache_path(directory, &key);
    if destination.symlink_metadata().is_ok_and(|metadata| !metadata.is_file()) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Unexpected hardcall cache entry"));
    }
    let counter = TEMPORARY_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = destination.with_extension(format!("{}.{}.tmp", std::process::id(), counter));
    // Only the successful creator may clean up this temporary file.
    let mut file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&temporary)?;
    // SAFETY: The borrowed u32s are initialized and have no padding. This
    // immutable byte view does not outlive the little-endian source slice.
    let payload = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), size_of_val(words)) };
    let result = (|| {
        file.write_all(FORMAT)?;
        file.write_all(&checksum(&key, source, payload))?;
        file.write_all(payload)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, destination)
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    struct Directory(PathBuf);

    impl Directory {
        fn new() -> Self {
            let counter = TEMPORARY_COUNTER.fetch_add(1, Ordering::Relaxed);
            let directory = std::env::temp_dir().join(format!("g-hardcalls-{}-{counter}", std::process::id()));
            fs::create_dir(&directory).unwrap();
            Self(directory)
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn identity() -> BgenSourceIdentity {
        BgenSourceIdentity {
            configured_path: PathBuf::from("/input.bgen"),
            canonical_path: Some(PathBuf::from("/original.bgen")),
            device_identifier: 7,
            inode_identifier: 25,
            change_time_nanoseconds: 37,
            modification_time_nanoseconds: 35,
            file_size: 4,
        }
    }

    #[test]
    fn binds_the_verified_snapshot_to_source_content_and_identity() {
        let directory = Directory::new();
        let original = identity();
        let words = [0x0121_0009, 0x9000_0006];
        let load =
            |identity: &BgenSourceIdentity, source: &[u8]| read(&directory.0, identity, source, words.len()).unwrap();
        assert_eq!(load(&original, b"BGEN"), None);
        write(&directory.0, &original, b"BGEN", &words).unwrap();
        let path = cache_path(&directory.0, &fingerprint(&original));
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0);
        let snapshot = load(&original, b"BGEN").unwrap();
        assert_eq!(load(&original, b"BGEn"), None);
        let replacement = BgenSourceIdentity { inode_identifier: 26, ..original.clone() };
        let new_path = cache_path(&directory.0, &fingerprint(&replacement));
        assert_ne!(new_path, path);
        fs::rename(path, new_path).unwrap();
        assert_eq!(load(&replacement, b"BGEN"), None);
        assert_eq!(snapshot, words);
    }

    #[test]
    fn rejects_wrong_lengths_and_damage_to_each_part_of_the_file() {
        let directory = Directory::new();
        let original = identity();
        let words = [9, 0, 66];
        write(&directory.0, &original, b"BGEN", &words).unwrap();
        let path = cache_path(&directory.0, &fingerprint(&original));
        let load = |count| read(&directory.0, &original, b"BGEN", count).unwrap();
        assert_eq!(load(usize::MAX), None);
        assert_eq!(load(words.len() - 1), None);
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert_eq!(load(words.len()), None);
        for offset in [0, FORMAT.len(), FORMAT.len() + CHECKSUM_BYTES, bytes.len() - 1] {
            let mut damaged = bytes.clone();
            damaged[offset] ^= 1;
            fs::write(&path, damaged).unwrap();
            assert_eq!(load(words.len()), None);
        }
        write(&directory.0, &original, b"BGEN", &words).unwrap();
        assert_eq!(load(words.len()).unwrap(), words);
    }

    #[test]
    fn concurrent_writers_publish_complete_files_and_leave_no_temporaries() {
        let directory = Directory::new();
        let original = identity();
        let words = vec![0x1100_2200; CHUNK_BYTES / size_of::<u32>() + 1];
        let save = || write(&directory.0, &original, b"BGEN", &words).unwrap();
        rayon::join(save, save);
        assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 1);
        assert_eq!(read(&directory.0, &original, b"BGEN", words.len()).unwrap().unwrap(), words);
    }

    #[test]
    fn skips_symlinks_without_reading_or_replacing_them() {
        let directory = Directory::new();
        let original = identity();
        let destination = cache_path(&directory.0, &fingerprint(&original));
        write(&directory.0, &original, b"BGEN", &[6]).unwrap();
        let target = directory.0.join("target");
        fs::rename(&destination, &target).unwrap();
        std::os::unix::fs::symlink(&target, &destination).unwrap();
        assert_eq!(read(&directory.0, &original, b"BGEN", 1).unwrap(), None);
        assert!(write(&directory.0, &original, b"BGEN", &[7]).is_err());
        assert!(destination.is_symlink());
    }

    #[test]
    fn failed_publication_preserves_the_destination_and_cleans_its_own_file() {
        let directory = Directory::new();
        let original = identity();
        let destination = cache_path(&directory.0, &fingerprint(&original));
        fs::create_dir(&destination).unwrap();
        assert!(write(&directory.0, &original, b"BGEN", &[6]).is_err());
        assert!(destination.is_dir());
        assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 1);

        let unavailable = destination.join("file");
        fs::write(&unavailable, b"existing").unwrap();
        assert!(write(&unavailable, &original, b"BGEN", &[6]).is_err());
        assert_eq!(fs::read(unavailable).unwrap(), b"existing");
    }
}
