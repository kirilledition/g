//! Publish run metadata without modifying existing file contents through aliases.

use std::fs::{self, Metadata, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use crate::error::{OutputError, OutputResult};

pub(crate) fn inspect_file(path: &Path) -> OutputResult<Option<Metadata>> {
    match path.symlink_metadata() {
        Ok(metadata) if metadata.is_file() => Ok(Some(metadata)),
        Ok(_) => Err(OutputError::Runtime(format!("Output metadata must be a regular file: {}", path.display()))),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(OutputError::runtime(error)),
    }
}

/// Validate both reserved names before any phenotype's stale files are removed.
pub(crate) fn stale_staging_file(path: &Path) -> OutputResult<Option<PathBuf>> {
    let _ = inspect_file(path)?;
    let staging = path.with_added_extension("tmp");
    Ok(inspect_file(&staging)?.map(|_| staging))
}

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Manifest,
    Configuration,
    Timing,
}

/// Write to a fresh inode even if a previous metadata file shares a link with a committed part.
pub(crate) fn publish(path: &Path, contents: &[u8], kind: Kind) -> OutputResult<()> {
    let mut staging = path.with_added_extension("tmp");
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    if let Some(previous) = inspect_file(path)? {
        options.mode(previous.permissions().mode() & 0o666);
    }
    // Older runs never reserved a configuration staging name. Leave existing
    // backups and abandoned copies untouched, even if they are links.
    let mut suffix = 0_u64;
    let mut file = loop {
        match options.open(&staging) {
            Ok(file) => break file,
            Err(error) if matches!(kind, Kind::Configuration) && error.kind() == ErrorKind::AlreadyExists => {
                suffix += 1;
                staging = path.with_added_extension(format!("{suffix}.tmp"));
            }
            Err(error) => {
                return Err(OutputError::Runtime(format!(
                    "Cannot create output metadata '{}': {error}",
                    staging.display()
                )));
            }
        }
    };
    let publish = || -> std::io::Result<()> {
        file.write_all(contents)?;
        if matches!(kind, Kind::Manifest) {
            file.sync_all()?;
        }
        drop(file);
        fs::rename(&staging, path)
    };
    publish().map_err(|error| {
        // Creation succeeded, so a failed attempt can free its own staging name for a retry.
        let _ = fs::remove_file(&staging);
        OutputError::Runtime(format!("Cannot publish output metadata '{}': {error}", path.display()))
    })
}
