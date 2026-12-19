//! Bind the bytes sent to the Parquet writer to both recovery and terminal metadata.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::RunManifestChunkCommit;
use super::fingerprint::build_file_content_sha256;
use crate::error::{OutputError, OutputResult};

/// Hash exactly the bytes accepted by the file, including the Parquet footer.
pub(crate) struct PartWriter {
    file: File,
    digest: Sha256,
}

impl PartWriter {
    pub(crate) fn create(path: &Path) -> OutputResult<Self> {
        let file = File::create_new(path).map_err(OutputError::runtime)?;
        Ok(Self { file, digest: Sha256::new() })
    }

    pub(crate) fn finish(self) -> String {
        hex::encode(self.digest.finalize())
    }
}

impl Write for PartWriter {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let count = self.file.write(buffer)?;
        self.digest.update(&buffer[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

/// Check the staged file before making it visible. Publish the recovery receipt
/// first so a crash between part rename and manifest commit remains recoverable.
pub(crate) fn verify_and_record_part(
    directory: &Path,
    name: &str,
    staged_path: &Path,
    expected: &str,
) -> OutputResult<()> {
    verify_part(staged_path, expected)?;
    let staged_receipt = directory.join(format!(".{name}.sha256.tmp"));
    let mut receipt = File::create_new(&staged_receipt).map_err(OutputError::runtime)?;
    receipt.write_all(expected.as_bytes()).map_err(OutputError::runtime)?;
    drop(receipt);
    std::fs::rename(staged_receipt, directory.join(format!(".{name}.sha256"))).map_err(OutputError::runtime)
}

fn verify_part(path: &Path, expected: &str) -> OutputResult<()> {
    if build_file_content_sha256(path)? != expected {
        return Err(OutputError::InvalidInput(format!("Parquet part SHA-256 mismatch for {}.", path.display())));
    }
    Ok(())
}

fn read_receipt(directory: &Path, name: &str) -> OutputResult<String> {
    let path = directory.join(format!(".{name}.sha256"));
    let metadata = std::fs::symlink_metadata(&path).map_err(OutputError::runtime)?;
    if !metadata.is_file() || metadata.len() != 64 {
        return Err(OutputError::InvalidInput(format!("Invalid SHA-256 receipt for {name}.")));
    }
    let digest = std::fs::read_to_string(&path).map_err(OutputError::runtime)?;
    if !digest.bytes().all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()) {
        return Err(OutputError::InvalidInput(format!("Invalid SHA-256 receipt for {name}.")));
    }
    Ok(digest)
}

/// Called after validating the physical names, chunk geometry and plan binding.
/// A committed part must have a manifest digest. Only an orphan may use its receipt.
pub(super) fn verify_resume(
    directory: &Path,
    manifest: &Value,
    commits: &[RunManifestChunkCommit],
) -> OutputResult<()> {
    let hashes = manifest["part_sha256"]
        .as_object()
        .ok_or_else(|| OutputError::InvalidInput("Run manifest part_sha256 must be an object.".to_string()))?;
    let names = commits.iter().map(|commit| commit.chunk_file_name.as_str()).collect::<BTreeSet<_>>();
    if hashes.keys().any(|name| !names.contains(name.as_str())) {
        return Err(OutputError::InvalidInput("Run manifest part_sha256 names an unknown part.".to_string()));
    }
    for commit in manifest["committed_chunks"].as_array().expect("commits validated during reconciliation") {
        let name = commit["chunk_file_name"].as_str().expect("chunk name validated during reconciliation");
        if !hashes.contains_key(name) {
            return Err(OutputError::InvalidInput(format!("Missing part_sha256 for {name}.")));
        }
    }
    for name in names {
        let expected = match hashes.get(name) {
            Some(Value::String(digest)) => digest.clone(),
            Some(_) => return Err(OutputError::InvalidInput(format!("Invalid part_sha256 for {name}."))),
            None => read_receipt(directory, name)?,
        };
        verify_part(&directory.join(name), &expected)?;
    }
    Ok(())
}

/// Collect each new or recovered part once, independent of the number of chunks.
pub(super) fn add_receipts(run_directory: &Path, manifest: &mut Value) -> OutputResult<()> {
    if manifest.pointer("/execution_plan/output_writer/parquet_part_binding").is_none() {
        return Ok(());
    }
    let mut hashes = match manifest.get_mut("part_sha256").map(Value::take) {
        Some(Value::Object(hashes)) => hashes,
        None => Map::new(),
        Some(_) => return Err(OutputError::InvalidInput("Invalid part_sha256 in manifest.".to_string())),
    };
    let directory = run_directory.join("parts");
    for chunk in manifest["committed_chunks"].as_array().expect("committed chunks validated before publication") {
        let name = chunk["chunk_file_name"].as_str().ok_or_else(|| {
            OutputError::InvalidInput("Expected chunk_file_name before publishing part digests.".to_string())
        })?;
        if !hashes.contains_key(name) {
            hashes.insert(name.to_string(), Value::String(read_receipt(&directory, name)?));
        }
    }
    manifest["part_sha256"] = Value::Object(hashes);
    Ok(())
}
