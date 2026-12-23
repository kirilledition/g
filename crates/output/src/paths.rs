//! Read-only resolution of output directories through existing filesystem links.

use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use crate::error::{OutputError, OutputResult};

pub(crate) fn resolve_output_directory(path: &Path) -> OutputResult<PathBuf> {
    let absolute_path = std::path::absolute(path).map_err(OutputError::runtime)?;
    if !absolute_path.components().any(|component| component == Component::ParentDir) {
        // Strip trailing separators before lstat so a dangling link such as
        // `broken/` is visible. Probe the suffix without resolving every prefix.
        let normalized: PathBuf = absolute_path.components().collect();
        for ancestor in normalized.ancestors() {
            match ancestor.symlink_metadata() {
                Err(error) if error.kind() == ErrorKind::NotFound => {}
                Ok(_) => {
                    // The first existing entry may itself be a dangling link.
                    // Never skip over it on a failed canonicalization.
                    let Ok(mut resolved) = ancestor.canonicalize() else { break };
                    if !resolved.metadata().map_err(OutputError::runtime)?.is_dir() {
                        break;
                    }
                    let suffix = normalized.strip_prefix(ancestor).map_err(OutputError::runtime)?;
                    if !suffix.as_os_str().is_empty() {
                        resolved.push(suffix);
                    }
                    return Ok(resolved);
                }
                Err(_) => break,
            }
        }
    }

    // Preserve component-specific diagnostics on errors. Paths with `..`
    // must resolve each existing link before interpreting the parent.
    let mut resolved_path = PathBuf::new();
    for component in absolute_path.components() {
        match component {
            Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir => resolved_path.push(component.as_os_str()),
            Component::ParentDir | Component::Normal(_) => {
                resolved_path.push(component.as_os_str());
                match resolved_path.canonicalize() {
                    Ok(canonical_path) => {
                        if !canonical_path.metadata().map_err(OutputError::runtime)?.is_dir() {
                            return Err(OutputError::InvalidInput(format!(
                                "Output directory '{}' traverses a non-directory at '{}'.",
                                path.display(),
                                resolved_path.display(),
                            )));
                        }
                        resolved_path = canonical_path;
                    }
                    Err(error)
                        if error.kind() == ErrorKind::NotFound
                            && !resolved_path
                                .symlink_metadata()
                                .is_ok_and(|metadata| metadata.file_type().is_symlink()) =>
                    {
                        // Missing suffixes may be normalized without creating them, but
                        // existing links must be resolved before a subsequent `..`.
                        if component == Component::ParentDir {
                            resolved_path.pop();
                            resolved_path.pop();
                        }
                    }
                    Err(error) => {
                        return Err(OutputError::InvalidInput(format!(
                            "Failed to resolve output directory '{}' at '{}': {error}",
                            path.display(),
                            resolved_path.display(),
                        )));
                    }
                }
            }
        }
    }
    Ok(resolved_path)
}
