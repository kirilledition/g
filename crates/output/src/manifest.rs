mod chunks;
mod fingerprint;
mod header;
pub(crate) mod parts;
mod run;
mod terminal;
mod validation;

pub(crate) use chunks::{RunManifestChunkCommit, read_chunk_commits_from_text};
pub(crate) use fingerprint::ManifestFileFingerprint;
pub use fingerprint::ManifestFileFingerprintCache;
pub(crate) use fingerprint::{build_manifest_value_sha256, manifest_file_fingerprint_to_value};
pub(crate) use header::build_current_run_manifest_header_value_with_cache;
pub use header::{CurrentRunManifestHeaderInput, PredictionLocoFileFingerprint};
pub(crate) use run::{
    OutputRunPaths, execution_plan_hash, extend_run_manifest_metadata, initialize_output_run, inspect_output_run,
    reconcile_output_run_resume, record_null_model_failure, resolve_output_run_paths,
};
pub(crate) use run::{read_run_manifest_chunk_commits_from_text, read_run_manifest_gpu_genotype_format_from_text};
pub(crate) use terminal::{TerminalRunState, finalize_run_manifest};

const RUN_MANIFEST_FILE_NAME: &str = "run_manifest.json";
const RUN_MANIFEST_SCHEMA_VERSION: i64 = 0;
const OUTPUT_SCHEMA_VERSION: i64 = 0;
const RESUME_POLICY: &str = "manifest_committed_chunks";
