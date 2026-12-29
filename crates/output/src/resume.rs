use std::collections::BTreeMap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::datatypes::Schema;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::error::OutputError;
use crate::{manifest, schema};

/// Find abandoned writer staging files without changing any output artifacts.
///
/// Reject directories or symbolic links with a reserved staging name so they
/// cannot remain visible to dataset readers or redirect a subsequent write.
pub(crate) fn find_stale_chunk_staging_files(parts_directory: &Path) -> Result<Vec<PathBuf>, OutputError> {
    let directory_entries = match std::fs::read_dir(parts_directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(OutputError::runtime(error)),
    };
    let mut staging_paths = Vec::new();
    for directory_entry in directory_entries {
        let directory_entry = directory_entry.map_err(OutputError::runtime)?;
        let file_name = directory_entry.file_name();
        if !file_name.to_str().is_some_and(is_chunk_staging_file_name) {
            continue;
        }
        if !directory_entry.file_type().map_err(OutputError::runtime)?.is_file() {
            return Err(OutputError::InvalidInput(format!(
                "Output staging path must be a regular file: {}",
                directory_entry.path().display()
            )));
        }
        staging_paths.push(directory_entry.path());
    }
    Ok(staging_paths)
}

/// Remove prevalidated staging files after every run passes resume validation.
pub(crate) fn remove_stale_chunk_staging_files(staging_paths: &[PathBuf]) -> Result<(), OutputError> {
    for staging_path in staging_paths {
        if !std::fs::symlink_metadata(staging_path).map_err(OutputError::runtime)?.is_file() {
            return Err(OutputError::InvalidInput(format!(
                "Output staging path must be a regular file: {}",
                staging_path.display()
            )));
        }
        std::fs::remove_file(staging_path).map_err(OutputError::runtime)?;
    }
    Ok(())
}

fn is_chunk_staging_file_name(file_name: &str) -> bool {
    let file_name = file_name.strip_prefix('.').unwrap_or(file_name);
    let Some(part_file_name) = file_name.strip_suffix(".tmp") else {
        return false;
    };
    let Some(chunk_identifiers) = part_file_name.strip_prefix("part_").and_then(|name| name.strip_suffix(".parquet"))
    else {
        return false;
    };
    let (first_identifier, last_identifier) =
        chunk_identifiers.split_once('_').unwrap_or((chunk_identifiers, chunk_identifiers));
    let (Ok(first_identifier), Ok(last_identifier)) = (first_identifier.parse::<i64>(), last_identifier.parse::<i64>())
    else {
        return false;
    };
    first_identifier >= 0
        && last_identifier >= 0
        && crate::writer::build_part_file_name(first_identifier, last_identifier) == part_file_name
}

pub(crate) fn repair_strict_manifest_chunk_commits(
    parts_directory: &Path,
    manifest_json: &str,
    planned_chunk_stops_by_start: &BTreeMap<usize, usize>,
    output_mode: schema::OutputMode,
    info_filter_plan_hash: Option<&str>,
    execution_plan_hash: &str,
) -> Result<Vec<manifest::RunManifestChunkCommit>, OutputError> {
    let mut repaired_commits = BTreeMap::new();
    for chunk_commit in manifest::read_run_manifest_chunk_commits_from_text(manifest_json)? {
        validate_chunk_commit_geometry(&chunk_commit, planned_chunk_stops_by_start, info_filter_plan_hash.is_some())?;
        repaired_commits.insert(chunk_commit.chunk_identifier, chunk_commit);
    }
    let scanned_commits = scan_committed_chunk_commits(
        parts_directory,
        planned_chunk_stops_by_start,
        output_mode,
        info_filter_plan_hash,
        execution_plan_hash,
    )?
    .into_iter()
    .map(|chunk_commit| (chunk_commit.chunk_identifier, chunk_commit))
    .collect::<BTreeMap<_, _>>();
    for existing_commit in repaired_commits.values() {
        let chunk_file_path = parts_directory.join(&existing_commit.chunk_file_name);
        if !chunk_file_path.exists() {
            return Err(OutputError::InvalidInput(format!(
                "Strict resume manifest references missing chunk file: {}",
                chunk_file_path.display()
            )));
        }
        match scanned_commits.get(&existing_commit.chunk_identifier) {
            Some(scanned_commit) if scanned_commit == existing_commit => {}
            Some(_) => {
                return Err(OutputError::InvalidInput(format!(
                    "Strict resume found conflicting commit metadata for chunk {}.",
                    existing_commit.chunk_identifier
                )));
            }
            None => {
                return Err(OutputError::InvalidInput(format!(
                    "Strict resume manifest references unobserved commit metadata for chunk {}.",
                    existing_commit.chunk_identifier
                )));
            }
        }
    }
    for (chunk_identifier, chunk_commit) in scanned_commits {
        if let Some(existing_commit) = repaired_commits.get(&chunk_identifier) {
            if existing_commit != &chunk_commit {
                return Err(OutputError::InvalidInput(format!(
                    "Strict resume found conflicting commit metadata for chunk {chunk_identifier}."
                )));
            }
        } else {
            repaired_commits.insert(chunk_identifier, chunk_commit);
        }
    }
    Ok(repaired_commits.into_values().collect())
}

struct PartCommitObservation {
    schema: Arc<Schema>,
    chunk_commits: Vec<manifest::RunManifestChunkCommit>,
}

fn scan_committed_chunk_commits(
    parts_directory: &Path,
    planned_chunk_stops_by_start: &BTreeMap<usize, usize>,
    output_mode: schema::OutputMode,
    info_filter_plan_hash: Option<&str>,
    execution_plan_hash: &str,
) -> Result<Vec<manifest::RunManifestChunkCommit>, OutputError> {
    if !parts_directory.exists() {
        return Ok(Vec::new());
    }
    let mut part_paths = Vec::new();
    for directory_entry in std::fs::read_dir(parts_directory).map_err(OutputError::runtime)? {
        let directory_entry = directory_entry.map_err(OutputError::runtime)?;
        let part_path = directory_entry.path();
        if part_path.extension().is_some_and(|extension| extension == "parquet") {
            if !directory_entry.file_type().map_err(OutputError::runtime)?.is_file() {
                return Err(OutputError::InvalidInput(format!(
                    "Strict resume Parquet part must be a regular file: {}",
                    part_path.display()
                )));
            }
            part_paths.push(part_path);
        } else if !directory_entry
            .file_name()
            .to_str()
            .is_some_and(|name| name.starts_with(['.', '_']) || is_chunk_staging_file_name(name))
        {
            // Arrow dataset discovery can read visible files regardless of
            // extension, including a second copy named *.parquet.bak.
            return Err(OutputError::InvalidInput(format!(
                "Strict resume found an unexpected visible entry in parts: {}",
                part_path.display()
            )));
        }
    }
    part_paths.sort();

    let mut chunk_commits = BTreeMap::new();
    for part_path in part_paths {
        let observation = inspect_parquet_part(&part_path, info_filter_plan_hash, execution_plan_hash)?;
        // Parquet exposes file key-value metadata through the reconstructed
        // Arrow schema. Chunk-commit metadata is validated separately below;
        // logical compatibility is the ordered field contract.
        if observation.schema.fields() != schema::OutputSchema::for_mode(output_mode).chunk.fields() {
            return Err(OutputError::InvalidInput(format!(
                "Strict resume found an incompatible schema in {}.",
                part_path.display()
            )));
        }
        for chunk_commit in observation.chunk_commits {
            validate_chunk_commit_geometry(
                &chunk_commit,
                planned_chunk_stops_by_start,
                info_filter_plan_hash.is_some(),
            )?;
            if chunk_commits.insert(chunk_commit.chunk_identifier, chunk_commit).is_some() {
                return Err(OutputError::InvalidInput(
                    "Strict resume found duplicate commit metadata for a chunk.".to_string(),
                ));
            }
        }
    }
    Ok(chunk_commits.into_values().collect())
}

pub(crate) fn build_planned_chunk_stops_by_start(
    planned_chunk_ranges: &[Range<usize>],
) -> Result<BTreeMap<usize, usize>, OutputError> {
    let mut planned_chunk_stops_by_start = BTreeMap::new();
    for chunk_range in planned_chunk_ranges {
        if chunk_range.start >= chunk_range.end {
            return Err(OutputError::InvalidInput(format!(
                "Planned output chunk range {}..{} is empty or reversed.",
                chunk_range.start, chunk_range.end
            )));
        }
        if planned_chunk_stops_by_start.insert(chunk_range.start, chunk_range.end).is_some() {
            return Err(OutputError::InvalidInput(format!(
                "Planned output chunk geometry has duplicate start index {}.",
                chunk_range.start
            )));
        }
    }
    let mut expected_start = 0;
    for (&start, &stop) in &planned_chunk_stops_by_start {
        if start != expected_start {
            return Err(OutputError::InvalidInput(format!(
                "Planned output chunks must cover contiguous variants: expected start {expected_start}, got {start}."
            )));
        }
        expected_start = stop;
    }
    Ok(planned_chunk_stops_by_start)
}

pub(crate) fn validate_chunk_commit_geometry(
    chunk_commit: &manifest::RunManifestChunkCommit,
    planned_chunk_stops_by_start: &BTreeMap<usize, usize>,
    info_filter_enabled: bool,
) -> Result<(), OutputError> {
    if chunk_commit.chunk_identifier != chunk_commit.variant_start_index {
        return Err(OutputError::InvalidInput(format!(
            "Strict resume chunk {} does not identify its variant start index {}.",
            chunk_commit.chunk_identifier, chunk_commit.variant_start_index
        )));
    }
    let chunk_start = usize::try_from(chunk_commit.variant_start_index).map_err(|_| {
        OutputError::InvalidInput(format!(
            "Strict resume chunk {} has an out-of-bounds start index.",
            chunk_commit.chunk_identifier
        ))
    })?;
    let chunk_stop = usize::try_from(chunk_commit.variant_stop_index).map_err(|_| {
        OutputError::InvalidInput(format!(
            "Strict resume chunk {} has an out-of-bounds stop index.",
            chunk_commit.chunk_identifier
        ))
    })?;
    let row_count = usize::try_from(chunk_commit.row_count).map_err(|_| {
        OutputError::InvalidInput(format!(
            "Strict resume chunk {} has an out-of-bounds row count.",
            chunk_commit.chunk_identifier
        ))
    })?;
    let Some(expected_chunk_stop) = planned_chunk_stops_by_start.get(&chunk_start).copied() else {
        return Err(OutputError::InvalidInput(format!(
            "Strict resume chunk {} is not present in the current BGEN chunk plan.",
            chunk_commit.chunk_identifier
        )));
    };
    let expected_row_count = expected_chunk_stop.checked_sub(chunk_start).ok_or_else(|| {
        OutputError::InvalidInput(format!(
            "Planned output chunk range {chunk_start}..{expected_chunk_stop} is reversed."
        ))
    })?;
    // Filtering can discard every row, but a commit always covers the entire input range.
    let valid_row_count =
        if info_filter_enabled { row_count <= expected_row_count } else { row_count == expected_row_count };
    if chunk_stop != expected_chunk_stop || !valid_row_count {
        return Err(OutputError::InvalidInput(format!(
            "Strict resume chunk {} geometry does not match the current BGEN chunk plan.",
            chunk_commit.chunk_identifier
        )));
    }
    Ok(())
}

fn inspect_parquet_part(
    part_path: &Path,
    info_filter_plan_hash: Option<&str>,
    execution_plan_hash: &str,
) -> Result<PartCommitObservation, OutputError> {
    let input_file = File::open(part_path).map_err(OutputError::runtime)?;
    let parquet_arrow_reader = ParquetRecordBatchReaderBuilder::try_new(input_file).map_err(OutputError::runtime)?;
    let part_schema = parquet_arrow_reader.schema().clone();
    let file_metadata = parquet_arrow_reader.metadata().file_metadata();

    // A part can be recovered even if its commit never reached the manifest.
    // Check its filter binding before accepting a reduced or empty row count.
    let mut plan_hash_entries = file_metadata
        .key_value_metadata()
        .into_iter()
        .flatten()
        .filter(|entry| entry.key == schema::INFO_FILTER_PLAN_HASH_METADATA_KEY);
    let filter_matches = match (plan_hash_entries.next(), info_filter_plan_hash) {
        (None, None) => true,
        (Some(entry), Some(expected)) => entry.value.as_deref() == Some(expected),
        _ => false,
    };
    if !filter_matches || plan_hash_entries.next().is_some() {
        return Err(OutputError::InvalidInput(format!(
            "Strict resume INFO filter plan hash mismatch for Parquet part {}.",
            part_path.display()
        )));
    }

    let part_file_name = part_path
        .file_name()
        .and_then(|file_name| file_name.to_str())
        .ok_or_else(|| OutputError::Runtime("Parquet part file name is not UTF-8.".to_string()))?
        .to_string();
    let unique_metadata = |key: &str| {
        let mut entries = file_metadata.key_value_metadata()?.iter().filter(|entry| entry.key == key);
        let value = entries.next()?.value.as_deref()?;
        entries.next().is_none().then_some(value)
    };
    let chunk_commit_text = unique_metadata(schema::CHUNK_COMMITS_METADATA_KEY).ok_or_else(|| {
        OutputError::InvalidInput(format!(
            "Strict resume Parquet part has missing or duplicate chunk commit metadata: {}",
            part_path.display()
        ))
    })?;
    if unique_metadata(schema::EXECUTION_PLAN_HASH_METADATA_KEY) != Some(execution_plan_hash) {
        return Err(OutputError::InvalidInput(format!(
            "Strict resume Parquet part has a missing, duplicate or incompatible execution_plan_hash: {}",
            part_path.display()
        )));
    }
    let chunk_commits = manifest::read_chunk_commits_from_text(chunk_commit_text, &part_file_name)?;
    // An orphan renamed to the path of a pending chunk would be overwritten
    // when that chunk is published, silently losing the recovered rows.
    if let (Some(first), Some(last)) = (chunk_commits.first(), chunk_commits.last())
        && part_file_name != crate::writer::build_part_file_name(first.chunk_identifier, last.chunk_identifier)
    {
        return Err(OutputError::InvalidInput(format!(
            "Strict resume found a noncanonical Parquet part name: {part_file_name}."
        )));
    }
    let committed_row_count = chunk_commits
        .iter()
        .try_fold(0_i64, |total, chunk_commit| total.checked_add(chunk_commit.row_count))
        .ok_or_else(|| OutputError::Runtime("Parquet committed row count overflowed.".to_string()))?;
    if committed_row_count != file_metadata.num_rows() {
        return Err(OutputError::InvalidInput(format!(
            "Strict resume row count mismatch for Parquet part {part_file_name}."
        )));
    }
    Ok(PartCommitObservation { schema: part_schema, chunk_commits })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use parquet::file::metadata::KeyValue;

    use super::{
        build_planned_chunk_stops_by_start, repair_strict_manifest_chunk_commits, scan_committed_chunk_commits,
        validate_chunk_commit_geometry,
    };
    use crate::manifest::RunManifestChunkCommit;

    struct TestDirectory {
        path: PathBuf,
    }

    impl TestDirectory {
        fn new() -> Self {
            static DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);
            let sequence = DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed);
            let timestamp =
                SystemTime::now().duration_since(UNIX_EPOCH).expect("test time is after Unix epoch").as_nanos();
            let path = std::env::temp_dir()
                .join(format!("g-output-resume-schema-{}-{timestamp}-{sequence}", std::process::id()));
            std::fs::create_dir_all(&path).expect("test directory is created");
            Self { path }
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn write_empty_parquet_part(parts_directory: &Path, file_name: &str, schema: Schema) {
        write_empty_part_with_metadata(parts_directory, file_name, schema, "[]", &[], &["test-plan"]);
    }

    fn write_empty_part_with_metadata(
        parts_directory: &Path,
        file_name: &str,
        schema: Schema,
        commits: &str,
        hashes: &[Option<&str>],
        plan_hashes: &[&str],
    ) {
        let output_file = File::create(parts_directory.join(file_name)).expect("part file creates");
        let mut writer = ArrowWriter::try_new(output_file, Arc::new(schema), None).expect("Arrow writer initializes");
        writer.append_key_value_metadata(KeyValue {
            key: crate::schema::CHUNK_COMMITS_METADATA_KEY.to_string(),
            value: Some(commits.to_string()),
        });
        for &hash in hashes {
            writer.append_key_value_metadata(KeyValue {
                key: crate::schema::INFO_FILTER_PLAN_HASH_METADATA_KEY.to_string(),
                value: hash.map(str::to_owned),
            });
        }
        for plan_hash in plan_hashes {
            writer.append_key_value_metadata(KeyValue {
                key: crate::schema::EXECUTION_PLAN_HASH_METADATA_KEY.to_string(),
                value: Some((*plan_hash).to_string()),
            });
        }
        writer.close().expect("empty part closes");
    }

    fn chunk_commit(
        chunk_identifier: i64,
        variant_start_index: i64,
        variant_stop_index: i64,
        row_count: i64,
    ) -> RunManifestChunkCommit {
        RunManifestChunkCommit {
            chunk_identifier,
            variant_start_index,
            variant_stop_index,
            row_count,
            chunk_file_name: crate::writer::build_part_file_name(chunk_identifier, chunk_identifier),
        }
    }

    #[test]
    fn planned_chunk_geometry_rejects_empty_reversed_and_duplicate_starts() {
        let valid = build_planned_chunk_stops_by_start(&[0..3, 3..5]).expect("valid plan builds");
        assert_eq!(valid, BTreeMap::from([(0, 3), (3, 5)]));

        let reversed_start = 3;
        let reversed_stop = 2;
        for range in [2..2, reversed_start..reversed_stop] {
            let error = build_planned_chunk_stops_by_start(std::slice::from_ref(&range))
                .expect_err("invalid range is rejected");
            assert!(error.to_string().contains("empty or reversed"));
        }
        let error = build_planned_chunk_stops_by_start(&[0..2, 0..3]).expect_err("duplicate start is rejected");
        assert!(error.to_string().contains("duplicate start index 0"));
        for ranges in [[0..2, 3..4], [0..3, 2..4], [1..2, 2..4]] {
            let error = build_planned_chunk_stops_by_start(&ranges).expect_err("gaps and overlaps are rejected");
            assert!(error.to_string().contains("contiguous"));
        }
    }

    #[test]
    fn strict_geometry_accepts_exact_plan_and_rejects_identity_or_shape_changes() {
        let planned_stops = BTreeMap::from([(4, 7)]);
        validate_chunk_commit_geometry(&chunk_commit(4, 4, 7, 3), &planned_stops, false)
            .expect("exact geometry is valid");

        let cases = [
            (chunk_commit(5, 4, 7, 3), "does not identify its variant start"),
            (chunk_commit(-1, -1, 7, 3), "out-of-bounds start"),
            (chunk_commit(4, 4, -1, 3), "out-of-bounds stop"),
            (chunk_commit(4, 4, 7, -1), "out-of-bounds row count"),
            (chunk_commit(8, 8, 10, 2), "not present in the current BGEN chunk plan"),
            (chunk_commit(4, 4, 8, 4), "geometry does not match"),
            (chunk_commit(4, 4, 7, 2), "geometry does not match"),
        ];
        for (commit, expected_message) in cases {
            let error =
                validate_chunk_commit_geometry(&commit, &planned_stops, false).expect_err("bad geometry is rejected");
            assert!(error.to_string().contains(expected_message), "unexpected error: {error}");
        }
    }

    #[test]
    fn filtered_geometry_preserves_every_input_boundary_and_bounds_retained_rows() {
        let planned_stops = BTreeMap::from([(4, 7)]);
        for retained_rows in 0..=3 {
            let commit = chunk_commit(4, 4, 7, retained_rows);
            validate_chunk_commit_geometry(&commit, &planned_stops, true).expect("valid retained count");
            assert_eq!(validate_chunk_commit_geometry(&commit, &planned_stops, false).is_ok(), retained_rows == 3);
        }
        for commit in [
            chunk_commit(4, 4, 7, -1),
            chunk_commit(4, 4, 7, 4),
            chunk_commit(4, 4, 6, 0),
            chunk_commit(5, 4, 7, 0),
            chunk_commit(5, 5, 7, 0),
        ] {
            validate_chunk_commit_geometry(&commit, &planned_stops, true).expect_err("invalid filtered commit");
        }
    }

    #[test]
    fn filtered_repair_binds_orphaned_empty_parts_to_exactly_one_matching_plan_hash() {
        let mode = crate::schema::OutputMode::Linear;
        let planned_stops = BTreeMap::from([(0, 4), (4, 7)]);
        let repair = |directory: &Path, plan_hash: Option<&str>| {
            repair_strict_manifest_chunk_commits(
                directory,
                r#"{"committed_chunks": []}"#,
                &planned_stops,
                mode,
                plan_hash,
                "current",
            )
        };
        let empty_commit = r#"[{"chunk_identifier":4,"variant_start_index":4,"variant_stop_index":7,"chunk_file_name":"part_000000004.parquet","row_count":0}]"#;
        let write_part = |hashes: &[Option<&str>], commits: &str| {
            let directory = TestDirectory::new();
            write_empty_part_with_metadata(
                &directory.path,
                "part_000000004.parquet",
                crate::schema::OutputSchema::for_mode(mode).chunk.as_ref().clone(),
                commits,
                hashes,
                &["current"],
            );
            directory
        };
        let matching = write_part(&[Some("current")], empty_commit);
        assert_eq!(
            repair(&matching.path, Some("current")).expect("zero-row commit recovered"),
            vec![chunk_commit(4, 4, 7, 0)],
        );
        let error = repair(&matching.path, None).expect_err("unfiltered resume rejects a filtered part");
        assert!(error.to_string().contains("INFO filter plan hash"));
        for invalid in [&[][..], &[None], &[Some("other")], &[Some("current"), Some("current")]] {
            let directory = write_part(invalid, empty_commit);
            let error = repair(&directory.path, Some("current")).expect_err("invalid hash rejected");
            assert!(error.to_string().contains("INFO filter plan hash"));
        }
        let wrong_rows = write_part(
            &[Some("current")],
            r#"[{"chunk_identifier":4,"variant_start_index":4,"variant_stop_index":7,"chunk_file_name":"part_000000004.parquet","row_count":1}]"#,
        );
        let error = repair(&wrong_rows.path, Some("current")).expect_err("footer must agree with actual file");
        assert!(error.to_string().contains("row count mismatch"));
    }

    #[test]
    fn strict_repair_accepts_empty_manifest_when_parts_directory_is_absent() {
        let directory = TestDirectory::new();
        let missing_parts = directory.path.join("missing-parts");
        let planned_stops = BTreeMap::from([(0, 3)]);
        let repaired = repair_strict_manifest_chunk_commits(
            &missing_parts,
            r#"{"committed_chunks": []}"#,
            &planned_stops,
            crate::schema::OutputMode::BinaryScore,
            None,
            "test-plan",
        )
        .expect("empty missing parts repair is valid");
        assert_eq!(repaired, Vec::<RunManifestChunkCommit>::new());
    }

    #[test]
    fn strict_repair_rejects_duplicate_manifest_identifiers_before_scanning_parts() {
        let manifest = r#"{
            "committed_chunks": [
                {"chunk_identifier": 0, "variant_start_index": 0, "variant_stop_index": 3, "row_count": 3, "chunk_file_name": "first.parquet"},
                {"chunk_identifier": 0, "variant_start_index": 0, "variant_stop_index": 3, "row_count": 3, "chunk_file_name": "second.parquet"}
            ]
        }"#;
        let planned_stops = BTreeMap::from([(0, 3)]);
        let error = repair_strict_manifest_chunk_commits(
            Path::new("unused"),
            manifest,
            &planned_stops,
            crate::schema::OutputMode::BinaryScore,
            None,
            "test-plan",
        )
        .expect_err("duplicate identifier is rejected");
        assert!(error.to_string().contains("duplicate chunk identifiers"));
    }

    #[test]
    fn strict_scan_rejects_parquet_field_type_order_and_nullability_changes() {
        let canonical_fields = crate::schema::OutputSchema::for_mode(crate::schema::OutputMode::BinaryScore)
            .chunk
            .fields()
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        let mut type_changed = canonical_fields.clone();
        type_changed[1] = Arc::new(Field::new("GENPOS", DataType::Int32, false));
        let mut order_changed = canonical_fields.clone();
        order_changed.swap(0, 1);
        let mut nullability_changed = canonical_fields;
        nullability_changed[6] = Arc::new(Field::new("INFO", DataType::Float32, false));

        for (case_name, fields) in
            [("type", type_changed), ("order", order_changed), ("nullability", nullability_changed)]
        {
            let directory = TestDirectory::new();
            write_empty_parquet_part(&directory.path, &format!("{case_name}.parquet"), Schema::new(fields));
            let error = scan_committed_chunk_commits(
                &directory.path,
                &BTreeMap::new(),
                crate::schema::OutputMode::BinaryScore,
                None,
                "test-plan",
            )
            .expect_err("incompatible field contract is rejected");
            assert!(error.to_string().contains("incompatible schema"), "unexpected error: {error}");
        }
    }

    #[test]
    fn strict_scan_accepts_footer_metadata_but_rejects_mixed_precision_parts() {
        use crate::schema::OutputMode::{BinaryFirth, BinaryScore, Linear};

        for (expected, incompatible) in
            [(BinaryScore, Linear), (Linear, BinaryScore), (BinaryFirth, BinaryScore), (BinaryScore, BinaryFirth)]
        {
            let directory = TestDirectory::new();
            write_empty_parquet_part(
                &directory.path,
                "canonical.parquet",
                crate::schema::OutputSchema::for_mode(expected).chunk.as_ref().clone(),
            );
            let commits = scan_committed_chunk_commits(&directory.path, &BTreeMap::new(), expected, None, "test-plan")
                .expect("canonical empty part is accepted");
            assert_eq!(commits, Vec::<RunManifestChunkCommit>::new());

            write_empty_parquet_part(
                &directory.path,
                "incompatible.parquet",
                crate::schema::OutputSchema::for_mode(incompatible).chunk.as_ref().clone(),
            );
            let error = scan_committed_chunk_commits(&directory.path, &BTreeMap::new(), expected, None, "test-plan")
                .expect_err("one incompatible precision rejects the entire directory");
            assert!(error.to_string().contains("incompatible schema"), "unexpected error: {error}");
        }
    }

    #[test]
    fn strict_scan_rejects_visible_backup_files_without_removing_them() {
        let directory = TestDirectory::new();
        let backup = directory.path.join("part_000000000.parquet.bak");
        std::fs::write(&backup, b"preserved").expect("visible backup is written");
        let error = scan_committed_chunk_commits(
            &directory.path,
            &BTreeMap::new(),
            crate::schema::OutputMode::BinaryScore,
            None,
            "test-plan",
        )
        .expect_err("dataset-visible backups cannot be ignored");
        assert!(error.to_string().contains("unexpected visible entry"), "unexpected error: {error}");
        assert_eq!(std::fs::read(backup).expect("backup is preserved"), b"preserved");
    }

    #[test]
    fn strict_scan_rejects_part_symlinks_before_opening_their_targets() {
        let directory = TestDirectory::new();
        let target = directory.path.join("absent");
        let link = directory.path.join("part_000000000.parquet");
        std::os::unix::fs::symlink(target, link).expect("part symlink is created");
        let error = scan_committed_chunk_commits(
            &directory.path,
            &BTreeMap::new(),
            crate::schema::OutputMode::BinaryScore,
            None,
            "test-plan",
        )
        .expect_err("an output part must be an ordinary file");
        assert!(error.to_string().contains("regular file"), "unexpected error: {error}");
    }

    #[test]
    fn strict_scan_requires_one_matching_plan_hash() {
        for hashes in [&[][..], &["other-plan"][..], &["test-plan", "other-plan"][..]] {
            let directory = TestDirectory::new();
            write_empty_part_with_metadata(
                &directory.path,
                "canonical.parquet",
                crate::schema::OutputSchema::for_mode(crate::schema::OutputMode::BinaryScore).chunk.as_ref().clone(),
                "[]",
                &[],
                hashes,
            );
            let error = scan_committed_chunk_commits(
                &directory.path,
                &BTreeMap::new(),
                crate::schema::OutputMode::BinaryScore,
                None,
                "test-plan",
            )
            .expect_err("unbound or ambiguously bound part must fail");
            assert!(error.to_string().contains("execution_plan_hash"), "unexpected error: {error}");
        }
    }
}
