use serde_json::json;

use crate::error::OutputError;
use crate::manifest;

use super::types::PartMessage;
use super::{OutputResult, RegenieStep2ChunkJob, RegenieStep2ChunkWriteBatch};

/// Each part has a single producer and one independently scheduled encoder.
/// The channel fits a whole part plus its seal, even before a worker starts.
pub(crate) struct PendingPart {
    sender: crossbeam_channel::Sender<PartMessage>,
    receiver: Option<crossbeam_channel::Receiver<PartMessage>>,
    commits: Vec<manifest::RunManifestChunkCommit>,
}

impl PendingPart {
    pub(crate) fn new() -> Self {
        let (sender, receiver) = crossbeam_channel::bounded(crate::CHUNKS_PER_PARQUET_FILE + 1);
        Self { sender, receiver: Some(receiver), commits: Vec::with_capacity(crate::CHUNKS_PER_PARQUET_FILE) }
    }

    pub(crate) fn push(&mut self, chunk: RegenieStep2ChunkJob) -> OutputResult<()> {
        let handle = &chunk.chunk_handle;
        let commit = manifest::RunManifestChunkCommit {
            chunk_identifier: handle.chunk_identifier,
            variant_start_index: handle.chunk_identifier,
            variant_stop_index: handle.variant_stop_index()?,
            row_count: i64::try_from(handle.retained_row_count()).map_err(OutputError::runtime)?,
            chunk_file_name: String::new(),
        };
        self.sender.send(PartMessage::Chunk(chunk)).map_err(OutputError::runtime)?;
        self.commits.push(commit);
        Ok(())
    }

    pub(crate) fn is_full(&self) -> bool {
        self.commits.len() == crate::CHUNKS_PER_PARQUET_FILE
    }

    fn file_name(&self) -> Option<String> {
        Some(build_part_file_name(self.commits.first()?.chunk_identifier, self.commits.last()?.chunk_identifier))
    }

    pub(crate) fn take_batch(&mut self) -> Option<RegenieStep2ChunkWriteBatch> {
        let chunks = self.receiver.take()?;
        Some(RegenieStep2ChunkWriteBatch { chunk_file_name: self.file_name()?, chunks })
    }

    /// A dropped producer without a seal cancels an unfinished part.
    pub(crate) fn seal(mut self) -> OutputResult<Option<RegenieStep2ChunkWriteBatch>> {
        let Some(file_name) = self.file_name() else {
            return Ok(None);
        };
        let batch = self.take_batch();
        for commit in &mut self.commits {
            commit.chunk_file_name.clone_from(&file_name);
        }
        self.sender.send(PartMessage::Seal(self.commits)).map_err(OutputError::runtime)?;
        Ok(batch)
    }
}

pub(super) fn build_chunk_commit_metadata_text(
    chunk_commits: &[manifest::RunManifestChunkCommit],
) -> OutputResult<String> {
    let chunk_commit_values = chunk_commits
        .iter()
        .map(|chunk_commit| {
            json!({
                "chunk_identifier": chunk_commit.chunk_identifier,
                "variant_start_index": chunk_commit.variant_start_index,
                "variant_stop_index": chunk_commit.variant_stop_index,
                "row_count": chunk_commit.row_count,
                "chunk_file_name": chunk_commit.chunk_file_name,
            })
        })
        .collect::<Vec<_>>();
    serde_json::to_string(&chunk_commit_values).map_err(crate::error::OutputError::runtime)
}

pub(crate) fn build_part_file_name(first_chunk_identifier: i64, last_chunk_identifier: i64) -> String {
    if first_chunk_identifier == last_chunk_identifier {
        return format!("part_{first_chunk_identifier:09}.parquet");
    }
    format!("part_{first_chunk_identifier:09}_{last_chunk_identifier:09}.parquet")
}
