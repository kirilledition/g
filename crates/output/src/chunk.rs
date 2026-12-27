use std::sync::{Arc, OnceLock};

use arrow::array::{ArrayRef, BooleanArray, Float32Array, Int32Array, Int64Array, StringArray};
use arrow::buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};

use crate::error::OutputError;

use g_genotype_contracts::{ChunkOutputStatistics, NullableFloat32Column, VariantMetadataColumns};

pub(crate) struct NativeChunkWriterArrays {
    pub(crate) metadata: NativeVariantMetadataHandle,
    pub(crate) allele_one_frequency: ArrayRef,
    pub(crate) info_score: ArrayRef,
    pub(crate) info_selection: Option<BooleanArray>,
    pub(crate) observation_count: ArrayRef,
}

#[derive(Clone)]
pub struct NativeVariantMetadataHandle {
    source: Arc<NativeVariantMetadataSource>,
}

pub(crate) struct NativeVariantMetadataArrays {
    pub(crate) chromosome: ArrayRef,
    pub(crate) position: ArrayRef,
    pub(crate) variant_identifier: ArrayRef,
    pub(crate) allele_two: ArrayRef,
    pub(crate) allele_one: ArrayRef,
}

struct NativeVariantMetadataSource {
    metadata: VariantMetadataColumns,
    arrays: OnceLock<NativeVariantMetadataArrays>,
}

impl std::fmt::Debug for NativeVariantMetadataHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("NativeVariantMetadataHandle").field("row_count", &self.row_count()).finish()
    }
}

impl NativeVariantMetadataHandle {
    /// Retain one metadata slice for asynchronous output.
    ///
    /// Clones share its validated source and lazily materialized Arrow arrays.
    ///
    /// # Errors
    ///
    /// Returns an error when a string column exceeds Arrow's `Utf8` offset
    /// width. Rejecting it here keeps the infallible lazy array construction
    /// from panicking on the output worker.
    pub fn try_new(metadata: &VariantMetadataColumns) -> Result<Self, OutputError> {
        // A long dictionary value may occur outside this slice. Only walk the
        // actual codes when the bound cannot prove all three columns fit.
        let dictionary_byte_bound = metadata.len().saturating_mul(metadata.maximum_dictionary_value_bytes());
        let check_dictionary_values = i32::try_from(dictionary_byte_bound).is_err();
        if check_dictionary_values {
            validate_dictionary_width("CHROM", metadata.chromosomes())?;
        }
        validate_utf8_column_width("ID", metadata.variant_identifier_byte_count())?;
        if check_dictionary_values {
            validate_dictionary_width("ALLELE0", metadata.allele_ones())?;
            validate_dictionary_width("ALLELE1", metadata.allele_twos())?;
        }
        Ok(Self {
            source: Arc::new(NativeVariantMetadataSource { metadata: metadata.clone(), arrays: OnceLock::new() }),
        })
    }

    #[must_use]
    pub fn row_count(&self) -> usize {
        self.source.metadata.len()
    }

    pub(crate) fn arrays(&self) -> &NativeVariantMetadataArrays {
        self.source.arrays.get_or_init(|| {
            let metadata = &self.source.metadata;
            NativeVariantMetadataArrays {
                chromosome: Arc::new(StringArray::from_iter_values(metadata.chromosomes())),
                position: Arc::new(Int64Array::from_iter_values(metadata.position().iter().copied())),
                variant_identifier: Arc::new(StringArray::from_iter_values(metadata.variant_identifiers())),
                allele_two: Arc::new(StringArray::from_iter_values(metadata.allele_twos())),
                allele_one: Arc::new(StringArray::from_iter_values(metadata.allele_ones())),
            }
        })
    }
}

fn validate_dictionary_width<'value>(
    column_name: &str,
    mut values: impl Iterator<Item = &'value str>,
) -> Result<(), OutputError> {
    let byte_count = values.try_fold(0_usize, |total, value| total.checked_add(value.len())).ok_or_else(|| {
        OutputError::InvalidInput(format!("{column_name} UTF-8 byte count overflows the host index width."))
    })?;
    validate_utf8_column_width(column_name, byte_count)
}

fn validate_utf8_column_width(column_name: &str, byte_count: usize) -> Result<(), OutputError> {
    let maximum_byte_count = usize::try_from(i32::MAX).expect("i32::MAX fits in usize");
    if byte_count > maximum_byte_count {
        return Err(OutputError::InvalidInput(format!(
            "{column_name} contains {byte_count} UTF-8 bytes, exceeding Arrow's {maximum_byte_count}-byte Utf8 offset limit."
        )));
    }
    Ok(())
}

impl NativeChunkWriterArrays {
    fn try_from_chunk_sources(
        metadata: NativeVariantMetadataHandle,
        statistics: ChunkOutputStatistics,
    ) -> Result<Self, OutputError> {
        let info_score = build_nullable_float32_array(statistics.info_score)?;
        Ok(Self {
            metadata,
            allele_one_frequency: Arc::new(Float32Array::from(statistics.allele_one_frequency)),
            info_score,
            info_selection: None,
            observation_count: Arc::new(Int32Array::from(statistics.observation_count)),
        })
    }
}

fn build_nullable_float32_array(column: NullableFloat32Column) -> Result<ArrayRef, OutputError> {
    let value_count = column.values.len();
    let expected_validity_byte_count = value_count.div_ceil(8);
    if column.validity_bytes.len() != expected_validity_byte_count {
        return Err(OutputError::InvalidInput(format!(
            "INFO validity bitmap contains {} bytes, expected {expected_validity_byte_count} for {value_count} values.",
            column.validity_bytes.len(),
        )));
    }
    let validity = NullBuffer::new(BooleanBuffer::new(Buffer::from(column.validity_bytes), 0, value_count));
    Ok(Arc::new(Float32Array::new(ScalarBuffer::from(column.values), Some(validity))))
}

#[derive(Clone)]
pub struct NativeChunkHandle {
    pub(crate) chunk_identifier: i64,
    pub(crate) writer_arrays: Arc<NativeChunkWriterArrays>,
}

impl std::fmt::Debug for NativeChunkHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NativeChunkHandle")
            .field("chunk_identifier", &self.chunk_identifier)
            .field("row_count", &self.row_count())
            .finish_non_exhaustive()
    }
}

impl NativeChunkHandle {
    /// Build one output chunk while validating its row counts and nullable columns.
    ///
    /// # Errors
    ///
    /// Returns an error when a statistic column has the wrong row count or a
    /// packed validity bitmap does not match its value column.
    pub fn try_new(
        metadata: NativeVariantMetadataHandle,
        statistics: ChunkOutputStatistics,
        chunk_identifier: i64,
    ) -> Result<Self, OutputError> {
        let row_count = metadata.row_count();
        validate_row_count("allele one frequency", statistics.allele_one_frequency.len(), row_count)?;
        validate_row_count("INFO score", statistics.info_score.values.len(), row_count)?;
        validate_row_count("observation count", statistics.observation_count.len(), row_count)?;
        Ok(Self {
            chunk_identifier,
            writer_arrays: Arc::new(NativeChunkWriterArrays::try_from_chunk_sources(metadata, statistics)?),
        })
    }

    /// Attach posterior INFO scores and the decisions made at full precision.
    ///
    /// Each entry corresponds to one input variant. The writer applies the same
    /// selection to all output columns after slicing each trait's statistics.
    /// The original handle remains available to other phenotype groups.
    ///
    /// # Errors
    ///
    /// Returns an error for mismatched lengths, repeated filtering or retained
    /// scores that cannot be stored as finite Float32 values.
    pub fn with_regenie_info(&self, scores: Vec<f64>, keep: Vec<bool>) -> Result<Self, OutputError> {
        validate_row_count("posterior INFO", scores.len(), self.row_count())?;
        validate_row_count("INFO selection", keep.len(), self.row_count())?;
        let arrays = &self.writer_arrays;
        if arrays.info_selection.is_some() {
            return Err(OutputError::InvalidInput("Chunk already has an INFO selection.".to_string()));
        }
        let mut values = Vec::with_capacity(scores.len());
        for (score, selected) in scores.into_iter().zip(&keep) {
            // INFO is Float32 in the output schema. Never use this rounded
            // value to decide whether a variant passes the cutoff.
            #[allow(clippy::cast_possible_truncation)]
            let stored = score as f32;
            if *selected && !stored.is_finite() {
                return Err(OutputError::InvalidInput("Retained posterior INFO must be finite.".to_string()));
            }
            values.push(stored);
        }
        Ok(Self {
            chunk_identifier: self.chunk_identifier,
            writer_arrays: Arc::new(NativeChunkWriterArrays {
                metadata: arrays.metadata.clone(),
                allele_one_frequency: Arc::clone(&arrays.allele_one_frequency),
                info_score: Arc::new(Float32Array::from(values)),
                info_selection: Some(BooleanArray::from(keep)),
                observation_count: Arc::clone(&arrays.observation_count),
            }),
        })
    }

    /// Number of input rows, including variants excluded by the INFO filter.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.writer_arrays.metadata.row_count()
    }

    pub(crate) fn retained_row_count(&self) -> usize {
        self.writer_arrays.info_selection.as_ref().map_or_else(|| self.row_count(), BooleanArray::true_count)
    }

    /// Verify a cached chunk against the current delivery's source and range.
    ///
    /// # Errors
    ///
    /// Returns an error if the chunk identifier, row count, immutable metadata
    /// store or selected metadata range differs from the original chunk.
    pub fn validate_reuse(
        &self,
        metadata: &NativeVariantMetadataHandle,
        chunk_identifier: i64,
    ) -> Result<(), OutputError> {
        if self.chunk_identifier != chunk_identifier {
            return Err(OutputError::InvalidInput(format!(
                "Cached chunk identifier {} does not match expected {chunk_identifier}.",
                self.chunk_identifier
            )));
        }
        validate_row_count("cached chunk", self.row_count(), metadata.row_count())?;
        let cached = &self.writer_arrays.metadata.source.metadata;
        if !cached.shares_source_range(&metadata.source.metadata) {
            return Err(OutputError::InvalidInput(
                "Cached chunk metadata source or variant range differs from the requested block.".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn variant_stop_index(&self) -> Result<i64, OutputError> {
        let row_count = i64::try_from(self.row_count()).map_err(|_| {
            OutputError::InvalidInput("Rust output writer row count does not fit into int64.".to_string())
        })?;
        self.chunk_identifier.checked_add(row_count).ok_or_else(|| {
            OutputError::InvalidInput("Rust output writer variant stop index does not fit into int64.".to_string())
        })
    }
}

fn validate_row_count(column_name: &str, observed: usize, expected: usize) -> Result<(), OutputError> {
    if observed == expected {
        return Ok(());
    }
    Err(OutputError::InvalidInput(format!("Output {column_name} contains {observed} rows, expected {expected}.")))
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use arrow::array::{Array, Float32Array, Int64Array, StringArray};
    use g_genotype_contracts::{
        ChunkOutputStatistics, NullableFloat32Column, VariantMetadataColumns, VariantMetadataStore,
    };

    use super::{NativeChunkHandle, NativeVariantMetadataHandle, validate_utf8_column_width};

    fn metadata_store(row_count: usize) -> Arc<VariantMetadataStore> {
        let dictionary: Box<[Arc<str>]> = ["22", "A", "C", "G"].map(Arc::<str>::from).into();
        let identifiers = (0..row_count).map(|index| format!("variant-{index}-β")).collect::<Vec<_>>();
        let mut identifier_text = String::new();
        let mut identifier_offsets = vec![0_u32];
        for identifier in &identifiers {
            identifier_text.push_str(identifier);
            identifier_offsets.push(u32::try_from(identifier_text.len()).expect("test identifiers fit uint32"));
        }
        Arc::new(
            VariantMetadataStore::from_parts(
                dictionary,
                vec![0_u32; row_count].into_boxed_slice(),
                identifier_text.into_boxed_str(),
                identifier_offsets.into_boxed_slice(),
                (0..row_count)
                    .map(|index| 100_i64 + i64::try_from(index).expect("test position fits int64"))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                vec![1_u32; row_count].into_boxed_slice(),
                vec![2_u32; row_count].into_boxed_slice(),
            )
            .expect("test metadata store should satisfy its invariants"),
        )
    }

    fn metadata_columns(row_count: usize) -> VariantMetadataColumns {
        VariantMetadataColumns::new(metadata_store(row_count), 0..row_count)
            .expect("test metadata range should be valid")
    }

    fn statistics(
        allele_frequency_count: usize,
        info_count: usize,
        observation_count: usize,
        validity_bytes: Vec<u8>,
    ) -> ChunkOutputStatistics {
        ChunkOutputStatistics {
            allele_one_frequency: vec![0.25; allele_frequency_count],
            observation_count: vec![12; observation_count],
            info_score: NullableFloat32Column { values: vec![0.9; info_count], validity_bytes },
        }
    }

    #[test]
    fn utf8_width_accepts_the_last_arrow_offset_and_rejects_the_next_byte() {
        validate_utf8_column_width("ID", 2_147_483_647).expect("last Utf8 offset fits");
        let error = validate_utf8_column_width("ID", 2_147_483_648).expect_err("Utf8 offset must fit int32");
        assert_eq!(
            error.to_string(),
            "ID contains 2147483648 UTF-8 bytes, exceeding Arrow's 2147483647-byte Utf8 offset limit."
        );
    }

    #[test]
    fn dictionary_width_fallback_checks_only_selected_codes_in_column_order() {
        // A 32 KiB entry repeated 65,536 times exceeds the Utf8 limit by one
        // byte. Keep the dictionary encoded throughout this test.
        let row_count = 65_536;
        let long_value = "β".repeat(16_384);
        for (codes, expected_column) in
            [([1, 1, 1], Some("CHROM")), ([0, 1, 1], Some("ALLELE0")), ([0, 0, 1], Some("ALLELE1")), ([0, 0, 0], None)]
        {
            let column = |code| {
                let mut values = vec![code; row_count + 1];
                values[0] = 1;
                values.into_boxed_slice()
            };
            let store = Arc::new(
                VariantMetadataStore::from_parts(
                    [Arc::from("A"), Arc::from(long_value.as_str())].into(),
                    column(codes[0]),
                    Box::from(""),
                    vec![0; row_count + 2].into_boxed_slice(),
                    vec![0; row_count + 1].into_boxed_slice(),
                    column(codes[1]),
                    column(codes[2]),
                )
                .expect("valid dictionary metadata"),
            );
            let metadata = VariantMetadataColumns::new(store, 1..row_count + 1).expect("valid slice");
            let result = NativeVariantMetadataHandle::try_new(&metadata);
            if let Some(column_name) = expected_column {
                let error = result.expect_err("repeated dictionary entry must overflow");
                assert_eq!(
                    error.to_string(),
                    format!(
                        "{column_name} contains 2147483648 UTF-8 bytes, exceeding Arrow's 2147483647-byte Utf8 offset limit."
                    )
                );
            } else {
                let handle = result.expect("the long value is outside the selected rows");
                assert!(handle.source.arrays.get().is_none());
            }
        }
    }

    #[test]
    fn chunk_arrays_preserve_utf8_metadata_and_nullable_info() {
        let metadata_handle = NativeVariantMetadataHandle::try_new(&metadata_columns(3)).expect("metadata is valid");
        let chunk_handle = NativeChunkHandle::try_new(
            metadata_handle,
            ChunkOutputStatistics {
                allele_one_frequency: vec![0.1, 0.2, 0.3],
                observation_count: vec![10, 11, 12],
                info_score: NullableFloat32Column {
                    values: vec![0.8, f32::NAN, 0.95],
                    validity_bytes: vec![0b0000_0101],
                },
            },
            7,
        )
        .expect("chunk is valid");

        assert_eq!(chunk_handle.row_count(), 3);
        assert_eq!(chunk_handle.variant_stop_index().expect("stop index fits"), 10);
        let writer_arrays = chunk_handle.writer_arrays.as_ref();
        let metadata_arrays = writer_arrays.metadata.arrays();
        let chromosomes = metadata_arrays.chromosome.as_any().downcast_ref::<StringArray>().expect("CHROM is Utf8");
        let positions = metadata_arrays.position.as_any().downcast_ref::<Int64Array>().expect("GENPOS is Int64");
        let identifiers =
            metadata_arrays.variant_identifier.as_any().downcast_ref::<StringArray>().expect("ID is Utf8");
        assert_eq!(chromosomes.iter().collect::<Vec<_>>(), vec![Some("22"), Some("22"), Some("22")]);
        assert_eq!(positions.values(), &[100, 101, 102]);
        assert_eq!(identifiers.value(2), "variant-2-β");

        let info_scores = writer_arrays.info_score.as_any().downcast_ref::<Float32Array>().expect("INFO is Float32");
        assert!(!info_scores.is_null(0));
        assert!(info_scores.is_null(1));
        assert!(!info_scores.is_null(2));
        assert!((info_scores.value(0) - 0.8).abs() < f32::EPSILON);
        assert!((info_scores.value(2) - 0.95).abs() < f32::EPSILON);
    }

    #[test]
    fn cached_chunk_requires_the_same_store_range_length_and_identifier() {
        let store = metadata_store(4);
        let select = |range| {
            let selected = VariantMetadataColumns::new(Arc::clone(&store), range).expect("valid metadata range");
            NativeVariantMetadataHandle::try_new(&selected).expect("valid metadata")
        };
        let chunk = NativeChunkHandle::try_new(select(0..3), statistics(3, 3, 3, vec![7]), 0).expect("valid chunk");
        let reopened = select(0..3);
        chunk.validate_reuse(&reopened, 0).expect("independent handles share the same source rows");
        assert!(chunk.validate_reuse(&reopened, 1).is_err());
        assert!(chunk.validate_reuse(&select(0..2), 0).is_err());
        assert!(chunk.validate_reuse(&select(1..4), 0).is_err());
        let unrelated = NativeVariantMetadataHandle::try_new(&metadata_columns(3)).expect("valid second source");
        assert!(chunk.validate_reuse(&unrelated, 0).is_err());
        assert!(chunk.writer_arrays.metadata.source.arrays.get().is_none());
    }

    #[test]
    fn metadata_clones_share_lazy_arrays_with_independent_group_statistics() {
        let metadata_handle = NativeVariantMetadataHandle::try_new(&metadata_columns(3)).expect("metadata is valid");
        let second_metadata_handle = metadata_handle.clone();
        assert!(Arc::ptr_eq(&metadata_handle.source, &second_metadata_handle.source));
        assert!(metadata_handle.source.arrays.get().is_none());

        let first_chunk = NativeChunkHandle::try_new(metadata_handle, statistics(3, 3, 3, vec![0b0000_0111]), 0)
            .expect("first group statistics are valid");
        let mut second_statistics = statistics(3, 3, 3, vec![0b0000_0111]);
        second_statistics.allele_one_frequency[0] = 0.75;
        let second_chunk = NativeChunkHandle::try_new(second_metadata_handle, second_statistics, 0)
            .expect("second group statistics are valid");
        assert!(first_chunk.writer_arrays.metadata.source.arrays.get().is_none());

        let first_metadata = first_chunk.writer_arrays.metadata.arrays();
        let second_metadata = second_chunk.writer_arrays.metadata.arrays();
        assert!(std::ptr::eq(first_metadata, second_metadata));
        assert!(Arc::ptr_eq(&first_metadata.chromosome, &second_metadata.chromosome));
        assert!(Arc::ptr_eq(&first_metadata.position, &second_metadata.position));
        assert!(Arc::ptr_eq(&first_metadata.variant_identifier, &second_metadata.variant_identifier));
        assert!(Arc::ptr_eq(&first_metadata.allele_one, &second_metadata.allele_one));
        assert!(Arc::ptr_eq(&first_metadata.allele_two, &second_metadata.allele_two));

        let first_frequency = first_chunk
            .writer_arrays
            .allele_one_frequency
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("first group frequency is Float32");
        let second_frequency = second_chunk
            .writer_arrays
            .allele_one_frequency
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("second group frequency is Float32");
        assert!((first_frequency.value(0) - 0.25).abs() < f32::EPSILON);
        assert!((second_frequency.value(0) - 0.75).abs() < f32::EPSILON);
    }

    #[test]
    fn concurrent_metadata_consumers_outlive_original_source() {
        let metadata = metadata_columns(3);
        let original_handle = NativeVariantMetadataHandle::try_new(&metadata).expect("metadata is valid");
        let initialization_barrier = Arc::new(Barrier::new(3));
        let consumers = (0..2)
            .map(|_| {
                let consumer_handle = original_handle.clone();
                let initialization_barrier = Arc::clone(&initialization_barrier);
                std::thread::spawn(move || {
                    initialization_barrier.wait();
                    let arrays = consumer_handle.arrays();
                    let identifiers =
                        arrays.variant_identifier.as_any().downcast_ref::<StringArray>().expect("ID is Utf8");
                    let positions = arrays.position.as_any().downcast_ref::<Int64Array>().expect("GENPOS is Int64");
                    assert_eq!(identifiers.value(2), "variant-2-β");
                    assert_eq!(positions.values(), &[100, 101, 102]);
                    consumer_handle
                })
            })
            .collect::<Vec<_>>();
        drop(original_handle);
        drop(metadata);
        initialization_barrier.wait();
        let completed_consumers = consumers
            .into_iter()
            .map(|consumer| consumer.join().expect("metadata consumer succeeds"))
            .collect::<Vec<_>>();
        assert!(std::ptr::eq(completed_consumers[0].arrays(), completed_consumers[1].arrays()));
    }

    #[test]
    fn chunk_rejects_every_statistics_row_count_mismatch() {
        let cases = [(2, 3, 3, "allele one frequency"), (3, 2, 3, "INFO score"), (3, 3, 2, "observation count")];
        for (allele_frequency_count, info_count, observation_count, expected_column) in cases {
            let metadata_handle =
                NativeVariantMetadataHandle::try_new(&metadata_columns(3)).expect("metadata is valid");
            let error = NativeChunkHandle::try_new(
                metadata_handle,
                statistics(allele_frequency_count, info_count, observation_count, vec![0b0000_0111]),
                0,
            )
            .expect_err("mismatched column must fail");
            assert!(error.to_string().contains(expected_column));
        }
    }

    #[test]
    fn chunk_rejects_malformed_info_validity_bitmap_including_tail() {
        for (row_count, validity_bytes) in [(1, Vec::new()), (8, vec![u8::MAX, 0]), (9, vec![u8::MAX])] {
            let metadata_handle =
                NativeVariantMetadataHandle::try_new(&metadata_columns(row_count)).expect("metadata is valid");
            let error = NativeChunkHandle::try_new(
                metadata_handle,
                statistics(row_count, row_count, row_count, validity_bytes),
                0,
            )
            .expect_err("malformed INFO bitmap must fail");
            assert!(error.to_string().contains("INFO validity bitmap"));
        }
    }

    #[test]
    fn chunk_rejects_variant_stop_overflow() {
        let metadata_handle = NativeVariantMetadataHandle::try_new(&metadata_columns(1)).expect("metadata is valid");
        let chunk_handle = NativeChunkHandle::try_new(metadata_handle, statistics(1, 1, 1, vec![1]), i64::MAX)
            .expect("chunk construction does not require the stop index");
        let error = chunk_handle.variant_stop_index().expect_err("stop index overflow must fail");
        assert!(error.to_string().contains("variant stop index"));
    }
}
