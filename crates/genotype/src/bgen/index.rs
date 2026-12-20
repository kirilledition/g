use std::collections::HashMap;
use std::sync::Arc;

use g_genotype_contracts::VariantMetadataStore;

use super::BgenError;
use super::decode::{ThreadScratch, read_exact_bytes, read_probability_block, read_u16_at, read_u32_at, u32_to_usize};
use super::error::contextualize_variant_metadata_invariant;
use super::format::{ALLELE_LENGTH_SIZE_IN_BYTES, CompressionType, VARIANT_IDENTIFIER_LENGTH_SIZE_IN_BYTES};
use super::metadata::VariantRecord;

const LAYOUT_TWO_FIXED_PROBABILITY_BLOCK_LENGTH: usize = 10;
const MAXIMUM_SUPPORTED_PROBABILITY_BLOCK_BYTES_PER_SAMPLE: usize = 9;
// Three string lengths, position, allele count, two allele lengths and block length.
// This lower bound excludes all string contents and probability data.
const MINIMUM_BIALLELIC_RECORD_BYTES: usize =
    3 * VARIANT_IDENTIFIER_LENGTH_SIZE_IN_BYTES + 4 + 2 + 2 * ALLELE_LENGTH_SIZE_IN_BYTES + 4;

#[derive(Clone, Debug)]
pub(super) struct ParsedVariantIndex {
    pub(super) variant_records: Arc<[VariantRecord]>,
    pub(super) variant_metadata: Arc<VariantMetadataStore>,
    pub(super) chromosome_boundary_indices: Arc<[usize]>,
    pub(super) retained_storage_bytes: usize,
}

struct StringDictionaryBuilder {
    values: Vec<Arc<str>>,
    codes_by_value: HashMap<Arc<str>, u32>,
    ascii_codes_by_byte: [Option<u32>; 128],
}

impl Default for StringDictionaryBuilder {
    fn default() -> Self {
        Self { values: Vec::new(), codes_by_value: HashMap::new(), ascii_codes_by_byte: [None; 128] }
    }
}

impl StringDictionaryBuilder {
    fn intern(&mut self, bytes: &[u8]) -> Result<u32, BgenError> {
        let ascii_byte_index = match bytes {
            [byte] if byte.is_ascii() => Some(usize::from(*byte)),
            _ => None,
        };
        if let Some(ascii_byte_index) = ascii_byte_index
            && let Some(code) = self.ascii_codes_by_byte[ascii_byte_index]
        {
            return Ok(code);
        }

        let text = String::from_utf8_lossy(bytes);
        let code = if let Some(code) = self.codes_by_value.get(text.as_ref()) {
            *code
        } else {
            let code = u32::try_from(self.values.len()).map_err(|_| {
                BgenError::Range("BGEN metadata dictionary exceeds the uint32 index domain.".to_string())
            })?;
            let value = Arc::<str>::from(text.into_owned());
            self.codes_by_value.insert(Arc::clone(&value), code);
            self.values.push(value);
            code
        };
        if let Some(ascii_byte_index) = ascii_byte_index {
            self.ascii_codes_by_byte[ascii_byte_index] = Some(code);
        }
        Ok(code)
    }
}

pub(super) fn validate_sample_identifier_block(
    mmap: &[u8],
    sample_block_offset: usize,
    first_variant_offset: usize,
    expected_sample_count: usize,
) -> Result<(), BgenError> {
    let block_length = u32_to_usize(read_u32_at(mmap, sample_block_offset)?)?;
    let sample_block_stop = sample_block_offset + block_length;
    if sample_block_stop > first_variant_offset {
        return Err(BgenError::InvalidFormat(
            "Embedded BGEN sample block overlaps the first variant block.".to_string(),
        ));
    }

    let sample_block = read_exact_bytes(mmap, sample_block_offset, block_length)?;
    let observed_sample_count = u32_to_usize(read_u32_at(sample_block, 4)?)?;
    if observed_sample_count != expected_sample_count {
        return Err(BgenError::InvalidFormat(format!(
            "Embedded BGEN sample block reports {observed_sample_count} samples, but the header reports {expected_sample_count}.",
        )));
    }

    let mut cursor = 8;
    for _sample_index in 0..expected_sample_count {
        let identifier_length = usize::from(read_u16_at(sample_block, cursor)?);
        cursor += VARIANT_IDENTIFIER_LENGTH_SIZE_IN_BYTES;
        let _identifier_bytes = read_exact_bytes(sample_block, cursor, identifier_length)?;
        cursor += identifier_length;
    }
    if cursor != sample_block.len() {
        return Err(BgenError::InvalidFormat(
            "Embedded BGEN sample block length does not match the encoded sample identifiers.".to_string(),
        ));
    }

    Ok(())
}

// Parsing remains sequential so every bounds check advances the same audited
// BGEN cursor; splitting it would obscure the byte-order and offset invariant.
#[allow(clippy::too_many_lines)]
pub(super) fn parse_variant_index(
    mmap: &[u8],
    first_variant_offset: usize,
    variant_count: usize,
    sample_count: usize,
    compression_type: CompressionType,
) -> Result<ParsedVariantIndex, BgenError> {
    // Reject impossible header counts before allocating any per-variant arrays.
    let remaining_bytes = mmap.len().saturating_sub(first_variant_offset);
    if variant_count > remaining_bytes / MINIMUM_BIALLELIC_RECORD_BYTES {
        return Err(BgenError::InvalidFormat(format!(
            "BGEN header declares {variant_count} variants, which cannot fit in {remaining_bytes} bytes.",
        )));
    }
    let maximum_block_length = maximum_supported_probability_block_length(sample_count)?;
    let minimum_block_length = sample_count + LAYOUT_TWO_FIXED_PROBABILITY_BLOCK_LENGTH;
    let mut cursor = first_variant_offset;
    let mut variant_records = Vec::with_capacity(variant_count);
    let mut chromosome_codes = Vec::with_capacity(variant_count);
    let mut variant_identifier_text = String::new();
    let mut variant_identifier_offsets = Vec::with_capacity(variant_count.saturating_add(1));
    variant_identifier_offsets.push(0_u32);
    let mut position = Vec::with_capacity(variant_count);
    let mut allele_one_codes = Vec::with_capacity(variant_count);
    let mut allele_two_codes = Vec::with_capacity(variant_count);
    let mut chromosome_boundary_indices = Vec::with_capacity(variant_count.min(256) + 1);
    chromosome_boundary_indices.push(0);
    let mut metadata_text_dictionary = StringDictionaryBuilder::default();
    let mut previous_chromosome_bytes: &[u8] = &[];
    let mut previous_chromosome_code = 0_u32;

    for variant_index in 0..variant_count {
        let variant_identifier_length = usize::from(read_u16_at(mmap, cursor)?);
        cursor += VARIANT_IDENTIFIER_LENGTH_SIZE_IN_BYTES;
        let variant_identifier_bytes = read_exact_bytes(mmap, cursor, variant_identifier_length)?;
        cursor += variant_identifier_length;

        let rsid_length = usize::from(read_u16_at(mmap, cursor)?);
        cursor += VARIANT_IDENTIFIER_LENGTH_SIZE_IN_BYTES;
        let rsid_bytes = read_exact_bytes(mmap, cursor, rsid_length)?;
        cursor += rsid_length;

        let chromosome_length = usize::from(read_u16_at(mmap, cursor)?);
        cursor += VARIANT_IDENTIFIER_LENGTH_SIZE_IN_BYTES;
        let chromosome_bytes = read_exact_bytes(mmap, cursor, chromosome_length)?;
        let chromosome_code = if variant_index > 0 && chromosome_bytes == previous_chromosome_bytes {
            previous_chromosome_code
        } else {
            metadata_text_dictionary.intern(chromosome_bytes)?
        };
        previous_chromosome_bytes = chromosome_bytes;
        previous_chromosome_code = chromosome_code;
        cursor += chromosome_length;

        let variant_position = i64::from(read_u32_at(mmap, cursor)?);
        cursor += 4;

        let allele_count = read_u16_at(mmap, cursor)?;
        cursor += 2;
        if allele_count != 2 {
            return Err(BgenError::UnsupportedFormat(format!(
                "Only diploid biallelic BGEN variants are supported. Variant index {variant_index} reports {allele_count} alleles.",
            )));
        }

        let reference_allele_code = read_allele(mmap, &mut cursor, &mut metadata_text_dictionary)?;
        let counted_allele_code = read_allele(mmap, &mut cursor, &mut metadata_text_dictionary)?;

        let total_block_length = read_u32_at(mmap, cursor)?;
        let total_block_length_usize = u32_to_usize(total_block_length)?;
        let (probability_payload_offset, probability_payload_length, uncompressed_block_length) = match compression_type
        {
            CompressionType::None => (cursor + 4, total_block_length, total_block_length),
            CompressionType::Zlib | CompressionType::Zstandard => {
                let uncompressed_block_length = read_u32_at(mmap, cursor + 4)?;
                let probability_payload_length = total_block_length
                    .checked_sub(4)
                    .filter(|payload_length| *payload_length != 0)
                    .ok_or_else(|| {
                        BgenError::InvalidFormat(
                            "Compressed BGEN blocks must include a four-byte uncompressed length prefix and a non-empty payload."
                                .to_string(),
                        )
                    })?;
                (cursor + 8, probability_payload_length, uncompressed_block_length)
            }
        };
        validate_block_length(
            u32_to_usize(uncompressed_block_length)?,
            minimum_block_length,
            maximum_block_length,
            variant_index,
        )?;
        cursor += 4 + total_block_length_usize;
        if cursor > mmap.len() {
            return Err(BgenError::InvalidFormat(format!(
                "Variant index {variant_index} points beyond the end of the BGEN file.",
            )));
        }

        let resolved_identifier_bytes = if rsid_bytes.is_empty() { variant_identifier_bytes } else { rsid_bytes };
        variant_identifier_text.push_str(&String::from_utf8_lossy(resolved_identifier_bytes));
        let variant_identifier_stop = u32::try_from(variant_identifier_text.len()).map_err(|_| {
            BgenError::Range("BGEN variant identifiers exceed the four-gibibyte metadata arena limit.".to_string())
        })?;
        variant_identifier_offsets.push(variant_identifier_stop);
        let variant_record = VariantRecord {
            probability_payload_offset: u64::try_from(probability_payload_offset)
                .expect("BGEN payload offsets from the supported 64-bit usize domain must fit uint64"),
            probability_payload_length,
            declared_uncompressed_block_length: uncompressed_block_length,
        };
        if variant_index == 0 {
            validate_variant_probability_block(mmap, compression_type, &variant_record, sample_count, "first variant")?;
        }
        if chromosome_codes.last().is_some_and(|previous_code| *previous_code != chromosome_code) {
            chromosome_boundary_indices.push(variant_index);
        }
        chromosome_codes.push(chromosome_code);
        position.push(variant_position);
        allele_one_codes.push(counted_allele_code);
        allele_two_codes.push(reference_allele_code);
        variant_records.push(variant_record);
    }

    if cursor != mmap.len() {
        return Err(BgenError::InvalidFormat(format!(
            "BGEN contains trailing bytes after {variant_count} declared variants at offset {cursor}.",
        )));
    }
    chromosome_boundary_indices.push(variant_count);
    // All published buffers below have exact lengths. Include dictionary Arc
    // allocations and array control blocks in the cache's storage budget;
    // allocator bookkeeping is a small additional process-level overhead.
    let retained_storage_bytes = [
        variant_records.len().saturating_mul(size_of::<VariantRecord>()),
        chromosome_boundary_indices.len().saturating_mul(size_of::<usize>()),
        chromosome_codes.len().saturating_mul(size_of::<u32>()),
        allele_one_codes.len().saturating_mul(size_of::<u32>()),
        allele_two_codes.len().saturating_mul(size_of::<u32>()),
        position.len().saturating_mul(size_of::<i64>()),
        variant_identifier_offsets.len().saturating_mul(size_of::<u32>()),
        variant_identifier_text.len(),
        metadata_text_dictionary.values.len().saturating_mul(size_of::<Arc<str>>()),
        metadata_text_dictionary
            .values
            .iter()
            .map(|value| shared_text_allocation_bytes(value.len()))
            .fold(0, usize::saturating_add),
        size_of::<VariantMetadataStore>(),
        6 * size_of::<usize>(),
    ]
    .into_iter()
    .fold(0, usize::saturating_add);
    Ok(ParsedVariantIndex {
        variant_records: variant_records.into(),
        variant_metadata: Arc::new(
            VariantMetadataStore::from_parts(
                metadata_text_dictionary.values.into_boxed_slice(),
                chromosome_codes.into_boxed_slice(),
                variant_identifier_text.into_boxed_str(),
                variant_identifier_offsets.into_boxed_slice(),
                position.into_boxed_slice(),
                allele_one_codes.into_boxed_slice(),
                allele_two_codes.into_boxed_slice(),
            )
            .map_err(|error| {
                contextualize_variant_metadata_invariant("Parsed BGEN variant metadata violates its invariants", error)
            })?,
        ),
        chromosome_boundary_indices: chromosome_boundary_indices.into(),
        retained_storage_bytes,
    })
}

fn shared_text_allocation_bytes(text_byte_count: usize) -> usize {
    // Arc's two reference counts give the complete allocation usize alignment,
    // even though the trailing UTF-8 bytes only require byte alignment.
    let alignment = align_of::<usize>();
    let unaligned_bytes = (2 * size_of::<usize>()).saturating_add(text_byte_count);
    let remainder = unaligned_bytes % alignment;
    let padding = if remainder == 0 { 0 } else { alignment - remainder };
    unaligned_bytes.saturating_add(padding)
}

/// Size the association dosage buffer without decompressing any record twice.
/// Diploid biallelic Layout 2 stores a flag and two probabilities per
/// file sample. A ninth bit always needs at least one more byte.
/// Decoding still checks each block's actual bit count, length and contents.
pub(super) fn has_wide_probabilities(records: &[VariantRecord], sample_count: usize) -> Result<bool, BgenError> {
    let eight_bit_length = sample_count
        .checked_mul(3)
        .and_then(|length| length.checked_add(LAYOUT_TWO_FIXED_PROBABILITY_BLOCK_LENGTH))
        .ok_or_else(|| BgenError::Range("Eight-bit probability block length overflows usize.".to_string()))?;
    for record in records {
        if u32_to_usize(record.declared_uncompressed_block_length)? > eight_bit_length {
            return Ok(true);
        }
    }
    Ok(false)
}

fn maximum_supported_probability_block_length(sample_count: usize) -> Result<usize, BgenError> {
    sample_count
        .checked_mul(MAXIMUM_SUPPORTED_PROBABILITY_BLOCK_BYTES_PER_SAMPLE)
        .and_then(|sample_bytes| sample_bytes.checked_add(LAYOUT_TWO_FIXED_PROBABILITY_BLOCK_LENGTH))
        .ok_or_else(|| {
            BgenError::Range(
                "BGEN sample count overflows the maximum supported Layout 2 probability block length.".to_string(),
            )
        })
}

fn validate_block_length(
    declared_length: usize,
    minimum_supported_length: usize,
    maximum_supported_length: usize,
    variant_index: usize,
) -> Result<(), BgenError> {
    if declared_length < minimum_supported_length {
        return Err(BgenError::InvalidFormat(format!(
            "Variant index {variant_index} declares an uncompressed probability block of {declared_length} bytes, but a Layout 2 block requires at least {minimum_supported_length} bytes for this sample count.",
        )));
    }
    if declared_length > maximum_supported_length {
        return Err(BgenError::UnsupportedFormat(format!(
            "Variant index {variant_index} declares an uncompressed probability block of {declared_length} bytes, but a supported biallelic diploid Layout 2 block contains at most {maximum_supported_length} bytes for this sample count.",
        )));
    }
    Ok(())
}

fn read_allele(
    mmap: &[u8],
    cursor: &mut usize,
    metadata_text_dictionary: &mut StringDictionaryBuilder,
) -> Result<u32, BgenError> {
    let allele_length = u32_to_usize(read_u32_at(mmap, *cursor)?)?;
    *cursor += ALLELE_LENGTH_SIZE_IN_BYTES;
    let allele_code = metadata_text_dictionary.intern(read_exact_bytes(mmap, *cursor, allele_length)?)?;
    *cursor += allele_length;
    Ok(allele_code)
}

fn validate_variant_probability_block(
    mmap: &[u8],
    compression_type: CompressionType,
    variant_record: &VariantRecord,
    sample_count: usize,
    variant_label: &str,
) -> Result<(), BgenError> {
    let mut thread_scratch = ThreadScratch::default();
    let probability_block = read_probability_block(mmap, compression_type, variant_record, &mut thread_scratch)?;
    let observed_sample_count = u32_to_usize(read_u32_at(probability_block, 0)?)?;
    if observed_sample_count != sample_count {
        return Err(BgenError::InvalidFormat(format!(
            "The {variant_label} stores {observed_sample_count} samples in its probability block, but the file header reports {sample_count}.",
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn shared_text_budget_includes_reference_counts_and_allocation_padding() {
        let word_bytes = size_of::<usize>();
        assert_eq!(super::shared_text_allocation_bytes(0), 2 * word_bytes);
        assert_eq!(super::shared_text_allocation_bytes(1), 3 * word_bytes);
        assert_eq!(super::shared_text_allocation_bytes(word_bytes), 3 * word_bytes);
        assert_eq!(super::shared_text_allocation_bytes(word_bytes + 1), 4 * word_bytes);
        assert_eq!(super::shared_text_allocation_bytes(usize::MAX), usize::MAX);
    }
}
