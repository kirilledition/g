//! INFO follows the observed raw dosages, even if the stored probabilities differ.

use std::fs;
use std::io::Write;

use g_genotype::{BgenReaderCore, ChunkStatisticsPolicy, GenotypeBatchPayload};

fn append_record(bytes: &mut Vec<u8>, position: u32, bits: u8, phased: bool, calls: [[u32; 2]; 5]) {
    // Uncompressed Layout 2. Index 1 will be excluded, index 2 is missing.
    bytes.extend_from_slice(b"\x00\x00\x02\x00rs\x02\x0022");
    bytes.extend_from_slice(&position.to_le_bytes());
    bytes.extend_from_slice(b"\x02\x00\x01\x00\x00\x00A\x01\x00\x00\x00G");
    bytes.extend_from_slice(&(15 + 10 * u32::from(bits / 8)).to_le_bytes());
    bytes.extend_from_slice(&5_u32.to_le_bytes());
    bytes.extend_from_slice(&[2, 0, 2, 2, 2, 2, 130, 2, 2, u8::from(phased), bits]);
    for probability in calls.into_iter().flatten() {
        bytes.extend_from_slice(&probability.to_le_bytes()[..usize::from(bits / 8)]);
    }
}

fn check_information(bits: u8, raw: u32, step: u32, expected_variable_bits: u32) {
    let mut bytes =
        [20_u32, 20, 6, 5, u32::from_le_bytes(*b"bgen"), 8].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let denominator = u32::MAX >> (32 - bits);
    let reference = [denominator, 0];
    let alternate = [0, 0];
    let missing = [0, 0];
    let call = |numerator| [denominator - numerator, numerator];
    let first = call(raw);
    // Moving one unit from each homozygote to the heterozygote (or back)
    // preserves dosage. Comparing the individual probability bytes is insufficient.
    let second = [denominator - raw + 1, raw - 2];
    append_record(&mut bytes, 1, bits, false, [first, alternate, missing, second, first]);
    append_record(&mut bytes, 2, bits, false, [call(raw - step), alternate, missing, first, call(raw + step)]);
    append_record(&mut bytes, 3, bits, false, [reference, alternate, missing, reference, reference]);
    append_record(&mut bytes, 4, bits, false, [alternate, reference, missing, alternate, alternate]);
    let phased = |numerator| [denominator - numerator, denominator];
    let swapped = [denominator, denominator - raw];
    append_record(&mut bytes, 5, bits, true, [phased(raw), alternate, missing, swapped, phased(raw)]);
    append_record(&mut bytes, 6, bits, true, [phased(raw - step), alternate, missing, swapped, phased(raw + step)]);

    let path = std::env::temp_dir().join(format!("constant-info-{}-{bits}.bgen", std::process::id()));
    fs::File::create_new(&path).unwrap().write_all(&bytes).unwrap();
    let reader = BgenReaderCore::open(&path).unwrap();
    let session = reader.read_session(&[0, 2, 3, 4]).unwrap();
    for linear in [true, false] {
        let policy =
            ChunkStatisticsPolicy { retain_imputed_dosage_square_sum: linear, collect_sparse_candidate_mask: !linear };
        let batch = session.decode_variant_major_batch(0, 6, 6, false, policy).unwrap();
        let GenotypeBatchPayload::Decoded { statistics, .. } = batch.payload else {
            panic!("Expected host-decoded genotype statistics");
        };
        assert_eq!(statistics.output.observation_count, [3; 6]);
        let information = statistics.output.info_score;
        assert_eq!(information.validity_bytes, [0b0011_0011]);
        for index in [1, 5] {
            assert_eq!(information.values[index].to_bits(), expected_variable_bits, "linear={linear}");
        }
        for index in [0, 4] {
            assert_eq!(information.values[index].to_bits(), 0, "linear={linear}");
        }

        // The separate posterior calculation still sees the distinct
        // probabilities, including an extra homozygote in the union.
        let filtered = session.decode_dosage_batch_with_info(0..1, 1, policy, Some(&[0, 1, 2, 3, 4])).unwrap();
        let GenotypeBatchPayload::Decoded { statistics, .. } = filtered.genotypes.payload else {
            panic!("Expected fused host genotype statistics");
        };
        assert_eq!(statistics.output.info_score.values[0].to_bits(), 0);
        assert!(filtered.info[0].trait_info > 0.0);
        assert!(filtered.info[0].union_info > filtered.info[0].trait_info);
    }
    session.finish().unwrap();
    drop(reader);
    fs::remove_file(path).unwrap();
}

// For the nonconstant triplet raw ± step and raw, the exact ratio is
// 4 * step² / (3 * raw * (2 * denominator - raw)), rounded once to Float32.
#[test]
fn constant_dosage_eight_bit() {
    check_information(8, 129, 1, 0x37e3_91c7);
}

#[test]
fn constant_dosage_sixteen_bit() {
    check_information(16, 32_781, 4, 0x31e3_8002);
}

#[test]
fn constant_dosage_thirty_two_bit() {
    // Both the old false positive and the real signal round to 0x24e38e39.
    // A magnitude threshold would erase genuine variation in the second row.
    check_information(32, 2_147_483_671, 32, 0x24e3_8e39);
}
